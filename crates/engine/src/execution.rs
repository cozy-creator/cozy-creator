//! Acceptance, attempt supervision, cancellation, progress coalescing, output custody and
//! reconcile. Scheduling policy remains with the machine owner (`service`).
use platform::durable::create_dir_below;
use platform::process::Birth;
use crate::{
    journal::{
        Artifact, CallMemo, Execution, Invocation, Journal, Outcome, Paused, ProgressSnapshot,
        ResultRecord, State, Waits,
    },
    run_table::{Record, What},
    sealed_vault::{RootKey, RunKey},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use crate::stop::Stop as Cancel;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;

/// The most text one package log line keeps.
const PACKAGE_LOG_LINE: usize = 2 << 10;

/// Tells a run's executor a client watches its previews for the given ms (`Command::Preview`);
/// false once the executor is gone (cr-282).
pub(crate) type PreviewWatch = Arc<dyn Fn(u64) -> bool + Send + Sync>;
/// How long a client's ask for a run's previews lasts: its executor makes them until then.
const PREVIEW_WATCH: Duration = Duration::from_secs(30);
/// The least time between two tellings of a run's executor.
const PREVIEW_RETELL: Duration = Duration::from_secs(10);
/// The largest preview kept: a bigger one is dropped.
const PREVIEW_BYTES: usize = 16 << 20;
/// Runs with previews kept: a queued run asked for and canceled leaves its entry until this many.
const PREVIEW_RUNS: usize = 1024;

/// The most words a run's text outputs keep while it goes (xs-209): past it, the rest comes only
/// in its result.
const TEXT_BYTES: usize = 8 << 20;

/// What a model says of a text output: its thinking comes first, then its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Said {
    Thinking,
    Answer,
}

/// A text output's words: the output, its item, and which of the two they are.
pub(crate) type Words = (String, u32, Said);

/// What was said of one, its parts one after another. `began`: the byte its newest part, `part`, begins at. `ended`: all of it is.
#[derive(Default)]
struct Told {
    text: String,
    part: u32,
    began: usize,
    ended: bool,
}

/// How much of each output's words a follower heard, in bytes, and whether it heard that there are no more.
pub(crate) type Heard = BTreeMap<Words, (usize, bool)>;

/// Words a follower hasn't heard: whose, from which byte, and whether they're the last.
pub(crate) struct News {
    pub of: Words,
    pub at: u64,
    pub words: String,
    pub ended: bool,
}

/// A run's newest preview: the step it shows and its picture; `n` counts them from 1.
pub(crate) struct Preview {
    pub n: u64,
    pub position: u64,
    pub total: u64,
    pub media_type: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub bytes: Vec<u8>,
}

/// A root run's previews, its calls' among them: whether a client asks, how to tell each attempt
/// of it running (by its id) that one does, and the newest.
#[derive(Default)]
struct Previewing {
    watches: HashMap<String, PreviewWatch>,
    asked: Option<Instant>,
    told: Option<Instant>,
    latest: Option<Arc<Preview>>,
}
impl Previewing {
    /// The watches to call now: a client asked within `PREVIEW_WATCH`, and they weren't told
    /// within `PREVIEW_RETELL`.
    fn due(&mut self) -> Vec<PreviewWatch> {
        let now = Instant::now();
        let asked = self.asked.is_some_and(|at| now.duration_since(at) < PREVIEW_WATCH);
        let told = self.told.is_some_and(|at| now.duration_since(at) < PREVIEW_RETELL);
        if !asked || told || self.watches.is_empty() {
            return vec![];
        }
        self.told = Some(now);
        self.watches.values().cloned().collect()
    }
}

fn tell(watches: Vec<PreviewWatch>) {
    for watch in watches {
        watch(PREVIEW_WATCH.as_millis() as u64);
    }
}

/// `text` cut to at most `max` bytes on a character boundary, marked when cut.
fn bounded(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max - '…'.len_utf8();
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &text[..end])
}

/// The journal held for a write, and for an emptying its WAL owes after it (`JournalBackend::empty_owed`).
struct Journaled<'a> {
    journal: std::sync::MutexGuard<'a, Journal>,
    backend: &'a crate::run_table::JournalBackend,
}

impl std::ops::Deref for Journaled<'_> {
    type Target = Journal;
    fn deref(&self) -> &Journal {
        &self.journal
    }
}

impl std::ops::DerefMut for Journaled<'_> {
    fn deref_mut(&mut self) -> &mut Journal {
        &mut self.journal
    }
}

impl Drop for Journaled<'_> {
    fn drop(&mut self) {
        self.backend.empty_owed(&self.journal);
    }
}

/// What moved so far, each a count to wait past (cl-1185).
#[derive(Clone, Copy, Default)]
pub(crate) struct Cursor {
    /// What dispatch and other schedulers wait on: a run's state, a fetch settled, room freed. A progress tick is none: dispatch
    /// logged and re-planned on each byte.
    activity: u64,
    /// Anything a run's record or the Status shows: every activity, progress, waiting reasons.
    pub(crate) observed: u64,
    /// Words, which come a hundred times a second and are in no record.
    words: u64,
}
impl Cursor {
    fn told(self) -> u64 {
        self.observed.saturating_add(self.words)
    }
}

/// A durable mutation's wait for the disk, made once its caller let go of its locks.
#[must_use = "the mutation is durable only once this was waited for"]
enum JournalFlush {
    Done,
    Sealed(Arc<crate::sealed_vault::UnlockedScope>, u64),
    Local(Arc<platform::durable::Durable>, u64),
}

impl JournalFlush {
    fn wait(self) -> io::Result<()> {
        match self {
            Self::Done => Ok(()),
            Self::Sealed(scope, generation) => scope.flush_at_least(generation),
            Self::Local(durable, commit) => durable.wait(commit).map_err(|error| crate::journal::not_written(&error)),
        }
    }
    /// [`Self::wait`], of a step the run goes on from either way: it is written, and a later flush takes it to the disk.
    fn wait_or_say(self, what: &str) {
        if let Err(error) = self.wait() { tracing::warn!("{what} isn't on the disk yet: {error}"); }
    }
}

/// A run by both its names. Any text says it by the machine's own; its caller's (`sent_as`) is for its caller, never for a log.
#[derive(Clone, Default)]
pub(crate) struct RunName {
    number: String,
    sent_as: String,
}

impl RunName {
    /// The id it was submitted under, else the machine's.
    pub(crate) fn sent_as(&self) -> &str {
        &self.sent_as
    }

    #[cfg(test)]
    pub(crate) fn of(sent_as: &str) -> Self { Self { sent_as: sent_as.into(), number: "1".into() } }
}

impl std::fmt::Display for RunName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.number)
    }
}

pub(crate) struct Engine {
    pub root: PathBuf,
    /// True on remote/rental machines (`!lifecycle.is_local()`): encrypted-at-rest per-scope
    /// `journal.sealed` + HMAC'd `CZVB1` objects/results, no disk triage/memos.
    zero_trace: bool,
    /// Shared SQLite / sealed-vault journal backend shared with `threads`.
    backend: Arc<crate::run_table::JournalBackend>,
    /// Dedicated background SQLite batch writer (`engine-journal-bg`, `cl-1495`).
    threads: Arc<crate::run_table::ProjectThreads>,
    /// Authoritative in-memory table for live runs, ephemeral children, `oneshot` completion
    /// waiters, parent→child cancel links, and fast memo/preparation caches (`cl-1495`).
    run_table: crate::run_table::RunTable,
    /// Engine-owned zero-copy `memfd`/shm intermediate media store (`cl-1495`).
    blobs: Arc<crate::blob_store::BlobStore>,
    /// The projects open here (None: outside any) in which an engine before this one may have left a run that is yet to be settled.
    unsettled: Mutex<BTreeSet<Option<String>>>,
    /// The projects whose thread is told to settle runs and hasn't begun, and why one couldn't settle some.
    settling: Mutex<HashSet<String>>,
    unsettled_why: Mutex<HashMap<String, io::Error>>,
    /// Those opened here since this engine started: a thread of it may be left in a folder of theirs.
    projects: Mutex<BTreeSet<String>>,
    /// RAM-only triage bundles in `zero_trace` mode (never written to `<root>/triage/`).
    triage_memory: Mutex<HashMap<RunKey, (crate::triage::TriageRef, Vec<u8>)>>,
    /// The machine's persistent model-weights store (also holds run objects in local mode).
    pub(crate) store: Arc<crate::storage::Store>,
    roots: Mutex<crate::storage::Roots>,
    pub(crate) brought: Mutex<crate::reclaim::Brought>,
    private_roots: Mutex<HashMap<String, Arc<Mutex<crate::storage::Roots>>>>,
    /// Projects whose folders are gone, whose records go as the last of their runs ends (cl-1031).
    gone: Mutex<HashSet<String>>,
    /// Projects whose folders were gone or silent as a run of theirs was to start or be written, and whether a thread asks for each
    /// (`look_for_folders`, `from_folder`): none of their runs is tried again until its folder is back.
    away: Mutex<HashMap<String, bool>>,
    /// Hears of a project whose folder is gone, and of its runs that hadn't ended, once their records are erased.
    erased: OnceLock<Erased>,
    pub(crate) lists: crate::ahead::Lists,
    /// Projects currently draining async ops for retirement (`close_private_storage` / `erase_project`),
    /// preventing concurrent async journal ops from slipping past `flush_journal()` (`cl-1495`).
    retiring_projects: Mutex<HashSet<String>>,
    /// The projects one of whose runs takes object references now, or whose unneeded roots are released (`None`: outside any).
    custody: (Mutex<HashSet<Option<String>>>, Condvar),
    /// Each supervised attempt's stop.
    active: Mutex<HashMap<RunKey, Halt>>,
    /// Processes whose exit is watched for.
    watched: Mutex<HashSet<Birth>>,
    owned: Watched<HashSet<RunKey>>,
    /// Whether an update holds new runs back, once configured (`hold_while`).
    held: OnceLock<Box<dyn Fn() -> bool + Send + Sync>>,
    progress: Watched<HashMap<RunKey, ProgressSnapshot>>,
    activity: Mutex<Cursor>,
    activity_changed: Condvar,
    /// What holds a memoizable run's success for its signer (`call_memo`), once configured.
    memo: OnceLock<Weak<crate::objects::Objects>>,
    /// What makes a root's outcome the moment it settles (`Runs::settled`), once configured.
    settled: OnceLock<Settled>,
    /// What lets go of what is held for a run that was canceled before it started (`let_go`), once configured.
    canceled: OnceLock<Box<dyn Fn(&str) + Send + Sync>>,
    /// Each preparing run's stop, and whether it has begun what cannot stop (`Stoppable`).
    preparations: Mutex<HashMap<RunKey, Preparation>>,
    /// The machine stops (`stop_preparations`). Set and read under `preparations`.
    preparations_stopped: AtomicBool,
    /// Runs a GPU fault failed (`fault`): their failure, whatever their executor said after.
    faults: Mutex<HashMap<RunKey, crate::journal::Failure>>,
    /// The runs that are paused now (`observe_pause`). Held while what a run's calls do is put on its box (`calls_moved`).
    paused: Mutex<HashSet<RunKey>>,
    /// How each run ended that can't be finished yet, until it is (`reconcile`): processes of its still have to end, or the journal
    /// didn't take its end.
    unwritten_ends: Mutex<HashMap<RunKey, (Outcome, Vec<Birth>)>>,
    /// The runs whose outcome is being written, or is written and not on the disk (`kept_outcome`). None can be told apart, so all wait, if
    /// the disk refused what an earlier engine left, as this one began (`unsure_since_start`).
    unsure_outcomes: Mutex<HashSet<RunKey>>,
    unsure_since_start: AtomicBool,
    /// The disk refused that a project's records are gone (`retired`).
    retirement_refused: AtomicBool,
    /// Each running run's previews (cr-282), dropped at its end.
    previews: Mutex<HashMap<RunKey, Previewing>>,
    /// Each running run's text outputs so far (xs-209), and what it thought before them, dropped at its end:
    /// what its followers are told as `response.output_text.delta` and `response.reasoning_text.delta`.
    texts: Mutex<HashMap<RunKey, BTreeMap<Words, Told>>>,
    /// Per-run cooperative stop signals for in-flight on-demand `model_need` fetches (`cr-358`).
    run_stops: Mutex<HashMap<RunKey, Cancel>>,
    /// Evidence-based liveness verdict for each live run (`design/liveness.md` §2, xs-254).
    liveness: Mutex<HashMap<RunKey, platform::liveness::Report>>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.write_told();
    }
}

/// One run's preparation, registered while it lasts: its cancel stops `stop`, which ends the
/// run's downloads, provider fetches and package installs.
struct Preparation {
    stop: Cancel,
    /// Its run is written as canceled; `stop` hears of it only once no lock is held.
    canceled: bool,
    committed: bool,
    /// The machine's stop ended it, not its run's cancel.
    interrupted: bool,
    halt: Option<Halt>,
}

pub(crate) struct Stoppable {
    engine: Arc<Engine>,
    key: RunKey,
    pub stop: Cancel,
}
impl Stoppable {
    /// Bind cancellation only while a preparation borrows an exact executor. The caller
    /// disables its executor cancellation before returning it to the pool.
    pub(crate) fn during(&self, halt: impl Fn() -> io::Result<()> + Send + Sync + 'static) -> PreparationHalt {
        let halt: Halt = Arc::new(halt);
        let canceled = {
            let mut preparations = self.engine.preparations.lock().unwrap();
            let preparation = preparations.get_mut(&self.key).expect("live preparation");
            assert!(preparation.halt.is_none(), "one executor per preparation");
            preparation.halt = Some(halt.clone());
            preparation.stop.is_cancelled()
        };
        if canceled { let _ = halt(); }
        PreparationHalt { engine: self.engine.clone(), key: self.key.clone(), halt }
    }

    /// Whether the machine's stop ended it: its run stays preparing, for the next start.
    pub(crate) fn interrupted(&self) -> bool {
        self.engine.preparations.lock().unwrap().get(&self.key).is_some_and(|preparation| preparation.interrupted)
    }

    /// From here on the run cannot stop (an upload finalizing at its Hub): it refuses
    /// cancellation. False when it was canceled first.
    pub(crate) fn commit(&self) -> bool {
        let mut preparations = self.engine.preparations.lock().unwrap();
        let Some(preparation) = preparations.get_mut(&self.key) else {
            return false;
        };
        preparation.committed = !preparation.canceled && !preparation.stop.is_cancelled();
        preparation.committed
    }
}
impl Drop for Stoppable {
    fn drop(&mut self) {
        // A run that was parked may be prepared anew by now, under a stop of its own.
        let mut preparations = self.engine.preparations.lock().unwrap();
        if preparations.get(&self.key).is_some_and(|preparation| preparation.stop.is(&self.stop)) {
            preparations.remove(&self.key);
        }
    }
}

/// Removes only this scoped delivery. A cloned callback may be in flight; the executor's
/// Cancellation::disable joins it before that executor is published idle.
pub(crate) struct PreparationHalt {
    engine: Arc<Engine>,
    key: RunKey,
    halt: Halt,
}
impl Drop for PreparationHalt {
    fn drop(&mut self) {
        if let Some(preparation) = self.engine.preparations.lock().unwrap().get_mut(&self.key) {
            if preparation.halt.as_ref().is_some_and(|halt| Arc::ptr_eq(halt, &self.halt)) {
                preparation.halt = None;
            }
        }
    }
}

/// Returns `true` when `birth` identifies this Engine host process itself (e.g. an in-process
/// `.wasm` execution registered with `Birth::own()`). The host process must never be killed by
/// `end_orphan`, never leak an `exit-of-<self>` watcher thread, and never block `settle_orphan`
/// once unowned.
fn is_own_birth(birth: &Birth) -> bool {
    Birth::own().is_ok_and(|own| own == *birth)
}

fn all_ended(processes: &[Birth]) -> bool {
    processes
        .iter()
        .all(|birth| is_own_birth(birth) || matches!(birth.ended(), Ok(true)))
}

/// A cancel of a preparing run past its point of no return is refused, and so is one of a run that completed and only has yet to be
/// written down (`ends`: `Engine::unwritten_ends`); any other stops it.
/// Returns the preparation's [`Cancel`] token and [`Halt`] callback so the caller invokes both
/// AFTER releasing `preparations`, `owned`, and `progress` locks (preventing self-thread
/// re-entrant lock deadlocks when a cancel callback cancels child runs).
fn stop_preparation<T>(
    preparations: &mut HashMap<RunKey, Preparation>,
    ends: &Mutex<HashMap<RunKey, (Outcome, Vec<Birth>)>>,
    key: &RunKey,
    journal: impl FnOnce() -> io::Result<T>,
) -> io::Result<(T, Option<Cancel>, Option<Halt>)> {
    let refused = |why: &str| Err(io::Error::new(io::ErrorKind::ResourceBusy, why));
    if preparations.get(key).is_some_and(|preparation| preparation.committed) {
        return refused("this run's upload is finalizing at its Hub and ends on its own");
    }
    if matches!(ends.lock().unwrap().get(key), Some((Outcome::Completed(_), processes)) if processes.is_empty()) {
        return refused("this run has completed, and this machine is still writing that down");
    }
    let record = journal()?;
    let (prep_stop, halt) = preparations
        .get_mut(key)
        .map_or((None, None), |preparation| {
            preparation.canceled = true;
            (Some(preparation.stop.clone()), preparation.halt.clone())
        });
    Ok((record, prep_stop, halt))
}

/// Whether the disk refuses what an earlier engine left in `journal`, just opened: some of it may be in memory alone.
fn is_unsure(journal: &Journal) -> bool {
    journal.committed().0.refused().is_some()
}

/// See `Engine::hold_objects`.
pub(crate) struct Custody<'a>(&'a Engine, Option<String>);
impl Drop for Custody<'_> {
    fn drop(&mut self) {
        #[cfg(test)]
        if self.1.is_none() { crate::private_journal::others_need(-1); }
        self.0.custody.0.lock().unwrap().remove(&self.1);
        self.0.custody.1.notify_all();
    }
}

type Halt = Arc<dyn Fn() -> io::Result<()> + Send + Sync>;
/// How long the clean-up a lock owed waits for its stopped runs' threads to end (cl-1064); past it, Calcifer asks again.
const ENDED_WAIT: std::time::Duration = std::time::Duration::from_secs(5);
type Settled = Box<dyn Fn(&Execution) + Send + Sync>;
type Erased = Box<dyn Fn(&str, &[RunKey]) + Send + Sync>;

impl Engine {
    pub(crate) fn open(root: &Path, store: Arc<crate::storage::Store>) -> io::Result<Arc<Self>> {
        Self::open_with_zero_trace(root, store, false, false)
    }

    pub(crate) fn open_with_zero_trace(
        root: &Path,
        store: Arc<crate::storage::Store>,
        zero_trace: bool,
        register_global: bool,
    ) -> io::Result<Arc<Self>> {
        let encrypt_objects = if zero_trace {
            api::config::EncryptObjects::Ephemeral
        } else {
            api::config::EncryptObjects::Off
        };
        Self::open_with_options(root, store, zero_trace, encrypt_objects, register_global, crate::sealed_vault::no_swap)
    }

    pub(crate) fn open_with_options(
        root: &Path,
        store: Arc<crate::storage::Store>,
        zero_trace: bool,
        encrypt_objects: api::config::EncryptObjects,
        register_global: bool,
        swap: fn() -> api::machine::Swap,
    ) -> io::Result<Arc<Self>> {
        let sealed_vault = if zero_trace || encrypt_objects == api::config::EncryptObjects::Ephemeral
        {
            Some(crate::sealed_vault::SealedVaultManager::open(
                root,
                register_global,
                swap,
            )?)
        } else {
            None
        };
        Self::init(root, store, zero_trace, sealed_vault)
    }

    #[cfg(test)]
    pub(crate) fn open_zero_trace_encrypted_fallback(
        root: &Path,
        store: Arc<crate::storage::Store>,
    ) -> io::Result<Arc<Self>> {
        Self::open_with_options(
            root,
            store,
            true,
            api::config::EncryptObjects::Ephemeral,
            false,
            crate::sealed_vault::no_swap,
        )
    }

    fn init(
        root: &Path,
        store: Arc<crate::storage::Store>,
        zero_trace: bool,
        sealed_vault: Option<Arc<crate::sealed_vault::SealedVaultManager>>,
    ) -> io::Result<Arc<Self>> {
        let (journal, reader) = if sealed_vault.is_some() {
            (None, None)
        } else {
            fs::create_dir_all(root)?;
            platform::durable::set_mode(root, 0o700)?;
            for name in ["staging", "results"] {
                fs::create_dir_all(root.join(name))?;
            }
            platform::durable::sync_dir(root)?;
            let mut journal = Journal::open(root)?;
            journal.forget_lists(|header| store.holds(header))?;
            journal.interrupt_preparations(None, |_| false)?;
            let reader = Journal::open_reader(root, &journal)?;
            // What an earlier run owed its WAL (a reader outside Engine held a retirement's pages) goes now, before any reader here.
            journal.empty_wal();
            (Some(Mutex::new(journal)), Some(Mutex::new(reader)))
        };
        let blobs = if zero_trace || sealed_vault.is_some() {
            Arc::new(crate::blob_store::BlobStore::default_zero_trace())
        } else {
            Arc::new(crate::blob_store::BlobStore::default_local(root))
        };
        let unsure = journal.as_ref().is_some_and(|journal: &Mutex<Journal>| is_unsure(&journal.lock().unwrap()));
        let records = journal.as_ref().map(|journal: &Mutex<Journal>| journal.lock().unwrap().records()).unwrap_or_default();
        let backend = Arc::new(crate::run_table::JournalBackend {
            journal,
            records,
            reader,
            sealed_vault,
            zero_trace,
            sync_writes: std::sync::atomic::AtomicU64::new(0),
        });
        let engine = Arc::new(Self {
            root: root.to_path_buf(),
            zero_trace,
            backend,
            threads: Default::default(),
            run_table: crate::run_table::RunTable::new(),
            blobs,
            unsettled: Mutex::new([None].into()),
            settling: Mutex::default(),
            unsettled_why: Mutex::default(),
            projects: Mutex::default(),
            triage_memory: Mutex::new(HashMap::new()),
            store,
            roots: Mutex::default(),
            brought: Mutex::default(),
            private_roots: Mutex::default(),
            gone: Mutex::default(),
            away: Mutex::default(),
            erased: OnceLock::new(),
            lists: crate::ahead::Lists::default(),
            retiring_projects: Mutex::default(),
            custody: Default::default(),
            active: Mutex::new(HashMap::new()),
            watched: Mutex::default(),
            owned: Watched::default(),
            held: OnceLock::new(),
            progress: Watched::default(),
            activity: Mutex::default(),
            activity_changed: Condvar::new(),
            memo: OnceLock::new(),
            settled: OnceLock::new(),
            canceled: OnceLock::new(),
            preparations: Mutex::new(HashMap::new()),
            preparations_stopped: AtomicBool::new(false),
            faults: Mutex::new(HashMap::new()),
            paused: Mutex::new(HashSet::new()),
            unwritten_ends: Mutex::new(HashMap::new()),
            unsure_outcomes: Mutex::default(),
            unsure_since_start: unsure.into(),
            retirement_refused: Default::default(),
            previews: Mutex::new(HashMap::new()),
            texts: Mutex::new(HashMap::new()),
            run_stops: Mutex::new(HashMap::new()),
            liveness: Mutex::new(HashMap::new()),
        });
        if let Some(vault) = engine.backend.sealed_vault.as_ref() {
            let weak_flush = Arc::downgrade(&engine);
            let weak_active = Arc::downgrade(&engine);
            let weak_purge = Arc::downgrade(&engine);
            let weak_unlock = Arc::downgrade(&engine);
            vault.set_lock_hooks(crate::sealed_vault::VaultLockHooks {
                before_lock_flush: Box::new(move || {
                    if let Some(e) = weak_flush.upgrade() {
                        e.flush_journal();
                    }
                }),
                has_active_in_memory: Box::new(move |scope_id| {
                    weak_active
                        .upgrade()
                        .is_some_and(|e| match e.backend.sealed_vault.as_ref().is_some_and(|vault| vault.keeps()) {
                                true => e.run_table.has_started_in_scope(scope_id),
                                false => e.run_table.has_nonterminal_in_scope(Some(scope_id)),
                            }
                            // Ended, a run's thread still puts away what it used.
                            || e.owned.shown().iter().any(|key| key.scope.as_deref() == Some(scope_id)))
                }),
                after_lock_purge: Box::new(move |scope_id| {
                    if let Some(e) = weak_purge.upgrade() {
                        e.purge_vault_scope_memory(scope_id);
                    }
                }),
                after_unlock: Box::new(move || {
                    if let Some(e) = weak_unlock.upgrade() {
                        e.mark_reconcile_needed(None);
                    }
                }),
            });
        }
        Ok(engine)
    }

    pub(crate) fn blobs(&self) -> &Arc<crate::blob_store::BlobStore> {
        &self.blobs
    }

    /// Derive the tenant-isolated [`crate::blob_store::BlobScope`] for `record`.
    pub(crate) fn blob_scope_for_record(&self, record: &Execution) -> crate::blob_store::BlobScope {
        let vault_scope = self.current_vault_scope();
        let project_id = record
            .invocation
            .local_private
            .as_ref()
            .map(|p| p.project_id.clone());
        let actor = record
            .submission
            .as_ref()
            .map(|s| s.actor.clone())
            .unwrap_or_default();
        let allow_disk_spill =
            !self.zero_trace && self.backend.sealed_vault.is_none() && project_id.is_none();
        crate::blob_store::BlobScope::new(vault_scope, project_id, actor, allow_disk_spill)
    }

    /// Derive the tenant-isolated [`crate::blob_store::BlobScope`] for run `id`.
    pub(crate) fn blob_scope_for_run(&self, id: &str) -> io::Result<crate::blob_store::BlobScope> {
        self.get(id).map(|rec| self.blob_scope_for_record(&rec))
    }

    /// Derive the tenant-isolated [`crate::blob_store::BlobScope`] for `(actor, private)`.
    pub(crate) fn blob_scope_for_actor(
        &self,
        actor: &str,
        private: Option<&api::machine::LocalPrivateStorage>,
    ) -> crate::blob_store::BlobScope {
        let vault_scope = self.current_vault_scope();
        let project_id = private.map(|p| p.project_id.clone());
        let allow_disk_spill =
            !self.zero_trace && self.backend.sealed_vault.is_none() && project_id.is_none();
        crate::blob_store::BlobScope::new(vault_scope, project_id, actor, allow_disk_spill)
    }

    /// The next `reconcile_if_needed()` settles what an engine before this one left in `project_id`, which just opened, or in a vault
    /// that was unlocked (`cl-1488`, `cl-1506`).
    pub(crate) fn mark_reconcile_needed(&self, project_id: Option<&str>) {
        self.unsettled.lock().unwrap().insert(project_id.map(str::to_owned));
        self.notify_activity();
    }

    fn is_project_retiring(&self, private: Option<&api::machine::LocalPrivateStorage>) -> bool {
        private.is_some_and(|p| {
            self.retiring_projects
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&p.project_id)
        })
    }

    fn enter_retiring_project(&self, project_id: &str) -> RetiringProjectGuard<'_> {
        self.retiring_projects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(project_id.to_owned());
        RetiringProjectGuard {
            set: &self.retiring_projects,
            project_id: project_id.to_owned(),
        }
    }

    fn purge_vault_scope_memory(&self, scope_id: &str) {
        let _removed = self.run_table.purge_vault_scope(scope_id);
        self.blobs.purge_vault_scope(scope_id);
        self.triage_memory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, _| k.scope.as_deref() != Some(scope_id));
        self.previews
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, _| k.scope.as_deref() != Some(scope_id));
        self.texts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, _| k.scope.as_deref() != Some(scope_id));
        self.liveness
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, _| k.scope.as_deref() != Some(scope_id));
        self.faults
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, _| k.scope.as_deref() != Some(scope_id));
        self.run_stops
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, _| k.scope.as_deref() != Some(scope_id));
        self.progress
            .lock()
            .retain(|k, _| k.scope.as_deref() != Some(scope_id));
    }

    fn clear_all_ephemeral_memory(&self) {
        self.run_table.clear_all();
        self.blobs.clear_all();
        self.triage_memory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.previews
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.texts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.liveness
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.faults
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.run_stops
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.progress.lock().clear();
    }

    /// Writes every record asked for so far (`later`) that can be now: on a rental, whose journals ask no folder, or for the current project.
    pub(crate) fn flush_journal(&self) {
        self.backend.write_records_of(None, false);
    }
    /// As `flush_journal`, of the current project's runs, or of those outside any.
    pub(crate) fn flush_here(&self) {
        self.flush_project(crate::private_io::current().map(|scope| scope.project_id).as_deref());
    }
    fn flush_project(&self, project_id: Option<&str>) {
        self.backend.write_records_of(Some(project_id), false);
    }
    pub(crate) fn opened(&self, project_id: &str) {
        self.projects.lock().unwrap().insert(project_id.to_owned());
    }
    pub(crate) fn projects(&self) -> BTreeSet<String> {
        self.projects.lock().unwrap().clone()
    }
    /// As this engine stops: what its journals haven't taken goes once more, a project's by its own thread. One whose folder doesn't
    /// answer is left behind.
    fn write_told(&self) {
        self.backend.write_records_of(Some(None), true);
        for project in self.backend.projects_waiting() {
            let (backend, of) = (Arc::clone(&self.backend), project.clone());
            self.threads.add(Some(project), move || drop(backend.write_records_of(Some(Some(&of)), true)));
        }
        for _ in crate::private_io::wait_out(&self.projects(), || self.threads.done()) {
            tracing::warn!("a project's folder doesn't answer: what is yet to be recorded there isn't");
        }
        self.backend.give_up_records();
    }
    /// What is asked for from now on (`later`) is written by who reads the run, until the given end is dropped.
    #[cfg(test)]
    pub(crate) fn writes_nothing_itself(&self) -> std::sync::mpsc::Sender<()> {
        let (end, ended) = std::sync::mpsc::channel::<()>();
        self.threads.add(None, move || { let _ = ended.recv(); });
        end
    }
    /// A record of top-level run `run` that is written a moment later: no caller waits for the disk. Not for who has the journal.
    fn later(&self, run: RunKey, private: Option<api::machine::LocalPrivateStorage>, what: What) {
        if self.is_project_retiring(private.as_ref()) {
            return;
        }
        let progress = match what {
            What::Attention | What::Measurements(_) => None,
            _ => self.progress.lock().get(&run).cloned(),
        };
        let at_ms = crate::machine::lifecycle::now_ms();
        let project = private.as_ref().map(|private| private.project_id.clone());
        if self.backend.keep_record(&run, Record { private, progress, at_ms, what }) {
            let backend = Arc::clone(&self.backend);
            self.threads.add(project, move || backend.write_records(&run));
        }
    }

    /// Number of synchronous SQLite writes executed directly on caller threads (`cl-1495`).
    #[allow(dead_code)]
    pub(crate) fn sync_sqlite_writes(&self) -> u64 {
        self.backend.sync_writes()
    }

    /// Admit an ephemeral child run strictly in memory inside `RunTable` (`cl-1495`) with ZERO
    /// SQLite reads, writes, or `fsync`s.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accept_child(
        &self,
        actor: &str,
        request_id: &str,
        digest: &str,
        invocation: Invocation,
        parent: &Execution,
        waiting: Option<&str>,
    ) -> io::Result<(Execution, bool)> {
        self.accept_in_memory(actor, request_id, digest, invocation, Some(parent), waiting)
    }

    /// Admits a list's item (`ahead`), in memory only: its caller sends its list again after a restart.
    pub(crate) fn accept_item(&self, actor: &str, id: &str, digest: &str, invocation: Invocation) -> io::Result<(Execution, bool)> {
        self.accept_in_memory(actor, id, digest, invocation, None, Some(crate::journal::PREPARING))
    }

    fn accept_in_memory(
        &self,
        actor: &str,
        request_id: &str,
        digest: &str,
        invocation: Invocation,
        parent: Option<&Execution>,
        waiting: Option<&str>,
    ) -> io::Result<(Execution, bool)> {
        let scope = self.current_vault_scope();
        let mut owned = self.owned.lock();
        let (record, is_new) = self.run_table.accept(
            scope.clone(),
            actor,
            request_id,
            digest,
            invocation,
            parent,
            waiting,
        )?;
        if is_new && waiting.is_some() {
            owned.insert(RunKey::new(scope, &record.id));
        }
        drop(owned);
        self.notify_activity();
        Ok((record, is_new))
    }

    /// Every list's item here, whoever's.
    pub(crate) fn items(&self) -> Vec<crate::run_table::Item> {
        self.run_table.items()
    }

    /// Forgets item `run`, unless the thread that prepares it hasn't ended.
    pub(crate) fn forget_item(&self, run: &RunKey) -> bool {
        if self.preparations.lock().unwrap().contains_key(run) {
            return false;
        }
        self.run_table.remove(run);
        self.blobs.release_owner(run.scope.as_deref(), &run.id);
        self.triage_memory.lock().unwrap().remove(run);
        true
    }

    pub(crate) fn is_ephemeral_child(&self, id: &str) -> bool {
        self.run_table.is_ephemeral_child(&self.run_key(id))
    }

    /// Subscribe to direct async `oneshot` completion of live run `id` (`cl-1495`).
    #[allow(dead_code)]
    pub(crate) fn subscribe_oneshot(
        &self,
        id: &str,
    ) -> Option<tokio::sync::oneshot::Receiver<Execution>> {
        self.run_table.subscribe_oneshot(&self.run_key(id))
    }

    /// Subscribe to direct blocking completion of live run `id` (`cl-1495`).
    #[allow(dead_code)]
    pub(crate) fn subscribe_channel(&self, id: &str) -> Option<std::sync::mpsc::Receiver<Execution>> {
        self.run_table.subscribe_channel(&self.run_key(id))
    }

    /// Register a direct completion callback on live run `id` (`cl-1495`).
    pub(crate) fn on_completion(
        &self,
        id: &str,
        cb: crate::run_table::CompletionCallback,
    ) -> bool {
        self.run_table.on_completion(&self.run_key(id), cb)
    }

    /// Register a direct progress callback on live run `id` (`cl-1495`).
    pub(crate) fn on_progress(
        &self,
        id: &str,
        cb: crate::run_table::ProgressCallback,
    ) -> bool {
        self.run_table.on_progress(&self.run_key(id), cb)
    }

    /// Prune settled ephemeral descendants of `parent_id` and release their `BlobStore` ownership.
    pub(crate) fn prune_ephemeral_children(&self, parent_id: &str) {
        let key = self.run_key(parent_id);
        let scope = key.scope.clone();
        let pruned = self.run_table.prune_ephemeral_children(&key);
        if !pruned.is_empty() {
            let mut triage = self.triage_memory.lock().unwrap_or_else(|e| e.into_inner());
            for cid in pruned {
                self.blobs.release_owner(scope.as_deref(), &cid);
                triage.remove(&RunKey::new(scope.clone(), &cid));
            }
        }
    }

    /// When an unwinding ephemeral child reaches a terminal state after its parent already ended,
    /// walk up terminal ancestors and prune finished subtrees so no `RunTable`/`BlobStore` entry
    /// is ever orphaned (`cl-1495`).
    pub(crate) fn prune_if_parent_terminal(&self, child_id: &str) {
        let mut cur_id = child_id.to_owned();
        for _ in 0..8 {
            let parent_id = match self.get(&cur_id) {
                Ok(rec) if !rec.invocation.parent.is_empty() => rec.invocation.parent,
                _ => break,
            };
            let parent_terminal = match self.get(&parent_id) {
                Ok(parent) => parent.state.terminal(),
                Err(err) if err.kind() == io::ErrorKind::NotFound => true,
                Err(_) => false,
            };
            if !parent_terminal {
                break;
            }
            self.prune_ephemeral_children(&parent_id);
            cur_id = parent_id;
        }
    }

    /// Fast in-memory `memoize=true` lookup scoped explicitly by `(actor, private)` (`cl-1495`).
    pub(crate) fn recall_memo_in_memory_for(
        &self,
        actor: &str,
        private: Option<&api::machine::LocalPrivateStorage>,
        computation: &str,
    ) -> Option<ResultRecord> {
        if self.zero_trace || self.is_encrypted_fallback() {
            return None;
        }
        let scope = self.current_vault_scope();
        let resource_actor =
            crate::private_io::within(private.cloned(), || crate::private_io::resource_key(actor));
        self.run_table
            .get_memo(scope.as_deref(), &resource_actor, computation)
    }

    /// Evict a single stale or purged memo entry and release any `memo:...` `BlobStore` pin.
    pub(crate) fn evict_memo_in_memory_for(
        &self,
        actor: &str,
        private: Option<&api::machine::LocalPrivateStorage>,
        computation: &str,
    ) {
        let scope = self.current_vault_scope();
        let resource_actor =
            crate::private_io::within(private.cloned(), || crate::private_io::resource_key(actor));
        if let Some((evicted_scope, evicted_owner)) =
            self.run_table
                .evict_memo(scope.as_deref(), &resource_actor, computation)
        {
            self.blobs
                .release_owner(evicted_scope.as_deref(), &evicted_owner);
        }
    }

    /// Cache a memoizable result in memory for O(1) lookup, pinning any `blob:` artifacts under a
    /// tracked `memo:...` owner in the exact `(vault_scope, project_id, actor)` namespace and
    /// releasing evicted memo owners cleanly (`cl-1495`).
    pub(crate) fn cache_memo_in_memory_for(
        &self,
        actor: &str,
        private: Option<&api::machine::LocalPrivateStorage>,
        computation: &str,
        result: ResultRecord,
    ) {
        if self.zero_trace || self.is_encrypted_fallback() {
            return;
        }
        if result
            .asset_bindings
            .iter()
            .any(|b| b.media_type == api::tree::MEDIA)
        {
            return;
        }
        let scope = self.current_vault_scope();
        let resource_actor =
            crate::private_io::within(private.cloned(), || crate::private_io::resource_key(actor));
        let project_id = private.map(|p| p.project_id.clone());
        let has_blob_artifacts = result.artifacts.iter().any(|a| a.path.starts_with("blob:"));
        let memo_owner = if has_blob_artifacts {
            let owner = format!("memo:{resource_actor}:{computation}");
            let blob_scope = self.blob_scope_for_actor(actor, private);
            let mut pinned = Vec::new();
            for artifact in &result.artifacts {
                if !artifact.path.starts_with("blob:") {
                    continue;
                }
                let Some(blob_id) = crate::blob_store::BlobId::from_digest_str(&artifact.sha256)
                else {
                    for k in &pinned {
                        self.blobs.unpin_owner_blob(k, &owner);
                    }
                    return;
                };
                let bk = blob_scope.key(blob_id);
                if !self.blobs.pin_for_owner(&bk, &owner) {
                    for k in &pinned {
                        self.blobs.unpin_owner_blob(k, &owner);
                    }
                    return;
                }
                pinned.push(bk);
            }
            Some(owner)
        } else {
            None
        };
        let evicted = self.run_table.put_memo(
            scope,
            resource_actor,
            computation.to_owned(),
            project_id,
            memo_owner,
            result,
        );
        for (evicted_scope, evicted_owner) in evicted {
            self.blobs
                .release_owner(evicted_scope.as_deref(), &evicted_owner);
        }
    }

    /// Convenience helper using ambient `private_io::current()` (for tests and scoped callers).
    #[cfg(test)]
    pub(crate) fn cache_memo_in_memory(
        &self,
        actor: &str,
        computation: &str,
        result: ResultRecord,
    ) {
        let private = crate::private_io::current();
        self.cache_memo_in_memory_for(actor, private.as_ref(), computation, result);
    }

    /// Record execution measurements in memory (and asynchronously to SQLite for top-level runs,
    /// `cl-1495`) with ZERO synchronous SQLite `fsync`s.
    pub(crate) fn record_measurements(&self, id: &str, bytes: Vec<u8>) -> io::Result<()> {
        let key = self.run_key(id);
        let private = self.private_storage(id).ok().flatten();
        let project_id = private.as_ref().map(|p| p.project_id.clone());
        let ephemeral = self.run_table.is_ephemeral_child(&key);
        self.run_table.record_measurements(&key, bytes.clone(), project_id);
        if !ephemeral {
            self.later(key, private, What::Measurements(bytes));
        }
        Ok(())
    }

    /// Read execution measurements from `RunTable` first, falling back to SQLite after flushing.
    pub(crate) fn measurements(&self, id: &str) -> io::Result<Option<Vec<u8>>> {
        let key = self.run_key(id);
        if let Some(bytes) = self.run_table.measurements(&key) {
            return Ok(Some(bytes));
        }
        if self.run_table.is_ephemeral_child(&key) {
            return Ok(None);
        }
        self.backend.write_records(&key);
        self.read_journal(|j| j.measurements(id))
    }

    pub(crate) fn is_zero_trace(&self) -> bool {
        self.zero_trace
    }

    /// Active sealed-vault scope when sealed vaults are enabled, else `None`.
    pub(crate) fn current_vault_scope(&self) -> Option<String> {
        self.backend
            .sealed_vault
            .as_ref()
            .and_then(|_| crate::sealed_vault::current_scope())
    }

    /// All unlocked vault scopes when sealed vaults are enabled, or `[None]` on unencrypted hosts.
    pub(crate) fn dispatch_scopes(&self) -> Vec<Option<String>> {
        match &self.backend.sealed_vault {
            Some(vault) => vault.unlocked_scopes().into_iter().map(Some).collect(),
            None => vec![None],
        }
    }

    pub(crate) fn run_key(&self, id: &str) -> RunKey {
        RunKey::new(self.current_vault_scope(), id)
    }

    pub(crate) fn root_key(&self, seq: u64) -> RootKey {
        RootKey::new(self.current_vault_scope(), seq)
    }

    pub(crate) fn get_in_scope(&self, key: &RunKey) -> io::Result<Execution> {
        crate::sealed_vault::within_scope_opt(key.scope.as_deref(), || self.get(&key.id))
    }

    /// Update or clear the evidence-based liveness verdict for `id`, notifying status watchers
    /// whenever the state, evidence, or `busy_without_progress` flag changes.
    pub(crate) fn set_liveness(&self, id: &str, report: Option<platform::liveness::Report>) {
        let key = self.run_key(id);
        let mut map = self.liveness.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let changed = match report {
            Some(report) => {
                let prev = map.insert(key, report.clone());
                prev.as_ref().is_none_or(|old| {
                    old.state != report.state
                        || old.evidence != report.evidence
                        || old.busy_without_progress != report.busy_without_progress
                        || old.waits_on != report.waits_on
                })
            }
            None => map.remove(&key).is_some(),
        };
        drop(map);
        if changed {
            crate::activity::status_changed();
        }
    }

    /// Latest evidence-based liveness verdict for `id`, if active.
    pub(crate) fn liveness_of(&self, id: &str) -> Option<platform::liveness::Report> {
        let key = self.run_key(id);
        self.liveness
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned()
    }

    pub(crate) fn is_encrypted_fallback(&self) -> bool {
        self.backend.sealed_vault.is_some()
    }

    pub(crate) fn sealed_vault(&self) -> Option<&Arc<crate::sealed_vault::SealedVaultManager>> {
        self.backend.sealed_vault.as_ref()
    }

    pub(crate) fn active_scope(&self) -> io::Result<Arc<crate::sealed_vault::UnlockedScope>> {
        self.backend
            .sealed_vault
            .as_ref()
            .ok_or_else(|| io::Error::other("active_scope called without sealed vault"))?
            .active_unlocked()
    }

    /// The machine's own working folder (`tmp/`, `executors/`). A run's files are below `run_root`.
    pub(crate) fn run_data_root(&self) -> &Path {
        self.backend
            .sealed_vault
            .as_ref()
            .map_or(self.root.as_path(), |vault| vault.scratch_root())
    }

    /// Where the current scope's runs keep their files (`staging/`, `scratch/`, `results/`): an encrypted project's in memory only, on a machine that isn't its own.
    pub(crate) fn run_root(&self) -> io::Result<PathBuf> {
        let Some(vault) = &self.backend.sealed_vault else { return Ok(self.root.clone()) };
        let scope = crate::sealed_vault::current_scope().ok_or_else(crate::sealed_vault::missing_scope_io_error)?;
        vault.run_root(&scope)
    }

    /// The folder in memory that encrypted projects' files are in, if this machine has one.
    pub(crate) fn memory_root(&self) -> Option<&Path> {
        self.backend.sealed_vault.as_ref()?.memory_root()
    }

    /// Where `package`, which came with the current scope's run, is installed: `shared`, or with an encrypted project's files (on a
    /// rental in memory, else in the project if it's its own).
    pub(crate) fn packages_root(&self, shared: &Path, package: &str) -> io::Result<PathBuf> {
        if let Some(own) = crate::private_io::packages()?.filter(|_| package.starts_with("local/")) {
            return Ok(own);
        }
        match self.backend.sealed_vault.as_ref().filter(|_| crate::sealed_vault::in_project()) {
            Some(vault) => Ok(vault.need_memory()?.join("generations")),
            None => Ok(shared.to_path_buf()),
        }
    }

    /// Whether the current scope's working files are kept in memory only.
    pub(crate) fn files_in_memory(&self) -> bool {
        self.backend.sealed_vault.is_some() && crate::sealed_vault::in_project()
    }
    /// Where this machine's memory can go now (`sealed_vault::swap`).
    pub(crate) fn swap(&self) -> api::machine::Swap {
        self.backend.sealed_vault.as_ref().map_or_else(crate::sealed_vault::swap, |vault| (vault.swap)())
    }
    /// The current scope's files are kept in memory here, and that can go to a disk now.
    pub(crate) fn files_may_leave(&self) -> bool {
        self.files_in_memory() && !self.swap().stays_in_ram()
    }

    /// About what the files of run `id` of the current scope take in memory. 0: it has none, or they aren't kept there.
    pub(crate) fn files_size(&self, id: &str, function: &Value, payload: &Value, inputs: &[crate::journal::InputFile]) -> io::Result<u64> {
        if !self.files_in_memory() {
            return Ok(0);
        }
        let tree = |input: &crate::journal::InputFile| -> io::Result<u64> {
            let list = tensorfs::format::ObjectRef { sha256: input.digest.trim_start_matches("sha256:").into(), length: input.length };
            Ok(crate::trees::parse(&self.read_run_object(Some(id), &list)?)?.values().fold(0u64, |sum, file| sum.saturating_add(file.length)))
        };
        let sizes = inputs.iter().map(|input| Ok((input.media_type.as_str(), if input.media_type == api::tree::MEDIA { tree(input)? } else { input.length })));
        api::output_capacity::files(function, payload, sizes.collect::<io::Result<Vec<_>>>()?)
    }

    /// TensorFS store for per-run input/output objects. Separate from persistent model weights
    /// (`self.store`) in encrypted/rental mode so checkpoints stay cached while run data stays sealed.
    pub(crate) fn run_store(&self) -> &Arc<crate::storage::Store> {
        self.backend
            .sealed_vault
            .as_ref()
            .map_or(&self.store, |vault| vault.store())
    }

    /// Gracefully flushes all pending async journal writes, sealed journals, zeroizes RAM keys,
    /// and purges all in-memory `RunTable` and `BlobStore` plaintext state while preserving
    /// encrypted ciphertext + `keybag.json` on disk for restart recovery.
    pub(crate) fn flush_and_lock_sealed(&self) {
        self.flush_journal();
        if let Some(vault) = &self.backend.sealed_vault {
            vault.flush_and_lock_all();
        }
        self.clear_all_ephemeral_memory();
    }

    /// True rental teardown: clears keys and plaintext `RunTable`/`BlobStore` state in RAM
    /// immediately and deletes the entire sealed vault and scratch directory from disk.
    pub(crate) fn wipe_ephemeral(&self) {
        self.flush_journal();
        if let Some(vault) = &self.backend.sealed_vault {
            vault.wipe_all();
        } else {
            let _ = self.with_journal(|j| j.clear_artifact_leases());
        }
        self.clear_all_ephemeral_memory();
    }

    /// Registers run `id`'s preparation until the answer is dropped. A cancel journaled before
    /// it registered stops it at once.
    /// A verified scope rebind may resume a queued preparation exactly once.
    pub(crate) fn is_preparing(&self, id: &str) -> bool {
        let key = self.run_key(id);
        self.preparations.lock().unwrap().contains_key(&key)
    }

    pub(crate) fn stoppable(self: &Arc<Self>, id: &str) -> Stoppable {
        let key = self.run_key(id);
        let stop = Cancel::default();
        {
            let mut preparations = self.preparations.lock().unwrap();
            let interrupted = self.preparations_stopped.load(Ordering::Relaxed);
            if interrupted {
                stop.cancel();
            }
            preparations.insert(key.clone(), Preparation { stop: stop.clone(), canceled: false, committed: false, interrupted, halt: None });
        }
        // A list's item can be forgotten until it's registered above (`forget_item`): nobody has it any more.
        if self.get(id).map_or_else(|gone| gone.kind() == io::ErrorKind::NotFound, |record| record.cancel_actor.is_some()) {
            stop.cancel();
        }
        Stoppable { engine: self.clone(), key, stop }
    }

    /// The machine stops: each preparation ends, and one that registers later at once. One past its point of no return ends too, as
    /// the next start asks its Hub to finalize the same again.
    pub(crate) fn stop_preparations(&self) {
        let halts: Vec<Halt> = {
            let mut preparations = self.preparations.lock().unwrap();
            self.preparations_stopped.store(true, Ordering::Relaxed);
            (preparations.values_mut())
                .filter(|preparation| !preparation.stop.is_cancelled())
                .filter_map(|preparation| {
                    preparation.interrupted = true;
                    preparation.stop.cancel();
                    preparation.halt.clone()
                })
                .collect()
        };
        for halt in halts {
            let _ = halt();
        }
    }

    /// A memoizable run's success is kept by `objects` from now on (`Objects::keep`).
    pub(crate) fn hold_memos(&self, objects: &Arc<crate::objects::Objects>) {
        let _ = self.memo.set(Arc::downgrade(objects));
    }

    /// `settled` makes each root's outcome as it settles (`finish`), from what it holds then.
    pub(crate) fn on_settled(&self, settled: Settled) {
        let _ = self.settled.set(settled);
    }

    /// What to do with a run that was canceled before it started (`let_go`).
    pub(crate) fn on_canceled(&self, canceled: Box<dyn Fn(&str) + Send + Sync>) {
        let _ = self.canceled.set(canceled);
    }

    /// `erased` lets go of what this machine holds of a project beside its records.
    pub(crate) fn on_erased(&self, erased: Erased) {
        let _ = self.erased.set(erased);
    }

    pub(crate) fn get(&self, id: &str) -> io::Result<Execution> {
        let scope = self.current_vault_scope();
        let owned = self.owned.shown();
        let progress = self.progress.shown();
        let key = RunKey::new(scope.clone(), id);
        let mut record = match self.run_table.get(&key) {
            Some(live) => live,
            None => self.read_journal(|j| j.get(id))?,
        };
        overlay_observation(scope.as_deref(), &mut record, &owned, &progress);
        Ok(record)
    }
    pub(crate) fn workspace_id(&self) -> String {
        self.read_journal(|j| Ok(j.workspace_id().to_owned()))
            .unwrap_or_default()
    }

    pub(crate) fn private_storage(&self, id: &str) -> io::Result<Option<api::machine::LocalPrivateStorage>> {
        let key = self.run_key(id);
        if let Some(live) = self.run_table.get(&key) {
            return live
                .invocation
                .local_private
                .map(|scope| crate::private_io::as_opened(&scope))
                .transpose();
        }
        let scope = self.read_journal(|j| j.private_descriptor(id))?;
        scope.map(|scope| crate::private_io::as_opened(&scope)).transpose()
    }
    /// The project `record` is of, as it's open here, its folder not asked (`private_io::as_opened`): for whoever works for every project.
    pub(crate) fn project_of(record: &Execution) -> io::Result<Option<api::machine::LocalPrivateStorage>> {
        record.invocation.local_private.as_ref().map(crate::private_io::as_opened).transpose()
    }
    pub(crate) fn private_root(&self, id: &str) -> io::Result<Option<PathBuf>> {
        self.private_storage(id)?.as_ref().map(crate::private_io::root).transpose()
    }
    pub(crate) fn store_for(&self, id: &str) -> io::Result<Arc<crate::storage::Store>> {
        match self.private_storage(id)? {
            Some(scope) => crate::private_io::store(&scope),
            None => Ok(self.run_store().clone()),
        }
    }
    /// Filesystem custody is scoped independently of the machine's one GPU admission root.
    pub(crate) fn custody_root(&self, id: &str) -> io::Result<PathBuf> {
        match self.private_root(id)? {
            Some(root) => Ok(root),
            None => self.run_root(),
        }
    }
    fn roots_of(&self, scope: &api::machine::LocalPrivateStorage) -> Arc<Mutex<crate::storage::Roots>> {
        self.private_roots.lock().unwrap().entry(scope.project_id.clone()).or_default().clone()
    }
    pub(crate) fn root_objects_for(&self, id: &str, objects: &[tensorfs::format::ObjectRef]) -> io::Result<()> {
        match self.private_storage(id)? {
            Some(scope) => {
                let store = crate::private_io::store(&scope)?;
                self.roots_of(&scope).lock().unwrap().add(&store, objects)
            }
            None => self.root_objects(objects),
        }
    }
    pub(crate) fn assert_private_idle(&self, project_id: &str) -> io::Result<()> {
        if self.run_table.has_active_for_project(project_id) {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "private executions must finish or cancel before closing their storage",
            ));
        }
        self.read_journal(|j| private_idle(j, project_id))
    }
    pub(crate) fn close_private_storage(&self, project_id: &str) -> io::Result<()> {
        // Gate new async ops for `project_id`, then drain all previously enqueued async ops
        // before entering `with_journal` so zero async writes can land after `retire_project`.
        let _retiring = self.enter_retiring_project(project_id);
        self.flush_project(Some(project_id));
        let ((), flush) = self.with_journal_deferred(|j| {
            if self.run_table.has_active_for_project(project_id) {
                return Err(io::Error::new(
                    io::ErrorKind::ResourceBusy,
                    "private executions must finish or cancel before closing their storage",
                ));
            }
            private_idle(j, project_id)?;
            let removed = self.run_table.remove_project(project_id);
            self.blobs.purge_project(project_id);
            if !removed.is_empty() {
                let mut triage = self.triage_memory.lock().unwrap_or_else(|e| e.into_inner());
                for rk in &removed {
                    triage.remove(rk);
                }
            }
            self.private_roots.lock().unwrap().remove(project_id);
            j.retire_project(project_id)
        })?;
        // A disk that refuses it keeps no project open.
        if let Err(error) = self.retired(flush) { tracing::warn!("a locked project's records are gone here, but not from the disk yet: {error}"); }
        self.empty_wal();
        Ok(())
    }
    /// Waits until the records of a project are gone from the disk, too. If that refuses it, dispatch goes on asking (`retire_refused`).
    fn retired(&self, flush: JournalFlush) -> io::Result<()> {
        let flushed = flush.wait();
        if flushed.is_err() {
            self.retirement_refused.store(true, Ordering::Release);
            self.notify_activity();
        }
        flushed
    }
    /// What a project's end here left on the disk as that refused it goes as soon as it takes it. The error until then.
    fn retire_refused(&self) -> io::Result<()> {
        if !self.retirement_refused.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        if let Err(error) = self.with_journal(|_| Ok(())) {
            self.retirement_refused.store(true, Ordering::Release);
            return Err(error);
        }
        self.empty_wal();
        Ok(())
    }
    /// After a retirement or a whole purge: the WAL emptied on the status reader's connection, so that reader is held off and only
    /// one outside Engine can hold an older snapshot of the retired pages. One that does leaves it owed, said once, to the next write. The journal
    /// is held meanwhile: a write that doesn't wait (`Journal::at_once`) would take this for another program.
    fn empty_wal(&self) {
        if let (Some(journal), Some(reader)) = (&self.backend.journal, &self.backend.reader) {
            let _held = journal.lock().unwrap();
            reader.lock().unwrap().empty_wal();
        }
    }
    /// Local unencrypted journal guard (only used when `self.backend.sealed_vault` is `None`).
    fn local_journal(&self) -> Journaled<'_> {
        Journaled {
            journal: self.backend.journal.as_ref().expect("local journal").lock().unwrap(),
            backend: &self.backend,
        }
    }
    /// A project whose folder is gone (deleted, moved, its drive away: they look the same): every record of it here goes, as a lock's
    /// does (cl-1031). Refused while a folder holds it: one it ran in, or the one it's open in. A run of it that's going goes on, and
    /// they go as the last of those ends, if no folder holds it by then (`over`). Answers whether they went now.
    pub(crate) fn forget_project(&self, project_id: &str) -> io::Result<bool> {
        if one_holds(&self.read_journal(|j| ran_in(j, project_id))?, project_id, None) || crate::private_io::look(project_id).held {
            return Err(project_held());
        }
        self.gone.lock().unwrap().insert(project_id.to_owned());
        self.erase_project(project_id, None)
    }
    /// A project a lock that couldn't reach this machine ended in vault view `view` (cl-1064): its runs here are stopped and every
    /// record of it goes. None of them can settle: their view is gone and its workspace locked, and Calcifer settled them as the lock
    /// ended them. Their threads end first: one still unwinding would write rows keyed by the project, or take this machine's own root
    /// for custody once its record is gone. Refused while they don't within `ENDED_WAIT` (Calcifer asks again), and while another
    /// folder holds the project: `view`'s sealed mount point, which refuses every read, isn't counted as holding it. Refused too if
    /// anything here names the project after that.
    pub(crate) fn end_project(&self, project_id: &str, view: &std::path::Path) -> io::Result<()> {
        if one_holds(&self.read_journal(|j| ran_in(j, project_id))?, project_id, Some(view)) {
            return Err(project_held());
        }
        let runs = self.read_journal(|j| self.unfinished(j, project_id))?;
        for run in &runs {
            // An upload its Hub is finalizing ends by itself.
            let _ = self.stop(run);
        }
        let began = std::time::Instant::now();
        while runs.iter().any(|run| self.owned.lock().contains(run)) {
            if began.elapsed() >= ENDED_WAIT {
                tracing::warn!("a view a lock ended: of {} run(s) there not all have stopped yet; asked again", runs.len());
                return Err(io::Error::new(io::ErrorKind::WouldBlock, "the project's runs there are still stopping"));
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if !self.erase_project(project_id, Some(view))? {
            return Err(project_held());
        }
        if self.read_journal(|j| j.project_roots())?.contains_key(project_id) {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "the project has records here still"));
        }
        if !runs.is_empty() { tracing::warn!("a view a lock ended: {} run(s) there stopped and ended; its records retired", runs.len()); }
        Ok(())
    }
    /// Project `project_id`'s runs without an end in their records.
    fn unfinished(&self, journal: &Journal, project_id: &str) -> io::Result<BTreeSet<RunKey>> {
        let mut ids = journal.private_active_ids(project_id)?;
        ids.extend(self.run_table.active_ids_for_project(project_id));
        Ok(ids.iter().map(|id| self.run_key(id)).collect())
    }
    /// Every record of a project whose folder is gone goes, unless a run of it goes: one whose thread hasn't ended it. The others
    /// can't end, as their records are in the folder, and one in line is sent again if the project comes back. Whether a folder
    /// holds it is looked at here, as they go: one that was put back, or opened where it moved to, keeps them and isn't gone any
    /// more. A view a lock `ended` goes whatever the project is open in since. Answers whether they went.
    fn erase_project(&self, project_id: &str, ended: Option<&Path>) -> io::Result<bool> {
        // Before anything of its other runs is refused, or its folder is asked.
        if self.read_journal(|j| self.unfinished(j, project_id))?.iter().any(|run| self.owns_key(run)) {
            return Ok(false);
        }
        let _retiring = self.enter_retiring_project(project_id);
        self.flush_project(Some(project_id));
        // A folder may never answer, so no lock is held yet. The one it's open in is last: it may have opened there meanwhile.
        let (ran, left) = self.read_journal(|j| Ok((ran_in(j, project_id)?, self.unfinished(j, project_id)?)))?;
        let held = one_holds(&ran, project_id, ended);
        let open = crate::private_io::look(project_id);
        // No run is accepted or starts from here on.
        let owned = self.owned.lock();
        let (went, flush) = self.with_journal_deferred(|j| {
            if self.unfinished(j, project_id)?.iter().any(|run| owned.contains(run) || !left.contains(run)) {
                return Ok(false);
            }
            // Run in another folder or opened anew since it was looked at, it keeps them too.
            let held = held || ran_in(j, project_id)? != ran || (!crate::private_io::forget(project_id, &open) && ended.is_none());
            if !held {
                let removed = self.run_table.remove_project(project_id);
                self.blobs.purge_project(project_id);
                if !removed.is_empty() {
                    let mut triage = self.triage_memory.lock().unwrap_or_else(|e| e.into_inner());
                    for rk in &removed {
                        triage.remove(rk);
                    }
                }
                self.private_roots.lock().unwrap().remove(project_id);
                j.retire_project(project_id)?;
            }
            self.gone.lock().unwrap().remove(project_id);
            Ok(!held)
        })?;
        drop(owned);
        let flushed = self.retired(flush);
        if went {
            let left: Vec<RunKey> = left.into_iter().collect();
            for run in &left {
                self.progress.lock().remove(run);
                self.active.lock().unwrap().remove(run);
                self.run_stops.lock().unwrap().remove(run);
                self.faults.lock().unwrap().remove(run);
                self.unwritten_ends.lock().unwrap().remove(run);
            }
            self.empty_wal();
            if let Some(erased) = self.erased.get() { erased(project_id, &left); }
            // The scheduler still has those in line.
            self.notify_activity();
        }
        flushed.map(|()| went)
    }
    /// Run `key` has ended, or waits in line. Called by its own thread, so a folder that doesn't answer holds up nothing else here, or by
    /// the one that couldn't start that thread. The last run of a project whose folder is gone takes its records with it. Else, if this
    /// one's don't say that it ended or what it waits for, the project is opened anew by who next asks for it, which ends or prepares
    /// again what is left of its runs (`private_io::admit`).
    fn over(&self, key: &RunKey) {
        self.owned.lock().remove(key);
        self.let_go_of(key);
    }
    /// The rest of `over`, once nobody here owns run `key`.
    fn let_go_of(&self, key: &RunKey) {
        self.notify_activity();
        let Some(project) = self.of_project(&key.id) else { return };
        let gone = self.gone.lock().unwrap().contains(&project);
        if gone {
            if let Err(error) = self.erase_project(&project, None) {
                tracing::warn!("a project whose folder is gone keeps its records here: {}", crate::private_io::kind(&error));
            }
        }
        match self.going(&key.id) {
            Ok(None) => (),
            Ok(Some(record)) if record.state == State::Queued && record.waiting_reason.as_deref() != Some(crate::journal::PREPARING) => (),
            Err(error) if error.kind() == io::ErrorKind::NotFound => (),
            _ => crate::private_io::opens_anew(self, &project),
        }
    }
    /// At start: every project journaled here none of whose folders holds it any more is forgotten (cl-1031), as Calcifer
    /// asks when it finds a folder gone and this machine wasn't running to hear it. The journal doesn't say where an encrypted one
    /// is (`private_io::unplaced`), or one without a run here: those are only looked at with `gone`, which tells. A folder may never
    /// answer, so each project is looked at in its own thread.
    pub(crate) fn forget_gone_projects(self: &Arc<Self>, gone: Option<Arc<dyn Fn(&str) -> bool + Send + Sync>>) {
        if self.backend.sealed_vault.is_some() {
            return;
        }
        let projects = match self.read_journal(|j| j.project_roots()) {
            Ok(projects) => projects,
            Err(error) => return tracing::warn!("the projects journaled here could not be read: {error}"),
        };
        for (project, roots) in projects {
            if (roots.is_empty() || roots.iter().any(|root| root.is_relative())) != gone.is_some() { continue; }
            let (engine, gone) = (Arc::clone(self), gone.clone());
            self.threads.add(Some(project.clone()), move || {
                if roots.iter().any(|root| root.is_absolute() && holds_project(root, &project)) || gone.is_some_and(|gone| !gone(&project)) { return; }
                if let Err(error) = engine.forget_project(&project) { tracing::warn!("a project whose folder is gone keeps its records here: {}", crate::private_io::kind(&error)); }
            });
        }
    }
    /// Keeps `objects` from the store's eviction while this machine runs, until the next sweep
    /// judges them again (`Objects::sweep`). Called once the journal names them.
    pub(crate) fn root_objects(&self, objects: &[tensorfs::format::ObjectRef]) -> io::Result<()> {
        match crate::private_io::current() {
            Some(scope) => {
                let store = crate::private_io::store(&scope)?;
                self.roots_of(&scope).lock().unwrap().add(&store, objects)
            }
            None => self.roots.lock().unwrap().add(self.run_store(), objects),
        }
    }
    /// Keeps exactly `objects` from the store's eviction from now on.
    pub(crate) fn reroot_objects(&self, objects: &[tensorfs::format::ObjectRef]) -> io::Result<()> {
        match crate::private_io::current() {
            Some(scope) => {
                let store = crate::private_io::store(&scope)?;
                self.roots_of(&scope).lock().unwrap().reset(&store, objects)?;
            }
            None => self.roots.lock().unwrap().reset(self.run_store(), objects)?,
        }
        // The models of a run that ended may go for others now.
        crate::reclaim::ask_reclaimable();
        Ok(())
    }

    /// Writes a run object (input/output/tree manifest) into the appropriate run store, sealing
    /// it in streaming 64 KiB `CZVB1` frames when encrypted object storage is enabled.
    pub(crate) fn put_run_object(
        &self,
        run: Option<&str>,
        src: impl Read,
        expect: Option<&tensorfs::format::ObjectRef>,
    ) -> io::Result<tensorfs::format::ObjectRef> {
        let scope = match run {
            Some(id) => self.private_storage(id)?,
            None => crate::private_io::current(),
        };
        if scope.is_none() && self.backend.sealed_vault.is_some() {
            return self.active_scope()?.seal_object_stream(src, expect);
        }
        let store = match scope {
            Some(scope) => crate::private_io::store(&scope)?,
            None => self.run_store().clone(),
        };
        crate::storage::put(&store, src, expect)
    }

    /// Reads a run object's plaintext bytes into memory, ALWAYS verifying private-project open
    /// state and sealed-vault unlock state BEFORE checking Engine's tenant-scoped `BlobStore` (`cl-1495`).
    pub(crate) fn read_run_object(
        &self,
        run: Option<&str>,
        object: &tensorfs::format::ObjectRef,
    ) -> io::Result<Vec<u8>> {
        let scope = match run {
            Some(id) => self.private_storage(id)?,
            None => crate::private_io::current(),
        };
        let unlocked = if scope.is_none() && self.backend.sealed_vault.is_some() {
            Some(self.active_scope()?)
        } else {
            None
        };
        if let Some(id) = run {
            if let (Ok(blob_scope), Some(blob_id)) = (
                self.blob_scope_for_run(id),
                crate::blob_store::BlobId::from_digest_str(&object.sha256),
            ) {
                let bk = blob_scope.key(blob_id);
                if self.blobs.is_owned_by(&bk, id) {
                    return self.blobs.read_bytes(&bk);
                }
            }
        }
        if let Some(unlocked) = unlocked {
            return unlocked.open_object(object);
        }
        let store = match scope {
            Some(scope) => crate::private_io::store(&scope)?,
            None => self.run_store().clone(),
        };
        store.read(object).map_err(crate::storage::io_error)
    }

    /// Opens a run object as a [`crate::ephemeral::Part`] for O(1) seekable streaming or staging,
    /// ALWAYS verifying private-project open state and sealed-vault unlock state BEFORE serving
    /// zero-copy from Engine's tenant-scoped `BlobStore` (`cl-1495`).
    pub(crate) fn open_run_part(
        &self,
        run: Option<&str>,
        object: &tensorfs::format::ObjectRef,
    ) -> io::Result<crate::ephemeral::Part> {
        let scope = match run {
            Some(id) => self.private_storage(id)?,
            None => crate::private_io::current(),
        };
        let unlocked = if scope.is_none() && self.backend.sealed_vault.is_some() {
            Some(self.active_scope()?)
        } else {
            None
        };
        if let Some(id) = run {
            if let (Ok(blob_scope), Some(blob_id)) = (
                self.blob_scope_for_run(id),
                crate::blob_store::BlobId::from_digest_str(&object.sha256),
            ) {
                let bk = blob_scope.key(blob_id);
                if self.blobs.is_owned_by(&bk, id) {
                    return self.blobs.open_part(&bk);
                }
            }
        }
        if let Some(unlocked) = unlocked {
            return unlocked.open_object_part(object);
        }
        let store = match scope {
            Some(scope) => crate::private_io::store(&scope)?,
            None => self.run_store().clone(),
        };
        Ok(crate::ephemeral::Part::File(crate::storage::file(&store, object)?))
    }

    /// Gives a run object that is a plain file of its store a second name, `dest`. False for one kept in any other way.
    pub(crate) fn link_run_part(&self, run: &str, object: &tensorfs::format::ObjectRef, dest: &Path) -> io::Result<bool> {
        let scope = self.private_storage(run)?;
        if scope.as_ref().is_some_and(|scope| !scope.ordinary)
            || self.backend.sealed_vault.is_some()
            || !matches!(self.open_run_part(Some(run), object)?, crate::ephemeral::Part::File(_))
        {
            return Ok(false);
        }
        let store = match &scope {
            Some(scope) => crate::private_io::store(scope)?,
            None => self.run_store().clone(),
        };
        std::fs::hard_link(store.own(object).map_err(crate::storage::io_error)?, dest)?;
        if !store.flushes() {
            platform::durable::ordered(&std::fs::File::open(dest)?)?;
        }
        Ok(true)
    }

    /// Opens an opaque client-sealed `CZVB1` blob (`Cozy-Sealed: czvb1`) directly as raw bytes.
    pub(crate) fn open_client_sealed_part(
        &self,
        object: &tensorfs::format::ObjectRef,
    ) -> io::Result<crate::ephemeral::Part> {
        let scope = crate::private_io::current();
        if scope.is_none() && self.backend.sealed_vault.is_some() {
            return self.active_scope()?.open_client_sealed_part(object);
        }
        let store = match scope {
            Some(scope) => crate::private_io::store(&scope)?,
            None => self.run_store().clone(),
        };
        Ok(crate::ephemeral::Part::File(crate::storage::file(&store, object)?))
    }

    pub(crate) fn installation(
        &self,
        actor: &str,
        alias: &str,
    ) -> io::Result<Option<crate::journal::Installation>> {
        if Self::has_packages() {
            let own = self.planned(|at| crate::plans::installation(at, actor, alias))?;
            if own.is_some() { return Ok(own); }
        }
        self.read_journal(|j| j.installation(actor, alias))
    }
    /// Whether the current project has its own packages in it, and their installations too (`plans`), as an encrypted one does.
    fn has_packages() -> bool {
        crate::private_io::current().is_some_and(|project| !project.ordinary)
    }
    pub(crate) fn installation_for_generation(
        &self,
        actor: &str,
        generation: &str,
    ) -> io::Result<Option<crate::journal::Installation>> {
        if Self::has_packages() {
            let own = self.planned(|at| crate::plans::installations(at, actor))?.into_iter().find(|own| own.generation == generation);
            if own.is_some() { return Ok(own); }
        }
        self.read_journal(|j| j.installation_for_generation(actor, generation))
    }
    pub(crate) fn bound_generations(&self) -> io::Result<std::collections::HashSet<String>> {
        if crate::sealed_vault::current_scope().is_none() {
            if let Some(vault) = &self.backend.sealed_vault {
                let mut out = std::collections::HashSet::new();
                for scope_id in vault.unlocked_scopes() {
                    if let Ok(gens) = crate::sealed_vault::within_scope(scope_id, || {
                        self.read_journal(|j| j.bound_generations())
                    }) {
                        out.extend(gens);
                    }
                }
                return Ok(out);
            }
        }
        let mut bound = self.read_journal(|j| j.bound_generations())?;
        if Self::has_packages() { bound.extend(self.planned(crate::plans::generations)?); }
        Ok(bound)
    }
    /// What `actor` installed, by alias. An encrypted project's folder is asked for its own.
    pub(crate) fn installations(&self, actor: &str) -> io::Result<Vec<crate::journal::Installation>> {
        let mut found = self.read_journal(|j| j.installations(actor))?.decoded();
        if Self::has_packages() {
            let own = self.planned(|at| crate::plans::installations(at, actor))?;
            found.retain(|installed| own.iter().all(|own| own.alias != installed.alias));
            found.extend(own);
            found.sort_by(|one, other| one.alias.cmp(&other.alias));
        }
        Ok(found)
    }
    /// Durable journal mutation, on disk when it returns: `journal.sealed` of the active encrypted scope when sealed vaults are
    /// active, else the machine's own journal. That wait for the disk is made with the journal free, and so is every wait for a
    /// project's folder: `f` may run more than once (`private_journal::unit`).
    pub(crate) fn with_journal<T>(&self, f: impl FnMut(&mut Journal) -> io::Result<T>) -> io::Result<T> {
        let (out, flush) = self.with_journal_deferred(f)?;
        flush.wait()?;
        Ok(out)
    }
    /// Coalesced journal mutation for what a machine that lost power could lose and still end or start the run right: progress,
    /// logs, products, telemetry, which executor it has. Seen at once by every reader and kept through any end of this process;
    /// on disk with the next durable mutation, or the sealed vault's next background flush.
    pub(crate) fn with_journal_coalesced<T>(
        &self,
        mut f: impl FnMut(&mut Journal) -> io::Result<T>,
    ) -> io::Result<T> {
        if let Some(vault) = &self.backend.sealed_vault {
            let scope = vault.active_unlocked()?;
            return scope.with_journal_coalesced(f);
        }
        self.backend.sync_writes.fetch_add(1, Ordering::AcqRel);
        crate::private_journal::unit(false, || f(&mut self.local_journal()))
    }
    /// [`Engine::with_journal`] without its last wait, for a step a power loss may take back whole: a project's payloads are on disk
    /// before what names them commits, and that commit follows with the next flush.
    fn with_journal_unwaited<T>(&self, f: impl FnMut(&mut Journal) -> io::Result<T>) -> io::Result<T> {
        if let Some(vault) = &self.backend.sealed_vault {
            return vault.active_unlocked()?.with_journal_coalesced(f);
        }
        self.with_journal_deferred(f).map(|(out, _)| out)
    }
    /// A durable mutation under the caller's locks (e.g. `progress`): once it drops them, it waits for the flush answered.
    fn with_journal_deferred<T>(
        &self,
        mut f: impl FnMut(&mut Journal) -> io::Result<T>,
    ) -> io::Result<(T, JournalFlush)> {
        self.backend.sync_writes.fetch_add(1, Ordering::AcqRel);
        if let Some(vault) = &self.backend.sealed_vault {
            let scope = vault.active_unlocked()?;
            let (out, flush_gen) = scope.with_journal_unflushed(f)?;
            return Ok((out, JournalFlush::Sealed(scope, flush_gen)));
        }
        crate::private_journal::unit(true, || {
            let mut journal = self.local_journal();
            let out = f(&mut journal)?;
            let (durable, commit) = journal.committed();
            Ok((out, JournalFlush::Local(durable, commit)))
        })
    }
    /// Read-only journal query: routes to the active encrypted scope (returning `VaultLockedError`
    /// when locked), or to the dedicated WAL reader on local unencrypted machines.
    /// It has the one connection of all readers, so no project's folder is asked meanwhile: `f` runs again once what it lacks is
    /// here (`private_journal::unit`).
    pub(crate) fn read_journal<T>(&self, f: impl Fn(&Journal) -> io::Result<T>) -> io::Result<T> {
        if let Some(vault) = &self.backend.sealed_vault {
            let scope = vault.active_unlocked()?;
            return scope.read_journal(f);
        }
        crate::private_journal::unit(false, || f(&self.backend.reader.as_ref().expect("local reader").lock().unwrap()))
    }
    /// What only the current project's own database knows, asked with no lock of the machine's held; with no project, `journal`.
    fn ask<T>(&self, project: impl FnOnce(&rusqlite::Connection) -> io::Result<T>, journal: impl Fn(&Journal) -> io::Result<T>) -> io::Result<T> {
        match crate::private_io::current() {
            Some(scope) => crate::project_objects::on(&scope, |connection| project(connection)),
            None => self.read_journal(journal),
        }
    }
    /// What only the current project's own database takes, written with no lock of the machine's held; with no project, `journal`.
    fn put<T>(&self, project: impl FnOnce(&mut rusqlite::Connection) -> io::Result<T>, journal: impl FnMut(&mut Journal) -> io::Result<T>) -> io::Result<T> {
        match crate::private_io::current() {
            Some(scope) => crate::project_objects::on(&scope, project),
            None => self.with_journal(journal),
        }
    }
    /// `read` of what planning left (`plans`), which of a project only a thread that nobody else waits for asks.
    pub(crate) fn planned<T>(&self, read: impl Fn(&rusqlite::Connection) -> rusqlite::Result<T>) -> io::Result<T> {
        if crate::private_io::current().is_some() { crate::private_journal::for_one()?; }
        self.ask(|project| read(project).map_err(crate::project_objects::failed), |j| j.planned(&read))
    }
    /// `write` there, all of it or nothing.
    pub(crate) fn plan_with(&self, write: impl Fn(&rusqlite::Connection) -> rusqlite::Result<()>) -> io::Result<()> {
        let project = |project: &mut rusqlite::Connection| {
            let tx = project.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).map_err(crate::project_objects::failed)?;
            write(&tx).and_then(|()| tx.commit()).map_err(crate::project_objects::failed)
        };
        self.put(project, |j| j.plan_with(&write))
    }
    /// The current project's, or the machine's own, while a run takes object references or unneeded roots are released: one project's
    /// folder may take long, and stops no other's.
    pub(crate) fn hold_objects(&self) -> Custody<'_> {
        let project = crate::private_io::current().map(|scope| scope.project_id);
        let (held, freed) = &self.custody;
        let mut held = freed.wait_while(held.lock().unwrap(), |held| held.contains(&project)).unwrap();
        held.insert(project.clone());
        #[cfg(test)]
        if project.is_none() { crate::private_journal::others_need(1); }
        Custody(self, project)
    }
    pub(crate) fn drop_held_memos(&self, sha256: &str) -> io::Result<usize> {
        self.put(|project| crate::project_objects::drop_naming(project, sha256), |j| j.drop_held_memos(sha256))
    }
    pub(crate) fn bind_object_sealed(&self, actor: &str, object: &tensorfs::format::ObjectRef, client_sealed: bool) -> io::Result<()> {
        let project = |project: &mut rusqlite::Connection| {
            crate::project_objects::bind_with_sealed(project, actor, object, client_sealed)?;
            crate::project_objects::touch(project, object)
        };
        self.put(project, |j| j.bind_object_sealed(actor, object, client_sealed))
    }
    /// Caller MUST hold `self.hold_objects()`, so no run comes to use it between the looks.
    pub(crate) fn delete_object(&self, actor: &str, sha256: &str) -> io::Result<crate::project_objects::DeleteObjectOutcome> {
        let Some(scope) = crate::private_io::current() else { return self.with_journal(|j| j.delete_object(actor, sha256)) };
        let (live, ended) = self.read_journal(|j| j.object_users(actor))?;
        crate::project_objects::on(&scope, |project| crate::project_objects::delete_object(project, actor, sha256, &live, &ended))
    }
    pub(crate) fn create_artifact_lease(&self, id: &str, actor: &str, object: &tensorfs::format::ObjectRef, expires_at_ms: i64, now_ms: i64) -> io::Result<crate::journal::ArtifactLeaseRow> {
        self.put(
            |project| crate::project_objects::create_lease(project, id, actor, object, expires_at_ms, now_ms),
            |j| j.create_artifact_lease(id, actor, object, expires_at_ms, now_ms),
        )
    }
    pub(crate) fn extend_artifact_lease(&self, id: &str, actor: &str, expires_at_ms: i64, now_ms: i64) -> io::Result<Option<crate::journal::ArtifactLeaseRow>> {
        self.put(
            |project| crate::project_objects::extend_lease(project, id, actor, expires_at_ms, now_ms),
            |j| j.extend_artifact_lease(id, actor, expires_at_ms, now_ms),
        )
    }
    /// Caller MUST hold `self.hold_objects()`, so no run comes to use its object between the looks.
    fn delete_lease(&self, id: &str, actor: &str, now_ms: i64) -> io::Result<crate::journal::DeleteLeaseOutcome> {
        use crate::{journal::DeleteLeaseOutcome, project_objects::ProjectLeaseDelete};
        let Some(scope) = crate::private_io::current() else { return self.with_journal(|j| j.delete_artifact_lease(id, actor, now_ms)) };
        let (live, ended) = self.read_journal(|j| Ok((j.unfinished_project_runs(&scope.project_id)?, j.terminal_project_runs_by_actor(&scope.project_id)?)))?;
        Ok(match crate::project_objects::on(&scope, |project| crate::project_objects::delete_lease(project, id, actor, now_ms, &live, &ended))? {
            ProjectLeaseDelete::NotFound => DeleteLeaseOutcome::NotFound,
            ProjectLeaseDelete::Forbidden => DeleteLeaseOutcome::Forbidden,
            ProjectLeaseDelete::Deleted { sha256, released_actors, candidate_objects, owned_uses } => DeleteLeaseOutcome::Deleted {
                sha256,
                native_candidates: self.read_journal(|j| j.native_candidates(&released_actors, &ended))?,
                purged: crate::journal::PurgedExecution { purged: !candidate_objects.is_empty(), execution_ids: vec![], candidate_objects, owned_uses, memos: vec![] },
            },
        })
    }
    pub(crate) fn object_meta(&self, actor: &str, sha256: &str) -> io::Result<Option<(u64, bool)>> {
        self.ask(|project| crate::project_objects::object_meta(project, actor, sha256), |j| j.object_meta(actor, sha256))
    }
    pub(crate) fn object(&self, actor: &str, sha256: &str) -> io::Result<Option<u64>> {
        Ok(self.object_meta(actor, sha256)?.map(|(length, _)| length))
    }
    /// See `Journal::held_memo`.
    pub(crate) fn memo_of(&self, actor: &str, computation: &str) -> io::Result<Option<Vec<u8>>> {
        self.ask(|project| crate::project_objects::held(project, actor, computation), |j| j.held_memo(actor, computation))
    }
    pub(crate) fn artifact_lease(&self, id: &str) -> io::Result<Option<crate::journal::ArtifactLeaseRow>> {
        self.ask(|project| crate::project_objects::get_lease(project, id), |j| j.get_artifact_lease(id))
    }
    pub(crate) fn artifact_leases_by_prefix(&self, prefix: &str) -> io::Result<Vec<(String, String)>> {
        self.ask(|project| crate::project_objects::list_leases_by_prefix(project, prefix), |j| j.list_artifact_leases_by_prefix(prefix))
    }
    /// The objects of the current project's store, or of the machine's own, that something needs now (`Journal::needed_objects`).
    /// A run accepted between the two looks isn't among `live`, but the objects it names count as used by then.
    pub(crate) fn needed_objects(&self, since_ms: i64) -> io::Result<Vec<tensorfs::format::ObjectRef>> {
        let Some(scope) = crate::private_io::current() else { return self.with_journal(|j| j.needed_objects(since_ms)) };
        let live = self.with_journal(|j| j.live_runs(&scope.project_id, since_ms))?;
        crate::project_objects::on(&scope, |project| crate::project_objects::needed(project, since_ms, &live))
    }
    /// `project_objects::forget`, of the project in use. Whether anything is kept for a run that's unfinished or being sent.
    /// Caller MUST hold `self.hold_objects()`, so no run comes to use one between the looks.
    pub(crate) fn forget_objects(&self, scope: &api::machine::LocalPrivateStorage, since_ms: i64, gone: &[String]) -> io::Result<bool> {
        let live = self.with_journal(|j| j.unfinished_project_runs(&scope.project_id))?;
        let used = crate::project_objects::on(scope, |project| crate::project_objects::forget(project, since_ms, gone, &live))?;
        Ok(used || !live.is_empty())
    }
    /// See `Journal::object_releasable`.
    pub(crate) fn object_releasable(&self, sha256: &str, before_ms: i64) -> io::Result<bool> {
        let Some(scope) = crate::private_io::current() else { return self.with_journal(|j| j.object_releasable(sha256, before_ms)) };
        let live = self.with_journal(|j| j.live_runs(&scope.project_id, before_ms))?;
        crate::project_objects::on(&scope, |project| crate::project_objects::releasable(project, sha256, before_ms, &live))
    }
    /// See `Journal::as_it_reads`; `then` has the journal, not its readers' connection.
    #[cfg(test)]
    pub(crate) fn as_it_reads(self: &Arc<Self>, table: &'static str, then: impl FnOnce(&mut Journal) -> io::Result<()> + Send + 'static) {
        let engine = Arc::downgrade(self);
        let then = move || then(&mut engine.upgrade().unwrap().backend.journal.as_ref().unwrap().lock().unwrap()).unwrap();
        self.backend.reader.as_ref().unwrap().lock().unwrap().as_it_reads(table, then);
    }
    pub(crate) fn bind_installation(
        &self,
        record: crate::journal::Installation,
    ) -> io::Result<crate::journal::Installation> {
        let scope = self.current_vault_scope();
        let resource_actor = crate::private_io::resource_key(&record.actor);
        let alias = record.alias.clone();
        // A project's plans first: a break in between costs only those.
        let replaces = || self.installation(&record.actor, &alias).map_or(true, |was| was.is_some_and(|was| record.replaces(&was)));
        let own = Self::has_packages() && record.package.starts_with("local/");
        if !own && crate::private_io::current().is_some() && replaces() {
            self.plan_with(|at| crate::plans::forget(at, &record.actor, &alias))?;
        }
        let saved = if own {
            crate::journal::validate_scope(&record.actor, &record.alias, &record.generation)?;
            self.plan_with(|at| crate::plans::install(at, &record))?;
            record
        } else {
            self.with_journal(|j| j.bind_installation(record.clone()))?
        };
        self.run_table
            .invalidate_preparations_for_installation(scope.as_deref(), &resource_actor, &alias);
        Ok(saved)
    }

    pub(crate) fn remove_installation(
        &self,
        actor: &str,
        alias: &str,
    ) -> io::Result<Option<crate::journal::Installation>> {
        let scope = self.current_vault_scope();
        let resource_actor = crate::private_io::resource_key(actor);
        let mut own = None;
        if Self::has_packages() {
            own = self.planned(|at| crate::plans::installation(at, actor, alias))?;
            self.plan_with(|at| crate::plans::uninstall(at, actor, alias))?;
        } else if crate::private_io::current().is_some() {
            self.plan_with(|at| crate::plans::forget(at, actor, alias))?;
        }
        let gone = match own {
            Some(own) => Some(own),
            None => self.with_journal(|j| j.remove_installation(actor, alias))?,
        };
        if gone.is_some() {
            self.run_table.invalidate_preparations_for_installation(
                scope.as_deref(),
                &resource_actor,
                alias,
            );
            if resource_actor != actor {
                self.run_table.invalidate_preparations_for_installation(
                    scope.as_deref(),
                    actor,
                    alias,
                );
            }
        }
        Ok(gone)
    }

    pub(crate) fn preparation(
        &self,
        actor: &str,
        id: &str,
    ) -> io::Result<Option<crate::journal::Preparation>> {
        let scope = self.current_vault_scope();
        let resource_actor = crate::private_io::resource_key(actor);
        if let Some(cached) =
            self.run_table
                .get_preparation(scope.as_deref(), &resource_actor, id)
        {
            return Ok(Some(cached));
        }
        let found = self.planned(|at| crate::plans::plan(at, actor, id))?;
        if let Some(ref prep) = found {
            let project_id = crate::private_io::current().map(|p| p.project_id);
            self.run_table
                .put_preparation(scope, resource_actor, project_id, prep.clone());
        }
        Ok(found)
    }

    /// What planning run `caller` finds under `name`, and when that was read (`plans::named`).
    pub(crate) fn named(&self, caller: &str, name: &str) -> io::Result<Option<(String, i64)>> {
        match self.lists.named(caller, name) {
            Some(held) => Ok(Some(held)),
            None => self.planned(|at| crate::plans::named(at, name)),
        }
    }

    pub(crate) fn keep_named(&self, caller: &str, name: &str, named: String) -> io::Result<()> {
        if crate::ahead::hidden(caller) {
            self.lists.keep_named(caller, name, &named);
            return Ok(());
        }
        self.plan_with(|at| crate::plans::bind_named(at, name, &named))
    }

    /// `name` reads as `named` from now on. Whether that's new: then no plan made under the old is used again (`Journal::move_catalog`). A
    /// project's name changes after that, as a break in between then costs only plans.
    pub(crate) fn rename(&self, name: &str, named: &str) -> io::Result<bool> {
        let moves = |held: Option<(String, i64)>| held.is_none_or(|(held, _)| held != named);
        if crate::private_io::current().is_none() {
            return self.with_journal(|j| {
                let moved = moves(j.planned(|at| crate::plans::named(at, name))?);
                j.plan_with(|at| crate::plans::bind_named(at, name, named))?;
                if moved { j.move_catalog()?; }
                Ok(moved)
            });
        }
        let moved = moves(self.planned(|at| crate::plans::named(at, name))?);
        if moved { self.with_journal(|j| j.move_catalog())?; }
        self.plan_with(|at| crate::plans::bind_named(at, name, named))?;
        Ok(moved)
    }

    pub(crate) fn bind_preparation(
        &self,
        record: crate::journal::Preparation,
    ) -> io::Result<crate::journal::Preparation> {
        crate::journal::validate_scope(&record.actor, &record.id, &record.installation)?;
        if self.installation(&record.actor, &record.installation)?.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Package installation '{}' is not registered on this machine. Retry the run to reinstall it.", record.installation),
            ));
        }
        self.plan_with(|at| crate::plans::bind(at, &record))?;
        let project_id = crate::private_io::current().map(|p| p.project_id);
        self.run_table.put_preparation(self.current_vault_scope(), crate::private_io::resource_key(&record.actor), project_id, record.clone());
        Ok(record)
    }

    /// The attempt stays with its dispatcher, awaiting a fresh executor; false if a cancel
    /// ended it.
    pub(crate) fn redeliver(&self, id: &str) -> io::Result<bool> {
        let key = self.run_key(id);
        // Its next executor counts anew.
        self.progress.lock().remove(&key);
        if let Some((is_starting, waiters)) = self.run_table.mutate(&key, |live| {
            let record = &mut live.record;
            if !matches!(record.state, State::Starting | State::Running)
                || record.pending_completion.is_some()
            {
                return Err(io::Error::other(
                    "only an active attempt without an outcome is redelivered",
                ));
            }
            record.process = None;
            record.executor = None;
            record.starting_at_ms = crate::machine::lifecycle::now_ms().max(0) as u64;
            record.started_at_ms = 0;
            record.state = if record.cancel_actor.is_some() {
                State::Canceled
            } else {
                State::Starting
            };
            Ok(record.state == State::Starting)
        })? {
            self.notify_activity();
            waiters.fire();
            return Ok(is_starting);
        }
        let record = self.with_journal(|j| j.redeliver(id))?;
        self.notify_activity();
        self.ended(&record);
        Ok(record.state == State::Starting)
    }
    pub(crate) fn wait_for_vram(&self, id: &str, needs: u64) -> io::Result<()> {
        if let Some(((), waiters)) = self.run_table.mutate(&self.run_key(id), |live| live.record.wait_for_vram(needs))? {
            waiters.fire();
        } else {
            let record = self.with_journal(|j| j.wait_for_vram(id, needs))?;
            self.ended(&record);
        }
        self.notify_activity();
        Ok(())
    }
    /// None yet for who asks no folder, if it's in one (`private_journal::for_all`): the run ended since they read it.
    pub(crate) fn public_terminal(&self, id: &str) -> io::Result<Option<Vec<u8>>> {
        self.read_journal(|j| j.public_terminal(id)).or_else(|error| if crate::private_journal::lacks(&error) { Ok(None) } else { Err(error) })
    }
    /// The same, for who goes by it: once it's on the disk, which may have refused it.
    pub(crate) fn kept_outcome(&self, id: &str) -> io::Result<Option<Vec<u8>>> {
        let (held, key) = (self.public_terminal(id)?, self.run_key(id));
        let unsure = || self.unsure_outcomes.lock().unwrap();
        if held.is_some() && (self.unsure_since_start.load(Ordering::Acquire) || unsure().contains(&key)) {
            self.with_journal(|_| Ok(()))?;
            self.unsure_since_start.store(false, Ordering::Release);
            unsure().remove(&key);
        }
        Ok(held)
    }
    /// Not waited for: until the run's end is on disk, and this with it, a power loss fails the run anyway.
    pub(crate) fn bind_native_output_for(
        &self,
        execution_id: &str,
        actor: &str,
        owner: &str,
        source: &[u8],
    ) -> io::Result<()> {
        self.with_journal_unwaited(|j| j.bind_native_output_for(execution_id, actor, owner, source))
    }
    /// Journal one product. `decide` sees the run's earlier products and returns the product
    /// to append, or `None` when it would change nothing (sequence 0).
    pub(crate) fn append_product(
        &self,
        id: &str,
        decide: impl Fn(&[crate::journal::StoredProduct]) -> io::Result<Option<Vec<u8>>>,
    ) -> io::Result<u64> {
        let key = self.run_key(id);
        let sequence = crate::private_journal::unit(false, || {
            let progress = self.progress.lock();
            self.with_journal_coalesced(|journal| {
                let Some(product) = decide(&journal.products(id, 0)?)? else {
                    return Ok(0);
                };
                journal.append_product(id, progress.get(&key), &product)
            })
        })?;
        if sequence > 0 {
            self.notify_observed();
        }
        Ok(sequence)
    }
    /// A line the machine writes to the run's log (`{"level", "text"}`).
    pub(crate) fn append_log(&self, id: &str, level: &str, text: &str) -> io::Result<u64> {
        self.append_line(id, serde_json::json!({"level": level, "text": text}))
    }
    /// A warning the machine says of run `id` itself, by its stable `code` (`slowed`): its controller keeps it among the
    /// run's warnings.
    pub(crate) fn append_coded_warning(&self, id: &str, code: &str, text: &str) -> io::Result<u64> {
        self.append_line(id, serde_json::json!({"level": "warning", "text": text, "code": code}))
    }
    /// A run in memory only keeps none.
    fn append_line(&self, id: &str, line: serde_json::Value) -> io::Result<u64> {
        let key = self.run_key(id);
        if self.run_table.is_ephemeral_child(&key) {
            return Ok(0);
        }
        let private = self.private_storage(id).ok().flatten();
        let project_id = private.as_ref().map(|p| p.project_id.clone());
        let seq = self.run_table.next_log_seq(&key, project_id);
        self.later(key, private, What::Log(serde_json::to_vec(&line)?));
        self.notify_observed();
        Ok(seq)
    }
    /// The machine's warning for a run (its precision, its SDK), on its root run's log as its
    /// package's lines are: a call's leads with its function, since only the root's log
    /// reaches its follower and `run watch`.
    /// `id`'s success is held for no later call, nor is that of any memoized run that called it:
    /// whether that is news for `id`.
    pub(crate) fn unmemoize(&self, id: &str, why: &str) -> io::Result<bool> {
        let key = self.run_key(id);
        if self.run_table.contains(&key) {
            let mut cur = id.to_owned();
            let mut first_news = None;
            while !cur.is_empty() {
                let ck = self.run_key(&cur);
                if let Some(((news, parent), waiters)) = self.run_table.mutate(&ck, |live| {
                    let record = &mut live.record;
                    let held = !record.memo.computation.is_empty() && !record.memo.memoized;
                    if held {
                        record.memo.computation.clear();
                        record.memo.unmemoized = why.to_owned();
                    }
                    Ok((held, record.invocation.parent.clone()))
                })? {
                    waiters.fire();
                    if first_news.is_none() {
                        first_news = Some(news);
                    }
                    cur = parent;
                } else {
                    let (news, parent) = self.with_journal(|j| j.unmemoize(&cur, why))?;
                    if first_news.is_none() {
                        first_news = Some(news);
                    }
                    cur = parent;
                }
            }
            return Ok(first_news.unwrap_or(false));
        }
        self.with_journal(|journal| {
            let (first, mut parent) = journal.unmemoize(id, why)?;
            while !parent.is_empty() {
                parent = journal.unmemoize(&parent, why)?.1;
            }
            Ok(first)
        })
    }

    pub(crate) fn append_warning(&self, id: &str, text: &str) -> io::Result<u64> {
        let record = self.get(id)?;
        match record.invocation.root.as_str() {
            "" => self.append_log(id, "warning", text),
            root => self.append_log(root, "warning", &format!("{}: {text}", record.invocation.entrypoint)),
        }
    }
    /// One line a run's package logged (`Telemetry.log`), on its root run's log, the one
    /// `run watch` displays: a call's lines lead with its function. A line keeps at most
    /// `PACKAGE_LOG_LINE` bytes of text; past the root log's bound the first line becomes one
    /// notice and later ones are dropped (`Journal::append_package_log`).
    pub(crate) fn append_package_log(&self, id: &str, level: &str, text: &str) -> io::Result<()> {
        let scope = self.current_vault_scope();
        let record = self.get(id)?;
        let (root, text) = match record.invocation.root.as_str() {
            "" => (id.to_owned(), text.to_string()),
            root => (root.to_owned(), format!("{}: {text}", record.invocation.entrypoint)),
        };
        let root_key = RunKey::new(scope, &root);
        if self.run_table.is_ephemeral_child(&root_key) {
            return Ok(());
        }
        let text = bounded(&text, PACKAGE_LOG_LINE);
        let line = serde_json::to_vec(&serde_json::json!({"level": level, "text": text}))?;
        self.later(root_key, record.invocation.local_private, What::PackageLog(line));
        self.notify_observed();
        Ok(())
    }
    /// A root's GPU allocation changed: a `gpu` entry in its log (`gpu_service::note_gpus`).
    /// See `Journal::fetched`.
    pub(crate) fn fetched(&self, id: &str, from: u64, to: u64) -> io::Result<()> {
        let key = self.run_key(id);
        if let Some(((), waiters)) = self.run_table.mutate(&key, |live| {
            if !live.record.state.terminal() {
                live.record.fetched = Some((from, to));
            }
            Ok(())
        })? {
            waiters.fire();
            return Ok(());
        }
        self.with_journal_coalesced(|j| j.fetched(id, from, to))
    }
    /// See `Journal::set_width`.
    pub(crate) fn set_width(&self, id: &str, width: u32) -> io::Result<()> {
        let key = self.run_key(id);
        if let Some(((), waiters)) = self.run_table.mutate(&key, |live| {
            if !live.record.state.terminal() && live.record.width != width {
                live.record.width = width;
            }
            Ok(())
        })? {
            waiters.fire();
            return Ok(());
        }
        self.with_journal_coalesced(|j| j.set_width(id, width))
    }
    /// See `Journal::needs`.
    pub(crate) fn needs(&self, id: &str, account: crate::journal::Account) -> io::Result<()> {
        let key = self.run_key(id);
        if let Some(((), waiters)) = self.run_table.mutate(&key, |live| {
            if !live.record.state.terminal() && (live.record.needs.is_none() || account.unagreed) {
                live.record.needs = Some(account);
            }
            Ok(())
        })? {
            waiters.fire();
            return Ok(());
        }
        self.with_journal_coalesced(|j| j.needs(id, account))
    }
    /// See `Journal::size`.
    pub(crate) fn size(&self, id: &str, size: api::machine::JobSize) -> io::Result<()> {
        let key = self.run_key(id);
        if let Some(((), waiters)) = self.run_table.mutate(&key, |live| {
            if !live.record.state.terminal() && live.record.size.is_none() {
                (live.record.sized, live.record.size) = (size.declared, Some(size.clone()));
            }
            Ok(())
        })? {
            waiters.fire();
            return Ok(());
        }
        self.with_journal_coalesced(|j| j.size(id, size.clone()))
    }
    pub(crate) fn append_gpu(&self, id: &str, entry: &serde_json::Value) -> io::Result<u64> {
        let key = self.run_key(id);
        if self.run_table.is_ephemeral_child(&key) {
            return Ok(0);
        }
        let line = serde_json::to_vec(entry)?;
        let private = self.private_storage(id).ok().flatten();
        let project_id = private.as_ref().map(|p| p.project_id.clone());
        let seq = self.run_table.next_log_seq(&key, project_id);
        self.later(key, private, What::Log(line));
        self.notify_observed();
        Ok(seq)
    }
    /// A call of the run applied its attention pin (its executor said so).
    /// For ephemeral children, routes the marker asynchronously to the durable root run so
    /// `warn_unapplied_attention` never emits a false warning on root completion (`cl-1495`).
    pub(crate) fn apply_attention(&self, id: &str) -> io::Result<()> {
        let key = self.run_key(id);
        if let Some(live) = self.run_table.get(&key) {
            let root = if live.invocation.root.is_empty() {
                id.to_owned()
            } else {
                live.invocation.root.clone()
            };
            let root_key = self.run_key(&root);
            if !root.is_empty() && !self.run_table.is_ephemeral_child(&root_key) {
                self.later(root_key, live.invocation.local_private, What::Attention);
            }
            return Ok(());
        }
        self.with_journal_coalesced(|j| j.apply_attention(id))
    }
    /// What is stored of run `id` after sequence `after`: its outputs, its settled calls and its log lines. Who wants those too that
    /// are yet to be written flushes first (`flush_here`); a run that has ended has none.
    pub(crate) fn history(&self, id: &str, after: u64) -> io::Result<[Vec<crate::journal::StoredProduct>; 3]> {
        let key = self.run_key(id);
        if self.run_table.is_ephemeral_child(&key) {
            return Ok([vec![], self.run_table.call_events(&key).unwrap_or_default(), vec![]]);
        }
        self.read_journal(|j| Ok([j.products(id, after)?, j.calls(id, after)?, j.logs(id, after)?]))
    }
    #[cfg(test)]
    pub(crate) fn logs(&self, id: &str) -> io::Result<Vec<crate::journal::StoredProduct>> {
        self.backend.write_records(&self.run_key(id));
        self.history(id, 0).map(|[_, _, logs]| logs)
    }
    /// A settled call of the run (`call` names it), recorded in the run's log once.
    /// Keeps the event in `RunTable` for fast duplicate suppression and flushes to SQLite
    /// asynchronously for top-level roots (`cl-1495`).
    pub(crate) fn append_call(&self, id: &str, call: &str, body: &[u8]) -> io::Result<Option<u64>> {
        let key = self.run_key(id);
        let private = self.private_storage(id).ok().flatten();
        let project_id = private.as_ref().map(|p| p.project_id.clone());
        let Some(seq) = self
            .run_table
            .append_call_event(&key, call, body.to_vec(), project_id)
        else {
            return Ok(None);
        };
        if !self.run_table.is_ephemeral_child(&key) {
            let what = What::Call { child: call.to_owned(), body: body.to_vec() };
            self.later(key, private, what);
        }
        self.notify_observed();
        Ok(Some(seq))
    }
    #[cfg(test)]
    pub(crate) fn calls(&self, id: &str) -> io::Result<Vec<crate::journal::StoredProduct>> {
        self.backend.write_records(&self.run_key(id));
        self.history(id, 0).map(|[_, calls, _]| calls)
    }
    pub(crate) fn commit_public_terminal(
        &self,
        id: &str,
        events: Vec<u8>,
    ) -> io::Result<Vec<u8>> {
        // Final user output persistence is synchronously durable (`cl-1495`).
        self.backend.write_records(&self.run_key(id));
        let artifact_paths: Vec<String> = self
            .get(id)
            .ok()
            .and_then(|r| r.result)
            .map(|res| res.artifacts.into_iter().map(|a| a.path).collect())
            .unwrap_or_default();
        let key = self.run_key(id);
        self.unsure_outcomes.lock().unwrap().insert(key.clone());
        let committed = self.with_journal(|j| j.commit_public_terminal(id, events.clone()));
        if !committed.as_ref().is_err_and(crate::journal::unwritten) {
            self.unsure_outcomes.lock().unwrap().remove(&key);
        }
        let committed = committed?;
        // Once the public terminal is committed, every output has been retained in the object
        // store; unlink `results/` copies immediately instead of waiting for `reclaim::sweep`.
        if self.private_storage(id).ok().flatten().is_none() && self.backend.sealed_vault.is_some() {
            if let Ok(scope) = self.active_scope() {
                for rel in artifact_paths {
                    let _ = fs::remove_file(scope.result_path(&rel));
                }
            }
        } else if let Ok(root) = self.custody_root(id) {
            let dir = root.join("results").join(id);
            if let Err(error) = fs::remove_dir_all(&dir) {
                if error.kind() != io::ErrorKind::NotFound {
                    crate::private_io::failed(self, id, "result copies were not removed immediately", &error);
                }
            }
        }
        Ok(committed)
    }

    /// See `Journal::accept_runs`: one admission, which the dispatcher sees whole.
    pub(crate) fn accept_runs(&self, actor: &str, runs: Vec<crate::journal::Accepting<'_>>, synced: bool) -> io::Result<Vec<io::Result<(Execution, bool)>>> {
        let began = std::time::Instant::now();
        let accept = |journal: &mut Journal| {
            // What an acceptance waited for, said when it was long (cl-1123): another's hold of the journal, or the disk (`Journal`).
            if began.elapsed() > std::time::Duration::from_millis(100) {
                tracing::info!("an acceptance waited {} ms for the journal's lock", began.elapsed().as_millis());
            }
            journal.accept_runs(actor, runs.clone())
        };
        let scope = self.current_vault_scope();
        let (accepted, flush) = crate::private_journal::unit(synced, || {
            let mut owned = self.owned.lock();
            let taken = if synced { self.with_journal_deferred(accept)? } else { (self.with_journal_coalesced(accept)?, JournalFlush::Done) };
            let new = taken.0.iter().flatten().filter(|(_, new)| *new);
            owned.extend(new.map(|(record, _)| RunKey::new(scope.clone(), &record.id)));
            Ok(taken)
        })?;
        if let Some(vault) = &self.backend.sealed_vault {
            if let Some(scope_id) = crate::sealed_vault::current_scope() {
                for (record, _) in accepted.iter().flatten() {
                    if let Some(sub) = record.submission.as_ref() {
                        let stored = crate::journal::stored_id(
                            record.invocation.local_private.as_ref(),
                            &sub.request_id,
                        );
                        vault.register_run(&scope_id, &sub.actor, &stored);
                    }
                }
            }
        }
        flush.wait_or_say("an acceptance");
        self.notify_activity();
        Ok(accepted)
    }

    /// The preparing run names its code and models and becomes dispatchable, or completes with
    /// the memoized result that answered it (`answer`). Mutates `RunTable` directly in memory with
    /// zero synchronous SQLite `fsync`s (`cl-1495`).
    pub(crate) fn bind_prepared(
        &self,
        id: &str,
        invocation: Invocation,
        preparation: &str,
        memo: CallMemo,
        answer: Option<ResultRecord>,
    ) -> io::Result<Execution> {
        let key = self.run_key(id);
        let (mut owned, mut progress) = (self.owned.lock(), self.progress.lock());
        if let Some(((), bound, waiters)) = self.run_table.mutate_to(&key, |live| {
            let record = &mut live.record;
            if record.state != State::Queued
                || record.waiting_reason.as_deref() != Some(crate::journal::PREPARING)
            {
                return Ok(());
            }
            let (root, family) = (
                std::mem::take(&mut record.invocation.root),
                std::mem::take(&mut record.invocation.family),
            );
            let local_private = record.invocation.local_private.clone();
            if invocation.local_private.as_ref().is_some_and(|scope| {
                local_private
                    .as_ref()
                    .is_none_or(|parent| parent.project_id != scope.project_id)
            }) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "A prepared model plan cannot be moved to a different private workspace.",
                ));
            }
            record.invocation = Invocation {
                root,
                family,
                local_private,
                ..invocation.clone()
            };
            if let Some(submission) = record.submission.as_mut() {
                submission.preparation_id = preparation.into();
            }
            record.waiting_reason = None;
            record.memo = memo.clone();
            if let Some(result) = answer.clone() {
                record.state = State::Completed;
                record.result = Some(result);
            }
            Ok(())
        }, Execution::clone)? {
            if let Some(held) = progress.remove(&key).and_then(|held| held.bound(&bound)) {
                progress.insert(key.clone(), held);
            }
            owned.remove(&key);
            drop((progress, owned));
            self.notify_activity();
            waiters.fire();
            return Ok(bound);
        }
        drop((progress, owned));
        let (record, flush) = crate::private_journal::unit(true, || {
            let (mut owned, mut progress) = (self.owned.lock(), self.progress.lock());
            // Other runs need these locks, so this waits for no other program with them.
            let bind = |j: &mut Journal| j.at_once(|j| j.bind_prepared(id, invocation.clone(), preparation, memo.clone(), answer.clone()));
            // Bound to start later, a power loss has it prepared again: its start is what waits for the disk.
            let result = if answer.is_some() { self.with_journal_deferred(bind) } else { self.with_journal_unwaited(bind).map(|bound| (bound, JournalFlush::Done)) };
            let (record, flush) = match result {
                Ok((bound, token)) => (Ok(bound), token),
                // Its preparation goes on, and asks again (`Service::bind_prepared`). Nothing changed, so nobody is woken.
                Err(err) if crate::journal::unwritten(&err) || crate::private_journal::lacks(&err) => return Err(err),
                Err(err) => (Err(err), JournalFlush::Done),
            };
            let held = progress.remove(&key);
            if let Some(held) = record.as_ref().ok().and_then(|bound| held?.bound(bound)) {
                progress.insert(key.clone(), held);
            }
            owned.remove(&key);
            Ok((record, flush))
        })?;
        flush.wait_or_say("what a run was bound to");
        self.notify_activity();
        if let Ok(record) = &record {
            self.ended(record);
        }
        record
    }

    /// The preparing runs a restart interrupted, with their signers and specs, now this
    /// machine's to prepare again.
    pub(crate) fn interrupted(&self) -> io::Result<Vec<(String, String, Vec<u8>)>> {
        self.interrupted_for(None)
    }

    /// Reserve only this workspace's interrupted preparations. Selection and reservation share
    /// one lock so concurrent registration probes cannot start duplicate preparation threads. What each asked for is in the project's
    /// folder, which may take long, so that is read without the lock.
    pub(crate) fn interrupted_for(&self, project_id: Option<&str>) -> io::Result<Vec<(String, String, Vec<u8>)>> {
        let scope = self.current_vault_scope();
        let key = |id: &str| RunKey::new(scope.clone(), id);
        let ids: Vec<String> = {
            let mut owned = self.owned.lock();
            let mut ids = self.read_journal(|j| j.interrupted_ids(project_id))?;
            let ended = self.unwritten_ends.lock().unwrap();
            ids.retain(|id| !owned.contains(&key(id)) && !ended.contains_key(&key(id)));
            owned.extend(ids.iter().map(|id| key(id)));
            ids
        };
        let runs = self.read_journal(|j| j.interrupted(&ids));
        // One that was canceled meanwhile, or can't be read, is nobody's again.
        let read: HashSet<&str> = runs.iter().flatten().map(|(id, _, _)| id.as_str()).collect();
        let mut owned = self.owned.lock();
        for id in ids.iter().filter(|id| !read.contains(id.as_str())) { owned.remove(&key(id)); }
        drop(owned);
        runs
    }

    /// The child preparations a restart interrupted in `project_id`, which just opened, end (`Journal::interrupt_preparations`).
    pub(crate) fn interrupt_preparations(&self, project_id: &str) -> io::Result<()> {
        let scope = self.current_vault_scope();
        crate::private_journal::unit(true, || {
            let owned = self.owned.lock();
            self.with_journal(|j| j.interrupt_preparations(Some(project_id), |id| owned.contains(&RunKey::new(scope.clone(), id))))
        })?;
        self.mark_reconcile_needed(Some(project_id));
        Ok(())
    }

    /// Whether run `id`, which computed nothing, prepares again (`Journal::prepare_again`). Asked of every run sent, so no
    /// flush is waited for: what a power loss undoes is asked again.
    pub(crate) fn prepare_again(&self, id: &str) -> io::Result<bool> {
        let again = self.with_journal_coalesced(|j| j.prepare_again(id))?;
        if again {
            self.notify_activity();
        }
        Ok(again)
    }

    /// Whether run `id` is to be prepared and nothing here does that.
    pub(crate) fn left_preparing(&self, id: &str) -> bool {
        let preparing = |run: Option<Execution>| run.is_some_and(|run| run.state == State::Queued && run.waiting_reason.as_deref() == Some(crate::journal::PREPARING));
        !self.owns_key(&self.run_key(id)) && self.going(id).is_ok_and(preparing)
    }

    /// A preparing run waits, `needs_access`, for its sender to send it again with its access: a restart interrupted it and the access
    /// stayed off this machine's disk, or it lacks a model and came with none. Whoever sees that may send it again at once, so it's let go
    /// of in the same step: what prepares it then is another's, its stop included. One canceled before stays canceled.
    pub(crate) fn park(&self, id: &str) -> io::Result<()> {
        let key = self.run_key(id);
        let flush = crate::private_journal::unit(true, || {
            let mut preparations = self.preparations.lock().unwrap();
            let (mut owned, mut progress) = (self.owned.lock(), self.progress.lock());
            let (_, flush) = self.with_journal_deferred(|j| j.park(id))?;
            preparations.remove(&key);
            owned.remove(&key);
            progress.remove(&key);
            Ok(flush)
        })?;
        // Whoever sent it may have it by now, so there's no way back.
        if let Err(error) = flush.wait() {
            tracing::warn!("that a run waits for its access isn't on the disk yet: {}", crate::private_io::kind(&error));
        }
        crate::held_models::changed();
        self.let_go_of(&key);
        Ok(())
    }

    /// Run `id` prepares again if it waited `needs_access` (one sender of its access wins).
    pub(crate) fn unpark(&self, id: &str) -> io::Result<bool> {
        let key = self.run_key(id);
        if self.run_table.contains(&key) {
            return Ok(false);
        }
        let unparked = crate::private_journal::unit(true, || {
            let mut owned = self.owned.lock();
            let unparked = self.with_journal(|j| j.unpark(id))?;
            if unparked {
                owned.insert(key.clone());
            }
            Ok(unparked)
        })?;
        self.notify_activity();
        Ok(unparked)
    }

    /// The preparing run ends undispatched (warm success or preparation failure).
    pub(crate) fn end_preparation(&self, id: &str, outcome: Outcome) -> io::Result<Execution> {
        let key = self.run_key(id);
        if let Some((record, waiters)) = self.run_table.mutate(&key, |live| {
            let record = &mut live.record;
            if record.state != State::Queued
                || record.waiting_reason.as_deref() != Some(crate::journal::PREPARING)
            {
                return Ok(record.clone());
            }
            match outcome.clone() {
                Outcome::Completed(result) => {
                    record.state = State::Completed;
                    record.result = Some(result);
                }
                Outcome::Failed(reason) => {
                    record.state = State::Failed;
                    record.failure = Some(reason.encode());
                }
                Outcome::Canceled => record.state = State::Canceled,
            }
            record.waiting_reason = None;
            Ok(record.clone())
        })? {
            self.end_observation(id);
            waiters.fire();
            return Ok(record);
        }
        let record = self.write_preparation_end(id, outcome).inspect(|record| self.ended(record));
        self.end_observation(id);
        record
    }

    fn write_preparation_end(&self, id: &str, outcome: Outcome) -> io::Result<Execution> {
        let key = self.run_key(id);
        let written = self.with_journal(|j| j.end_preparation(id, outcome.clone()));
        if written.as_ref().is_ok_and(|rec| rec.state.terminal()) {
            self.run_table.evict_flushed_top_level(&key);
        }
        self.keep_end(&key, outcome, vec![], written)
    }

    /// Run `id` can't be taken up now, and stays for its project's next opening, or the next start.
    pub(crate) fn leave(&self, id: &str) {
        let key = self.run_key(id);
        if let Some(held) = self.progress.lock().get_mut(&key) {
            held.silence();
        }
        self.owned.lock().remove(&key);
        self.notify_activity();
    }

    pub(crate) fn end_observation(&self, id: &str) {
        let key = self.run_key(id);
        self.progress.lock().remove(&key);
        crate::held_models::changed();
        self.over(&key);
    }

    pub(crate) fn get_public(&self, actor: Option<&str>, request_id: &str) -> io::Result<Execution> {
        let scope = self.current_vault_scope();
        let owned = self.owned.shown();
        let progress = self.progress.shown();
        let stored = crate::journal::stored_id(crate::private_io::current().as_ref(), request_id);
        if let Some(mut record) =
            self.run_table
                .get_public(scope.as_deref(), actor, &stored)
        {
            overlay_observation(scope.as_deref(), &mut record, &owned, &progress);
            return Ok(record);
        }
        let mut record = self.read_journal(|j| j.get_public(actor, request_id))?;
        overlay_observation(scope.as_deref(), &mut record, &owned, &progress);
        Ok(record)
    }

    pub(crate) fn actor_page(
        &self,
        actor: Option<&str>,
        after: u64,
        before: u64,
        newest: bool,
        states: &[String],
        limit: usize,
    ) -> io::Result<Vec<Execution>> {
        self.flush_here();
        self.select(|journal| journal.actor_page(actor, after, before, newest, states, limit))
    }
    /// See `Journal::jobs`.
    pub(crate) fn jobs(&self, since: i64) -> io::Result<(bool, i64)> {
        if crate::sealed_vault::current_scope().is_none() {
            if let Some(vault) = &self.backend.sealed_vault {
                let mut working = false;
                let mut ended = since;
                for scope_id in vault.unlocked_scopes() {
                    if self.run_table.has_job_in_scope(Some(scope_id.as_str())) {
                        working = true;
                    }
                    if let Ok((w, e)) = crate::sealed_vault::within_scope(scope_id.clone(), || {
                        self.read_journal(|j| j.jobs(since))
                    }) {
                        working |= w;
                        ended = ended.max(e);
                    }
                }
                return Ok((working, ended));
            }
        }
        let scope = self.current_vault_scope();
        let (journal_working, ended) = self.read_journal(|j| j.jobs(since))?;
        Ok((
            journal_working || self.run_table.has_job_in_scope(scope.as_deref()),
            ended,
        ))
    }
    /// Whether this machine run supervises `key`.
    pub(crate) fn owns_key(&self, key: &RunKey) -> bool {
        self.owned.lock().contains(key)
    }

    /// See `Journal::fail_unstarted`.
    pub(crate) fn fail_unstarted(&self, id: &str, code: &str, reason: impl Into<String>) -> io::Result<Execution> {
        self.fail_as(id, crate::journal::Failure::machine(code, reason))
    }
    fn fail_as(&self, id: &str, failure: crate::journal::Failure) -> io::Result<Execution> {
        let key = self.run_key(id);
        if let Some((record, waiters)) = self.run_table.mutate(&key, |live| {
            let record = &mut live.record;
            if !matches!(record.state, State::Queued | State::Starting) {
                return Ok(record.clone());
            }
            record.process = None;
            record.waiting_reason = None;
            record.state = if record.cancel_actor.is_some() {
                State::Canceled
            } else {
                record.failure = Some(failure.clone().encode());
                State::Failed
            };
            Ok(record.clone())
        })? {
            self.notify_activity();
            waiters.fire();
            return Ok(record);
        }
        let (record, flush) = self.with_journal_deferred(|j| j.fail_unstarted(id, failure.clone()))?;
        let flushed = flush.wait();
        if record.state.terminal() {
            self.run_table.evict_flushed_top_level(&key);
        }
        self.notify_activity();
        self.ended(&record);
        flushed.map(|()| record)
    }

    /// Every run ready to dispatch, by its root's acceptance, then its own.
    pub(crate) fn ready(&self) -> io::Result<Vec<Execution>> {
        if crate::sealed_vault::current_scope().is_none() {
            if let Some(vault) = &self.backend.sealed_vault {
                let mut out = Vec::new();
                for scope_id in vault.unlocked_scopes() {
                    if let Ok(records) = crate::sealed_vault::within_scope(scope_id, || {
                        self.ready_in_current_scope()
                    }) {
                        out.extend(records);
                    }
                }
                return Ok(out);
            }
        }
        self.ready_in_current_scope()
    }
    fn ready_in_current_scope(&self) -> io::Result<Vec<Execution>> {
        let scope = self.current_vault_scope();
        let mut out = self.run_table.ready_in_scope(scope.as_deref());
        let from_journal = self.read_journal(|j| j.ready())?;
        for rec in from_journal {
            let key = RunKey::new(scope.clone(), &rec.id);
            if !self.run_table.contains(&key) && !self.ended_unwritten(&key) {
                out.push(rec);
            }
        }
        out.sort_by_key(|r| (r.root_seq(), r.id.parse::<u64>().unwrap_or(u64::MAX)));
        Ok(out)
    }
    pub(crate) fn gpu_births_after(
        &self,
        after: u64,
        limit: usize,
    ) -> io::Result<Vec<(u64, Birth)>> {
        if crate::sealed_vault::current_scope().is_none() {
            if let Some(vault) = &self.backend.sealed_vault {
                let mut out = Vec::new();
                for scope_id in vault.unlocked_scopes() {
                    if let Ok(page) = crate::sealed_vault::within_scope(scope_id, || {
                        self.read_journal(|j| j.gpu_births_after(after, limit))
                    }) {
                        out.extend(page);
                    }
                }
                out.truncate(limit);
                return Ok(out);
            }
        }
        self.read_journal(|j| j.gpu_births_after(after, limit))
    }
    /// See `Journal::waited`.
    pub(crate) fn waited(&self, record: &crate::journal::Execution) -> io::Result<u64> {
        self.read_journal(|j| j.waited(record))
    }
    /// See `Journal::run_times`.
    pub(crate) fn run_times(&self, function: &str, limit: usize, memory_limit_bytes: u64) -> io::Result<Vec<crate::journal::RunTime>> {
        self.read_journal(|j| j.run_times(function, limit, memory_limit_bytes))
    }
    pub(crate) fn all_run_times(&self, limit: usize, memory_limit_bytes: u64) -> io::Result<Vec<api::machine::Timed>> {
        self.read_journal(|j| j.all_run_times(limit, memory_limit_bytes))
    }
    pub(crate) fn record_reads(&self, caller: &str, function: &str, reads: &[crate::journal::FunctionRead]) -> io::Result<()> {
        if crate::ahead::hidden(caller) {
            self.lists.record_reads(function, reads);
            return Ok(());
        }
        self.with_journal_coalesced(|j| j.record_reads(function, reads))?;
        self.lists.wrote_reads(function, reads);
        Ok(())
    }
    pub(crate) fn function_reads(&self) -> io::Result<Vec<(String, crate::journal::FunctionRead)>> {
        Ok(self.lists.with_reads(self.read_journal(|j| j.function_reads())?))
    }
    pub(crate) fn nonterminal(&self, limit: usize) -> io::Result<Vec<Execution>> {
        let scope = self.current_vault_scope();
        let owned = self.owned.shown();
        let progress = self.progress.shown();
        let mut records = self.run_table.nonterminal_in_scope(scope.as_deref());
        let from_journal = self.read_journal(|j| j.nonterminal(limit))?;
        for rec in from_journal {
            if !self.run_table.contains(&RunKey::new(scope.clone(), &rec.id)) {
                records.push(rec);
            }
        }
        records.truncate(limit);
        for record in &mut records {
            overlay_observation(scope.as_deref(), record, &owned, &progress);
        }
        Ok(records)
    }
    pub(crate) fn active(&self, limit: usize) -> io::Result<Vec<Execution>> {
        if crate::sealed_vault::current_scope().is_none() {
            if let Some(vault) = &self.backend.sealed_vault {
                let mut out = Vec::new();
                for scope_id in vault.unlocked_scopes() {
                    if let Ok(records) = crate::sealed_vault::within_scope(scope_id, || {
                        self.active_in_current_scope(limit)
                    }) {
                        out.extend(records);
                    }
                }
                out.truncate(limit);
                return Ok(out);
            }
        }
        self.active_in_current_scope(limit)
    }
    fn active_in_current_scope(&self, limit: usize) -> io::Result<Vec<Execution>> {
        let scope = self.current_vault_scope();
        let owned = self.owned.shown();
        let progress = self.progress.shown();
        let mut records = self.run_table.active_in_scope(scope.as_deref());
        let from_journal = self.read_journal(|j| j.active(limit))?;
        for rec in from_journal {
            if !self.run_table.contains(&RunKey::new(scope.clone(), &rec.id)) {
                records.push(rec);
            }
        }
        records.truncate(limit);
        for record in &mut records {
            overlay_observation(scope.as_deref(), record, &owned, &progress);
        }
        Ok(records)
    }

    /// Active (`Starting | Running`) runs across the machine for runtime-update draining
    /// (`Updates::running`).
    ///
    /// - On unscoped engines: returns caller IDs from the local SQLite journal plus any active
    ///   in-memory `RunTable` runs (`cl-1495`) not already covered by an active parent/root; a
    ///   project's run (`local_private`) is a placeholder too.
    /// - On sealed-vault engines (`zero_trace || encrypt_objects == Ephemeral`): aggregates active
    ///   runs across every unlocked vault scope's in-memory SQLite journal and `RunTable` without
    ///   ever reading or returning raw `request_id`s, `scope_id`s, `project_id`s, or package names,
    ///   emitting only opaque positional placeholders (`"sealed:1"`, `"sealed:2"`, ...).
    pub(crate) fn started_for_drain(&self) -> Vec<String> {
        // A claim made before the hold on new runs (`held`) is in its journal once this lock is free.
        drop(self.owned.lock());
        if let Some(vault) = &self.backend.sealed_vault {
            let mut active_by_scope: HashMap<Option<String>, HashSet<String>> = HashMap::new();
            for scope_id in vault.unlocked_scopes() {
                let Ok(unlocked) = vault.unlocked_scope(&scope_id) else {
                    continue;
                };
                match unlocked.read_journal(|j| j.started_execution_ids()) {
                    Ok(ids) if !ids.is_empty() => {
                        active_by_scope
                            .entry(Some(scope_id))
                            .or_default()
                            .extend(ids);
                    }
                    Ok(_) => {}
                    Err(err) if crate::sealed_vault::downcast_locked(&err).is_some() => {}
                    Err(err) => {
                        tracing::warn!(
                            "update drain: unable to inspect active sealed runs: {}",
                            crate::private_io::kind(&err)
                        );
                        // Those of it this process has in hand.
                        let scope = Some(scope_id);
                        let owned = self.owned.shown();
                        active_by_scope.entry(scope.clone()).or_default().extend(owned.iter().filter(|key| key.scope == scope).map(|key| key.id.clone()));
                    }
                }
            }
            for (scope, rec) in self.run_table.active_all() {
                let covered = active_by_scope.get(&scope).is_some_and(|set| {
                    set.contains(&rec.id)
                        || (!rec.invocation.root.is_empty() && set.contains(&rec.invocation.root))
                        || (!rec.invocation.parent.is_empty()
                            && set.contains(&rec.invocation.parent))
                });
                if !covered {
                    let dedup_id = if !rec.invocation.root.is_empty() {
                        rec.invocation.root
                    } else {
                        rec.id
                    };
                    active_by_scope.entry(scope).or_default().insert(dedup_id);
                }
            }
            let count: usize = active_by_scope.values().map(HashSet::len).sum();
            return (1..=count).map(|n| format!("sealed:{n}")).collect();
        }

        let mut started_exec_ids: HashSet<String> = HashSet::new();
        let mut out: Vec<Option<String>> = Vec::new();
        let rows = self.read_journal(|journal| journal.started_ids()).unwrap_or_else(|err| {
            tracing::warn!("update drain: unable to inspect active runs: {}", crate::private_io::kind(&err));
            // Those this process has in hand.
            self.owned.shown().iter().filter(|key| key.scope.is_none()).map(|key| (key.id.clone(), None)).collect()
        });
        for (exec_id, caller_id) in rows {
            if started_exec_ids.insert(exec_id) {
                out.push(caller_id);
            }
        }
        for (scope, rec) in self.run_table.active_all() {
            if scope.is_some() {
                continue;
            }
            let covered = started_exec_ids.contains(&rec.id)
                || (!rec.invocation.root.is_empty()
                    && started_exec_ids.contains(&rec.invocation.root))
                || (!rec.invocation.parent.is_empty()
                    && started_exec_ids.contains(&rec.invocation.parent));
            if !covered {
                let dedup_id = if !rec.invocation.root.is_empty() {
                    rec.invocation.root.clone()
                } else {
                    rec.id.clone()
                };
                if started_exec_ids.insert(dedup_id) {
                    let caller_id = match rec.submission.as_ref() {
                        _ if rec.invocation.local_private.is_some() => None,
                        Some(sub) if !sub.request_id.is_empty() => Some(sub.request_id.clone()),
                        _ => Some(rec.id.clone()),
                    };
                    out.push(caller_id);
                }
            }
        }
        let mut sealed = 0;
        out.into_iter()
            .map(|id| {
                id.unwrap_or_else(|| {
                    sealed += 1;
                    format!("sealed:{sealed}")
                })
            })
            .collect()
    }
    fn select(
        &self,
        query: impl Fn(&Journal) -> io::Result<Vec<Execution>>,
    ) -> io::Result<Vec<Execution>> {
        let scope = self.current_vault_scope();
        let owned = self.owned.shown();
        let progress = self.progress.shown();
        let mut records = self.read_journal(query)?;
        for record in &mut records {
            overlay_observation(scope.as_deref(), record, &owned, &progress);
        }
        Ok(records)
    }

    /// In-process wake cursor, separate from durable execution/status revisions.
    pub(crate) fn activity_epoch(&self) -> u64 {
        self.activity.lock().unwrap().activity
    }

    /// Optional duration bounds observation only; it never changes execution state.
    pub(crate) fn wait_activity(&self, observed: u64, wait: Option<Duration>) -> u64 {
        self.wait_epoch(observed, wait, |cursor| cursor.activity)
    }

    /// The cursor a follower waits on: every activity, and every observation (`notify_observed`).
    pub(crate) fn observed_epoch(&self) -> u64 {
        self.cursor().observed
    }

    pub(crate) fn cursor(&self) -> Cursor {
        *self.activity.lock().unwrap()
    }

    /// `wait_activity` for a follower: woken by observations too.
    pub(crate) fn wait_observed(&self, observed: u64, wait: Option<Duration>) -> u64 {
        self.wait_epoch(observed, wait, |cursor| cursor.observed)
    }

    /// `wait_observed` for a follower of a run's words: woken by them too.
    pub(crate) fn wait_told(&self, seen: Cursor, wait: Option<Duration>) {
        self.wait_epoch(seen.told(), wait, |cursor| cursor.told());
    }

    fn wait_epoch(&self, observed: u64, wait: Option<Duration>, of: fn(Cursor) -> u64) -> u64 {
        let epoch = self.activity.lock().unwrap();
        if of(*epoch) != observed || of(*epoch) == u64::MAX {
            return of(*epoch);
        }
        let epoch = match wait {
            Some(wait) => {
                self.activity_changed
                    .wait_timeout_while(epoch, wait, |epoch| of(*epoch) == observed)
                    .unwrap()
                    .0
            }
            None => self
                .activity_changed
                .wait_while(epoch, |epoch| of(*epoch) == observed)
                .unwrap(),
        };
        of(*epoch)
    }

    pub(crate) fn notify_activity(&self) {
        let mut epoch = self.activity.lock().unwrap();
        // Never wrap or reuse a wake cursor.
        epoch.activity = epoch.activity.saturating_add(1);
        epoch.observed = epoch.observed.saturating_add(1);
        self.activity_changed.notify_all();
        drop(epoch);
        crate::activity::status_changed();
    }

    /// What a follower reads changed, nothing a scheduler waits on (progress, a waiting reason): its followers and the
    /// Status hear it; dispatch sleeps on (cl-1185).
    pub(crate) fn notify_observed(&self) {
        let mut epoch = self.activity.lock().unwrap();
        epoch.observed = epoch.observed.saturating_add(1);
        self.activity_changed.notify_all();
        drop(epoch);
        crate::activity::status_changed();
    }

    /// Whether a managed attempt of root `root` (the root or a call of it) still runs its thread.
    /// Each lane hold and call slot such an attempt takes ends before its thread does.
    pub(crate) fn root_in_flight(&self, root: &RootKey) -> bool {
        let owned: Vec<RunKey> = self
            .owned
            .lock()
            .iter()
            .filter(|key| key.scope == root.scope)
            .cloned()
            .collect();
        if owned.is_empty() {
            return false;
        }
        crate::sealed_vault::within_scope_opt(root.scope.as_deref(), || {
            owned.iter().any(|key| match self.get(&key.id) {
                Ok(record) => record.root_seq() == root.seq,
                // If the vault scope was locked before an owned execution thread finished
                // teardown (dropping its GPU permit and removing its RunKey from `self.owned`),
                // conservatively treat the root as still in flight rather than dead.
                Err(err) => crate::sealed_vault::downcast_locked(&err).is_some(),
            })
        })
    }

    /// Claim a `Queued` run into `Starting` (strictly in memory for ephemeral children) for tests
    /// without spawning an extra supervisor thread.
    #[cfg(test)]
    pub(crate) fn claim_for_test(&self, id: &str) -> io::Result<bool> {
        let key = self.run_key(id);
        let claimed = if let Some((ok, waiters)) = self.run_table.mutate(&key, |live| {
            let record = &mut live.record;
            if record.state != State::Queued {
                return Ok(false);
            }
            record.state = State::Starting;
            record.starting_at_ms = crate::machine::lifecycle::now_ms().max(0) as u64;
            record.attempt += 1;
            record.waiting_reason = None;
            Ok(true)
        })? {
            waiters.fire();
            ok
        } else {
            self.with_journal_coalesced(|j| j.claim(id, 0))?
        };
        Ok(claimed)
    }

    /// `dispatch_managed`'s claim, without its thread: the run is owned from the same moment on.
    #[cfg(test)]
    pub(crate) fn claim_owned_for_test(&self, id: &str) -> io::Result<bool> {
        let mut owned = self.owned.lock();
        let claimed = self.with_journal_coalesced(|j| j.claim(id, 1))?;
        if claimed { owned.insert(self.run_key(id)); }
        Ok(claimed)
    }

    #[cfg(test)]
    pub(crate) fn mark_owned_for_test(&self, id: &str, owned: bool) {
        let key = self.run_key(id);
        if owned {
            self.owned.lock().insert(key);
        } else {
            self.owned.lock().remove(&key);
        }
    }

    #[cfg(test)]
    pub(crate) fn mark_running_output_phase_for_test(&self, id: &str) -> io::Result<()> {
        let key = self.run_key(id);
        if let Some(((), waiters)) = self.run_table.mutate(&key, |live| {
            live.record.state = State::Running;
            live.record.process = None;
            Ok(())
        })? {
            waiters.fire();
        }
        Ok(())
    }

    #[cfg(test)]
    fn custody(
        &self,
        id: &str,
        output_root: &Path,
        value: Value,
        paths: Vec<String>,
    ) -> io::Result<ResultRecord> {
        self.custody_inline(id, output_root, value, paths, &[], &HashMap::new())
    }

    /// What run `id`, which is about to start, `takes` from its project's folder. None if that's gone or silent: the project is `away`.
    fn from_folder<T: Send + 'static>(
        self: &Arc<Self>, id: &str, takes: impl FnOnce(&Arc<Self>, &str) -> io::Result<T> + Send + 'static,
    ) -> Option<io::Result<T>> {
        let Some(storage) = self.private_storage(id).ok().flatten() else { return Some(takes(self, id)) };
        let away = |asked| *self.away.lock().unwrap().entry(storage.project_id.clone()).or_default() |= asked;
        let (engine, project, run) = (Arc::downgrade(self), storage.project_id.clone(), id.to_owned());
        let its = engine.clone();
        let takes = move || takes(&its.upgrade().ok_or_else(|| io::Error::other("the machine has stopped"))?, &run);
        let later = move |there| if let Some(engine) = engine.upgrade() { engine.looked(&project, there) };
        let took = crate::private_io::taken(&storage, takes, || away(true), later)?;
        if took.is_none() { away(false); }
        took
    }
    /// Whether `project`'s folder is `there`, by whoever has just asked it: also while who looks for it still waits in one that was there
    /// before.
    pub(crate) fn looked(&self, project: &str, there: bool) {
        let mut away = self.away.lock().unwrap();
        let new = match there {
            true => away.remove(project).is_some(),
            false => away.insert(project.into(), false) != Some(false),
        };
        drop(away);
        // It starts the runs, or looks for the folder.
        if new { self.notify_activity(); }
    }
    /// Run `id`, claimed and not started, waits again.
    fn back_in_line(&self, id: &str) {
        // A call is only in memory.
        let call = self.run_table.mutate(&self.run_key(id), |live| {
            let goes = live.record.cancel_actor.is_none();
            if goes && live.record.state == State::Starting { live.record.state = State::Queued; }
            Ok(goes)
        });
        if let Ok(Some((goes, waiters))) = call {
            waiters.fire();
            if goes { return self.notify_activity(); }
            if let Ok(record) = self.finish(id, Outcome::Canceled) { self.let_go(&record); }
            return;
        }
        match self.with_journal(|j| j.requeue_unstarted(id)) {
            Ok(record) => {
                self.ended(&record);
                self.let_go(&record);
            }
            Err(error) => {
                crate::private_io::failed(self, id, "it isn't back in line yet", &error);
                self.mark_reconcile_needed(self.of_project(id).as_deref());
            }
        }
    }

    /// While `held`, no run starts but one that a started run calls.
    pub(crate) fn hold_while(&self, held: impl Fn() -> bool + Send + Sync + 'static) {
        let _ = self.held.set(Box::new(held));
    }
    /// `SealedVaultManager::left_alone` of the scope this is asked in.
    pub(crate) fn left_alone(&self) -> bool {
        let scope = self.current_vault_scope();
        scope.is_some_and(|scope| self.backend.sealed_vault.as_ref().is_some_and(|vault| vault.left_alone(&scope)))
    }
    pub(crate) fn held(&self) -> bool {
        self.held.get().is_some_and(|held| held())
    }
    /// Trusted adapters share one claim, supervisor reservation and journal. They
    /// register the exact process birth before authorizing any authored code. It has `width` GPUs, so what it needs of its project's
    /// folder it `takes` before it starts.
    pub(crate) fn dispatch_managed<T: Send + 'static>(
        self: &Arc<Self>, id: &str, width: u32, takes: impl FnOnce(&Arc<Self>, &str) -> io::Result<T> + Send + 'static,
        run: impl FnOnce(Arc<Self>, String, io::Result<T>) -> io::Result<()> + Send + 'static,
    ) -> io::Result<bool> {
        let active_scope = self.current_vault_scope();
        let key = RunKey::new(active_scope.clone(), id);
        let mut owned = self.owned.lock();
        if owned.contains(&key) {
            return Ok(false);
        }
        let mut pending_waiters = crate::run_table::PendingWaiters::empty();
        let claimed = if let Some((ok, waiters)) = self.run_table.mutate(&key, |live| {
            let record = &mut live.record;
            if record.state != State::Queued {
                return Ok(false);
            }
            record.state = State::Starting;
            record.starting_at_ms = crate::machine::lifecycle::now_ms().max(0) as u64;
            record.width = width;
            record.attempt += 1;
            record.waiting_reason = None;
            Ok(true)
        })? {
            pending_waiters = waiters;
            ok
        } else if (self.held() || self.left_alone()) && self.going(id)?.is_some_and(|record| record.invocation.parent.is_empty()) {
            // It stays in line, and is sent again once the hold ends or its project is opened again.
            false
        } else {
            self.with_journal_coalesced(|j| j.claim(id, width))?
        };
        if !claimed {
            drop(owned);
            pending_waiters.fire();
            return Ok(false);
        }
        owned.insert(key.clone());
        // Shown supervised before its attempt can run: a reader never sees it running unowned.
        drop(owned);
        pending_waiters.fire();
        self.notify_activity();
        let root = self.root_of(&key);
        let _ = self.calls_moved(root.clone());
        let engine = self.clone();
        let id = id.to_owned();
        let thread_id = id.clone();
        let thread_key = key.clone();
        let launched = std::thread::Builder::new()
            .name(format!("execution-{id}"))
            .spawn(move || {
                crate::sealed_vault::within_optional_scope(active_scope, move || {
                    let _at_work = engine.of_project(&thread_id).map(|project| crate::private_io::at_work(&project));
                    let ran = match engine.from_folder(&thread_id, takes) {
                        Some(took) => {
                            let ran = run(engine.clone(), thread_id.clone(), took);
                            engine.drop_own(&thread_id, "staging");
                            ran
                        }
                        None => {
                            drop(run); // What it holds goes free.
                            engine.back_in_line(&thread_id);
                            Ok(())
                        }
                    };
                    if let Err(error) = ran {
                        if !engine.is_zero_trace() && matches!(engine.private_storage(&thread_id), Ok(None)) {
                            tracing::warn!("execution {thread_id}: {error}");
                        } else {
                            tracing::warn!(execution = %thread_id, "execution failed; diagnostic details stay out of machine logs");
                        }
                    }
                    let now = engine.get(&thread_id);
                    if now.as_ref().is_ok_and(|record| !matches!(record.state, State::Starting | State::Running)) {
                        engine.active.lock().unwrap().remove(&thread_key);
                    }
                    // A run its preparation left queued may already be told what it waits for.
                    let mut progress = engine.progress.lock();
                    if let Some(held) = progress.get_mut(&thread_key).filter(|held| held.waiting.is_none()) {
                        match now.is_ok_and(|record| record.state == State::Queued) {
                            true => held.silence(),
                            false => drop(progress.remove(&thread_key)),
                        }
                    }
                    drop(progress);
                    engine.previews.lock().unwrap().remove(&thread_key);
                    engine.texts.lock().unwrap().remove(&thread_key);
                    engine.run_stops.lock().unwrap().remove(&thread_key);
                    engine.over(&thread_key);
                    let _ = engine.calls_moved(root);
                });
            });
        if let Err(error) = launched {
            let failed = self.fail_unstarted(&id, "executor_launch_failed", format!("Couldn't start the process that runs this ({error})."));
            self.over(&key);
            return Err(failed.err().unwrap_or(error));
        }
        Ok(true)
    }

    /// The durable actor record precedes delivery. Transport loss never calls this.
    /// Propagates cancellation immediately to any active in-memory child calls (`cl-1495`).
    pub(crate) fn cancel(&self, id: &str, actor: &str) -> io::Result<Execution> {
        if actor.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cancellation requires an actor",
            ));
        }
        let scope = self.current_vault_scope();
        let key = RunKey::new(scope.clone(), id);
        let (record, prep_stop, halt, flush, pending_waiters) = crate::private_journal::unit(true, || {
            let mut preparations = self.preparations.lock().unwrap();
            let owned = self.owned.lock();
            let mut progress = self.progress.lock();
            let mut flush = JournalFlush::Done;
            let mut pending_waiters = crate::run_table::PendingWaiters::empty();
            let (mut record, prep_stop, halt) = stop_preparation(&mut preparations, &self.unwritten_ends, &key, || {
                if let Some((rec, waiters)) = self.run_table.mutate(&key, |live| {
                    let record = &mut live.record;
                    if record.state.terminal() || record.cancel_actor.is_some() {
                        return Ok(record.clone());
                    }
                    if let Some(snap) = progress.get(&key) {
                        snap.overlay(record);
                    }
                    record.cancel_actor = Some(actor.into());
                    if record.state == State::Queued {
                        record.state = State::Canceled;
                        record.finished_at_ms = crate::machine::lifecycle::now_ms().max(0) as u64;
                    }
                    Ok(record.clone())
                })? {
                    pending_waiters = waiters;
                    return Ok(rec);
                }
                let (rec, token) =
                    self.with_journal_deferred(|j| j.cancel_observed(id, actor, progress.get(&key)))?;
                flush = token;
                Ok(rec)
            })?;
            progress.remove(&key);
            overlay_observation(scope.as_deref(), &mut record, &owned, &progress);
            Ok((record, prep_stop, halt, flush, pending_waiters))
        })?;
        let flushed = flush.wait();
        if let Some(stop) = prep_stop { stop.cancel(); }
        if let Some(halt) = halt { let _ = halt(); }
        self.deliver_cancellation(&key, &record);
        // Immediately propagate parent cancellation to all active in-memory children (`cl-1495`).
        for child_id in self.run_table.all_child_ids(&key) {
            if self.get(&child_id).is_ok_and(|c| !c.state.terminal() && c.cancel_actor.is_none()) {
                let _ = self.cancel(&child_id, actor);
            }
        }
        // Fire completion waiters strictly AFTER releasing `(preparations, owned, progress)` and
        // BEFORE `prune_if_parent_terminal` so settled waiters can read the canceled child cleanly.
        pending_waiters.fire();
        if record.state.terminal() {
            if self.run_table.is_ephemeral_child(&key) {
                self.prune_if_parent_terminal(id);
            } else {
                self.run_table.evict_flushed_top_level(&key);
                self.ended(&record);
            }
            self.let_go(&record);
        }
        flushed.map(|()| record)
    }

    /// Explicit native cancellation also fences an actor/ID not yet accepted by Run.
    pub(crate) fn cancel_run(&self, actor: &str, id: &str) -> io::Result<Execution> {
        let scope = self.current_vault_scope();
        let stored = crate::journal::stored_id(crate::private_io::current().as_ref(), id);
        if let Some(live) = self
            .run_table
            .get_public(scope.as_deref(), Some(actor), &stored)
        {
            return self.cancel(&live.id, actor);
        }
        let (record, prior_key, prep_stop, halt, flush) = crate::private_journal::unit(true, || {
            let mut preparations = self.preparations.lock().unwrap();
            let owned = self.owned.lock();
            let mut progress = self.progress.lock();
            let ((mut record, prep_stop, halt, prior_key), flush) =
                self.with_journal_deferred(|journal| {
                    let prior = journal.reserve_run_cancellation(actor, id)?;
                    let prior_key = RunKey::new(scope.clone(), &prior.id);
                    let (record, prep_stop, halt) = stop_preparation(&mut preparations, &self.unwritten_ends, &prior_key, || {
                        journal.cancel_observed(&prior.id, actor, progress.get(&prior_key))
                    })?;
                    Ok((record, prep_stop, halt, prior_key))
                })?;
            if let Some(vault) = &self.backend.sealed_vault {
                if let Some(scope_id) = scope.as_deref() {
                    if let Some(sub) = record.submission.as_ref() {
                        let stored = crate::journal::stored_id(
                            record.invocation.local_private.as_ref(),
                            &sub.request_id,
                        );
                        vault.register_run(scope_id, &sub.actor, &stored);
                    }
                }
            }
            progress.remove(&prior_key);
            overlay_observation(scope.as_deref(), &mut record, &owned, &progress);
            Ok((record, prior_key, prep_stop, halt, flush))
        })?;
        let flushed = flush.wait();
        if let Some(stop) = prep_stop { stop.cancel(); }
        if let Some(halt) = halt { let _ = halt(); }
        self.deliver_cancellation(&prior_key, &record);
        for child_id in self.run_table.all_child_ids(&prior_key) {
            if self.get(&child_id).is_ok_and(|c| !c.state.terminal() && c.cancel_actor.is_none()) {
                let _ = self.cancel(&child_id, actor);
            }
        }
        if record.state.terminal() {
            self.run_table.evict_flushed_top_level(&prior_key);
            self.ended(&record);
        }
        flushed.map(|()| record)
    }

    /// `record`'s run doesn't start again, as it was canceled: what this machine holds for it goes. Its own thread does that for one that
    /// started (`Calls::ended`).
    fn let_go(&self, record: &Execution) {
        if record.state == State::Canceled {
            if let Some(lets_go) = self.canceled.get() { lets_go(&record.id) }
        }
    }

    /// Stops run `key`, and says nothing of it in its record. Refused as a cancel is.
    fn stop(&self, key: &RunKey) -> io::Result<()> {
        let ((), prep_stop, halt) = stop_preparation(&mut self.preparations.lock().unwrap(), &self.unwritten_ends, key, || Ok(()))?;
        if let Some(stop) = prep_stop { stop.cancel(); }
        if let Some(halt) = halt { let _ = halt(); }
        self.cancel_run_stop_key(key);
        let stop = self.active.lock().unwrap().get(key).cloned();
        if let Some(stop) = stop { let _ = stop(); }
        for child in self.run_table.all_child_ids(key) {
            let _ = self.stop(&RunKey::new(key.scope.clone(), child));
        }
        Ok(())
    }

    /// Return a cooperative [`Cancel`] (`Stop`) for run `id` that triggers immediately if the run
    /// is already cancelled/faulted or whenever `cancel` / `cancel_run` / `fault` fires (`cr-358`).
    pub(crate) fn run_stop(&self, id: &str) -> Cancel {
        let key = self.run_key(id);
        let stop = self
            .run_stops
            .lock()
            .unwrap()
            .entry(key.clone())
            .or_default()
            .clone();
        let already_cancelled = self
            .get(id)
            .ok()
            .is_some_and(|r| r.cancel_actor.is_some() || r.state == State::Canceled)
            || self.faults.lock().unwrap().contains_key(&key);
        if already_cancelled {
            stop.cancel();
        }
        stop
    }

    fn cancel_run_stop_key(&self, key: &RunKey) {
        // Bind outside `if let` so the `run_stops` MutexGuard drops BEFORE invoking `stop.cancel()`
        // callbacks (which may re-enter Engine::cancel on child runs).
        let stop = self.run_stops.lock().unwrap().get(key).cloned();
        if let Some(stop) = stop {
            stop.cancel();
        }
    }

    fn deliver_cancellation(&self, key: &RunKey, record: &Execution) {
        self.cancel_run_stop_key(key);
        self.notify_activity();
        if record.state.terminal() {
            return;
        }
        let stop = self.active.lock().unwrap().get(key).cloned();
        if let Some(stop) = stop {
            // Delivery failure does not revoke the already committed cancellation authority.
            let _ = stop();
        }
    }

    /// An attempt that ends unauthorized or stopped: CANCELED, as journaled.
    pub(crate) fn finish_stopped(&self, id: &str) -> io::Result<Execution> {
        if self.get(id)?.cancel_actor.is_none() {
            return Err(io::Error::other("the attempt has no stop authority"));
        }
        self.finish(id, Outcome::Canceled)
    }

    pub(crate) fn children(&self, parent: &str) -> io::Result<Vec<Execution>> {
        let key = self.run_key(parent);
        let mut out = self.run_table.children_of(&key);
        let from_journal = self.read_journal(|j| j.children(parent))?;
        for rec in from_journal {
            if !self
                .run_table
                .contains(&RunKey::new(key.scope.clone(), &rec.id))
            {
                out.push(rec);
            }
        }
        Ok(out)
    }

    /// When root `root`'s first call on a GPU took it, ended or not; 0: none has yet (cl-1107).
    pub(crate) fn first_gpu_claim(&self, root: &str) -> io::Result<u64> {
        let scope = self.current_vault_scope();
        let in_mem = self.run_table.first_gpu_claim(scope.as_deref(), root);
        let from_journal = self.read_journal(|j| j.first_gpu_claim(root))?;
        match (in_mem, from_journal) {
            (0, b) => Ok(b),
            (a, 0) => Ok(a),
            (a, b) => Ok(a.min(b)),
        }
    }

    /// Run `id` by both its names.
    pub(crate) fn run_name(&self, id: &str) -> RunName {
        let sent_as = (self.get(id).ok())
            .and_then(|record| record.submission.map(|s| s.request_id))
            .filter(|request| !request.is_empty())
            .unwrap_or_else(|| id.to_string());
        RunName { number: id.to_owned(), sent_as }
    }

    /// Why queued run `id` waits, for people (another run's install, its models' download); `None`
    /// once it no longer does. Shown in the run's state while it is queued; nothing durable is
    /// written.
    pub(crate) fn waiting(&self, id: &str, reason: Option<String>) -> io::Result<()> {
        self.set_waiting(id, reason, None, false)
    }

    /// `waiting`, for a run that the journal refused with `error`: without waiting for the journal.
    pub(crate) fn waiting_to_write(&self, id: &str, error: &io::Error) -> io::Result<()> {
        self.set_waiting(id, crate::journal::waits_for(error).map(str::to_owned), None, true)
    }

    /// Queued run `id` waits `reason` at `place` in this machine's line (1 is next), as `waiting`.
    pub(crate) fn in_line(&self, id: &str, place: u32, reason: String) -> io::Result<()> {
        self.set_waiting(id, Some(reason), Some(place), false)
    }

    /// Room for the number of one more observation of run `id`, whose `record` shows `held`: the record it's observed on, with what the
    /// run's waiters are told of it. A run at its ceiling gets a new one, and is observed on that.
    fn room(&self, id: &str, key: &RunKey, record: Execution, on: u64, held: Option<&ProgressSnapshot>, at_once: bool) -> io::Result<(Execution, u64, crate::run_table::PendingWaiters)> {
        if record.revision < record.revision_ceiling {
            return Ok((record, on, crate::run_table::PendingWaiters::empty()));
        }
        if self.run_table.contains(key) {
            let past = self.run_table.mutate_to(key, |live| {
                live.record.revision_ceiling = live.record.revision_ceiling.max(record.revision);
                Ok(())
            }, Execution::base)?;
            let (on, waiters) = past.map_or_else(|| (on, crate::run_table::PendingWaiters::empty()), |((), on, waiters)| (on, waiters));
            return Ok((record, on, waiters));
        }
        let reserve = |j: &mut Journal| j.reserve_observations(id, held);
        let record = self.with_journal_coalesced(|j| if at_once { j.at_once(reserve) } else { reserve(j) })?;
        let on = record.base();
        Ok((record, on, crate::run_table::PendingWaiters::empty()))
    }

    fn set_waiting(&self, id: &str, reason: Option<String>, place: Option<u32>, at_once: bool) -> io::Result<()> {
        let key = self.run_key(id);
        let mut progress = self.progress.lock();
        if progress.get(&key).map_or(reason.is_none(), |held| held.waiting == reason && held.place == place) {
            return Ok(());
        }
        let Some(mut record) = self.going(id)?.filter(|record| record.state == State::Queued) else { return Ok(()) };
        let (on, count) = ProgressSnapshot::next(&record, progress.get(&key));
        if let Some(snapshot) = progress.get(&key) {
            snapshot.overlay(&mut record);
        }
        let (record, on, pending_waiters) = self.room(id, &key, record, on, progress.get(&key), at_once)?;
        let waits = progress.get(&key).and_then(|held| held.waits.clone());
        progress.insert(
            key,
            ProgressSnapshot {
                completed_units: record.completed_units,
                detail: record.progress.clone().unwrap_or_default(),
                waiting: reason,
                place,
                waits,
                on,
                count,
                at_ms: crate::machine::lifecycle::now_ms() as u64,
            },
        );
        drop(progress);
        pending_waiters.fire();
        self.notify_observed();
        Ok(())
    }

    pub(crate) fn is_canceled(&self, id: &str) -> bool {
        self.get(id).is_ok_and(|record| record.cancel_actor.is_some() || record.state.terminal())
    }

    pub(crate) fn observe_progress(
        &self,
        id: &str,
        completed_units: u64,
        detail: String,
    ) -> io::Result<()> {
        self.observe_progress_inner(id, Some(completed_units), detail)
    }

    /// Update a running execution's progress detail while preserving its current `completed_units`
    /// (e.g. byte-level checkpoint upload progress after quantization steps complete).
    pub(crate) fn observe_progress_detail(&self, id: &str, detail: String) -> io::Result<()> {
        self.observe_progress_inner(id, None, detail)
    }

    fn observe_progress_inner(
        &self,
        id: &str,
        completed_units: Option<u64>,
        mut detail: String,
    ) -> io::Result<()> {
        let key = self.run_key(id);
        // This map has at most one entry per supervised execution, never an event history.
        if !self.owned.lock().contains(&key) {
            return Ok(());
        }
        const MAX_DETAIL_BYTES: usize = 2048;
        if detail.len() > MAX_DETAIL_BYTES {
            let mut end = MAX_DETAIL_BYTES;
            while !detail.is_char_boundary(end) {
                end -= 1;
            }
            detail.truncate(end);
        }
        let mut progress = self.progress.lock();
        let Some(mut record) = self.going(id)? else { return Ok(()) };
        let waits = progress.get(&key).and_then(|snapshot| snapshot.waits.clone());
        let (on, count) = ProgressSnapshot::next(&record, progress.get(&key));
        if let Some(snapshot) = progress.get(&key) {
            snapshot.overlay(&mut record);
        }
        let completed_units = completed_units.unwrap_or(record.completed_units);
        let own = waits.as_ref().map_or(record.progress.as_deref(), |(_, own)| Some(own.as_str()));
        // Units never regress; a stage or position change without new units still shows.
        if completed_units < record.completed_units
            || completed_units == record.completed_units && own == Some(detail.as_str())
        {
            return Ok(());
        }
        let (record, on, pending_waiters) = self.room(id, &key, record, on, progress.get(&key), false)?;
        // Weights still arriving show over it; it shows once they are here.
        let (detail, waits) = match waits {
            Some((arriving, _)) => (arriving.over(&detail), Some((arriving, detail))),
            None => (detail, None),
        };
        let detail_for_watchers = detail.clone();
        progress.insert(
            key.clone(),
            ProgressSnapshot {
                completed_units,
                detail,
                waiting: None,
                place: None,
                waits,
                on,
                count,
                at_ms: crate::machine::lifecycle::now_ms() as u64,
            },
        );
        drop(progress);
        pending_waiters.fire();
        self.run_table
            .notify_progress(&key, completed_units, &detail_for_watchers);
        self.notify_observed(); // wakes event long-polls; nothing durable is written
        Ok(())
    }

    /// The run whose box shows run `id`'s previews: its root, a call's caller's caller and so on.
    fn preview_root(&self, id: &str) -> RunKey {
        let root = self.get(id).map(|record| record.invocation.root).unwrap_or_default();
        self.run_key(if root.is_empty() { id } else { &root })
    }

    /// Run `id`'s executor makes previews when told through `watch`, at once if a client asks
    /// about its root; `None`: it serves the run no more (its root's newest stays until that ends).
    pub(crate) fn watch_previews(&self, id: &str, watch: Option<PreviewWatch>) {
        let root = self.preview_root(id);
        let due = {
            let mut previews = self.previews.lock().unwrap();
            let entry = previews.entry(root).or_default();
            match watch {
                Some(watch) => {
                    entry.watches.insert(id.into(), watch);
                    entry.told = None;
                }
                None => {
                    entry.watches.remove(id);
                }
            }
            entry.due()
        };
        tell(due);
    }

    /// A client asks for run `id`'s previews: its root's running attempts make them for the next
    /// `PREVIEW_WATCH`. The newest so far.
    pub(crate) fn want_preview(&self, id: &str) -> Option<Arc<Preview>> {
        let root = self.preview_root(id);
        let (due, latest) = {
            let mut previews = self.previews.lock().unwrap();
            if previews.len() >= PREVIEW_RUNS && !previews.contains_key(&root) {
                previews.retain(|_, entry| !entry.watches.is_empty() || entry.latest.is_some());
            }
            let entry = previews.entry(root).or_default();
            entry.asked = Some(Instant::now());
            (entry.due(), entry.latest.clone())
        };
        tell(due);
        latest
    }

    /// The number of the newest preview run `id`'s box shows: its progress carries it.
    pub(crate) fn preview_number(&self, id: &str) -> Option<u64> {
        if self.previews.lock().unwrap().is_empty() {
            return None;
        }
        let root = self.preview_root(id);
        self.previews.lock().unwrap().get(&root)?.latest.as_ref().map(|preview| preview.n)
    }

    /// Run `id`'s executor sent a preview: its root's newest now, and the root's progress says so
    /// (`preview`), so a client following it fetches this one.
    pub(crate) fn observe_preview(&self, id: &str, frame: &executor_api::PreviewFrame) -> io::Result<()> {
        let key = self.run_key(id);
        if frame.data.is_empty() || frame.data.len() > PREVIEW_BYTES || !self.owned.lock().contains(&key) {
            return Ok(());
        }
        let root = self.preview_root(id);
        let n = {
            let mut previews = self.previews.lock().unwrap();
            let entry = previews.entry(root.clone()).or_default();
            let n = entry.latest.as_ref().map_or(1, |preview| preview.n + 1);
            entry.latest = Some(Arc::new(Preview {
                n,
                position: frame.position,
                total: frame.total,
                media_type: frame.media_type.clone(),
                width: frame.width,
                height: frame.height,
                frames: frame.frames,
                bytes: frame.data.clone(),
            }));
            n
        };
        let held = self.progress.lock().get(&root).map(|snapshot| {
            let own = snapshot.waits.as_ref().map_or(&snapshot.detail, |(_, own)| own);
            (snapshot.completed_units, own.clone())
        });
        let Some((units, own)) = held else { return Ok(()) };
        let mut payload: Value = serde_json::from_str(&own).unwrap_or(Value::Null);
        let Some(fields) = payload.as_object_mut() else { return Ok(()) };
        fields.insert("preview".into(), n.into());
        self.observe_progress(&root.id, units, payload.to_string())
    }

    /// Run `id`'s executor sent words of a text output (`kind: text`): appended to what it said of
    /// it, for its followers to hear. Deduplicates overlapping `byte_offset` frames so retransmitted
    /// or lagging deltas never duplicate committed bytes. Memory only, and only while it runs.
    pub(crate) fn observe_text(&self, id: &str, frame: &executor_api::TextFrame) {
        let key = self.run_key(id);
        if (frame.delta.is_empty() && !frame.ended) || frame.output.is_empty() || !self.owned.lock().contains(&key) {
            return;
        }
        if frame.ended {
            self.texts.lock().unwrap().get_mut(&key).into_iter().flat_map(BTreeMap::values_mut).for_each(|told| told.ended = true);
            return self.words_moved();
        }
        let said = match frame.part_kind.as_str() {
            "" | "text" => Said::Answer,
            "thinking" => Said::Thinking,
            _ => return,
        };
        {
            let mut texts = self.texts.lock().unwrap();
            let outputs = texts.entry(key).or_default();
            let total_before: usize = outputs.values().map(|told| told.text.len()).sum();
            let told = outputs
                .entry((frame.output.clone(), frame.index, said))
                .or_default();
            if frame.part_index != told.part {
                (told.part, told.began) = (frame.part_index, told.text.len());
            }
            let slice = if frame.sequence > 0 || frame.byte_offset > 0 {
                // Heard already, or past words that were dropped (`TEXT_BYTES`).
                let Some(known) = told
                    .text
                    .len()
                    .checked_sub(told.began + frame.byte_offset as usize)
                else {
                    return;
                };
                frame.delta.get(known..).unwrap_or_default()
            } else {
                frame.delta.as_str()
            };
            if slice.is_empty() || total_before + slice.len() > TEXT_BYTES {
                return;
            }
            told.text.push_str(slice);
        }
        self.words_moved();
    }

    fn words_moved(&self) {
        let mut epoch = self.activity.lock().unwrap();
        epoch.words = epoch.words.saturating_add(1);
        self.activity_changed.notify_all();
    }

    /// Run `id`'s text outputs past what a follower has heard of each: `heard` moves past them.
    pub(crate) fn texts_after(&self, id: &str, heard: &mut Heard) -> Vec<News> {
        let key = self.run_key(id);
        let texts = self.texts.lock().unwrap();
        let Some(outputs) = texts.get(&key) else { return vec![] };
        let mut news = vec![];
        for (key, Told { text, ended, .. }) in outputs {
            let (at, over) = heard.entry(key.clone()).or_default();
            if text.len() > *at || (*ended && !*over) {
                let from = (*at).min(text.len());
                news.push(News { of: key.clone(), at: from as u64, words: text[from..].to_owned(), ended: *ended });
                (*at, *over) = (text.len(), *ended);
            }
        }
        news
    }

    /// Whether run `id` has words a follower that heard `heard` hasn't.
    pub(crate) fn texts_untold(&self, id: &str, heard: &Heard) -> bool {
        let key = self.run_key(id);
        let texts = self.texts.lock().unwrap();
        texts.get(&key).is_some_and(|outputs| {
            outputs
                .iter()
                .any(|(key, told)| {
                    let (at, over) = heard.get(key).copied().unwrap_or_default();
                    told.text.len() > at || (told.ended && !over)
                })
        })
    }

    /// The downloads run `id` waits on while they arrive (`access::meter`, cl-1205), shown over its own progress with no bytes of its
    /// own; `None` once they are here, when its own shows again. Their bytes left change it quietly: only its line's estimate reads
    /// them, and a client hears it once it waits on others. A queued run keeps why it waits. A dispatchable run waits for its
    /// weights queued and owned by no dispatcher yet, so a queued run is observed whoever owns it (cl-691: its bytes froze at their
    /// first value). An install it waits on meanwhile stays said (`observe_install`).
    pub(crate) fn observe_waits(&self, id: &str, waits: Option<Waits>) -> io::Result<()> {
        self.waits(id, |held| Waits::of(waits, held.map(|held| held.installs.clone()).unwrap_or_default(), held.map(|held| held.paused).unwrap_or_default()))
    }

    /// The machine's install run `id` waits on while another job builds it (cl-1218): its item's id there and its package, shown
    /// over its own progress as a download it waits on is; `None` once it is built. Downloads it waits on meanwhile stay said.
    pub(crate) fn observe_install(&self, id: &str, install: Option<(&str, &str)>) -> io::Result<()> {
        let installs: Vec<(String, String)> = install.into_iter().map(|(on, package)| (on.to_owned(), package.to_owned())).collect();
        self.waits(id, |held| Waits::of(held.and_then(Waits::downloads), installs, held.map(|held| held.paused).unwrap_or_default()))
    }

    /// Whether run `id` is paused while others have its GPUs (cl-1707): its box says so, with the steps it has done, until it goes on.
    /// So does the box of the run it was called for, once nothing of that goes on.
    pub(crate) fn observe_pause(&self, id: &str, paused: bool) -> io::Result<()> {
        let key = self.run_key(id);
        let root = self.root_of(&key);
        let mut all = self.paused.lock().unwrap_or_else(|e| e.into_inner());
        if paused { all.insert(key) } else { all.remove(&key) };
        drop(all);
        self.say_paused(id, |held| Paused { itself: paused, ..held })?;
        self.calls_moved(root)
    }

    fn say_paused(&self, id: &str, change: impl FnOnce(Paused) -> Paused) -> io::Result<()> {
        self.waits(id, |held| {
            let paused = change(held.map(|held| held.paused).unwrap_or_default());
            Waits::of(held.and_then(Waits::downloads), held.map(|held| held.installs.clone()).unwrap_or_default(), paused)
        })
    }

    /// The run that call `key` was made for: its caller's caller and so on. None: it's no call.
    fn root_of(&self, key: &RunKey) -> Option<RunKey> {
        let root = self.run_table.get(key)?.invocation.root;
        (!root.is_empty() && root != key.id).then(|| RunKey::new(key.scope.clone(), &root))
    }

    /// Something that was called for `root` pauses, goes on, begins or is over: its box says that it's paused while something of that is
    /// and nothing goes on (cl-1729).
    fn calls_moved(&self, root: Option<RunKey>) -> io::Result<()> {
        let Some(root) = root else { return Ok(()) };
        // One after the other, each after what moved: the last sees all of it.
        let paused = self.paused.lock().unwrap_or_else(|e| e.into_inner());
        let says = || self.progress.shown().get(&root).and_then(|held| held.waits.as_ref()).is_some_and(|(waits, _)| waits.paused.its_calls);
        if paused.is_empty() && !says() {
            return Ok(());
        }
        let its_calls = self.calls_of(&root, &paused).is_some_and(|(paused, goes_on)| paused && !goes_on);
        self.say_paused(&root.id, |held| Paused { its_calls, ..held })
    }

    /// Of the calls of `run` that aren't over, whether one is paused and whether one goes on. One that waits for calls of its own is as
    /// they are, and one in line is neither. None: it has none.
    fn calls_of(&self, run: &RunKey, paused: &HashSet<RunKey>) -> Option<(bool, bool)> {
        self.run_table.children_of(run).into_iter().map(|call| {
            let key = RunKey::new(run.scope.clone(), &call.id);
            self.calls_of(&key, paused).unwrap_or_else(|| {
                let paused = paused.contains(&key);
                (paused, !paused && matches!(call.state, State::Starting | State::Running))
            })
        }).reduce(|one, other| (one.0 || other.0, one.1 || other.1))
    }

    /// What run `id` waits on becomes what `change` makes of what it waited on.
    fn waits(&self, id: &str, change: impl FnOnce(Option<&Waits>) -> Option<Waits>) -> io::Result<()> {
        let key = self.run_key(id);
        let owned = self.owned.lock().contains(&key);
        let mut progress = self.progress.lock();
        let waits = change(progress.get(&key).and_then(|snapshot| snapshot.waits.as_ref()).map(|(held, _)| held));
        if let (Some(snapshot), Some(now)) = (progress.get_mut(&key), &waits) {
            if let Some((held, own)) = snapshot.waits.as_mut().filter(|pair| pair.0.same(now)) {
                if held.left != now.left {
                    held.left = now.left;
                    snapshot.detail = now.over(own);
                }
                return Ok(());
            }
        }
        if waits.is_none() && progress.get(&key).is_none_or(|snapshot| snapshot.waits.is_none()) {
            return Ok(());
        }
        let going = self.going(id)?.filter(|record| record.observed() && (owned || record.state == State::Queued));
        let Some(mut record) = going else {
            // Downloads that landed as the run left the queue (it is starting) stop showing over
            // its own progress, though it is not observed now: the meter's last word is this.
            if waits.is_none() {
                if let Some(held) = progress.get_mut(&key) {
                    if let Some((_, own)) = held.waits.take() {
                        held.detail = own;
                    }
                }
            }
            return Ok(());
        };
        let held = progress.get(&key);
        let (on, count) = ProgressSnapshot::next(&record, held);
        if let Some(snapshot) = held {
            snapshot.overlay(&mut record);
        }
        let own = match held.and_then(|snapshot| snapshot.waits.as_ref()) {
            Some((_, own)) => own.clone(),
            None => record.progress.clone().unwrap_or_default(),
        };
        let (record, on, pending_waiters) = self.room(id, &key, record, on, progress.get(&key), false)?;
        let (detail, waits) = match waits {
            Some(arriving) => (arriving.over(&own), Some((arriving, own))),
            None => (own, None),
        };
        progress.insert(
            key,
            ProgressSnapshot {
                completed_units: record.completed_units,
                detail,
                waiting: record.waiting.clone(),
                place: record.place,
                waits,
                on,
                count,
                at_ms: crate::machine::lifecycle::now_ms() as u64,
            },
        );
        drop(progress);
        pending_waiters.fire();
        self.notify_observed();
        Ok(())
    }

    /// A driver fault on a GPU run `key` holds: it fails with `failure` at once, its executor killed.
    pub(crate) fn fault_key(&self, key: &RunKey, failure: crate::journal::Failure) {
        self.faults.lock().unwrap().insert(key.clone(), failure);
        self.cancel_run_stop_key(key);
        let stop = self.active.lock().unwrap().get(key).cloned();
        if let Some(stop) = stop {
            let _ = stop();
        }
    }

    /// A faulted run's failure is its fault: what its executor then said is the consequence.
    fn faulted(&self, id: &str, outcome: Outcome) -> Outcome {
        let key = self.run_key(id);
        match (self.faults.lock().unwrap().remove(&key), outcome) {
            (Some(fault), Outcome::Failed(said)) => {
                if !self.zero_trace && matches!(self.private_storage(id), Ok(None)) {
                    tracing::warn!("run {id}: after its fault, {}: {}", said.code, said.message);
                } else {
                    tracing::warn!(run = %id, code = %said.code, "run ended after a device fault");
                }
                Outcome::Failed(fault)
            }
            (_, outcome) => outcome,
        }
    }

    pub(crate) fn finish(&self, id: &str, outcome: Outcome) -> io::Result<Execution> {
        let key = self.run_key(id);
        if self.run_table.is_ephemeral_child(&key) {
            let (outcome, _) = self.ended_as(&key, outcome, vec![]);
            self.unwritten_ends.lock().unwrap().remove(&key);
            // Pin completed output blobs under the parent BEFORE transitioning to terminal and
            // firing completion callbacks (preventing `Calls::ended(&child_id)` from racing to
            // free the child's output blob before `deliver_child_result` pins it, `cl-1495`).
            let mut parent_pre_pins: Vec<(String, crate::blob_store::BlobKey)> = Vec::new();
            if let Outcome::Completed(ref res) = outcome {
                if let Ok(existing) = self.get(id) {
                    if !existing.invocation.parent.is_empty() && !res.artifacts.is_empty() {
                        let parent_id = existing.invocation.parent.clone();
                        let blob_scope = self.blob_scope_for_record(&existing);
                        for artifact in &res.artifacts {
                            if !artifact.path.starts_with("blob:") {
                                continue;
                            }
                            if let Some(blob_id) =
                                crate::blob_store::BlobId::from_digest_str(&artifact.sha256)
                            {
                                let bk = blob_scope.key(blob_id);
                                if self.blobs.pin_for_owner(&bk, &parent_id) {
                                    parent_pre_pins.push((parent_id.clone(), bk));
                                }
                            }
                        }
                    }
                }
            }
            let mut progress = self.progress.lock();
            let Some(((record, transitioned), waiters)) = self.run_table.mutate(&key, |live| {
                let record = &mut live.record;
                if record.state.terminal() {
                    return Ok((record.clone(), false));
                }
                if record.state == State::Queued {
                    return Err(io::Error::other("unstarted attempt cannot finish"));
                }
                if let Some(snap) = progress.get(&key) {
                    snap.overlay(record);
                }
                let output_phase = record.state == State::Running && record.process.is_none();
                let final_outcome = if output_phase && record.cancel_actor.is_some() {
                    Outcome::Canceled
                } else {
                    outcome.clone()
                };
                match final_outcome {
                    Outcome::Completed(result) => {
                        record.state = State::Completed;
                        record.result = Some(result);
                    }
                    Outcome::Failed(reason) => {
                        record.state = State::Failed;
                        record.failure = Some(reason.encode());
                    }
                    Outcome::Canceled => {
                        if record.cancel_actor.is_none() {
                            return Err(io::Error::other(
                                "an attempt cannot cancel without durable authority",
                            ));
                        }
                        record.state = State::Canceled;
                    }
                }
                record.pending_completion = None;
                record.finished_at_ms = crate::machine::lifecycle::now_ms().max(0) as u64;
                Ok((record.clone(), true))
            })? else {
                drop(progress);
                for (parent_id, bk) in parent_pre_pins {
                    self.blobs.unpin_owner_blob(&bk, &parent_id);
                }
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("execution {id} not found"),
                ));
            };
            let cancel_stop = if record.state.terminal() {
                progress.remove(&key);
                self.run_stops
                    .lock()
                    .unwrap()
                    .remove(&key)
                    .filter(|_| matches!(record.state, State::Canceled | State::Failed))
            } else {
                None
            };
            drop(progress);
            if let Some(stop) = cancel_stop {
                stop.cancel();
            }
            // Dekker release-check barrier for pre-pinned parent blobs: if the child did NOT end
            // in `Completed` (e.g. canceled in output_phase) OR its parent is already terminal/gone,
            // immediately undo the parent pin so zero `memfd` FDs can ever leak!
            if !parent_pre_pins.is_empty() {
                let parent_terminal = record.state != State::Completed
                    || self
                        .get(&record.invocation.parent)
                        .map_or(true, |p| p.state.terminal());
                if parent_terminal {
                    for (parent_id, bk) in parent_pre_pins {
                        self.blobs.unpin_owner_blob(&bk, &parent_id);
                    }
                }
            }
            // Populate memo cache ONLY after verifying non-canceled `Completed` transition,
            // using `record.invocation.local_private` (NEVER ambient thread-local `private_io`).
            if transitioned
                && record.state == State::Completed
                && record.cancel_actor.is_none()
                && !record.memo.computation.is_empty()
                && !record.memo.memoized
            {
                if let (Some(sub), Some(res)) = (record.submission.as_ref(), record.result.as_ref())
                {
                    self.cache_memo_in_memory_for(
                        &sub.actor,
                        record.invocation.local_private.as_ref(),
                        &record.memo.computation,
                        res.clone(),
                    );
                }
            }
            crate::held_models::changed();
            self.notify_activity();
            // Fire completion waiters strictly AFTER releasing `self.progress` (and every other
            // Engine mutex) so `settle_child_answer` -> `append_call` never self-deadlocks.
            waiters.fire();
            return Ok(record);
        }
        let (outcome, _) = self.ended_as(&key, outcome, vec![]);
        let held = self.held_memo(id, &outcome);
        let began = std::time::Instant::now();
        // What its history is yet to take goes first, each line by itself: its end is then one write.
        self.backend.write_records(&key);
        if matches!(outcome, Outcome::Completed(_)) {
            // A warning never stands between a run and its result.
            let shown = self.progress.shown();
            if let Err(error) = self.with_journal_coalesced(|journal| journal.warn_unapplied_attention(id, shown.get(&key))) {
                if !self.zero_trace && matches!(self.private_storage(id), Ok(None)) {
                    tracing::warn!("run {id}: attention pin warning not logged: {error}");
                } else {
                    tracing::warn!(run = %id, "run attention warning could not be journaled");
                }
            }
        }
        let written = crate::private_journal::unit(true, || {
            let mut progress = self.progress.lock();
            let (record, flush) = self.with_journal_deferred(|journal| journal.finish_observed(id, outcome.clone(), progress.get(&key), held.clone()))?;
            if record.state.terminal() {
                progress.remove(&key);
            }
            Ok((record, flush))
        });
        let (record, flush) = match written {
            Ok(written) => written,
            Err(error) => return self.keep_end(&key, outcome, vec![], Err(error)),
        };
        let cancel_stop = if record.state.terminal() {
            self.run_stops
                .lock()
                .unwrap()
                .remove(&key)
                .filter(|_| matches!(record.state, State::Canceled | State::Failed))
        } else {
            None
        };
        if let Some(stop) = cancel_stop {
            stop.cancel();
        }
        self.keep_end(&key, outcome, vec![], flush.wait())?;
        if record.state.terminal() {
            self.run_table.evict_flushed_top_level(&key);
        }
        // Fast in-memory memo cache for `memoize=true` runs (`cl-1495`) once durably flushed.
        if record.state == State::Completed
            && record.cancel_actor.is_none()
            && !record.memo.computation.is_empty()
            && !record.memo.memoized
        {
            if let (Some(sub), Some(res)) = (record.submission.as_ref(), record.result.as_ref()) {
                self.cache_memo_in_memory_for(
                    &sub.actor,
                    record.invocation.local_private.as_ref(),
                    &record.memo.computation,
                    res.clone(),
                );
            }
        }
        // An fsync behind a busy disk: said, so a run that sat at its end can be explained.
        if began.elapsed() > std::time::Duration::from_secs(1) {
            tracing::warn!("run {id}: recording its end took {:.1} s", began.elapsed().as_secs_f64());
        }
        crate::held_models::changed();
        self.notify_activity();
        self.ended(&record);
        // Owner decision (2026-12-16): All inputs, outputs, and prompts stay encrypted on disk on
        // the worker until explicitly deleted or evicted under disk pressure (never unlinked
        // immediately on terminal completion and never expired by a TTL timer).
        Ok(record)
    }

    /// `record` as written, the caller holding no lock of the engine's. If it ended and is a root, its outcome is made now, from what
    /// this machine holds now, before other programs may write to its project's records (`Journal::said`). The scheduler's own thread does
    /// this for a run it refuses, so the outcome of a run without a result may wait neither for that thread nor for another run.
    fn ended(&self, record: &Execution) {
        if !record.state.terminal() {
            return;
        }
        if let Some(settled) = self.settled.get().filter(|_| record.invocation.parent.is_empty()) {
            settled(record);
        }
        if record.invocation.local_private.is_some() {
            if let Err(error) = self.with_journal_coalesced(|journal| Ok(journal.said(record))) {
                tracing::warn!("other programs still can't write to a project's records: {}", crate::private_io::kind(&error));
            }
        }
    }

    /// Custody is durable before post-response cleanup; no terminal or public result yet. The dispatch loop finishes it once
    /// `processes` have ended (`write_ends`).
    pub(crate) fn defer_completion(
        &self, id: &str, outcome: Outcome, processes: Vec<Birth>,
    ) -> io::Result<()> {
        let key = self.run_key(id);
        if self.run_table.is_ephemeral_child(&key) {
            let (outcome, processes) = self.ended_as(&key, outcome, processes);
            if processes.is_empty() {
                return self.finish(id, outcome).map(drop);
            }
            if let Some((held, waiters)) = self.run_table.mutate(&key, |live| {
                let record = &mut live.record;
                if record.state.terminal() || record.pending_completion.is_some() {
                    return Ok(!record.state.terminal());
                }
                if !matches!(record.state, State::Starting | State::Running) {
                    return Err(io::Error::other("only an active attempt can hold an outcome"));
                }
                if record
                    .process
                    .as_ref()
                    .is_none_or(|birth| !processes.contains(birth))
                {
                    return Err(io::Error::other(
                        "a held outcome must name its exact executor birth",
                    ));
                }
                record.pending_completion = Some(crate::journal::PendingCompletion {
                    outcome: outcome.clone(),
                    processes: processes.clone(),
                });
                Ok(true)
            })? {
                waiters.fire();
                if held {
                    return self.keep_end(&key, outcome, processes, Ok(()));
                }
            }
            return Ok(());
        }
        let (outcome, processes) = self.ended_as(&key, outcome, processes);
        if processes.is_empty() {
            return self.finish(id, outcome).map(drop);
        }
        let deferred = crate::private_journal::unit(true, || {
            let progress = self.progress.lock();
            self.with_journal_deferred(|j| j.defer_completion(id, outcome.clone(), processes.clone(), progress.get(&key)))
        });
        let ended = deferred.as_ref().is_ok_and(|(record, _)| record.state.terminal());
        let processes = if ended { vec![] } else { processes };
        self.keep_end(&key, outcome, processes, deferred.and_then(|(_, flush)| flush.wait()))
    }

    /// How run `key` ended and its processes still to end: as it was kept, whatever failed after, else as given.
    fn ended_as(&self, key: &RunKey, outcome: Outcome, processes: Vec<Birth>) -> (Outcome, Vec<Birth>) {
        let kept = self.unwritten_ends.lock().unwrap().get(key).cloned();
        kept.unwrap_or_else(|| (self.of_a_folder(key, false, self.faulted(&key.id, outcome)), processes))
    }

    /// `outcome`, but a GPU worker that couldn't write a project's files as its folder was gone says so. It writes them there itself, and
    /// tells only what the system or ffmpeg told it. The folder is `gone` now, or it was, if the run's result had no place there.
    fn of_a_folder(&self, key: &RunKey, gone: bool, outcome: Outcome) -> Outcome {
        let lost = |why: &crate::journal::Failure| {
            // 3: Windows, for a folder.
            let not_found = ["No such file or directory", "(os error 2)", "(os error 3)"].iter().any(|said| why.message.contains(said));
            let unwritten = why.code == "output_write_failed";
            if gone { unwritten || not_found } else { unwritten && not_found && self.of_project(&key.id).is_some() }
        };
        match outcome {
            Outcome::Failed(why) if lost(&why) => Outcome::Failed(crate::journal::Failure::folder_gone()),
            outcome => outcome,
        }
    }

    /// Whether a write of run `id` was refused with `error` because its project's folder was gone, which may come back: then the project
    /// is `away`. The folder isn't asked, as it may be back already.
    pub(crate) fn folder_gone(&self, id: &str, error: &io::Error) -> bool {
        if !error.to_string().contains(crate::private_io::DENIED) { return false; }
        let Ok(Some(project)) = self.read_journal(|j| j.private_descriptor(id)) else { return false };
        let mut new = false;
        self.away.lock().unwrap().entry(project.project_id).or_insert_with(|| { new = true; false });
        if new { self.notify_activity(); }
        true
    }

    /// Whether a run of project `of` waits for its folder.
    pub(crate) fn is_away(&self, of: Option<&api::machine::LocalPrivateStorage>) -> bool {
        of.is_some_and(|project| self.away.lock().unwrap().contains_key(&project.project_id))
    }

    /// Looks for the folder of each project that is `away`, on a thread of its own, as the folder may turn silent. Each second: a mount
    /// comes with an event, but a network drive that answers again doesn't. It ends once the folder is back, which wakes dispatch, once
    /// the project isn't open here any more, or with this engine.
    pub(crate) fn look_for_folders(self: &Arc<Self>) {
        for (project, looked_for) in self.away.lock().unwrap().iter_mut().filter(|(_, looked_for)| !**looked_for) {
            let (engine, project) = (Arc::downgrade(self), project.clone());
            let looks = move || while engine.strong_count() > 0 {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let held = crate::private_io::look(&project).held;
                if !held && crate::private_io::is_open(&project) { continue; }
                let Some(engine) = engine.upgrade() else { return };
                engine.away.lock().unwrap().remove(&project);
                // It may have been opened since it was looked at, and dispatch passed it over as `away`.
                if held || crate::private_io::is_open(&project) { engine.notify_activity(); }
                return;
            };
            match std::thread::Builder::new().name("project-folder".into()).spawn(looks) {
                Ok(_) => *looked_for = true,
                Err(error) => tracing::warn!("nothing looks for a project's folder yet: {error}"),
            }
        }
    }

    /// Whether run `key` ended, its processes too, and only its record doesn't say so yet: it holds nothing any more.
    pub(crate) fn ended_unwritten(&self, key: &RunKey) -> bool {
        self.unwritten_ends.lock().unwrap().get(key).is_some_and(|(_, processes)| all_ended(processes))
    }

    /// Keeps how run `key` ended while `processes` still have to end, if the journal didn't take it now or if its project's folder is
    /// gone, which may come back; else forgets it.
    fn keep_end<T>(&self, key: &RunKey, outcome: Outcome, processes: Vec<Birth>, written: io::Result<T>) -> io::Result<T> {
        let unwritten = written.as_ref().is_err_and(crate::journal::unwritten);
        let gone = !unwritten && written.as_ref().is_err_and(|error| self.folder_gone(&key.id, error));
        let keeps = unwritten || gone || (written.is_ok() && !processes.is_empty());
        let outcome = self.of_a_folder(key, gone, outcome);
        let mut ends = self.unwritten_ends.lock().unwrap();
        if keeps { ends.insert(key.clone(), (outcome, processes)) } else { ends.remove(key) };
        written
    }

    /// A memoizable run's success, its files kept for its signer, to hold as it completes: a
    /// later call of the same computation is answered from it the moment this one is done.
    fn held_memo(&self, id: &str, outcome: &Outcome) -> Option<crate::journal::HeldMemo> {
        if self.zero_trace {
            return None;
        }
        let (Outcome::Completed(result), Some(objects)) = (outcome, self.memo.get().and_then(Weak::upgrade)) else {
            return None;
        };
        let record = self.get(id).ok().filter(|r| !r.memo.computation.is_empty() && !r.memo.memoized)?;
        objects.keep(&record, result).unwrap_or_else(|error| {
            if record.invocation.local_private.is_some() {
                tracing::warn!(run = %id, "private run success could not be held for the memo");
            } else {
                tracing::warn!("run {id}: its success is not held for the memo: {error}");
            }
            None
        })
    }

    /// Immediately unlinks all output/input blobs, `results/`, `staging/<id>/`, `scratch/<id>/`,
    /// in-memory triage/previews/texts, and purges the run's journal rows. Idempotent if already purged. `wholly`, for a computer that
    /// asked: also what's held of it for reuse, and the journal's WAL is emptied.
    pub(crate) fn purge_run_artifacts(&self, actor: Option<&str>, request_id: &str, wholly: bool) -> io::Result<bool> {
        self.backend.write_records(&self.run_key(request_id));
        let _custody = self.hold_objects();
        let prior = self.get_public(actor, request_id).ok();
        let result_paths: Vec<String> = prior
            .as_ref()
            .and_then(|r| r.result.as_ref())
            .map(|res| res.artifacts.iter().map(|a| a.path.clone()).collect())
            .unwrap_or_default();
        let purged_memo = prior.as_ref().and_then(|r| {
            (!r.memo.computation.is_empty()).then(|| {
                (
                    r.submission.as_ref().map(|s| s.actor.clone()).unwrap_or_default(),
                    r.invocation.local_private.clone(),
                    r.memo.computation.clone(),
                )
            })
        });
        let purged = self.with_journal(|j| j.purge_execution(actor, request_id, wholly))?;
        if !purged.purged {
            return Ok(false);
        }
        if let Some((memo_actor, memo_private, computation)) = purged_memo {
            self.evict_memo_in_memory_for(&memo_actor, memo_private.as_ref(), &computation);
        }
        for (actor, computation) in &purged.memos {
            self.evict_memo_in_memory_for(actor, None, computation);
        }
        if let Some(vault) = &self.backend.sealed_vault {
            if let Some(scope_id) = crate::sealed_vault::current_scope() {
                let private = crate::private_io::current();
                let stored = crate::journal::stored_id(private.as_ref(), request_id);
                vault.unregister_run(&scope_id, actor, &stored);
            }
        }
        if crate::private_io::current().is_none() && self.backend.sealed_vault.is_some() {
            if let Ok(scope) = self.active_scope() {
                for rel in result_paths {
                    let _ = fs::remove_file(scope.result_path(&rel));
                }
            }
        }
        self.reclaim_purged_artifacts(&purged)?;
        if wholly {
            self.empty_wal();
        }
        self.notify_activity();
        Ok(true)
    }

    /// Explicitly deletes lease `id` for `actor` and immediately unlinks backing bytes when zero
    /// active leases and zero unfinished runs remain.
    pub(crate) fn release_artifact_lease(
        &self,
        actor: &str,
        id: &str,
    ) -> io::Result<crate::journal::DeleteLeaseOutcome> {
        let now_ms = crate::machine::lifecycle::now_ms();
        let _custody = self.hold_objects();
        let outcome = self.delete_lease(id, actor, now_ms)?;
        if let crate::journal::DeleteLeaseOutcome::Deleted {
            sha256,
            mut purged,
            native_candidates,
        } = outcome
        {
            self.retire_matching_native_outputs(&mut purged, native_candidates)?;
            if purged.purged {
                self.reclaim_purged_artifacts(&purged)?;
                self.notify_activity();
            }
            return Ok(crate::journal::DeleteLeaseOutcome::Deleted {
                sha256,
                purged,
                native_candidates: Vec::new(),
            });
        }
        Ok(outcome)
    }

    /// Drops `native_outputs` rows belonging to the released/expired actor whose tree contains the
    /// released digest, and queues their manifests for retirement when the digest itself is being
    /// unlinked globally. Caller MUST hold `self.hold_objects()` and MUST NOT hold `self.journal`.
    fn retire_matching_native_outputs(
        &self,
        purged: &mut crate::journal::PurgedExecution,
        native_candidates: Vec<(String, String, tensorfs::format::ObjectRef, String)>,
    ) -> io::Result<()> {
        if native_candidates.is_empty() {
            return Ok(());
        }
        let target_digests: HashSet<String> = purged
            .candidate_objects
            .iter()
            .map(|o| o.sha256.clone())
            .collect();
        let mut to_delete = Vec::new();
        let mut extra_manifests = Vec::new();
        let mut extra_uses = Vec::new();
        for (actor, owner, manifest, released_sha) in native_candidates {
            let matches = match crate::trees::roots_for(self, &manifest) {
                Some(roots) => roots.iter().any(|r| r.sha256 == released_sha),
                None => false,
            };
            if matches {
                to_delete.push((actor, owner.clone()));
                if target_digests.contains(&released_sha) {
                    let raw_owner = crate::private_io::unscoped_key(&owner);
                    extra_uses.push(crate::trees::name(&raw_owner));
                    extra_manifests.push(manifest);
                }
            }
        }
        if !to_delete.is_empty() {
            self.with_journal(|j| j.delete_native_outputs(&to_delete))?;
            purged.candidate_objects.extend(extra_manifests);
            purged.owned_uses.extend(extra_uses);
        }
        Ok(())
    }

    /// Removes filesystem directories, in-memory state, and unreferenced store blobs after a
    /// journal purge. Caller MUST hold `self.hold_objects()`.
    fn reclaim_purged_artifacts(&self, purged: &crate::journal::PurgedExecution) -> io::Result<()> {
        let scope = self.current_vault_scope();
        for exec_id in &purged.execution_ids {
            let key = RunKey::new(scope.clone(), exec_id);
            self.run_table.remove(&key);
            self.blobs.release_owner(scope.as_deref(), exec_id);
            self.triage_memory.lock().unwrap().remove(&key);
            self.previews.lock().unwrap().remove(&key);
            self.texts.lock().unwrap().remove(&key);
            self.progress.lock().remove(&key);
            self.faults.lock().unwrap().remove(&key);
        }
        let run_root = match crate::private_io::current() {
            Some(project) => crate::private_io::root(&project)?,
            None => self.run_root()?,
        };
        for exec_id in &purged.execution_ids {
            for sub in ["results", "staging", "scratch"] {
                let dir = run_root.join(sub).join(exec_id);
                if let Err(error) = fs::remove_dir_all(&dir) {
                    if error.kind() != io::ErrorKind::NotFound {
                        tracing::warn!(run = %exec_id, "purge could not remove {sub} dir: {error}");
                    }
                }
            }
        }
        let private = crate::private_io::current();
        let (mut objects, mut uses) = (purged.candidate_objects.clone(), purged.owned_uses.clone());
        let mut noted = false;
        if private.is_none() {
            let owed = self.read_journal(|j| j.purges_owed())?;
            noted = !owed.1.is_empty();
            objects.extend(owed.0);
            uses.extend(owed.1);
        }
        let keep = crate::objects::reroot_live(self)?;
        if !objects.is_empty() || !uses.is_empty() {
            let keep_set: HashSet<&str> = keep.iter().map(|o| o.sha256.as_str()).collect();
            if private.is_none() && self.backend.sealed_vault.is_some() {
                if let Ok(scope) = self.active_scope() {
                    for obj in &objects {
                        if !keep_set.contains(obj.sha256.as_str()) {
                            scope.remove_sealed(&obj.sha256);
                        }
                    }
                }
            }
            let store = match &private {
                Some(scope) => crate::private_io::store(scope)?,
                None => self.run_store().clone(),
            };
            match store.retire_objects(&objects, &uses, &keep) {
                Ok(retired) if noted => drop(self.with_journal_deferred(|j| j.purges_took(&retired.retained))?),
                Ok(_) => {}
                Err(error) => tracing::warn!("files of deleted runs stay until the next deletion or start: {error}"),
            }
        }
        Ok(())
    }

    /// Takes out of the store what a stop or a reader kept a purge from.
    pub(crate) fn finish_purges(&self) {
        let _custody = self.hold_objects();
        let finished = self.read_journal(|j| j.purges_owed()).and_then(|(_, uses)| {
            if uses.is_empty() { return Ok(()); }
            self.reclaim_purged_artifacts(&crate::journal::PurgedExecution::default())?;
            self.empty_wal();
            Ok(())
        });
        if let Err(error) = finished { tracing::warn!("what deleted runs had in the store stays until the next start: {error}"); }
    }

    pub(crate) fn watch_process(
        self: &Arc<Self>,
        birth: platform::process::Birth,
    ) -> io::Result<()> {
        if is_own_birth(&birth) || birth.ended()? {
            return Ok(());
        }
        // One worker runs many runs, and each names it: one watcher each process.
        if !self.watched.lock().unwrap().insert(birth.clone()) {
            return Ok(());
        }
        let watching = self.watch_exit(&birth);
        if !matches!(watching, Ok(true)) {
            self.watched.lock().unwrap().remove(&birth);
        }
        watching.map(drop)
    }

    /// Watches for `birth`'s exit on a thread of its own; false when it has already exited. The thread doesn't keep the engine:
    /// one shutting down waits for all that do.
    fn watch_exit(self: &Arc<Self>, birth: &Birth) -> io::Result<bool> {
        // An exact handle (a pidfd on Linux, a kqueue on macOS), read on both sides of its
        // open so PID reuse cannot watch or reclaim a different process. A kernel exit event
        // only wakes reconciliation.
        let exact = platform::process::Exact::open(birth)?;
        // Reaped, or a leader whose exit is still tearing down (a large GPU context) with
        // no handle yet: observe that exit by sampling instead, then wake dispatch.
        if exact.is_none() && birth.ended()? {
            self.notify_activity();
            return Ok(false);
        }
        let (engine, birth) = (Arc::downgrade(self), birth.clone());
        std::thread::Builder::new()
            .name(format!("exit-of-{}", birth.pid))
            .spawn(move || {
                match exact {
                    Some(exact) => {
                        if let Err(error) = exact.wait() {
                            tracing::warn!("process exit observation: {error}");
                        }
                    }
                    // The sample period is how often the exit is looked for, never a deadline.
                    None => {
                        while !birth.ended().unwrap_or(true) {
                            std::thread::sleep(Duration::from_secs(1));
                        }
                    }
                }
                if let Some(engine) = engine.upgrade() {
                    engine.watched.lock().unwrap().remove(&birth);
                    engine.notify_activity();
                }
            })?;
        Ok(true)
    }

    /// A previous machine's process has no owner channel and is never adopted: kill that
    /// exact birth (and its group) and wake dispatch when its exit is observed.
    pub(crate) fn end_orphan(self: &Arc<Self>, birth: Birth) -> io::Result<()> {
        if is_own_birth(&birth) {
            return Ok(());
        }
        if let Some(exact) = platform::process::Exact::open(&birth)? {
            exact.kill()?;
        }
        self.watch_process(birth)
    }

    pub(crate) fn register_managed(
        self: &Arc<Self>,
        id: &str,
        birth: Birth,
        cancel: Halt,
    ) -> io::Result<()> {
        let key = self.run_key(id);
        let handled = if let Some(((), waiters)) = self.run_table.mutate(&key, |live| {
            let record = &mut live.record;
            if record.state != State::Starting || record.process.is_some() {
                return Err(io::Error::other("attempt is not awaiting its first executor"));
            }
            record.process = Some(birth.clone());
            Ok(())
        })? {
            waiters.fire();
            true
        } else {
            false
        };
        if !handled {
            self.with_journal_coalesced(|j| j.register_process(id, birth.clone()))?;
        }
        self.watch_process(birth)?;
        self.active
            .lock()
            .unwrap()
            .insert(key, cancel.clone());
        self.notify_activity();
        let record = self.get(id)?;
        if record.cancel_actor.is_some() {
            let _ = cancel();
        }
        Ok(())
    }

    /// A quiescent invocation no longer owns its pooled executor. Its CPU output work remains
    /// owned by the same managed worker; restart reconciliation must not wait on a later borrower.
    pub(crate) fn returned_managed(&self, id: &str, birth: &Birth) -> io::Result<()> {
        let key = self.run_key(id);
        let progress = self.progress.lock();
        if let Some(((), waiters)) = self.run_table.mutate(&key, |live| {
            let record = &mut live.record;
            if !matches!(record.state, State::Starting | State::Running)
                || record.process.as_ref() != Some(birth)
            {
                return Err(io::Error::other(
                    "returned executor does not own this active invocation",
                ));
            }
            if let Some(snap) = progress.get(&key) {
                snap.overlay(record);
            }
            record.process = None;
            Ok(())
        })? {
            drop(progress);
            self.notify_activity();
            waiters.fire();
            return Ok(());
        }
        let returned = self.with_journal_coalesced(|j| j.returned_process(id, birth, progress.get(&key)));
        drop(progress);
        self.notify_activity();
        match returned {
            // Only bookkeeping: what the run made stands, and its end is written after.
            Err(error) if crate::journal::unwritten(&error) => crate::private_io::failed(self, id, "its executor's return wasn't written", &error),
            returned => {
                let record = returned?;
                let phase = if record.invocation.degree > 0 { "gpu_returned" } else { "executor_returned" };
                let line = Journal::phase_line(serde_json::json!({"phase": phase, "pid": birth.pid}))?;
                self.later(key, record.invocation.local_private, What::Log(line));
            }
        }
        Ok(())
    }

    pub(crate) fn authorize_managed(
        &self,
        id: &str,
        executor: Option<crate::journal::ExecutorFacts>,
    ) -> io::Result<bool> {
        let key = self.run_key(id);
        if self.run_table.contains(&key) {
            let res = self.run_table.mutate(&key, |live| {
                let record = &mut live.record;
                if record.state != State::Starting || record.process.is_none() {
                    return Err(io::Error::other("attempt has no registered executor"));
                }
                if record.cancel_actor.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "stopped before package start authorization",
                    ));
                }
                record.state = State::Running;
                record.running_revision = record.revision.max(record.revision_ceiling) + 1;
                record.started_at_ms = (crate::machine::lifecycle::now_ms().max(0) as u64)
                    .max(record.accepted_at_ms);
                record.executor = executor.clone();
                Ok(())
            });
            return match res {
                Ok(Some(((), waiters))) => {
                    self.notify_activity();
                    waiters.fire();
                    Ok(true)
                }
                Ok(None) => Ok(false),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(false),
                Err(error) => Err(error),
            };
        }
        // On disk before the package starts: a machine that lost power never starts it a second time.
        match self.with_journal(|j| j.running(id, executor.clone())) {
            Ok(_) => {
                self.notify_activity();
                Ok(true)
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Write and bind a failed attempt's triage bundle before the run settles. A failure to
    /// keep it is reported, never fatal to the settlement.
    pub(crate) fn record_triage(&self, id: &str, facts: &crate::triage::Facts) {
        let key = self.run_key(id);
        let executor = self.get(id).ok().and_then(|record| record.executor);
        let ephemeral = self.is_ephemeral_child(id);
        let result = if self.zero_trace || ephemeral {
            crate::triage::build(facts, executor.as_ref()).and_then(|(mut triage_ref, bytes)| {
                // The bundle is in memory only: what travels with the run is kept with it, encrypted as its results are.
                if self.backend.sealed_vault.is_some() && !ephemeral {
                    triage_ref.detail = crate::triage::detail(&bytes).unwrap_or_default();
                }
                self.triage_memory
                    .lock()
                    .unwrap()
                    .insert(key, (triage_ref.clone(), bytes));
                if ephemeral {
                    Ok(())
                } else {
                    self.with_journal(|j| j.bind_triage(id, &triage_ref))
                }
            })
        } else {
            self.custody_root(id)
                .and_then(|root| crate::triage::write(&root, facts, executor.as_ref()))
                .and_then(|triage| self.with_journal(|j| j.bind_triage(id, &triage)))
        };
        let private = !matches!(self.private_storage(id), Ok(None));
        if let Err(error) = result {
            if private || self.zero_trace {
                tracing::warn!(run = %id, code = %facts.code, "triage bundle could not be retained");
            } else {
                tracing::warn!("execution {id}: triage bundle not kept: {error}");
            }
        }
        // The whole failure stays in the machine's log (`cozy machine logs`); the run carries its
        // reason and a short detail. In zero-trace or private mode, log only opaque run ID + code.
        if self.zero_trace {
            tracing::warn!(run = %id, code = %facts.code, "run failed; triage details are kept in memory only");
        } else if private {
            tracing::warn!(run = %id, "private run failed; details are retained in its protected journal");
        } else {
            let text = format!("{}\n{}\n{}", facts.fault, facts.traceback, facts.stderr_tail);
            tracing::warn!("run {id}: {} ({}), executor {}:\n{}", facts.message, facts.code, facts.executor_pid,
                crate::triage::masked(text.trim()));
        }
    }
    /// The run's triage bundle bytes and their reference, if it kept one.
    pub(crate) fn triage(&self, id: &str) -> io::Result<Option<(crate::triage::TriageRef, Vec<u8>)>> {
        let key = self.run_key(id);
        if let Some(found) = self.triage_memory.lock().unwrap().get(&key).cloned() {
            return Ok(Some(found));
        }
        if self.zero_trace || self.is_ephemeral_child(id) {
            return Ok(None);
        }
        let Some(triage) = self.read_journal(|j| j.triage(id))? else {
            return Ok(None);
        };
        let bytes = crate::triage::read(&self.custody_root(id)?, &triage)?;
        Ok(Some((triage, bytes)))
    }

    /// What travels with failed run `id` (`triage::detail`).
    pub(crate) fn failure_detail(&self, id: &str) -> io::Result<Option<String>> {
        if let Some((_, bundle)) = self.triage(id)? {
            return Ok(crate::triage::detail(&bundle));
        }
        if self.is_ephemeral_child(id) {
            return Ok(None);
        }
        Ok(self.read_journal(|j| j.triage(id))?.map(|kept| kept.detail).filter(|detail| !detail.is_empty()))
    }

    /// A new folder for run `id`'s inputs and outputs. Whoever began this run before may still be filling another (`from_folder`): all of
    /// them go with the run (`dispatch_managed`).
    pub(crate) fn staging(&self, id: &str) -> io::Result<PathBuf> {
        let custody = self.custody_root(id)?;
        let root = custody.join("staging").join(id).join(&crate::uuid::simple().to_string()[..8]);
        create_dir_below(&custody, &root)?;
        Ok(root)
    }
    /// Run `id`'s own folder inside its project (the machine's for a run of none): its call's temporary files, working
    /// directory, home and output (`Invoke.scratch`, cl-984), there until its call is done (`drop_scratch`).
    pub(crate) fn scratch(&self, id: &str) -> io::Result<PathBuf> {
        let custody = self.custody_root(id)?;
        let root = custody.join("scratch");
        create_dir_below(&custody, &root)?;
        platform::durable::set_mode(&root, 0o700)?;
        Ok(root.join(id))
    }
    /// Run `id`'s call is done: its folder goes. One its project took away with it (locked, deleted) is already gone.
    pub(crate) fn drop_scratch(&self, id: &str) {
        self.drop_own(id, "scratch");
    }
    fn drop_own(&self, id: &str, sub: &str) {
        let Ok(root) = self.custody_root(id) else { return };
        match fs::remove_dir_all(root.join(sub).join(id)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => crate::private_io::failed(self, id, "its files were not removed", &error),
            _ => {}
        }
    }
    /// What a stopped engine's runs left below `root`: all that belongs to no run still going. No row names a call's own (`RunTable`).
    fn drop_left(&self, root: &Path) {
        for entry in ["staging", "scratch"].iter().filter_map(|sub| fs::read_dir(root.join(sub)).ok()).flatten().flatten() {
            let ended = match self.get(&entry.file_name().to_string_lossy()) {
                Ok(record) => record.state.terminal(),
                Err(error) => error.kind() == io::ErrorKind::NotFound,
            };
            if let Some(error) = ended.then(|| fs::remove_dir_all(entry.path()).err()).flatten() {
                tracing::warn!("what a stopped run left was not removed: {}", error.kind());
            }
        }
    }
    /// Take the result's verified files into custody without publishing a terminal. A pooled
    /// executor returns to its idle pool before its caller can observe completion and call again.
    pub(crate) fn managed_result_record(
        &self,
        id: &str,
        source: &Path,
        value: Value,
        bindings: Vec<crate::journal::AssetBinding>,
        adjustments: Vec<executor_api::Adjustment>,
    ) -> io::Result<ResultRecord> {
        self.managed_result_record_inline(id, source, value, bindings, &HashMap::new(), adjustments)
    }

    /// Take the result's verified files (from spool, inline `< 4 MiB` buffers, or Engine's
    /// zero-copy `BlobStore`) into custody (`cl-1495`). Ephemeral child outputs live strictly in
    /// `BlobStore` (`memfd`/shm, zero disk files or `fsync`s).
    pub(crate) fn managed_result_record_inline(
        &self,
        id: &str,
        source: &Path,
        value: Value,
        bindings: Vec<crate::journal::AssetBinding>,
        inline_blobs: &HashMap<String, Vec<u8>>,
        adjustments: Vec<executor_api::Adjustment>,
    ) -> io::Result<ResultRecord> {
        let mut paths: Vec<_> = bindings.iter().map(|b| b.relative_path.clone()).collect();
        // A tree's member files are held beside its manifest, by digest (`tree_binding`).
        for tree in bindings.iter().filter(|b| b.media_type == api::tree::MEDIA) {
            let mut manifest = Vec::new();
            open_artifact(source, Path::new(&tree.relative_path))?.read_to_end(&mut manifest)?;
            paths.extend(api::tree::parse(&manifest)?.into_values().map(|m| format!("sha256-{}", m.sha256)));
        }
        paths.sort();
        paths.dedup();
        let result = self.bound_custody_inline(id, source, value, paths, bindings, inline_blobs)?;
        Ok(ResultRecord { adjustments, ..result })
    }

    /// Whether run `id`'s record takes a write now.
    pub(crate) fn writable(&self, id: &str) -> io::Result<()> {
        self.with_journal(|journal| journal.writable(id))
    }

    /// For the dispatch loop: settles what is left to be (`settle`), in a project on that project's own thread. The error is one of this
    /// pass or of a project's last.
    pub(crate) fn reconcile_if_needed(self: &Arc<Self>) -> io::Result<()> {
        let mut due = self.unsettled.lock().unwrap().clone();
        let ends: Vec<RunKey> = self.unwritten_ends.lock().unwrap().keys().cloned().collect();
        due.extend(ends.iter().filter(|key| key.scope == self.current_vault_scope()).map(|key| self.of_project(&key.id)));
        let mut failed = self.retire_refused().err();
        for project in due {
            failed = failed.or(match project {
                None => self.settle(None, true).1,
                Some(project) => {
                    let why = self.unsettled_why.lock().unwrap().get(&project).map(crate::journal::again);
                    self.settle_later(project);
                    why
                }
            });
        }
        failed.map_or(Ok(()), Err)
    }

    /// `work` for project `scope`, by its own thread.
    pub(crate) fn later_in(self: &Arc<Self>, scope: api::machine::LocalPrivateStorage, work: impl FnOnce(&Arc<Self>) + Send + 'static) {
        let engine = Arc::downgrade(self);
        self.threads.add(Some(scope.project_id.clone()), move || {
            if let Some(engine) = engine.upgrade() {
                crate::private_io::within(Some(scope), || work(&engine));
            }
        });
    }

    /// `work` in `project`'s folder that nobody waits for, by its own thread.
    pub(crate) fn later_by(&self, project: String, work: impl FnOnce() + Send + 'static) {
        self.threads.add(Some(project), work);
    }

    /// Waits until `project`'s own thread has done what it was given before now.
    pub(crate) fn caught_up(&self, project: &str) {
        let (done, until) = std::sync::mpsc::channel::<()>();
        self.later_by(project.to_owned(), move || drop(done));
        let _ = until.recv();
    }

    /// The project run `id` is a root of.
    fn of_project(&self, id: &str) -> Option<String> {
        if self.run_table.is_ephemeral_child(&self.run_key(id)) {
            return None;
        }
        self.read_journal(|j| j.private_descriptor(id)).ok().flatten().map(|scope| scope.project_id)
    }

    /// `settle`, by the project's own thread, once however often it's told before it begins.
    pub(crate) fn settle_later(self: &Arc<Self>, project: String) {
        if !self.settling.lock().unwrap().insert(project.clone()) {
            return;
        }
        let engine = Arc::downgrade(self);
        self.threads.add(Some(project.clone()), move || {
            let Some(engine) = engine.upgrade() else { return };
            engine.settling.lock().unwrap().remove(&project);
            let Some(scope) = crate::private_io::verified_scopes().into_iter().find(|scope| scope.project_id == project) else {
                // The runs of a project that isn't open are settled once it is.
                engine.unsettled.lock().unwrap().remove(&Some(project));
                return;
            };
            let (_, failed) = crate::private_io::within(Some(scope), || engine.settle(Some(&project), true));
            let mut whys = engine.unsettled_why.lock().unwrap();
            let said = whys.remove(&project).map(|error| error.to_string());
            let news = failed.as_ref().is_some_and(|error| Some(error.to_string()) != said);
            whys.extend(failed.map(|error| (project, error)));
            drop(whys);
            if news {
                engine.notify_activity();
            }
        });
    }

    /// Reconcile a previous service incarnation without adopting or repeating authored work, and write the ends of this one's
    /// that were not written (`finish`). A live/unknown process birth keeps its obligation charged and nonterminal.
    /// A record that can't be written holds up no other; the error is the first such.
    pub(crate) fn reconcile(&self) -> io::Result<Vec<Execution>> {
        let mut failed = self.settle(None, true).1;
        for scope in crate::private_io::verified_scopes() {
            let project = scope.project_id.clone();
            failed = failed.or(crate::private_io::within(Some(scope), || self.settle(Some(&project), true)).1);
        }
        failed.map_or_else(|| self.nonterminal(1024), Err)
    }

    /// `reconcile`, of project `project_id` alone, which opens.
    pub(crate) fn reconcile_project(&self, project_id: &str) -> io::Result<()> {
        self.settle(Some(project_id), true).1.map_or(Ok(()), Err)
    }

    /// Settles the runs of project `of`, or those outside any: whether any changed, and the first error.
    fn settle(&self, of: Option<&str>, waits: bool) -> (bool, Option<io::Error>) {
        let scope = self.current_vault_scope();
        let (mut changed, mut failed) = self.write_ends(of, waits);
        let (mut settled, mut left) = (vec![], false);
        for id in self.read_journal(|journal| journal.active_ids(of)).unwrap_or_else(|error| { crate::journal::missed(&mut failed, "", &error); vec![] }) {
            let key = RunKey::new(scope.clone(), &id);
            if self.unwritten_ends.lock().unwrap().contains_key(&key) {
                continue;
            }
            let end = crate::private_journal::unit(true, || {
                let owned = self.owned.lock();
                match owned.contains(&key) {
                    true => Ok(None),
                    false => self.with_journal_deferred(|journal| Self::settle_orphan(journal, &id)).map(Some),
                }
            });
            match end {
                Ok(None) => {}
                Ok(Some((record, flush))) => {
                    left |= record.is_none();
                    if let Err(error) = flush.wait() {
                        left = true;
                        crate::journal::missed(&mut failed, &id, &error);
                    }
                    settled.extend(record);
                }
                // Forgotten with its project meanwhile.
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => {
                    left = true;
                    crate::journal::missed(&mut failed, &id, &error);
                }
            }
        }
        if !left && failed.is_none() && scope.is_none() {
            self.unsettled.lock().unwrap().remove(&of.map(str::to_owned));
        }
        // Before `ended`, which lets other programs run in a project. A rental's folders were emptied as its engine started.
        if self.backend.sealed_vault.is_none() {
            let roots: BTreeSet<_> = settled.iter().filter_map(|record| self.custody_root(&record.id).ok()).collect();
            roots.iter().for_each(|root| self.drop_left(root));
        }
        for record in &settled {
            self.ended(record);
            self.let_go(record);
        }
        changed |= !settled.is_empty();
        if changed {
            self.active.lock().unwrap().retain(|key, _| {
                key.scope != scope || self.state(&key.id).is_ok_and(|state| matches!(state, State::Starting | State::Running))
            });
            self.notify_activity();
        }
        (changed, failed)
    }

    /// Where run `id` stands, from its row: no folder is asked.
    pub(crate) fn state(&self, id: &str) -> io::Result<State> {
        match self.run_table.get(&self.run_key(id)) {
            Some(live) => Ok(live.state),
            None => self.read_journal(|j| j.state(id)),
        }
    }
    /// Run `id` as this machine keeps it in memory until it ends; None once it has. No folder is asked, so locks may be held.
    fn going(&self, id: &str) -> io::Result<Option<Execution>> {
        let record = match self.run_table.get(&self.run_key(id)) {
            Some(live) => Ok(live),
            None => crate::private_journal::for_all(|| self.read_journal(|j| j.get(id))),
        };
        match record {
            Ok(record) => Ok(Some(record).filter(|record| !record.state.terminal())),
            Err(error) if crate::private_journal::lacks(&error) => Ok(None),
            Err(error) => Err(error),
        }
    }
    pub(crate) fn state_in_scope(&self, key: &RunKey) -> io::Result<State> {
        crate::sealed_vault::within_scope_opt(key.scope.as_deref(), || self.state(&key.id))
    }

    /// `fail_unstarted`, by a thread that others wait for: a project's own thread writes it, and until then the run counts as ended.
    pub(crate) fn refuse(self: &Arc<Self>, id: &str, code: &str, reason: impl Into<String>) -> io::Result<()> {
        self.refuse_as(id, crate::journal::Failure::machine(code, reason))
    }
    pub(crate) fn refuse_as(self: &Arc<Self>, id: &str, failure: crate::journal::Failure) -> io::Result<()> {
        let Some(project) = self.of_project(id) else { return self.fail_as(id, failure).map(drop) };
        self.unwritten_ends.lock().unwrap().entry(self.run_key(id)).or_insert((Outcome::Failed(failure), vec![]));
        self.settle_later(project);
        Ok(())
    }

    /// Finishes the runs of project `of`, or those outside any, that couldn't be when they ended (`keep_end`): whether any changed, and the
    /// first error. If it `waits` for another program, then for all together as long as for one.
    fn write_ends(&self, of: Option<&str>, mut waits: bool) -> (bool, Option<io::Error>) {
        let (scope, mut changed, mut failed) = (self.current_vault_scope(), false, None);
        let mut ends: Vec<_> = self.unwritten_ends.lock().unwrap().iter()
            .filter(|(key, _)| key.scope == scope).map(|(key, end)| (key.clone(), end.clone())).collect();
        ends.retain(|(key, _)| self.of_project(&key.id).as_deref() == of);
        for (key, (outcome, processes)) in ends {
            // Its own thread may still be ending it.
            if self.owns_key(&key) { continue; }
            if self.is_away(self.read_journal(|j| j.private_descriptor(&key.id)).ok().flatten().as_ref()) { continue; }
            let open = if waits { Ok(()) } else { self.writable(&key.id) };
            let record = open.and_then(|()| self.get(&key.id));
            if record.as_ref().is_err_and(|error| error.kind() == io::ErrorKind::NotFound) {
                // Forgotten with its project.
                self.unwritten_ends.lock().unwrap().remove(&key);
                continue;
            }
            let written = record.and_then(|record| match (record.state, outcome) {
                // Refused (`refuse`).
                (State::Queued, Outcome::Failed(failure)) if record.waiting_reason.is_none() => {
                    let written = self.fail_as(&key.id, failure.clone());
                    self.keep_end(&key, Outcome::Failed(failure), vec![], written).map(|_| true)
                }
                (State::Queued, outcome) => self.write_preparation_end(&key.id, outcome).map(|record| { self.ended(&record); true }),
                // One stuck in the kernel runs nothing again (`settle`).
                (_, outcome) if all_ended(&processes) || platform::contain::all_stuck(&processes) => self.finish(&key.id, outcome).map(|_| {
                    self.prune_if_parent_terminal(&key.id);
                    true
                }),
                // Their exit wakes dispatch (`watch_process`), and so does one found stuck (`Pool::watch_stuck`).
                _ if record.pending_completion.is_some() => Ok(false),
                (_, outcome) => self.defer_completion(&key.id, outcome, processes).map(|()| true),
            });
            match written {
                Ok(took) => changed |= took,
                Err(error) => {
                    waits &= !crate::journal::unwritten(&error);
                    self.folder_gone(&key.id, &error);
                    crate::journal::missed(&mut failed, &key.id, &error);
                }
            }
        }
        (changed, failed)
    }

    /// As this machine stops: what the journal hasn't taken goes once more, what runs were told and then how they ended.
    pub(crate) fn write_last(self: &Arc<Self>) {
        self.away.lock().unwrap().clear();
        let said = |error: io::Error| tracing::warn!("how a run ended couldn't be written: {}", crate::private_io::kind(&error));
        let ends: Vec<RunKey> = self.unwritten_ends.lock().unwrap().keys().filter(|key| key.scope.is_none()).cloned().collect();
        ends.iter().filter_map(|key| self.of_project(&key.id)).collect::<BTreeSet<_>>().into_iter().for_each(|project| self.settle_later(project));
        self.write_told();
        for scope in self.dispatch_scopes() {
            if let (_, Some(error)) = crate::sealed_vault::within_scope_opt(scope.as_deref(), || self.write_ends(None, true)) {
                said(error);
            }
        }
        std::mem::take(&mut *self.unsettled_why.lock().unwrap()).into_values().for_each(said);
    }

    /// Ends or requeues active run `id`, which no process of this incarnation runs, once its own process has ended. Answers its record
    /// if it did.
    fn settle_orphan(journal: &mut Journal, id: &str) -> io::Result<Option<Execution>> {
        let record = journal.get(id)?;
        if !matches!(record.state, State::Starting | State::Running) {
            return Ok(None);
        }
        if let Some(pending) = record.held_outcome() {
            // A known outcome is never requeued or replaced by owner loss.
            return match pending.exited() {
                Ok(true) => journal.finish(id, pending.outcome).map(Some),
                Ok(false) => Ok(None),
                Err(error) => {
                    tracing::warn!("execution {id}: pending exit unproven: {error}");
                    Ok(None)
                }
            };
        }
        match record.process.as_ref() {
            None => (),
            Some(birth) if is_own_birth(birth) => (),
            Some(birth) => match birth.ended() {
                Ok(true) => (),
                Ok(false) => return Ok(None),
                Err(error) => {
                    tracing::warn!("execution {id}: cannot prove executor termination: {error}");
                    return Ok(None);
                }
            },
        }
        let settled = if record.state == State::Starting {
            journal.requeue_unstarted(id)?
        } else if record.cancel_actor.is_some() {
            // A journaled cancel ends it CANCELED, however it stopped.
            journal.finish(id, Outcome::Canceled)?
        } else {
            // One plain line for its user (cl-1268); how this incarnation knows, in its log.
            let failure = if record.process.is_none() {
                tracing::warn!(execution = %id, "owner lost after executor return and before durable output custody; CPU output work is not replayed; the historical executor is not owned by this invocation");
                crate::journal::Failure::machine("output_owner_lost", "<machine>'s worker stopped as this run's outputs were being saved, so the run did not finish. Run it again.")
            } else {
                tracing::warn!(execution = %id, "owner lost before durable result custody; exact executor birth has ended; started work will not be replayed");
                crate::journal::Failure::machine("machine_stopped", "<machine>'s worker stopped while this run was going, so the run did not finish. Run it again.")
            };
            journal.finish(id, Outcome::Failed(failure))?
        };
        Ok(Some(settled))
    }

    fn bound_custody_inline(
        &self,
        id: &str,
        output_root: &Path,
        value: Value,
        paths: Vec<String>,
        bindings: Vec<crate::journal::AssetBinding>,
        inline_blobs: &HashMap<String, Vec<u8>>,
    ) -> io::Result<ResultRecord> {
        let mut result = self.custody_inline(id, output_root, value, paths, &bindings, inline_blobs)?;
        let mut identities = HashSet::new();
        for binding in &bindings {
            if !identities.insert(&binding.asset_ref)
                || !result
                    .artifacts
                    .iter()
                    .any(|a| a.name == binding.relative_path && a.length == binding.length)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "output binding does not name one held artifact",
                ));
            }
        }
        result.asset_bindings = bindings;
        Ok(result)
    }

    fn custody_inline(
        &self,
        id: &str,
        output_root: &Path,
        value: Value,
        paths: Vec<String>,
        bindings: &[crate::journal::AssetBinding],
        inline_blobs: &HashMap<String, Vec<u8>>,
    ) -> io::Result<ResultRecord> {
        if paths.is_empty() {
            // Pure JSON/text result: zero `results/<id>` directory creation or directory fsync (`cl-1495`).
            return Ok(ResultRecord {
                value,
                artifacts: vec![],
                asset_bindings: vec![],
                adjustments: vec![],
            });
        }
        let blob_scope = self.blob_scope_for_run(id)?;
        // Ephemeral child runs store intermediate media strictly in Engine's zero-copy tenant-scoped
        // `BlobStore` (`memfd`/shm) — zero disk files, zero `sync_all`, zero plaintext spill for
        // encrypted/private scopes (`cl-1495`).
        if self.is_ephemeral_child(id) {
            let mut artifacts = Vec::with_capacity(paths.len());
            for name in paths {
                let media_type = bindings
                    .iter()
                    .find(|b| b.relative_path == name)
                    .map(|b| b.media_type.as_str())
                    .unwrap_or("application/octet-stream");
                let existing_blob = name
                    .strip_prefix("blob:")
                    .or_else(|| name.strip_prefix("sha256-"))
                    .and_then(crate::blob_store::BlobId::from_digest_str)
                    .and_then(|hex| {
                        let bk = blob_scope.key(hex);
                        if self.blobs.is_owned_by(&bk, id) {
                            self.blobs.meta(&bk).map(|meta| (bk, meta))
                        } else {
                            None
                        }
                    });
                let meta = if let Some(bytes) = inline_blobs.get(&name) {
                    self.blobs.put_bytes(&blob_scope, Some(id), bytes, media_type)?
                } else if let Some((bk, meta)) = existing_blob {
                    self.blobs.pin_for_owner(&bk, id);
                    meta
                } else {
                    let mut source = open_artifact(output_root, Path::new(&name))?;
                    self.blobs.put_reader(&blob_scope, Some(id), &mut source, media_type)?
                };
                artifacts.push(Artifact {
                    name,
                    path: meta.id.artifact_path(),
                    sha256: meta.id.to_hex(),
                    length: meta.length,
                });
            }
            return Ok(ResultRecord {
                value,
                artifacts,
                asset_bindings: vec![],
                adjustments: vec![],
            });
        }
        let encrypt = self.private_storage(id)?.is_none() && self.is_encrypted_fallback();
        let storage_root = self.custody_root(id)?;
        let destination = storage_root.join("results").join(id);
        if !encrypt {
            create_dir_below(&storage_root, &destination)?;
        }
        let mut artifacts = Vec::new();
        for (index, name) in paths.into_iter().enumerate() {
            let blob_hit = name
                .strip_prefix("blob:")
                .or_else(|| name.strip_prefix("sha256-"))
                .and_then(crate::blob_store::BlobId::from_digest_str)
                .map(|blob_id| blob_scope.key(blob_id))
                .filter(|bk| self.blobs.is_owned_by(bk, id));
            let mut source: Box<dyn Read> = if let Some(bytes) = inline_blobs.get(&name) {
                Box::new(io::Cursor::new(bytes.as_slice()))
            } else if let Some(bk) = blob_hit {
                Box::new(self.blobs.open_part(&bk)?)
            } else {
                Box::new(open_artifact(output_root, Path::new(&name))?)
            };
            if encrypt {
                let scope = self.active_scope()?;
                let (digest, length, rel) =
                    scope.seal_result_stream(id, index, source, !self.zero_trace)?;
                artifacts.push(Artifact {
                    name,
                    path: rel,
                    sha256: digest,
                    length,
                });
                continue;
            }
            let temporary = destination.join(format!("{index}.pending"));
            let mut output =
                platform::durable::Mode::mode(OpenOptions::new().write(true).create_new(true), 0o600)
                    .open(&temporary)?;
            let mut hash = tensorfs::sha256::Sha256::new();
            let mut length = 0;
            let mut buffer = [0; 64 * 1024];
            loop {
                let count = source.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                output.write_all(&buffer[..count])?;
                hash.update(&buffer[..count]);
                length += count as u64;
            }
            let digest = tensorfs::sha256::hex(&hash.finish());
            platform::durable::set_file_mode(&output, 0o400)?;
            if !self.zero_trace {
                output.sync_all()?;
            }
            let filename = format!("{index}-{digest}");
            fs::rename(&temporary, destination.join(&filename))?;
            artifacts.push(Artifact {
                name,
                path: format!("results/{id}/{filename}"),
                sha256: digest,
                length,
            });
        }
        if !self.zero_trace && !encrypt {
            platform::durable::sync_dir(&destination)?;
            platform::durable::sync_dir(&storage_root.join("results"))?;
        }
        Ok(ResultRecord {
            value,
            artifacts,
            asset_bindings: vec![],
            adjustments: vec![],
        })
    }

    /// A held result file. Custody hashed it once as it took it (`custody`); a read serves it.
    /// Whether nothing reads a run's result copies any more: its outputs are held and its outcome kept for its client
    /// (`commit_public_terminal`), or, for a call, its parent ended, having read them.
    pub(crate) fn result_copies_spent(&self, id: &str) -> io::Result<bool> {
        let record = self.get(id)?;
        if !record.state.terminal() {
            return Ok(false);
        }
        match record.invocation.parent.as_str() {
            "" => Ok(self.kept_outcome(id)?.is_some()),
            parent => Ok(self.get(parent).map_or_else(|e| e.kind() == io::ErrorKind::NotFound, |parent| parent.state.terminal())),
        }
    }

    pub(crate) fn open_result(&self, id: &str, index: usize) -> io::Result<crate::ephemeral::Part> {
        let record = self.get(id)?;
        let private = self.private_storage(id)?;
        let unlocked = if private.is_none() && self.is_encrypted_fallback() {
            Some(self.active_scope()?)
        } else {
            None
        };
        let artifact = record
            .result
            .as_ref()
            .and_then(|result| result.artifacts.get(index).cloned())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "durable result artifact is unavailable",
                )
            })?;
        let blob_scope = self.blob_scope_for_record(&record);
        if let Some(bk) = artifact
            .path
            .strip_prefix("blob:")
            .and_then(crate::blob_store::BlobId::from_digest_str)
            .or_else(|| crate::blob_store::BlobId::from_digest_str(&artifact.sha256))
            .map(|bid| blob_scope.key(bid))
            .filter(|bk| self.blobs.contains(bk))
        {
            return self.blobs.open_part(&bk);
        }
        if let Some(scope) = unlocked {
            let file = File::open(scope.result_path(&artifact.path))?;
            return scope.open_result_part(file, id, index, artifact.length);
        }
        let file = open_artifact(&self.custody_root(id)?, Path::new(&artifact.path))?;
        if file.metadata()?.len() != artifact.length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "durable result content changed",
            ));
        }
        Ok(crate::ephemeral::Part::File(file))
    }
}

struct RetiringProjectGuard<'a> {
    set: &'a Mutex<HashSet<String>>,
    project_id: String,
}

impl Drop for RetiringProjectGuard<'_> {
    fn drop(&mut self) {
        self.set
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.project_id);
    }
}

fn overlay_observation(
    scope: Option<&str>,
    record: &mut Execution,
    owned: &HashSet<RunKey>,
    progress: &HashMap<RunKey, ProgressSnapshot>,
) {
    if record.state.terminal() {
        return;
    }
    let key = RunKey::new(scope.map(str::to_owned), &record.id);
    if !owned.contains(&key) && record.state == State::Running {
        // A new owner cannot reproduce lost volatile events. Its snapshot advances to
        // the old reservation ceiling so clients' numeric cursors never move backward.
        record.revision = record.revision.max(record.revision_ceiling);
    }
    if let Some(snapshot) = progress.get(&key) {
        snapshot.overlay(record);
    }
}


/// What the machine's runs show besides their journal (who supervises them, their progress), for readers that never wait on a
/// writer (cl-1202): a writer changes it under `lock`, which it may hold across a journal commit waiting for the disk; the
/// change is shown as the lock is let go, and a reader takes the last shown, waiting on nothing but a pointer's copy. Readers
/// take it before the journal row, so a row read after a change is never older than what it overlays.
#[derive(Default)]
struct Watched<T> {
    live: Mutex<T>,
    shown: Mutex<Arc<T>>,
}

impl<T: Clone> Watched<T> {
    fn lock(&self) -> Writing<'_, T> {
        let live = self.live.lock().unwrap();
        #[cfg(test)]
        crate::private_journal::others_need(1);
        Writing { live, shown: &self.shown, changed: false }
    }
    fn shown(&self) -> Arc<T> {
        self.shown.lock().unwrap().clone()
    }
}

struct Writing<'a, T: Clone> {
    live: std::sync::MutexGuard<'a, T>,
    shown: &'a Mutex<Arc<T>>,
    changed: bool,
}

impl<T: Clone> std::ops::Deref for Writing<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.live
    }
}

impl<T: Clone> std::ops::DerefMut for Writing<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.changed = true;
        &mut self.live
    }
}

impl<T: Clone> Drop for Writing<'_, T> {
    fn drop(&mut self) {
        #[cfg(test)]
        crate::private_journal::others_need(-1);
        if self.changed {
            *self.shown.lock().unwrap() = Arc::new((*self.live).clone());
        }
    }
}

/// A run's spool: removed once the run is settled, whatever the outcome. Its outputs are in
/// custody by then (results and the store), so the spool would be a third copy.
pub(crate) struct Spool(pub PathBuf);
impl Drop for Spool {
    fn drop(&mut self) {
        if self.0.as_os_str().is_empty() {
            return;
        }
        // remove_dir_all never follows a symlink the package planted inside.
        if let Err(error) = fs::remove_dir_all(&self.0) {
            if error.kind() != io::ErrorKind::NotFound {
                // A private project's spool is in its view's machine area, whose path names the project: never in the log (cl-1259).
                if self.0.components().any(|part| part.as_os_str() == crate::private_io::AREA) {
                    tracing::warn!("a private run's spool: {error}");
                } else {
                    tracing::warn!("spool {}: {error}", self.0.display());
                }
            }
        }
    }
}

/// Walk relative components using openat+NOFOLLOW: no symlink or parent escape races.
pub(crate) fn open_artifact(root: &Path, path: &Path) -> io::Result<File> {
    let parts: Vec<_> = path
        .components()
        .map(|component| match component {
            Component::Normal(name) => Ok(name),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "artifact path must contain only relative normal components",
            )),
        })
        .collect::<io::Result<_>>()?;
    if parts.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "empty artifact path",
        ));
    }
    #[cfg(unix)]
    {
        use rustix::fs::{openat, Mode, OFlags};
        let mut directory = File::open(root)?;
        for (index, name) in parts.iter().enumerate() {
            let final_component = index + 1 == parts.len();
            // O_PATH inspects the final inode without opening devices or blocking on FIFOs; where
            // there is none, O_NONBLOCK keeps a FIFO from blocking and only a regular file is kept.
            #[cfg(target_os = "linux")]
            let last = OFlags::PATH;
            #[cfg(not(target_os = "linux"))]
            let last = OFlags::RDONLY | OFlags::NONBLOCK;
            let flags = OFlags::CLOEXEC
                | OFlags::NOFOLLOW
                | if final_component {
                    last
                } else {
                    OFlags::RDONLY | OFlags::DIRECTORY
                };
            let file = File::from(openat(&directory, *name, flags, Mode::empty())?);
            if final_component {
                if !file.metadata()?.is_file() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "artifact is not a regular file",
                    ));
                }
                // Reopen this exact, retained regular inode through our descriptor, not its name.
                #[cfg(target_os = "linux")]
                return File::open(format!("/proc/self/fd/{}", file.as_raw_fd()));
                #[cfg(not(target_os = "linux"))]
                return Ok(file);
            }
            directory = file;
        }
        unreachable!()
    }
    // Windows has no descriptor-relative open: every component is checked to be no link, the
    // last opened without following one and kept only when it is a regular file.
    #[cfg(windows)]
    {
        let mut path = root.to_path_buf();
        for (index, name) in parts.iter().enumerate() {
            path.push(name);
            let metadata = fs::symlink_metadata(&path)?;
            if metadata.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "an artifact path never crosses a link",
                ));
            }
            if index + 1 < parts.len() {
                continue;
            }
            let file = platform::durable::open_nofollow(&path, OpenOptions::new().read(true))?;
            if !file.metadata()?.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "artifact is not a regular file",
                ));
            }
            return Ok(file);
        }
        unreachable!()
    }
}

fn private_idle(journal: &Journal, project_id: &str) -> io::Result<()> {
    if journal.private_active(project_id)? {
        return Err(io::Error::new(io::ErrorKind::ResourceBusy, "private executions must finish or cancel before closing their storage"));
    }
    Ok(())
}

fn project_held() -> io::Error {
    io::Error::new(io::ErrorKind::AlreadyExists, "a folder still holds this project")
}

/// The folders project `project_id` ran in.
fn ran_in(journal: &Journal, project_id: &str) -> io::Result<BTreeSet<PathBuf>> {
    Ok(journal.project_roots()?.remove(project_id).unwrap_or_default())
}

/// Whether one of `folders`, `ended` aside, still holds project `project_id`. One may never answer: never asked with a lock held.
fn one_holds(folders: &BTreeSet<PathBuf>, project_id: &str, ended: Option<&Path>) -> bool {
    folders.iter().any(|root| root.is_absolute() && ended != Some(root.as_ref()) && holds_project(root, project_id))
}

/// Whether `root` still holds project `project_id`: its execution marker names it. One that can't be read holds it.
fn holds_project(root: &Path, project_id: &str) -> bool {
    match fs::read(root.join(api::machine::LOCAL_PRIVATE_MARKER)) {
        Ok(raw) => serde_json::from_slice::<api::machine::LocalPrivateMarker>(&raw).map_or(true, |marker| marker.storage.project_id == project_id),
        Err(error) => error.kind() != io::ErrorKind::NotFound,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    /// cl-1656: a run that was ready waited a second for another program, which was Engine, emptying its journal's log.
    #[test]
    fn the_journals_own_emptying_refuses_no_write() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open(&dir.path().join("engine"), store).unwrap();
        let done = AtomicBool::new(false);
        std::thread::scope(|threads| {
            threads.spawn(|| while !done.load(Ordering::Relaxed) { engine.empty_wal(); });
            let refused = (0..200).filter(|_| engine.writable("run").is_err()).count();
            done.store(true, Ordering::Relaxed);
            assert_eq!(refused, 0);
        });
    }

    /// A file that two runs name goes with the last of them, in either order. It stays while anything needs it: a run that reads it or has
    /// yet to, a held result, somebody's lease, one who puts it there again, or one who has it open. After a stop in the middle, or once
    /// it's closed, the next start has neither the file nor any use of it left.
    #[test]
    fn a_file_of_two_runs_goes_with_the_last_of_them() {
        let bytes = &b"where a segment ends"[..];
        let file = tensorfs::format::ObjectRef::of(bytes);
        let (dir, slot) = (tempfile::tempdir().unwrap(), std::cell::RefCell::new(None::<Arc<Engine>>));
        let machine = dir.path().join("machine");
        let starts = || {
            slot.take();
            // In the order of the machine's start: until its leases are looked through, the store deletes nothing.
            let (writer, store) = crate::storage::open_writer(&dir.path().join("store"), false, None).unwrap();
            let service = crate::service::Service::open(&machine, &dir.path().join("generations"), 1, store).unwrap();
            service.configure_store_writer(writer);
            crate::objects::restore(&service.engine).unwrap();
            service.complete_store_reconciliation().unwrap();
            service.force_stop().unwrap();
            drop(service);
            let engine = Engine::open(&machine.join("execution"), crate::storage::open(&dir.path().join("store")).unwrap()).unwrap();
            crate::objects::restore(&engine).unwrap();
            slot.replace(Some(engine));
        };
        starts();
        let now = || slot.borrow().clone().unwrap();
        let accepted = |id: &str, reads: &[tensorfs::format::ObjectRef]| {
            let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(id.as_bytes()));
            let run = crate::journal::Accepting { id, digest: &digest, invocation: Default::default(), objects: reads, spec: b"{}" };
            now().accept_runs("actor", vec![run], false).unwrap().remove(0).unwrap().0.id
        };
        let begins = |id: &str, reads: &[tensorfs::format::ObjectRef]| {
            let run = accepted(id, reads);
            assert!(now().with_journal(|j| j.claim(&run, 0)).unwrap());
            run
        };
        let done = || Outcome::Completed(crate::journal::ResultRecord { value: json!({}), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] });
        let ends = |run: &str| drop(now().finish(run, done()).unwrap());
        let makes = |id: &str| {
            let run = begins(id, &[]);
            crate::products::retain(&now(), "actor", &run, &format!("owner:{id}:latents:0"), &mut &*bytes, &file).unwrap();
            ends(&run);
        };
        let goes = |id: &str| assert!(now().purge_run_artifacts(Some("actor"), id, true).unwrap());
        // Nor may the store take it when it's short of room.
        let stays = |why: &str| {
            now().run_store().collect_garbage(u64::MAX, Duration::ZERO).unwrap();
            assert!(now().run_store().holds(&file), "{why}");
        };
        let gone = |why: &str| {
            assert!(!now().run_store().holds(&file), "{why}: the file is still there");
            let uses = fs::read_dir(dir.path().join("store/uses")).unwrap().flatten().filter(|at| fs::read_to_string(at.path()).is_ok_and(|names| names.contains(&file.sha256)));
            assert_eq!(uses.count(), 0, "{why}: a use of it is left");
            assert!(now().read_journal(|j| j.purges_owed()).unwrap().1.is_empty(), "{why}");
            assert!(crate::objects::Objects::new(now()).read("actor", &file.id()).unwrap().is_none(), "{why}");
        };
        for (first, last) in [("one", "two"), ("two", "one")] {
            makes("one");
            makes("two");
            goes(first);
            stays("the other made it too");
            goes(last);
            gone(last);
        }

        makes("made");
        let reads = begins("reads", std::slice::from_ref(&file));
        goes("made");
        stays("a run that's going reads it");
        ends(&reads);
        stays("a run that's over read it");
        goes("reads");
        gone("reads");
        makes("made");
        ends(&begins("read", std::slice::from_ref(&file)));
        goes("read");
        stays("who made it is still there");
        now().create_artifact_lease("somebody's", "actor", &file, i64::MAX, 0).unwrap();
        goes("made");
        stays("somebody has a lease on it");
        now().release_artifact_lease("actor", "somebody's").unwrap();
        gone("the lease");

        makes("made");
        let (holds, computation) = (accepted("holds", &[]), "sha256:a-cut-out");
        now().with_journal(|j| {
            j.bind_prepared(&holds, Default::default(), "holds", crate::journal::CallMemo { computation: computation.into(), ..Default::default() }, None)?;
            j.claim(&holds, 0)?;
            let held = crate::journal::HeldMemo { actor: "actor".into(), computation: computation.into(), record: b"{}".to_vec(), objects: vec![file.sha256.clone()] };
            j.finish_observed(&holds, done(), None, Some(held))
        }).unwrap();
        goes("made");
        stays("a result that's held for reuse names it");
        goes("holds");
        gone("the held result");

        makes("made");
        let mut open = now().open_run_part(None, &file).unwrap();
        goes("made");
        let mut read = vec![];
        open.read_to_end(&mut read).unwrap();
        assert_eq!(read, bytes);
        drop(open);
        starts();
        gone("one who had it open");
        makes("made");
        let (_, puts) = now().run_store().put_pinned(bytes, Some(&file)).unwrap();
        goes("made");
        stays("somebody puts it there again");
        now().with_journal(|j| j.bind_object("actor", &file)).unwrap();
        drop(puts);
        let reads = begins("reads", std::slice::from_ref(&file));
        makes("another");
        goes("another");
        stays("it was put there for this run");
        ends(&reads);
        goes("reads");
        gone("what was put there again");

        // The machine stops once the runs are deleted, before their files are.
        for id in ["one", "two"] { makes(id); }
        for id in ["one", "two"] { assert!(now().with_journal(|j| j.purge_execution(Some("actor"), id, true)).unwrap().purged); }
        assert!(now().run_store().holds(&file));
        starts();
        gone("a stop in between");
        // One that's cut short on the disk goes as well, and one that's no file there any more keeps no other.
        let at = |file: &tensorfs::format::ObjectRef| now().run_store().path(file).unwrap();
        let whole = tensorfs::format::ObjectRef::of(b"another");
        for no_file in [false, true] {
            makes("made");
            let run = begins("another", &[]);
            crate::products::retain(&now(), "actor", &run, "owner:another:latents:0", &mut &b"another"[..], &whole).unwrap();
            ends(&run);
            fs::remove_file(at(&file)).unwrap();
            if no_file { fs::create_dir(at(&file)).unwrap() } else { fs::write(at(&file), b"where").unwrap() }
            goes("made");
            goes("another");
            assert!(!at(&whole).exists());
            assert_eq!(at(&file).exists(), no_file);
            if no_file { fs::remove_dir(at(&file)).unwrap(); starts(); }
            gone("a damaged one");
        }
        // Of these two only one was deleted.
        for id in ["one", "two"] { makes(id); }
        assert!(now().with_journal(|j| j.purge_execution(Some("actor"), "one", true)).unwrap().purged);
        starts();
        stays("the other is still there after a stop");
        goes("two");
        gone("the other, after a stop");
    }

    /// A run accepted just before the machine stops registers its preparation after the stop went by.
    #[test]
    fn a_preparation_that_registers_after_the_stop_ends_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open(&dir.path().join("engine"), store).unwrap();
        engine.stop_preparations();
        let late = engine.stoppable("late");
        assert!(late.stop.is_cancelled() && late.interrupted());
    }

    #[test]
    fn an_upload_is_either_published_or_canceled() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open(&dir.path().join("engine"), store).unwrap();
        let accept = |id: &str| {
            let invocation = crate::journal::Invocation { package: "_/model".into(), entrypoint: "upload".into(), ..Default::default() };
            let accepting = crate::journal::Accepting { id, digest: &format!("sha256:{:064x}", id.len()), invocation, objects: &[], spec: b"{}" };
            engine.accept_runs("actor", vec![accepting], false).unwrap().remove(0).unwrap().0.id
        };

        // Written as canceled, and its stop still waits for the disk.
        let run = accept("canceled");
        let upload = engine.stoppable(&run);
        let cancel = || engine.with_journal(|journal| journal.cancel_observed(&run, "actor", None));
        let (record, ..) = stop_preparation(&mut engine.preparations.lock().unwrap(), &engine.unwritten_ends, &engine.run_key(&run), cancel).unwrap();
        assert!(record.state == State::Canceled && !upload.stop.is_cancelled());
        assert!(!upload.commit(), "a canceled upload was published");

        // Published first: neither cancel reaches it, also when another program keeps its end from being written.
        let run = accept("published");
        let upload = engine.stoppable(&run);
        assert!(upload.commit());
        let neither_cancels = || {
            for answer in [engine.cancel(&run, "actor"), engine.cancel_run("actor", "published")] {
                assert_eq!(answer.map(|record| record.state).map_err(|error| error.kind()), Err(io::ErrorKind::ResourceBusy));
            }
        };
        neither_cancels();
        engine.with_journal(|journal| journal.give_up_after(std::time::Duration::from_millis(20))).unwrap();
        let other = rusqlite::Connection::open(dir.path().join("engine/executions.sqlite3")).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        let result = ResultRecord { value: json!({}), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] };
        assert!(engine.end_preparation(&run, Outcome::Completed(result)).is_err());
        drop(upload);
        other.execute_batch("COMMIT").unwrap();
        neither_cancels();
        engine.reconcile().unwrap();
        let ended = engine.get(&run).unwrap();
        assert!(ended.state == State::Completed && ended.cancel_actor.is_none());
    }

    /// A worker counts each part's bytes from its own start: an answer said in two parts, one after a thought, is whole, and words
    /// it says again are told once.
    #[test]
    fn a_part_of_an_answer_goes_on_from_the_part_before() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open(&dir.path().join("engine"), store).unwrap();
        engine.owned.lock().insert(engine.run_key("r1"));
        for (part_index, part_kind, sequence, byte_offset, delta) in [
            (0, "text", 1, 0, "I'll look."),
            (1, "thinking", 2, 0, "Where is it?"),
            (2, "text", 3, 0, " It's "),
            (2, "text", 4, 6, "here."),
            (2, "text", 4, 6, "here."),
        ] {
            let frame = executor_api::TextFrame {
                output: "text".into(),
                delta: delta.into(),
                part_kind: part_kind.into(),
                part_index,
                sequence,
                byte_offset,
                ..Default::default()
            };
            engine.observe_text("r1", &frame);
        }
        let told: Vec<(Said, String)> = engine
            .texts_after("r1", &mut BTreeMap::new())
            .into_iter()
            .map(|news| (news.of.2, news.words))
            .collect();
        assert_eq!(
            told,
            [
                (Said::Thinking, "Where is it?".to_owned()),
                (Said::Answer, "I'll look. It's here.".to_owned())
            ]
        );
        // Its last word is told as that at once, to one who has heard all of them too.
        let mut heard = Heard::new();
        engine.texts_after("r1", &mut heard);
        assert!(!engine.texts_untold("r1", &heard));
        engine.observe_text("r1", &executor_api::TextFrame { output: "text".into(), ended: true, ..Default::default() });
        assert!(engine.texts_untold("r1", &heard));
        let told: Vec<_> = engine.texts_after("r1", &mut heard).into_iter().map(|news| (news.of.2, news.words, news.ended)).collect();
        assert_eq!(told, [(Said::Thinking, String::new(), true), (Said::Answer, String::new(), true)]);
        assert!(!engine.texts_untold("r1", &heard) && engine.texts_after("r1", &mut heard).is_empty());
    }

    /// Project `project` open in the folder `at`, at its `generation`.
    fn project_open(project: &str, at: &Path, generation: u64) -> api::machine::LocalPrivateStorage {
        project_open_as(project, at, generation, true)
    }

    fn project_open_as(project: &str, at: &Path, generation: u64, ordinary: bool) -> api::machine::LocalPrivateStorage {
        let storage = api::machine::LocalPrivateStorage { project_id: project.to_owned(), generation, view_root: at.to_owned(), ordinary };
        let marker = api::machine::LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: format!("{generation:064x}") };
        fs::write(at.join(api::machine::LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        crate::private_io::register(&storage, &marker.token, "actor").unwrap();
        storage
    }

    fn accepted_in<'a>(id: &'a str, storage: &api::machine::LocalPrivateStorage) -> crate::journal::Accepting<'a> {
        let invocation = Invocation { local_private: Some(storage.clone()), ..Default::default() };
        crate::journal::Accepting { id, digest: "sha256:a", invocation, objects: &[], spec: b"{}" }
    }

    fn goes_in(engine: &Engine, id: &str, storage: &api::machine::LocalPrivateStorage) -> String {
        let id = engine.accept_runs("actor", vec![accepted_in(id, storage)], true).unwrap().remove(0).unwrap().0.id;
        assert!(engine.with_journal(|j| j.claim(&id, 1)).unwrap());
        id
    }

    #[cfg(unix)]
    fn goes_in_none(engine: &Engine, id: &str) -> String {
        let accepting = crate::journal::Accepting { id, digest: "sha256:a", invocation: Invocation::default(), objects: &[], spec: b"{}" };
        let id = engine.accept_runs("actor", vec![accepting], true).unwrap().remove(0).unwrap().0.id;
        engine
            .with_journal(|j| {
                assert!(j.claim(&id, 1)?);
                j.register_process(&id, Birth::own()?)?;
                j.running(&id, None).map(drop)
            })
            .unwrap();
        id
    }

    fn failed() -> Outcome {
        Outcome::Failed(crate::journal::Failure::executor("failed", "author", "test", "it ended"))
    }

    fn ends(engine: &Engine, id: &str) {
        engine.finish(id, failed()).unwrap();
        engine.over(&engine.run_key(id));
    }

    /// Its project's folder isn't there, so its end can't be written.
    fn ends_unwritten(engine: &Engine, id: &str) {
        engine.finish(id, failed()).unwrap_err();
        engine.over(&engine.run_key(id));
    }

    /// Its project's folder is back, and the engine has seen it.
    fn is_found(engine: &Arc<Engine>, storage: &api::machine::LocalPrivateStorage) {
        engine.look_for_folders();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while engine.is_away(Some(storage)) {
            assert!(std::time::Instant::now() < until, "nothing finds the folder");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    fn waits_in(engine: &Engine, id: &str, storage: &api::machine::LocalPrivateStorage) -> String {
        let id = engine.accept_runs("actor", vec![accepted_in(id, storage)], true).unwrap().remove(0).unwrap().0.id;
        engine.mark_owned_for_test(&id, false);
        id
    }

    fn unfinished(engine: &Engine, project: &str) -> usize {
        engine.read_journal(|journal| engine.unfinished(journal, project)).unwrap().len()
    }

    /// An engine, a project's id, the folder it's made in and the one it moves to.
    fn a_project_to_move() -> (tempfile::TempDir, Arc<Engine>, String, PathBuf, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let base = platform::durable::canonical(dir.path()).unwrap();
        let engine = Engine::open(&base.join("engine"), crate::storage::open(&base.join("store")).unwrap()).unwrap();
        fs::create_dir(base.join("was")).unwrap();
        (dir, engine, crate::uuid::simple().to_string(), base.join("was"), base.join("now"))
    }

    /// cl-1659: only a write that begins the journal's log anew is refused with the disk. It goes once the disk takes it.
    #[cfg(unix)]
    #[test]
    fn a_run_ends_though_the_journal_was_empty_as_the_disk_refused_it() {
        let (_dir, engine, ..) = a_project_to_move();
        let run = goes_in_none(&engine, "run");
        let disk = engine.with_journal(|j| Ok(j.committed().0)).unwrap();
        disk.set_wal(true);
        engine.with_journal(|_| Ok(())).unwrap();
        engine.empty_wal();
        disk.refuse(true);
        for _ in 0..2 {
            assert!(crate::journal::unwritten(&engine.finish(&run, failed()).unwrap_err()));
        }
        disk.refuse(false);
        assert_eq!(engine.finish(&run, failed()).unwrap().state, State::Failed);
    }

    /// cl-1659: an earlier engine left an outcome, and there's no room to write its log anew. Nobody knows whether it's on the disk, so it's
    /// told once all of that is.
    #[cfg(unix)]
    #[test]
    fn an_outcome_that_an_earlier_engine_left_waits_for_the_disk() {
        use std::os::unix::fs::PermissionsExt as _;
        if rustix::process::geteuid().is_root() {
            return eprintln!("skipped: root writes to every folder");
        }
        let (dir, engine, ..) = a_project_to_move();
        let run = goes_in_none(&engine, "run");
        ends(&engine, &run);
        engine.commit_public_terminal(&run, b"outcome".to_vec()).unwrap();
        for goes in [false, true] {
            if goes { goes_in_none(&engine, "going"); }
            let left = dir.path().join(format!("left-{goes}"));
            fs::create_dir(&left).unwrap();
            for end in ["", "-wal"] {
                fs::copy(engine.root.join(format!("executions.sqlite3{end}")), left.join(format!("executions.sqlite3{end}"))).unwrap();
            }
            fs::File::create(left.join("executions.sqlite3-shm")).unwrap();
            // No new file in it, as on a full disk.
            let mode = |mode| fs::set_permissions(&left, fs::Permissions::from_mode(mode)).unwrap();
            mode(0o555);
            let journal = Journal::open(&left);
            mode(0o755);
            let journal = journal.unwrap();
            let (disk, commit) = journal.committed();
            disk.set_wal(true);
            disk.refuse(true);
            assert!(is_unsure(&journal) && disk.wait(commit).is_err(), "with a run that goes: {goes}");
        }

        // As one that opened such a journal.
        engine.unsure_since_start.store(true, Ordering::Release);
        let disk = engine.with_journal_coalesced(|j| Ok(j.committed().0)).unwrap();
        disk.set_wal(true);
        engine.with_journal_coalesced(|j| j.move_catalog()).unwrap();
        disk.refuse(true);
        assert!(crate::journal::unwritten(&engine.kept_outcome(&run).unwrap_err()));
        disk.refuse(false);
        assert!(engine.kept_outcome(&run).unwrap().is_some());
        disk.refuse(true);
        assert!(engine.kept_outcome(&run).unwrap().is_some());
    }

    /// cl-1659: a project locks though the disk refuses that its records are gone here. They go as soon as it takes it, without another write.
    #[cfg(unix)]
    #[test]
    fn a_locked_project_s_records_go_once_the_disk_takes_it() {
        let (_dir, engine, project, at, _) = a_project_to_move();
        let storage = project_open(&project, &at, 1);
        let run = goes_in(&engine, "run", &storage);
        ends(&engine, &run);
        let disk = engine.with_journal(|j| Ok(j.committed().0)).unwrap();
        disk.set_wal(true);
        let named = || ["", "-wal"].iter().any(|end| {
            let file = fs::read(engine.root.join(format!("executions.sqlite3{end}"))).unwrap();
            file.windows(project.len()).any(|part| part == project.as_bytes())
        });
        assert!(named());
        disk.refuse(true);
        engine.close_private_storage(&project).unwrap();
        assert!(crate::journal::unwritten(&engine.reconcile_if_needed().unwrap_err()) && named());
        disk.refuse(false);
        engine.reconcile_if_needed().unwrap();
        assert!(!named());
    }

    /// cl-1659: while the disk refuses the journal, no outcome is told that a power loss could take, however often it's asked for. One from
    /// before is.
    #[cfg(unix)]
    #[test]
    fn an_outcome_that_the_disk_refused_is_not_told() {
        let (_dir, engine, ..) = a_project_to_move();
        let (before, run) = (goes_in_none(&engine, "before"), goes_in_none(&engine, "run"));
        let disk = engine.with_journal(|j| Ok(j.committed().0)).unwrap();
        disk.set_wal(true);
        for run in [&before, &run] {
            let result = ResultRecord { value: json!({}), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] };
            engine.finish(run, Outcome::Completed(result)).unwrap();
        }
        engine.commit_public_terminal(&before, b"outcome".to_vec()).unwrap();
        disk.refuse(true);
        assert!(crate::journal::unwritten(&engine.commit_public_terminal(&run, b"outcome".to_vec()).unwrap_err()));
        for _ in 0..3 {
            assert!(crate::journal::unwritten(&engine.kept_outcome(&run).unwrap_err()));
        }
        assert!(engine.result_copies_spent(&run).is_err());
        assert!(engine.kept_outcome(&before).unwrap().is_some());
        disk.refuse(false);
        assert_eq!(engine.kept_outcome(&run).unwrap().as_deref(), Some(b"outcome".as_slice()));
    }

    /// cr-571: a result of an ordinary project is one file with two names, the store's and the project's. Any other is read instead.
    #[test]
    fn a_result_is_linked_into_an_ordinary_project_and_read_into_any_other() {
        let made = b"what the run makes".as_slice();
        let object = tensorfs::format::ObjectRef { sha256: tensorfs::sha256::hex(&tensorfs::sha256::digest(made)), length: made.len() as u64 };
        for ordinary in [true, false] {
            let (_dir, engine, project, at, _) = a_project_to_move();
            let storage = project_open_as(&project, &at, 1, ordinary);
            let run = goes_in(&engine, "run", &storage);
            crate::products::retain(&engine, "actor", &run, "owner", &mut &made[..], &object).unwrap();
            let file = at.join("result.linked");
            assert_eq!(engine.link_run_part(&run, &object, &file).unwrap(), ordinary);
            assert_eq!(fs::read(&file).ok().as_deref(), ordinary.then_some(made));
            #[cfg(unix)]
            if ordinary {
                assert_eq!(std::os::unix::fs::MetadataExt::nlink(&fs::metadata(&file).unwrap()), 2);
            }
            ends(&engine, &run);
        }
    }

    /// What fails for a project is in the machine's log by its kind, and never where the project is; what fails for a run of none,
    /// with all the error says.
    #[test]
    fn the_log_says_a_projects_error_by_its_kind() {
        use tracing_subscriber::layer::SubscriberExt as _;
        let (dir, engine, project, was, beside) = a_project_to_move();
        let in_theirs = project_open(&project, &was, 1);
        let theirs = goes_in(&engine, "theirs", &in_theirs);
        let call = Invocation { parent: theirs.clone(), entrypoint: "upscale".into(), local_private: Some(in_theirs), ..Default::default() };
        let call = engine.accept_child("actor", "theirs/0", "sha256:call", call, &engine.get(&theirs).unwrap(), None).unwrap().0.id;
        let accepting = crate::journal::Accepting { id: "free", digest: "sha256:a", invocation: Invocation::default(), objects: &[], spec: b"{}" };
        let free = engine.accept_runs("actor", vec![accepting], true).unwrap().remove(0).unwrap().0.id;

        // A folder is where its records' file would be, so they can't be opened.
        fs::create_dir_all(beside.join(crate::private_io::AREA).join("objects.sqlite3")).unwrap();
        let storage = api::machine::LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root: beside.clone(), ordinary: false };
        let marker = api::machine::LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: "1".repeat(64) };
        fs::write(beside.join(api::machine::LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();

        let logs = dir.path().join("logs");
        tracing::subscriber::with_default(tracing_subscriber::registry().with(crate::config::log_layer(&logs).unwrap()), || {
            crate::private_io::failed(&engine, &theirs, "its size", &io::Error::other(format!("no room in {}", was.display())));
            crate::private_io::failed(&engine, &call, "its scratch", &io::Error::other(format!("no room in {}", was.display())));
            crate::private_io::failed(&engine, &free, "its size", &io::Error::other("no room in the machine's own folder"));
            crate::private_io::admit(&engine, &storage, &marker.token, "actor").unwrap();
        });
        let said: String = fs::read_dir(&logs).unwrap().map(|file| fs::read_to_string(file.unwrap().path()).unwrap()).collect();
        assert!(crate::private_io::records(&storage).err().unwrap().to_string().contains("objects.sqlite3"), "the run that needs them is told all");
        assert!(said.contains("its size: other error") && said.contains("its size: no room in the machine's own folder"), "{said}");
        assert!(said.contains("a project's records couldn't be opened: ") && said.contains("(SQLite error "), "{said}");
        let kept: String = engine.logs(&theirs).unwrap().iter().map(|line| String::from_utf8_lossy(&line.product).into_owned()).collect();
        assert!(kept.contains(&format!("its size: no room in {}", was.display())), "the run's own history has it all: {kept}");
        assert!(kept.contains(&format!("upscale: its scratch: no room in {}", was.display())), "and what fails for a call of it: {kept}");
        assert!(!said.contains(was.parent().unwrap().to_str().unwrap()), "{said}");
    }

    /// A run that lacked memory is in the machine's log with which and how much, a project's as any other, and nothing its worker wrote.
    #[test]
    fn the_log_says_which_memory_a_run_lacked_and_nothing_else() {
        use tracing_subscriber::layer::SubscriberExt as _;
        let dir = tempfile::tempdir().unwrap();
        let gpu = executor_api::PhysicalGpuId::new("GPU-one");
        let frame: executor_api::Frame = serde_json::from_value(serde_json::json!({
            "reply": "invoke", "ok": true, "detail": "a red fox", "fields": { "path": "/home/ann/secret" },
            "outcome": { "terminal": "failed", "origin": "runtime", "code": "host_out_of_memory", "message": "a red fox", "traceback": "/home/ann/secret" },
            "short": { "memory": "ram", "at": "/home/ann/secret", "asked": 3 << 20, "free": 2 << 20, "limit": 9 << 20, "prompt": "a red fox" },
        })).unwrap();
        tracing::subscriber::with_default(tracing_subscriber::registry().with(crate::config::log_layer(dir.path()).unwrap()), || {
            crate::private_io::out_of_memory("run-1", Some(&gpu), &frame.short.unwrap());
        });
        let said: String = fs::read_dir(dir.path()).unwrap().map(|file| fs::read_to_string(file.unwrap().path()).unwrap()).collect();
        assert!(said.contains("RAM out of memory at other, asked 3 MiB, free 2 MiB, limit 9 MiB") && said.contains("run-1") && said.contains("GPU-one"), "{said}");
        assert!(!said.contains("fox") && !said.contains("ann"), "{said}");
    }

    /// Its folder went while a run of it went: it isn't gone once it's open where it moved to, before anything ran there and after.
    #[test]
    fn a_project_opened_where_it_moved_keeps_its_records() {
        let (_dir, engine, project, was, now) = a_project_to_move();
        let before = goes_in(&engine, "before", &project_open(&project, &was, 1));
        fs::rename(&was, &now).unwrap();
        assert!(!engine.forget_project(&project).unwrap(), "a run of it still goes");
        let storage = project_open(&project, &now, 1);
        ends(&engine, &before);
        assert_eq!(engine.get(&before).unwrap().state, State::Failed);
        let after = goes_in(&engine, "after", &storage);
        ends(&engine, &after);
        assert_eq!(engine.get(&after).unwrap().state, State::Failed);

        fs::remove_dir_all(&now).unwrap();
        assert!(engine.forget_project(&project).unwrap(), "gone for good, its records go");
    }

    /// Its folder went and came back while a run of it went, never closed here: the run's end takes nothing with it.
    #[test]
    fn a_project_put_back_before_its_run_ends_keeps_its_records() {
        let (_dir, engine, project, was, now) = a_project_to_move();
        let run = goes_in(&engine, "run", &project_open(&project, &was, 1));
        fs::rename(&was, &now).unwrap();
        assert!(!engine.forget_project(&project).unwrap());
        fs::rename(&now, &was).unwrap();
        ends(&engine, &run);
        assert_eq!(engine.get(&run).unwrap().state, State::Failed);
    }

    /// Its folder is deleted while two runs of it go and one waits in line: both go on, and the last to end takes every record with it.
    #[test]
    fn the_last_run_of_a_deleted_project_takes_its_records_with_it() {
        let (dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let [first, last] = ["first", "last"].map(|id| goes_in(&engine, id, &storage));
        let waits = waits_in(&engine, "waits", &storage);
        let (tell, told) = std::sync::mpsc::channel();
        engine.on_erased(Box::new(move |project, runs| tell.send((project.to_owned(), runs.len())).unwrap()));
        let stops = [&first, &last].map(|id| engine.run_stop(id));
        fs::remove_dir_all(&was).unwrap();
        assert!(!engine.forget_project(&project).unwrap());
        assert!(!stops.iter().any(|stop| stop.is_cancelled()), "they go on");
        ends_unwritten(&engine, &first);
        assert_eq!((unfinished(&engine, &project), told.try_recv().ok()), (3, None));
        ends_unwritten(&engine, &last);
        assert_eq!(told.try_recv().unwrap(), (project.clone(), 3));
        for id in [&first, &last, &waits] {
            assert_eq!(engine.get(id).unwrap_err().kind(), io::ErrorKind::NotFound);
        }
        let (holds, _) = scan_dir_for_canaries(&dir.path().join("engine"), &[project.as_bytes()]);
        assert!(holds.is_empty(), "{holds:?}");
    }

    /// A project's folder was gone, is back, and doesn't answer as one of its runs ends: nothing asks it as long as another run goes,
    /// and what that says is kept.
    #[cfg(unix)]
    #[test]
    fn a_projects_other_run_is_heard_while_one_ends() {
        let (_dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let [one, _other] = ["one", "other"].map(|id| goes_in(&engine, id, &storage));
        let marker = was.join(api::machine::LOCAL_PRIVATE_MARKER);
        let held = fs::read(&marker).unwrap();
        fs::remove_file(&marker).unwrap();
        assert!(!engine.forget_project(&project).unwrap());
        fs::write(&marker, &held).unwrap();
        engine.finish(&one, failed()).unwrap();
        let silent = Silent::at(&was);
        let (heard, looks) = silent.during(|| {
            engine.over(&engine.run_key(&one));
            !engine.is_project_retiring(Some(&storage))
        });
        let asked = looks.len();
        silent.answers(looks, &held);
        assert_eq!((heard, asked), (true, 0));
    }

    /// The same, as its one run prepares, waits in line, or uploads and its Hub has it already.
    #[test]
    fn a_deleted_projects_run_that_never_started_goes_with_its_records() {
        for (prepares, commits) in [(false, false), (true, false), (true, true)] {
            let (_dir, engine, project, was, _) = a_project_to_move();
            let storage = project_open(&project, &was, 1);
            let run = if prepares { engine.accept_runs("actor", vec![accepted_in("run", &storage)], true).unwrap().remove(0).unwrap().0.id } else { waits_in(&engine, "run", &storage) };
            let preparation = prepares.then(|| engine.stoppable(&run));
            assert!(!commits || preparation.as_ref().unwrap().commit());
            fs::remove_dir_all(&was).unwrap();
            assert_eq!(engine.forget_project(&project).unwrap(), !prepares);
            if let Some(preparation) = preparation {
                assert!(!preparation.stop.is_cancelled());
                engine.end_preparation(&run, failed()).unwrap_err();
            }
            assert_eq!(engine.get(&run).unwrap_err().kind(), io::ErrorKind::NotFound, "prepares: {prepares}, commits: {commits}");
        }
    }

    /// The dispatcher refuses a project's run for which the disk has no more room, and asks no folder: the project's thread writes it with
    /// what the run still needs (cl-1762).
    #[test]
    fn a_projects_run_is_refused_with_what_it_still_needs() {
        let (_dir, engine, project, was, _) = a_project_to_move();
        let run = waits_in(&engine, "run", &project_open(&project, &was, 1));
        let failure = crate::journal::Failure { needs_bytes: 5, ..crate::journal::Failure::machine("machine_disk_full", "no room") };
        crate::private_journal::for_all(|| engine.refuse_as(&run, failure)).unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !engine.get(&run).unwrap().state.terminal() {
            assert!(std::time::Instant::now() < until, "it isn't refused");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let ended = engine.get(&run).unwrap();
        assert_eq!(ended.state, State::Failed);
        assert_eq!(crate::journal::Failure::decode(&ended.failure.unwrap()).unwrap().needs_bytes, 5);
    }

    /// A run ends while its project's folder is away and nobody has said that it's gone, or while it can't be read: its records stay, and
    /// it ends as it did once the folder is back. So too if the folder is `back` just after its end couldn't be written.
    #[test]
    fn a_run_that_ended_while_its_folder_was_away_is_ended_once_it_is_back() {
        for (unreadable, back) in [(false, false), (true, false), (false, true)] {
            let (_dir, engine, project, was, now) = a_project_to_move();
            let storage = project_open(&project, &was, 1);
            let admit = || crate::private_io::admit(&engine, &storage, &format!("{:064x}", 1), "actor").unwrap();
            assert!(admit() && !admit());
            let run = goes_in(&engine, "run", &storage);
            engine.with_journal(|j| { j.register_process(&run, Birth::own()?)?; j.running(&run, None).map(drop) }).unwrap();
            fs::rename(&was, &now).unwrap();
            if unreadable {
                fs::create_dir_all(was.join(api::machine::LOCAL_PRIVATE_MARKER)).unwrap();
                assert_eq!(engine.forget_project(&project).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
            }
            if back {
                engine.finish(&run, failed()).unwrap_err();
                fs::rename(&now, &was).unwrap();
                engine.over(&engine.run_key(&run));
            } else {
                ends_unwritten(&engine, &run);
                if unreadable { fs::remove_dir_all(&was).unwrap(); }
                fs::rename(&now, &was).unwrap();
            }
            assert_eq!(unfinished(&engine, &project), 1);
            assert!(admit(), "its runs are taken up again");
            is_found(&engine, &storage);
            engine.reconcile().unwrap();
            let ended = engine.get(&run).unwrap();
            assert!(ended.state == State::Failed && ended.failure.unwrap().contains("it ended"));
        }
    }

    /// A project's folder is renamed and a copy put in its place while a run of it goes: the run ends in the copy, which goes on as the
    /// project, and the renamed folder's records stay as they were.
    #[test]
    fn a_run_ends_in_the_copy_put_in_its_projects_place() {
        let (_dir, engine, project, was, renamed) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        admitted(&engine, &storage);
        let run = goes_in(&engine, "run", &storage);
        engine.with_journal(|j| { j.register_process(&run, Birth::own()?)?; j.running(&run, None).map(drop) }).unwrap();
        let records = |at: &Path| {
            let records = rusqlite::Connection::open(at.join(crate::private_io::AREA).join("objects.sqlite3")).unwrap();
            let mut rows = records.prepare("SELECT id, body FROM payloads ORDER BY sequence").unwrap();
            let rows = rows.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))).unwrap();
            rows.map(Result::unwrap).collect::<Vec<_>>()
        };
        if let Err(why) = fs::rename(&was, &renamed) {
            assert!(cfg!(windows), "{why}: only Windows keeps a folder with open files where it is");
            return;
        }
        crate::private_io::tests::copied(&renamed, &was);
        let then = records(&renamed);
        assert!(!then.is_empty());
        ends_unwritten(&engine, &run);
        admitted(&engine, &storage);
        is_found(&engine, &storage);
        engine.reconcile().unwrap();
        let ended = engine.get(&run).unwrap();
        assert!(ended.state == State::Failed && ended.failure.unwrap().contains("it ended"));
        assert_eq!(records(&renamed), then);
    }

    /// The same, and another project opens in the copy while the run goes: it's still seen to go, and ends where its project's folder is.
    #[test]
    fn a_run_is_seen_while_another_project_has_its_path() {
        let (_dir, engine, project, was, renamed) = a_project_to_move();
        admitted(&engine, &project_open(&project, &was, 1));
        let run = goes_in(&engine, "run", &project_open(&project, &was, 1));
        engine.with_journal(|j| { j.register_process(&run, Birth::own()?)?; j.running(&run, None).map(drop) }).unwrap();
        if let Err(why) = fs::rename(&was, &renamed) {
            assert!(cfg!(windows), "{why}: only Windows keeps a folder with open files where it is");
            return;
        }
        crate::private_io::tests::copied(&renamed, &was);
        let other = open_as(&crate::uuid::simple().to_string(), &was, true);
        admitted(&engine, &other);
        let seen: Vec<_> = engine.active(usize::MAX).unwrap().into_iter().map(|run| run.id).collect();
        assert_eq!(seen, [run.as_str()], "what runs next would go beside it");
        assert!(crate::private_io::store(&other).unwrap().put_bytes(b"in the copy").is_ok());
        ends_unwritten(&engine, &run);
        let storage = project_open(&project, &renamed, 1);
        admitted(&engine, &storage);
        is_found(&engine, &storage);
        engine.reconcile().unwrap();
        let ended = engine.get(&run).unwrap();
        assert!(ended.state == State::Failed && ended.failure.unwrap().contains("it ended"));
    }

    /// A GPU worker couldn't write a picture or a video as the project's folder was away: the run says so, for a picture also if the folder
    /// is back as its end is written. A full disk or too little memory stays the reason.
    #[test]
    fn a_render_whose_files_had_no_folder_says_so() {
        let (_dir, engine, project, was, now) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let ends = |id: &str, code: &str, why: &str| {
            let ended = engine.finish(id, Outcome::Failed(crate::journal::Failure::executor("failed", "runtime", code, why)));
            engine.over(&engine.run_key(id));
            ended.is_ok()
        };
        let [back, full, picture, video, short] = ["back", "full", "picture", "video", "short"].map(|id| goes_in(&engine, id, &storage));
        assert!(ends(&back, "output_write_failed", "No such file or directory (os error 2)"));
        assert!(ends(&full, "output_write_failed", "No space left on device (os error 28)"));
        fs::rename(&was, &now).unwrap();
        assert!(!ends(&picture, "output_write_failed", "No such file or directory (os error 2)"));
        assert!(!ends(&video, "execution_failed", "media I/O error: out.mp4: No such file or directory"));
        assert!(!ends(&short, "device_out_of_memory", "too little memory"));
        fs::rename(&now, &was).unwrap();
        is_found(&engine, &storage);
        engine.reconcile().unwrap();
        let says = |id: &str| engine.get(id).unwrap().failure.unwrap();
        for id in [&back, &picture, &video] {
            assert!(says(id).contains("project_folder_gone"), "{id}: {}", says(id));
        }
        assert!(says(&full).contains("os error 28") && says(&short).contains("too little memory"));
    }

    /// A machine stopped as a project rendered, and the project's folder is deleted before the next start: that ends the run's process,
    /// then erases the records which named it.
    #[cfg(unix)]
    #[test]
    fn a_start_ends_a_deleted_projects_process_before_its_records_go() {
        let dir = tempfile::tempdir().unwrap();
        let base = platform::durable::canonical(dir.path()).unwrap();
        let view = base.join("view");
        fs::create_dir(&view).unwrap();
        let store = || crate::storage::open(&base.join("store")).unwrap();
        let engine = Engine::open(&base.join("machine/execution"), store()).unwrap();
        let storage = project_open(&crate::uuid::simple().to_string(), &view, 1);
        let mut renders = accepted_in("renders", &storage);
        renders.invocation.degree = 1;
        let run = engine.accept_runs("actor", vec![renders], true).unwrap().remove(0).unwrap().0.id;
        let mut worker = std::process::Command::new("sleep").arg("600").spawn().unwrap();
        let birth = Birth::of(worker.id()).unwrap();
        assert!(engine.with_journal(|j| j.claim(&run, 1)).unwrap());
        engine.with_journal(|j| j.register_process(&run, birth.clone())).unwrap();
        engine.with_journal(|j| j.running(&run, None)).unwrap();
        drop(engine);
        crate::private_io::close(&storage, "actor").unwrap();
        fs::remove_dir_all(&view).unwrap();

        let service = crate::service::Service::open(&base.join("machine"), &base.join("generations"), 1, store()).unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !service.engine.read_journal(|journal| journal.project_roots()).unwrap().is_empty() {
            assert!(std::time::Instant::now() < until, "its records stay");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        while worker.try_wait().unwrap().is_none() {
            if std::time::Instant::now() > until {
                worker.kill().unwrap();
                panic!("the run's process goes on, and nothing names it any more");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// Told that its folder is gone after it opened where it moved to, nothing having run there yet: refused, and its runs go on.
    #[test]
    fn a_project_open_where_it_moved_is_not_gone() {
        let (_dir, engine, project, was, now) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let ended = goes_in(&engine, "ended", &storage);
        ends(&engine, &ended);
        let going = goes_in(&engine, "going", &storage);
        fs::rename(&was, &now).unwrap();
        project_open(&project, &now, 1);
        assert_eq!(engine.forget_project(&project).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!([&ended, &going].map(|id| engine.get(id).unwrap().state), [State::Failed, State::Starting]);
        ends(&engine, &going);
        assert_eq!(engine.forget_project(&project).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(engine.get(&ended).unwrap().state, State::Failed);
    }

    /// A run submitted as the project's records are about to go, its folder gone or its storage closing: they stay, and it with them.
    #[test]
    fn a_run_accepted_as_its_project_goes_is_kept() {
        for closing in [false, true] {
            let (_dir, engine, project, was, now) = a_project_to_move();
            let ended = goes_in(&engine, "ended", &project_open(&project, &was, 1));
            ends(&engine, &ended);
            let at = if closing { &was } else { fs::rename(&was, &now).unwrap(); &now };
            let (writing, written) = std::sync::mpsc::channel();
            std::thread::scope(|threads| {
                let run = threads.spawn(|| {
                    let writing = writing;
                    // By then the other has looked for runs going, and waits for this journal.
                    let waits = || {
                        writing.send(()).unwrap();
                        std::thread::sleep(std::time::Duration::from_millis(300));
                    };
                    if !closing {
                        let journal = engine.backend.journal.as_ref().unwrap().lock().unwrap();
                        waits();
                        project_open(&project, at, 1);
                        drop(journal);
                    }
                    let storage = api::machine::LocalPrivateStorage { project_id: project.clone(), generation: 1, view_root: at.clone(), ordinary: true };
                    let mut passes = 0;
                    engine.with_journal(|j| {
                        // What it has in the folder is written, and its row isn't.
                        passes += 1;
                        if closing && passes == 2 { waits(); }
                        j.accept_runs("actor", vec![accepted_in("run", &storage)])?.remove(0).map(|(run, _)| run.id)
                    }).unwrap()
                });
                written.recv().unwrap();
                if closing {
                    assert_eq!(engine.close_private_storage(&project).unwrap_err().kind(), io::ErrorKind::ResourceBusy);
                } else {
                    assert!(!engine.forget_project(&project).unwrap());
                }
                assert_eq!(engine.get(&run.join().unwrap()).unwrap().state, State::Queued, "closing: {closing}");
            });
        }
    }

    /// Opened where it moved to as its records are about to go, nothing having run there yet: they stay.
    #[test]
    fn a_project_opened_as_its_records_go_keeps_them() {
        let (_dir, engine, project, was, now) = a_project_to_move();
        let run = goes_in(&engine, "run", &project_open(&project, &was, 1));
        ends(&engine, &run);
        fs::rename(&was, &now).unwrap();
        let (writing, written) = std::sync::mpsc::channel();
        std::thread::scope(|threads| {
            threads.spawn(|| {
                let writing = writing;
                engine.with_journal(|_| {
                    writing.send(()).unwrap();
                    // By then the other has looked at the folders, and waits for this journal.
                    std::thread::sleep(std::time::Duration::from_millis(300));
                    project_open(&project, &now, 1);
                    Ok(())
                }).unwrap();
            });
            written.recv().unwrap();
            assert!(!engine.forget_project(&project).unwrap());
        });
        assert_eq!(engine.get(&run).unwrap().state, State::Failed);
    }

    /// A folder that doesn't answer: whoever reads its marker waits for what `looked` returns.
    #[cfg(unix)]
    pub(crate) struct Silent(PathBuf);

    #[cfg(unix)]
    impl Silent {
        pub(crate) fn at(folder: &Path) -> Self {
            let silent = Self(folder.join(api::machine::LOCAL_PRIVATE_MARKER));
            silent.make_spare();
            silent.again();
            silent
        }

        fn spare(&self) -> PathBuf {
            self.0.with_extension("spare")
        }

        fn make_spare(&self) {
            assert!(std::process::Command::new("mkfifo").arg(self.spare()).status().unwrap().success());
        }

        /// Whoever looks next waits by itself. The marker is never missing: that would be a folder that's gone.
        pub(crate) fn again(&self) {
            fs::rename(self.spare(), &self.0).unwrap();
            self.make_spare();
        }

        /// Whoever looks now or next. Who comes after waits by itself: two on one pipe would share one answer.
        pub(crate) fn looked(&self) -> fs::File {
            let began = std::time::Instant::now();
            loop {
                match self.looks() {
                    Ok(answer) => {
                        self.again();
                        return answer;
                    }
                    Err(why) => assert!(began.elapsed().as_secs() < 10, "nothing looked at the folder: {why}"),
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }

        /// Whoever looks now, and who comes after on the same pipe (`again`).
        pub(crate) fn looks(&self) -> io::Result<fs::File> {
            use std::os::unix::fs::OpenOptionsExt as _;
            fs::OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&self.0)
        }

        /// `work` goes on while the folder is silent. Who looked at it meanwhile, each by itself.
        pub(crate) fn during<T>(&self, work: impl FnOnce() -> T) -> (T, Vec<fs::File>) {
            use std::sync::atomic::{AtomicBool, Ordering};
            struct Done<'a>(&'a AtomicBool);
            impl Drop for Done<'_> {
                fn drop(&mut self) { self.0.store(true, Ordering::Relaxed); }
            }
            let done = AtomicBool::new(false);
            std::thread::scope(|threads| {
                let looks = threads.spawn(|| {
                    let mut waiting = vec![];
                    while !done.load(Ordering::Relaxed) {
                        match self.looks() {
                            Ok(one) => { self.again(); waiting.push(one); }
                            Err(_) => std::thread::sleep(std::time::Duration::from_micros(200)),
                        }
                    }
                    waiting
                });
                let ends = Done(&done);
                let worked = work();
                drop(ends);
                (worked, looks.join().unwrap())
            })
        }

        /// The marker is a file with `held` from here on, for whoever looks next; those who wait read the same.
        pub(crate) fn answers(&self, waiting: impl IntoIterator<Item = fs::File>, held: &[u8]) {
            use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};
            let (next, last) = (self.0.with_extension("next"), self.0.with_extension("last"));
            fs::write(&next, held).unwrap();
            fs::hard_link(&self.0, &last).unwrap();
            fs::rename(&next, &self.0).unwrap();
            let late = fs::OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&last);
            fs::remove_file(&last).unwrap();
            fs::remove_file(self.spare()).unwrap();
            let mut answered = BTreeSet::new();
            for mut one in waiting.into_iter().chain(late) {
                if answered.insert(one.metadata().unwrap().ino()) { io::Write::write_all(&mut one, held).unwrap(); }
            }
        }
    }

    /// A check failed: whoever still waits is let go, so that the test ends.
    #[cfg(unix)]
    impl Drop for Silent {
        fn drop(&mut self) {
            if std::thread::panicking() {
                let _writer = fs::OpenOptions::new().read(true).write(true).open(&self.0);
                let _ = (fs::remove_file(&self.0), fs::remove_file(self.spare()));
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        }
    }

    /// Whether another project's runs end and go in, and packages are found, while a folder is silent.
    #[cfg(unix)]
    fn others_go_on<'a>(threads: &'a std::thread::Scope<'a, '_>, engine: &'a Engine, theirs: &'a str, other: &'a api::machine::LocalPrivateStorage) -> bool {
        let (tell, told) = std::sync::mpsc::channel();
        threads.spawn(move || {
            engine.get(theirs).unwrap();
            ends(engine, theirs);
            goes_in(engine, "next", other);
            let packages = tempfile::tempdir().unwrap();
            assert!(crate::catalog::Catalog::new(packages.path()).unwrap().record(&"a".repeat(32)).is_err());
            let _ = tell.send(());
        });
        told.recv_timeout(std::time::Duration::from_secs(10)).is_ok()
    }

    #[cfg(unix)]
    fn another_project(engine: &Engine, dir: &Path) -> (api::machine::LocalPrivateStorage, String) {
        let beside = platform::durable::canonical(dir).unwrap().join("beside");
        fs::create_dir(&beside).unwrap();
        let other = project_open(&crate::uuid::simple().to_string(), &beside, 1);
        let theirs = goes_in(engine, "theirs", &other);
        (other, theirs)
    }

    /// Of a project said to be gone, a folder doesn't answer: one it ran in or the one it's open in, as the machine is told or as the
    /// records are about to go. Other projects' runs are read, end and are accepted meanwhile.
    #[cfg(unix)]
    #[test]
    fn a_folder_that_never_answers_holds_up_no_other_project() {
        for (open, ending, answered) in [(false, false, 0), (false, true, 0), (true, false, 0), (true, false, 1)] {
            let (dir, engine, project, was, now) = a_project_to_move();
            let run = goes_in(&engine, "run", &project_open(&project, &was, 1));
            if !ending { ends(&engine, &run); }
            fs::rename(&was, &now).unwrap();
            if ending { assert!(!engine.forget_project(&project).unwrap()); }
            project_open(&project, &now, 1);
            let (other, theirs) = another_project(&engine, dir.path());

            let held = fs::read(now.join(api::machine::LOCAL_PRIVATE_MARKER)).unwrap();
            let folder = if open { &now } else { fs::create_dir(&was).unwrap(); &was };
            std::thread::scope(|threads| {
                let silent = Silent::at(folder);
                let going = threads.spawn(|| {
                    if ending { ends(&engine, &run); }
                    !ending && engine.forget_project(&project).unwrap_or(false)
                });
                for _ in 0..answered {
                    let unread = silent.looked();
                    drop(unread);
                }
                let waiting = silent.looked();
                let in_time = others_go_on(threads, &engine, &theirs, &other);
                silent.answers([waiting], &held);
                assert!(!going.join().unwrap());
                assert!(in_time, "open: {open}, ending: {ending}, answered: {answered}");
            });
            assert_eq!(engine.get(&run).unwrap().state, State::Failed);
        }
    }

    /// Somebody reads an ended run of a project whose folder doesn't answer. Meanwhile other projects' runs go on, and what is read for
    /// everybody has this project's unfinished run, and when its first call took a GPU, from memory and the machine's own journal.
    #[cfg(unix)]
    #[test]
    fn who_reads_in_a_folder_that_never_answers_holds_up_nobody() {
        let (dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let ended = goes_in(&engine, "ended", &storage);
        ends(&engine, &ended);
        let goes = goes_in(&engine, "goes", &storage);
        let invocation = Invocation { parent: goes.clone(), root: goes.clone(), degree: 1, local_private: Some(storage), ..Default::default() };
        let call = crate::journal::Accepting { id: "call", digest: "sha256:a", invocation, objects: &[], spec: b"" };
        let call = engine.accept_runs("actor", vec![call], true).unwrap().remove(0).unwrap().0.id;
        assert!(engine.with_journal(|j| j.claim(&call, 1)).unwrap());
        ends(&engine, &call);
        let (other, theirs) = another_project(&engine, dir.path());
        let held = fs::read(was.join(api::machine::LOCAL_PRIVATE_MARKER)).unwrap();
        std::thread::scope(|threads| {
            let silent = Silent::at(&was);
            let reading = threads.spawn(|| engine.get(&ended).unwrap().state);
            let waiting = silent.looked();
            let (tell, told) = std::sync::mpsc::channel();
            let (engine, goes) = (&engine, &goes);
            threads.spawn(move || {
                let _ = tell.send(crate::private_journal::for_all(|| {
                    let lists = [engine.nonterminal(usize::MAX).unwrap(), engine.active(usize::MAX).unwrap()];
                    let listed = lists.iter().all(|runs| runs.iter().any(|run| run.id == *goes));
                    (listed, engine.first_gpu_claim(goes).unwrap() > 0)
                }));
            });
            let read = told.recv_timeout(std::time::Duration::from_secs(10));
            let in_time = others_go_on(threads, engine, &theirs, &other);
            silent.answers([waiting], &held);
            assert_eq!(reading.join().unwrap(), State::Failed);
            assert_eq!((read, in_time), (Ok((true, true)), true));
        });
    }

    /// A folder never answers: some requests wait for it, and the next is told so at once. All are answered again once it does.
    #[cfg(unix)]
    #[test]
    fn a_request_is_told_that_the_folder_many_wait_for_is_silent() {
        let (_dir, engine, project, was, _) = a_project_to_move();
        let ended = goes_in(&engine, "ended", &project_open(&project, &was, 1));
        ends(&engine, &ended);
        let held = fs::read(was.join(api::machine::LOCAL_PRIVATE_MARKER)).unwrap();
        let ask = || crate::private_io::within_http(None, || engine.get(&ended).map(|run| run.state));
        std::thread::scope(|threads| {
            let silent = Silent::at(&was);
            let (tell, told) = std::sync::mpsc::channel();
            for _ in 0..=crate::private_io::UNANSWERED_REQUESTS {
                let tell = tell.clone();
                threads.spawn(move || tell.send(ask().map_err(|why| crate::private_io::silent(&why))));
            }
            let first = told.recv_timeout(std::time::Duration::from_secs(10));
            let others = told.try_recv();
            silent.answers([silent.looked()], &held);
            assert!(matches!(first, Ok(Err(true))), "{first:?}");
            assert!(others.is_err(), "another was answered too: {others:?}");
        });
        assert_eq!(ask().unwrap(), State::Failed);
    }

    /// Many wait in a mount that never answers, and never return. The folder is mounted anew at the same path, and requests are answered.
    #[cfg(unix)]
    #[test]
    fn a_folder_mounted_again_answers_requests() {
        let (_dir, engine, project, was, _) = a_project_to_move();
        let ended = goes_in(&engine, "ended", &project_open(&project, &was, 1));
        ends(&engine, &ended);
        let marker = was.join(api::machine::LOCAL_PRIVATE_MARKER);
        let held = fs::read(&marker).unwrap();
        let ask = |engine: &Engine, ended: &str| crate::private_io::within_http(None, || engine.get(ended).map(|run| run.state));
        let silent = Silent::at(&was);
        for _ in 0..crate::private_io::UNANSWERED_REQUESTS {
            let (engine, ended) = (engine.clone(), ended.clone());
            std::thread::spawn(move || ask(&engine, &ended));
        }
        let _waiting = silent.looked();
        std::thread::sleep(std::time::Duration::from_millis(500));
        let next = marker.with_extension("next");
        fs::write(&next, &held).unwrap();
        fs::rename(&next, &marker).unwrap();
        let again: Vec<_> = (0..100).map(|_| ask(&engine, &ended).is_ok()).collect();
        assert!(again.contains(&true) && again.ends_with(&[true]));
    }

    /// A request asks for a project's object as its folder goes silent; another asks for one of no project's.
    #[cfg(unix)]
    #[test]
    fn a_silent_folder_keeps_nobody_from_their_objects() {
        let (_dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let objects = crate::objects::Objects::new(engine.clone());
        let held = fs::read(was.join(api::machine::LOCAL_PRIVATE_MARKER)).unwrap();
        let digest = |of: &str| format!("sha256:{}", of.repeat(64));
        std::thread::scope(|threads| {
            let silent = Silent::at(&was);
            threads.spawn(|| crate::private_io::within_http(Some(storage.clone()), || objects.held("actor", &digest("a")).is_ok()));
            let waiting = silent.looked();
            let (tell, told) = std::sync::mpsc::channel();
            let objects = &objects;
            threads.spawn(move || tell.send(crate::private_io::within_http(None, || objects.held("actor", &digest("b")).is_ok())));
            let in_time = told.recv_timeout(std::time::Duration::from_secs(10)).is_ok();
            silent.answers([waiting], &held);
            assert!(in_time, "a request without a project waits for that project's folder");
        });
    }

    /// cl-1529: how a run ended is refused as its project's folder is gone, and the folder is back at once: it's kept, and written.
    #[test]
    fn an_end_refused_by_a_folder_that_is_back_already_is_kept() {
        let (_dir, engine, project, was, _) = a_project_to_move();
        let run = goes_in(&engine, "run", &project_open(&project, &was, 1));
        let gone = crate::private_io::denied();
        let ended = Outcome::Failed(crate::journal::Failure::custody(&format!("Its outputs were not saved: {gone}")));
        assert!(!engine.folder_gone(&run, &io::Error::new(io::ErrorKind::PermissionDenied, "refused for another reason")));
        assert!(engine.keep_end(&engine.run_key(&run), ended, vec![], Err::<(), _>(gone)).is_err());
        engine.owned.lock().clear();
        engine.look_for_folders();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while engine.is_away(engine.read_journal(|j| j.private_descriptor(&run)).unwrap().as_ref()) {
            assert!(std::time::Instant::now() < until, "nothing found its folder");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        engine.reconcile().unwrap();
        let ended = engine.get(&run).unwrap();
        assert!(ended.state == State::Failed && ended.failure.unwrap().contains("project_folder_gone"));
    }

    /// A project's interrupted runs are taken up as its folder goes silent: once, and other projects' runs go on.
    #[cfg(unix)]
    #[test]
    fn taking_up_a_projects_runs_holds_up_nobody() {
        let (dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        engine.accept_runs("actor", vec![accepted_in("run", &storage)], true).unwrap().remove(0).unwrap();
        engine.owned.lock().clear();
        let taken_up = || crate::private_io::within(Some(storage.clone()), || engine.interrupted_for(Some(&project)).map(|runs| runs.len()));
        let taking = || taken_up().unwrap();
        // What it asked for can't be read: its folder is gone, or the journal fails. The next look has it.
        let elsewhere = dir.path().join("elsewhere");
        fs::rename(&was, &elsewhere).unwrap();
        assert_eq!(taken_up().unwrap_or(0), 0);
        fs::rename(&elsewhere, &was).unwrap();
        let journal = rusqlite::Connection::open(dir.path().join("engine/executions.sqlite3")).unwrap();
        journal.execute_batch("ALTER TABLE run_specs RENAME COLUMN spec TO away").unwrap();
        assert!(taken_up().is_err());
        journal.execute_batch("ALTER TABLE run_specs RENAME COLUMN away TO spec").unwrap();
        drop(journal);
        assert_eq!((taking(), taking()), (1, 0));
        engine.owned.lock().clear();
        let (other, theirs) = another_project(&engine, dir.path());
        let held = fs::read(was.join(api::machine::LOCAL_PRIVATE_MARKER)).unwrap();
        std::thread::scope(|threads| {
            let silent = Silent::at(&was);
            let taken = threads.spawn(taking);
            let waiting = silent.looked();
            let in_time = others_go_on(threads, &engine, &theirs, &other);
            silent.answers([waiting], &held);
            assert_eq!((taken.join().unwrap(), in_time), (1, true));
        });
    }

    /// The engine starts again and a project opens: its unfinished run and what that prepared are in memory from then on.
    #[test]
    fn an_unfinished_run_is_in_memory_once_its_project_opens() {
        let (dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let scope = || Some(storage.clone());
        let run = engine.accept_runs("actor", vec![accepted_in("run", &storage)], true).unwrap().remove(0).unwrap().0;
        let plan = crate::journal::Preparation { actor: "actor".into(), id: "plan".into(), installation: "app".into(), document: b"{}".to_vec() };
        crate::private_io::within(scope(), || {
            let app = crate::journal::Installation { actor: "actor".into(), alias: "app".into(), generation: "1".into(), package: "org/app".into(), interface: b"{}".to_vec(), ..Default::default() };
            engine.bind_installation(app)?;
            engine.bind_preparation(plan.clone())
        })
        .unwrap();
        engine.bind_prepared(&run.id, run.invocation, "plan", Default::default(), None).unwrap();
        drop(engine);
        crate::private_io::close(&storage, "actor").unwrap();

        let base = dir.path();
        let engine = Engine::open(&base.join("engine"), crate::storage::open(&base.join("store")).unwrap()).unwrap();
        crate::private_io::admit(&engine, &storage, &format!("{:064x}", 1), "actor").unwrap();
        crate::private_journal::for_all(|| {
            assert_eq!(engine.get(&run.id).unwrap().submission.unwrap().preparation_id, "plan");
            assert_eq!(crate::private_io::within(scope(), || engine.preparation("actor", "plan")).unwrap(), Some(plan));
        });
    }

    fn plan_of(id: &str) -> crate::journal::Preparation {
        crate::journal::Preparation { actor: "actor".into(), id: id.into(), installation: "app".into(), document: b"{}".to_vec() }
    }
    fn app(generation: &str) -> crate::journal::Installation {
        crate::journal::Installation { actor: "actor".into(), alias: "app".into(), generation: generation.repeat(32), package: "org/app".into(), interface: b"{}".to_vec(), ..Default::default() }
    }
    /// `request` came to plan `plan`, as planning keeps that.
    fn planned(engine: &Engine, request: &str, plan: &str) -> io::Result<()> {
        engine.bind_preparation(plan_of(plan))?;
        engine.plan_with(|at| {
            crate::plans::bind_resolution(at, "actor", request, "org/app", plan)?;
            crate::plans::bind_named(at, &serde_json::json!(["warnings", request]).to_string(), "said")
        })
    }
    fn rows(project: &api::machine::LocalPrivateStorage, sql: &str) -> i64 {
        crate::project_objects::on(project, |project| project.query_row(sql, [], |row| row.get(0)).map_err(crate::project_objects::failed)).unwrap()
    }

    /// What planning a project's run leaves is in the project alone, and is there again as it opens anew. A package installed anew takes its
    /// plans along.
    #[test]
    fn a_projects_plans_are_in_the_project() {
        let (dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let within = |engine: &Engine, work: &dyn Fn(&Engine) -> io::Result<()>| crate::private_io::within(Some(storage.clone()), || work(engine)).unwrap();
        within(&engine, &|engine| {
            engine.bind_installation(app("1"))?;
            planned(engine, "qz7request", "qz7plan")?;
            engine.keep_named("", "qz7name", "qz7answer".into())
        });
        let kept = |engine: &Engine| {
            let plan = engine.planned(|at| crate::plans::resolution(at, "actor", "qz7request")).unwrap();
            (plan, engine.preparation("actor", "qz7plan").unwrap(), engine.named("", "qz7name").unwrap().map(|(answer, _)| answer))
        };
        let all = (Some("qz7plan".to_owned()), Some(plan_of("qz7plan")), Some("qz7answer".to_owned()));
        within(&engine, &|engine| { assert_eq!(kept(engine), all); Ok(()) });
        assert_eq!(kept(&engine), (None, None, None), "no project's but its own");
        drop(engine);
        crate::private_io::close(&storage, "actor").unwrap();
        for word in ["qz7request", "qz7plan", "qz7answer", "qz7name", &tensorfs::sha256::hex_digest(b"qz7name")] {
            assert!(!crate::journal::holds(&dir.path().join("engine"), word), "{word}");
        }

        let engine = Engine::open(&dir.path().join("engine"), crate::storage::open(&dir.path().join("store")).unwrap()).unwrap();
        crate::private_io::admit(&engine, &storage, &format!("{:064x}", 1), "actor").unwrap();
        within(&engine, &|engine| {
            assert_eq!(kept(engine), all);
            engine.bind_installation(app("1"))?;
            assert_eq!(kept(engine), all);
            engine.bind_installation(app("2"))?;
            assert_eq!(kept(engine), (None, None, all.2.clone()));
            planned(engine, "qz7request", "qz7plan")?;
            engine.remove_installation("actor", "app")?;
            assert_eq!(kept(engine), (None, None, all.2.clone()));
            Ok(())
        });
    }

    /// An encrypted project's own package is installed in the project alone, beside what's installed for everybody, and stays so as it closes.
    #[test]
    fn an_encrypted_projects_own_installations_are_in_the_project() {
        let (dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open_as(&project, &was, 1, false);
        let within = |engine: &Engine, work: &dyn Fn(&Engine) -> io::Result<()>| crate::private_io::within(Some(storage.clone()), || work(engine)).unwrap();
        let own = |generation: &str| crate::journal::Installation { alias: "qz7alias".into(), package: "local/qz7own".into(), ..app(generation) };
        engine.bind_installation(app("1")).unwrap();
        within(&engine, &|engine| {
            engine.bind_installation(own("2"))?;
            engine.bind_preparation(crate::journal::Preparation { installation: "qz7alias".into(), ..plan_of("qz7plan") }).map(drop)
        });
        let has = |engine: &Engine, installed: &crate::journal::Installation| {
            assert_eq!(engine.installation("actor", "qz7alias").unwrap().as_ref(), Some(installed));
            assert_eq!(engine.installation_for_generation("actor", &installed.generation).unwrap().as_ref(), Some(installed));
            assert_eq!(engine.installations("actor").unwrap(), [app("1"), installed.clone()]);
            assert!(engine.bound_generations().unwrap().contains(&installed.generation));
        };
        within(&engine, &|engine| { has(engine, &own("2")); Ok(()) });
        assert_eq!((engine.installation("actor", "qz7alias").unwrap(), engine.installations("actor").unwrap()), (None, vec![app("1")]));
        let engine = opened_again(engine, dir.path(), &storage);
        for word in ["qz7own", "qz7alias", "qz7plan", &own("2").generation] {
            assert!(!crate::journal::holds(&dir.path().join("engine"), word), "{word}");
        }
        within(&engine, &|engine| {
            has(engine, &own("2"));
            engine.bind_installation(own("3"))?;
            has(engine, &own("3"));
            assert_eq!(engine.preparation("actor", "qz7plan").unwrap(), None);
            assert_eq!(engine.remove_installation("actor", "qz7alias")?, Some(own("3")));
            assert_eq!(engine.installations("actor").unwrap(), [app("1")]);
            Ok(())
        });
    }

    /// The engine starts again, and the project opens there.
    fn opened_again(engine: Arc<Engine>, dir: &Path, storage: &api::machine::LocalPrivateStorage) -> Arc<Engine> {
        drop(engine);
        crate::private_io::close(storage, "actor").unwrap();
        let engine = Engine::open(&dir.join("engine"), crate::storage::open(&dir.join("store")).unwrap()).unwrap();
        crate::private_io::admit(&engine, storage, &format!("{:064x}", 1), "actor").unwrap();
        engine
    }

    /// A project keeps the plans of the requests it planned last. Others go as it opens without an unfinished run.
    #[test]
    fn a_project_keeps_the_plans_of_its_last_requests() {
        let (dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let run = waits_in(&engine, "waits", &storage);
        let all = crate::plans::KEPT + 8;
        crate::private_io::within(Some(storage.clone()), || {
            engine.bind_installation(app("1"))?;
            for n in 0..all { planned(&engine, &format!("request-{n}"), &format!("plan-{n}"))?; }
            // Asked again, the first is one of the last.
            planned(&engine, "request-0", "plan-0")?;
            engine.bind_preparation(plan_of("of no request"))?;
            engine.keep_named("", "a model", "an answer".into())
        })
        .unwrap();
        let counts = || ["preparations", "resolutions", "held_names"].map(|table| rows(&storage, &format!("SELECT COUNT(*) FROM {table}")));
        let engine = opened_again(engine, dir.path(), &storage);
        assert_eq!(counts(), [all + 1, all, all + 1], "a run isn't over, and may need any of them");
        engine.cancel(&run, "actor").unwrap();
        let _engine = opened_again(engine, dir.path(), &storage);
        assert_eq!(counts(), [crate::plans::KEPT, crate::plans::KEPT, crate::plans::KEPT + 1]);
        let has = |n: i64| rows(&storage, &format!("SELECT COUNT(*) FROM preparations WHERE id='plan-{n}'")) == 1;
        assert_eq!((has(0), has(1), has(9), has(all - 1)), (true, false, true, true));
    }

    /// A name that reads as something else in a project: the machine's catalog moves first, so if the project can't take the new name, its
    /// plans are only made again.
    #[test]
    fn a_projects_name_changes_after_the_catalog() {
        let (_dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        crate::private_io::within(Some(storage.clone()), || {
            let catalog = || engine.read_journal(|j| j.catalog()).unwrap();
            let reads = || engine.named("", "a model").unwrap().map(|(answer, _)| answer);
            assert!(engine.rename("a model", "first").unwrap());
            assert_eq!((catalog(), reads()), (1, Some("first".into())));
            assert!(!engine.rename("a model", "first").unwrap());
            assert_eq!(catalog(), 1);
            let records = crate::private_io::records(&storage).unwrap();
            records.full(true);
            let second = "second".repeat(8192);
            assert!(engine.rename("a model", &second).is_err());
            assert_eq!((catalog(), reads()), (2, Some("first".into())));
            records.full(false);
            assert!(engine.rename("a model", &second).unwrap());
            assert_eq!((catalog(), reads()), (3, Some(second)));
        });
    }

    /// A run's folder is silent as it takes its files, and it goes back in line. The folder answers, and the run begins again while the thread
    /// of its first start still takes files too: each has its own.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_run_begins_again_while_what_was_left_of_its_first_start_goes_on() {
        use std::sync::mpsc::channel;
        let (_dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let run = waits_in(&engine, "waits", &storage);
        let inputs: Vec<_> = ["one", "two"].iter().enumerate().map(|(order, text)| {
            let kept = engine.put_run_object(Some(&run), text.as_bytes(), None).unwrap();
            crate::journal::InputFile { input_id: (*text).into(), digest: format!("sha256:{}", kept.sha256), length: kept.length, media_type: "text/plain".into(), order: order as u32 }
        }).collect();
        // As `Pool::takes`: its folder, then its inputs. In between it asks the project's folder, which doesn't answer until `answers`.
        let begins = || {
            let ((answer, answers), (tell, staged), (say, took), (hand, given)) = (channel::<()>(), channel::<()>(), channel::<Result<(), String>>(), channel::<Result<(), String>>());
            let inputs = inputs.clone();
            let began = engine.dispatch_managed(&run, 0, move |engine, id| {
                let spool = engine.staging(id)?;
                let _ = tell.send(());
                let _ = answers.recv();
                let staged = crate::gpu_service::stage_inputs(engine, id, &spool, &inputs).map(drop);
                let _ = say.send(staged.as_ref().map(drop).map_err(ToString::to_string));
                staged
            }, move |_, _, took| { let _ = hand.send(took.map_err(|error| error.to_string())); Ok(()) }).unwrap();
            assert!(began);
            (answer, staged, took, given)
        };
        let first = begins();
        first.1.recv().unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !engine.is_away(Some(&storage)) || engine.owns_key(&engine.run_key(&run)) {
            assert!(std::time::Instant::now() < until, "it isn't back in line");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(engine.get(&run).unwrap().state, State::Queued);
        // The folder answers again. A request finds it (`open_private`), and dispatch starts the run.
        engine.looked(&project, true);
        let second = begins();
        second.1.recv().unwrap();
        // The first one's thread goes on too.
        first.0.send(()).unwrap();
        first.2.recv().unwrap().unwrap();
        second.0.send(()).unwrap();
        assert_eq!(second.3.recv().unwrap(), Ok(()));
    }

    /// A run is canceled as it takes its files, and then its folder falls silent. It ends without having started, and what is held for it
    /// goes, also if its end can't be written at first.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_run_canceled_as_it_takes_its_files_is_let_go_of() {
        for busy in [false, true] {
            let (dir, engine, project, was, _) = a_project_to_move();
            let storage = project_open(&project, &was, 1);
            engine.with_journal(|j| j.give_up_after(std::time::Duration::from_millis(20))).unwrap();
            let (goes, gone) = std::sync::mpsc::channel();
            let goes = Mutex::new(goes);
            engine.on_canceled(Box::new(move |run| goes.lock().unwrap().send(run.to_owned()).unwrap()));
            let run = waits_in(&engine, "waits", &storage);
            let (_answer, answers) = std::sync::mpsc::channel::<()>();
            assert!(engine.dispatch_managed(&run, 0, move |_, _| { let _ = answers.recv(); Ok(()) }, |_, _, _| panic!("it starts")).unwrap());
            assert_eq!(engine.cancel(&run, "actor").unwrap().state, State::Starting);
            let other = rusqlite::Connection::open(dir.path().join("engine/executions.sqlite3")).unwrap();
            if busy { other.execute_batch("BEGIN IMMEDIATE").unwrap(); }
            let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
            while engine.owns_key(&engine.run_key(&run)) {
                assert!(std::time::Instant::now() < until, "it still takes them");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            if busy {
                assert_eq!((engine.state(&run).unwrap(), gone.try_recv().ok()), (State::Starting, None));
                other.execute_batch("COMMIT").unwrap();
                engine.reconcile().unwrap();
            }
            assert_eq!(engine.state(&run).unwrap(), State::Canceled, "busy: {busy}");
            assert_eq!(gone.try_recv().ok(), Some(run), "busy: {busy}");
        }
    }

    /// The engine goes without ending anything, as when the power fails.
    fn starts_again(dir: &tempfile::TempDir, engine: Arc<Engine>, storage: &api::machine::LocalPrivateStorage) -> Arc<Engine> {
        drop(engine);
        crate::private_io::close(storage, "actor").unwrap();
        Engine::open(&dir.path().join("engine"), crate::storage::open(&dir.path().join("store")).unwrap()).unwrap()
    }
    fn admitted(engine: &Arc<Engine>, storage: &api::machine::LocalPrivateStorage) {
        crate::private_io::admit(engine, storage, &format!("{:064x}", storage.generation), "actor").unwrap();
    }
    /// How many of the project's runs `engine`'s journal has.
    fn rows_of(engine: &Engine, project: &str) -> i64 {
        let journal = rusqlite::Connection::open(engine.root.join("executions.sqlite3")).unwrap();
        journal.query_row("SELECT COUNT(*) FROM executions WHERE invocation LIKE '%'||?1||'%'", [project], |row| row.get(0)).unwrap()
    }
    fn open_as(project: &str, at: &Path, ordinary: bool) -> api::machine::LocalPrivateStorage {
        let storage = api::machine::LocalPrivateStorage { project_id: project.to_owned(), generation: 1, view_root: at.to_owned(), ordinary };
        let marker = api::machine::LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: format!("{:064x}", 1) };
        fs::write(at.join(api::machine::LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        crate::private_io::register(&storage, &marker.token, "actor").unwrap();
        storage
    }

    #[test]
    fn a_projects_run_stands_in_its_row_alone() {
        let (_dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let run = goes_in(&engine, "run", &storage);
        engine.with_journal(|j| { j.register_process(&run, platform::process::Birth::own()?)?; j.running(&run, None) }).unwrap();
        let kept = || crate::project_objects::on(&storage, |project| {
            let mut bodies = project.prepare("SELECT CAST(body AS TEXT) FROM payloads WHERE context='execution:'||?1").unwrap();
            let bodies = bodies.query_map([&run], |row| row.get::<_, String>(0)).unwrap();
            Ok(bodies.map(|body| serde_json::from_str::<serde_json::Map<_, _>>(&body.unwrap()).unwrap()).collect::<Vec<_>>())
        }).unwrap();
        assert_eq!(kept().len(), 1, "its start wrote to the project's folder");
        ends(&engine, &run);
        let journal = rusqlite::Connection::open(engine.root.join("executions.sqlite3")).unwrap();
        let row: String = journal.query_row("SELECT record FROM executions WHERE id=?1", [&run], |row| row.get(0)).unwrap();
        let row: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&row).unwrap();
        let whole = serde_json::to_value(engine.get(&run).unwrap()).unwrap();
        for field in crate::journal::STANDS {
            assert_eq!(row.get(field), whole.get(field), "{field}");
            assert!(row.contains_key(field) && kept().iter().all(|body| !body.contains_key(field)), "{field}");
        }
    }

    /// A run that an earlier build recorded: its record in the folder has all of it, and its row only some of where it stands, and where
    /// an encrypted project is. It's read as it was, and one that was given a GPU and never started goes back in line.
    #[test]
    fn a_run_an_earlier_build_recorded_is_read_as_it_was_and_goes_on() {
        for ordinary in [true, false] {
            let (dir, engine, project, was, _) = a_project_to_move();
            let storage = open_as(&project, &was, ordinary);
            let (run, ended) = (goes_in(&engine, "run", &storage), goes_in(&engine, "ended", &storage));
            ends(&engine, &ended);
            // An engine that starts raises how far revisions may have gone, whoever wrote them.
            let as_kept = |engine: &Engine, id: &str| {
                let mut kept = serde_json::to_value(engine.read_journal(|j| j.get(id)).unwrap()).unwrap();
                kept.as_object_mut().unwrap().remove("revision_ceiling");
                kept
            };
            let before = [as_kept(&engine, &run), as_kept(&engine, &ended)];
            let journal = rusqlite::Connection::open(engine.root.join("executions.sqlite3")).unwrap();
            for (id, whole) in [&run, &ended].into_iter().zip(&before) {
                let pointer = crate::private_journal::write(Some(&storage), &format!("execution:{id}"), whole.to_string().as_bytes()).unwrap();
                let lacks = ["revision", "attempt", "width", "running_revision", "executed_ms", "executor"].map(|field| format!("'$.{field}'")).join(",");
                journal.execute(&format!("UPDATE executions SET record=json_set(json_remove(record,{lacks}),'$._private_payload',?1) WHERE id=?2"), [&String::from_utf8(pointer).unwrap(), id]).unwrap();
                let (digest, path) = (crate::private_io::unplaced(&storage).view_root, storage.view_root.clone());
                journal.execute("UPDATE executions SET record=replace(record,?1,?2), invocation=replace(invocation,?1,?2) WHERE id=?3", [digest.to_str().unwrap(), path.to_str().unwrap(), id]).unwrap();
            }
            drop(journal);
            let engine = starts_again(&dir, engine, &storage);
            admitted(&engine, &storage);
            for (id, whole) in [&run, &ended].into_iter().zip(before) {
                let (mut kept, mut whole) = (as_kept(&engine, id), whole);
                let revision = |kept: &mut Value| kept.as_object_mut().unwrap().remove("revision").unwrap().as_u64().unwrap();
                assert_eq!(revision(&mut kept) > revision(&mut whole), *id == run, "ordinary: {ordinary}");
                assert_eq!(kept, whole, "ordinary: {ordinary}");
            }
            engine.reconcile_project(&project).unwrap();
            assert_eq!((engine.get(&run).unwrap().state, engine.get(&run).unwrap().attempt), (State::Queued, 1));
            assert!(engine.with_journal(|j| j.claim(&run, 1)).unwrap());
            assert_eq!(engine.get(&run).unwrap().attempt, 2);
            ends(&engine, &run);
            assert_eq!(engine.get(&run).unwrap().state, State::Failed);
        }
    }

    /// A project's folder comes to a machine with a run that was going elsewhere: nothing of it runs here, and it neither keeps the
    /// project open nor from being forgotten. Back where the run's row is, the row counts.
    #[test]
    fn a_folder_whose_run_has_no_row_here_starts_nothing_and_holds_nothing_up() {
        let (dir, engine, project, was, now) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let run = goes_in(&engine, "run", &storage);
        crate::private_io::close(&storage, "actor").unwrap();
        fs::rename(&was, &now).unwrap();
        let elsewhere = Engine::open(&dir.path().join("elsewhere"), crate::storage::open(&dir.path().join("another store")).unwrap()).unwrap();
        let there = project_open(&project, &now, 1);
        admitted(&elsewhere, &there);
        elsewhere.reconcile_project(&project).unwrap();
        assert!(elsewhere.nonterminal(usize::MAX).unwrap().is_empty() && elsewhere.active(usize::MAX).unwrap().is_empty());
        elsewhere.close_private_storage(&project).unwrap();
        crate::private_io::close(&there, "actor").unwrap();
        fs::rename(&now, &was).unwrap();
        assert!(elsewhere.forget_project(&project).unwrap(), "nothing of it is recorded there");

        engine.owned.lock().remove(&engine.run_key(&run));
        project_open(&project, &was, 1);
        admitted(&engine, &storage);
        engine.reconcile_project(&project).unwrap();
        assert_eq!(engine.get(&run).unwrap().state, State::Queued);
        crate::private_io::close(&storage, "actor").unwrap();
        fs::rename(&was, &now).unwrap();
        project_open(&project, &now, 1);
        crate::private_io::close(&there, "actor").unwrap();
        fs::remove_dir_all(&now).unwrap();
        assert!(elsewhere.forget_project(&project).unwrap());
    }

    /// The power fails with an encrypted project open and a run of it going. The run's row stays, since the run ends from it, until the
    /// project is opened again and locked, or Calcifer says its folder is gone.
    #[test]
    fn an_encrypted_projects_rows_go_after_a_power_cut() {
        for opens in [true, false] {
            let (dir, engine, project, was, _) = a_project_to_move();
            let storage = open_as(&project, &was, false);
            let run = goes_in(&engine, "run", &storage);
            let engine = starts_again(&dir, engine, &storage);
            let looks = |gone: Option<Arc<dyn Fn(&str) -> bool + Send + Sync>>| {
                engine.forget_gone_projects(gone);
                while !engine.threads.done() { std::thread::sleep(std::time::Duration::from_millis(1)); }
                rows_of(&engine, &project)
            };
            assert_eq!((looks(None), looks(Some(Arc::new(|_| false)))), (1, 1));
            if opens {
                admitted(&engine, &storage);
                engine.reconcile_project(&project).unwrap();
                engine.cancel(&run, "actor").unwrap();
                engine.close_private_storage(&project).unwrap();
                crate::private_io::close(&storage, "actor").unwrap();
            } else {
                fs::remove_dir_all(&was).unwrap();
                let its = project.clone();
                assert_eq!((looks(None), looks(Some(Arc::new(move |project| project == its)))), (1, 0));
            }
            assert_eq!(rows_of(&engine, &project), 0, "opens: {opens}");
        }
    }

    /// Two writes of a run fail once the run's new record is in its project's folder. What is read from memory is what the journal
    /// names in the folder, then and after the next write that goes through.
    #[test]
    fn memory_has_what_the_journal_names_after_a_write_that_failed() {
        let (_dir, engine, project, was, _) = a_project_to_move();
        let storage = project_open(&project, &was, 1);
        let run = goes_in(&engine, "run", &storage);
        let waits = engine.accept_runs("actor", vec![accepted_in("waits", &storage)], true).unwrap().remove(0).unwrap().0;
        let same = |run: &str| {
            let kept = crate::private_journal::for_all(|| engine.read_journal(|j| j.get(run))).unwrap();
            crate::private_io::finished(&project, &format!("execution:{run}"));
            let in_folder = engine.read_journal(|j| j.get(run)).unwrap();
            assert_eq!(serde_json::to_value(&in_folder).unwrap(), serde_json::to_value(&kept).unwrap());
            crate::private_journal::keep_unfinished(engine.read_journal(|j| j.unfinished_records(&project)).unwrap());
            kept
        };
        // One changes only the run's row, the other what's in the folder.
        let starts = || engine.with_journal(|j| j.register_process(&run, platform::process::Birth::own()?)).map(drop);
        let binds = || engine.bind_prepared(&waits.id, Invocation { lane: "int8".into(), ..waits.invocation.clone() }, "", Default::default(), None).map(drop);
        let beside = rusqlite::Connection::open(engine.root.join("executions.sqlite3")).unwrap();
        beside.execute_batch("CREATE TRIGGER refused BEFORE UPDATE ON executions BEGIN SELECT RAISE(FAIL,'refused'); END").unwrap();
        assert!([starts(), starts(), binds(), binds()].iter().all(Result::is_err));
        assert_eq!((same(&run).process, same(&waits.id).invocation.lane), (None, String::new()));
        beside.execute_batch("DROP TRIGGER refused").unwrap();
        starts().and_then(|()| binds()).unwrap();
        assert!(same(&run).process.is_some() && same(&waits.id).invocation.lane == "int8");
    }

    /// Opened where it moved to while its earlier folder doesn't answer: it alone waits, and opens once that folder no longer holds it.
    #[cfg(unix)]
    #[test]
    fn a_project_opened_again_waits_for_its_earlier_folder_alone() {
        let (dir, engine, project, was, now) = a_project_to_move();
        project_open(&project, &was, 1);
        let (other, theirs) = another_project(&engine, dir.path());
        fs::rename(&was, &now).unwrap();
        fs::create_dir(&was).unwrap();
        std::thread::scope(|threads| {
            let silent = Silent::at(&was);
            let opening = threads.spawn(|| project_open(&project, &now, 1));
            let waiting = silent.looked();
            let in_time = others_go_on(threads, &engine, &theirs, &other);
            silent.answers([waiting], b"");
            opening.join().unwrap();
            assert!(in_time);
        });
        assert!(crate::private_io::look(&project).held);
    }

    /// The clean-up a lock owes is done though the project was unlocked in another view since, and leaves it open there.
    #[test]
    fn a_view_a_lock_ended_goes_with_its_project_open_in_another() {
        let (_dir, engine, project, was, now) = a_project_to_move();
        let ended = goes_in(&engine, "ended", &project_open(&project, &was, 1));
        ends(&engine, &ended);
        // Its sealed mount point refuses every read.
        let marker = was.join(api::machine::LOCAL_PRIVATE_MARKER);
        fs::remove_file(&marker).unwrap();
        fs::create_dir(&marker).unwrap();
        fs::create_dir(&now).unwrap();
        let storage = project_open(&project, &now, 2);
        engine.end_project(&project, &was).unwrap();
        assert_eq!(engine.get(&ended).unwrap_err().kind(), io::ErrorKind::NotFound);
        assert!(crate::private_io::look(&project).held);
        let run = goes_in(&engine, "run", &storage);
        assert_eq!(engine.end_project(&project, &was).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(engine.get(&run).unwrap().state, State::Starting);
    }

    /// The same, a run accepted in the new view while the ended one's still stops, or as the records are about to go: refused, and
    /// asked again.
    #[test]
    fn a_run_accepted_as_an_ended_view_goes_is_kept() {
        for late in [false, true] {
            let (_dir, engine, project, was, now) = a_project_to_move();
            let stopping = goes_in(&engine, "stopping", &project_open(&project, &was, 1));
            fs::remove_dir_all(&was).unwrap();
            fs::create_dir(&now).unwrap();
            let stopped = || engine.owned.lock().remove(&engine.run_key(&stopping));
            std::thread::scope(|threads| {
                let ended = threads.spawn(|| engine.end_project(&project, &was));
                std::thread::sleep(std::time::Duration::from_millis(300));
                let run = if late {
                    let journal = engine.backend.journal.as_ref().unwrap().lock().unwrap();
                    stopped();
                    // By then the other has looked at the folders, and waits for this journal.
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let storage = project_open(&project, &now, 2);
                    drop(journal);
                    engine.accept_runs("actor", vec![accepted_in("run", &storage)], true).unwrap().remove(0).unwrap().0.id
                } else {
                    let run = goes_in(&engine, "run", &project_open(&project, &now, 2));
                    stopped();
                    run
                };
                // The late one may also come just after the rest went.
                let ended = ended.join().unwrap();
                assert!(ended.as_ref().map_or_else(|error| error.kind() == io::ErrorKind::AlreadyExists, |()| late), "{ended:?}");
                assert_eq!(engine.get(&run).unwrap().state, if late { State::Queued } else { State::Starting });
            });
        }
    }

    #[test]
    fn observe_progress_detail_preserves_units_and_advances_upload_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open(&dir.path().join("engine"), store).unwrap();

        let id = "quant-run-1";
        let accepting = crate::journal::Accepting {
            id,
            digest: "sha256:test",
            invocation: Invocation::default(),
            objects: &[],
            spec: b"{}",
        };
        let (record, _) = engine
            .accept_runs("actor", vec![accepting], false)
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
            .unwrap();
        let id = record.id.as_str();

        // Simulate quantize finishing 396/396 tensor steps.
        engine
            .observe_progress(id, 396, json!({"stage": "uploading (klein_int8)", "position": 396, "total": 396}).to_string())
            .unwrap();
        let before = engine.get(id).unwrap();
        assert_eq!(before.completed_units, 396);
        let rev_before = before.revision;

        // Byte-level upload progress updates detail without regressing completed_units.
        let upload_detail = json!({"stage": "uploading int8 to bfl/klein-9b", "bytes_done": 1_048_576, "bytes_total": 10_485_760}).to_string();
        engine.observe_progress_detail(id, upload_detail.clone()).unwrap();
        let mid = engine.get(id).unwrap();
        assert_eq!(mid.completed_units, 396);
        assert_eq!(mid.progress.as_deref(), Some(upload_detail.as_str()));
        assert!(mid.revision > rev_before);

        // Identical byte detail does not spuriously bump revision (so real stalls still surface).
        let rev_mid = mid.revision;
        engine.observe_progress_detail(id, upload_detail).unwrap();
        assert_eq!(engine.get(id).unwrap().revision, rev_mid);

        // Advancing byte count bumps revision and updates bytes_done.
        let done_detail = json!({"stage": "uploading int8 to bfl/klein-9b", "bytes_done": 10_485_760, "bytes_total": 10_485_760}).to_string();
        engine.observe_progress_detail(id, done_detail.clone()).unwrap();
        let after = engine.get(id).unwrap();
        assert_eq!(after.completed_units, 396);
        assert_eq!(after.progress.as_deref(), Some(done_detail.as_str()));
        assert!(after.revision > rev_mid);

        // Paused, it says so with the steps it has done, and goes on from what it said before.
        let step = json!({"stage": "Turn / denoising", "step_ms": 900.0, "position": 4, "total": 8}).to_string();
        engine.observe_progress(id, 400, step.clone()).unwrap();
        engine.observe_pause(id, true).unwrap();
        let paused = engine.get(id).unwrap();
        let said: Value = serde_json::from_str(paused.progress.as_deref().unwrap()).unwrap();
        assert_eq!((said["stage"].as_str(), said["position"].as_u64(), said["total"].as_u64()), (Some("Turn / paused"), Some(4), Some(8)));
        assert_eq!(said["step_ms"].as_f64(), Some(0.0), "no step runs");
        assert_eq!(paused.completed_units, 400);
        engine.observe_waits(id, None).unwrap();
        assert_eq!(engine.get(id).unwrap().progress, paused.progress, "it waits on no download, and is still paused");
        engine.observe_pause(id, false).unwrap();
        assert_eq!(engine.get(id).unwrap().progress, Some(step));
    }

    /// cr-634: a change of its record hid what a run had said until its next word.
    #[test]
    fn a_runs_count_stays_shown_when_its_record_changes() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open(&dir.path().join("engine"), store).unwrap();
        let accepting = crate::journal::Accepting { id: "run-1", digest: "sha256:test", invocation: Invocation::default(), objects: &[], spec: b"{}" };
        let (record, _) = engine.accept_runs("actor", vec![accepting], false).unwrap().into_iter().next().unwrap().unwrap();
        let id = record.id.as_str();
        engine.bind_prepared(id, Invocation { package: "maker".into(), ..Default::default() }, "bound", CallMemo::default(), None).unwrap();
        assert!(engine.claim_for_test(id).unwrap());
        engine.mark_owned_for_test(id, true);
        let works = || {
            engine.with_journal(|j| j.register_process(id, Birth::of(std::process::id()).unwrap())).unwrap();
            assert!(engine.authorize_managed(id, None).unwrap());
        };
        works();
        let shown = || { let run = engine.get(id).unwrap(); (run.completed_units, run.progress.unwrap_or_default()) };
        let said = (3, json!({"stage": "denoising", "position": 3, "total": 8}).to_string());
        engine.observe_progress(id, said.0, said.1.clone()).unwrap();
        assert_eq!(shown(), said);
        engine.set_width(id, 2).unwrap();
        engine.fetched(id, 1, 2).unwrap();
        assert_eq!(shown(), said);
        let next = (4, json!({"stage": "denoising", "position": 4, "total": 8}).to_string());
        engine.observe_progress(id, next.0, next.1.clone()).unwrap();
        assert_eq!(shown(), next);
        // A run that begins anew on another executor counts from the start.
        assert!(engine.redeliver(id).unwrap());
        works();
        engine.observe_progress(id, 1, said.1.clone()).unwrap();
        assert_eq!(shown().0, 1);
    }

    /// cl-1729: a run's box says that it's paused while something it called is, and nothing it called goes on.
    #[test]
    fn a_run_says_it_is_paused_once_nothing_it_called_goes_on() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Arc::new(Engine::open(&dir.path().join("engine"), store).unwrap());
        let accepting = crate::journal::Accepting { id: "run-1", digest: "sha256:test", invocation: Invocation::default(), objects: &[], spec: b"{}" };
        let (root, _) = engine.accept_runs("actor", vec![accepting], false).unwrap().into_iter().next().unwrap().unwrap();
        engine.with_journal(|j| { assert!(j.claim(&root.id, 0)?); j.register_process(&root.id, Birth::own()?)?; j.running(&root.id, None) }).unwrap();
        // As a character says it: it has no count of its own.
        let own = json!({"stage": "Generating the front view", "step_ms": 0.0}).to_string();
        engine.observe_progress(&root.id, 1, own.clone()).unwrap();
        // A call at work until its end is dropped.
        let calls = |id: &str, caller: &str| {
            let call = engine.accept_child("actor", id, "sha256:call", Invocation::default(), &engine.get(caller).unwrap(), None).unwrap().0.id;
            let (end, ends) = std::sync::mpsc::channel::<()>();
            assert!(engine.dispatch_managed(&call, 0, |_, _| Ok(()), move |engine, id, _| {
                let _ = ends.recv();
                engine.finish(&id, Outcome::Failed(crate::journal::Failure::machine("over", "It's over."))).map(drop)
            }).unwrap());
            engine.mark_running_output_phase_for_test(&call).unwrap();
            (call, end)
        };
        let says = || engine.get(&root.id).unwrap().progress.unwrap();
        let paused = |said: &str| said.contains(r#""stage":"paused""#);
        let comes_to_paused = || {
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while !paused(&says()) {
                assert!(Instant::now() < until, "{}", says());
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };

        let (one, one_ends) = calls("one", &root.id);
        let (_, other_ends) = calls("other", &root.id);
        engine.observe_pause(&one, true).unwrap();
        assert_eq!(says(), own, "the other goes on");
        drop(other_ends);
        comes_to_paused();
        let (third, third_ends) = calls("third", &root.id);
        assert_eq!(says(), own, "the third has begun");
        // The third waits for a call of its own, which is paused in turn.
        let (deep, deep_ends) = calls("deep", &third);
        engine.observe_pause(&deep, true).unwrap();
        assert!(paused(&says()), "{}", says());
        engine.observe_pause(&deep, false).unwrap();
        assert_eq!(says(), own);
        drop((deep_ends, third_ends));
        comes_to_paused();
        // What the run says of itself stays apart from its calls.
        engine.observe_pause(&root.id, true).unwrap();
        engine.observe_pause(&one, false).unwrap();
        assert!(paused(&says()), "it's paused itself: {}", says());
        engine.observe_pause(&root.id, false).unwrap();
        assert_eq!(says(), own);
        drop(one_ends);
    }

    /// cr-648: a call waits in line and says why from the first, and each thing it says has a number past the last, however many there are.
    #[test]
    fn a_call_says_from_the_first_why_it_waits() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open(&dir.path().join("engine"), store).unwrap();
        let accepting = crate::journal::Accepting { id: "run-1", digest: "sha256:test", invocation: Invocation::default(), objects: &[], spec: b"{}" };
        let (root, _) = engine.accept_runs("actor", vec![accepting], false).unwrap().into_iter().next().unwrap().unwrap();
        let call = |id: &str| engine.accept_child("actor", id, "sha256:call", Invocation::default(), &root, None).unwrap().0.id;
        let downloads = |models: &[&str]| crate::journal::Waits { on: vec!["item".into()], models: models.iter().map(|model| (*model).into()).collect(), ..Default::default() };
        let (first, second) = (call("call-1"), call("call-2"));
        let mut last = engine.get(&first).unwrap().revision;
        let mut hears = |place: Option<u32>| {
            let now = engine.get(&first).unwrap();
            assert_eq!((now.waiting.as_deref(), now.place), (Some("waiting for a GPU"), place));
            assert!(now.revision > last, "{} after {last}", now.revision);
            last = now.revision;
        };
        for place in std::iter::once(None).chain((1..5000).map(Some)) {
            engine.set_waiting(&first, Some("waiting for a GPU".into()), place, false).unwrap();
            hears(place);
        }
        let before = engine.get(&second).unwrap().revision;
        engine.observe_waits(&second, Some(downloads(&["h3"]))).unwrap();
        let now = engine.get(&second).unwrap();
        assert!(now.progress.as_deref().is_some_and(|said| said.contains("waiting for h3 to download")) && now.revision > before, "{:?}", now.progress);

        // Bound while its models still come, it goes on saying so.
        let preparing = engine.accept_child("actor", "call-3", "sha256:call", Invocation::default(), &root, Some(crate::journal::PREPARING)).unwrap().0.id;
        engine.observe_waits(&preparing, Some(downloads(&["h3"]))).unwrap();
        let before = engine.get(&preparing).unwrap();
        assert!(before.progress.as_deref().is_some_and(|said| said.contains("waiting for h3 to download")), "{:?}", before.progress);
        engine.bind_prepared(&preparing, Invocation { package: "maker".into(), ..Default::default() }, "bound", CallMemo::default(), None).unwrap();
        let bound = engine.get(&preparing).unwrap();
        assert!(bound.progress == before.progress && bound.revision > before.revision, "{:?}", bound.progress);
    }

    /// cr-648: what a run says as its record changes, and what it says once its attempt's thread has ended, has a number past all before.
    #[test]
    fn no_two_things_a_run_says_have_one_number() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Arc::new(Engine::open(&dir.path().join("engine"), store).unwrap());
        let accepting = crate::journal::Accepting { id: "run-1", digest: "sha256:test", invocation: Invocation::default(), objects: &[], spec: b"{}" };
        let (record, _) = engine.accept_runs("actor", vec![accepting], false).unwrap().into_iter().next().unwrap().unwrap();
        let (id, key) = (record.id.clone(), engine.run_key(&record.id));
        engine.bind_prepared(&id, Invocation { package: "maker".into(), ..Default::default() }, "bound", CallMemo::default(), None).unwrap();
        let revision = || engine.get(&id).unwrap().revision;
        let downloads = || Some(crate::journal::Waits { on: vec!["item".into()], models: vec!["h3".into()], ..Default::default() });

        // Its attempt's thread leaves it in line, where it waits for a download, and ends after that was read.
        let (read, reads) = std::sync::mpsc::channel();
        let said = downloads();
        assert!(engine.dispatch_managed(&id, 1, |_, _| Ok(()), move |engine, id, _| {
            engine.back_in_line(&id);
            engine.observe_waits(&id, said).unwrap();
            read.send(engine.get(&id).unwrap().revision).unwrap();
            Ok(())
        }).unwrap());
        let heard: u64 = reads.recv().unwrap();
        while engine.owned.lock().contains(&key) || engine.progress.lock().get(&key).is_some_and(|held| held.waits.is_some()) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        engine.observe_waits(&id, downloads()).unwrap();
        assert!(revision() > heard, "{} after {heard}", revision());

        assert!(engine.claim_for_test(&id).unwrap());
        engine.mark_owned_for_test(&id, true);
        engine.with_journal(|j| j.register_process(&id, Birth::of(std::process::id()).unwrap())).unwrap();
        assert!(engine.authorize_managed(&id, None).unwrap());
        let step = |position: u64| json!({"stage": "denoising", "position": position, "total": 8}).to_string();
        engine.observe_progress(&id, 3, step(3)).unwrap();
        // The next one was made on the record as it was before this change, and is shown after it.
        let mut late = engine.progress.lock().get(&key).unwrap().clone();
        engine.set_width(&id, 2).unwrap();
        let heard = revision();
        (late.completed_units, late.detail, late.count) = (4, step(4), late.count + 1);
        engine.progress.lock().insert(key.clone(), late);
        assert_eq!(engine.get(&id).unwrap().progress, Some(step(4)));
        assert!(revision() > heard, "{} after {heard}", revision());
    }

    pub(crate) fn scan_dir_for_canaries(root: &Path, canaries: &[&[u8]]) -> (Vec<PathBuf>, Vec<PathBuf>) {
        let mut canary_hits = Vec::new();
        let mut sqlite_hits = Vec::new();
        if !root.exists() {
            return (canary_hits, sqlite_hits);
        }
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if name.starts_with("executions.sqlite3") {
                        sqlite_hits.push(path.clone());
                    }
                }
                if path.is_dir() {
                    stack.push(path);
                } else if let Ok(bytes) = fs::read(&path) {
                    if canaries
                        .iter()
                        .any(|needle| bytes.windows(needle.len()).any(|w| w == *needle))
                    {
                        canary_hits.push(path);
                    }
                }
            }
        }
        (canary_hits, sqlite_hits)
    }

    fn exercise_zero_trace_canary(encrypted_fallback: bool) {
        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("weights-store");
        let engine_root = dir.path().join("engine");
        let store = crate::storage::open(&store_dir).unwrap();
        let engine = if encrypted_fallback {
            Engine::open_zero_trace_encrypted_fallback(&engine_root, store).unwrap()
        } else {
            Engine::open_with_zero_trace(&engine_root, store, true, false).unwrap()
        };
        assert!(engine.is_zero_trace());
        if encrypted_fallback {
            assert!(engine.is_encrypted_fallback());
        }

        let canary_prompt = "CANARY_PROMPT_ZERO_TRACE_9f81c2e7";
        let canary_input = b"CANARY_INPUT_IMAGE_BYTES_4b29a1d0";
        let canary_output = b"CANARY_OUTPUT_RENDER_BYTES_7c30e8a5";
        let canaries: &[&[u8]] = &[canary_prompt.as_bytes(), canary_input, canary_output];

        let actor = "actor-zero-trace";
        let req_id = "req-canary-1";
        let scope_id = "scratch:11112222333344445555666677778888";
        engine
            .sealed_vault()
            .unwrap()
            .unlock_scope(scope_id, [0x33u8; 32], actor)
            .unwrap();

        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
        // 1. Upload canary input blob into the run-objects store (separate from weights store).
        let objects = Arc::new(crate::objects::Objects::new(engine.clone()));
        engine.hold_memos(&objects);
        let input_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(canary_input));
        let input_digest = format!("sha256:{input_hex}");
        objects.carried(actor, &input_digest, canary_input).unwrap();
        assert_eq!(
            objects.read(actor, &input_digest).unwrap().as_deref(),
            Some(canary_input.as_slice())
        );

        let input_ref = tensorfs::format::ObjectRef {
            sha256: input_hex.clone(),
            length: canary_input.len() as u64,
        };
        let invocation = Invocation {
            package: "test/pkg".into(),
            entrypoint: "generate".into(),
            input: json!({ "prompt": canary_prompt }),
            inputs: vec![crate::journal::InputFile {
                input_id: "image".into(),
                digest: input_digest.clone(),
                length: canary_input.len() as u64,
                media_type: "image/png".into(),
                order: 0,
            }],
            ..Invocation::default()
        };
        let spec_bytes = format!("{{\"prompt\":\"{canary_prompt}\"}}").into_bytes();
        let accepting = crate::journal::Accepting {
            id: req_id,
            digest: "sha256:canary-req",
            invocation,
            objects: std::slice::from_ref(&input_ref),
            spec: &spec_bytes,
        };
        let (record, created) = engine
            .accept_runs(actor, vec![accepting], false)
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
            .unwrap();
        assert!(created);
        let exec_id = record.id.clone();

        // 2. Record a triage bundle with the canary prompt: must remain in RAM only (zero triage/*.json).
        engine.record_triage(
            &exec_id,
            &crate::triage::Facts {
                request_id: req_id,
                attempt: 1,
                terminal: "failed",
                origin: "runtime",
                code: "test_code",
                message: canary_prompt,
                traceback: canary_prompt,
                executor_pid: 42,
                stderr_tail: canary_prompt,
                fault: "",
            },
        );
        let (_, triage_bytes) = engine.triage(&exec_id).unwrap().expect("RAM triage present");
        assert!(
            triage_bytes
                .windows(canary_prompt.len())
                .any(|w| w == canary_prompt.as_bytes()),
            "in-memory triage should still serve authorized readers before purge"
        );
        assert!(!engine_root.join("triage").exists());
        assert!(!engine.run_data_root().join("triage").exists());

        // 3. Stage canary output, take into custody, retain as product, finish run, commit terminal.
        let spool = engine.staging(&exec_id).unwrap();
        fs::write(spool.join("out.bin"), canary_output).unwrap();
        let output_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(canary_output));
        let output_obj = tensorfs::format::ObjectRef {
            sha256: output_hex.clone(),
            length: canary_output.len() as u64,
        };
        let result = engine
            .managed_result_record(
                &exec_id,
                &spool,
                json!({ "text": canary_prompt }),
                vec![crate::journal::AssetBinding {
                    relative_path: "out.bin".into(),
                    asset_ref: "asset:out".into(),
                    media_type: "application/octet-stream".into(),
                    length: canary_output.len() as u64,
                }],
                vec![],
            )
            .unwrap();
        // Drop staging spool as execution does once custody succeeds.
        drop(Spool(spool));

        // held_memos must be disabled in zero_trace mode.
        assert!(objects.keep(&record, &result).unwrap().is_none());

        // Claim & finish the run -> stores `result` in the sealed journal.
        // Owner decision (2026-12-16): inputs stay encrypted on disk after terminal completion
        // (never immediately unlinked) until explicit deletion or disk-pressure reclaim.
        assert!(engine.with_journal(|j| j.claim(&exec_id, 0)).unwrap());
        engine.finish(&exec_id, Outcome::Completed(result)).unwrap();
        assert_eq!(
            objects.read(actor, &input_digest).unwrap().as_deref(),
            Some(canary_input.as_slice()),
            "input blob stays encrypted and readable after terminal completion until deleted"
        );

        // Retain output into run-objects store from custody result (as `Runs::terminal` does).
        let mut opened = engine.open_result(&exec_id, 0).unwrap();
        crate::products::retain(
            &engine,
            actor,
            &exec_id,
            "owner:canary-out",
            &mut opened,
            &output_obj,
        )
        .unwrap();
        drop(opened);

        // Commit public terminal -> results/<id>/ is immediately unlinked.
        engine
            .commit_public_terminal(&exec_id, b"terminal-events".to_vec())
            .unwrap();
        assert!(
            !engine.custody_root(&exec_id).unwrap().join("results").join(&exec_id).exists(),
            "results/<id>/ must be unlinked immediately after commit_public_terminal"
        );

        // Verify output still reads back cleanly until client purges (decrypting in fallback mode).
        let mut round_trip = Vec::new();
        engine
            .open_run_part(Some(&exec_id), &output_obj)
            .unwrap()
            .read_to_end(&mut round_trip)
            .unwrap();
        assert_eq!(round_trip, canary_output);

        // Even BEFORE purge, neither persistent engine_root nor persistent weights store may hold
        // any plaintext canary or executions.sqlite3!
        let (engine_hits, engine_sqlite) = scan_dir_for_canaries(&engine_root, canaries);
        let (store_hits, store_sqlite) = scan_dir_for_canaries(&store_dir, canaries);
        assert!(
            engine_hits.is_empty(),
            "found plaintext canary in engine_root before purge: {engine_hits:?}"
        );
        assert!(
            store_hits.is_empty(),
            "found plaintext canary in persistent weights store: {store_hits:?}"
        );
        assert!(
            engine_sqlite.is_empty() && store_sqlite.is_empty(),
            "executions.sqlite3 must never touch disk in zero_trace mode"
        );

        // 4. Purge run artifacts (as `DELETE /v1/runs/{id}/artifacts` does).
        assert!(engine.purge_run_artifacts(Some(actor), req_id, false).unwrap());
        // Idempotent second purge.
        assert!(!engine.purge_run_artifacts(Some(actor), req_id, false).unwrap());
        assert_eq!(
            engine.get_public(Some(actor), req_id).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert!(engine.triage(&exec_id).unwrap().is_none());
        assert!(engine.open_run_part(Some(&exec_id), &output_obj).is_err());
        });

        // 5. Wipe ephemeral root (as shutdown/rental release does) and assert zero traces anywhere.
        let ephemeral_path = engine.run_data_root().to_path_buf();
        engine.wipe_ephemeral();
        assert!(!ephemeral_path.exists());

        let (post_engine_hits, post_engine_sqlite) = scan_dir_for_canaries(&engine_root, canaries);
        let (post_store_hits, post_store_sqlite) = scan_dir_for_canaries(&store_dir, canaries);
        assert!(post_engine_hits.is_empty());
        assert!(post_store_hits.is_empty());
        assert!(post_engine_sqlite.is_empty());
        assert!(post_store_sqlite.is_empty());
    }

    #[test]
    fn zero_trace_forensic_canary_leaves_zero_disk_traces_in_ram_and_encrypted_modes() {
        exercise_zero_trace_canary(false);
        exercise_zero_trace_canary(true);
    }

    #[test]
    fn zero_trace_parallel_in_memory_journals_do_not_collide() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let store_a = crate::storage::open(&dir_a.path().join("store")).unwrap();
        let store_b = crate::storage::open(&dir_b.path().join("store")).unwrap();
        let engine_a = Engine::open_with_zero_trace(&dir_a.path().join("engine"), store_a, true, false).unwrap();
        let engine_b = Engine::open_with_zero_trace(&dir_b.path().join("engine"), store_b, true, false).unwrap();
        let scope_id = "scratch:aaaabbbbccccddddeeeeffff00001111";
        engine_a
            .sealed_vault()
            .unwrap()
            .unlock_scope(scope_id, [0x61u8; 32], "actor")
            .unwrap();
        engine_b
            .sealed_vault()
            .unwrap()
            .unlock_scope(scope_id, [0x62u8; 32], "actor")
            .unwrap();

        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
        let accepting = crate::journal::Accepting {
            id: "req-a",
            digest: "sha256:a",
            invocation: Invocation::default(),
            objects: &[],
            spec: b"{}",
        };
        engine_a.accept_runs("actor", vec![accepting], false).unwrap();
        assert!(engine_a.get_public(Some("actor"), "req-a").is_ok());
        assert_eq!(
            engine_b.get_public(Some("actor"), "req-a").unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        });

        // Shared-URI reader connection sees writer's workspace_id and rows.
        let uri = format!(
            "file:cozy_engine_journal_test_{}?mode=memory&cache=shared",
            crate::uuid::simple()
        );
        let writer = Journal::open_in_memory(&uri).unwrap();
        let reader = Journal::open_reader_in_memory(&uri).unwrap();
        assert_eq!(writer.workspace_id(), reader.workspace_id());
    }

    #[test]
    fn zero_trace_startup_unlinks_stale_sqlite_files_from_prior_worker_image() {
        let dir = tempfile::tempdir().unwrap();
        let exec_root = dir.path().join("execution");
        fs::create_dir_all(&exec_root).unwrap();
        let stale_files = [
            exec_root.join("executions.sqlite3"),
            exec_root.join("executions.sqlite3-wal"),
            exec_root.join("executions.sqlite3-shm"),
            exec_root.join("executions.sqlite3-journal"),
        ];
        for path in &stale_files {
            fs::write(path, b"stale sqlite bytes").unwrap();
        }
        let unrelated = exec_root.join("keep-me.txt");
        fs::write(&unrelated, b"keep").unwrap();

        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open_with_zero_trace(&exec_root, store.clone(), true, false).unwrap();
        assert!(engine.is_zero_trace());
        for path in &stale_files {
            assert!(
                !path.exists(),
                "zero-trace startup must unlink stale {}",
                path.display()
            );
        }
        assert!(
            unrelated.exists(),
            "zero-trace startup must not remove unrelated files"
        );

        // Fresh directory with no pre-existing SQLite files opens cleanly (NotFound ignored).
        let fresh_root = dir.path().join("fresh-execution");
        let fresh_engine = Engine::open_with_zero_trace(&fresh_root, store, true, false).unwrap();
        assert!(fresh_engine.is_zero_trace());
        assert!(!fresh_root.join("executions.sqlite3").exists());
    }

    fn exercise_artifact_lease_lifecycle(encrypted_fallback: bool) {
        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("weights-store");
        let engine_root = dir.path().join("engine");
        let store = crate::storage::open(&store_dir).unwrap();
        let engine = if encrypted_fallback {
            Engine::open_zero_trace_encrypted_fallback(&engine_root, store).unwrap()
        } else {
            Engine::open_with_zero_trace(&engine_root, store, true, false).unwrap()
        };
        let objects = Arc::new(crate::objects::Objects::new(engine.clone()));
        let actor = "actor-lease-a";
        let other_actor = "actor-lease-b";
        let scope_id = "scratch:0123456789abcdef0123456789abcdef";
        engine
            .sealed_vault()
            .unwrap()
            .unlock_scope(scope_id, [0x42u8; 32], actor)
            .unwrap();
        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
        let payload = b"REMOTE_ARTIFACT_LEASE_PAYLOAD_ZERO_TRACE";
        let hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(payload));
        let digest = format!("sha256:{hex}");
        let object = tensorfs::format::ObjectRef {
            sha256: hex.clone(),
            length: payload.len() as u64,
        };
        objects.carried(actor, &digest, payload).unwrap();
        assert!(objects.stat(actor, &digest).unwrap().is_some());

        let now_ms = crate::machine::lifecycle::now_ms();
        let exp1 = now_ms + 60_000;
        let exp2 = now_ms + 120_000;

        // 1. Create two overlapping leases on the same artifact.
        engine
            .with_journal(|j| j.create_artifact_lease("lease-1", actor, &object, exp1, now_ms))
            .unwrap();
        engine
            .with_journal(|j| j.create_artifact_lease("lease-2", actor, &object, exp2, now_ms))
            .unwrap();

        // 2. Extend lease-1; another actor is forbidden from extending or deleting it.
        let extended = engine
            .with_journal(|j| j.extend_artifact_lease("lease-1", actor, exp2 + 30_000, now_ms))
            .unwrap()
            .expect("lease-1 must extend");
        assert_eq!(extended.expires_at_ms, exp2 + 30_000);
        assert!(engine
            .with_journal(|j| j.extend_artifact_lease("lease-1", other_actor, exp2 + 60_000, now_ms))
            .is_err());
        assert!(matches!(
            engine.release_artifact_lease(other_actor, "lease-1").unwrap(),
            crate::journal::DeleteLeaseOutcome::Forbidden
        ));

        // 3. Releasing lease-1 while lease-2 is active must NOT unlink the artifact.
        assert!(matches!(
            engine.release_artifact_lease(actor, "lease-1").unwrap(),
            crate::journal::DeleteLeaseOutcome::Deleted { .. }
        ));
        assert!(
            objects.stat(actor, &digest).unwrap().is_some(),
            "artifact must stay retained while lease-2 is active"
        );

        // 4. Releasing lease-2 (zero active leases remain) immediately unlinks the sealed blob.
        // Note: TTL-based lease expiry clocks (`purge_expired_artifact_leases_at` / `next_artifact_lease_wait`)
        // were explicitly removed by Owner decision (2026-12-16): rental artifacts stay encrypted on disk
        // until explicitly released/deleted or evicted under disk pressure after being marked saved.
        assert!(matches!(
            engine.release_artifact_lease(actor, "lease-2").unwrap(),
            crate::journal::DeleteLeaseOutcome::Deleted { .. }
        ));
        assert!(
            objects.stat(actor, &digest).unwrap().is_none(),
            "artifact must be unlinked once zero active leases remain"
        );
        assert!(!engine.active_scope().unwrap().has_sealed(&hex));
        });
    }

    #[test]
    fn zero_trace_artifact_lease_lifecycle_tmpfs() {
        exercise_artifact_lease_lifecycle(false);
    }

    #[test]
    fn zero_trace_artifact_lease_lifecycle_encrypted_fallback() {
        exercise_artifact_lease_lifecycle(true);
    }

    #[test]
    fn multi_actor_lease_release_preserves_other_actor_objects_and_updates_wait() {
        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("weights-store");
        let engine_root = dir.path().join("engine");
        let store = crate::storage::open(&store_dir).unwrap();
        let engine = Engine::open_with_zero_trace(&engine_root, store, true, false).unwrap();
        let objects = Arc::new(crate::objects::Objects::new(engine.clone()));

        let actor_a = "actor-multi-a";
        let actor_b = "actor-multi-b";
        let scope_id = "scratch:fedcba9876543210fedcba9876543210";
        let scope_key = [0x55u8; 32];
        engine
            .sealed_vault()
            .unwrap()
            .unlock_scope(scope_id, scope_key, actor_a)
            .unwrap();
        engine
            .sealed_vault()
            .unwrap()
            .unlock_scope(scope_id, scope_key, actor_b)
            .unwrap();
        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
        let payload = b"SHARED_MULTI_ACTOR_ARTIFACT_PAYLOAD";
        let hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(payload));
        let digest = format!("sha256:{hex}");
        let object = tensorfs::format::ObjectRef {
            sha256: hex.clone(),
            length: payload.len() as u64,
        };

        objects.carried(actor_a, &digest, payload).unwrap();
        objects.carried(actor_b, &digest, payload).unwrap();

        let now_ms = crate::machine::lifecycle::now_ms();
        engine
            .with_journal(|j| {
                j.create_artifact_lease("lease-a", actor_a, &object, now_ms + 30_000, now_ms)
            })
            .unwrap();
        engine
            .with_journal(|j| {
                j.create_artifact_lease("lease-b", actor_b, &object, now_ms + 90_000, now_ms)
            })
            .unwrap();

        // Actor A releasing its lease drops ONLY actor A's ownership; actor B keeps the object.
        assert!(matches!(
            engine.release_artifact_lease(actor_a, "lease-a").unwrap(),
            crate::journal::DeleteLeaseOutcome::Deleted { .. }
        ));
        assert!(objects.stat(actor_a, &digest).unwrap().is_none());
        assert!(
            objects.stat(actor_b, &digest).unwrap().is_some(),
            "releasing actor A's lease must never remove actor B's object ownership"
        );
        assert!(
            engine.active_scope().unwrap().has_sealed(&hex),
            "backing sealed blob must stay alive while actor B holds a lease"
        );

        // Once actor B also releases, the sealed blob is unlinked.
        assert!(matches!(
            engine.release_artifact_lease(actor_b, "lease-b").unwrap(),
            crate::journal::DeleteLeaseOutcome::Deleted { .. }
        ));
        assert!(objects.stat(actor_b, &digest).unwrap().is_none());
        assert!(!engine.active_scope().unwrap().has_sealed(&hex));
        });
    }

    #[test]
    fn sealed_vault_background_queries_aggregate_unlocked_scopes_without_ambient_scope() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let store_dir = dir.path().join("store");
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::create_dir_all(&store_dir).unwrap();
        let store = crate::storage::open(&store_dir).unwrap();
        let engine = Engine::open_with_options(
            &engine_dir,
            store,
            false,
            api::config::EncryptObjects::Ephemeral,
            false,
            crate::sealed_vault::no_swap,
        )
        .unwrap();

        // Clean boot with zero unlocked scopes: background queries must succeed cleanly.
        assert_eq!(engine.jobs(1234).unwrap(), (false, 1234));
        assert!(engine.bound_generations().unwrap().is_empty());
        assert!(engine.active(16).unwrap().is_empty());
        assert!(engine.gpu_births_after(0, 16).unwrap().is_empty());

        // Unlock two independent scopes and bind an installation generation in each.
        let vault = engine.sealed_vault().unwrap();
        vault.unlock_scope("project:bg-a", [0x11; 32], "actor-a").unwrap();
        vault.unlock_scope("project:bg-b", [0x22; 32], "actor-b").unwrap();

        crate::sealed_vault::within_scope("project:bg-a".into(), || {
            engine
                .bind_installation(crate::journal::Installation {
                    actor: "actor-a".into(),
                    alias: "pkg-a".into(),
                    package: "org/a".into(),
                    release: "1.0.0".into(),
                    generation: "gen-alpha".into(),
                    interface: b"{}".to_vec(),
                    hub: String::new(),
                    manifest: String::new(),
                })
                .unwrap();
        });
        crate::sealed_vault::within_scope("project:bg-b".into(), || {
            engine
                .bind_installation(crate::journal::Installation {
                    actor: "actor-b".into(),
                    alias: "pkg-b".into(),
                    package: "org/b".into(),
                    release: "1.0.0".into(),
                    generation: "gen-beta".into(),
                    interface: b"{}".to_vec(),
                    hub: String::new(),
                    manifest: String::new(),
                })
                .unwrap();
        });

        let bound = engine.bound_generations().unwrap();
        assert!(bound.contains("gen-alpha"));
        assert!(bound.contains("gen-beta"));
        assert_eq!(engine.jobs(500).unwrap(), (false, 500));
        assert!(engine.active(16).unwrap().is_empty());

        // Accept and finish a real non-background job inside an unlocked vault scope, and verify
        // background `engine.jobs(...)` (with no ambient scope) reports both `working` and
        // `ended_ms` accurately (cl-1423).
        let exec_id = crate::sealed_vault::within_scope("project:bg-a".into(), || {
            let accepting = crate::journal::Accepting {
                id: "req-bg-job-1",
                digest: "sha256:bg-job-1",
                invocation: Invocation {
                    package: "org/a".into(),
                    entrypoint: "generate".into(),
                    ..Invocation::default()
                },
                objects: &[],
                spec: b"{}",
            };
            let (record, created) = engine
                .accept_runs("actor-a", vec![accepting], false)
                .unwrap()
                .into_iter()
                .next()
                .unwrap()
                .unwrap();
            assert!(created);
            record.id
        });
        assert_eq!(engine.jobs(0).unwrap(), (true, 0));

        crate::sealed_vault::within_scope("project:bg-a".into(), || {
            engine.fail_unstarted(&exec_id, "done", "done").unwrap();
        });
        let (working, ended_ms) = engine.jobs(0).unwrap();
        assert!(!working);
        assert!(ended_ms > 0, "terminal sealed-vault job must advance ended_ms");
        assert_eq!(engine.jobs(ended_ms).unwrap(), (false, ended_ms));
    }

    #[test]
    fn a_project_whose_runs_have_ended_is_locked() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open_with_zero_trace(&dir.path().join("exec"), store, true, false).unwrap();
        let vault = engine.sealed_vault().unwrap().clone();
        let scope = "project:alpha";
        let begin = |name: &str| {
            let accepting = crate::journal::Accepting { id: name, digest: name, invocation: Invocation::default(), objects: &[], spec: b"{}" };
            let id = engine.accept_runs("actor", vec![accepting], false).unwrap().remove(0).unwrap().0.id;
            let invocation = Invocation { package: "maker".into(), ..Default::default() };
            engine.bind_prepared(&id, invocation, "bound", CallMemo::default(), None).map(drop).unwrap();
            assert!(engine.claim_for_test(&id).unwrap());
            engine.with_journal_coalesced(|j| j.register_process(&id, Birth::of(std::process::id()).unwrap())).map(drop).unwrap();
            assert!(engine.authorize_managed(&id, None).unwrap());
            id
        };
        for told in [false, true] {
            vault.unlock_scope(scope, [0x77; 32], "actor").unwrap();
            let name = format!("run-{told}");
            let made = format!("the film of {name}").into_bytes();
            let object = tensorfs::format::ObjectRef { sha256: tensorfs::sha256::hex_digest(&made), length: made.len() as u64 };
            let traceback = format!("Traceback\n  why {name} failed");
            let (id, failed) = crate::sealed_vault::within_scope(scope.into(), || {
                let id = begin(&name);
                let spool = engine.staging(&id).unwrap();
                fs::write(spool.join("film.mp4"), &made).unwrap();
                crate::products::retain(&engine, "actor", &id, &name, &mut &made[..], &object).map(drop).unwrap();
                engine.append_product(&id, |_| Ok(Some(b"product".to_vec()))).map(drop).unwrap();
                assert!(!vault.lock_scope(scope).unwrap(), "a run goes");
                let result = engine.custody(&id, &spool, json!({ "said": "done" }), vec!["film.mp4".into()]).unwrap();
                engine.finish(&id, Outcome::Completed(result)).map(drop).unwrap();
                if told {
                    engine.commit_public_terminal(&id, b"events".to_vec()).map(drop).unwrap();
                }
                let failed = begin(&format!("{name}-failed"));
                engine.record_triage(&failed, &crate::triage::Facts {
                    request_id: "failed", attempt: 1, terminal: "failed", origin: "runtime", code: "broke", message: "it broke",
                    traceback: &traceback, executor_pid: 1, stderr_tail: "", fault: "",
                });
                engine.finish(&failed, Outcome::Failed(crate::journal::Failure::custody("it broke"))).map(drop).unwrap();
                assert_eq!(engine.failure_detail(&failed).unwrap().as_deref(), Some(traceback.as_str()));
                (id, failed)
            });

            assert!(vault.lock_scope(scope).unwrap() && !vault.run_root(scope).unwrap().exists());
            assert!(crate::sealed_vault::within_scope(scope.into(), || engine.get(&id)).is_err(), "locked");
            vault.unlock_scope(scope, [0x77; 32], "another key").unwrap();

            crate::sealed_vault::within_scope(scope.into(), || {
                engine.reconcile().unwrap();
                crate::objects::Objects::new(engine.clone()).sweep().unwrap();
                assert_eq!(engine.get(&id).unwrap().state, State::Completed);
                assert_eq!(engine.history(&id, 0).unwrap()[0].len(), 1);
                let read = |mut part: crate::ephemeral::Part| { let mut kept = vec![]; part.read_to_end(&mut kept).unwrap(); kept };
                assert_eq!(read(engine.open_run_part(Some(&id), &object).unwrap()), made, "its output");
                if !told {
                    assert_eq!(read(engine.open_result(&id, 0).unwrap()), made, "its result file");
                }
                assert_eq!(engine.failure_detail(&failed).unwrap().as_deref(), Some(traceback.as_str()));
            });
        }
    }

    /// On a machine that keeps its stores, the run that goes is finished once its person has left, the next in line doesn't begin, and it's
    /// there again when they're back.
    #[test]
    fn what_is_in_line_waits_for_its_person() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open_with_zero_trace(&dir.path().join("exec"), store, true, false).unwrap();
        let vault = engine.sealed_vault().unwrap().clone();
        vault.keep();
        let scope = "project:alpha";
        let connected = vault.connect("actor");
        vault.unlock_scope(scope, [0x77; 32], "actor").unwrap();
        let within = |f: &dyn Fn() -> bool| crate::sealed_vault::within_scope(scope.into(), f);
        fn made() -> ResultRecord {
            ResultRecord { value: json!({}), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] }
        }
        let accept = |name: &str| {
            crate::sealed_vault::within_scope(scope.into(), || {
                let accepting = crate::journal::Accepting { id: name, digest: name, invocation: Invocation::default(), objects: &[], spec: b"{}" };
                let id = engine.accept_runs("actor", vec![accepting], false).unwrap().remove(0).unwrap().0.id;
                let invocation = Invocation { package: "maker".into(), ..Default::default() };
                engine.bind_prepared(&id, invocation, "bound", CallMemo::default(), None).map(drop).unwrap();
                id
            })
        };
        let begins = |id: &str| engine.dispatch_managed(id, 0, |_, _| Ok(()), |engine, id, _| engine.finish(&id, Outcome::Completed(made())).map(drop)).unwrap();
        let (going, waiting) = (accept("going"), accept("waiting"));
        assert!(within(&|| engine.claim_for_test(&going).unwrap()));

        drop(connected);
        assert!(!vault.lock_if_unused(scope).unwrap(), "a run goes");
        assert!(!within(&|| begins(&waiting)), "nobody is there");
        assert!(within(&|| engine.finish(&going, Outcome::Completed(made())).is_ok()));
        assert!(vault.lock_if_unused(scope).unwrap());

        let _connected = vault.connect("actor");
        vault.unlock_scope(scope, [0x77; 32], "actor").unwrap();
        assert!(within(&|| engine.reconcile().is_ok() && engine.get(&waiting).unwrap().state == State::Queued));
        assert!(within(&|| engine.get(&going).unwrap().state == State::Completed));
        assert!(within(&|| begins(&waiting)));
    }

    #[test]
    fn no_project_is_locked_while_a_run_is_going() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let store_dir = dir.path().join("store");
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::create_dir_all(&store_dir).unwrap();
        let store = crate::storage::open(&store_dir).unwrap();
        let engine = Engine::open_with_options(
            &engine_dir,
            store,
            false,
            api::config::EncryptObjects::Ephemeral,
            false,
            crate::sealed_vault::no_swap,
        )
        .unwrap();

        let scope = "project:rif-lock-race";
        let vault = engine.sealed_vault().unwrap();
        vault.unlock_scope(scope, [0x33; 32], "actor-a").unwrap();

        let (exec_id, root_seq) = crate::sealed_vault::within_scope(scope.into(), || {
            let accepting = crate::journal::Accepting {
                id: "req-rif-1",
                digest: "sha256:rif-1",
                invocation: Invocation {
                    package: "org/a".into(),
                    entrypoint: "generate".into(),
                    ..Invocation::default()
                },
                objects: &[],
                spec: b"{}",
            };
            let (record, _) = engine
                .accept_runs("actor-a", vec![accepting], false)
                .unwrap()
                .into_iter()
                .next()
                .unwrap()
                .unwrap();
            let seq = record.root_seq();
            engine.fail_unstarted(&record.id, "done", "done").unwrap();
            (record.id, seq)
        });

        let run_key = RunKey::new(Some(scope.into()), &exec_id);
        let root_key = RootKey::new(Some(scope.into()), root_seq);
        engine.owned.lock().insert(run_key.clone());
        assert!(engine.root_in_flight(&root_key));

        assert!(!vault.lock_scope(scope).unwrap(), "its thread still puts away what it used");
        assert!(engine.root_in_flight(&root_key));

        engine.owned.lock().remove(&run_key);
        assert!(!engine.root_in_flight(&root_key));
        assert!(vault.lock_if_unused(scope).unwrap());
    }

    #[test]
    fn ephemeral_encrypt_custody_skips_plaintext_result_dir_sync() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open_with_options(
            &dir.path().join("exec"),
            store,
            false,
            api::config::EncryptObjects::Ephemeral,
            false,
            crate::sealed_vault::no_swap,
        )
        .unwrap();
        let scope = "project:ephemeral-custody";
        engine.sealed_vault().unwrap().unlock_scope(scope, [0x77; 32], "actor-a").unwrap();
        crate::sealed_vault::within_scope(scope.into(), || {
            let accepting = crate::journal::Accepting {
                id: "req-eph-1",
                digest: "sha256:eph-1",
                invocation: Invocation { package: "org/a".into(), entrypoint: "generate".into(), ..Invocation::default() },
                objects: &[],
                spec: b"{}",
            };
            let (rec, _) = engine.accept_runs("actor-a", vec![accepting], false).unwrap().into_iter().next().unwrap().unwrap();
            let spool = engine.staging(&rec.id).unwrap();
            fs::write(spool.join("out.bin"), b"sealed-artifact").unwrap();
            let res = engine
                .custody(&rec.id, &spool, serde_json::json!({"ok": true}), vec!["out.bin".into()])
                .expect("EncryptObjects::Ephemeral custody with zero_trace=false must not ENOENT syncing skipped plaintext results dir");
            assert_eq!(res.artifacts.len(), 1);
            assert!(!engine.custody_root(&rec.id).unwrap().join("results").join(&rec.id).exists());
        });
    }

    /// cl-1612: on a rental each project counts its runs from 1.
    #[test]
    fn two_projects_runs_of_one_number_keep_their_own_files() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open_with_zero_trace(&dir.path().join("exec"), store, true, false).unwrap();
        let projects = ["project:alpha", "project:beta"];
        let start = |scope: &str, request: &str| {
            crate::sealed_vault::within_scope(scope.into(), || {
                let invocation = Invocation { package: "org/a".into(), entrypoint: "generate".into(), ..Invocation::default() };
                let accepting = crate::journal::Accepting { id: request, digest: request, invocation, objects: &[], spec: b"{}" };
                let (run, _) = engine.accept_runs("actor-a", vec![accepting], false).unwrap().into_iter().next().unwrap().unwrap();
                let spool = Spool(engine.staging(&run.id).unwrap());
                fs::write(spool.0.join("image.png"), scope).unwrap();
                (run.id, spool)
            })
        };
        let runs = projects.map(|scope| {
            engine.sealed_vault().unwrap().unlock_scope(scope, [0x77; 32], "actor-a").unwrap();
            // Made by the unlock alone: a run makes its folders only below one that is there.
            assert!(crate::sealed_vault::within_scope(scope.into(), || engine.run_root()).unwrap().is_dir());
            start(scope, "first")
        });
        assert_eq!(runs[0].0, runs[1].0);
        let results = [0, 1].map(|at| {
            let (id, spool) = &runs[at];
            crate::sealed_vault::within_scope(projects[at].into(), || engine.custody(id, &spool.0, serde_json::json!({}), vec!["image.png".into()])).unwrap().artifacts[0].sha256.clone()
        });

        // The end of one, and a sweep: a run that the other project doesn't have, and a folder whose run is gone.
        let [(_, alpha), (_, beta)] = runs;
        drop(beta);
        let (_, second) = start("project:alpha", "second");
        let left = crate::sealed_vault::within_scope("project:beta".into(), || engine.run_root()).unwrap().join("staging/2");
        fs::create_dir_all(&left).unwrap();
        let theirs = second.0.parent().unwrap();
        assert_eq!((left.file_name(), left.parent() == theirs.parent()), (theirs.file_name(), false));
        let catalog = crate::catalog::Catalog::new(&dir.path().join("generations")).unwrap();
        let disk = || Ok(crate::reclaim::Disk { capacity: 100 << 30, available: 50 << 30, inodes: 0, available_inodes: 0 });
        crate::reclaim::sweep(&crate::reclaim::Caches { engine: &engine, catalog: &catalog, bound: &HashSet::new(), kernels: None, memo: None, disk: &disk }).unwrap();
        let own = projects.map(|scope| tensorfs::sha256::hex_digest(scope.as_bytes()));
        assert_eq!((results, alpha.0.exists(), second.0.exists(), left.exists()), (own, true, true, false));
    }

    /// cl-1585: beside each other, each scope with a run "1".
    #[cfg(target_os = "linux")]
    #[test]
    fn an_encrypted_projects_working_files_are_in_memory_only() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Engine::open_with_zero_trace(&dir.path().join("exec"), crate::storage::open(&dir.path().join("store")).unwrap(), true, false).unwrap();
        let engine = open();
        let marker = b"PROJECT-ALPHA-CANARY".as_slice();
        let folders = ["project:alpha", "project:beta", "scratch:0123456789abcdef0123456789abcdef"].map(|scope| {
            engine.sealed_vault().unwrap().unlock_scope(scope, [0x77; 32], "actor-a").unwrap();
            crate::sealed_vault::within_scope(scope.into(), || {
                let invocation = Invocation { package: "org/a".into(), entrypoint: "generate".into(), ..Invocation::default() };
                let accepting = crate::journal::Accepting { id: "req-1", digest: "sha256:1", invocation, objects: &[], spec: b"{}" };
                let (run, _) = engine.accept_runs("actor-a", vec![accepting], false).unwrap().into_iter().next().unwrap().unwrap();
                let (spool, scratch) = (engine.staging(&run.id).unwrap(), engine.scratch(&run.id).unwrap());
                let sent_model = crate::private_io::check_model_source("object://sha256:ab/face.safetensors");
                assert_eq!(sent_model.is_err(), scope.starts_with("project:"));
                fs::create_dir(&scratch).unwrap();
                if engine.files_in_memory() {
                    for file in [spool.join("out.bin"), scratch.join("frames.rgb"), engine.memory_root().unwrap().join("executors/stderr.log")] { fs::write(file, marker).unwrap() }
                    engine.custody(&run.id, &spool, serde_json::json!({}), vec!["out.bin".into()]).unwrap();
                }
                (spool, scratch)
            })
        });
        let on_disk = |path: &PathBuf| path.starts_with(dir.path());
        assert_eq!(folders.each_ref().map(|(spool, scratch)| (on_disk(spool), on_disk(scratch))), [(false, false), (false, false), (true, true)]);
        assert_ne!(folders[0].0, folders[1].0);
        assert_eq!(scan_dir_for_canaries(dir.path(), &[marker]).0, Vec::<PathBuf>::new());

        // A package that came with the project's run.
        let catalog = crate::catalog::Catalog::new(&dir.path().join("generations")).unwrap().with_private(engine.memory_root().map(|root| root.join("generations")));
        let (own, identity) = (crate::sealed_vault::within_scope("project:alpha".into(), || engine.packages_root(catalog.root(), "local/own")).unwrap(), "0".repeat(32));
        assert!(!on_disk(&own));
        fs::create_dir_all(own.join(&identity)).unwrap();
        assert_eq!(catalog.directory(&identity).unwrap(), own.join(&identity));

        // A lock takes what is left of the project's own files, not what all share.
        crate::sealed_vault::within_scope("project:alpha".into(), || engine.cancel("1", "actor-a").map(|_| engine.end_observation("1"))).unwrap();
        for folder in [&folders[0].0, &folders[0].1] { fs::create_dir_all(folder).unwrap() }
        assert!(engine.sealed_vault().unwrap().lock_scope("project:alpha").unwrap());
        assert_eq!(folders.each_ref().map(|(spool, scratch)| (spool.exists(), scratch.exists())), [(false, false), (true, true), (true, true)]);
        assert!(own.join(&identity).exists());

        // Killed: what it left goes as the next one starts.
        std::mem::forget(engine);
        let next = open();
        assert!(!folders[1].0.exists() && !own.exists());
        let root = next.memory_root().unwrap().to_path_buf();
        next.wipe_ephemeral();
        assert!(!root.exists());
    }

    #[test]
    fn own_birth_skips_watch_and_end_orphan_and_settles_when_unowned() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = Engine::open(&dir.path().join("exec"), store).unwrap();
        let own = Birth::own().unwrap();

        // 1. `watch_process(Birth::own())` and `end_orphan(Birth::own())` must be safe no-ops:
        //    never kill this process and never spawn/insert a leaked exit-watcher entry.
        engine.watch_process(own.clone()).unwrap();
        assert!(
            engine.watched.lock().unwrap().is_empty(),
            "watch_process(Birth::own()) must not register a permanent self-watcher thread"
        );
        engine.end_orphan(own.clone()).unwrap();
        assert!(
            engine.watched.lock().unwrap().is_empty(),
            "end_orphan(Birth::own()) must not kill self or watch self"
        );

        // 2. An owned `State::Running` record with `process = Some(Birth::own())` stays untouched
        //    during `reconcile()`, while an unowned one (e.g. after an in-process Engine reboot
        //    in the same host process) settles cleanly as `State::Failed` rather than hanging
        //    forever on `Birth::own().ended() == false`.
        let exec_dir = dir.path().join("exec");
        let accepting = crate::journal::Accepting {
            id: "req-own-orphan-1",
            digest: "sha256:own-orphan-1",
            invocation: Invocation {
                package: "acme/inproc".into(),
                entrypoint: "run".into(),
                ..Invocation::default()
            },
            objects: &[],
            spec: b"{}",
        };
        let (rec, _) = engine
            .accept_runs("actor-a", vec![accepting], false)
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
            .unwrap();
        engine
            .with_journal(|j| {
                assert!(j.claim(&rec.id, 0)?);
                j.register_process(&rec.id, own.clone())?;
                j.running(&rec.id, None)?;
                Ok(())
            })
            .unwrap();
        assert_eq!(engine.get(&rec.id).unwrap().state, State::Running);

        // Owned by this Engine incarnation -> reconcile leaves it Running.
        engine.reconcile().unwrap();
        assert_eq!(engine.get(&rec.id).unwrap().state, State::Running);

        // Drop and reopen Engine in the same process (simulating InProcessHost reboot):
        // the run is now unowned with `process == Some(Birth::own())`, and reconcile must settle it.
        drop(engine);
        let store2 = crate::storage::open(&dir.path().join("store")).unwrap();
        let rebooted = Engine::open(&exec_dir, store2).unwrap();
        rebooted.reconcile().unwrap();
        let settled = rebooted.get(&rec.id).unwrap();
        assert_eq!(
            settled.state,
            State::Failed,
            "unowned Birth::own() orphan must settle cleanly on same-process Engine reboot"
        );
    }

    /// cl-1585: only a run's own folders are removed, and an engine opens with such a project as with any.
    #[cfg(unix)]
    #[test]
    fn nothing_a_link_in_a_project_names_is_removed() {
        for (link, comes_with_it) in ["", "/staging", "/scratch", "/results", "/stage-memo"]
            .into_iter()
            .flat_map(|link| [(format!(".vault-machine{link}"), true), (format!(".vault-machine{link}"), false)])
        {
            let dir = tempfile::tempdir().unwrap();
            let base = platform::durable::canonical(dir.path()).unwrap();
            let (view, other) = (base.join("view"), base.join("other"));
            fs::create_dir(&view).unwrap();
            let kept = ["1", "Documents", "staging/1", "staging/Documents", "scratch/1", "results/1"].map(|folder| other.join(folder));
            let links = || {
                let at = view.join(&link);
                fs::create_dir_all(at.parent().unwrap()).unwrap();
                if fs::rename(&at, &other).is_err() {
                    fs::create_dir(&other).unwrap();
                }
                kept.iter().for_each(|folder| {
                    fs::create_dir_all(folder).unwrap();
                    fs::write(folder.join("letter"), "a letter").unwrap();
                });
                std::os::unix::fs::symlink(&other, at).unwrap();
            };
            let open = || Engine::open(&base.join("engine"), crate::storage::open(&base.join("store")).unwrap()).unwrap();
            let id = crate::uuid::simple().to_string();
            if comes_with_it {
                links();
            }
            let project = project_open(&id, &view, 1);
            let engine = open();
            let free = goes_in_none(&engine, "in none");
            let left = engine.staging(&free).unwrap();
            let refused = |engine: &Engine, storage| match engine.accept_runs("actor", vec![accepted_in("refused", storage)], true) {
                Ok(mut runs) => runs.remove(0).err(),
                Err(error) => Some(error),
            };
            if comes_with_it {
                let error = refused(&engine, &project).expect("no run in it starts");
                assert!(error.to_string().contains("link"), "{error}");
            } else {
                let run = goes_in(&engine, "in it", &project);
                fs::create_dir_all(engine.scratch(&run).unwrap()).unwrap();
                engine.staging(&run).unwrap();
            }
            drop(engine);

            if !comes_with_it {
                links();
            }
            let project = project_open(&id, &view, 2);
            let engine = open();
            // The project's own run isn't settled then, and it says why.
            assert_eq!(engine.reconcile().is_err(), !comes_with_it, "{link}");
            assert!(!left.exists() && engine.get(&free).unwrap().state.terminal(), "{link}");
            assert!(refused(&engine, &project).is_some(), "{link}");
            crate::private_io::within(Some(project), || drop(engine.purge_run_artifacts(Some("actor"), "in it", false)));
            assert_eq!(kept.iter().filter(|folder| !folder.join("letter").exists()).collect::<Vec<_>>(), Vec::<&PathBuf>::new(), "{link}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_projects_store_opens_only_without_links() {
        let dir = tempfile::tempdir().unwrap();
        let base = platform::durable::canonical(dir.path()).unwrap();
        let (view, other) = (base.join("view"), base.join("other"));
        let objects = view.join(".vault-machine/objects");
        [&objects, &other].into_iter().for_each(|folder| fs::create_dir_all(folder).unwrap());
        fs::write(other.join("letter.tmp"), "a letter").unwrap();
        std::os::unix::fs::symlink(&other, objects.join("tmp")).unwrap();
        let project = project_open(&crate::uuid::simple().to_string(), &view, 1);
        assert!(crate::private_io::store(&project).err().unwrap().to_string().contains("link"));
        assert!(other.join("letter.tmp").exists());
        fs::remove_file(objects.join("tmp")).unwrap();
        crate::private_io::store(&project).unwrap();
    }

    /// cl-1585: an engine that stops in the middle of a run and its call, in a project and in none.
    #[test]
    fn the_next_engine_drops_what_a_stopped_ones_runs_left_and_a_purge_what_is_left_of_a_run() {
        let dir = tempfile::tempdir().unwrap();
        let base = platform::durable::canonical(dir.path()).unwrap();
        let view = base.join("view");
        fs::create_dir(&view).unwrap();
        let open = || Engine::open(&base.join("engine"), crate::storage::open(&base.join("store")).unwrap()).unwrap();
        let project = project_open(&crate::uuid::simple().to_string(), &view, 1);
        let writes = |engine: &Engine, id: &str| {
            let (staging, scratch) = (engine.staging(id).unwrap(), engine.scratch(id).unwrap());
            fs::create_dir_all(&scratch).unwrap();
            [staging, scratch].map(|folder| { fs::write(folder.join("frames.rgb"), "a frame").unwrap(); folder })
        };
        let goes = |engine: &Engine, name: &str, storage: Option<&api::machine::LocalPrivateStorage>| {
            let mut run = accepted_in(name, &project);
            run.invocation.local_private = storage.cloned();
            let id = engine.accept_runs("actor", vec![run], true).unwrap().remove(0).unwrap().0.id;
            engine
                .with_journal(|j| {
                    assert!(j.claim(&id, 0)?);
                    j.register_process(&id, Birth::own()?)?;
                    j.running(&id, None).map(drop)
                })
                .unwrap();
            id
        };

        let engine = open();
        let mut left = vec![];
        for storage in [None, Some(&project)] {
            let run = goes(&engine, if storage.is_some() { "in it" } else { "in none" }, storage);
            let root = engine.get(&run).unwrap();
            let invocation = Invocation { parent: run.clone(), root: run.clone(), local_private: storage.cloned(), ..Default::default() };
            let call = engine.accept_child("actor", "call", "sha256:c", invocation, &root, None).unwrap().0.id;
            left.extend([&run, &call].into_iter().flat_map(|id| writes(&engine, id)));
        }
        assert_eq!(left.iter().filter(|folder| folder.starts_with(&view)).count(), 4);
        drop(engine);

        let engine = open();
        let going = goes(&engine, "going", Some(&project));
        let kept = writes(&engine, &going);
        engine.reconcile().unwrap();
        assert_eq!(left.iter().filter(|folder| folder.exists()).collect::<Vec<_>>(), Vec::<&PathBuf>::new());
        assert!(kept.iter().all(|folder| folder.exists()), "a run still going keeps its own");

        ends(&engine, &going);
        crate::private_io::within(Some(project.clone()), || assert!(engine.purge_run_artifacts(Some("actor"), "going", false).unwrap()));
        assert!(!kept.iter().any(|folder| folder.exists()));
    }

    /// cl-1596: a machine that stops while a killed worker still exits ends its run at the next start, as it ended.
    #[cfg(unix)]
    #[test]
    fn how_a_run_ended_outlives_a_stop_before_its_worker_has_gone() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Engine::open(&dir.path().join("exec"), crate::storage::open(&dir.path().join("store")).unwrap()).unwrap();
        let mut worker = std::process::Command::new("sleep").arg("600").spawn().unwrap();
        let birth = Birth::of(worker.id()).unwrap();
        let engine = open();
        let accepting = crate::journal::Accepting { id: "faulted", digest: "sha256:faulted", invocation: Invocation::default(), objects: &[], spec: b"{}" };
        let run = engine.accept_runs("u", vec![accepting], false).unwrap().remove(0).unwrap().0.id;
        engine
            .with_journal(|j| {
                assert!(j.claim(&run, 0)?);
                j.register_process(&run, birth.clone())?;
                j.running(&run, None).map(drop)
            })
            .unwrap();
        let broke = crate::journal::Failure::abandoned("the attention kernel broke the GPU");
        engine.defer_completion(&run, Outcome::Failed(broke), vec![birth.clone()]).unwrap();
        engine.write_last();
        assert_eq!(engine.get(&run).unwrap().state, State::Running);
        drop(engine);

        // As `Service::open` does.
        let engine = open();
        engine.reconcile().unwrap();
        assert_eq!(engine.get(&run).unwrap().state, State::Running);
        engine.end_orphan(birth).unwrap();
        worker.wait().unwrap();
        engine.reconcile_if_needed().unwrap();
        let ended = engine.get(&run).unwrap();
        assert_eq!(ended.state, State::Failed);
        assert!(ended.failure.unwrap().contains("the attention kernel broke the GPU"));
    }
    /// cr-571: a step waits for what isn't on the disk yet, whoever wrote it, and for nothing else.
    #[test]
    fn a_step_that_wrote_nothing_waits_only_for_what_isnt_on_disk() {
        let (_dir, engine, ..) = a_project_to_move();
        let durable = engine.with_journal(|j| Ok(j.committed().0)).unwrap();
        durable.set_wal(true);
        let flushes = |step: &dyn Fn()| {
            let before = durable.sync_count();
            step();
            durable.sync_count() - before
        };
        let reads = || engine.with_journal(|j| j.catalog()).map(drop).unwrap();
        reads();
        assert_eq!(flushes(&reads), 0);
        assert_eq!(flushes(&|| engine.with_journal(|j| j.move_catalog()).unwrap()), 1);
        assert_eq!(flushes(&|| engine.with_journal_coalesced(|j| j.move_catalog()).unwrap()), 0);
        assert_eq!((flushes(&reads), flushes(&reads)), (1, 0), "what nobody waited for");
        let fails = || assert!(engine.with_journal(|j| j.move_catalog().and_then(|()| Err::<(), _>(io::Error::other("later")))).is_err());
        assert_eq!((flushes(&fails), flushes(&reads), flushes(&reads)), (0, 1, 0), "what a failed step wrote");
    }

    /// cr-571: the power goes after any step of a run, and each database keeps at least what it had flushed, whatever the other kept.
    /// A run that started never starts again, one that ended has its file, and no row names what isn't there.
    #[test]
    fn a_power_loss_after_any_step_starts_no_run_twice_and_loses_no_result() {
        const STEPS: [&str; 9] = ["accepted", "prepared", "claimed", "registered", "started", "stored", "listed", "ended", "told"];
        let object = |bytes: &[u8]| tensorfs::format::ObjectRef { sha256: tensorfs::sha256::hex(&tensorfs::sha256::digest(bytes)), length: bytes.len() as u64 };
        let (input, made) = (b"what the run reads".as_slice(), b"what the run makes".as_slice());
        let cuts = [(true, false), (false, true), (true, true)];
        for (last, (journal_cut, project_cut)) in (1..=STEPS.len()).flat_map(|last| cuts.map(|cut| (last, cut))) {
            let (_dir, engine, project, view, _) = a_project_to_move();
            let base = view.parent().unwrap().to_owned();
            let scope = project_open(&project, &view, 1);
            let records = crate::private_io::records(&scope).unwrap();
            let durable = engine.with_journal(|j| Ok(j.committed().0)).unwrap();
            // As on a disk that outlives its machine, wherever the test's folder is.
            durable.set_wal(true);
            records.durable().set_wal(true);

            let mut id = String::new();
            let digest = format!("sha256:{}", object(input).sha256);
            for step in 1..=last {
                match step {
                    1 => {
                        let objects = crate::objects::Objects::new(engine.clone());
                        // As `Runs::accept_carrying` does.
                        crate::private_io::within(Some(scope.clone()), || crate::project_objects::unwaited(|| objects.carried("actor", &digest, input))).unwrap();
                        let named = [object(input)];
                        let run = crate::journal::Accepting { objects: &named, ..accepted_in("run", &scope) };
                        id = engine.accept_runs("actor", vec![run], true).unwrap().remove(0).unwrap().0.id;
                    }
                    2 => {
                        let invocation = Invocation { package: "maker".into(), local_private: Some(scope.clone()), ..Default::default() };
                        engine.bind_prepared(&id, invocation, "bound", CallMemo::default(), None).map(drop).unwrap();
                    }
                    3 => assert!(engine.claim_for_test(&id).unwrap()),
                    4 => engine.with_journal_coalesced(|j| j.register_process(&id, Birth::of(std::process::id()).unwrap())).map(drop).unwrap(),
                    5 => assert!(engine.authorize_managed(&id, None).unwrap()),
                    6 => crate::products::retain(&engine, "actor", &id, "owner", &mut &made[..], &object(made)).map(drop).unwrap(),
                    7 => engine.append_product(&id, |_| Ok(Some(b"product".to_vec()))).map(drop).unwrap(),
                    8 => {
                        let result = ResultRecord { value: json!({ "said": "done" }), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] };
                        engine.finish(&id, Outcome::Completed(result)).map(drop).unwrap();
                    }
                    _ => engine.commit_public_terminal(&id, b"events".to_vec()).map(drop).unwrap(),
                }
            }

            let left = |database: PathBuf, flushed: u64, cut: bool| {
                let log = PathBuf::from(format!("{}-wal", database.display()));
                let mut written = fs::read(&log).unwrap();
                if cut {
                    // A log shorter than its last flush was emptied into its database since: nothing in it is sure.
                    let sure = if written.len() as u64 >= flushed { flushed } else { 0 };
                    written.truncate(sure as usize);
                }
                [(fs::read(&database).unwrap(), database), (written, log)]
            };
            let area = view.join(crate::private_io::AREA);
            let files = [
                left(engine.root.join("executions.sqlite3"), durable.flushed_bytes(), journal_cut),
                left(area.join("objects.sqlite3"), records.durable().flushed_bytes(), project_cut),
            ];
            drop((engine, records));
            crate::private_io::close(&scope, "actor").unwrap();
            for (bytes, file) in files.into_iter().flatten() {
                let _ = fs::remove_file(format!("{}-shm", file.display()));
                fs::write(file, bytes).unwrap();
            }

            let at = format!("{} and the power went (journal cut: {journal_cut}, project cut: {project_cut})", STEPS[last - 1]);
            project_open(&project, &view, 1);
            let engine = Engine::open(&base.join("engine"), crate::storage::open(&base.join("store")).unwrap()).unwrap();
            engine.reconcile().unwrap();
            let objects = crate::objects::Objects::new(engine.clone());
            let swept = crate::private_io::within(Some(scope.clone()), || objects.sweep());
            assert!(swept.is_ok(), "{at}: {swept:?}");
            let run = engine.get(&id).unwrap_or_else(|error| panic!("{at}: {error}"));
            assert_eq!(run.state.terminal(), last >= 5, "{at}: {:?}, {:?}", run.state, run.failure);
            let read = crate::private_io::within(Some(scope.clone()), || objects.read("actor", &digest)).unwrap();
            assert_eq!(read.as_deref(), Some(input), "{at}: its input");
            if run.state == State::Queued {
                let again = engine.interrupted_for(Some(&project)).unwrap().iter().any(|(run, _, spec)| *run == id && spec == b"{}");
                let bound = run.invocation.package == "maker" && run.submission.unwrap().preparation_id == "bound";
                assert!(again != bound, "{at}: it is prepared again ({again}), or bound as it was ({bound})");
            }
            if last >= 8 {
                assert_eq!(run.state, State::Completed, "{at}: {:?}", run.failure);
                assert_eq!(run.result.unwrap().value, json!({ "said": "done" }), "{at}");
                assert_eq!(engine.history(&id, 0).unwrap()[0].len(), 1, "{at}");
                let mut kept = vec![];
                engine.open_run_part(Some(&id), &object(made)).unwrap().read_to_end(&mut kept).unwrap();
                assert_eq!(kept, made, "{at}");
            }
            if last == 9 {
                assert_eq!(engine.public_terminal(&id).unwrap().as_deref(), Some(b"events".as_slice()), "{at}");
            }
            drop((engine, objects));
            crate::private_io::close(&scope, "actor").unwrap();
        }
    }
}
