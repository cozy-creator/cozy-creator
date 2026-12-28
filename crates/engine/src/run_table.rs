//! Greenfield in-memory `RunTable` and dedicated async background SQLite writer (`cl-1495`).
//!
//! Live executions, ephemeral child calls (`!invocation.parent.is_empty()`), a list's items (`ahead`), in-flight progress,
//! parent→child cancellation links, and direct `oneshot` completion waiters live strictly in memory
//! inside [`RunTable`]. A top-level run's log lines, calls and measurements are written a moment later
//! ([`Records`]), and before its end is.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
};

use crate::{
    journal::{
        Execution, Invocation, Journal, PACKAGE_LOG_BYTES, PACKAGE_LOG_LINES, Preparation,
        ProgressSnapshot, ResultRecord, State, StoredProduct, SubmissionContext,
    },
    sealed_vault::RunKey,
};

/// Starting numeric ID for ephemeral in-memory child executions so `id.parse::<u64>()` succeeds
/// and never collides with SQLite `last_insert_rowid()`.
pub(crate) const FIRST_EPHEMERAL_CHILD_ID: u64 = 1_000_000_000_000;

/// Shared SQLite / sealed-vault journal handles owned by both `Engine` and its [`ProjectThreads`]
/// without creating an `Arc<Engine>` cycle.
pub(crate) struct JournalBackend {
    pub(crate) journal: Option<Mutex<Journal>>,
    /// `journal`'s own.
    pub(crate) records: Arc<Records>,
    pub(crate) reader: Option<Mutex<Journal>>,
    pub(crate) sealed_vault: Option<Arc<crate::sealed_vault::SealedVaultManager>>,
    pub(crate) zero_trace: bool,
    /// Number of synchronous SQLite write calls executed directly on caller threads.
    pub(crate) sync_writes: AtomicU64,
}

impl JournalBackend {
    pub(crate) fn with_local_journal<T>(
        &self,
        mut f: impl FnMut(&mut Journal) -> io::Result<T>,
    ) -> io::Result<T> {
        crate::private_journal::unit(false, || {
            let mut guard = self.journal.as_ref().expect("local journal").lock().unwrap();
            let out = f(&mut guard);
            self.empty_owed(&guard);
            out
        })
    }

    /// Does an emptying that the journal's WAL owes (a reader outside Engine held a retirement's pages), on the status reader's connection,
    /// which holds that reader off: not if it reads just now, then a later write does it. With the journal `held`, as in `Engine::empty_wal`.
    pub(crate) fn empty_owed(&self, held: &Journal) {
        if let (false, Some(Ok(reader))) = (self.zero_trace, self.reader.as_ref().map(Mutex::try_lock)) {
            if held.wal_retry() { reader.empty_wal(); }
        }
    }

    pub(crate) fn with_journal_normal_sync<T>(
        &self,
        f: impl FnMut(&mut Journal) -> io::Result<T>,
    ) -> io::Result<T> {
        if let Some(vault) = &self.sealed_vault {
            let scope = vault.active_unlocked()?;
            return scope.with_journal_coalesced(f);
        }
        self.with_local_journal(f)
    }

    /// What waits for the journal of `scope`, or for the machine's own. None: that scope is locked.
    fn records(&self, scope: Option<&str>) -> Option<Arc<Records>> {
        match &self.sealed_vault {
            Some(vault) => crate::sealed_vault::within_scope_opt(scope, || vault.active_unlocked()).ok().map(|scope| scope.records.clone()),
            None => Some(self.records.clone()),
        }
    }

    /// Writes what waits of `run`, as far as it can be now.
    pub(crate) fn write_records(&self, run: &RunKey) {
        // What can't be stays in line, and what is lost is said there.
        let _ = crate::sealed_vault::within_scope_opt(run.scope.as_deref(), || {
            self.with_journal_normal_sync(|journal| journal.at_once(|journal| journal.write_records(&run.id)))
        });
    }

    /// Writes what waits of every run in `of` (of all: None), as far as it can be now, or once another program is done, if it `waits`: for
    /// all together as long as for one. False: some of it still waits.
    pub(crate) fn write_records_of(&self, of: Option<Option<&str>>, waits: bool) -> bool {
        let mut all = true;
        let scopes = self.sealed_vault.as_ref().map_or_else(|| vec![None], |vault| vault.unlocked_scopes().into_iter().map(Some).collect());
        for scope in scopes {
            let runs = self.records(scope.as_deref()).map(|records| records.names(of)).unwrap_or_default();
            for run in &runs {
                let written = crate::sealed_vault::within_scope_opt(scope.as_deref(), || {
                    self.with_journal_normal_sync(|journal| match waits && all {
                        true => journal.write_records(run),
                        false => journal.at_once(|journal| journal.write_records(run)),
                    })
                });
                all &= written.is_ok();
            }
        }
        all
    }

    /// The projects one of whose runs has something that waits.
    pub(crate) fn projects_waiting(&self) -> BTreeSet<String> {
        self.records.runs().values().filter_map(|waiting| waiting.project.clone()).collect()
    }

    /// Keeps `record` of `run` until it's written, by the caller if as many wait as may: not for who has the journal. Whether a thread has
    /// to be told.
    pub(crate) fn keep_record(&self, run: &RunKey, record: Record) -> bool {
        let Some(records) = self.records(run.scope.as_deref()) else { return false };
        if records.full(&run.id) {
            self.write_records(run);
        }
        records.add(&run.id, record)
    }

    /// What still waits is never written.
    pub(crate) fn give_up_records(&self) {
        let scopes = self.sealed_vault.as_ref().map_or_else(|| vec![None], |vault| vault.unlocked_scopes().into_iter().map(Some).collect());
        for records in scopes.iter().filter_map(|scope| self.records(scope.as_deref())) {
            records.give_up();
        }
    }

    pub(crate) fn sync_writes(&self) -> u64 {
        self.sync_writes.load(Ordering::Acquire)
    }
}

/// A record of a top-level run, for its history.
pub(crate) struct Record {
    pub(crate) private: Option<api::machine::LocalPrivateStorage>,
    pub(crate) progress: Option<ProgressSnapshot>,
    /// When it was asked for (Unix ms).
    pub(crate) at_ms: i64,
    pub(crate) what: What,
}

pub(crate) enum What {
    Log(Vec<u8>),
    /// A line that its package logged, of which its log takes only so many (`Journal::append_package_log`).
    PackageLog(Vec<u8>),
    Call { child: String, body: Vec<u8> },
    Measurements(Vec<u8>),
    /// A call of it applied its attention pin.
    Attention,
}

impl Record {
    fn bytes(&self) -> u64 {
        match &self.what {
            What::Log(body) | What::PackageLog(body) | What::Call { body, .. } | What::Measurements(body) => body.len() as u64,
            What::Attention => 0,
        }
    }
}

/// What was asked for of a journal's runs and isn't in it yet. `Journal::write_records` writes it, each run's in order, and before
/// anything else changes in that run: its end can't go ahead of it (cl-1564). Asked for by a thread of their project ([`ProjectThreads`]) a moment later, so that no
/// caller waits for the disk. What can't be written because another program holds the journal, or its disk is full, stays here.
#[derive(Default)]
pub(crate) struct Records(Mutex<BTreeMap<String, Waiting>>);

#[derive(Default)]
struct Waiting {
    /// Its run's.
    project: Option<String>,
    records: VecDeque<Record>,
    bytes: u64,
    /// The thread was told of them, and hasn't looked yet.
    told: bool,
    /// Who has the journal is writing one.
    writing: bool,
    /// How many will never be written, and why, if that may be said.
    lost: usize,
    why: Option<String>,
}

impl Waiting {
    fn full(&self) -> bool {
        self.records.len() as u64 > PACKAGE_LOG_LINES || self.bytes > PACKAGE_LOG_BYTES
    }
}

impl Records {
    fn runs(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Waiting>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn full(&self, run: &str) -> bool {
        self.runs().get(run).is_some_and(Waiting::full)
    }

    /// Keeps as much of `run` as its log does, and one more, by which the log says that there were more. What comes once a run stays in any
    /// case. Whether the thread has to be told.
    fn add(&self, run: &str, record: Record) -> bool {
        let mut runs = self.runs();
        let waiting = runs.entry(run.to_owned()).or_default();
        if waiting.full() && !matches!(record.what, What::Measurements(_) | What::Attention) {
            waiting.lost += 1;
            return false;
        }
        waiting.project = record.private.as_ref().map(|private| private.project_id.clone());
        waiting.bytes += record.bytes();
        waiting.records.push_back(record);
        !std::mem::replace(&mut waiting.told, true)
    }

    /// The next record of `run`, for who has the journal, until it's said to be `written` or put `back`. None as well while one is being
    /// written: that write is asking.
    pub(crate) fn next(&self, run: &str) -> Option<Record> {
        let mut runs = self.runs();
        let waiting = runs.get_mut(run)?;
        if waiting.writing {
            return None;
        }
        waiting.told = false;
        if let Some(record) = waiting.records.pop_front() {
            waiting.bytes -= record.bytes();
            waiting.writing = true;
            return Some(record);
        }
        let gone = runs.remove(run)?;
        drop(runs);
        gone.say(run);
        None
    }

    /// The record of `run` that was `next` is in the journal, or never will be: `lost`, if so why, if that may be said.
    pub(crate) fn written(&self, run: &str, lost: Option<Option<String>>) {
        let mut runs = self.runs();
        let Some(waiting) = runs.get_mut(run) else { return };
        waiting.writing = false;
        if let Some(why) = lost {
            (waiting.lost, waiting.why) = (waiting.lost + 1, why);
        }
    }

    /// The record of `run` that was `next` can't be written now.
    pub(crate) fn back(&self, run: &str, record: Record, why: Option<String>) {
        let mut runs = self.runs();
        let waiting = runs.entry(run.to_owned()).or_default();
        waiting.project = record.private.as_ref().map(|private| private.project_id.clone());
        waiting.bytes += record.bytes();
        waiting.records.push_front(record);
        (waiting.writing, waiting.why) = (false, why);
    }

    fn names(&self, of: Option<Option<&str>>) -> Vec<String> {
        self.runs().iter().filter(|(_, waiting)| of.is_none_or(|of| waiting.project.as_deref() == of)).map(|(run, _)| run.clone()).collect()
    }

    /// Nothing is written any more.
    fn give_up(&self) {
        for (run, mut waiting) in std::mem::take(&mut *self.runs()) {
            waiting.lost += waiting.records.len();
            waiting.say(&run);
        }
    }
}

impl Waiting {
    fn say(&self, run: &str) {
        match (self.lost, &self.why) {
            (0, _) => {}
            (lost, Some(why)) => tracing::warn!(run, "{lost} records of the run's history couldn't be written: {why}"),
            (lost, None) => tracing::warn!(run, "{lost} records of the run's history couldn't be written"),
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// Work that nobody waits for, each project's in order (None: the machine's own), on a thread that lasts as long as there is some: a
/// project's folder that doesn't answer holds up that project's alone.
#[derive(Default)]
pub(crate) struct ProjectThreads(Mutex<HashMap<Option<String>, (std::thread::ThreadId, VecDeque<Job>)>>);

impl ProjectThreads {
    fn all(&self) -> std::sync::MutexGuard<'_, HashMap<Option<String>, (std::thread::ThreadId, VecDeque<Job>)>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn add(self: &Arc<Self>, project: Option<String>, job: impl FnOnce() + Send + 'static) {
        let mut threads = self.all();
        if let Some((_, jobs)) = threads.get_mut(&project) {
            return jobs.push_back(Box::new(job));
        }
        let (all, its) = (Arc::clone(self), project.clone());
        match std::thread::Builder::new().name("engine-journal-bg".into()).spawn(move || all.work(&its)) {
            Ok(thread) => drop(threads.insert(project, (thread.thread().id(), VecDeque::from([Box::new(job) as Job])))),
            Err(error) => tracing::warn!("no thread for what is yet to be recorded: {error}"),
        }
    }

    fn work(&self, project: &Option<String>) {
        let _at_work = project.as_ref().map(|project| crate::private_io::at_work(project));
        loop {
            let mut threads = self.all();
            let Some(job) = threads.get_mut(project).and_then(|(_, jobs)| jobs.pop_front()) else {
                threads.remove(project);
                return;
            };
            drop(threads);
            // One that panics said so, and the next go on.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        }
    }

    /// Whether none has anything left, but for the thread that asks.
    pub(crate) fn done(&self) -> bool {
        let own = std::thread::current().id();
        self.all().values().all(|(thread, _)| *thread == own)
    }
}

/// Callback invoked directly when a live run reaches a terminal state (`cl-1495`).
pub(crate) type CompletionCallback = Box<dyn FnOnce(Execution) + Send>;

/// Callback invoked directly when a live run emits a progress update (`cl-1495`).
pub(crate) type ProgressCallback = Arc<dyn Fn(u64, &str) + Send + Sync>;

/// Direct completion subscriber waiting on a [`LiveRun`].
pub(crate) enum CompletionWaiter {
    Oneshot(tokio::sync::oneshot::Sender<Execution>),
    Channel(mpsc::SyncSender<Execution>),
    Callback(CompletionCallback),
}

impl CompletionWaiter {
    pub(crate) fn fire(self, record: Execution) {
        match self {
            Self::Oneshot(tx) => {
                let _ = tx.send(record);
            }
            Self::Channel(tx) => {
                let _ = tx.send(record);
            }
            Self::Callback(cb) => cb(record),
        }
    }
}

/// Completion waiters detached by [`RunTable::mutate`] on a terminal transition.
///
/// Must be fired via [`Self::fire`] strictly **after** releasing every `Engine` mutex
/// (`progress`, `owned`, `preparations`, etc.) so re-entrant callbacks (e.g.
/// `settle_child_answer` -> `engine.append_call` -> `self.progress.lock()`) cannot deadlock.
#[must_use = "completion waiters must be fired after releasing Engine locks"]
pub(crate) struct PendingWaiters {
    waiters: Vec<CompletionWaiter>,
    terminal_record: Option<Execution>,
}

impl PendingWaiters {
    pub(crate) fn empty() -> Self {
        Self {
            waiters: Vec::new(),
            terminal_record: None,
        }
    }

    pub(crate) fn fire(self) {
        if let Some(rec) = self.terminal_record {
            for w in self.waiters {
                w.fire(rec.clone());
            }
        }
    }
}

/// A list's item: whose it is, by the id its list has for it, and whether its run is over.
pub(crate) struct Item {
    pub run: RunKey,
    pub actor: String,
    pub id: String,
    pub over: bool,
}

/// The place in line of the run numbered `seq`. A list's item, numbered in memory, comes after every run of the journal's.
pub(crate) fn turn(seq: u64) -> u64 {
    use crate::origin::priority::LAST;
    match seq.checked_sub(FIRST_EPHEMERAL_CHILD_ID) {
        Some(item) => LAST + 1 + item,
        None => seq.min(LAST),
    }
}

/// Live in-memory execution record managed by [`RunTable`] for ephemeral child runs and a list's items.
pub(crate) struct LiveRun {
    pub record: Execution,
    /// True for child calls (`!record.invocation.parent.is_empty()`) and a list's items: zero SQLite rows/fsyncs.
    pub ephemeral_child: bool,
    pub waiters: Vec<CompletionWaiter>,
    pub progress_watchers: Vec<ProgressCallback>,
}

impl LiveRun {
    fn new(record: Execution, ephemeral_child: bool) -> Self {
        Self {
            record,
            ephemeral_child,
            waiters: Vec::new(),
            progress_watchers: Vec::new(),
        }
    }
}

struct CallLog {
    project_id: Option<String>,
    next_call_seq: u64,
    recorded_calls: HashSet<String>,
    events: Vec<StoredProduct>,
}

struct MeasurementEntry {
    project_id: Option<String>,
    bytes: Vec<u8>,
    seq: u64,
}

struct MemoEntry {
    result: ResultRecord,
    project_id: Option<String>,
    memo_owner: Option<String>,
    seq: u64,
}

struct PreparationEntry {
    prep: Preparation,
    project_id: Option<String>,
    seq: u64,
}

#[derive(Default)]
struct RunTableInner {
    /// Authoritative live ephemeral child runs (top-level runs stay authoritative in SQLite).
    runs: HashMap<RunKey, LiveRun>,
    /// Public `(vault_scope, actor, stored_request_id) -> RunKey` fast lookup index for ephemeral children.
    by_public: HashMap<(Option<String>, String, String), RunKey>,
    /// Direct parent -> ephemeral child IDs for O(1) parent->child cancel propagation and pruning
    /// without shadowing top-level parent records in `runs`.
    children_by_parent: HashMap<RunKey, Vec<String>>,
    /// In-memory call event logs keyed by root `RunKey` while async SQLite flush is pending.
    call_events: HashMap<RunKey, CallLog>,
    /// Per-run monotonic log sequence counters for async `append_log`/`append_coded_warning`/`append_gpu`.
    log_seqs: HashMap<RunKey, (Option<String>, u64)>,
    /// In-memory measurements keyed by `RunKey` (ephemeral children + pending async top-level flush).
    measurements: HashMap<RunKey, MeasurementEntry>,
    /// Fast in-memory `memoize=true` result cache keyed by `(vault_scope, resource_actor, computation)`.
    memo_cache: HashMap<(Option<String>, String, String), MemoEntry>,
    /// Fast in-memory preparation lookup keyed by `(vault_scope, resource_actor, preparation_id)`.
    preparations: HashMap<(Option<String>, String, String), PreparationEntry>,
    /// Highest promoted priority for active roots stored in SQLite (not `runs`) so concurrently
    /// accepted children atomically inherit promoted priorities (`cl-1855`).
    promoted_priorities: HashMap<RunKey, (Option<String>, api::machine::Priority)>,
}

/// In-memory authority for active runs, ephemeral child calls, completion waiters, and fast
/// memo/preparation caches (`cl-1495`).
pub(crate) struct RunTable {
    next_child_id: AtomicU64,
    next_entry_seq: AtomicU64,
    inner: Mutex<RunTableInner>,
}

impl Default for RunTable {
    fn default() -> Self {
        Self::new()
    }
}

impl RunTable {
    pub(crate) fn new() -> Self {
        Self {
            next_child_id: AtomicU64::new(FIRST_EPHEMERAL_CHILD_ID),
            next_entry_seq: AtomicU64::new(1),
            inner: Mutex::new(RunTableInner::default()),
        }
    }

    /// Admit a call of `parent`, or a list's item, which has none, strictly in memory (ZERO SQLite writes or `fsync`s!).
    ///
    /// Enforces idempotency on `(actor, request_id, digest)` matching `Journal::accept_runs`,
    /// inherits `local_private`, `root`, and `family` from `parent`, and registers the child ID
    /// on `parent`'s `LiveRun.children` list for O(1) parent→child cancel propagation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accept(
        &self,
        scope: Option<String>,
        actor: &str,
        request_id: &str,
        digest: &str,
        mut invocation: Invocation,
        parent: Option<&Execution>,
        waiting: Option<&str>,
    ) -> io::Result<(Execution, bool)> {
        if let Some(parent) = parent {
            if invocation.local_private.as_ref().is_some_and(|child_scope| {
                parent
                    .invocation
                    .local_private
                    .as_ref()
                    .is_none_or(|p| p.project_id != child_scope.project_id)
            }) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "A sub-task cannot be moved to a different private workspace.",
                ));
            }
            invocation.local_private = parent.invocation.local_private.clone();
            invocation.root = parent.root_seq().to_string();
            invocation.family = parent.family().unwrap_or_default().into();
        }
        let stored_req =
            crate::journal::stored_id(invocation.local_private.as_ref(), request_id);
        let pub_key = (scope.clone(), actor.to_owned(), stored_req);

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing_key) = inner.by_public.get(&pub_key).cloned() {
            if let Some(existing) = inner.runs.get(&existing_key) {
                if existing.record.canceled_before_acceptance
                    && existing.record.state == State::Canceled
                {
                    return Ok((existing.record.clone(), false));
                }
                if existing
                    .record
                    .submission
                    .as_ref()
                    .is_some_and(|s| s.invocation_digest == digest)
                {
                    return Ok((existing.record.clone(), false));
                }
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "This run ID is already in use by a different request. Start a new run instead.",
                ));
            }
        }

        // Atomically clamp child priority against any live parent/root promotion so a concurrent
        // `Engine::promote_priority` cannot leave a newly accepted child stranded at `Batch` (`cl-1855`).
        if let Some(parent) = parent {
            invocation.priority = invocation.priority.max(parent.invocation.priority);
            let parent_key = RunKey::new(scope.clone(), &parent.id);
            if let Some(live_parent) = inner.runs.get(&parent_key) {
                invocation.priority = invocation.priority.max(live_parent.record.invocation.priority);
            }
            if let Some(&(_, promoted)) = inner.promoted_priorities.get(&parent_key) {
                invocation.priority = invocation.priority.max(promoted);
            }
            let root_id = if parent.invocation.root.is_empty() {
                parent.id.as_str()
            } else {
                parent.invocation.root.as_str()
            };
            let root_key = RunKey::new(scope.clone(), root_id);
            if let Some(live_root) = inner.runs.get(&root_key) {
                invocation.priority = invocation.priority.max(live_root.record.invocation.priority);
            }
            if let Some(&(_, promoted)) = inner.promoted_priorities.get(&root_key) {
                invocation.priority = invocation.priority.max(promoted);
            }
        }

        let id = self
            .next_child_id
            .fetch_add(1, Ordering::Relaxed)
            .to_string();
        let now_ms = crate::machine::lifecycle::now_ms().max(0) as u64;
        let record = Execution {
            id: id.clone(),
            idempotency_key: format!("child:{actor}:{request_id}"),
            invocation,
            submission: Some(SubmissionContext {
                actor: actor.to_owned(),
                request_id: request_id.to_owned(),
                submission_id: request_id.to_owned(),
                expected_workspace_id: String::new(),
                capture_digest: String::new(),
                invocation_digest: digest.to_owned(),
                payload_digest: String::new(),
                preparation_id: String::new(),
            }),
            state: State::Queued,
            revision: 1,
            accepted_at_ms: now_ms,
            progress_at_ms: 0,
            running_revision: 0,
            starting_at_ms: 0,
            started_at_ms: 0,
            finished_at_ms: 0,
            executed_ms: 0,
            fetched: None,
            needs: None,
            needs_vram: None,
            size: None,
            sized: false,
            width: 0,
            acceptance_boot_id: String::new(),
            revision_ceiling: 1,
            history: (0, 0),
            attempt: 0,
            waiting_reason: waiting.map(String::from),
            waiting: None,
            place: None,
            process: None,
            executor: None,
            cancel_actor: None,
            canceled_before_acceptance: false,
            completed_units: 0,
            progress: None,
            result: None,
            failure: None,
            pending_completion: None,
            memo: Default::default(),
        };
        let key = RunKey::new(scope.clone(), &id);
        inner.by_public.insert(pub_key, key.clone());
        inner.runs.insert(key, LiveRun::new(record.clone(), true));

        if let Some(parent) = parent {
            inner
                .children_by_parent
                .entry(RunKey::new(scope, &parent.id))
                .or_default()
                .push(id);
        }
        Ok((record, true))
    }

    pub(crate) fn get(&self, key: &RunKey) -> Option<Execution> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .runs
            .get(key)
            .map(|r| r.record.clone())
    }

    pub(crate) fn contains(&self, key: &RunKey) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .runs
            .contains_key(key)
    }

    pub(crate) fn is_ephemeral_child(&self, key: &RunKey) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .runs
            .get(key)
            .is_some_and(|r| r.ephemeral_child)
    }

    pub(crate) fn get_public(
        &self,
        scope: Option<&str>,
        actor: Option<&str>,
        stored_request_id: &str,
    ) -> Option<Execution> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let scope_owned = scope.map(str::to_owned);
        if let Some(actor) = actor {
            let pub_key = (scope_owned, actor.to_owned(), stored_request_id.to_owned());
            return inner
                .by_public
                .get(&pub_key)
                .and_then(|k| inner.runs.get(k))
                .map(|r| r.record.clone());
        }
        inner
            .by_public
            .iter()
            .find(|((sc, _, req), _)| sc.as_deref() == scope && req == stored_request_id)
            .and_then(|(_, k)| inner.runs.get(k))
            .map(|r| r.record.clone())
    }

    /// Mutate an existing [`LiveRun`] in memory, returning any newly triggered completion waiters
    /// in a [`PendingWaiters`] handle instead of invoking them inline.
    ///
    /// Callers MUST invoke [`PendingWaiters::fire`] strictly **after** releasing every `Engine`
    /// mutex (`self.progress`, `self.owned`, `self.preparations`, etc.) so completion callbacks
    /// (e.g. `settle_child_answer` -> `engine.append_call` -> `self.progress.lock()`) can NEVER
    /// self-deadlock on the same thread (`cl-1495`).
    pub(crate) fn mutate<T>(
        &self,
        key: &RunKey,
        f: impl FnOnce(&mut LiveRun) -> io::Result<T>,
    ) -> io::Result<Option<(T, PendingWaiters)>> {
        Ok(self.mutate_to(key, f, |_| ())?.map(|(out, (), waiters)| (out, waiters)))
    }

    /// [`Self::mutate`], with what `left` takes of the record as it's left: `f` sees it before it has its new revision (cr-648).
    pub(crate) fn mutate_to<T, L>(
        &self,
        key: &RunKey,
        f: impl FnOnce(&mut LiveRun) -> io::Result<T>,
        left: impl FnOnce(&Execution) -> L,
    ) -> io::Result<Option<(T, L, PendingWaiters)>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(live) = inner.runs.get_mut(key) else {
            return Ok(None);
        };
        let was_terminal = live.record.state.terminal();
        let running_since =
            (live.record.state == State::Running).then_some(live.record.started_at_ms);
        let out = f(live)?;
        if let Some(since) =
            running_since.filter(|&s| s > 0 && live.record.state != State::Running && live.record.started_at_ms > 0)
        {
            let now = crate::machine::lifecycle::now_ms().max(0) as u64;
            live.record.executed_ms += now.saturating_sub(since);
        }
        if live.record.state.terminal() && live.record.finished_at_ms == 0 {
            live.record.finished_at_ms = crate::machine::lifecycle::now_ms().max(0) as u64;
        }
        live.record.revision = live
            .record
            .revision
            .max(live.record.revision_ceiling)
            .saturating_add(1);
        live.record.revision_ceiling = if live.record.observed() {
            live.record.revision.saturating_add(crate::journal::REVISION_WINDOW)
        } else {
            live.record.revision
        };
        let waiters = if !was_terminal && live.record.state.terminal() {
            live.progress_watchers.clear();
            std::mem::take(&mut live.waiters)
        } else {
            Vec::new()
        };
        let terminal_record = if !waiters.is_empty() {
            Some(live.record.clone())
        } else {
            None
        };
        Ok(Some((
            out,
            left(&live.record),
            PendingWaiters {
                waiters,
                terminal_record,
            },
        )))
    }

    /// Register a `tokio::sync::oneshot` waiter on `key`. Fires immediately if already terminal.
    #[allow(dead_code)]
    pub(crate) fn subscribe_oneshot(
        &self,
        key: &RunKey,
    ) -> Option<tokio::sync::oneshot::Receiver<Execution>> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let immediate = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let live = inner.runs.get_mut(key)?;
            if live.record.state.terminal() {
                Some(live.record.clone())
            } else {
                live.waiters.push(CompletionWaiter::Oneshot(tx));
                return Some(rx);
            }
        };
        if let Some(rec) = immediate {
            let _ = tx.send(rec);
        }
        Some(rx)
    }

    /// Register a blocking `std::sync::mpsc` waiter on `key`. Fires immediately if already terminal.
    #[allow(dead_code)]
    pub(crate) fn subscribe_channel(&self, key: &RunKey) -> Option<mpsc::Receiver<Execution>> {
        let (tx, rx) = mpsc::sync_channel(1);
        let immediate = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let live = inner.runs.get_mut(key)?;
            if live.record.state.terminal() {
                Some(live.record.clone())
            } else {
                live.waiters.push(CompletionWaiter::Channel(tx));
                return Some(rx);
            }
        };
        if let Some(rec) = immediate {
            let _ = tx.send(rec);
        }
        Some(rx)
    }

    /// Register a direct completion callback on `key`. If already terminal, invokes `cb` immediately
    /// outside the mutex and returns `true`. Returns `false` if `key` is not in `RunTable`.
    pub(crate) fn on_completion(&self, key: &RunKey, cb: CompletionCallback) -> bool {
        let immediate = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(live) = inner.runs.get_mut(key) else {
                return false;
            };
            if live.record.state.terminal() {
                Some(live.record.clone())
            } else {
                live.waiters.push(CompletionWaiter::Callback(cb));
                return true;
            }
        };
        if let Some(rec) = immediate {
            cb(rec);
        }
        true
    }

    /// Register a direct progress push watcher on `key`.
    pub(crate) fn on_progress(&self, key: &RunKey, cb: ProgressCallback) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(live) = inner.runs.get_mut(key) else {
            return false;
        };
        if !live.record.state.terminal() {
            live.progress_watchers.push(cb);
        }
        true
    }

    /// Notify all progress watchers attached to `key` (invoked outside the mutex).
    pub(crate) fn notify_progress(&self, key: &RunKey, completed_units: u64, detail: &str) {
        let watchers: Vec<ProgressCallback> = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner
                .runs
                .get(key)
                .map(|live| live.progress_watchers.clone())
                .unwrap_or_default()
        };
        for cb in watchers {
            cb(completed_units, detail);
        }
    }

    /// Unfinished direct children of `parent_key` held in memory.
    pub(crate) fn children_of(&self, parent_key: &RunKey) -> Vec<Execution> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(children) = inner.children_by_parent.get(parent_key) else {
            return Vec::new();
        };
        children
            .iter()
            .filter_map(|child_id| {
                let ck = RunKey::new(parent_key.scope.clone(), child_id);
                inner.runs.get(&ck).filter(|c| !c.record.state.terminal()).map(|c| c.record.clone())
            })
            .collect()
    }

    /// Monotonically raises priority across `root_key` and all in-memory descendants under one
    /// lock, recording a floor for SQLite-backed roots so concurrently accepted children inherit
    /// the promoted priority in [`Self::accept`] (`cl-1855`).
    pub(crate) fn promote_subtree(
        &self,
        root_key: &RunKey,
        project_id: Option<String>,
        priority: api::machine::Priority,
        record_root_floor: bool,
    ) -> (Vec<RunKey>, Option<Execution>, bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if record_root_floor {
            let entry = inner
                .promoted_priorities
                .entry(root_key.clone())
                .or_insert_with(|| (project_id, priority));
            if priority > entry.1 {
                entry.1 = priority;
            }
        }
        let mut promoted_keys = Vec::new();
        let mut queue = VecDeque::from([root_key.clone()]);
        let mut seen = HashSet::from([root_key.clone()]);
        let mut root_updated: Option<Execution> = None;
        let mut any_changed = false;

        while let Some(key) = queue.pop_front() {
            promoted_keys.push(key.clone());
            if let Some(children) = inner.children_by_parent.get(&key) {
                for child_id in children {
                    let child_key = RunKey::new(root_key.scope.clone(), child_id);
                    if seen.insert(child_key.clone()) {
                        queue.push_back(child_key);
                    }
                }
            }
            if let Some(live) = inner.runs.get_mut(&key) {
                let changed = !live.record.state.terminal() && priority > live.record.invocation.priority;
                if changed {
                    live.record.invocation.priority = priority;
                    live.record.revision = live
                        .record
                        .revision
                        .max(live.record.revision_ceiling)
                        .saturating_add(1);
                    live.record.revision_ceiling = if live.record.observed() {
                        live.record.revision.saturating_add(crate::journal::REVISION_WINDOW)
                    } else {
                        live.record.revision
                    };
                    any_changed = true;
                }
                if key == *root_key {
                    root_updated = Some(live.record.clone());
                }
            }
        }
        (promoted_keys, root_updated, any_changed)
    }

    /// Direct child IDs (finished or unfinished) of `parent_key`.
    pub(crate) fn all_child_ids(&self, parent_key: &RunKey) -> Vec<String> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .children_by_parent
            .get(parent_key)
            .cloned()
            .unwrap_or_default()
    }

    /// All ready (`Queued` and `waiting_reason.is_none()`) runs in `scope`.
    pub(crate) fn ready_in_scope(&self, scope: Option<&str>) -> Vec<Execution> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<Execution> = inner
            .runs
            .iter()
            .filter(|(k, v)| {
                k.scope.as_deref() == scope
                    && v.record.state == State::Queued
                    && v.record.waiting_reason.is_none()
            })
            .map(|(_, v)| v.record.clone())
            .collect();
        out.sort_by_key(|r| (r.root_seq(), r.id.parse::<u64>().unwrap_or(u64::MAX)));
        out
    }

    /// All active (`Starting | Running`) runs in `scope`.
    pub(crate) fn active_in_scope(&self, scope: Option<&str>) -> Vec<Execution> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .runs
            .iter()
            .filter(|(k, v)| {
                k.scope.as_deref() == scope
                    && matches!(v.record.state, State::Starting | State::Running)
            })
            .map(|(_, v)| v.record.clone())
            .collect()
    }

    /// All active (`Starting | Running`) in-memory runs across every scope, ordered stably by
    /// `(scope, root_seq, id)`.
    pub(crate) fn active_all(&self) -> Vec<(Option<String>, Execution)> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<(Option<String>, Execution)> = inner
            .runs
            .iter()
            .filter(|(_, v)| matches!(v.record.state, State::Starting | State::Running))
            .map(|(k, v)| (k.scope.clone(), v.record.clone()))
            .collect();
        out.sort_by(|(sa, a), (sb, b)| {
            sa.cmp(sb)
                .then_with(|| a.root_seq().cmp(&b.root_seq()))
                .then_with(|| {
                    a.id.parse::<u64>()
                        .unwrap_or(u64::MAX)
                        .cmp(&b.id.parse::<u64>().unwrap_or(u64::MAX))
                })
        });
        out
    }

    /// All non-terminal runs in `scope`.
    pub(crate) fn nonterminal_in_scope(&self, scope: Option<&str>) -> Vec<Execution> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .runs
            .iter()
            .filter(|(k, v)| k.scope.as_deref() == scope && !v.record.state.terminal())
            .map(|(_, v)| v.record.clone())
            .collect()
    }

    /// Whether a job in `scope` isn't over: a list's item is none (`Invocation::background`).
    pub(crate) fn has_job_in_scope(&self, scope: Option<&str>) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (inner.runs.iter()).any(|(key, live)| key.scope.as_deref() == scope && !live.record.invocation.background && !live.record.state.terminal())
    }

    /// Every list's item here (`ahead`).
    pub(crate) fn items(&self) -> Vec<Item> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (inner.runs.iter())
            .filter(|(_, live)| live.record.invocation.background)
            .filter_map(|(key, live)| {
                let sent = live.record.submission.as_ref()?;
                Some(Item { run: key.clone(), actor: sent.actor.clone(), id: sent.request_id.clone(), over: live.record.state.terminal() })
            })
            .collect()
    }

    pub(crate) fn has_nonterminal_in_scope(&self, scope: Option<&str>) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .runs
            .iter()
            .any(|(k, v)| k.scope.as_deref() == scope && !v.record.state.terminal())
    }

    pub(crate) fn first_gpu_claim(&self, scope: Option<&str>, root: &str) -> u64 {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut first = 0u64;
        for (k, v) in &inner.runs {
            if k.scope.as_deref() != scope {
                continue;
            }
            if v.record.invocation.root == root && v.record.invocation.degree > 0 {
                let took = match v.record.starting_at_ms {
                    0 => v.record.started_at_ms,
                    at => at,
                };
                if v.record.state != State::Queued && took > 0 && (first == 0 || took < first) {
                    first = took;
                }
            }
        }
        first
    }

    pub(crate) fn record_measurements(
        &self,
        key: &RunKey,
        bytes: Vec<u8>,
        project_id: Option<String>,
    ) {
        let seq = self.next_entry_seq.fetch_add(1, Ordering::Relaxed);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.measurements.len() >= 2048 && !inner.measurements.contains_key(key) {
            // Evict oldest completed/non-live entries first so live ephemeral children and
            // actively running executions never lose their measurements.
            let mut candidates: Vec<(u64, RunKey)> = inner
                .measurements
                .iter()
                .filter(|(k, _)| {
                    inner
                        .runs
                        .get(*k)
                        .is_none_or(|live| live.record.state.terminal())
                })
                .map(|(k, entry)| (entry.seq, k.clone()))
                .collect();
            candidates.sort_by_key(|(s, _)| *s);
            let evict_count = candidates.len().min(256);
            for (_, victim) in candidates.into_iter().take(evict_count) {
                inner.measurements.remove(&victim);
            }
        }
        inner.measurements.insert(
            key.clone(),
            MeasurementEntry {
                project_id,
                bytes,
                seq,
            },
        );
    }

    pub(crate) fn measurements(&self, key: &RunKey) -> Option<Vec<u8>> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .measurements
            .get(key)
            .map(|entry| entry.bytes.clone())
    }

    /// Monotonic per-run log sequence number for async `append_log` / `append_coded_warning` / `append_gpu`.
    pub(crate) fn next_log_seq(&self, key: &RunKey, project_id: Option<String>) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let entry = inner
            .log_seqs
            .entry(key.clone())
            .or_insert_with(|| (project_id, 0));
        entry.1 = entry.1.saturating_add(1);
        entry.1
    }

    /// Drop in-memory caches (`call_events`, `measurements`, `log_seqs`, `promoted_priorities`)
    /// for a completed top-level run whose async ops have already been flushed to SQLite.
    pub(crate) fn evict_flushed_top_level(&self, key: &RunKey) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.runs.contains_key(key) {
            return;
        }
        inner.call_events.remove(key);
        inner.measurements.remove(key);
        inner.log_seqs.remove(key);
        inner.promoted_priorities.remove(key);
    }

    pub(crate) fn append_call_event(
        &self,
        root_key: &RunKey,
        child_id: &str,
        body: Vec<u8>,
        project_id: Option<String>,
    ) -> Option<u64> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let log = inner
            .call_events
            .entry(root_key.clone())
            .or_insert_with(|| CallLog {
                project_id,
                next_call_seq: 1,
                recorded_calls: HashSet::new(),
                events: Vec::new(),
            });
        if !log.recorded_calls.insert(child_id.to_owned()) {
            return None;
        }
        let seq = log.next_call_seq;
        log.next_call_seq = log.next_call_seq.saturating_add(1);
        log.events.push(StoredProduct {
            sequence: seq,
            at_ms: crate::machine::lifecycle::now_ms().max(0) as u64,
            product: body,
        });
        Some(seq)
    }

    pub(crate) fn call_events(&self, root_key: &RunKey) -> Option<Vec<StoredProduct>> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let log = inner.call_events.get(root_key)?;
        if log.events.is_empty() {
            None
        } else {
            Some(log.events.clone())
        }
    }

    /// Insert a memo entry, returning any evicted or replaced `(vault_scope, memo_owner)` pairs
    /// whose `BlobStore` pins must be released immediately.
    pub(crate) fn put_memo(
        &self,
        scope: Option<String>,
        actor: String,
        computation: String,
        project_id: Option<String>,
        memo_owner: Option<String>,
        result: ResultRecord,
    ) -> Vec<(Option<String>, String)> {
        let seq = self.next_entry_seq.fetch_add(1, Ordering::Relaxed);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut evicted_owners = Vec::new();
        let key = (scope.clone(), actor, computation);
        if inner.memo_cache.len() >= 2048 && !inner.memo_cache.contains_key(&key) {
            let mut oldest: Vec<(u64, (Option<String>, String, String))> = inner
                .memo_cache
                .iter()
                .map(|(k, v)| (v.seq, k.clone()))
                .collect();
            oldest.sort_by_key(|(s, _)| *s);
            for (_, victim_key) in oldest.into_iter().take(256) {
                if let Some(removed) = inner.memo_cache.remove(&victim_key) {
                    if let Some(owner) = removed.memo_owner {
                        evicted_owners.push((victim_key.0, owner));
                    }
                }
            }
        }
        if let Some(prev) = inner.memo_cache.insert(
            key,
            MemoEntry {
                result,
                project_id,
                memo_owner: memo_owner.clone(),
                seq,
            },
        ) {
            if let Some(prev_owner) = prev.memo_owner {
                if memo_owner.as_deref() != Some(prev_owner.as_str()) {
                    evicted_owners.push((scope, prev_owner));
                }
            }
        }
        evicted_owners
    }

    pub(crate) fn get_memo(
        &self,
        scope: Option<&str>,
        actor: &str,
        computation: &str,
    ) -> Option<ResultRecord> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .memo_cache
            .get(&(
                scope.map(str::to_owned),
                actor.to_owned(),
                computation.to_owned(),
            ))
            .map(|entry| entry.result.clone())
    }

    /// Evict a single memo entry (e.g. stale blob or purged run), returning its `(scope, memo_owner)`
    /// if a `BlobStore` pin was held.
    pub(crate) fn evict_memo(
        &self,
        scope: Option<&str>,
        actor: &str,
        computation: &str,
    ) -> Option<(Option<String>, String)> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let key = (
            scope.map(str::to_owned),
            actor.to_owned(),
            computation.to_owned(),
        );
        let removed = inner.memo_cache.remove(&key)?;
        removed.memo_owner.map(|owner| (key.0, owner))
    }

    pub(crate) fn put_preparation(
        &self,
        scope: Option<String>,
        resource_actor: String,
        project_id: Option<String>,
        prep: Preparation,
    ) {
        let seq = self.next_entry_seq.fetch_add(1, Ordering::Relaxed);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let key = (scope, resource_actor, prep.id.clone());
        if inner.preparations.len() >= 2048 && !inner.preparations.contains_key(&key) {
            let mut oldest: Vec<(u64, (Option<String>, String, String))> = inner
                .preparations
                .iter()
                .map(|(k, v)| (v.seq, k.clone()))
                .collect();
            oldest.sort_by_key(|(s, _)| *s);
            for (_, victim) in oldest.into_iter().take(256) {
                inner.preparations.remove(&victim);
            }
        }
        inner.preparations.insert(
            key,
            PreparationEntry {
                prep,
                project_id,
                seq,
            },
        );
    }

    pub(crate) fn get_preparation(
        &self,
        scope: Option<&str>,
        resource_actor: &str,
        id: &str,
    ) -> Option<Preparation> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .preparations
            .get(&(
                scope.map(str::to_owned),
                resource_actor.to_owned(),
                id.to_owned(),
            ))
            .map(|entry| entry.prep.clone())
    }

    /// Invalidate cached preparations for `(scope, resource_actor, installation)` whenever SQLite
    /// updates or deletes an installation's preparations (`bind_installation` / `remove_installation`).
    pub(crate) fn invalidate_preparations_for_installation(
        &self,
        scope: Option<&str>,
        resource_actor: &str,
        installation: &str,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.preparations.retain(|(sc, act, _), entry| {
            !(sc.as_deref() == scope
                && act == resource_actor
                && entry.prep.installation == installation)
        });
    }

    /// Recursively prune finished ephemeral descendants of `parent_key` (post-order across
    /// arbitrary nesting depth), keeping `children_by_parent` links intact while any child or
    /// descendant is still non-terminal/unwinding. Returns all pruned child IDs for blob cleanup.
    pub(crate) fn prune_ephemeral_children(&self, parent_key: &RunKey) -> Vec<String> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut pruned = Vec::new();
        Self::prune_ephemeral_children_locked(&mut inner, parent_key, &mut pruned);
        pruned
    }

    fn prune_ephemeral_children_locked(
        inner: &mut RunTableInner,
        parent_key: &RunKey,
        pruned: &mut Vec<String>,
    ) {
        let Some(child_ids) = inner.children_by_parent.get(parent_key).cloned() else {
            return;
        };
        let mut removed_direct = HashSet::new();
        for cid in child_ids {
            let ck = RunKey::new(parent_key.scope.clone(), &cid);
            // Post-order: prune grandchildren (`depth >= 2`) before deciding whether `ck` can go.
            Self::prune_ephemeral_children_locked(inner, &ck, pruned);
            let has_live_descendants = inner
                .children_by_parent
                .get(&ck)
                .is_some_and(|kids| !kids.is_empty());
            let should_remove = !has_live_descendants
                && inner
                    .runs
                    .get(&ck)
                    .is_some_and(|c| c.ephemeral_child && c.record.state.terminal());
            if should_remove {
                if let Some(removed) = inner.runs.remove(&ck) {
                    if let Some(sub) = removed.record.submission.as_ref() {
                        let stored = crate::journal::stored_id(
                            removed.record.invocation.local_private.as_ref(),
                            &sub.request_id,
                        );
                        inner.by_public.remove(&(
                            parent_key.scope.clone(),
                            sub.actor.clone(),
                            stored,
                        ));
                    }
                    inner.measurements.remove(&ck);
                    inner.call_events.remove(&ck);
                    inner.log_seqs.remove(&ck);
                    inner.children_by_parent.remove(&ck);
                    inner.promoted_priorities.remove(&ck);
                    removed_direct.insert(cid.clone());
                    pruned.push(cid);
                }
            }
        }
        if !removed_direct.is_empty() {
            if let Some(list) = inner.children_by_parent.get_mut(parent_key) {
                list.retain(|cid| !removed_direct.contains(cid));
                if list.is_empty() {
                    inner.children_by_parent.remove(parent_key);
                }
            }
        }
    }

    pub(crate) fn has_active_for_project(&self, project_id: &str) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.runs.values().any(|v| {
            !v.record.state.terminal()
                && v.record
                    .invocation
                    .local_private
                    .as_ref()
                    .is_some_and(|p| p.project_id == project_id)
        })
    }

    pub(crate) fn active_ids_for_project(&self, project_id: &str) -> Vec<String> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .runs
            .values()
            .filter(|v| {
                !v.record.state.terminal()
                    && v.record
                        .invocation
                        .local_private
                        .as_ref()
                        .is_some_and(|p| p.project_id == project_id)
            })
            .map(|v| v.record.id.clone())
            .collect()
    }

    pub(crate) fn remove(&self, key: &RunKey) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.measurements.remove(key);
        inner.call_events.remove(key);
        inner.log_seqs.remove(key);
        inner.children_by_parent.remove(key);
        inner.promoted_priorities.remove(key);
        if let Some(removed) = inner.runs.remove(key) {
            if let Some(sub) = removed.record.submission.as_ref() {
                let stored = crate::journal::stored_id(
                    removed.record.invocation.local_private.as_ref(),
                    &sub.request_id,
                );
                inner
                    .by_public
                    .remove(&(key.scope.clone(), sub.actor.clone(), stored));
            }
        }
    }

    /// Purge all in-memory records, caches, and preparations belonging to private `project_id`,
    /// returning removed [`RunKey`]s so `Engine` can clear associated triage/preview state.
    pub(crate) fn remove_project(&self, project_id: &str) -> Vec<RunKey> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<RunKey> = inner
            .runs
            .iter()
            .filter(|(_, v)| {
                v.record
                    .invocation
                    .local_private
                    .as_ref()
                    .is_some_and(|p| p.project_id == project_id)
            })
            .map(|(k, _)| k.clone())
            .collect();
        let removed_ids: HashSet<String> = keys.iter().map(|k| k.id.clone()).collect();
        for key in &keys {
            inner.measurements.remove(key);
            inner.call_events.remove(key);
            inner.log_seqs.remove(key);
            inner.children_by_parent.remove(key);
            if let Some(removed) = inner.runs.remove(key) {
                if let Some(sub) = removed.record.submission.as_ref() {
                    let stored = crate::journal::stored_id(
                        removed.record.invocation.local_private.as_ref(),
                        &sub.request_id,
                    );
                    inner
                        .by_public
                        .remove(&(key.scope.clone(), sub.actor.clone(), stored));
                }
            }
        }
        if !removed_ids.is_empty() {
            inner.children_by_parent.retain(|_, children| {
                children.retain(|cid| !removed_ids.contains(cid));
                !children.is_empty()
            });
        }
        inner
            .call_events
            .retain(|_, log| log.project_id.as_deref() != Some(project_id));
        inner
            .measurements
            .retain(|_, entry| entry.project_id.as_deref() != Some(project_id));
        inner
            .log_seqs
            .retain(|_, (pid, _)| pid.as_deref() != Some(project_id));
        inner
            .promoted_priorities
            .retain(|_, (pid, _)| pid.as_deref() != Some(project_id));
        let actor_prefix = format!("local-private:{}:{project_id}:", project_id.len());
        inner.memo_cache.retain(|(_, actor, _), entry| {
            entry.project_id.as_deref() != Some(project_id) && !actor.starts_with(&actor_prefix)
        });
        inner.preparations.retain(|(_, actor, _), entry| {
            entry.project_id.as_deref() != Some(project_id) && !actor.starts_with(&actor_prefix)
        });
        keys
    }

    /// Unconditionally purge every record, cache, log, and preparation belonging to sealed
    /// `vault_scope` (called on vault scope lock).
    pub(crate) fn purge_vault_scope(&self, vault_scope: &str) -> Vec<RunKey> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<RunKey> = inner
            .runs
            .keys()
            .filter(|k| k.scope.as_deref() == Some(vault_scope))
            .cloned()
            .collect();
        for key in &keys {
            inner.runs.remove(key);
        }
        inner
            .by_public
            .retain(|(sc, _, _), _| sc.as_deref() != Some(vault_scope));
        inner
            .children_by_parent
            .retain(|k, _| k.scope.as_deref() != Some(vault_scope));
        inner
            .call_events
            .retain(|k, _| k.scope.as_deref() != Some(vault_scope));
        inner
            .measurements
            .retain(|k, _| k.scope.as_deref() != Some(vault_scope));
        inner
            .log_seqs
            .retain(|k, _| k.scope.as_deref() != Some(vault_scope));
        inner
            .promoted_priorities
            .retain(|k, _| k.scope.as_deref() != Some(vault_scope));
        inner
            .memo_cache
            .retain(|(sc, _, _), _| sc.as_deref() != Some(vault_scope));
        inner
            .preparations
            .retain(|(sc, _, _), _| sc.as_deref() != Some(vault_scope));
        keys
    }

    /// Clear all in-memory records, caches, and preparations (called on `flush_and_lock_sealed` /
    /// `wipe_ephemeral`).
    pub(crate) fn clear_all(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.runs.clear();
        inner.by_public.clear();
        inner.children_by_parent.clear();
        inner.call_events.clear();
        inner.measurements.clear();
        inner.log_seqs.clear();
        inner.promoted_priorities.clear();
        inner.memo_cache.clear();
        inner.preparations.clear();
    }
}
