//! Greenfield in-memory `RunTable` and dedicated async background SQLite writer (`cl-1495`).
//!
//! Live executions, ephemeral child calls (`!invocation.parent.is_empty()`), in-flight progress,
//! parent→child cancellation links, and direct `oneshot` completion waiters live strictly in memory
//! inside [`RunTable`]. Completed top-level run history, logs, call records, and memo entries are
//! flushed asynchronously in batched `PRAGMA synchronous = NORMAL` SQLite transactions by
//! [`AsyncJournalWriter`] (and flushed synchronously on Engine graceful shutdown / `Drop`).

use std::{
    collections::{HashMap, HashSet},
    io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
};

use crate::{
    journal::{
        Execution, Invocation, Journal, Preparation, ProgressSnapshot, ResultRecord, State,
        StoredProduct, SubmissionContext,
    },
    sealed_vault::RunKey,
};

/// Starting numeric ID for ephemeral in-memory child executions so `id.parse::<u64>()` succeeds
/// and never collides with SQLite `last_insert_rowid()`.
const FIRST_EPHEMERAL_CHILD_ID: u64 = 1_000_000_000_000;

/// Shared SQLite / sealed-vault journal handles owned by both `Engine` and [`AsyncJournalWriter`]
/// without creating an `Arc<Engine>` cycle.
pub(crate) struct JournalBackend {
    pub(crate) journal: Option<Mutex<Journal>>,
    pub(crate) reader: Option<Mutex<Journal>>,
    pub(crate) sealed_vault: Option<Arc<crate::sealed_vault::SealedVaultManager>>,
    pub(crate) zero_trace: bool,
    /// Number of synchronous SQLite write calls executed directly on caller threads.
    pub(crate) sync_writes: AtomicU64,
    /// Number of batched SQLite flush transactions executed on the background writer thread.
    pub(crate) bg_batches: AtomicU64,
    /// Number of individual async journal ops persisted by the background writer thread.
    pub(crate) bg_ops: AtomicU64,
}

impl JournalBackend {
    pub(crate) fn with_local_journal<T>(
        &self,
        f: impl FnOnce(&mut Journal) -> io::Result<T>,
    ) -> io::Result<T> {
        let mut guard = self.journal.as_ref().expect("local journal").lock().unwrap();
        let out = f(&mut guard);
        drop(guard);
        if !self.zero_trace && Journal::wal_retry() {
            if let Some(reader) = &self.reader {
                reader
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .empty_wal();
            }
        }
        out
    }

    pub(crate) fn with_journal_normal_sync<T>(
        &self,
        f: impl FnOnce(&mut Journal) -> io::Result<T>,
    ) -> io::Result<T> {
        if let Some(vault) = &self.sealed_vault {
            let scope = vault.active_unlocked()?;
            return scope.with_journal_coalesced(f);
        }
        self.with_local_journal(|j| j.with_normal_sync(f))
    }

    pub(crate) fn sync_writes(&self) -> u64 {
        self.sync_writes.load(Ordering::Acquire)
    }

    pub(crate) fn bg_batches(&self) -> u64 {
        self.bg_batches.load(Ordering::Acquire)
    }

    pub(crate) fn bg_ops(&self) -> u64 {
        self.bg_ops.load(Ordering::Acquire)
    }
}

/// Async persistence operation queued to [`AsyncJournalWriter`].
pub(crate) enum JournalOp {
    AppendLog {
        vault_scope: Option<String>,
        private: Option<api::machine::LocalPrivateStorage>,
        id: String,
        progress: Option<ProgressSnapshot>,
        line: Vec<u8>,
    },
    AppendPackageLog {
        vault_scope: Option<String>,
        private: Option<api::machine::LocalPrivateStorage>,
        id: String,
        progress: Option<ProgressSnapshot>,
        line: Vec<u8>,
    },
    AppendCall {
        vault_scope: Option<String>,
        private: Option<api::machine::LocalPrivateStorage>,
        root_id: String,
        child_id: String,
        progress: Option<ProgressSnapshot>,
        body: Vec<u8>,
    },
    RecordMeasurements {
        vault_scope: Option<String>,
        private: Option<api::machine::LocalPrivateStorage>,
        id: String,
        bytes: Vec<u8>,
    },
    ApplyAttention {
        vault_scope: Option<String>,
        private: Option<api::machine::LocalPrivateStorage>,
        root_id: String,
    },
    Flush(mpsc::SyncSender<io::Result<()>>),
    Shutdown(mpsc::SyncSender<io::Result<()>>),
}

/// Dedicated background SQLite batch writer (`engine-journal-bg`, `cl-1495`).
pub(crate) struct AsyncJournalWriter {
    tx: Mutex<Option<mpsc::Sender<JournalOp>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl AsyncJournalWriter {
    pub(crate) fn start(backend: Arc<JournalBackend>) -> io::Result<Self> {
        let (tx, rx) = mpsc::channel::<JournalOp>();
        let handle = std::thread::Builder::new()
            .name("engine-journal-bg".into())
            .spawn(move || Self::worker_loop(backend, rx))?;
        Ok(Self {
            tx: Mutex::new(Some(tx)),
            thread: Mutex::new(Some(handle)),
        })
    }

    pub(crate) fn enqueue(&self, op: JournalOp) {
        if let Some(tx) = self.tx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let _ = tx.send(op);
        }
    }

    /// Block until every previously enqueued async SQLite write has been committed.
    pub(crate) fn flush(&self) -> io::Result<()> {
        let tx = self.tx.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let Some(tx) = tx else {
            return Ok(());
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        if tx.send(JournalOp::Flush(ack_tx)).is_err() {
            return Ok(());
        }
        ack_rx.recv().unwrap_or(Ok(()))
    }

    /// Drain all queued writes, commit cleanly, and join the background writer thread.
    pub(crate) fn shutdown(&self) {
        let tx = self.tx.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(tx) = tx {
            let (ack_tx, ack_rx) = mpsc::sync_channel(1);
            if tx.send(JournalOp::Shutdown(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
        if let Some(handle) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }

    fn worker_loop(backend: Arc<JournalBackend>, rx: mpsc::Receiver<JournalOp>) {
        while let Ok(first) = rx.recv() {
            let mut batch = vec![first];
            while let Ok(more) = rx.try_recv() {
                batch.push(more);
                if batch.len() >= 128 {
                    break;
                }
            }
            let mut flush_acks = Vec::new();
            let mut shutdown_acks = Vec::new();
            let mut ops = Vec::with_capacity(batch.len());
            for op in batch {
                match op {
                    JournalOp::Flush(ack) => flush_acks.push(ack),
                    JournalOp::Shutdown(ack) => shutdown_acks.push(ack),
                    other => ops.push(other),
                }
            }

            let mut batch_res: io::Result<()> = Ok(());
            if !ops.is_empty() {
                let applied = ops.len() as u64;
                for op in ops {
                    if let Err(err) = Self::apply_one(&backend, op) {
                        if crate::sealed_vault::downcast_locked(&err).is_none()
                            && err.kind() != io::ErrorKind::NotFound
                        {
                            tracing::debug!("async journal op skipped: {err}");
                            if batch_res.is_ok() {
                                batch_res = Err(err);
                            }
                        }
                    }
                }
                backend.bg_batches.fetch_add(1, Ordering::AcqRel);
                backend.bg_ops.fetch_add(applied, Ordering::AcqRel);
            }

            let shutdown_requested = !shutdown_acks.is_empty();
            for ack in flush_acks {
                let _ = ack.send(match &batch_res {
                    Ok(()) => Ok(()),
                    Err(e) => Err(io::Error::new(e.kind(), e.to_string())),
                });
            }
            for ack in shutdown_acks {
                let _ = ack.send(match &batch_res {
                    Ok(()) => Ok(()),
                    Err(e) => Err(io::Error::new(e.kind(), e.to_string())),
                });
            }
            if shutdown_requested {
                break;
            }
        }
    }

    fn apply_one(backend: &JournalBackend, op: JournalOp) -> io::Result<()> {
        match op {
            JournalOp::AppendLog {
                vault_scope,
                private,
                id,
                progress,
                line,
            } => crate::sealed_vault::within_scope_opt(vault_scope.as_deref(), || {
                crate::private_io::within(private, || {
                    backend
                        .with_journal_normal_sync(|j| j.append_log(&id, progress.as_ref(), &line))
                        .map(drop)
                })
            }),
            JournalOp::AppendPackageLog {
                vault_scope,
                private,
                id,
                progress,
                line,
            } => crate::sealed_vault::within_scope_opt(vault_scope.as_deref(), || {
                crate::private_io::within(private, || {
                    backend
                        .with_journal_normal_sync(|j| {
                            j.append_package_log(&id, progress.as_ref(), &line)
                        })
                        .map(drop)
                })
            }),
            JournalOp::AppendCall {
                vault_scope,
                private,
                root_id,
                child_id,
                progress,
                body,
            } => crate::sealed_vault::within_scope_opt(vault_scope.as_deref(), || {
                crate::private_io::within(private, || {
                    backend
                        .with_journal_normal_sync(|j| {
                            j.append_call(&root_id, progress.as_ref(), &child_id, &body)
                        })
                        .map(drop)
                })
            }),
            JournalOp::RecordMeasurements {
                vault_scope,
                private,
                id,
                bytes,
            } => crate::sealed_vault::within_scope_opt(vault_scope.as_deref(), || {
                crate::private_io::within(private, || {
                    backend.with_journal_normal_sync(|j| j.record_measurements(&id, &bytes))
                })
            }),
            JournalOp::ApplyAttention {
                vault_scope,
                private,
                root_id,
            } => crate::sealed_vault::within_scope_opt(vault_scope.as_deref(), || {
                crate::private_io::within(private, || {
                    backend.with_journal_normal_sync(|j| j.apply_attention(&root_id))
                })
            }),
            JournalOp::Flush(_) | JournalOp::Shutdown(_) => Ok(()),
        }
    }
}

impl Drop for AsyncJournalWriter {
    fn drop(&mut self) {
        self.shutdown();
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

/// Live in-memory execution record managed by [`RunTable`] for ephemeral child runs.
pub(crate) struct LiveRun {
    pub record: Execution,
    /// True for child calls (`!record.invocation.parent.is_empty()`): zero SQLite rows/fsyncs.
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

    /// Admit an ephemeral child run strictly in memory (ZERO SQLite writes or `fsync`s!).
    ///
    /// Enforces idempotency on `(actor, request_id, digest)` matching `Journal::accept_runs`,
    /// inherits `local_private`, `root`, and `family` from `parent`, and registers the child ID
    /// on `parent`'s `LiveRun.children` list for O(1) parent→child cancel propagation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accept_child(
        &self,
        scope: Option<String>,
        actor: &str,
        request_id: &str,
        digest: &str,
        mut invocation: Invocation,
        parent: &Execution,
        waiting: Option<&str>,
    ) -> io::Result<(Execution, bool)> {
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
            width: 0,
            acceptance_boot_id: String::new(),
            revision_ceiling: 1,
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

        let parent_key = RunKey::new(scope, &parent.id);
        inner
            .children_by_parent
            .entry(parent_key)
            .or_default()
            .push(id);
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
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(live) = inner.runs.get_mut(key) else {
            return Ok(None);
        };
        let was_terminal = live.record.state.terminal();
        let running_since =
            (live.record.state == State::Running).then_some(live.record.started_at_ms);
        let out = f(live)?;
        if let Some(since) =
            running_since.filter(|&s| s > 0 && live.record.state != State::Running)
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
            live.record.revision.saturating_add(4096)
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
                inner.runs.get(&ck).map(|c| c.record.clone())
            })
            .filter(|rec| !rec.state.terminal())
            .collect()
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

    /// Drop in-memory caches (`call_events`, `measurements`, `log_seqs`) for a completed top-level
    /// run whose async ops have already been flushed to SQLite.
    pub(crate) fn evict_flushed_top_level(&self, key: &RunKey) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.runs.contains_key(key) {
            return;
        }
        inner.call_events.remove(key);
        inner.measurements.remove(key);
        inner.log_seqs.remove(key);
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
        inner.memo_cache.clear();
        inner.preparations.clear();
    }
}
