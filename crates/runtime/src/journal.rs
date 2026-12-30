//! Durable acceptance and transitions. Observation has no lifecycle side effects.
use platform::process::Birth;
use crate::plans;
use crate::private_journal::{self, Change};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::HashSet,
    fs, io,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

// Status observation cursor allocation, not a duration or liveness policy.
pub(crate) const REVISION_WINDOW: u64 = 1 << 32;
/// The last of a history's entries (`Execution::history`) until it has its revision.
const ENTERING: u64 = u64::MAX;
/// How far past its last kept revision a run goes on once its journal is opened again: a power loss may have cost it routine
/// revisions its observers had read, each a window (`Engine::with_journal_coalesced`).
const REOPENED: u64 = REVISION_WINDOW << 16;
/// A root run's log keeps package log lines while it holds fewer lines than this and its
/// records fit in the bytes (`Journal::append_package_log`).
pub(crate) const PACKAGE_LOG_LINES: u64 = 512;
pub(crate) const PACKAGE_LOG_BYTES: u64 = 256 << 10;
const PACKAGE_LOG_DROPPED: &[u8] = br#"{"level":"warning","text":"later package log lines were dropped: a run's log keeps 512 lines and 256 KiB"}"#;

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub(crate) struct Invocation {
    pub package: String,
    pub generation: String,
    pub module: String,
    pub entrypoint: String,
    pub input: Value,
    /// Verified local encrypted workspace. It is immutable for this invocation and its children.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_private: Option<api::machine::LocalPrivateStorage>,
    /// The caller's attention-kernel pin, passed to the executor verbatim.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attention_kernel: String,
    /// Dev-only: the Runtime's attention capture spec, passed to the executor verbatim.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attention_capture: String,
    /// What of models its person agreed to download for it and what it calls to their own computer (`RunSpec::downloads`).
    #[serde(default, skip_serializing_if = "is_default")]
    pub downloads: api::machine::Allowed,
    /// An explicit run GPU group; zero selects the package's widest supported group.
    #[serde(default)]
    pub gpus: u32,
    /// The main model's lane; empty: the Hub's pick for the hardware.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub lane: String,
    /// File inputs the caller imported, verified at acceptance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<InputFile>,
    /// GPUs its plan runs on: 0 for a deviceless one (`accelerator=False`, or a machine
    /// without GPUs). Stamped once prepared; it schedules and fences restarts.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub degree: u32,
    /// A root's widths on this machine, smallest first, of which it takes one as it starts
    /// (cl-816). Stamped once prepared; none: it holds no GPU.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub widths: Vec<u32>,
    /// It prepares only (warm, remove): it never takes a GPU.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prepares: bool,
    /// A speculative prefetch item (`ahead::hidden`: `cozy:prepare:` or `cozy:upcoming:`): no job, so it holds no rental and never starts its idle clock again (`jobs`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub background: bool,
    /// A child run's parent (its execution id): children end with it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub parent: String,
    /// A child run's root: its outermost ancestor, whose acceptance orders its GPU work.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub root: String,
    /// A child run's outermost ancestor on a GPU, whose GPU its calls share.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub family: String,
    /// As it was asked for; what a run calls has its caller's (cl-1607). What it runs at: `priority()`.
    #[serde(default, skip_serializing_if = "api::machine::Priority::is_normal", deserialize_with = "api::machine::priority_or_normal")]
    pub priority: api::machine::Priority,
    /// Project authority scope for isolating cross-request KV prefix caches across projects (`cr-445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_scope: Option<String>,
}

impl Invocation {
    /// What nobody asked for yet gives way to any other run. It's told by its mark, never stored: an engine from before cl-1607 can't
    /// read the word `batch`.
    pub(crate) fn priority(&self) -> api::machine::Priority {
        if self.background { api::machine::Priority::Batch } else { self.priority }
    }
}

/// One file input: the declared field path, its exact bytes (sha256 and length, held in the
/// store by the caller's retention) and media type, in the caller's order.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct InputFile {
    pub input_id: String,
    pub digest: String,
    pub length: u64,
    pub media_type: String,
    pub order: u32,
}

impl From<api::machine::InputFile> for InputFile {
    fn from(file: api::machine::InputFile) -> Self {
        Self { input_id: file.field, digest: file.digest, length: file.length, media_type: file.media_type, order: file.order }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub(crate) struct SubmissionContext {
    pub actor: String,
    pub request_id: String,
    pub submission_id: String,
    pub expected_workspace_id: String,
    pub capture_digest: String,
    pub invocation_digest: String,
    pub payload_digest: String,
    pub preparation_id: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Preparation {
    pub actor: String,
    pub id: String,
    pub installation: String,
    pub document: Vec<u8>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Installation {
    pub actor: String,
    pub alias: String,
    pub generation: String,
    pub package: String,
    pub release: String,
    pub interface: Vec<u8>,
    /// The Hub origin a published release came from; empty for local code.
    #[serde(default)]
    pub hub: String,
    /// Local code's manifest (`sha256:<hex>`) it was installed from; empty for a release.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub manifest: String,
}
impl Installation {
    /// Plans made for `was` don't serve this.
    pub(crate) fn replaces(&self, was: &Self) -> bool {
        self.generation != was.generation || self.interface != was.interface || self.package != was.package
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum State {
    Queued,
    Starting,
    Running,
    Completed,
    Failed,
    Canceled,
    /// Written by a newer machine: listed, never dispatched, settled or overwritten.
    #[serde(other)]
    Unknown,
}

impl State {
    pub(crate) fn terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Canceled)
    }
    fn name(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Starting => "starting",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Canceled => "canceled",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct ExecutorFacts {
    pub pid: u32,
    pub runtime_version: String,
    pub tensorfs_version: String,
    #[serde(default)]
    pub engine_version: String,
    #[serde(default)]
    pub engine_commit: Option<String>,
    /// Active effective per-GPU memory limit in bytes (`0`: uncapped) when this attempt ran.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub memory_limit_bytes: u64,
}

/// The software that actually served one attempt, not the machine's current installation.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct SoftwareFacts {
    pub attempt_ordinal: u32,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_commit: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub runtime: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tensorfs: String,
}

impl ExecutorFacts {
    pub(crate) fn observed(pid: u32, runtime_version: String, tensorfs_version: String) -> Self {
        Self {
            pid, runtime_version, tensorfs_version,
            engine_version: ::api::version().into(),
            engine_commit: Some(api::commit().to_owned()),
            memory_limit_bytes: 0,
        }
    }

    pub(crate) fn with_memory_limit(mut self, memory_limit_bytes: u64) -> Self {
        self.memory_limit_bytes = memory_limit_bytes;
        self
    }

    pub(crate) fn software(&self, attempt_ordinal: u32) -> SoftwareFacts {
        SoftwareFacts {
            attempt_ordinal, engine: self.engine_version.clone(),
            engine_commit: self.engine_commit.clone(),
            runtime: self.runtime_version.clone(), tensorfs: self.tensorfs_version.clone(),
        }
    }
}

/// Memoized results each signer keeps, its most recently used first.
pub(crate) const MAX_HELD_MEMOS: i64 = 4096;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct Artifact {
    pub name: String,
    pub path: String,
    pub sha256: String,
    pub length: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct ResultRecord {
    pub value: Value,
    pub artifacts: Vec<Artifact>,
    #[serde(default)]
    pub asset_bindings: Vec<AssetBinding>,
    /// How its executor served the request other than as sent; a memo answer repeats them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adjustments: Vec<executor_api::Adjustment>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct AssetBinding {
    pub relative_path: String,
    pub asset_ref: String,
    pub media_type: String,
    pub length: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Execution {
    pub id: String,
    pub idempotency_key: String,
    pub invocation: Invocation,
    #[serde(default)]
    pub submission: Option<SubmissionContext>,
    pub state: State,
    pub revision: u64,
    #[serde(default)]
    pub accepted_at_ms: u64,
    #[serde(default)]
    pub finished_at_ms: u64,
    #[serde(default)]
    pub acceptance_boot_id: String,
    /// Reserved observation cursor ceiling. Older stored records default to no reservation.
    #[serde(default)]
    pub revision_ceiling: u64,
    /// Its history's entries (outputs, calls, log lines) since it last changed otherwise: the revision it had before them, and the last
    /// one's. They change nothing of the run, so what was observed of it meanwhile still counts (`base`).
    #[serde(default)]
    pub history: (u64, u64),
    #[serde(default)]
    pub attempt: u32,
    #[serde(default)]
    pub waiting_reason: Option<String>,
    /// Why a queued run waits, for people (another run's install, a free GPU): an observation
    /// the engine overlays, never journaled.
    #[serde(skip)]
    pub waiting: Option<String>,
    /// Its place in this machine's line while it waits there, 1 next; None out of it. Overlaid as `waiting` is.
    #[serde(skip)]
    pub place: Option<u32>,
    /// Live process ownership only; cleared after a proven return. `executor` retains history.
    pub process: Option<Birth>,
    pub cancel_actor: Option<String>,
    /// Explicit cancellation reserved this actor/ID before any Run spec was accepted.
    #[serde(default)]
    pub canceled_before_acceptance: bool,
    pub completed_units: u64,
    pub progress: Option<String>,
    /// When its progress last moved (Unix ms): a run in progress shows how long it has not.
    #[serde(default)]
    pub progress_at_ms: u64,
    /// The cursor at which the attempt started running: its `running` event.
    #[serde(default)]
    pub running_revision: u64,
    /// When the attempt was claimed to start: its executor's start, or one kept, runs until `started_at_ms`.
    #[serde(default)]
    pub starting_at_ms: u64,
    /// When the attempt started running (wall clock), and on which executor.
    #[serde(default)]
    pub started_at_ms: u64,
    /// The run's own time running its callable, every ended attempt summed; none of one that went back before it computed anything.
    #[serde(default)]
    pub executed_ms: u64,
    /// The GPUs it took as it started: its plan's degree, or a deviceless root's lane.
    #[serde(default)]
    pub width: u32,
    /// When it waited for its weights to download (Unix ms), as its meter saw them arrive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fetched: Option<(u64, u64)>,
    /// What this machine had of what it loads, and what it fetched for it (`Account`), as first reckoned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<Account>,
    /// The bytes one GPU must have available for it, known once a worker refused it for less.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs_vram: Option<u64>,
    /// Its size by its function's own variables (`estimate.size`, cl-1286), as its plan read its request: what its time here is kept
    /// under (`timed`) and its measurements say. None: it declares none, and its input is guessed (`JobSize::of`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<api::machine::JobSize>,
    /// `JobSize::declared` of that size, which isn't written with it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sized: bool,
    #[serde(default)]
    pub executor: Option<ExecutorFacts>,
    pub result: Option<ResultRecord>,
    /// Private durable custody, withheld from the public result until idle or exact exit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) pending_completion: Option<PendingCompletion>,
    pub failure: Option<String>,
    #[serde(default, skip_serializing_if = "CallMemo::is_empty")]
    pub memo: CallMemo,
}

/// How the machine memo (`call_memo`) met a memoizable call.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub(crate) struct CallMemo {
    /// `sha256:<hex>`: what answered it, or what its success is held under.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub computation: String,
    /// Answered from a result this machine held: nothing ran.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub memoized: bool,
    /// Why it was neither looked up nor held: its author's condition unmet ("seed not given").
    #[serde(skip_serializing_if = "String::is_empty")]
    pub unmemoized: String,
    /// What keyed its code (`call_memo::Basis`): `closure`, `package` or `identity`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub basis: String,
}
impl CallMemo {
    pub(crate) fn is_empty(&self) -> bool {
        self == &Self::default()
    }
}

impl Execution {
    /// A worker refused it for want of GPU memory: it waits again, for a GPU that has `needs` bytes for it.
    pub(crate) fn wait_for_vram(&mut self, needs: u64) -> io::Result<()> {
        if !matches!(self.state, State::Starting | State::Running) || self.pending_completion.is_some() {
            return Err(db_error("only an active attempt without an outcome waits again"));
        }
        (self.process, self.executor) = (None, None);
        (self.running_revision, self.started_at_ms) = (0, 0);
        self.needs_vram = Some(needs);
        self.state = if self.cancel_actor.is_some() { State::Canceled } else { State::Queued };
        Ok(())
    }
    /// Its root run's acceptance order: GPU work queues by it.
    pub(crate) fn root_seq(&self) -> u64 {
        let root = if self.invocation.root.is_empty() { &self.id } else { &self.invocation.root };
        root.parse().unwrap_or(u64::MAX)
    }
    /// The run whose GPU its calls share: its outermost ancestor on a GPU, itself included.
    pub(crate) fn family(&self) -> Option<&str> {
        match (self.invocation.family.as_str(), self.invocation.degree > 0) {
            ("", true) => Some(&self.id),
            ("", false) => None,
            (family, _) => Some(family),
        }
    }
    /// Its known outcome, not yet its end, and the processes that must have ended first: none once its executor was returned.
    pub(crate) fn held_outcome(&self) -> Option<PendingCompletion> {
        let mut held = self.pending_completion.clone()?;
        if self.process.is_none() {
            held.processes.clear();
        }
        Some(held)
    }
    /// The revision of its last change but for its history's entries: what is observed of it is observed on this (`ProgressSnapshot::on`).
    pub(crate) fn base(&self) -> u64 {
        match self.history {
            (base, last) if last == self.revision || last == ENTERING => base,
            _ => self.revision,
        }
    }
    /// The change under way only adds to its history (`Journal::transition` gives it its revision).
    fn enters_history(&mut self) {
        self.history = (self.base(), ENTERING);
    }
    /// Its revision as an observation numbered `count` shows it: past its own, and never past the ceiling, which its next change passes.
    fn observed_at(&mut self, count: u64) {
        self.revision = self.revision.saturating_add(count).min(self.revision_ceiling).max(self.revision);
    }
    /// Its progress is observed: an attempt running, or a run preparing inside itself.
    /// A running or queued run carries volatile observations (progress, what it waits for).
    pub(crate) fn observed(&self) -> bool {
        matches!(self.state, State::Running | State::Queued)
    }
}

/// What one completed root took: its width, its size as its input said, its compute, and what it
/// spent putting weights on its GPUs (`Ran`).
pub(crate) use api::machine::TimedRun as RunTime;

/// What a function's run reads of one model (cl-967): its header, its repository, those components and their bytes.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FunctionRead {
    pub checkpoint: String,
    pub model: String,
    pub components: Vec<String>,
    pub bytes: u64,
}

/// What a completed root did with its time, by its record and its calls as its log has them (cl-816, release owner 11-09).
/// `waited_ms`: of its time running, that in which its calls only waited and none computed. A call waits from being asked until it
/// starts, whatever for (a GPU, its weights, its executor), and while its weights download. `load_ms`: its own and its calls' executor
/// starts, which a machine without its weights quotes again with their download.
struct Ran {
    waited_ms: u64,
    load_ms: u64,
}

/// A settled call of a run, however deep, as the run's log has it (`calls::record_call`).
#[derive(Default, Deserialize)]
#[serde(default)]
struct Called {
    request: String,
    /// The `request` of whoever called it.
    parent: String,
    called_unix_ms: u64,
    starting_unix_ms: u64,
    /// 0: answered without running (memoized, refused).
    started_unix_ms: u64,
    finished_unix_ms: u64,
    fetched: Option<Span>,
}

impl Ran {
    fn of(connection: &Connection, root: &Execution) -> io::Result<Self> {
        let calls: Vec<Called> = (stored(connection, CALLS, &root.id, 0)?.iter()).filter_map(|call| serde_json::from_slice(&call.product).ok()).collect();
        // One that called others computes where they do.
        let callers: HashSet<&str> = calls.iter().map(|call| call.parent.as_str()).collect();
        let (mut waited, mut computed, mut loads) = (vec![], vec![], vec![(root.starting_at_ms, root.started_at_ms)]);
        for call in calls.iter().filter(|call| call.started_unix_ms > 0) {
            loads.push((call.starting_unix_ms, call.started_unix_ms));
            waited.push((call.called_unix_ms, call.started_unix_ms));
            waited.extend(call.fetched);
            if !callers.contains(call.request.as_str()) {
                let (from, to) = call.fetched.unwrap_or_default();
                computed.extend([(call.started_unix_ms, call.finished_unix_ms.min(from)), (call.started_unix_ms.max(to), call.finished_unix_ms)]);
            }
        }
        let within = |spans: &[Span], (from, to): Span| -> Vec<Span> {
            spans.iter().map(|&(a, b)| (a.max(from), b.min(to))).collect()
        };
        let running = (root.started_at_ms, root.finished_at_ms);
        let (waited, computed) = (within(&waited, running), within(&computed, running));
        loads.retain(|(starting, _)| *starting > 0);
        Ok(Ran {
            waited_ms: covered(&[&waited[..], &computed[..]].concat()) - covered(&computed),
            load_ms: covered(&within(&loads, (root.accepted_at_ms, root.finished_at_ms))),
        })
    }
}

/// From, to: Unix ms.
type Span = (u64, u64);

/// How long `spans` cover, each instant once.
fn covered(spans: &[Span]) -> u64 {
    let mut spans: Vec<Span> = spans.iter().copied().filter(|(a, b)| b > a).collect();
    spans.sort_unstable();
    let (mut total, mut reach) = (0, 0);
    for (a, b) in spans {
        total += b.saturating_sub(a.max(reach));
        reach = reach.max(b);
    }
    total
}

/// A run's settled calls after a sequence, oldest first.
const CALLS: &str = "SELECT sequence,at_ms,record FROM run_calls WHERE execution=?1 AND sequence>?2 ORDER BY sequence";

/// What `query` reads of run `id` after sequence `after`.
fn stored(connection: &Connection, query: &str, id: &str, after: u64) -> io::Result<Vec<StoredProduct>> {
    let mut statement = connection.prepare(query).map_err(db_error)?;
    let kind = if query.contains("run_calls") { "call" } else if query.contains("run_logs") { "log" } else { "product" };
    let after = i64::try_from(after).unwrap_or(i64::MAX);
    let rows = statement.query_map(params![id, after], |row| Ok((row.get::<_, i64>(0)? as u64, row.get::<_, i64>(1)? as u64, row.get::<_, Vec<u8>>(2)?))).map_err(db_error)?;
    private_journal::all(rows.filter_map(|row| {
        let read = row.map_err(db_error).and_then(|(sequence, at_ms, body)| {
            Ok(StoredProduct { sequence, at_ms, product: read_payload(connection, id, &format!("{kind}:{sequence}"), &body)? })
        });
        // Lost with the power, as its row might have been.
        (!matches!(&read, Err(error) if error.kind() == io::ErrorKind::NotFound)).then_some(read)
    }))
}

/// A function's key in `root_times`: `<package>/<entrypoint>`, any release.
pub(crate) fn function_key(package: &str, entrypoint: &str) -> String {
    format!("{package}/{entrypoint}")
}

/// One journaled product of an execution's output log (`stored::RunProduct` bytes).
#[derive(Clone, Debug)]
pub(crate) struct StoredProduct {
    pub sequence: u64,
    pub at_ms: u64,
    pub product: Vec<u8>,
}

/// Coalesced observation; persisted only as part of an authoritative transition.
#[derive(Clone, Debug)]
pub(crate) struct ProgressSnapshot {
    pub completed_units: u64,
    pub detail: String,
    /// What the run waits for, while it waits (`Execution::waiting`), and its place in line (`Execution::place`).
    pub waiting: Option<String>,
    pub place: Option<u32>,
    /// The downloads and installs it waits on, shown in `detail` over its own detail, kept here.
    pub waits: Option<(Waits, String)>,
    /// What it was observed on (`Execution::base`), and how many observations there were, with this one: its revision is that many past
    /// its record's, whatever the run's history has taken since (cl-1707: a log line hid that a run had paused). The count never begins
    /// anew, so no two observations have one number (cr-648).
    pub on: u64,
    pub count: u64,
    /// When it last moved (Unix ms).
    pub at_ms: u64,
}

/// What a machine had of what a call loads and what it waits for, in bytes (cl-1102, `access::Needs`): `has`, what of its needs
/// was here; `needs`, what wasn't, all its call waits on (it comes once: an earlier run's download may be what brings it, so runs'
/// needs don't sum to what a machine downloaded); `extras`, what comes besides in the background, which nothing waits on.
/// Read as a run's measurements' `weights` (`cozy run watch --full`, the release gate's cells).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct Account {
    pub has: u64,
    pub needs: u64,
    pub extras: u64,
    /// The disk had no room for its needs, and none of them came for it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub refused: bool,
    /// Its person hasn't agreed to download so much to their own computer (`reclaim::agreed`): for a root, what it calls counts too.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unagreed: bool,
}

/// Weights arriving for a run (`access::meter`): their repositories, and the bytes here of their
/// total.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Weights {
    pub models: String,
    pub done: u64,
    pub total: u64,
}

/// The downloads a run waits on (cl-1205; Paul, 11-17: "it should show the download occurring, and then it should also show the 3
/// jobs that are like 'waiting for download...' and they don't need to independently report the progress in theirs as well"):
/// their items in this machine's activity (`activity::Waiting::shown`), their repositories, and the bytes of its own still to come,
/// which only its line's estimate reads (`estimate::fetching`). And the installs it waits on that another job builds (cl-1218):
/// each one's item and package, an install wait said as a download wait is.
#[derive(Clone, Debug, Default)]
pub(crate) struct Waits {
    pub on: Vec<String>,
    pub models: Vec<String>,
    pub left: u64,
    pub installs: Vec<(String, String)>,
    pub paused: Paused,
}

/// Others have its GPUs between two steps (cl-1707): the run's own, or those of all that was called for it and isn't over (cl-1729).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Paused {
    pub itself: bool,
    pub its_calls: bool,
}

impl Paused {
    pub(crate) fn any(self) -> bool {
        self.itself || self.its_calls
    }
}

impl Waits {
    /// It waits on the same downloads and installs as `other`, whatever bytes each has left.
    pub(crate) fn same(&self, other: &Waits) -> bool {
        self.on == other.on && self.models == other.models && self.installs == other.installs && self.paused == other.paused
    }

    /// `downloads`, `installs` and a pause as one, each as its own observer says it (`Engine::observe_waits`, `observe_install`,
    /// `observe_pause`); none once it waits on none.
    pub(crate) fn of(downloads: Option<Waits>, installs: Vec<(String, String)>, paused: Paused) -> Option<Waits> {
        match (downloads, installs.is_empty() && !paused.any()) {
            (None, true) => None,
            (downloads, _) => Some(Waits { installs, paused, ..downloads.unwrap_or_default() }),
        }
    }

    /// Its downloads alone, as their observer said them; none: it waits on none.
    pub(crate) fn downloads(&self) -> Option<Waits> {
        (!self.on.is_empty()).then(|| Waits { installs: vec![], paused: Paused::default(), ..self.clone() })
    }

    /// The progress detail they show over the run's own `detail`: its enclosing scope (what the stage is part of) and that it waits
    /// on them, by name, with no bytes of its own: they are the downloads'. An install it waits on says first: its weights come
    /// meanwhile (cl-966). Paused, it keeps its count of steps and its preview, but no step's time: none runs.
    pub(crate) fn over(&self, detail: &str) -> String {
        let mut own: Value = serde_json::from_str(detail).unwrap_or(Value::Null);
        let scoped = |own: &Value, label: String| match own["stage"].as_str().and_then(|stage| stage.rsplit_once(" / ")) {
            Some((scope, _)) => format!("{scope} / {label}"),
            None => label,
        };
        if self.paused.any() && self.installs.is_empty() && self.on.is_empty() {
            own["stage"] = scoped(&own, "paused".to_owned()).into();
            own["step_ms"] = 0.0.into();
            own["step_steady_ms"] = 0.0.into();
            return own.to_string();
        }
        let packages: Vec<String> = self.installs.iter().map(|(_, package)| package.clone()).collect();
        let label = match packages.is_empty() {
            true => format!("waiting for {} to download", said(&self.models)),
            false => format!("waiting for {} to install", said(&packages)),
        };
        let stage = scoped(&own, label);
        let on: Vec<&String> = self.installs.iter().map(|(on, _)| on).chain(&self.on).collect();
        serde_json::json!({"stage": stage, "waiting_on": on, "bytes_left": self.left, "step_ms": 0.0}).to_string()
    }
}

/// Repositories and packages as a run's stage names them: `minimax-h3`, `minimax-h3 and qwen3-vl`, `a, b and c`.
fn said(models: &[String]) -> String {
    let names: Vec<&str> = models.iter().map(|model| model.trim_end_matches('/').rsplit('/').next().unwrap_or(model)).collect();
    match names.split_last() {
        Some((last, [])) => (*last).to_owned(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
        None => "its models".to_owned(),
    }
}

impl ProgressSnapshot {
    /// `on` and `count` of the observation of `record`, as its journal has it, that comes after `held`.
    pub(crate) fn next(record: &Execution, held: Option<&Self>) -> (u64, u64) {
        (record.base(), held.map_or(1, |held| held.count.saturating_add(1)))
    }

    /// What's shown of a run in line once it's bound, as `record` says: what it still waits on, over its own detail.
    pub(crate) fn bound(self, record: &Execution) -> Option<Self> {
        let (on, count) = Self::next(record, Some(&self));
        let (arriving, own) = self.waits.filter(|_| record.state == State::Queued)?;
        Some(Self {
            completed_units: record.completed_units,
            detail: arriving.over(&own),
            waiting: record.waiting.clone(),
            place: record.place,
            waits: Some((arriving, own)),
            on,
            count,
            at_ms: timestamp().max(0) as u64,
        })
    }

    /// It says nothing any more, but the run's next observation is counted after these.
    pub(crate) fn silence(&mut self) {
        (self.detail, self.waiting, self.place, self.waits) = (String::new(), None, None, None);
        self.count = self.count.saturating_add(1);
    }

    pub(crate) fn overlay(&self, record: &mut Execution) -> bool {
        if self.completed_units < record.completed_units {
            return false;
        }
        if self.on != record.base() {
            // The record has changed since: its width, its needs, a fetch that ended. That takes back nothing a run at work has said.
            if !matches!(record.state, State::Starting | State::Running) || self.waiting.is_some() {
                return false;
            }
            let new = self.completed_units > record.completed_units || !self.detail.is_empty() && record.progress.as_ref() != Some(&self.detail);
            if new {
                record.completed_units = self.completed_units;
                record.progress = Some(self.detail.clone()).filter(|detail| !detail.is_empty()).or(record.progress.take());
                record.progress_at_ms = self.at_ms;
            }
            record.observed_at(self.count);
            return new;
        }
        record.completed_units = self.completed_units;
        if !self.detail.is_empty() {
            record.progress = Some(self.detail.clone());
        }
        record.waiting = self.waiting.clone();
        record.place = self.place;
        record.observed_at(self.count);
        record.progress_at_ms = self.at_ms;
        true
    }
}

pub(crate) struct Journal {
    connection: Connection,
    workspace_id: String,
    /// Which of its commits are on disk: SQLite syncs none itself (`Engine::with_journal` waits for those that count). On an
    /// ephemeral disk (a pod's overlay, which ends with the pod) and in memory none need be.
    durable: std::sync::Arc<platform::durable::Durable>,
    /// True in zero-trace mode where the journal lives exclusively in shared in-memory SQLite.
    in_memory: bool,
    /// What its runs' histories have yet to take.
    records: std::sync::Arc<crate::run_table::Records>,
    /// The runs here that ended and whose outcome isn't written yet (`said`), each with its project.
    unsaid: std::collections::HashMap<String, String>,
    /// The highest id a run was given, written or not (`insert`).
    last_id: std::cell::Cell<i64>,
    /// Its WAL, emptied once a retirement deletes a project's rows (cl-984). Its status reader's too.
    wal: std::sync::Arc<platform::durable::wal::Wal>,
}

/// Result of purging one or more executions (or releasing terminal inputs / expired leases) from the journal.
#[derive(Clone, Debug, Default)]
pub(crate) struct PurgedExecution {
    pub execution_ids: Vec<String>,
    pub candidate_objects: Vec<tensorfs::format::ObjectRef>,
    pub owned_uses: Vec<String>,
    /// What was held for reuse and went too, by signer and computation.
    pub memos: Vec<(String, String)>,
    pub purged: bool,
}

/// One persisted remote artifact lease row (`artifact_leases`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ArtifactLeaseRow {
    pub id: String,
    pub actor: String,
    pub sha256: String,
    pub length: u64,
    pub expires_at_ms: i64,
}

/// Outcome of deleting a lease by ID for an actor.
#[derive(Clone, Debug)]
pub(crate) enum DeleteLeaseOutcome {
    NotFound,
    Forbidden,
    Deleted {
        sha256: String,
        purged: PurgedExecution,
        native_candidates: Vec<(String, String, tensorfs::format::ObjectRef, String)>,
    },
}

/// The record layout this machine writes. A newer journal still opens: unknown fields are
/// ignored and rows it cannot read are skipped, never a refusal of the whole journal.
/// 2: a plan may be kept in memory only (`ahead::Lists::unwritten`).
pub(crate) const JOURNAL_FORMAT: u32 = 2;
const FILE: &str = "executions.sqlite3";
/// One unreadable row (written by a newer machine, or damaged) must not hide every other run.
fn readable(rows: Vec<String>) -> Vec<Execution> {
    rows.into_iter()
        .filter_map(|row| match decoded_execution(&row) {
            Ok(record) => Some(record),
            Err(error) if private_journal::lacks(&error) => None,
            Err(error) => {
                tracing::warn!("journal: skipping an unreadable execution row: {}", crate::private_io::kind(&error));
                None
            }
        })
        .collect()
}

pub(crate) fn db_error(error: impl std::fmt::Display + 'static) -> io::Error {
    if let Some(error) = (&error as &dyn std::any::Any).downcast_ref::<serde_json::Error>() {
        return io::Error::other(executor_api::misread(error));
    }
    use rusqlite::ErrorCode::{CannotOpen, DatabaseBusy, DatabaseLocked, DiskFull, FileLockingProtocolFailed, SystemIoFailure};
    let any = &error as &dyn std::any::Any;
    let sqlite = any.downcast_ref::<rusqlite::Error>().and_then(rusqlite::Error::sqlite_error);
    let why = sqlite.and_then(|error| match error.code {
        DiskFull => Some(FULL),
        DatabaseBusy | DatabaseLocked | FileLockingProtocolFailed => Some(HELD),
        CannotOpen | SystemIoFailure => Some(FAILING),
        _ => None,
    });
    let misread = any.downcast_ref::<serde_json::Error>().map(executor_api::misread);
    let open = (any.downcast_ref::<&'static str>().map(|text| (*text).to_owned()))
        .or_else(|| sqlite.map(|error| format!("SQLite error {}", error.extended_code)))
        .or_else(|| misread.clone())
        .or_else(|| any.downcast_ref::<io::Error>().and_then(openly));
    io::Error::other(Unrecorded { said: misread.unwrap_or_else(|| error.to_string()), why, open })
}
/// What the journal or a project's records couldn't do.
#[derive(Clone, Debug)]
struct Unrecorded {
    said: String,
    /// What a run that waits for it waits for, in a person's words: another program holds the records, or their disk is full or
    /// failing. The same write may work later.
    why: Option<&'static str>,
    /// What any log may say of it: a number or words of our own, nothing of a project's.
    open: Option<String>,
}
const HELD: &str = "waiting for another program, which has this machine's records open";
const FULL: &str = "waiting for room: the disk is full";
const FAILING: &str = "waiting for the disk, which can't be written to now. If it stays so though the disk is all right again, restart Cozy";
impl std::fmt::Display for Unrecorded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.said)
    }
}
impl std::error::Error for Unrecorded {}
/// `error`, said again.
pub(crate) fn again(error: &io::Error) -> io::Error {
    if let Some(unrecorded) = error.get_ref().and_then(|error| error.downcast_ref::<Unrecorded>()) {
        return io::Error::new(error.kind(), unrecorded.clone());
    }
    crate::project_objects::held_again(error).or_else(|| crate::private_io::silent_again(error)).unwrap_or_else(|| io::Error::new(error.kind(), error.to_string()))
}
pub(crate) fn unwritten(error: &io::Error) -> bool {
    waits_for(error).is_some()
}
/// What a run waits for whose write was refused with `error`, if the same write may work later.
pub(crate) fn waits_for(error: &io::Error) -> Option<&'static str> {
    match crate::project_objects::held_by(error) {
        Some(crate::project_objects::Held::Records) => return Some("waiting for another program, which has this project's records open"),
        Some(crate::project_objects::Held::Objects) => return Some("waiting for what still has this project's files open"),
        None => {}
    }
    error.get_ref()?.downcast_ref::<Unrecorded>()?.why
}
/// What any log may say of `error` beside its kind.
pub(crate) fn openly(error: &io::Error) -> Option<String> {
    match error.raw_os_error() {
        Some(code) => Some(format!("os error {code}")),
        None => error.get_ref()?.downcast_ref::<Unrecorded>()?.open.clone(),
    }
}
/// The error of a write that did not reach the journal's file.
pub(crate) fn not_written(error: &io::Error) -> io::Error {
    let why = if error.kind() == io::ErrorKind::StorageFull { FULL } else { FAILING };
    io::Error::other(Unrecorded { said: error.to_string(), why: Some(why), open: openly(error) })
}
/// Keeps the first error of a pass that goes on past it, naming the run; one that may pass by itself goes before one that won't. That its project
/// closed meanwhile stays recognizable (`downcast_locked`), and any other error goes before it.
pub(crate) fn missed(first: &mut Option<io::Error>, id: &str, error: &io::Error) {
    use crate::sealed_vault::{downcast_locked, locked_io_error};
    match (first.as_ref(), downcast_locked(error)) {
        (None, Some(locked)) => *first = Some(locked_io_error(&locked.scope)),
        (Some(_), Some(_)) => {}
        (kept, None) if kept.is_none_or(|kept| downcast_locked(kept).is_some() || unwritten(error) && !unwritten(kept)) => {
            *first = Some(said_of(format_args!("run {id}"), error));
        }
        _ => {}
    }
}
/// `error`, said of `what`: one that may pass by itself still.
pub(crate) fn said_of(what: impl std::fmt::Display, error: &io::Error) -> io::Error {
    io::Error::other(Unrecorded { said: format!("{what}: {error}"), why: waits_for(error), open: openly(error) })
}
fn encoded(value: &impl Serialize) -> io::Result<String> {
    serde_json::to_string(value).map_err(db_error)
}
/// A project run's caller id as the machine's columns keep it (cl-984): digested with its project, so the machine's journal
/// never holds a project's run identities; an unscoped run's is its own.
pub(crate) fn stored_id(scope: Option<&api::machine::LocalPrivateStorage>, id: &str) -> String {
    match scope {
        Some(scope) => format!("p:{}", tensorfs::sha256::hex_digest(format!("{}\0{id}", scope.project_id).as_bytes())),
        None => id.to_owned(),
    }
}
fn invocation_index(invocation: &Invocation) -> io::Result<String> {
    if invocation.local_private.is_none() { return encoded(invocation); }
    encoded(&serde_json::json!({
        "generation": invocation.generation, "degree": invocation.degree, "widths": invocation.widths,
        "parent": invocation.parent, "root": invocation.root, "family": invocation.family,
        "prepares": invocation.prepares, "local_private": invocation.local_private.as_ref().map(crate::private_io::unplaced),
    }))
}
fn execution_context(id: &str) -> String { format!("execution:{id}") }
fn payload_context(id: &str, slot: &str) -> String { format!("execution:{id}:{slot}") }
/// Where a run stands. Of a project's run only its row here says it, so changing it asks nothing of the project's folder (cl-1529);
/// what the run is and what it made is in the payload the row names. An earlier build's row lacks some: its payload still says those.
pub(crate) const STANDS: [&str; 14] = [
    "state", "revision", "revision_ceiling", "history", "attempt", "waiting_reason", "process", "width", "starting_at_ms", "started_at_ms",
    "finished_at_ms", "running_revision", "executed_ms", "executor",
];
/// How far a run says it is: as of the last change of its payload, and no change of it by itself.
const TOLD: [&str; 3] = ["completed_units", "progress", "progress_at_ms"];
type Fields = serde_json::Map<String, Value>;

/// `record`'s payload, and where it stands.
fn parted(record: &Execution) -> io::Result<(Fields, Fields)> {
    let Value::Object(mut body) = serde_json::to_value(record).map_err(db_error)? else { return Err(db_error("an execution is no object")) };
    let stands = STANDS.iter().filter_map(|field| body.remove_entry(*field)).collect();
    Ok((body, stands))
}

/// The payload a row names and what it says, so that the next row names it too if nothing it says has changed.
struct Named {
    pointer: String,
    body: Fields,
}

impl Named {
    fn says(&self, body: &Fields) -> bool {
        let said = |body: &Fields| body.iter().filter(|(field, _)| !TOLD.contains(&field.as_str())).map(|(field, value)| (field.clone(), value.clone())).collect::<Fields>();
        said(&self.body) == said(body)
    }
}

fn encoded_execution(record: &Execution, was: Option<Named>) -> io::Result<String> {
    let Some(scope) = &record.invocation.local_private else { return encoded(record); };
    let (body, mut row) = parted(record)?;
    let pointer = match was.filter(|was| was.says(&body)) {
        Some(was) => was.pointer,
        None => {
            let (context, body) = (execution_context(&record.id), encoded(&body)?);
            let pointer = match record.state.terminal() {
                true => private_journal::write(Some(scope), &context, body.as_bytes())?,
                false => private_journal::write_unfinished(scope, &context, body.as_bytes())?,
            };
            String::from_utf8(pointer).map_err(db_error)?
        }
    };
    // Global SQL reads these scalars. A row is no Execution: `decoded_execution` makes one of it and its payload.
    let invocation: Value = serde_json::from_str(&invocation_index(&record.invocation)?).map_err(db_error)?;
    let rest = [("id", record.id.clone().into()), ("accepted_at_ms", record.accepted_at_ms.into()), ("invocation", invocation), ("_private_payload", pointer.into())];
    row.extend(rest.map(|(field, value): (&str, Value)| (field.to_owned(), value)));
    encoded(&row)
}
fn decoded_execution(value: &str) -> io::Result<Execution> {
    decoded_naming(value).map(|(record, _)| record)
}
/// The run of a row, and the payload it names, if it was read from that.
fn decoded_naming(value: &str) -> io::Result<(Execution, Option<Named>)> {
    let row: Value = serde_json::from_str(value).map_err(db_error)?;
    let Some(pointer) = row.get("_private_payload") else {
        let record: Execution = serde_json::from_value(row).map_err(db_error)?;
        if record.invocation.local_private.is_some() {
            return Err(db_error("a private execution has an unprotected global record"));
        }
        return Ok((record, None));
    };
    let id = row.get("id").and_then(Value::as_str).ok_or_else(|| db_error("private execution index has no id"))?;
    let pointer = pointer.as_str().ok_or_else(|| db_error("private execution reference is invalid"))?;
    let (bytes, named) = private_journal::newest(&execution_context(id), pointer.as_bytes())?;
    let mut body: Fields = serde_json::from_slice(&bytes).map_err(|_| db_error("private execution payload cannot be decoded"))?;
    // A power loss may take a payload whose row stays: then an earlier one of the same run is read, never another run's.
    if !named && row["accepted_at_ms"] != body.get("accepted_at_ms").cloned().unwrap_or_default() {
        return Err(io::Error::new(io::ErrorKind::NotFound, "private execution payload was lost with the power"));
    }
    body.extend(STANDS.iter().filter_map(|field| Some(((*field).to_owned(), row.get(*field)?.clone()))));
    let record: Execution = serde_json::from_value(Value::Object(body)).map_err(|_| db_error("private execution payload cannot be decoded"))?;
    let indexed: Option<api::machine::LocalPrivateStorage> = serde_json::from_value(row["invocation"]["local_private"].clone()).map_err(|_| db_error("private execution scope index is invalid"))?;
    let placed = record.invocation.local_private.as_ref().map(crate::private_io::unplaced);
    if record.id != id || placed.is_none() || placed != indexed.as_ref().map(crate::private_io::unplaced) {
        return Err(db_error("private execution scope or identity differs from its index"));
    }
    let was = named.then(|| parted(&record)).transpose()?.map(|(body, _)| Named { pointer: pointer.to_owned(), body });
    Ok((record, was))
}

/// Whether a completed execution is an internal/ephemeral run whose outputs must never block
/// `cozy machine end` (`cl-1374`, `cl-1499`).
///
/// Resolved declaratively from [`api::builtins::entrypoint_capabilities`] (`ephemeral_outputs`),
/// falling back to `entrypoint == "quantize"` for non-builtin packages.
pub(crate) fn is_ephemeral_execution(exec: &Execution) -> bool {
    api::builtins::entrypoint_capabilities(&exec.invocation.package, &exec.invocation.entrypoint)
        .map_or_else(
            || exec.invocation.entrypoint == "quantize",
            |caps| caps.ephemeral_outputs,
        )
}
fn private_scope(conn: &Connection, id: &str) -> io::Result<Option<api::machine::LocalPrivateStorage>> {
    let invocation: String = conn.query_row("SELECT invocation FROM executions WHERE id=?1", [id], |row| row.get(0)).map_err(db_error)?;
    let value: Value = serde_json::from_str(&invocation).map_err(db_error)?;
    value.get("local_private").cloned().map(|scope| serde_json::from_value(scope).map_err(db_error)).transpose()
}
fn write_payload(conn: &Connection, id: &str, slot: &str, body: &[u8]) -> io::Result<Vec<u8>> {
    private_journal::write(private_scope(conn, id)?.as_ref(), &payload_context(id, slot), body)
}
fn read_payload(conn: &Connection, id: &str, slot: &str, body: &[u8]) -> io::Result<Vec<u8>> {
    private_journal::read(&payload_context(id, slot), body, private_scope(conn, id)?.is_some())
}

/// What an actor has installed, as the journal's rows: reading them is quick, and decoding them needs no journal, so no other
/// reader waits for that.
pub(crate) struct InstallationRows {
    actor: String,
    scoped: String,
    /// Owner, alias and record.
    rows: Vec<(String, String, String)>,
}

impl InstallationRows {
    pub(crate) fn decoded(self) -> Vec<Installation> {
        let Self { actor, scoped, rows } = self;
        let mut found = std::collections::BTreeMap::new();
        for (owner, alias, body) in rows {
            let body: Installation = match decoded_metadata(&body, &format!("installation:{actor}:{alias}")) {
                Ok(body) => body,
                Err(error) => {
                    tracing::warn!(
                        error = crate::private_io::kind(&error),
                        "skipping undecodable cached installation row"
                    );
                    continue;
                }
            };
            if scoped != actor && owner == actor && body.package.starts_with("local/") { continue; }
            found.insert(alias, body);
        }
        found.into_values().collect()
    }
}

fn metadata_actor(actor: &str) -> String {
    crate::private_io::resource_key(actor)
}
fn encoded_metadata(value: &impl Serialize, scope: Option<&api::machine::LocalPrivateStorage>, context: &str, mut index: Value) -> io::Result<String> {
    let Some(scope) = scope else { return encoded(value) };
    let pointer = private_journal::write(Some(scope), context, encoded(value)?.as_bytes())?;
    index["_private_payload"] = String::from_utf8(pointer).map_err(db_error)?.into();
    encoded(&index)
}
fn decoded_metadata<T: serde::de::DeserializeOwned>(value: &str, context: &str) -> io::Result<T> {
    let index: Value = serde_json::from_str(value).map_err(db_error)?;
    match index.get("_private_payload") {
        Some(pointer) => {
            let pointer = pointer.as_str().ok_or_else(|| db_error("invalid private metadata reference"))?;
            let bytes = private_journal::read_scoped(context, pointer.as_bytes())?;
            serde_json::from_slice(&bytes).map_err(|_| db_error("private metadata cannot be decoded"))
        }
        None => serde_json::from_value(index).map_err(db_error),
    }
}

fn now() -> std::time::Duration {
    private_journal::now().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default())
}
/// Commits `tx`: every commit of rows that may name payloads in projects' folders is one of these (`recorded`).
fn commit(tx: rusqlite::Transaction<'_>) -> io::Result<()> {
    recorded(|| tx.commit())
}
/// `write`, a commit or a single statement, once what its rows name is in projects' folders (`private_journal::unit`).
fn recorded<T>(write: impl FnOnce() -> rusqlite::Result<T>) -> io::Result<T> {
    private_journal::naming()?;
    let done = write().map_err(db_error);
    // A failing disk may have the rows all the same, and the next start would read them: their payloads stay.
    let without = done.as_ref().is_err_and(|error| matches!(waits_for(error), Some(HELD | FULL)));
    private_journal::named(!without);
    done
}
fn timestamp() -> i64 {
    now().as_millis().min(i64::MAX as u128) as i64
}

fn init_schema(connection: &Connection) -> io::Result<String> {
    connection
        .execute_batch(
            "CREATE TABLE IF NOT EXISTS executions (
              id INTEGER PRIMARY KEY AUTOINCREMENT, idempotency_key TEXT NOT NULL UNIQUE,
              invocation TEXT NOT NULL, record TEXT NOT NULL, state TEXT NOT NULL,
              updated_ms INTEGER NOT NULL, actor TEXT, request_id TEXT, submission_id TEXT);
            CREATE INDEX IF NOT EXISTS executions_nonterminal ON executions(id)
              WHERE state IN ('queued','starting','running');
            CREATE INDEX IF NOT EXISTS executions_active ON executions(id)
              WHERE state IN ('starting','running');
            CREATE INDEX IF NOT EXISTS executions_ready ON executions(id)
              WHERE state='queued' AND json_extract(record,'$.waiting_reason') IS NULL;
            CREATE INDEX IF NOT EXISTS executions_updated ON executions(updated_ms);",
        )
        .map_err(db_error)?;
    connection.execute_batch("BEGIN; CREATE TABLE IF NOT EXISTS machine_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS update_run_ids(actor TEXT NOT NULL,id TEXT NOT NULL,PRIMARY KEY(actor,id));
            CREATE TABLE IF NOT EXISTS warm_sets(actor TEXT NOT NULL,position INTEGER NOT NULL,record TEXT NOT NULL,PRIMARY KEY(actor,position));
            CREATE TABLE IF NOT EXISTS public_terminals(execution INTEGER PRIMARY KEY REFERENCES executions(id),outcome BLOB NOT NULL,events BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS run_products(execution INTEGER NOT NULL REFERENCES executions(id),sequence INTEGER NOT NULL,at_ms INTEGER NOT NULL,product BLOB NOT NULL,PRIMARY KEY(execution,sequence));
            CREATE TABLE IF NOT EXISTS run_measurements(execution INTEGER PRIMARY KEY REFERENCES executions(id),measurements BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS run_logs(execution INTEGER NOT NULL REFERENCES executions(id),sequence INTEGER NOT NULL,at_ms INTEGER NOT NULL,record BLOB NOT NULL,PRIMARY KEY(execution,sequence));
            CREATE TABLE IF NOT EXISTS attention_applied(execution INTEGER PRIMARY KEY REFERENCES executions(id));
            CREATE TABLE IF NOT EXISTS run_log_lengths(execution INTEGER NOT NULL,sequence INTEGER NOT NULL,length INTEGER NOT NULL,PRIMARY KEY(execution,sequence));
            CREATE TABLE IF NOT EXISTS package_log_dropped(execution INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS run_calls(execution INTEGER NOT NULL REFERENCES executions(id),sequence INTEGER NOT NULL,at_ms INTEGER NOT NULL,call TEXT NOT NULL,record BLOB NOT NULL,PRIMARY KEY(execution,sequence),UNIQUE(execution,call));
            CREATE TABLE IF NOT EXISTS native_outputs(actor TEXT NOT NULL,owner TEXT NOT NULL,source BLOB NOT NULL,PRIMARY KEY(actor,owner));
            CREATE TABLE IF NOT EXISTS run_native_outputs(execution INTEGER NOT NULL REFERENCES executions(id),actor TEXT NOT NULL,owner TEXT NOT NULL,PRIMARY KEY(execution,actor,owner));
            CREATE TABLE IF NOT EXISTS triage(execution INTEGER PRIMARY KEY REFERENCES executions(id),record TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS objects(actor TEXT NOT NULL,sha256 TEXT NOT NULL,length INTEGER NOT NULL,client_sealed INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(actor,sha256));
            CREATE TABLE IF NOT EXISTS object_uses(sha256 TEXT PRIMARY KEY,length INTEGER NOT NULL,used_ms INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS run_objects(execution INTEGER NOT NULL REFERENCES executions(id),sha256 TEXT NOT NULL,length INTEGER NOT NULL,PRIMARY KEY(execution,sha256));
            CREATE INDEX IF NOT EXISTS run_objects_digest ON run_objects(sha256);
            CREATE TABLE IF NOT EXISTS run_specs(execution INTEGER PRIMARY KEY REFERENCES executions(id),spec BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS root_times(execution INTEGER PRIMARY KEY REFERENCES executions(id),function TEXT NOT NULL,width INTEGER NOT NULL,size TEXT NOT NULL,ms INTEGER NOT NULL,load_ms INTEGER NOT NULL,memory_limit_bytes INTEGER NOT NULL DEFAULT 0);
            CREATE INDEX IF NOT EXISTS root_times_function ON root_times(function,execution);
            CREATE TABLE IF NOT EXISTS cold_times(execution INTEGER PRIMARY KEY REFERENCES executions(id));
            CREATE TABLE IF NOT EXISTS function_reads(function TEXT NOT NULL,checkpoint TEXT NOT NULL,model TEXT NOT NULL,components TEXT NOT NULL,bytes INTEGER NOT NULL,PRIMARY KEY(function,checkpoint));
            CREATE TABLE IF NOT EXISTS held_memos(actor TEXT NOT NULL,computation TEXT NOT NULL,record BLOB NOT NULL,used_ms INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(actor,computation));
            CREATE TABLE IF NOT EXISTS held_memo_objects(actor TEXT NOT NULL,computation TEXT NOT NULL,sha256 TEXT NOT NULL,PRIMARY KEY(actor,computation,sha256));
            CREATE INDEX IF NOT EXISTS held_memo_objects_digest ON held_memo_objects(sha256);
            CREATE TABLE IF NOT EXISTS artifact_leases(id TEXT PRIMARY KEY,actor TEXT NOT NULL,sha256 TEXT NOT NULL,length INTEGER NOT NULL,expires_at_ms INTEGER NOT NULL,created_at_ms INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS artifact_leases_sha256 ON artifact_leases(sha256);
            CREATE INDEX IF NOT EXISTS artifact_leases_expires ON artifact_leases(expires_at_ms);
            CREATE TABLE IF NOT EXISTS saved_outputs(actor TEXT NOT NULL,sha256 TEXT NOT NULL,run_id TEXT NOT NULL DEFAULT '',output TEXT NOT NULL DEFAULT '',saved_at_ms INTEGER NOT NULL,PRIMARY KEY(actor,sha256));
            CREATE INDEX IF NOT EXISTS saved_outputs_sha256 ON saved_outputs(sha256);
            CREATE TABLE IF NOT EXISTS purges_owed(name TEXT PRIMARY KEY,length INTEGER);
            CREATE UNIQUE INDEX IF NOT EXISTS executions_actor_request ON executions(actor,request_id) WHERE actor IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS executions_actor_submission ON executions(actor,submission_id) WHERE actor IS NOT NULL;
            CREATE INDEX IF NOT EXISTS executions_actor_order ON executions(actor,id) WHERE actor IS NOT NULL; COMMIT;").map_err(db_error)?;
    connection.execute_batch(plans::TABLES).map_err(db_error)?;
    crate::project_objects::ensure_objects_client_sealed_column(connection)?;
    ensure_root_times_memory_limit_column(connection)?;
    let existing: Option<String> = connection
        .query_row(
            "SELECT value FROM machine_metadata WHERE key='workspace_id'",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(db_error)?;
    if existing.is_none() {
        connection
            .execute(
                "INSERT OR IGNORE INTO machine_metadata(key,value) VALUES('workspace_id',?1)",
                [crate::uuid::hyphenated()],
            )
            .map_err(db_error)?;
        // Born with `secure_delete`: no older copy of any row is in its free space (`compact`).
        connection
            .execute("INSERT OR IGNORE INTO machine_metadata(key,value) VALUES('secure_delete','1')", [])
            .map_err(db_error)?;
    }
    connection
        .execute(
            "INSERT OR IGNORE INTO machine_metadata(key,value) VALUES('journal_format',?1)",
            [JOURNAL_FORMAT.to_string()],
        )
        .map_err(db_error)?;
    let format: String = connection
        .query_row(
            "SELECT value FROM machine_metadata WHERE key='journal_format'",
            [],
            |row| row.get(0),
        )
        .map_err(db_error)?;
    if format
        .parse::<u32>()
        .map_or(true, |format| format > JOURNAL_FORMAT)
    {
        tracing::warn!(
            "journal: format {format} is newer than {JOURNAL_FORMAT}; reading what it can"
        );
    }
    connection
        .query_row(
            "SELECT value FROM machine_metadata WHERE key='workspace_id'",
            [],
            |row| row.get(0),
        )
        .map_err(db_error)
}

/// Every unfinished run's next revision passes each cursor an observer may hold (`REOPENED`): its end is never one already read. So does
/// the run's own, as what was observed of it is counted anew from there (`ProgressSnapshot::count`).
fn reopened(connection: &Connection) -> io::Result<()> {
    connection
        .execute(
            "UPDATE executions SET record=json_set(record,'$.revision_ceiling',COALESCE(json_extract(record,'$.revision_ceiling'),0)+?1,
                                                         '$.revision',COALESCE(json_extract(record,'$.revision_ceiling'),0)+?1)
             WHERE state NOT IN ('completed','failed','canceled')",
            [REOPENED],
        )
        .map(drop)
        .map_err(db_error)
}

/// A journal in memory, or one only read, whose commits need no flush.
fn unflushed() -> std::sync::Arc<platform::durable::Durable> {
    std::sync::Arc::new(platform::durable::Durable::for_path(std::path::PathBuf::new(), false))
}

fn owed_wal() -> std::sync::Arc<platform::durable::wal::Wal> {
    std::sync::Arc::new(platform::durable::wal::Wal::new("the machine journal"))
}

/// The tables with rows in a project's name (`private_io::resource_key`), and the column that has it.
const KEYED: [(&str, &str); 10] = [("installations", "actor"), ("preparations", "actor"), ("warm_sets", "actor"), ("resolutions", "actor"), ("native_outputs", "actor"),
    ("held_names", "name"), ("objects", "actor"), ("held_memos", "actor"), ("held_memo_objects", "actor"), ("update_run_ids", "actor")];
/// Those of them that only an earlier build wrote a project's rows in (`plans`).
const PLANS: [(&str, &str); 3] = [("resolutions", "actor"), ("held_names", "name"), ("preparations", "actor")];
/// An installation of a package that's in its encrypted project, whose row only an earlier build wrote here (`plans`).
const IN_PROJECT: &str = "json_extract(record,'$.in_project') IS NOT NULL";

/// A connection to the journal's file in `root`, which waits a moment for another's lock.
fn connect(root: &Path) -> io::Result<Connection> {
    platform::durable::sealed::open(&root.join(FILE), rusqlite::OpenFlags::default(), std::time::Duration::from_secs(5)).map_err(db_error)
}

impl Journal {
    /// What its writes so far wait on to be on disk (`Durable::wait`): those of a step that failed or that nobody waited for too.
    pub(crate) fn committed(&self) -> (std::sync::Arc<platform::durable::Durable>, u64) {
        (self.durable.clone(), self.durable.committed_at(self.changes()))
    }
    /// How many rows it wrote since it was opened.
    pub(crate) fn changes(&self) -> u64 {
        self.connection.total_changes()
    }

    pub(crate) fn open(root: &Path) -> io::Result<Self> {
        fs::create_dir_all(root)?;
        let connection = connect(root)?;
        // It holds runs' Hub capabilities (`run_specs`); its WAL and index take this mode too.
        platform::durable::set_mode(&root.join(FILE), 0o600)?;
        connection
            .execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON;")
            .map_err(db_error)?;
        // While the disk refuses it, a stop still reaches its run, and nothing that needs the disk counts as done.
        platform::durable::sealed::goes_on(&connection).map_err(db_error)?;
        // From here on: it also opens while the disk refuses it.
        let durable = platform::durable::Durable::on_disk(root.join(FILE));
        platform::durable::sealed::flushed_by(&connection, &durable).map_err(db_error)?;
        // What an earlier engine left counts as a commit then, which is waited for like any other.
        if durable.refused().is_some() { durable.committed(); }
        // What a torn log leaves beside it is no use to anybody, and would keep rows of a project that locks later (`retire_project`).
        for kept in platform::durable::torn::kept(&root.join(FILE)) {
            for file in [kept.database, kept.log] {
                if let Err(error) = fs::remove_file(file) { tracing::warn!("a damaged copy of the machine journal stays: {error}"); }
            }
        }
        let workspace_id = init_schema(&connection)?;
        reopened(&connection)?;
        platform::durable::sync_dir(root)?;
        Ok(Self {
            connection,
            workspace_id,
            durable: std::sync::Arc::new(durable),
            in_memory: false,
            records: Default::default(),
            unsaid: Default::default(),
            last_id: Default::default(),
            wal: owed_wal(),
        })
    }

    /// Unlinks any pre-existing on-disk SQLite journal files (`executions.sqlite3`, `-wal`, `-shm`,
    /// `-journal`) under `root` when starting in zero-trace in-memory mode (ignoring `NotFound`),
    /// so pods hot-swapped from an older worker image leave zero SQLite files on disk.
    pub(crate) fn remove_stale_disk_files(root: &Path) {
        for suffix in ["", "-wal", "-shm", "-journal"] {
            let path = root.join(format!("{FILE}{suffix}"));
            match fs::remove_file(&path) {
                Ok(()) => {
                    tracing::info!(
                        path = %path.display(),
                        "removed stale disk journal file on zero-trace startup"
                    );
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "failed removing stale disk journal file on zero-trace startup"
                    );
                }
            }
        }
    }

    /// Opens a standalone in-memory SQLite journal for an encrypted worker vault scope
    /// (`journal.sealed`), with `PRAGMA temp_store=MEMORY` so zero plaintext SQLite files ever
    /// touch disk.
    pub(crate) fn open_sealed_memory() -> io::Result<Self> {
        let connection = Connection::open_in_memory().map_err(db_error)?;
        connection
            .execute_batch(
                "PRAGMA temp_store=MEMORY; PRAGMA synchronous=OFF; PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON;",
            )
            .map_err(db_error)?;
        let workspace_id = init_schema(&connection)?;
        Ok(Self {
            connection,
            workspace_id,
            durable: unflushed(),
            in_memory: true,
            records: Default::default(),
            unsaid: Default::default(),
            last_id: Default::default(),
            wal: owed_wal(),
        })
    }

    /// Loads an in-memory SQLite journal from decrypted `journal.sealed` bytes using SQLite's
    /// `sqlite3_deserialize` (`read_only = false`, `FREEONCLOSE | RESIZEABLE`).
    pub(crate) fn open_from_serialized(bytes: &[u8]) -> io::Result<Self> {
        let mut connection = Connection::open_in_memory().map_err(db_error)?;
        connection
            .deserialize_read_exact(
                rusqlite::MAIN_DB,
                io::Cursor::new(bytes),
                bytes.len(),
                false,
            )
            .map_err(db_error)?;
        connection
            .execute_batch(
                "PRAGMA temp_store=MEMORY; PRAGMA synchronous=OFF; PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON;",
            )
            .map_err(db_error)?;
        let workspace_id = init_schema(&connection)?;
        reopened(&connection)?;
        Ok(Self {
            connection,
            workspace_id,
            durable: unflushed(),
            in_memory: true,
            records: Default::default(),
            unsaid: Default::default(),
            last_id: Default::default(),
            wal: owed_wal(),
        })
    }

    /// Serializes the in-memory SQLite database (`MAIN_DB`) to a contiguous byte buffer for
    /// `CZVB1` sealing into `journal.sealed`.
    pub(crate) fn serialize_db(&mut self) -> io::Result<rusqlite::serialize::Data<'_>> {
        self.connection.serialize(rusqlite::MAIN_DB).map_err(db_error)
    }

    /// Whether a run is on its way that began, and not only in line.
    pub(crate) fn has_started_runs(&self) -> io::Result<bool> {
        let found = "SELECT EXISTS(SELECT 1 FROM executions WHERE state NOT IN ('completed','failed','canceled','queued'))";
        self.connection.query_row(found, [], |row| row.get(0)).map_err(db_error)
    }

    /// Whether any execution in this journal is still non-terminal (`queued`/`starting`/`running`).
    pub(crate) fn has_nonterminal_runs(&self) -> io::Result<bool> {
        self.connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM executions WHERE state NOT IN ('completed','failed','canceled'))",
                [],
                |row| row.get(0),
            )
            .map_err(db_error)
    }

    /// Records durably saved output marks (`POST /v1/outputs/saved`) so disk-pressure reclaim may
    /// evict saved outputs while never evicting unsaved outputs.
    pub(crate) fn mark_outputs_saved(
        &mut self,
        actor: &str,
        marks: &[(String, String, String)],
        now_ms: i64,
    ) -> io::Result<usize> {
        if marks.is_empty() {
            return Ok(0);
        }
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        let mut count = 0usize;
        for (sha256, run_id, output) in marks {
            // A run that was deleted meanwhile leaves none.
            let stored = stored_id(crate::private_io::current().as_ref(), run_id);
            count += tx.execute(
                "INSERT INTO saved_outputs(actor,sha256,run_id,output,saved_at_ms) \
                 SELECT ?1,?2,?3,?4,?5 WHERE ?3='' OR EXISTS(SELECT 1 FROM executions WHERE actor IS NOT NULL AND request_id=?6) \
                 ON CONFLICT(actor,sha256) DO UPDATE SET run_id=excluded.run_id, output=excluded.output, saved_at_ms=excluded.saved_at_ms",
                params![actor, sha256, run_id, output, now_ms, stored],
            )
            .map_err(db_error)?;
        }
        commit(tx)?;
        Ok(count)
    }

    /// Whether `sha256` has been marked durably saved by any client via `POST /v1/outputs/saved`.
    pub(crate) fn is_output_saved(&self, sha256: &str) -> io::Result<bool> {
        self.connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM saved_outputs WHERE sha256=?1)",
                [sha256],
                |row| row.get(0),
            )
            .map_err(db_error)
    }

    /// Returns all output artifact SHA-256 hex digests produced by completed runs owned by `actor`.
    pub(crate) fn actor_output_digests(
        &self,
        actor: &str,
    ) -> io::Result<std::collections::HashSet<String>> {
        let project = crate::private_io::current().map(|scope| scope.project_id);
        let mut digests = std::collections::HashSet::new();
        let mut stmt = self
            .connection
            .prepare("SELECT id, record FROM executions WHERE state='completed' AND json_extract(invocation,'$.local_private.project_id') IS ?1")
            .map_err(db_error)?;
        let rows = stmt
            .query_map([project], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))
            .map_err(db_error)?;
        for row in rows {
            let (exec_row_id, raw) = row.map_err(db_error)?;
            let Ok(exec) = decoded_execution(&raw) else {
                continue;
            };
            let run_actor = exec
                .submission
                .as_ref()
                .map(|s| s.actor.as_str())
                .unwrap_or_default();
            if run_actor != actor {
                continue;
            }
            if let Some(result) = exec.result {
                for artifact in result.artifacts {
                    digests.insert(artifact.sha256);
                }
            }
            let mut prod_stmt = self
                .connection
                .prepare("SELECT product FROM run_products WHERE execution=?1 ORDER BY sequence")
                .map_err(db_error)?;
            let prod_rows = prod_stmt
                .query_map([exec_row_id], |r| r.get::<_, Vec<u8>>(0))
                .map_err(db_error)?;
            for prod in prod_rows {
                let blob = prod.map_err(db_error)?;
                if let Ok(product) = crate::stored::decode::<crate::stored::RunProduct>(&blob) {
                    if product.checkpoint.is_none() {
                        if let Some(content) = product.content {
                            digests.insert(tensorfs::sha256::hex(&content.digest));
                        }
                    }
                }
            }
        }
        Ok(digests)
    }

    /// The outputs (SHA-256) of the ended runs whose store this is (the current project's, else the machine's own) that no client has
    /// marked saved (`POST /v1/outputs/saved`), but for internal runs'. No clean-up may take one.
    pub(crate) fn unsaved_output_digests(&self) -> io::Result<std::collections::HashSet<String>> {
        let mut saved_by_actor = std::collections::HashSet::new();
        let mut saved_by_run = std::collections::HashSet::new();
        let mut saved_unscoped = std::collections::HashSet::new();
        let mut stmt = self.connection.prepare("SELECT actor, sha256, run_id FROM saved_outputs").map_err(db_error)?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?))).map_err(db_error)?;
        for row in rows {
            let (actor, sha256, run_id): (String, String, String) = row.map_err(db_error)?;
            if run_id.is_empty() {
                saved_unscoped.insert(sha256.clone());
            } else {
                saved_by_run.insert((run_id, sha256.clone()));
            }
            saved_by_actor.insert((actor, sha256));
        }
        let project = crate::private_io::current().map(|scope| scope.project_id);
        let mut unsaved = std::collections::HashSet::new();
        let mut stmt = self
            .connection
            .prepare("SELECT id, record FROM executions WHERE state='completed' AND json_extract(invocation,'$.local_private.project_id') IS ?1")
            .map_err(db_error)?;
        let rows = stmt.query_map([project], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))).map_err(db_error)?;
        for row in rows {
            let (exec_row_id, raw) = row.map_err(db_error)?;
            let Ok(exec) = decoded_execution(&raw) else { continue };
            if is_ephemeral_execution(&exec) {
                continue;
            }
            let actor = exec.submission.map(|s| s.actor).unwrap_or_default();
            let actor_key = crate::private_io::resource_key(&actor);
            let is_saved = |hex: &str| {
                saved_by_actor.contains(&(actor_key.clone(), hex.to_owned()))
                    || saved_by_actor.contains(&(actor.clone(), hex.to_owned()))
                    || saved_by_run.contains(&(exec.id.clone(), hex.to_owned()))
                    || saved_unscoped.contains(hex)
            };
            let artifacts = exec.result.into_iter().flat_map(|result| result.artifacts).map(|artifact| artifact.sha256);
            unsaved.extend(artifacts.filter(|hex| !is_saved(hex)));
            // Published outputs (`run_products`): the last of each (output, op, index), but no checkpoint, which isn't a client's download.
            let mut prod_stmt = self
                .connection
                .prepare("SELECT product FROM run_products WHERE execution=?1 ORDER BY sequence")
                .map_err(db_error)?;
            let prod_rows = prod_stmt.query_map([exec_row_id], |r| r.get::<_, Vec<u8>>(0)).map_err(db_error)?;
            let mut latest = std::collections::BTreeMap::new();
            for prod in prod_rows {
                if let Ok(product) = crate::stored::decode::<crate::stored::RunProduct>(&prod.map_err(db_error)?) {
                    latest.insert((product.output.clone(), product.op, product.index), product);
                }
            }
            let published = latest.into_values().filter(|product| product.checkpoint.is_none()).filter_map(|product| product.content);
            unsaved.extend(published.map(|content| tensorfs::sha256::hex(&content.digest)).filter(|hex| !is_saved(hex)));
        }
        Ok(unsaved)
    }

    /// Returns objects eligible for disk-pressure eviction ordered oldest-first (`used_ms ASC`),
    /// strictly excluding `protected` digests (unsaved outputs), objects referenced by
    /// non-terminal runs, and explicitly leased artifacts.
    pub(crate) fn evictable_objects(
        &self,
        protected: &std::collections::HashSet<String>,
    ) -> io::Result<Vec<tensorfs::format::ObjectRef>> {
        let mut stmt = self
            .connection
            .prepare(
                "SELECT u.sha256, u.length FROM object_uses u \
                 WHERE NOT EXISTS ( \
                     SELECT 1 FROM run_objects r JOIN executions e ON e.id=r.execution \
                     WHERE r.sha256=u.sha256 AND e.state NOT IN ('completed','failed','canceled') \
                 ) \
                   AND NOT EXISTS (SELECT 1 FROM artifact_leases l WHERE l.sha256=u.sha256) \
                 ORDER BY u.used_ms ASC",
            )
            .map_err(db_error)?;
        let rows = stmt
            .query_map([], |row| {
                Ok(tensorfs::format::ObjectRef {
                    sha256: row.get(0)?,
                    length: u64::try_from(row.get::<_, i64>(1)?).unwrap_or(0),
                })
            })
            .map_err(db_error)?;
        let mut out = Vec::new();
        for row in rows {
            let obj = row.map_err(db_error)?;
            if !protected.contains(&obj.sha256) {
                out.push(obj);
            }
        }
        Ok(out)
    }

    /// Drops journal references to an object evicted under disk pressure (caller unlinks file).
    pub(crate) fn evict_object_record(&mut self, sha256: &str) -> io::Result<()> {
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        tx.execute(
            "DELETE FROM run_objects WHERE sha256=?1 \
             AND execution IN (SELECT id FROM executions WHERE state IN ('completed','failed','canceled'))",
            [sha256],
        )
        .map_err(db_error)?;
        tx.execute("DELETE FROM objects WHERE sha256=?1", [sha256])
            .map_err(db_error)?;
        tx.execute("DELETE FROM object_uses WHERE sha256=?1", [sha256])
            .map_err(db_error)?;
        tx.execute("DELETE FROM saved_outputs WHERE sha256=?1", [sha256])
            .map_err(db_error)?;
        commit(tx)
    }

    /// Opens a shared in-memory SQLite journal (`file:cozy_engine_journal_<id>?mode=memory&cache=shared`)
    /// with `PRAGMA temp_store=MEMORY` so zero SQLite files (`executions.sqlite3`, `-wal`, `-shm`)
    /// ever touch disk. Used in remote zero-trace mode.
    #[cfg(test)]
    pub(crate) fn open_in_memory(uri: &str) -> io::Result<Self> {
        use rusqlite::OpenFlags;
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let connection = Connection::open_with_flags(uri, flags).map_err(db_error)?;
        connection
            .busy_timeout(std::time::Duration::from_secs(5))
            .map_err(db_error)?;
        connection
            .execute_batch("PRAGMA temp_store=MEMORY; PRAGMA synchronous=OFF; PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON;")
            .map_err(db_error)?;
        let workspace_id = init_schema(&connection)?;
        Ok(Self {
            connection,
            workspace_id,
            durable: unflushed(),
            in_memory: true,
            records: Default::default(),
            unsaid: Default::default(),
            last_id: Default::default(),
            wal: owed_wal(),
        })
    }

    /// Opens a reader connection attached to the same unique shared in-memory URI as [`Self::open_in_memory`].
    #[cfg(test)]
    pub(crate) fn open_reader_in_memory(uri: &str) -> io::Result<Self> {
        use rusqlite::OpenFlags;
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let connection = Connection::open_with_flags(uri, flags).map_err(db_error)?;
        connection
            .busy_timeout(std::time::Duration::from_secs(5))
            .map_err(db_error)?;
        connection
            .execute_batch("PRAGMA temp_store=MEMORY; PRAGMA read_uncommitted=ON;")
            .map_err(db_error)?;
        let workspace_id: String = connection
            .query_row(
                "SELECT value FROM machine_metadata WHERE key='workspace_id'",
                [],
                |row| row.get(0),
            )
            .map_err(db_error)?;
        Ok(Self {
            connection,
            workspace_id,
            durable: unflushed(),
            in_memory: true,
            records: Default::default(),
            unsaid: Default::default(),
            last_id: Default::default(),
            wal: owed_wal(),
        })
    }

    /// Whether run `id`'s record takes a write now, without waiting for a lock: found by a write that changes nothing.
    pub(crate) fn writable(&mut self, id: &str) -> io::Result<()> {
        self.at_once(|journal| journal.connection.execute("UPDATE executions SET state=state WHERE id=?1", [id]).map(drop).map_err(db_error))
    }
    /// `f`, without waiting for a lock that another program has.
    pub(crate) fn at_once<T>(&mut self, f: impl FnOnce(&mut Self) -> io::Result<T>) -> io::Result<T> {
        let wait: u64 = self.connection.pragma_query_value(None, "busy_timeout", |row| row.get(0)).map_err(db_error)?;
        self.connection.busy_timeout(std::time::Duration::ZERO).map_err(db_error)?;
        let done = f(self);
        self.connection.busy_timeout(std::time::Duration::from_millis(wait)).map_err(db_error)?;
        done
    }
    /// Its disk has room for 64 KiB more, or for all again.
    #[cfg(test)]
    pub(crate) fn full(&self, full: bool) -> io::Result<()> {
        let pages: i64 = self.connection.pragma_query_value(None, "page_count", |row| row.get(0)).map_err(db_error)?;
        self.connection.pragma_update_and_check(None, "max_page_count", if full { pages + 16 } else { 1 << 30 }, |_| Ok(())).map_err(db_error)
    }
    #[cfg(test)]
    pub(crate) fn give_up_after(&self, wait: std::time::Duration) -> io::Result<()> {
        self.connection.busy_timeout(wait).map_err(db_error)
    }

    /// The status reader's connection (cl-1202): a second, ordinary connection on `root`'s journal. In WAL mode it reads the last
    /// committed state while a commit waits for the disk, so Status and a run's state never wait on a writer. Every write is the
    /// writer's (`Engine::with_journal`); one misplaced here waits on the writer's lock like any second writer, as SQLite allows
    /// (cl-1225). Opened after `open`, which made the schema.
    pub(crate) fn open_reader(root: &Path, writer: &Self) -> io::Result<Self> {
        let connection = connect(root)?;
        let workspace_id: String = connection
            .query_row("SELECT value FROM machine_metadata WHERE key='workspace_id'", [], |row| row.get(0))
            .map_err(db_error)?;
        Ok(Self { connection, workspace_id, durable: unflushed(), in_memory: false, records: Default::default(), unsaid: Default::default(), last_id: Default::default(), wal: writer.wal.clone() })
    }

    /// A locking project leaves nothing here (cl-984): every row of its runs and every row its scope keyed goes, their
    /// pages overwritten and the WAL emptied. Its history is its own (Calcifer's project journal); its runs are idle.
    pub(crate) fn retire_project(&mut self, project_id: &str) -> io::Result<()> {
        let prefix = format!("local-private:{}:{}:", project_id.len(), project_id);
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_error)?;
        let ids: Vec<i64> = {
            let mut statement = tx.prepare("SELECT id FROM executions WHERE json_extract(invocation,'$.local_private.project_id')=?1").map_err(db_error)?;
            let rows = statement.query_map([project_id], |row| row.get(0)).map_err(db_error)?;
            rows.collect::<Result<_, _>>().map_err(db_error)?
        };
        // The digests its runs and signers named: their uses go too (cl-1031), where nothing else names them.
        let mut digests = std::collections::BTreeSet::new();
        for id in &ids {
            let (invocation, record): (String, String) = tx.query_row("SELECT invocation,record FROM executions WHERE id=?1", [id], |row| Ok((row.get(0)?, row.get(1)?))).map_err(db_error)?;
            for text in [invocation, record] {
                if let Ok(value) = serde_json::from_str::<Value>(&text) { named_digests(&value, &mut digests); }
            }
            let mut statement = tx.prepare("SELECT sha256 FROM run_objects WHERE execution=?1").map_err(db_error)?;
            for row in statement.query_map([id], |row| row.get::<_, String>(0)).map_err(db_error)? { digests.insert(row.map_err(db_error)?); }
        }
        {
            let mut statement = tx.prepare("SELECT sha256 FROM objects WHERE substr(actor,1,length(?1))=?1").map_err(db_error)?;
            for row in statement.query_map([&prefix], |row| row.get::<_, String>(0)).map_err(db_error)? { digests.insert(row.map_err(db_error)?); }
        }
        for id in ids {
            delete_execution(&tx, id)?;
        }
        for (table, column) in KEYED {
            tx.execute(&format!("DELETE FROM {table} WHERE substr({column},1,length(?1))=?1"), [&prefix]).map_err(db_error)?;
        }
        for sha256 in &digests {
            tx.execute("DELETE FROM object_uses WHERE sha256=?1 AND NOT EXISTS(SELECT 1 FROM run_objects WHERE sha256=?1)
                AND NOT EXISTS(SELECT 1 FROM objects WHERE sha256=?1) AND NOT EXISTS(SELECT 1 FROM held_memo_objects WHERE sha256=?1)", [sha256]).map_err(db_error)?;
        }
        commit(tx)?;
        // Its WAL is the engine's to empty, its status reader held off (`Engine::empty_wal`).
        self.rewrite_owed()
    }

    /// The journal is rewritten (`compact`) unless it says it was since its rows were last deleted without it.
    fn rewrite_owed(&self) -> io::Result<()> {
        let secure: bool = self.connection.query_row("SELECT EXISTS(SELECT 1 FROM machine_metadata WHERE key='secure_delete')", [], |row| row.get(0)).map_err(db_error)?;
        if !secure { self.compact() }
        Ok(())
    }

    /// Every project this names, with the folders of its runs here, if any (its views' roots), or their digests (`private_io::unplaced`).
    pub(crate) fn project_roots(&self) -> io::Result<std::collections::BTreeMap<String, std::collections::BTreeSet<std::path::PathBuf>>> {
        let mut statement = self.connection.prepare("SELECT DISTINCT json_extract(invocation,'$.local_private.project_id'), json_extract(invocation,'$.local_private.view_root')
            FROM executions WHERE json_extract(invocation,'$.local_private.project_id') IS NOT NULL").map_err(db_error)?;
        let rows = statement.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))).map_err(db_error)?;
        let mut projects: std::collections::BTreeMap<String, std::collections::BTreeSet<std::path::PathBuf>> = Default::default();
        for row in rows {
            let (project, root) = row.map_err(db_error)?;
            projects.entry(project).or_default().extend(root.map(std::path::PathBuf::from));
        }
        for project in self.keyed(&KEYED)? {
            projects.entry(project).or_default();
        }
        Ok(projects)
    }
    /// The projects in whose name `tables` have rows.
    fn keyed(&self, tables: &[(&str, &str)]) -> io::Result<std::collections::BTreeSet<String>> {
        let mut projects = std::collections::BTreeSet::new();
        for (table, column) in tables {
            let mut statement = self.connection.prepare(&format!("SELECT DISTINCT {column} FROM {table} WHERE {column}>='local-private:' AND {column}<'local-private;'")).map_err(db_error)?;
            for key in statement.query_map([], |row| row.get::<_, String>(0)).map_err(db_error)? {
                projects.extend(crate::private_io::keyed_by(&key.map_err(db_error)?).map(str::to_owned));
            }
        }
        Ok(projects)
    }

    /// The journal rewritten whole, its WAL emptied before and after: `secure_delete` zeroes a deleted cell, but not the older
    /// copies of its rows a build without it (0.24, 0.25) left in free space, which only a rewrite overwrites. Run after a
    /// retirement, and at the one start that erases an earlier build's list items (`forget_lists`); atomic (a crash leaves the
    /// journal as it was); its scratch copy stays in RAM. Once done,
    /// the journal holds no such copy and a lock's retirement no longer rewrites it.
    fn compact(&self) {
        if self.in_memory {
            return;
        }
        self.empty_wal();
        match self.connection.execute_batch("PRAGMA temp_store=MEMORY; VACUUM; INSERT OR REPLACE INTO machine_metadata(key,value) VALUES('secure_delete','1');") {
            Ok(()) => {}
            Err(error) => tracing::warn!("the machine journal could not be rewritten after a retirement: {error}"),
        }
        self.empty_wal();
    }

    /// The WAL emptied (`platform::durable::wal`): no page image it held outlives this, or the emptying is owed to the next
    /// write. False while a reader holds an older snapshot or a write is in flight.
    pub(crate) fn empty_wal(&self) -> bool {
        if self.in_memory {
            return true;
        }
        self.wal.empty(&self.connection)
    }

    /// Whether this write should retry the WAL's owed emptying now, taking the retry: the first write after it became owed, then
    /// one a second at most (`Wal::retry`).
    pub(crate) fn wal_retry(&self) -> bool {
        self.wal.retry()
    }

    pub(crate) fn workspace_id(&self) -> &str {
        &self.workspace_id
    }

    /// Public scheduler metadata only: locking does not need to deserialize private requests.
    pub(crate) fn private_descriptor(&self, id: &str) -> io::Result<Option<api::machine::LocalPrivateStorage>> {
        private_scope(&self.connection, id)
    }

    /// Project `project_id`'s runs not settled.
    pub(crate) fn private_active_ids(&self, project_id: &str) -> io::Result<Vec<String>> {
        let mut statement = self.connection.prepare("SELECT id FROM executions WHERE state IN ('queued','starting','running') AND json_extract(invocation,'$.local_private.project_id')=?1").map_err(db_error)?;
        let rows = statement.query_map([project_id], |row| row.get::<_, i64>(0)).map_err(db_error)?;
        rows.map(|row| row.map(|id| id.to_string()).map_err(db_error)).collect()
    }

    /// The records of `project_id`'s unfinished runs, each by its context, as its row names it.
    pub(crate) fn unfinished_records(&self, project_id: &str) -> io::Result<Vec<(String, Vec<u8>)>> {
        let mut statement = self.connection.prepare("SELECT id, json_extract(record,'$._private_payload') FROM executions WHERE state IN ('queued','starting','running') AND json_extract(invocation,'$.local_private.project_id')=?1 AND json_extract(record,'$._private_payload') IS NOT NULL").map_err(db_error)?;
        let rows = statement.query_map([project_id], |row| Ok((execution_context(&row.get::<_, i64>(0)?.to_string()), row.get::<_, String>(1)?.into_bytes()))).map_err(db_error)?;
        rows.collect::<Result<_, _>>().map_err(db_error)
    }

    /// The runs of project `of` (None: outside any) that a process may still run.
    pub(crate) fn active_ids(&self, of: Option<&str>) -> io::Result<Vec<String>> {
        let mut find = self.connection
            .prepare("SELECT id FROM executions WHERE state IN ('starting','running') AND json_extract(invocation,'$.local_private.project_id') IS ?1 ORDER BY id")
            .map_err(db_error)?;
        let ids = find.query_map([of], |row| row.get::<_, i64>(0)).map_err(db_error)?;
        ids.map(|id| id.map(|id| id.to_string()).map_err(db_error)).collect()
    }
    /// Where run `id` stands, which its row alone says.
    pub(crate) fn state(&self, id: &str) -> io::Result<State> {
        let state: Option<String> = self.connection.query_row("SELECT state FROM executions WHERE id=?1", [id], |row| row.get(0)).optional().map_err(db_error)?;
        let state = state.ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "this machine has no such run"))?;
        serde_json::from_value(state.into()).map_err(db_error)
    }
    pub(crate) fn private_active(&self, project_id: &str) -> io::Result<bool> {
        self.connection.query_row("SELECT EXISTS(SELECT 1 FROM executions WHERE state IN ('queued','starting','running') AND json_extract(invocation,'$.local_private.project_id')=?1)", [project_id], |row| row.get(0)).map_err(db_error)
    }

    pub(crate) fn installation(&self, actor: &str, alias: &str) -> io::Result<Option<Installation>> {
        let scoped = metadata_actor(actor);
        if scoped != actor {
            let local: Option<String> = self.connection.query_row("SELECT record FROM installations WHERE actor=?1 AND alias=?2", params![scoped, alias], |row| row.get(0)).optional().map_err(db_error)?;
            if let Some(local) = local { return decoded_metadata(&local, &format!("installation:{actor}:{alias}")).map(Some); }
        }
        let body: Option<String> = self.connection.query_row("SELECT record FROM installations WHERE actor=?1 AND alias=?2", params![actor, alias], |row| row.get(0)).optional().map_err(db_error)?;
        let body: Option<Installation> = body.map(|body| decoded_metadata(&body, &format!("installation:{actor}:{alias}"))).transpose()?;
        Ok(body.filter(|body| scoped == actor || !body.package.starts_with("local/")))
    }
    pub(crate) fn installation_for_generation(&self, actor: &str, generation: &str) -> io::Result<Option<Installation>> {
        let scoped = metadata_actor(actor);
        let found: Option<(String,String)> = self.connection.query_row("SELECT alias,record FROM installations WHERE actor IN (?1,?2) AND json_extract(record,'$.generation')=?3 ORDER BY CASE actor WHEN ?2 THEN 0 ELSE 1 END LIMIT 1", params![actor, scoped, generation], |row| Ok((row.get(0)?,row.get(1)?))).optional().map_err(db_error)?;
        let Some((alias, body)) = found else { return Ok(None) };
        let body: Installation = decoded_metadata(&body, &format!("installation:{actor}:{alias}"))?;
        Ok((body.generation == generation && (scoped == actor || !body.package.starts_with("local/") || self.connection.query_row("SELECT EXISTS(SELECT 1 FROM installations WHERE actor=?1 AND alias=?2)",params![scoped,alias],|row|row.get::<_,bool>(0)).map_err(db_error)?)).then_some(body))
    }

    /// Every generation an installation or an unfinished run names: never evicted meanwhile.
    pub(crate) fn bound_generations(&self) -> io::Result<std::collections::HashSet<String>> {
        let mut bound = self.running_generations()?;
        bound.extend(self.generations("SELECT json_extract(record,'$.generation') FROM installations")?);
        Ok(bound)
    }
    /// The current project has a copy of `generation` of its own. Whether that holds for everyone who installed it.
    pub(crate) fn has_its_own(&mut self, actor: &str, generation: &str) -> io::Result<bool> {
        let marked = "UPDATE installations SET record=json_set(record,'$.in_project',1) WHERE actor=?1 AND json_extract(record,'$.generation')=?2";
        self.connection.execute(marked, params![metadata_actor(actor), generation]).map_err(db_error)?;
        Ok(!self.shared_generations()?.contains(generation))
    }
    /// Every generation someone installed who has no copy of their own.
    pub(crate) fn shared_generations(&self) -> io::Result<std::collections::HashSet<String>> {
        self.generations("SELECT json_extract(record,'$.generation') FROM installations WHERE json_extract(record,'$.in_project') IS NULL")
    }
    /// Every generation an unfinished run names.
    pub(crate) fn running_generations(&self) -> io::Result<std::collections::HashSet<String>> {
        self.generations(
            "SELECT json_extract(invocation,'$.generation') FROM executions
             WHERE state NOT IN ('completed','failed','canceled')",
        )
    }
    /// Every generation a run still needs its installation for: an unfinished run's, and a finished
    /// one's whose outcome has not been read, since it is made at its first read from that
    /// installation's interface. Taken away first, the read fails for good (cl-773).
    pub(crate) fn unsettled_generations(&self) -> io::Result<std::collections::HashSet<String>> {
        self.generations(
            "SELECT json_extract(invocation,'$.generation') FROM executions
             WHERE state NOT IN ('completed','failed','canceled')
                OR (COALESCE(json_extract(invocation,'$.parent'),'')=''
                    AND id NOT IN (SELECT execution FROM public_terminals))",
        )
    }
    fn generations(&self, query: &str) -> io::Result<std::collections::HashSet<String>> {
        let mut statement = self.connection.prepare(query).map_err(db_error)?;
        let rows = statement
            .query_map([], |row| row.get::<_, Option<String>>(0))
            .map_err(db_error)?;
        rows.filter_map(|row| row.map_err(db_error).transpose())
            .collect()
    }

    pub(crate) fn installations(&self, actor: &str) -> io::Result<InstallationRows> {
        let scoped = metadata_actor(actor);
        let mut statement = self.connection.prepare("SELECT actor,alias,record FROM installations WHERE actor IN (?1,?2) ORDER BY alias").map_err(db_error)?;
        let rows = statement.query_map(params![actor, scoped], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?))).map_err(db_error)?;
        let rows = rows.collect::<Result<_, _>>().map_err(db_error)?;
        Ok(InstallationRows { actor: actor.to_owned(), scoped, rows })
    }
    pub(crate) fn bind_installation(&mut self, record: Installation) -> io::Result<Installation> {
        validate_scope(&record.actor, &record.alias, &record.generation)?;
        let scope = crate::private_io::current().filter(|_| record.package.starts_with("local/"));
        let actor = if scope.is_some() { metadata_actor(&record.actor) } else { record.actor.clone() };
        let index = serde_json::json!({"generation": record.generation});
        let prior: Option<String> = self
            .connection
            .query_row("SELECT record FROM installations WHERE actor=?1 AND alias=?2", params![actor, record.alias], |row| row.get(0))
            .optional()
            .map_err(db_error)?;
        if let Some(prior) = prior {
            let changed = match decoded_metadata::<Installation>(
                &prior,
                &format!("installation:{}:{}", record.actor, record.alias),
            ) {
                Ok(prior) => {
                    if prior == record {
                        return Ok(prior);
                    }
                    record.replaces(&prior)
                }
                Err(error) if private_journal::lacks(&error) => return Err(error),
                Err(error) => {
                    tracing::warn!(
                        error = crate::private_io::kind(&error),
                        "overwriting undecodable cached installation row"
                    );
                    true
                }
            };
            let body = encoded_metadata(
                &record,
                scope.as_ref(),
                &format!("installation:{}:{}", record.actor, record.alias),
                index,
            )?;
            let scoped_actor = metadata_actor(&record.actor);
            let tx = self.connection.transaction().map_err(db_error)?;
            if changed {
                plans::forget(&tx, &scoped_actor, &record.alias).map_err(db_error)?;
                tx.execute("DELETE FROM warm_sets WHERE actor=?1 AND json_extract(record,'$.installation')=?2", params![scoped_actor, record.alias]).map_err(db_error)?;
            }
            tx.execute(
                "UPDATE installations SET record=?3 WHERE actor=?1 AND alias=?2",
                params![actor, record.alias, body],
            )
            .map_err(db_error)?;
            commit(tx)?;
            return Ok(record);
        }
        let body = encoded_metadata(&record, scope.as_ref(), &format!("installation:{}:{}", record.actor, record.alias), index)?;
        recorded(|| self.connection.execute("INSERT INTO installations(actor,alias,record) VALUES(?1,?2,?3)", params![actor, record.alias, body]))?;
        Ok(record)
    }

    /// Drop `actor`'s installation `alias` with its preparations, the resolutions naming them
    /// and its warm set members. Answers the installation removed, if there was one.
    pub(crate) fn remove_installation(&mut self, actor: &str, alias: &str) -> io::Result<Option<Installation>> {
        let Some(installed) = self.installation(actor, alias)? else {
            return Ok(None);
        };
        let owned_actor = if installed.package.starts_with("local/") { metadata_actor(actor) } else { actor.to_owned() };
        let actor = owned_actor.as_str();
        let tx = self.connection.transaction().map_err(db_error)?;
        plans::forget(&tx, actor, alias).map_err(db_error)?;
        for statement in [
            "DELETE FROM warm_sets WHERE actor=?1 AND json_extract(record,'$.installation')=?2",
            "DELETE FROM installations WHERE actor=?1 AND alias=?2",
        ] {
            tx.execute(statement, params![actor, alias]).map_err(db_error)?;
        }
        commit(tx)?;
        Ok(Some(installed))
    }

    /// `read` of what planning left for runs outside any project (`plans`).
    pub(crate) fn planned<T>(&self, read: impl FnOnce(&Connection) -> rusqlite::Result<T>) -> io::Result<T> {
        read(&self.connection).map_err(db_error)
    }
    /// `write` there, all of it or nothing.
    pub(crate) fn plan_with(&mut self, write: impl FnOnce(&Connection) -> rusqlite::Result<()>) -> io::Result<()> {
        let tx = self.connection.transaction().map_err(db_error)?;
        write(&tx).map_err(db_error)?;
        commit(tx)
    }
    /// This machine's catalog: how many times a held name has resolved anew. Held preparations
    /// are kept per catalog.
    pub(crate) fn catalog(&self) -> io::Result<u64> {
        let catalog: Option<String> = self.connection
            .query_row("SELECT value FROM machine_metadata WHERE key='catalog'", [], |r| r.get(0))
            .optional()
            .map_err(db_error)?;
        Ok(catalog.and_then(|c| c.parse().ok()).unwrap_or(0))
    }
    pub(crate) fn move_catalog(&mut self) -> io::Result<()> {
        let next = (self.catalog()? + 1).to_string();
        self.connection
            .execute("INSERT OR REPLACE INTO machine_metadata(key,value) VALUES('catalog',?1)", [next])
            .map_err(db_error)?;
        Ok(())
    }
    /// The record held for `actor`'s `computation`, its use recorded now: a write, so the writer's (cl-1225).
    pub(crate) fn held_memo(&self, actor: &str, computation: &str) -> io::Result<Option<Vec<u8>>> {
        let record = crate::project_objects::held(&self.connection, actor, computation)?;
        record.map(|body| private_journal::read_scoped(&format!("memo:{actor}:{computation}"), &body)).transpose()
    }
    /// Every held memo naming `sha256` goes with it (its file is no longer this machine's).
    pub(crate) fn drop_held_memos(&mut self, sha256: &str) -> io::Result<usize> {
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_error)?;
        let dropped = crate::project_objects::drop_naming(&tx, sha256)?;
        commit(tx)?;
        Ok(dropped)
    }
    pub(crate) fn object_meta(&self, actor: &str, sha256: &str) -> io::Result<Option<(u64, bool)>> {
        crate::project_objects::object_meta(&self.connection, actor, sha256)
    }
    /// Looks up object metadata across all actors in the active scope's journal.
    /// ONLY called inside `project:` vaults where every caller has already proven possession of
    /// `K_proj_worker_W` so a second authorized device can sync project blobs uploaded by another
    /// device.
    pub(crate) fn object_meta_any(&self, sha256: &str) -> io::Result<Option<(u64, bool)>> {
        self.connection
            .query_row(
                "SELECT length, client_sealed FROM objects WHERE sha256=?1 LIMIT 1",
                params![sha256],
                |row| Ok((row.get::<_, i64>(0)? as u64, row.get::<_, i64>(1)? != 0)),
            )
            .optional()
            .map_err(db_error)
    }
    pub(crate) fn bind_object_sealed(
        &mut self,
        actor: &str,
        object: &tensorfs::format::ObjectRef,
        client_sealed: bool,
    ) -> io::Result<()> {
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_error)?;
        crate::project_objects::bind_with_sealed(&tx, actor, object, client_sealed)?;
        crate::project_objects::touch(&tx, object)?;
        commit(tx)
    }
    pub(crate) fn bind_object(&mut self, actor: &str, object: &tensorfs::format::ObjectRef) -> io::Result<()> {
        self.bind_object_sealed(actor, object, false)
    }
    /// The unfinished runs that may use `actor`'s objects, and `actor`'s ended ones.
    pub(crate) fn object_users(&self, actor: &str) -> io::Result<(std::collections::HashSet<i64>, std::collections::HashSet<i64>)> {
        let mut live_runs = std::collections::HashSet::new();
        let mut actor_terminal_runs = std::collections::HashSet::new();
        {
            let mut stmt = self
                .connection
                .prepare("SELECT id, state, actor FROM executions")
                .map_err(db_error)?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(2)?,
                    ))
                })
                .map_err(db_error)?;
            for row in rows {
                let (id, state, row_actor) = row.map_err(db_error)?;
                let terminal = matches!(state.as_str(), "completed" | "failed" | "canceled");
                if !terminal {
                    if row_actor.as_deref().is_none_or(|a| a == actor) {
                        live_runs.insert(id);
                    }
                } else if row_actor.as_deref() == Some(actor) {
                    actor_terminal_runs.insert(id);
                }
            }
        }
        Ok((live_runs, actor_terminal_runs))
    }
    pub(crate) fn delete_object(
        &mut self,
        actor: &str,
        sha256: &str,
    ) -> io::Result<crate::project_objects::DeleteObjectOutcome> {
        let (live_runs, actor_terminal_runs) = self.object_users(actor)?;
        crate::project_objects::delete_object(
            &mut self.connection,
            actor,
            sha256,
            &live_runs,
            &actor_terminal_runs,
        )
    }

    /// A child's result becomes its parent's dependency before the parent is handed it.
    pub(crate) fn adopt_object(&mut self, actor: &str, parent: &str, object: &tensorfs::format::ObjectRef) -> io::Result<()> {
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_error)?;
        let scope = private_scope(&tx, parent)?;
        let actor = crate::private_io::within(scope.clone(), || metadata_actor(actor));
        if let Some(scope) = scope {
            private_journal::change(&scope, Change::Bind { actor, object: object.clone() })?;
            return private_journal::change(&scope, Change::Reference { execution: parent.to_owned(), objects: vec![object.clone()] }).map(drop);
        }
        crate::project_objects::bind(&tx, &actor, object)?;
        reference_objects(&tx, parent, std::slice::from_ref(object))?;
        commit(tx)
    }

    /// The machine journal ids of `project`'s runs unfinished or ended since `since_ms`.
    pub(crate) fn live_runs(&self, project: &str, since_ms: i64) -> io::Result<std::collections::HashSet<i64>> {
        let mut statement = self.connection.prepare("SELECT id FROM executions WHERE json_extract(invocation,'$.local_private.project_id')=?1
            AND (updated_ms>=?2 OR state NOT IN ('completed','failed','canceled'))").map_err(db_error)?;
        let rows = statement.query_map(params![project, since_ms], |row| row.get(0)).map_err(db_error)?;
        rows.collect::<Result<_, _>>().map_err(db_error)
    }

    /// The objects something needs now: used (a Write, a new run) since `since_ms`, named by
    /// a run that is unfinished or ended since, or held by an unexpired artifact lease.
    pub(crate) fn needed_objects(&self, since_ms: i64) -> io::Result<Vec<tensorfs::format::ObjectRef>> {
        let mut statement = self.connection.prepare("SELECT sha256,length FROM object_uses WHERE used_ms>=?1
            UNION SELECT r.sha256,r.length FROM run_objects r JOIN executions e ON e.id=r.execution
              WHERE json_extract(e.invocation,'$.local_private.project_id') IS NULL
                AND (e.updated_ms>=?1 OR e.state NOT IN ('completed','failed','canceled'))
            UNION SELECT sha256,length FROM artifact_leases").map_err(db_error)?;
        let rows = statement.query_map(params![since_ms], |row| Ok(tensorfs::format::ObjectRef { sha256: row.get(0)?, length: row.get(1)? })).map_err(db_error)?;
        rows.collect::<Result<_, _>>().map_err(db_error)
    }

    /// What purges have to take from the store yet, as a stop or a reader came in between: files that nothing here names, and the uses
    /// that their runs had.
    pub(crate) fn purges_owed(&self) -> io::Result<(Vec<tensorfs::format::ObjectRef>, Vec<String>)> {
        let mut statement = self.connection.prepare("SELECT name,length FROM purges_owed WHERE length IS NULL OR NOT (
            EXISTS(SELECT 1 FROM objects WHERE sha256=name) OR EXISTS(SELECT 1 FROM run_objects WHERE sha256=name)
            OR EXISTS(SELECT 1 FROM held_memo_objects WHERE sha256=name) OR EXISTS(SELECT 1 FROM artifact_leases WHERE sha256=name))").map_err(db_error)?;
        let rows = statement.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, Option<i64>>(1)?))).map_err(db_error)?;
        let (mut objects, mut uses) = (vec![], vec![]);
        for row in rows {
            let (name, length) = row.map_err(db_error)?;
            uses.push(name.clone());
            objects.extend(length.map(|length| tensorfs::format::ObjectRef { sha256: name, length: length as u64 }));
        }
        Ok((objects, uses))
    }

    /// Purges have nothing more to take but `retained`.
    pub(crate) fn purges_took(&mut self, retained: &[tensorfs::format::ObjectRef]) -> io::Result<()> {
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_error)?;
        tx.execute("DELETE FROM purges_owed", []).map_err(db_error)?;
        for object in retained {
            tx.execute("INSERT OR IGNORE INTO purges_owed(name,length) VALUES(?1,?2)", params![object.sha256, object.length as i64]).map_err(db_error)?;
        }
        commit(tx)
    }

    /// Every retained output's record (`bind_native_output`).
    pub(crate) fn native_outputs(&self) -> io::Result<Vec<Vec<u8>>> {
        let mut statement = self.connection.prepare("SELECT actor,owner,source FROM native_outputs").map_err(db_error)?;
        let rows = statement.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, Vec<u8>>(2)?))).map_err(db_error)?;
        let current = crate::private_io::current();
        let read = |(actor, owner, source): (String, String, Vec<u8>)| {
            let scope = private_journal::scope(&source)?;
            let here = scope.as_ref().map(|scope| &scope.project_id) == current.as_ref().map(|scope| &scope.project_id);
            here.then(|| private_journal::read_scoped(&format!("native:{actor}:{owner}"), &source)).transpose()
        };
        private_journal::all(rows.filter_map(|row| row.map_err(db_error).and_then(read).transpose()))
    }

    /// Whether nothing needs this object's root: no use (a Write, a new run) since
    /// `before_ms`, no active artifact lease, and no run naming it that is unfinished (any state
    /// but the three terminal ones) or ended since then.
    pub(crate) fn object_releasable(&self, sha256: &str, before_ms: i64) -> io::Result<bool> {
        let active_lease: bool = self
            .connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM artifact_leases WHERE sha256=?1)",
                params![sha256],
                |row| row.get(0),
            )
            .map_err(db_error)?;
        if active_lease {
            return Ok(false);
        }
        self.connection.query_row("SELECT
          NOT EXISTS(SELECT 1 FROM object_uses WHERE sha256=?1 AND used_ms>=?2)
          AND NOT EXISTS(SELECT 1 FROM run_objects r JOIN executions e ON e.id=r.execution WHERE r.sha256=?1
            AND json_extract(e.invocation,'$.local_private.project_id') IS NULL
            AND (e.updated_ms>=?2 OR e.state NOT IN ('completed','failed','canceled')))", params![sha256, before_ms], |row| row.get(0)).map_err(db_error)
    }

    /// The failed attempt's triage bundle reference; written before the run settles.
    pub(crate) fn bind_triage(&mut self, id: &str, triage: &crate::triage::TriageRef) -> io::Result<()> {
        let body = String::from_utf8(write_payload(&self.connection, id, "triage", encoded(triage)?.as_bytes())?).map_err(db_error)?;
        recorded(|| self.connection.execute("INSERT OR REPLACE INTO triage(execution,record) VALUES(?1,?2)", params![id, body])).map(drop)
    }
    pub(crate) fn triage(&self, id: &str) -> io::Result<Option<crate::triage::TriageRef>> {
        let body: Option<String> = self.connection.query_row("SELECT record FROM triage WHERE execution=?1", [id], |row| row.get(0)).optional().map_err(db_error)?;
        body.map(|body| {
            let bytes = read_payload(&self.connection, id, "triage", body.as_bytes())?;
            serde_json::from_slice(&bytes).map_err(|_| db_error("triage reference cannot be decoded"))
        }).transpose()
    }

    /// Replace `actor`'s warm set with `members` (each one's record, in its order).
    pub(crate) fn replace_warm_set(&mut self, actor: &str, members: &[String]) -> io::Result<()> {
        let owned_actor = metadata_actor(actor);
        let scope = crate::private_io::current();
        let transaction = self.connection.transaction().map_err(db_error)?;
        transaction.execute("DELETE FROM warm_sets WHERE actor=?1", [&owned_actor]).map_err(db_error)?;
        for (position, record) in members.iter().enumerate() {
            let body = if scope.is_some() {
                let value: Value = serde_json::from_str(record).map_err(db_error)?;
                encoded_metadata(&value,scope.as_ref(),&format!("warm:{actor}:{position}"),serde_json::json!({"installation":value["installation"]}))?
            } else { record.clone() };
            transaction.execute("INSERT INTO warm_sets(actor,position,record) VALUES(?1,?2,?3)",params![owned_actor,position as i64,body]).map_err(db_error)?;
        }
        commit(transaction)
    }
    pub(crate) fn warm_sets(&self) -> io::Result<Vec<(String,String)>> {
        let scope=crate::private_io::current();
        let prefix=scope.as_ref().map(|scope|format!("local-private:{}:{}:",scope.project_id.len(),scope.project_id));
        let mut statement=self.connection.prepare("SELECT actor,position,record FROM warm_sets ORDER BY actor,position").map_err(db_error)?;
        let rows=statement.query_map([],|row|Ok((row.get::<_,String>(0)?,row.get::<_,i64>(1)?,row.get::<_,String>(2)?))).map_err(db_error)?;
        let mut found=Vec::new();
        for row in rows {
            let(actor,position,body)=row.map_err(db_error)?;
            if actor.starts_with("local-private:") {
                let Some(real)=prefix.as_ref().and_then(|prefix|actor.strip_prefix(prefix)) else {continue};
                let value: Value = match decoded_metadata(&body, &format!("warm:{real}:{position}")) {
                    Ok(value) => value,
                    Err(error) if private_journal::lacks(&error) => continue,
                    Err(error) => {
                        tracing::warn!(
                            position,
                            error = crate::private_io::kind(&error),
                            "skipping undecodable cached warm set row"
                        );
                        continue;
                    }
                };
                found.push((real.to_owned(),value.to_string()));
            } else {found.push((actor,body));}
        }
        Ok(found)
    }

    pub(crate) fn public_terminal(&self, id: &str) -> io::Result<Option<Vec<u8>>> {
        let body: Option<Vec<u8>> = self.connection.query_row("SELECT events FROM public_terminals WHERE execution=?1", [id], |row| row.get(0)).optional().map_err(db_error)?;
        body.map(|body| read_payload(&self.connection, id, "terminal", &body)).transpose()
    }

    pub(crate) fn native_output(&self, actor: &str, owner: &str) -> io::Result<Option<Vec<u8>>> {
        let (actor,owner)=(metadata_actor(actor),metadata_actor(owner));
        let body: Option<Vec<u8>> = self.connection.query_row("SELECT source FROM native_outputs WHERE actor=?1 AND owner=?2", params![actor, owner], |row| row.get(0)).optional().map_err(db_error)?;
        body.map(|body| private_journal::read_scoped(&format!("native:{actor}:{owner}"), &body)).transpose()
    }
    pub(crate) fn native_owner(&self, owner: &str) -> io::Result<Option<String>> {
        let actor: Option<String> = self.connection.query_row("SELECT actor FROM native_outputs WHERE owner=?1 LIMIT 1",[metadata_actor(owner)],|row|row.get(0)).optional().map_err(db_error)?;
        Ok(actor.map(|actor| crate::private_io::unscoped_key(&actor)))
    }
    pub(crate) fn bind_native_output(&mut self, actor: &str, owner: &str, source: &[u8]) -> io::Result<()> {
        let (actor, owner) = (metadata_actor(actor), metadata_actor(owner));
        if self.native_owner(&owner)?.is_some_and(|held| metadata_actor(&held) != actor) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "This retained output belongs to a different account and cannot be overwritten.",
            ));
        }
        match self.native_output(&actor, &owner) {
            Ok(Some(prior)) if prior == source => return Ok(()),
            Ok(_) => {}
            Err(error) if private_journal::lacks(&error) => return Err(error),
            Err(error) => {
                tracing::warn!(
                    error = crate::private_io::kind(&error),
                    "overwriting undecodable cached native output row"
                );
            }
        }
        let body = private_journal::write(
            crate::private_io::current().as_ref(),
            &format!("native:{actor}:{owner}"),
            source,
        )?;
        recorded(|| {
            self.connection.execute(
                "INSERT INTO native_outputs(actor,owner,source) VALUES(?1,?2,?3)
                 ON CONFLICT(actor,owner) DO UPDATE SET source=excluded.source",
                params![actor, owner, body],
            )
        })
        .map(drop)
    }

    /// Binds a retained output to both `native_outputs` and `run_native_outputs` so purging
    /// `execution_id` can immediately delete its `native_outputs` rows and retire their tree
    /// manifests and payload objects.
    pub(crate) fn bind_native_output_for(
        &mut self,
        execution_id: &str,
        actor: &str,
        owner: &str,
        source: &[u8],
    ) -> io::Result<()> {
        self.bind_native_output(actor, owner, source)?;
        let (stored_actor, stored_owner) = (metadata_actor(actor), metadata_actor(owner));
        self.connection
            .execute(
                "INSERT OR IGNORE INTO run_native_outputs(execution,actor,owner) VALUES(?1,?2,?3)",
                params![execution_id, stored_actor, stored_owner],
            )
            .map_err(db_error)?;
        Ok(())
    }

    /// Drops a completed/purged run and all of its dependent rows (`executions`, `run_specs`,
    /// `public_terminals`, `run_products`, `run_logs`, `run_calls`, `triage`, `run_objects`,
    /// `native_outputs`, etc.) from the journal. Used to keep RAM bounded in zero-trace mode and
    /// immediately purge artifacts once Calcifer confirms retrieval.
    /// When `actor` is `Some`, only a run owned by that actor with matching `request_id` is purged. `wholly`: what's held of it for
    /// reuse and the leases on its outputs go too.
    pub(crate) fn purge_execution(
        &mut self,
        actor: Option<&str>,
        request_id: &str,
        wholly: bool,
    ) -> io::Result<PurgedExecution> {
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        let stored_req = stored_id(crate::private_io::current().as_ref(), request_id);
        let target: Option<(i64, Option<String>, String)> = tx
            .query_row(
                "SELECT id, actor, state FROM executions \
                 WHERE ((actor=?1 OR (?1 IS NULL AND actor IS NOT NULL)) AND request_id=?2) \
                    OR (?1 IS NULL AND CAST(id AS TEXT)=?3) \
                 LIMIT 1",
                params![actor, stored_req, request_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .map_err(db_error)?;
        let Some((root_id, root_actor, root_state)) = target else {
            return Ok(PurgedExecution::default());
        };
        if !matches!(root_state.as_str(), "completed" | "failed" | "canceled") {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "cannot purge artifacts of an unfinished run",
            ));
        }
        let root_id_str = root_id.to_string();
        let mut all_ids: Vec<(i64, Option<String>)> = vec![(root_id, root_actor)];
        {
            let mut stmt = tx
                .prepare(
                    "SELECT id, actor, state FROM executions \
                     WHERE id!=?1 AND (json_extract(invocation,'$.root')=?2 OR json_extract(invocation,'$.parent')=?2)",
                )
                .map_err(db_error)?;
            let rows = stmt
                .query_map(params![root_id, &root_id_str], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                })
                .map_err(db_error)?;
            for row in rows {
                let (cid, cactor, cstate) = row.map_err(db_error)?;
                if !matches!(cstate.as_str(), "completed" | "failed" | "canceled") {
                    return Err(io::Error::new(
                        io::ErrorKind::ResourceBusy,
                        "cannot purge artifacts while a child run is unfinished",
                    ));
                }
                all_ids.push((cid, cactor));
            }
        }
        let purged = purge_execution_ids(&tx, &all_ids, wholly)?;
        commit(tx)?;
        Ok(purged)
    }

    /// Creates a new remote artifact lease for `actor` on `object`.
    /// Under a `local-private:` scope, persists exclusively in `.vault-machine/objects.sqlite3`.
    pub(crate) fn create_artifact_lease(
        &mut self,
        id: &str,
        actor: &str,
        object: &tensorfs::format::ObjectRef,
        expires_at_ms: i64,
        now_ms: i64,
    ) -> io::Result<ArtifactLeaseRow> {
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        crate::project_objects::bind(&tx, actor, object)?;
        crate::project_objects::touch(&tx, object)?;
        tx.execute(
            "INSERT INTO artifact_leases(id,actor,sha256,length,expires_at_ms,created_at_ms) VALUES(?1,?2,?3,?4,?5,?6)",
            params![id, actor, &object.sha256, object.length as i64, expires_at_ms, now_ms],
        )
        .map_err(db_error)?;
        commit(tx)?;
        Ok(ArtifactLeaseRow {
            id: id.to_owned(),
            actor: actor.to_owned(),
            sha256: object.sha256.clone(),
            length: object.length,
            expires_at_ms,
        })
    }

    /// Looks up a lease row by `id` in the active scope.
    pub(crate) fn get_artifact_lease(&self, id: &str) -> io::Result<Option<ArtifactLeaseRow>> {
        self.connection
            .query_row(
                "SELECT id,actor,sha256,length,expires_at_ms FROM artifact_leases WHERE id=?1",
                [id],
                |row| {
                    Ok(ArtifactLeaseRow {
                        id: row.get(0)?,
                        actor: row.get(1)?,
                        sha256: row.get(2)?,
                        length: u64::try_from(row.get::<_, i64>(3)?).unwrap_or(0),
                        expires_at_ms: row.get(4)?,
                    })
                },
            )
            .optional()
            .map_err(db_error)
    }

    /// Lists `(lease_id, actor)` rows whose lease id starts with `prefix` in the active scope.
    pub(crate) fn list_artifact_leases_by_prefix(
        &self,
        prefix: &str,
    ) -> io::Result<Vec<(String, String)>> {
        let mut stmt = self
            .connection
            .prepare("SELECT id, actor FROM artifact_leases")
            .map_err(db_error)?;
        let rows = stmt
            .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))
            .map_err(db_error)?;
        let mut out = Vec::new();
        for row in rows {
            let (id, actor) = row.map_err(db_error)?;
            if id.starts_with(prefix) {
                out.push((id, actor));
            }
        }
        Ok(out)
    }

    /// Extends an unexpired lease `id` owned by `actor` to `expires_at_ms`.
    pub(crate) fn extend_artifact_lease(
        &mut self,
        id: &str,
        actor: &str,
        expires_at_ms: i64,
        now_ms: i64,
    ) -> io::Result<Option<ArtifactLeaseRow>> {
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        let existing: Option<(String, String, i64)> = tx
            .query_row(
                "SELECT actor,sha256,length FROM artifact_leases WHERE id=?1",
                [id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .map_err(db_error)?;
        let Some((owner, sha256, length_i64)) = existing else {
            return Ok(None);
        };
        if owner != actor {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "artifact lease belongs to another actor",
            ));
        }
        let _ = now_ms;
        let length = u64::try_from(length_i64).unwrap_or(0);
        let object = tensorfs::format::ObjectRef {
            sha256: sha256.clone(),
            length,
        };
        tx.execute(
            "UPDATE artifact_leases SET expires_at_ms=?2 WHERE id=?1",
            params![id, expires_at_ms],
        )
        .map_err(db_error)?;
        crate::project_objects::touch(&tx, &object)?;
        commit(tx)?;
        Ok(Some(ArtifactLeaseRow {
            id: id.to_owned(),
            actor: owner,
            sha256,
            length,
            expires_at_ms,
        }))
    }

    pub(crate) fn unfinished_project_runs(&self, project_id: &str) -> io::Result<std::collections::HashSet<i64>> {
        let mut stmt = self
            .connection
            .prepare(
                "SELECT id FROM executions \
                 WHERE json_extract(invocation,'$.local_private.project_id')=?1 \
                   AND state NOT IN ('completed','failed','canceled')",
            )
            .map_err(db_error)?;
        let rows = stmt
            .query_map([project_id], |row| row.get(0))
            .map_err(db_error)?;
        rows.collect::<Result<_, _>>().map_err(db_error)
    }

    pub(crate) fn terminal_project_runs_by_actor(
        &self,
        project_id: &str,
    ) -> io::Result<std::collections::HashMap<String, std::collections::HashSet<i64>>> {
        let mut stmt = self
            .connection
            .prepare(
                "SELECT id, actor FROM executions \
                 WHERE json_extract(invocation,'$.local_private.project_id')=?1 \
                   AND state IN ('completed','failed','canceled') \
                   AND actor IS NOT NULL",
            )
            .map_err(db_error)?;
        let rows = stmt
            .query_map([project_id], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(db_error)?;
        let mut by_actor: std::collections::HashMap<String, std::collections::HashSet<i64>> =
            std::collections::HashMap::new();
        for row in rows {
            let (id, raw_actor) = row.map_err(db_error)?;
            by_actor
                .entry(metadata_actor(&raw_actor))
                .or_default()
                .insert(id);
        }
        Ok(by_actor)
    }
    /// The native outputs of ended runs that one of `released` (an actor, a digest) may belong to.
    pub(crate) fn native_candidates(&self, released: &[(String, String)], ended: &std::collections::HashMap<String, std::collections::HashSet<i64>>) -> io::Result<Vec<(String, String, tensorfs::format::ObjectRef, String)>> {
        let mut candidates = Vec::new();
        for (actor, sha256) in released {
            let runs: Vec<i64> = ended.get(actor).into_iter().flatten().copied().collect();
            collect_native_candidates_for_execs(&self.connection, actor, &runs, sha256, &mut candidates)?;
        }
        Ok(candidates)
    }

    /// Deletes a lease by `id` for `actor` and returns objects eligible for immediate unlink
    /// when zero active leases / unfinished runs / held memos remain for the artifact.
    pub(crate) fn delete_artifact_lease(
        &mut self,
        id: &str,
        actor: &str,
        now_ms: i64,
    ) -> io::Result<DeleteLeaseOutcome> {
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        let existing: Option<(String, String, i64)> = tx
            .query_row(
                "SELECT actor,sha256,length FROM artifact_leases WHERE id=?1",
                [id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .map_err(db_error)?;
        let Some((owner, sha256, length_i64)) = existing else {
            return Ok(DeleteLeaseOutcome::NotFound);
        };
        if owner != actor {
            return Ok(DeleteLeaseOutcome::Forbidden);
        }
        tx.execute("DELETE FROM artifact_leases WHERE id=?1", [id])
            .map_err(db_error)?;
        let length = u64::try_from(length_i64).unwrap_or(0);
        let (purged, native_candidates) =
            release_unleased_objects(&tx, &[(owner, sha256.clone(), length)], now_ms)?;
        commit(tx)?;
        Ok(DeleteLeaseOutcome::Deleted {
            sha256,
            purged,
            native_candidates,
        })
    }

    /// Removes specific `native_outputs` rows whose tree payload was unlinked on lease release.
    pub(crate) fn delete_native_outputs(&mut self, rows: &[(String, String)]) -> io::Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        for (actor, owner) in rows {
            tx.execute(
                "DELETE FROM native_outputs WHERE actor=?1 AND owner=?2",
                params![actor, owner],
            )
            .map_err(db_error)?;
            tx.execute(
                "DELETE FROM run_native_outputs WHERE actor=?1 AND owner=?2",
                params![actor, owner],
            )
            .map_err(db_error)?;
        }
        commit(tx)
    }

    /// Clears all in-memory/persisted artifact lease rows (e.g. on ephemeral wipe).
    pub(crate) fn clear_artifact_leases(&mut self) -> io::Result<()> {
        self.connection
            .execute("DELETE FROM artifact_leases", [])
            .map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn commit_public_terminal(
        &mut self,
        id: &str,
        events: Vec<u8>,
    ) -> io::Result<Vec<u8>> {
        let record = self.get(id)?;
        if !record.state.terminal() {
            return Err(db_error(
                "terminal projection requires durable terminal custody",
            ));
        }
        if let Some(prior) = self.public_terminal(id)? {
            return Ok(prior);
        }
        let body = write_payload(&self.connection, id, "terminal", &events)?;
        recorded(|| self.connection.execute("INSERT INTO public_terminals(execution,outcome,events) VALUES(?1,x'',?2)", params![id, body]))?;
        self.said(&record);
        Ok(events)
    }

    /// `record` ended, and its outcome is written or can't be now: nothing of it is written any more.
    pub(crate) fn said(&mut self, record: &Execution) {
        self.unsaid.remove(&record.id);
        self.rested(record.invocation.local_private.as_ref());
    }

    /// `actor`'s runs accepted as one admission, in one transaction (cl-816): each referencing its
    /// `objects` (tree members, a local source) and keeping its `spec` (empty: none) until its
    /// preparation ends, for a restart to prepare it again. Each answers the run, and whether it
    /// is new; an id that names another spec or an update, or is invalid, is refused alone.
    pub(crate) fn accept_runs(&mut self, actor: &str, runs: Vec<Accepting<'_>>) -> io::Result<Vec<io::Result<(Execution, bool)>>> {
        let project = runs.first().and_then(|run| run.invocation.local_private.clone());
        let accepted = self.accept_runs_kept(actor, runs);
        // Refused, a run leaves its project as it was.
        self.rested(project.as_ref());
        accepted
    }
    fn accept_runs_kept(&mut self, actor: &str, runs: Vec<Accepting<'_>>) -> io::Result<Vec<io::Result<(Execution, bool)>>> {
        let began = std::time::Instant::now();
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        let (begun, count) = (began.elapsed(), runs.len());
        let accepted = runs
            .into_iter()
            .map(|run| match accepting(&tx, &self.last_id, actor, run) {
                Err(error) if matches!(error.kind(), io::ErrorKind::AlreadyExists | io::ErrorKind::InvalidInput) => Ok(Err(error)),
                accepted => accepted.map(Ok),
            })
            .collect::<io::Result<Vec<_>>>()?;
        let committing = std::time::Instant::now();
        commit(tx)?;
        // A slow acceptance, said by its parts (cl-1123): the database's write lock, or its writes.
        if began.elapsed() > std::time::Duration::from_millis(100) {
            tracing::info!(
                "accepting {count} runs took {} ms: {} ms for the write lock, {} ms to commit",
                began.elapsed().as_millis(),
                begun.as_millis(),
                committing.elapsed().as_millis(),
            );
        }
        Ok(accepted)
    }

    /// Reserves an absent run as canceled in the same transaction namespace as acceptance.
    /// An accepted run is returned for normal cancellation; its spec/outcome is never replaced.
    pub(crate) fn reserve_run_cancellation(&mut self, actor: &str, id: &str) -> io::Result<Execution> {
        let reserved = self.reserve_run_canceled(actor, id);
        if reserved.is_err() {
            self.rested(crate::private_io::current().as_ref());
        }
        reserved
    }
    fn reserve_run_canceled(&mut self, actor: &str, id: &str) -> io::Result<Execution> {
        validate_scope(actor, id, id)?;
        let key = format!("run:{}", encoded(&(actor, stored_id(crate::private_io::current().as_ref(), id)))?);
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        if update_run_reserved(&tx, actor, id)? {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "Software update runs cannot be controlled with run control commands."));
        }
        if let Some(prior) = public_prior(&tx, actor, id, id)? {
            return decoded_execution(&prior);
        }
        let context = SubmissionContext {
            actor: actor.into(), request_id: id.into(), submission_id: id.into(),
            ..Default::default()
        };
        let mut record = insert(&tx, &key, &self.last_id, Invocation { local_private: crate::private_io::current(), ..Default::default() }, Some(context), "", None)?;
        record.state = State::Canceled;
        record.cancel_actor = Some(actor.into());
        record.canceled_before_acceptance = true;
        record.finished_at_ms = timestamp().max(0) as u64;
        tx.execute("UPDATE executions SET record=?1,state='canceled',updated_ms=?2 WHERE id=?3",
            params![encoded_execution(&record, None)?, timestamp(), record.id]).map_err(db_error)?;
        commit(tx)?;
        self.ended(&record);
        Ok(record)
    }

    /// Updates keep their payload journal, but share actor/ID ownership with Run and CANCEL.
    pub(crate) fn reserve_update_run(&mut self, actor: &str, id: &str) -> io::Result<()> {
        validate_scope(actor, id, id)?;
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        if public_prior(&tx, actor, id, id)?.is_some() {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "This run ID is already in use by a regular run."));
        }
        tx.execute("INSERT OR IGNORE INTO update_run_ids(actor,id) VALUES(?1,?2)", params![actor, id])
            .map_err(db_error)?;
        commit(tx)
    }

    pub(crate) fn update_run_reserved(&self, actor: &str, id: &str) -> io::Result<bool> {
        update_run_reserved(&self.connection, actor, id)
    }

    /// A preparing run's code and models are ready: it names them and becomes dispatchable.
    /// The prepared run names its call; a memoized one answered (`answer`) completes with it.
    pub(crate) fn bind_prepared(
        &mut self,
        id: &str,
        invocation: Invocation,
        preparation: &str,
        memo: CallMemo,
        answer: Option<ResultRecord>,
    ) -> io::Result<Execution> {
        self.update_with(
            id,
            None,
            |record| {
                if record.state != State::Queued
                    || record.waiting_reason.as_deref() != Some(PREPARING)
                {
                    return Ok(false);
                }
                let (root, family) = (std::mem::take(&mut record.invocation.root), std::mem::take(&mut record.invocation.family));
                let local_private = record.invocation.local_private.clone();
                if invocation.local_private.as_ref().is_some_and(|scope| local_private.as_ref().is_none_or(|parent| parent.project_id != scope.project_id)) {
                    return Err(io::Error::new(io::ErrorKind::PermissionDenied, "A prepared model plan cannot be moved to a different private workspace."));
                }
                record.invocation = Invocation { root, family, local_private, ..invocation };
                if let Some(submission) = record.submission.as_mut() {
                    submission.preparation_id = preparation.into();
                }
                record.waiting_reason = None;
                record.memo = memo;
                if let Some(result) = answer {
                    record.state = State::Completed;
                    record.result = Some(result);
                }
                Ok(true)
            },
            |tx, record| {
                tx.execute(
                    "UPDATE executions SET invocation=?1 WHERE id=?2",
                    params![invocation_index(&record.invocation)?, record.id],
                )
                .map_err(db_error)?;
                Ok(())
            },
        )
    }

    /// A preparing run ends without dispatch: a warm run's success or a preparation failure.
    pub(crate) fn end_preparation(&mut self, id: &str, outcome: Outcome) -> io::Result<Execution> {
        self.update(id, |record| {
            if record.state != State::Queued || record.waiting_reason.as_deref() != Some(PREPARING)
            {
                return Ok(false);
            }
            match outcome {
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
            Ok(true)
        })
    }

    /// A memoizable run that called something a replay of it would skip: its success is not held.
    /// Answers whether it was going to be, and its parent, which is in the same case.
    pub(crate) fn unmemoize(&mut self, id: &str, why: &str) -> io::Result<(bool, String)> {
        let mut held = false;
        let record = self.update(id, |record| {
            held = !record.memo.computation.is_empty();
            if held {
                record.memo = CallMemo { unmemoized: why.into(), ..Default::default() };
            }
            Ok(held)
        })?;
        Ok((held, record.invocation.parent))
    }

    /// The rows an earlier build kept of its lists' items (`ahead`) go, and so do, once, its plans (`forget_plans`). Then the journal is
    /// rewritten, by the next start if a stop cuts that off: `secure_delete` zeroes a deleted cell, not a copy of it a page's
    /// rebalancing left in free space.
    pub(crate) fn forget_lists(&mut self, here: impl Fn(&tensorfs::format::ObjectRef) -> bool) -> io::Result<()> {
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_error)?;
        let rows: Vec<i64> = {
            let mut statement = tx.prepare("SELECT id FROM executions WHERE substr(request_id,1,length(?1))=?1 OR substr(request_id,1,length(?2))=?2").map_err(db_error)?;
            let rows = statement.query_map(params![crate::ahead::PREPARE, crate::ahead::UPCOMING], |row| row.get(0)).map_err(db_error)?;
            rows.collect::<Result<_, _>>().map_err(db_error)?
        };
        for id in &rows {
            delete_execution(&tx, *id)?;
        }
        if !rows.is_empty() {
            tx.execute("DELETE FROM machine_metadata WHERE key='secure_delete'", []).map_err(db_error)?;
            tracing::info!("{} list items' rows of an earlier build erased", rows.len());
        }
        commit(tx)?;
        // A disk without room for it keeps no machine from starting.
        if let Err(error) = self.forget_plans(here) {
            tracing::warn!("an earlier build's plans stay until a start that can clear them: {error}");
        }
        if let Err(error) = self.forget_projects_plans() {
            tracing::warn!("what an earlier build kept of projects' plans stays until a start that can clear it: {error}");
        }
        self.rewrite_owed()
    }

    /// The plans of an earlier build and what functions read go: they're made anew, but for a plan that an unfinished run or a warm set
    /// names. Of what the Hub answered to a model's name, only what's of a checkpoint whose header is `here` stays: for any other the
    /// Hub is asked again anyway. Projects' rows aren't its own to clear (`forget_projects_plans`).
    fn forget_plans(&mut self, here: impl Fn(&tensorfs::format::ObjectRef) -> bool) -> io::Result<()> {
        #[derive(serde::Deserialize)]
        struct Answered {
            header: tensorfs::format::ObjectRef,
        }
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_error)?;
        if !tx.query_row("SELECT EXISTS(SELECT 1 FROM machine_metadata WHERE key='journal_format' AND value='1')", [], |row| row.get::<_, bool>(0)).map_err(db_error)? {
            return Ok(());
        }
        let names: Vec<(String, String)> = {
            let mut statement = tx.prepare("SELECT name,named FROM held_names WHERE name NOT LIKE 'local-private:%'").map_err(db_error)?;
            let rows = statement.query_map([], |row| Ok((row.get(0)?, row.get(1)?))).map_err(db_error)?;
            rows.collect::<Result<_, _>>().map_err(db_error)?
        };
        for (name, named) in names {
            if !serde_json::from_str::<Answered>(&named).is_ok_and(|answered| here(&answered.header)) {
                tx.execute("DELETE FROM held_names WHERE name=?1", [name]).map_err(db_error)?;
            }
        }
        tx.execute_batch("DELETE FROM resolutions WHERE actor NOT LIKE 'local-private:%'; DELETE FROM function_reads; DELETE FROM machine_metadata WHERE key='secure_delete';")
            .map_err(db_error)?;
        commit(tx)?;
        // In steps, the WAL emptied after each: in one, 1 GB of plans took a minute and as much room again.
        while self.connection.execute("DELETE FROM preparations WHERE rowid IN (SELECT rowid FROM preparations WHERE actor NOT LIKE 'local-private:%' AND id NOT IN (
                SELECT json_extract(record,'$.submission.preparation_id') FROM executions WHERE state IN ('queued','starting','running')
                    AND json_extract(record,'$.submission.preparation_id') IS NOT NULL
                UNION SELECT json_extract(record,'$.preparation') FROM warm_sets WHERE json_extract(record,'$.preparation') IS NOT NULL) LIMIT 100)", []).map_err(db_error)? > 0 {
            self.empty_wal();
        }
        self.connection.execute("UPDATE machine_metadata SET value='2' WHERE key='journal_format'", []).map_err(db_error)?;
        tracing::info!("an earlier build's plans erased: they're made anew");
        Ok(())
    }

    /// What an earlier build kept here of projects' plans goes: a run that waits is planned again after a restart (`prepare_again`). So do the
    /// installations of encrypted projects' own packages, but for a project with an unfinished run, which looks them up. They go as it
    /// locks, or at a later start.
    fn forget_projects_plans(&mut self) -> io::Result<()> {
        let owned: Vec<String> = {
            let mut statement = self.connection.prepare(&format!("SELECT DISTINCT actor FROM installations WHERE {IN_PROJECT}")).map_err(db_error)?;
            let rows = statement.query_map([], |row| row.get(0)).map_err(db_error)?;
            rows.collect::<Result<_, _>>().map_err(db_error)?
        };
        let mut unused = vec![];
        for actor in owned {
            let project = crate::private_io::keyed_by(&actor).unwrap_or_default();
            if !self.private_active(project)? { unused.push(actor); }
        }
        if unused.is_empty() && self.keyed(&PLANS)?.is_empty() { return Ok(()); }
        let tx = self.connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_error)?;
        for (table, column) in PLANS {
            tx.execute(&format!("DELETE FROM {table} WHERE {column}>='local-private:' AND {column}<'local-private;'"), []).map_err(db_error)?;
        }
        for actor in &unused {
            tx.execute(&format!("DELETE FROM installations WHERE actor=?1 AND {IN_PROJECT}"), [actor]).map_err(db_error)?;
        }
        tx.execute("DELETE FROM machine_metadata WHERE key='secure_delete'", []).map_err(db_error)?;
        commit(tx)
    }

    /// A restarted machine holds no preparation. A preparing run it kept the spec of prepares
    /// again, or waits for its access (`interrupted`). A child keeps none: its parent ended with
    /// this restart, and it ends FAILED with its parent: a project's (`project_id`) once the project opens, as nothing reads its
    /// records before. Those `held` are this incarnation's.
    pub(crate) fn interrupt_preparations(&mut self, project_id: Option<&str>, held: impl Fn(&str) -> bool) -> io::Result<()> {
        let preparing: Vec<i64> = {
            let mut statement = self
                .connection
                .prepare("SELECT id FROM executions WHERE state='queued' AND json_extract(record,'$.waiting_reason')=?1 AND id NOT IN (SELECT execution FROM run_specs)
                    AND json_extract(invocation,'$.local_private.project_id') IS ?2")
                .map_err(db_error)?;
            let rows = statement.query_map(params![PREPARING, project_id], |row| row.get(0)).map_err(db_error)?;
            rows.collect::<Result<_, _>>().map_err(db_error)?
        };
        for id in preparing.into_iter().map(|id| id.to_string()).filter(|id| !held(id)) {
            let failure = Failure {
                status: 3,
                cause: 7,
                origin: 3,
                code: "preparation_interrupted".into(),
                message: "the machine restarted while this run was preparing; run it again".into(),
                needs_bytes: 0,
            };
            let ended = self.end_preparation(&id, Outcome::Failed(failure));
            if ended.as_ref().is_err_and(private_journal::lacks) {
                return ended.map(drop);
            }
            private_journal::done_once();
            if let Err(error) = ended {
                tracing::warn!(run = %id, "an interrupted preparation can't be read, and stays: {}", crate::private_io::kind(&error));
            }
        }
        Ok(())
    }

    /// Active executions (`state IN ('starting','running')`, ordered by `id`) as `(id, caller_id)`
    /// pairs, no caller's id for a project's: what a restart would end on an unscoped machine.
    pub(crate) fn started_ids(&self) -> io::Result<Vec<(String, Option<String>)>> {
        let mut statement = self
            .connection
            .prepare("SELECT CAST(id AS TEXT), CASE WHEN json_extract(invocation,'$.local_private') IS NULL THEN COALESCE(request_id, CAST(id AS TEXT)) END FROM executions WHERE state IN ('starting','running') ORDER BY id")
            .map_err(db_error)?;
        let rows = statement
            .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?)))
            .map_err(db_error)?;
        rows.collect::<Result<_, _>>().map_err(db_error)
    }

    /// Active execution row IDs (`state IN ('starting','running')`, ordered by `id`) without
    /// reading caller `request_id`s or payloads (used by sealed-vault update drain).
    pub(crate) fn started_execution_ids(&self) -> io::Result<Vec<String>> {
        let mut statement = self
            .connection
            .prepare("SELECT CAST(id AS TEXT) FROM executions WHERE state IN ('starting','running') ORDER BY id")
            .map_err(db_error)?;
        let rows = statement
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(db_error)?;
        rows.collect::<Result<_, _>>().map_err(db_error)
    }

    /// A run that computed nothing prepares again, as what it was bound to and its models' fetch ended with the engine that had them:
    /// whether it does. It needs its kept spec, which a child has none of, and no cancel.
    pub(crate) fn prepare_again(&mut self, id: &str) -> io::Result<bool> {
        let kept: bool = (self.connection)
            .query_row("SELECT EXISTS(SELECT 1 FROM run_specs WHERE execution=?1)", [id], |row| row.get(0))
            .map_err(db_error)?;
        let mut again = false;
        if !kept {
            return Ok(again);
        }
        self.update_with(id, None, |record| {
            again = !record.state.terminal() && !unprepared(record) && record.cancel_actor.is_none() && record.pending_completion.is_none();
            if again {
                (record.process, record.executor, record.progress) = (None, None, None);
                (record.running_revision, record.starting_at_ms, record.started_at_ms) = (0, 0, 0);
                record.state = State::Queued;
                record.waiting_reason = Some(PREPARING.into());
            }
            Ok(again)
        }, |tx, _| tx.execute("DELETE FROM triage WHERE execution=?1", [id]).map(drop).map_err(db_error))?;
        Ok(again)
    }

    /// A preparing run waits for its access, kept with its spec.
    pub(crate) fn park(&mut self, id: &str) -> io::Result<Execution> {
        self.stands(id, None, |record| {
            let preparing = record.state == State::Queued && record.waiting_reason.as_deref() == Some(PREPARING);
            if preparing {
                record.waiting_reason = Some(NEEDS_ACCESS.into());
            }
            Ok(preparing)
        })
    }

    /// A run waiting for its access prepares again: whether it was waiting.
    pub(crate) fn unpark(&mut self, id: &str) -> io::Result<bool> {
        let mut parked = false;
        self.stands(id, None, |record| {
            parked = record.state == State::Queued && record.waiting_reason.as_deref() == Some(NEEDS_ACCESS);
            if parked {
                record.waiting_reason = Some(PREPARING.into());
            }
            Ok(parked)
        })?;
        Ok(parked)
    }

    /// The preparing runs of a project, or of none, that a restart interrupted.
    pub(crate) fn interrupted_ids(&self, project_id: Option<&str>) -> io::Result<Vec<String>> {
        let mut statement = self.connection.prepare("SELECT id FROM executions JOIN run_specs ON execution=id WHERE state='queued' AND json_extract(record,'$.waiting_reason')=?1
            AND json_extract(invocation,'$.local_private.project_id') IS ?2 ORDER BY id").map_err(db_error)?;
        let rows = statement.query_map(params![PREPARING, project_id], |row| Ok(row.get::<_, i64>(0)?.to_string())).map_err(db_error)?;
        rows.collect::<Result<_, _>>().map_err(db_error)
    }

    /// Those of `ids` that still wait to be prepared, each with its signer and kept spec.
    pub(crate) fn interrupted(&self, ids: &[String]) -> io::Result<Vec<(String, String, Vec<u8>)>> {
        let mut find = self.connection.prepare("SELECT actor, spec FROM executions JOIN run_specs ON execution=id WHERE id=?1 AND state='queued' AND json_extract(record,'$.waiting_reason')=?2").map_err(db_error)?;
        let mut ready = Vec::new();
        for id in ids {
            let row: Option<(String, Vec<u8>)> = find.query_row(params![id, PREPARING], |row| Ok((row.get(0)?, row.get(1)?))).optional().map_err(db_error)?;
            let (id, Some((actor, body))) = (id.clone(), row) else { continue };
            match read_payload(&self.connection, &id, "spec", &body) {
                Ok(body) => ready.push((id, actor, body)),
                Err(error) if private_journal::lacks(&error) => {}
                Err(error) => tracing::warn!(run = %id, "private or unreadable preparation remains deferred: {}", crate::private_io::kind(&error)),
            }
        }
        Ok(ready)
    }

}

/// A memoized call's success, reusable while this machine holds every file it names: its
/// result record, keyed by its signer and computation. Each signer keeps its `MAX_HELD_MEMOS`
/// most recently used.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeldMemo {
    pub actor: String,
    pub computation: String,
    pub record: Vec<u8>,
    pub objects: Vec<String>,
}
/// Execution `id` and every row keyed by it.
/// Every sha256 digest `value` names, bare or `sha256:`, lowercased.
fn named_digests(value: &Value, found: &mut std::collections::BTreeSet<String>) {
    match value {
        Value::String(text) => {
            let hex = text.strip_prefix("sha256:").unwrap_or(text);
            if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) { found.insert(hex.to_ascii_lowercase()); }
        }
        Value::Array(items) => items.iter().for_each(|item| named_digests(item, found)),
        Value::Object(fields) => fields.values().for_each(|item| named_digests(item, found)),
        _ => {}
    }
}

fn delete_execution(tx: &rusqlite::Transaction<'_>, id: i64) -> io::Result<()> {
    for table in ["public_terminals", "run_products", "run_measurements", "run_logs", "attention_applied", "run_log_lengths",
        "package_log_dropped", "run_calls", "triage", "run_objects", "run_native_outputs", "run_specs", "root_times", "cold_times"] {
        tx.execute(&format!("DELETE FROM {table} WHERE execution=?1"), [id]).map_err(db_error)?;
    }
    tx.execute("DELETE FROM executions WHERE id=?1", [id]).map_err(db_error)?;
    Ok(())
}

fn purge_execution_ids(
    tx: &rusqlite::Transaction<'_>,
    ids: &[(i64, Option<String>)],
    wholly: bool,
) -> io::Result<PurgedExecution> {
    let mut candidates = std::collections::BTreeMap::<String, u64>::new();
    let (mut memos, mut saved) = (Vec::new(), Vec::new());
    let mut owned_uses = std::collections::BTreeSet::<String>::new();
    let mut actors = std::collections::BTreeSet::<String>::new();
    let mut execution_ids = Vec::with_capacity(ids.len());
    for (exec_id, exec_actor) in ids {
        execution_ids.push(exec_id.to_string());
        if let Some(actor) = exec_actor {
            actors.insert(actor.clone());
        }
        {
            let mut stmt = tx
                .prepare("SELECT sha256, length FROM run_objects WHERE execution=?1")
                .map_err(db_error)?;
            let rows = stmt
                .query_map([exec_id], |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)))
                .map_err(db_error)?;
            for row in rows {
                let (sha256, length) = row.map_err(db_error)?;
                if let Ok(length) = u64::try_from(length) {
                    candidates.insert(sha256, length);
                }
            }
        }
        if wholly {
            let (actor, computation, request): (Option<String>, Option<String>, Option<String>) = tx
                .query_row(
                    "SELECT json_extract(record,'$.submission.actor'), json_extract(record,'$.memo.computation'), request_id FROM executions WHERE id=?1",
                    [exec_id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .map_err(db_error)?;
            if let Some(actor) = actor.map(|actor| crate::private_io::resource_key(&actor)) {
                saved.extend(request.map(|request| (actor.clone(), request)));
                if let Some(computation) = computation {
                    candidates.extend(crate::project_objects::drop_memo(tx, &actor, &computation)?);
                    memos.push((actor, computation));
                }
            }
        }
        let native_rows: Vec<(String, String)> = {
            let mut stmt = tx
                .prepare("SELECT actor, owner FROM run_native_outputs WHERE execution=?1")
                .map_err(db_error)?;
            let rows = stmt
                .query_map([exec_id], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))
                .map_err(db_error)?;
            rows.collect::<Result<_, _>>().map_err(db_error)?
        };
        for (na, no) in native_rows {
            let source: Option<Vec<u8>> = tx
                .query_row(
                    "SELECT source FROM native_outputs WHERE actor=?1 AND owner=?2",
                    params![&na, &no],
                    |row| row.get(0),
                )
                .optional()
                .map_err(db_error)?;
            if let Some(source) = source {
                if let Ok(bytes) = private_journal::read_scoped(&format!("native:{na}:{no}"), &source) {
                    if let Ok(request) = crate::stored::decode::<crate::stored::NativeByteRetentionRequest>(&bytes) {
                        if let Some(manifest) = request.source.and_then(|s| s.manifest) {
                            let sha = tensorfs::sha256::hex(&manifest.digest);
                            candidates.insert(sha, manifest.length);
                        }
                    }
                }
            }
            let raw_owner = crate::private_io::unscoped_key(&no);
            owned_uses.insert(crate::trees::name(&raw_owner));
            tx.execute(
                "DELETE FROM native_outputs WHERE actor=?1 AND owner=?2",
                params![&na, &no],
            )
            .map_err(db_error)?;
        }
        delete_execution(tx, *exec_id)?;
    }
    // That its outputs were saved is noted of another run that made the same, or not at all.
    for (actor, run) in &saved {
        tx.execute(
            "UPDATE saved_outputs SET run_id=named.run FROM (SELECT o.sha256, e.request_id AS run FROM run_objects o \
               JOIN executions e ON e.id=o.execution WHERE e.actor=?1 AND e.request_id IS NOT NULL) named \
             WHERE actor=?1 AND run_id=?2 AND saved_outputs.sha256=named.sha256",
            params![actor, run],
        )
        .map_err(db_error)?;
        tx.execute("DELETE FROM saved_outputs WHERE actor=?1 AND run_id=?2", params![actor, run]).map_err(db_error)?;
    }
    let mut candidate_objects = Vec::new();
    for (sha256, length) in candidates {
        if wholly {
            // A lease keeps a run's output here. A run that's left names it too.
            for actor in &actors {
                tx.execute(
                    "DELETE FROM artifact_leases WHERE actor=?1 AND sha256=?2 AND id LIKE 'lease-%' \
                     AND NOT EXISTS(SELECT 1 FROM run_objects WHERE sha256=?2)",
                    params![actor, &sha256],
                )
                .map_err(db_error)?;
            }
        }
        let still_referenced: bool = tx
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM run_objects WHERE sha256=?1) \
                   OR EXISTS(SELECT 1 FROM held_memo_objects WHERE sha256=?1) \
                   OR EXISTS(SELECT 1 FROM artifact_leases WHERE sha256=?1)",
                params![&sha256],
                |row| row.get(0),
            )
            .map_err(db_error)?;
        if !still_referenced {
            for actor in &actors {
                tx.execute(
                    "DELETE FROM objects WHERE actor=?1 AND sha256=?2",
                    params![actor, &sha256],
                )
                .map_err(db_error)?;
            }
            let any_owner: bool = tx
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM objects WHERE sha256=?1)",
                    [&sha256],
                    |row| row.get(0),
                )
                .map_err(db_error)?;
            if !any_owner {
                tx.execute("DELETE FROM object_uses WHERE sha256=?1", [&sha256])
                    .map_err(db_error)?;
                if sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                    owned_uses.insert(sha256.clone());
                }
                candidate_objects.push(tensorfs::format::ObjectRef { sha256, length });
            }
        }
    }
    // Noted until they're gone from the store. A project's own go with its folder.
    if crate::private_io::current().is_none() {
        for object in &candidate_objects {
            tx.execute("INSERT OR REPLACE INTO purges_owed(name,length) VALUES(?1,?2)", params![object.sha256, object.length as i64]).map_err(db_error)?;
        }
        for name in &owned_uses {
            tx.execute("INSERT OR IGNORE INTO purges_owed(name) VALUES(?1)", [name]).map_err(db_error)?;
        }
    }
    Ok(PurgedExecution {
        execution_ids,
        candidate_objects,
        owned_uses: owned_uses.into_iter().collect(),
        memos,
        purged: true,
    })
}

fn collect_native_candidates_for_execs(
    conn: &Connection,
    actor: &str,
    exec_ids: &[i64],
    sha256: &str,
    out: &mut Vec<(String, String, tensorfs::format::ObjectRef, String)>,
) -> io::Result<()> {
    for &exec_id in exec_ids {
        let native_rows: Vec<(String, String)> = {
            let mut stmt = conn
                .prepare("SELECT actor, owner FROM run_native_outputs WHERE execution=?1 AND actor=?2")
                .map_err(db_error)?;
            let rows = stmt
                .query_map(params![exec_id, actor], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })
                .map_err(db_error)?;
            rows.collect::<Result<_, _>>().map_err(db_error)?
        };
        for (na, no) in native_rows {
            let source: Option<Vec<u8>> = conn
                .query_row(
                    "SELECT source FROM native_outputs WHERE actor=?1 AND owner=?2",
                    params![&na, &no],
                    |row| row.get(0),
                )
                .optional()
                .map_err(db_error)?;
            if let Some(source) = source {
                if let Ok(bytes) =
                    private_journal::read_scoped(&format!("native:{na}:{no}"), &source)
                {
                    if let Ok(req) =
                        crate::stored::decode::<crate::stored::NativeByteRetentionRequest>(&bytes)
                    {
                        if let Some(manifest) = req.source.and_then(|s| s.manifest) {
                            let manifest_ref = tensorfs::format::ObjectRef {
                                sha256: tensorfs::sha256::hex(&manifest.digest),
                                length: manifest.length,
                            };
                            out.push((na, no, manifest_ref, sha256.to_owned()));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Drops journal ownership and `run_objects` rows belonging strictly to `actor` for released or
/// expired leased artifacts, never touching another actor's `run_objects`, `objects`, or
/// `native_outputs`. Returns unreferenced objects only when zero actors/leases/runs/memos remain.
fn release_unleased_objects(
    tx: &rusqlite::Transaction<'_>,
    released: &[(String, String, u64)],
    now_ms: i64,
) -> io::Result<(
    PurgedExecution,
    Vec<(String, String, tensorfs::format::ObjectRef, String)>,
)> {
    let mut candidate_objects = Vec::new();
    let mut owned_uses = std::collections::BTreeSet::<String>::new();
    let mut native_candidates = Vec::new();
    let mut seen_sha = std::collections::BTreeSet::<String>::new();
    for (actor, sha256, length) in released {
        let _ = now_ms;
        let actor_held: bool = tx
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM artifact_leases WHERE actor=?1 AND sha256=?2) \
                   OR EXISTS(SELECT 1 FROM run_objects r JOIN executions e ON e.id=r.execution \
                             WHERE e.actor=?1 AND r.sha256=?2 AND e.state NOT IN ('completed','failed','canceled')) \
                   OR EXISTS(SELECT 1 FROM held_memo_objects WHERE actor=?1 AND sha256=?2)",
                params![actor, sha256],
                |row| row.get(0),
            )
            .map_err(db_error)?;
        if actor_held {
            continue;
        }
        // Collect native_outputs only from this actor's own terminal executions.
        let exec_ids: Vec<i64> = {
            let mut stmt = tx
                .prepare(
                    "SELECT r.execution FROM run_objects r JOIN executions e ON e.id=r.execution \
                     WHERE r.sha256=?1 AND e.actor=?2 AND e.state IN ('completed','failed','canceled')",
                )
                .map_err(db_error)?;
            let rows = stmt
                .query_map(params![sha256, actor], |row| row.get(0))
                .map_err(db_error)?;
            rows.collect::<Result<_, _>>().map_err(db_error)?
        };
        collect_native_candidates_for_execs(tx, actor, &exec_ids, sha256, &mut native_candidates)?;
        // Delete run_objects ONLY for this actor's own terminal executions.
        tx.execute(
            "DELETE FROM run_objects \
             WHERE sha256=?1 \
               AND execution IN (SELECT id FROM executions WHERE actor=?2 AND state IN ('completed','failed','canceled'))",
            params![sha256, actor],
        )
        .map_err(db_error)?;
        tx.execute(
            "DELETE FROM objects WHERE actor=?1 AND sha256=?2",
            params![actor, sha256],
        )
        .map_err(db_error)?;
        let still_referenced: bool = tx
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM artifact_leases WHERE sha256=?1) \
                   OR EXISTS(SELECT 1 FROM run_objects WHERE sha256=?1) \
                   OR EXISTS(SELECT 1 FROM objects WHERE sha256=?1) \
                   OR EXISTS(SELECT 1 FROM held_memo_objects WHERE sha256=?1)",
                params![sha256],
                |row| row.get(0),
            )
            .map_err(db_error)?;
        if !still_referenced && seen_sha.insert(sha256.clone()) {
            tx.execute("DELETE FROM object_uses WHERE sha256=?1", [sha256])
                .map_err(db_error)?;
            if sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                owned_uses.insert(sha256.clone());
            }
            candidate_objects.push(tensorfs::format::ObjectRef {
                sha256: sha256.clone(),
                length: *length,
            });
        }
    }
    let purged = !candidate_objects.is_empty();
    Ok((
        PurgedExecution {
            execution_ids: Vec::new(),
            candidate_objects,
            owned_uses: owned_uses.into_iter().collect(),
            memos: Vec::new(),
            purged,
        },
        native_candidates,
    ))
}

/// A run's held memo, in its project's bookkeeping when it has one.
fn hold_memo(tx: &rusqlite::Transaction<'_>, scope: Option<&api::machine::LocalPrivateStorage>, held: &HeldMemo) -> io::Result<()> {
    let Some(scope) = scope else { return crate::project_objects::hold(tx, held, MAX_HELD_MEMOS) };
    private_journal::change(scope, Change::Hold(held.clone())).map(drop)
}

/// `execution` names `objects`: in its project's bookkeeping when it has one.
fn reference_objects(tx: &rusqlite::Transaction<'_>, execution: &str, objects: &[tensorfs::format::ObjectRef]) -> io::Result<()> {
    match private_scope(tx, execution)? {
        Some(_) if objects.is_empty() => Ok(()),
        Some(scope) => private_journal::change(&scope, Change::Reference { execution: execution.to_owned(), objects: objects.to_vec() }).map(drop),
        None => crate::project_objects::reference(tx, execution, objects),
    }
}

/// The waiting reason of a run accepted before its preparation completes.
pub(crate) const PREPARING: &str = "preparing";
/// The waiting reason of a preparing run a restart interrupted, until its sender sends it again
/// with the access that stays off disk.
pub(crate) const NEEDS_ACCESS: &str = "needs_access";

/// Not yet prepared.
fn unprepared(record: &Execution) -> bool {
    record.state == State::Queued && matches!(record.waiting_reason.as_deref(), Some(PREPARING | NEEDS_ACCESS))
}

/// One run of an admission (`Journal::accept_runs`).
#[derive(Clone)]
pub(crate) struct Accepting<'a> {
    pub id: &'a str,
    pub digest: &'a str,
    pub invocation: Invocation,
    pub objects: &'a [tensorfs::format::ObjectRef],
    pub spec: &'a [u8],
}

fn accepting(tx: &rusqlite::Transaction<'_>, last_id: &std::cell::Cell<i64>, actor: &str, run: Accepting<'_>) -> io::Result<(Execution, bool)> {
    let Accepting { id, digest, invocation, objects, spec } = run;
    validate_scope(actor, id, id)?;
    let key = format!("run:{}", encoded(&(actor, stored_id(invocation.local_private.as_ref(), id)))?);
    if update_run_reserved(tx, actor, id)? {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, "This run ID is already in use by a software update."));
    }
    let prior: Option<String> = tx
        .query_row("SELECT record FROM executions WHERE idempotency_key=?1", [&key], |row| row.get(0))
        .optional()
        .map_err(db_error)?;
    if let Some(prior) = prior {
        let execution = decoded_execution(&prior)?;
        if execution.invocation.local_private.as_ref().map(|scope| &scope.project_id) != invocation.local_private.as_ref().map(|scope| &scope.project_id) {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "This run belongs to a different workspace and cannot be accessed here."));
        }
        let canceled = execution.canceled_before_acceptance && execution.state == State::Canceled;
        if !canceled && execution.submission.as_ref().map(|s| s.invocation_digest.as_str()) != Some(digest) {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "This run ID is already in use by a different request. Start a new run instead."));
        }
        return Ok((execution, false));
    }
    let context = SubmissionContext {
        actor: actor.into(),
        request_id: id.into(),
        submission_id: id.into(),
        expected_workspace_id: String::new(),
        capture_digest: String::new(),
        invocation_digest: digest.into(),
        payload_digest: String::new(),
        preparation_id: String::new(),
    };
    let execution = insert(tx, &key, last_id, invocation, Some(context), "", Some(PREPARING))?;
    reference_objects(tx, &execution.id, objects)?;
    if !spec.is_empty() {
        tx.execute("INSERT INTO run_specs(execution,spec) VALUES(?1,?2)", params![execution.id, write_payload(tx, &execution.id, "spec", spec)?]).map_err(db_error)?;
    }
    Ok((execution, true))
}

fn insert(
    tx: &rusqlite::Transaction<'_>,
    key: &str,
    last_id: &std::cell::Cell<i64>,
    mut invocation: Invocation,
    context: Option<SubmissionContext>,
    boot: &str,
    waiting: Option<&str>,
) -> io::Result<Execution> {
    if !invocation.parent.is_empty() {
        let parent: String = tx
            .query_row("SELECT record FROM executions WHERE id=?1", [&invocation.parent], |row| row.get(0))
            .map_err(db_error)?;
        let parent = decoded_execution(&parent)?;
        if invocation.local_private.as_ref().is_some_and(|scope| parent.invocation.local_private.as_ref().is_none_or(|parent| parent.project_id != scope.project_id)) {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "A sub-task cannot be moved to a different private workspace."));
        }
        invocation.local_private = parent.invocation.local_private.clone();
        invocation.root = parent.root_seq().to_string();
        invocation.family = parent.family().unwrap_or_default().into();
    }
    // Until its project has no unfinished run (`Journal::rested`).
    if let Some(scope) = &invocation.local_private {
        private_journal::change(scope, Change::Keep)?;
    }
    let objects: Vec<_> = invocation
        .inputs
        .iter()
        .filter_map(|input| {
            Some(tensorfs::format::ObjectRef {
                sha256: input.digest.strip_prefix("sha256:")?.into(),
                length: input.length,
            })
        })
        .collect();
    // Its own from here on, so that what its project's folder keeps under it is still its own if another run comes between.
    let id = private_journal::id(key, || {
        let last: i64 = tx.query_row("SELECT COALESCE(MAX(seq),0) FROM sqlite_sequence WHERE name='executions'", [], |row| row.get(0)).map_err(db_error)?;
        last_id.set(last_id.get().max(last) + 1);
        Ok(last_id.get())
    })?;
    tx.execute("INSERT INTO executions(id,idempotency_key,invocation,record,state,updated_ms,actor,request_id,submission_id) VALUES(?7,?1,?2,'{}','queued',?3,?4,?5,?6)", params![key, invocation_index(&invocation)?, timestamp(),context.as_ref().map(|context|context.actor.as_str()),context.as_ref().map(|context|stored_id(invocation.local_private.as_ref(), &context.request_id)),context.as_ref().map(|context|stored_id(invocation.local_private.as_ref(), &context.submission_id)),id]).map_err(db_error)?;
    let execution = Execution {
        id: id.to_string(),
        idempotency_key: key.into(),
        invocation,
        submission: context,
        state: State::Queued,
        revision: 1,
        accepted_at_ms: timestamp().max(0) as u64,
        finished_at_ms: 0,
        acceptance_boot_id: boot.into(),
        revision_ceiling: 1,
        history: (0, 0),
        attempt: 0,
        waiting_reason: waiting.map(String::from),
        waiting: None,
        place: None,
        process: None,
        cancel_actor: None,
        canceled_before_acceptance: false,
        completed_units: 0,
        progress: None,
        progress_at_ms: 0,
        running_revision: 0,
        starting_at_ms: 0,
        started_at_ms: 0,
        executed_ms: 0,
        width: 0,
        fetched: None,
        needs: None,
        needs_vram: None,
        size: None,
        sized: false,
        executor: None,
        result: None,
        pending_completion: None,
        failure: None,
        memo: CallMemo::default(),
    };
    tx.execute(
        "UPDATE executions SET record=?1 WHERE id=?2",
        params![encoded_execution(&execution, None)?, execution.id],
    )
    .map_err(db_error)?;
    reference_objects(tx, &execution.id, &objects)?;
    Ok(execution)
}

impl Journal {
    pub(crate) fn get(&self, id: &str) -> io::Result<Execution> {
        let value: Option<String> = self
            .connection
            .query_row("SELECT record FROM executions WHERE id=?1", [id], |row| {
                row.get(0)
            })
            .optional()
            .map_err(db_error)?;
        let value = value
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "execution does not exist"))?;
        decoded_execution(&value)
    }

    /// The run `actor` sent as `request_id`; with no actor, the one any client sent.
    pub(crate) fn get_public(&self, actor: Option<&str>, request_id: &str) -> io::Result<Execution> {
        let value: Option<String> = self
            .connection
            .query_row(
                "SELECT record FROM executions WHERE (actor=?1 OR ?1 IS NULL AND actor IS NOT NULL) AND request_id=?2 LIMIT 1",
                params![actor, stored_id(crate::private_io::current().as_ref(), request_id)],
                |row| row.get(0),
            )
            .optional()
            .map_err(db_error)?;
        decoded_execution(&value.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "public execution does not exist for this actor",
            )
        })?)
    }

    /// Every public run `(actor, stored_request_id)` recorded in this journal.
    pub(crate) fn public_run_ids(&self) -> io::Result<Vec<(String, String)>> {
        let mut statement = self
            .connection
            .prepare("SELECT actor, request_id FROM executions WHERE actor IS NOT NULL AND request_id IS NOT NULL")
            .map_err(db_error)?;
        let rows = statement
            .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))
            .map_err(db_error)?;
        rows.map(|row| row.map_err(db_error)).collect()
    }

    /// Closure is a durable acceptance tombstone, never implicit execution cancellation. With no
    /// actor, every client's runs.
    pub(crate) fn actor_page(
        &self,
        actor: Option<&str>,
        after: u64,
        before: u64,
        newest: bool,
        states: &[String],
        limit: usize,
    ) -> io::Result<Vec<Execution>> {
        let states: Vec<&str> = states
            .iter()
            .map(|s| {
                if s == "succeeded" {
                    "completed"
                } else {
                    s.as_str()
                }
            })
            .collect();
        let sql=format!("SELECT record FROM executions WHERE (actor=?1 OR ?1 IS NULL AND actor IS NOT NULL) AND id>?2 AND (?3=0 OR id<?3) AND (?4='[]' OR state IN (SELECT value FROM json_each(?4))) ORDER BY id {} LIMIT ?5",if newest{"DESC"}else{"ASC"});
        let mut statement = self.connection.prepare(&sql).map_err(db_error)?;
        let records = statement
            .query_map(
                params![
                    actor,
                    after.min(i64::MAX as u64) as i64,
                    before.min(i64::MAX as u64) as i64,
                    encoded(&states)?,
                    limit.min(256) as i64
                ],
                |row| row.get::<_, String>(0),
            )
            .map_err(db_error)?;
        records
            .map(|record| record.map_err(db_error))
            .collect::<io::Result<Vec<_>>>()
            .map(readable)
    }

    /// Accepted history remains evidence of use even after every execution is terminal.
    /// Whether a job (any run asked of this machine: a call, a warm-up, an upload) is queued or
    /// running, and when the last one ended: `since` or later. One waiting for its sender's access
    /// (`NEEDS_ACCESS`) is none: a sender that never comes back leaves the machine idle.
    /// A record changed since `since` is the only one that can have stopped after it, so each
    /// sample reads only what changed.
    pub(crate) fn jobs(&self, since: i64) -> io::Result<(bool, i64)> {
        self.connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM executions WHERE state IN ('queued','starting','running')
                   AND COALESCE(json_extract(record,'$.waiting_reason'),'')<>?2),
                 (SELECT MAX(json_extract(record,'$.finished_at_ms')) FROM executions
                   WHERE updated_ms>=?1 AND state IN ('completed','failed','canceled'))",
                params![since, NEEDS_ACCESS],
                |row| Ok((row.get(0)?, row.get::<_, Option<i64>>(1)?.unwrap_or(0).max(since))),
            )
            .map_err(db_error)
    }

    pub(crate) fn nonterminal(&self, limit: usize) -> io::Result<Vec<Execution>> {
        self.selected("SELECT record FROM executions WHERE state IN ('queued','starting','running') ORDER BY id LIMIT ?1", limit)
    }

    pub(crate) fn active(&self, limit: usize) -> io::Result<Vec<Execution>> {
        self.selected("SELECT record FROM executions WHERE state IN ('starting','running') ORDER BY id LIMIT ?1", limit)
    }

    /// Every run ready to dispatch, by its root's acceptance, then its own.
    pub(crate) fn ready(&self) -> io::Result<Vec<Execution>> {
        let mut statement = self.connection.prepare("SELECT record FROM executions WHERE state='queued' AND json_extract(record,'$.waiting_reason') IS NULL ORDER BY CAST(COALESCE(NULLIF(json_extract(record,'$.invocation.root'),''),id) AS INTEGER), id").map_err(db_error)?;
        let records = statement
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(db_error)?;
        records
            .map(|record| record.map_err(db_error))
            .collect::<io::Result<Vec<_>>>()
            .map(readable)
    }

    /// Includes terminal requests: their retained executor may still own a context.
    /// Read only birth metadata in bounded pages, never materialize old results.
    pub(crate) fn gpu_births_after(
        &self,
        after: u64,
        limit: usize,
    ) -> io::Result<Vec<(u64, Birth)>> {
        let mut statement = self.connection.prepare("SELECT id,json_extract(record,'$.process') FROM executions WHERE id>?1 AND (json_extract(record,'$.invocation.degree')>0) AND json_extract(record,'$.process') IS NOT NULL ORDER BY id LIMIT ?2").map_err(db_error)?;
        let rows = statement
            .query_map(
                params![
                    after.min(i64::MAX as u64) as i64,
                    limit.min(i64::MAX as usize) as i64
                ],
                |row| Ok((row.get::<_, u64>(0)?, row.get::<_, String>(1)?)),
            )
            .map_err(db_error)?;
        rows.map(|row| {
            let (id, birth) = row.map_err(db_error)?;
            Ok((id, serde_json::from_str(&birth).map_err(db_error)?))
        })
        .collect()
    }

    /// What a completed root took here, for the times of later ones (`estimate`): none for a
    /// child, which its root's time holds, or for one answered without running.
    fn timed(tx: &rusqlite::Transaction<'_>, record: &Execution) -> io::Result<()> {
        let invocation = &record.invocation;
        if invocation.local_private.is_some() || !invocation.parent.is_empty() || record.executed_ms == 0 || record.memo.memoized {
            return Ok(());
        }
        let ran = Ran::of(tx, record)?;
        let size = encoded(&record.size.clone().unwrap_or_else(|| api::machine::JobSize::of(&invocation.input)))?;
        let function = function_key(&invocation.package, &invocation.entrypoint);
        let memory_limit_bytes = record
            .executor
            .as_ref()
            .map_or(0, |e| e.memory_limit_bytes)
            .min(i64::MAX as u64) as i64;
        // Its first call here under this memory-limit regime: its plan compiled as it ran, so its time is the cold one (cl-967, cl-1452).
        let cold = tx
            .query_row(
                "SELECT 1 FROM root_times WHERE function=?1 AND memory_limit_bytes=?2 AND execution<>?3 LIMIT 1",
                params![function, memory_limit_bytes, record.id],
                |_| Ok(()),
            )
            .optional()
            .map_err(db_error)?
            .is_none();
        if cold {
            tx.execute("INSERT OR REPLACE INTO cold_times(execution) VALUES(?1)", params![record.id]).map_err(db_error)?;
        }
        tx.execute(
            "INSERT OR REPLACE INTO root_times(execution,function,width,size,ms,load_ms,memory_limit_bytes) VALUES(?1,?2,?3,?4,?5,?6,?7)",
            params![record.id, function, record.width, size, record.executed_ms.saturating_sub(ran.waited_ms) as i64, ran.load_ms as i64, memory_limit_bytes],
        )
        .map_err(db_error)?;
        Ok(())
    }

    /// The newest `limit` times of `function` here (`function_key`) under the matching
    /// `memory_limit_bytes` regime (`0`: uncapped), newest first (`cl-1452`).
    pub(crate) fn run_times(&self, function: &str, limit: usize, memory_limit_bytes: u64) -> io::Result<Vec<RunTime>> {
        let cap = memory_limit_bytes.min(i64::MAX as u64) as i64;
        let mut statement = self.connection
            .prepare("SELECT r.width,r.size,r.ms,r.load_ms,c.execution IS NOT NULL FROM root_times r LEFT JOIN cold_times c ON c.execution=r.execution WHERE r.function=?1 AND r.memory_limit_bytes=?2 ORDER BY r.execution DESC LIMIT ?3")
            .map_err(db_error)?;
        let rows = statement
            .query_map(params![function, cap, limit.min(i64::MAX as usize) as i64], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?, row.get::<_, i64>(2)?, row.get::<_, i64>(3)?, row.get::<_, bool>(4)?))
            })
            .map_err(db_error)?;
        rows.map(|row| {
            let (width, size, ms, load_ms, cold) = row.map_err(db_error)?;
            Ok(RunTime { width: width as u32, size: serde_json::from_str(&size).unwrap_or_default(), ms: ms as f64, load_ms: load_ms as f64, cold })
        })
        .collect()
    }

    /// What `function`'s newest run here reads of each checkpoint, in place of what one before read of that one (cl-967), each kept
    /// apart (cl-1104): two boxes of one function on different checkpoints are each quoted by what is here of their own.
    pub(crate) fn record_reads(&mut self, function: &str, reads: &[FunctionRead]) -> io::Result<()> {
        let tx = self.connection.transaction().map_err(db_error)?;
        for read in reads {
            tx.execute(
                "INSERT OR REPLACE INTO function_reads(function,checkpoint,model,components,bytes) VALUES(?1,?2,?3,?4,?5)",
                params![function, read.checkpoint, read.model, encoded(&read.components)?, read.bytes as i64],
            )
            .map_err(db_error)?;
        }
        commit(tx)
    }

    /// Each function's newest reads here (`record_reads`), by function.
    pub(crate) fn function_reads(&self) -> io::Result<Vec<(String, FunctionRead)>> {
        let mut statement = self.connection
            .prepare("SELECT function,checkpoint,model,components,bytes FROM function_reads ORDER BY function,checkpoint")
            .map_err(db_error)?;
        let rows = statement
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?, row.get::<_, String>(3)?, row.get::<_, i64>(4)?))
            })
            .map_err(db_error)?;
        rows.map(|row| {
            let (function, checkpoint, model, components, bytes) = row.map_err(db_error)?;
            let components = serde_json::from_str(&components).unwrap_or_default();
            Ok((function, FunctionRead { checkpoint, model, components, bytes: bytes.max(0) as u64 }))
        })
        .collect()
    }

    /// Each timed function's newest `limit` times here under `memory_limit_bytes` (`0`: uncapped),
    /// newest first (`StatusFrame::times`, `cl-1452`).
    pub(crate) fn all_run_times(&self, limit: usize, memory_limit_bytes: u64) -> io::Result<Vec<api::machine::Timed>> {
        let cap = memory_limit_bytes.min(i64::MAX as u64) as i64;
        let mut statement = self.connection
            .prepare("SELECT r.function,r.width,r.size,r.ms,r.load_ms,c.execution IS NOT NULL FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY function ORDER BY execution DESC) AS n FROM root_times WHERE memory_limit_bytes=?1) r LEFT JOIN cold_times c ON c.execution=r.execution WHERE r.n <= ?2 ORDER BY r.function, r.execution DESC")
            .map_err(db_error)?;
        let rows = statement
            .query_map(params![cap, limit.min(i64::MAX as usize) as i64], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?, row.get::<_, String>(2)?, row.get::<_, i64>(3)?, row.get::<_, i64>(4)?, row.get::<_, bool>(5)?))
            })
            .map_err(db_error)?;
        let mut timed: Vec<api::machine::Timed> = vec![];
        for row in rows {
            let (function, width, size, ms, load_ms, cold) = row.map_err(db_error)?;
            if timed.last().is_none_or(|last| last.function != function) {
                timed.push(api::machine::Timed { function, runs: vec![], reads: vec![] });
            }
            let run = RunTime { width: width as u32, size: serde_json::from_str(&size).unwrap_or_default(), ms: ms as f64, load_ms: load_ms as f64, cold };
            timed.last_mut().expect("pushed").runs.push(run);
        }
        Ok(timed)
    }

    fn selected(&self, query: &str, limit: usize) -> io::Result<Vec<Execution>> {
        let mut statement = self.connection.prepare(query).map_err(db_error)?;
        let records = statement
            .query_map([limit.min(i64::MAX as usize) as i64], |row| {
                row.get::<_, String>(0)
            })
            .map_err(db_error)?;
        records
            .map(|record| record.map_err(db_error))
            .collect::<io::Result<Vec<_>>>()
            .map(readable)
    }

    fn update(
        &mut self,
        id: &str,
        change: impl FnOnce(&mut Execution) -> io::Result<bool>,
    ) -> io::Result<Execution> {
        self.update_observed(id, None, change)
    }

    fn update_observed(
        &mut self,
        id: &str,
        progress: Option<&ProgressSnapshot>,
        change: impl FnOnce(&mut Execution) -> io::Result<bool>,
    ) -> io::Result<Execution> {
        self.update_with(id, progress, change, |_, _| Ok(()))
    }

    /// One durable transition; `also` writes in the same transaction, after the record has
    /// its new revision, only when the transition changed it.
    fn update_with(
        &mut self,
        id: &str,
        progress: Option<&ProgressSnapshot>,
        change: impl FnOnce(&mut Execution) -> io::Result<bool>,
        also: impl FnOnce(&rusqlite::Transaction<'_>, &Execution) -> io::Result<()>,
    ) -> io::Result<Execution> {
        let before = self.write_records(id);
        let waits = before.is_ok();
        // Its history takes nothing after its end, so the end isn't written before what it was asked to take.
        let change = |record: &mut Execution| {
            let ended = record.state.terminal();
            let changed = change(record)?;
            match before {
                Err(unwritten) if !ended && record.state.terminal() => Err(unwritten),
                _ => Ok(changed),
            }
        };
        match waits {
            true => self.commit(id, progress, change, also),
            false => self.at_once(|journal| journal.commit(id, progress, change, also)),
        }
    }
    /// One change of where a run stands: it asks nothing of a project's folder, so it's written whatever that does. Its end is none:
    /// that waits for its history (`update_with`).
    fn stands(&mut self, id: &str, progress: Option<&ProgressSnapshot>, change: impl FnOnce(&mut Execution) -> io::Result<bool>) -> io::Result<Execution> {
        self.commit(id, progress, |record| {
            let changed = change(record)?;
            debug_assert!(!changed || !record.state.terminal(), "an end is written after its history");
            Ok(changed)
        }, |_, _| Ok(()))
    }
    /// Writes what run `id`'s history is yet to take (`Records`), in order, up to the first that can't be now.
    pub(crate) fn write_records(&mut self, id: &str) -> io::Result<()> {
        use crate::run_table::What;
        let records = self.records.clone();
        while let Some(record) = records.next(id) {
            let (progress, at_ms) = (record.progress.as_ref(), record.at_ms);
            let written = crate::private_io::within(record.private.clone(), || match &record.what {
                What::Log(line) => self.append_log(id, progress, at_ms, line).map(drop),
                What::PackageLog(line) => self.append_package_log(id, progress, at_ms, line).map(drop),
                What::Call { child, body } => self.append_call(id, progress, at_ms, child, body).map(drop),
                What::Measurements(bytes) => self.record_measurements(id, bytes),
                What::Attention => self.apply_attention(id),
            });
            // Said in the machine's log, where nothing of a project's or an encrypted machine's goes (`private_io::warning`).
            let why = |error: &io::Error| (!self.in_memory && record.private.is_none()).then(|| error.to_string());
            match written {
                Ok(()) => {
                    records.written(id, None);
                    private_journal::done_once();
                }
                Err(error) if private_journal::lacks(&error) => {
                    records.back(id, record, None);
                    return Err(error);
                }
                Err(error) if unwritten(&error) => {
                    let why = why(&error);
                    records.back(id, record, why);
                    return Err(error);
                }
                // The run is gone, or locked away with its project.
                Err(error) if error.kind() == io::ErrorKind::NotFound || crate::sealed_vault::downcast_locked(&error).is_some() => records.written(id, None),
                Err(error) => records.written(id, Some(why(&error))),
            }
        }
        Ok(())
    }
    /// Where the records of its runs are asked for.
    pub(crate) fn records(&self) -> std::sync::Arc<crate::run_table::Records> {
        self.records.clone()
    }
    /// `update_with`'s transaction.
    fn commit(
        &mut self,
        id: &str,
        progress: Option<&ProgressSnapshot>,
        change: impl FnOnce(&mut Execution) -> io::Result<bool>,
        also: impl FnOnce(&rusqlite::Transaction<'_>, &Execution) -> io::Result<()>,
    ) -> io::Result<Execution> {
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(db_error)?;
        let (record, ended) = Self::transition(&tx, id, progress, change, also)?;
        commit(tx)?;
        if ended {
            self.ended(&record);
        }
        Ok(record)
    }
    /// `record` ended just now. A root's outcome is still to be written (`said`).
    fn ended(&mut self, record: &Execution) {
        let Some(project) = &record.invocation.local_private else { return };
        crate::private_io::finished(&project.project_id, &execution_context(&record.id));
        if record.invocation.parent.is_empty() {
            self.unsaid.insert(record.id.clone(), project.project_id.clone());
        }
        self.rested(Some(project));
    }
    /// Other programs may write to `project`'s records again (`insert`) if each of its runs here has ended, with its outcome written.
    fn rested(&self, project: Option<&api::machine::LocalPrivateStorage>) {
        let Some(project) = project else { return };
        let unsaid = self.unsaid.values().any(|of| *of == project.project_id);
        if !unsaid && matches!(self.private_active(&project.project_id), Ok(false)) {
            private_journal::rests(&project.project_id);
        }
    }
    /// The record as `change` left it, and whether it ended by that.
    fn transition(
        tx: &rusqlite::Transaction<'_>,
        id: &str,
        progress: Option<&ProgressSnapshot>,
        change: impl FnOnce(&mut Execution) -> io::Result<bool>,
        also: impl FnOnce(&rusqlite::Transaction<'_>, &Execution) -> io::Result<()>,
    ) -> io::Result<(Execution, bool)> {
        let record: Option<String> = tx
            .query_row("SELECT record FROM executions WHERE id=?1", [id], |row| {
                row.get(0)
            })
            .optional()
            .map_err(db_error)?;
        let (mut record, was) = decoded_naming(&record.ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "execution does not exist")
        })?)?;
        if record.state == State::Unknown {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "execution state was written by a newer machine: `cozy machine update <machine>` reads it",
            ));
        }
        let was_terminal = record.state.terminal();
        let running_since = (record.state == State::Running).then_some(record.started_at_ms);
        let changed = change(&mut record)?;
        if let Some(since) = running_since.filter(|&s| s > 0 && record.state != State::Running && record.started_at_ms > 0) {
            let now = timestamp().max(0) as u64;
            record.executed_ms += now.saturating_sub(since);
        }
        let observed =
            !was_terminal && progress.is_some_and(|progress| progress.overlay(&mut record));
        if changed || observed {
            if record.state.terminal() && record.finished_at_ms == 0 {
                record.finished_at_ms = timestamp().max(0) as u64;
            }
            // Every durable mutation jumps past all volatile cursors the former owner
            // could have published, even when its progress snapshot was lost.
            record.revision = record
                .revision
                .max(record.revision_ceiling)
                .checked_add(1)
                .ok_or_else(|| db_error("execution observation cursor exhausted"))?;
            record.revision_ceiling = if record.observed() {
                record
                    .revision
                    .checked_add(REVISION_WINDOW)
                    .ok_or_else(|| db_error("execution observation cursor exhausted"))?
            } else {
                record.revision
            };
            if record.history.1 == ENTERING {
                record.history.1 = record.revision;
            }
            tx.execute(
                "UPDATE executions SET record=?1,state=?2,updated_ms=?3 WHERE id=?4",
                params![encoded_execution(&record, was)?, record.state.name(), timestamp(), id],
            )
            .map_err(db_error)?;
            if !was_terminal && record.state.terminal() {
                tx.execute("DELETE FROM run_specs WHERE execution=?1", [id]).map_err(db_error)?;
            }
            // Its time is for later quotes: one that can't be kept never fails the run.
            if !was_terminal && record.state == State::Completed {
                if let Err(error) = Self::timed(tx, &record).or_else(|error| if private_journal::lacks(&error) { Ok(()) } else { Err(error) }) {
                    tracing::warn!(run = %record.id, "its time for later estimates isn't kept: {error}");
                }
            }
            also(tx, &record)?;
        }
        let ended = !was_terminal && record.state.terminal();
        Ok((record, ended))
    }

    /// Journal one product on a started execution's output log. Its event sequence is the
    /// transition's revision, so products interleave with every other observed change.
    pub(crate) fn append_product(
        &mut self,
        id: &str,
        progress: Option<&ProgressSnapshot>,
        product: &[u8],
    ) -> io::Result<u64> {
        let record = self.update_with(
            id,
            progress,
            |record| {
                if record.state.terminal() || record.state == State::Queued {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "only a running execution publishes products",
                    ));
                }
                record.enters_history();
                Ok(true)
            },
            |tx, record| {
                tx.execute(
                    "INSERT INTO run_products(execution,sequence,at_ms,product) VALUES(?1,?2,?3,?4)",
                    params![id, record.revision as i64, timestamp(), write_payload(tx, id, &format!("product:{}", record.revision), product)?],
                )
                .map_err(db_error)?;
                Ok(())
            },
        )?;
        Ok(record.revision)
    }

    /// One line of the run's log the machine itself writes (a `log` event: a warning about
    /// its request), at the next sequence.
    pub(crate) fn append_log(
        &mut self,
        id: &str,
        progress: Option<&ProgressSnapshot>,
        at_ms: i64,
        line: &[u8],
    ) -> io::Result<u64> {
        self.append_entry("INSERT INTO run_logs(execution,sequence,at_ms,record) VALUES(?1,?2,?3,?4)", id, progress, at_ms, line)
    }
    /// A package's log line on a root run's log while the log holds fewer than
    /// `PACKAGE_LOG_LINES` lines and the line fits in `PACKAGE_LOG_BYTES`; past that, one
    /// `PACKAGE_LOG_DROPPED` notice and nothing more. True when a line was written.
    pub(crate) fn append_package_log(
        &mut self,
        root: &str,
        progress: Option<&ProgressSnapshot>,
        at_ms: i64,
        line: &[u8],
    ) -> io::Result<bool> {
        let (lines, bytes): (u64, u64) = self
            .connection
            .query_row(
                "SELECT COUNT(*),COALESCE(SUM(COALESCE(n.length,LENGTH(l.record))),0) FROM run_logs l LEFT JOIN run_log_lengths n ON n.execution=l.execution AND n.sequence=l.sequence WHERE l.execution=?1",
                [root],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .map_err(db_error)?;
        if lines < PACKAGE_LOG_LINES && bytes + line.len() as u64 <= PACKAGE_LOG_BYTES {
            self.append_log(root, progress, at_ms, line)?;
            return Ok(true);
        }
        let noticed: bool = self
            .connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM package_log_dropped WHERE execution=?1) OR EXISTS(SELECT 1 FROM run_logs WHERE execution=?1 AND record=?2)",
                params![root, PACKAGE_LOG_DROPPED],
                |row| row.get(0),
            )
            .map_err(db_error)?;
        if noticed {
            return Ok(false);
        }
        self.append_log(root, progress, at_ms, PACKAGE_LOG_DROPPED)?;
        Ok(true)
    }
    /// A call of the run applied its attention pin: the pin is the root run's, whichever call
    /// holds the attention sites.
    pub(crate) fn apply_attention(&mut self, id: &str) -> io::Result<()> {
        let root = self.get(id)?.root_seq().to_string();
        self.connection
            .execute(
                "INSERT OR IGNORE INTO attention_applied(execution) VALUES(?1)",
                [&root],
            )
            .map_err(db_error)?;
        Ok(())
    }
    /// A root run completing with a pin none of its calls applied says so in its log: an
    /// unused request field warns, never fails.
    pub(crate) fn warn_unapplied_attention(
        &mut self,
        id: &str,
        progress: Option<&ProgressSnapshot>,
    ) -> io::Result<()> {
        let record = self.get(id)?;
        let pin = &record.invocation.attention_kernel;
        if pin.is_empty() || !record.invocation.parent.is_empty() || record.state.terminal() {
            return Ok(());
        }
        self.write_records(id)?;
        let applied: bool = self
            .connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM attention_applied WHERE execution=?1)",
                [id],
                |row| row.get(0),
            )
            .map_err(db_error)?;
        if applied {
            return Ok(());
        }
        let text = format!("attention pin {pin} was never applied");
        let line = serde_json::to_vec(&serde_json::json!({"level": "warning", "text": text}))?;
        self.append_log(id, progress, timestamp(), &line).map(drop)
    }
    fn append_entry(
        &mut self,
        insert: &str,
        id: &str,
        progress: Option<&ProgressSnapshot>,
        at_ms: i64,
        entry: &[u8],
    ) -> io::Result<u64> {
        let record = self.update_with(
            id,
            progress,
            |record| {
                record.enters_history();
                Ok(!record.state.terminal())
            },
            |tx, record| {
                tx.execute(insert, params![id, record.revision as i64, at_ms, write_payload(tx, id, &format!("log:{}", record.revision), entry)?])
                    .map_err(db_error)?;
                tx.execute("INSERT OR REPLACE INTO run_log_lengths(execution,sequence,length) VALUES(?1,?2,?3)", params![id, record.revision as i64, entry.len() as i64]).map_err(db_error)?;
                if entry == PACKAGE_LOG_DROPPED { tx.execute("INSERT OR IGNORE INTO package_log_dropped(execution) VALUES(?1)", [id]).map_err(db_error)?; }
                Ok(())
            },
        )?;
        Ok(record.revision)
    }
    /// One settled call of the run (a `call` event: a child run, or an effect such as its
    /// weights publication) at the next sequence, once per `call`; None when it is already
    /// in the log or the run has ended.
    pub(crate) fn append_call(
        &mut self,
        id: &str,
        progress: Option<&ProgressSnapshot>,
        at_ms: i64,
        call: &str,
        body: &[u8],
    ) -> io::Result<Option<u64>> {
        let known: bool = self
            .connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM run_calls WHERE execution=?1 AND call=?2)",
                params![id, call],
                |row| row.get(0),
            )
            .map_err(db_error)?;
        if known {
            return Ok(None);
        }
        let mut appended = false;
        let record = self.update_with(
            id,
            progress,
            |record| {
                record.enters_history();
                Ok(!record.state.terminal())
            },
            |tx, record| {
                appended = true;
                tx.execute(
                    "INSERT INTO run_calls(execution,sequence,at_ms,call,record) VALUES(?1,?2,?3,?4,?5)",
                    params![id, record.revision as i64, at_ms, call, write_payload(tx, id, &format!("call:{}", record.revision), body)?],
                )
                .map_err(db_error)?;
                Ok(())
            },
        )?;
        Ok(appended.then_some(record.revision))
    }
    /// Of ended root `record`'s time running, that in which it only waited for its calls (`Ran`), in ms.
    pub(crate) fn waited(&self, record: &Execution) -> io::Result<u64> {
        Ok(Ran::of(&self.connection, record)?.waited_ms)
    }
    /// The execution's settled calls after sequence `after`, oldest first.
    pub(crate) fn calls(&self, id: &str, after: u64) -> io::Result<Vec<StoredProduct>> {
        stored(&self.connection, CALLS, id, after)
    }
    /// Its log lines, likewise.
    pub(crate) fn logs(&self, id: &str, after: u64) -> io::Result<Vec<StoredProduct>> {
        stored(&self.connection, "SELECT sequence,at_ms,record FROM run_logs WHERE execution=?1 AND sequence>?2 ORDER BY sequence", id, after)
    }

    /// What the execution's executor measured of its latest attempt (`run watch`).
    pub(crate) fn record_measurements(&mut self, id: &str, measurements: &[u8]) -> io::Result<()> {
        let body = write_payload(&self.connection, id, "measurements", measurements)?;
        recorded(|| {
            self.connection.execute(
                "INSERT INTO run_measurements(execution,measurements) VALUES(?1,?2)
                 ON CONFLICT(execution) DO UPDATE SET measurements=excluded.measurements",
                params![id, body],
            )
        })
        .map(drop)
    }
    pub(crate) fn measurements(&self, id: &str) -> io::Result<Option<Vec<u8>>> {
        let body: Option<Vec<u8>> = self.connection.query_row("SELECT measurements FROM run_measurements WHERE execution=?1", [id], |row| row.get(0)).optional().map_err(db_error)?;
        match body.map(|body| read_payload(&self.connection, id, "measurements", &body)).transpose() {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            read => read,
        }
    }

    /// Its outputs, likewise.
    pub(crate) fn products(&self, id: &str, after: u64) -> io::Result<Vec<StoredProduct>> {
        stored(&self.connection, "SELECT sequence,at_ms,product FROM run_products WHERE execution=?1 AND sequence>?2 ORDER BY sequence", id, after)
    }
    /// Does `then` once, as this connection comes to read `table`.
    #[cfg(test)]
    pub(crate) fn as_it_reads(&mut self, table: &'static str, then: impl FnOnce() + Send + 'static) {
        use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
        let mut then = Some(then);
        let hook = move |asked: AuthContext<'_>| {
            if matches!(asked.action, AuthAction::Read { table_name, .. } if table_name == table) {
                if let Some(then) = then.take() {
                    then();
                }
            }
            Authorization::Allow
        };
        self.connection.authorizer(Some(hook)).unwrap();
    }

    /// Only one dispatcher can claim a never-started attempt, on `width` GPUs.
    pub(crate) fn claim(&mut self, id: &str, width: u32) -> io::Result<bool> {
        // An ended run's record is only in its project's folder, which isn't asked for a claim.
        if self.state(id)? != State::Queued { return Ok(false); }
        let mut claimed = false;
        self.stands(id, None, |record| {
            if record.state != State::Queued {
                return Ok(false);
            }
            record.state = State::Starting;
            record.starting_at_ms = timestamp().max(0) as u64;
            record.width = width;
            record.attempt += 1;
            record.waiting_reason = None;
            claimed = true;
            Ok(true)
        })?;
        Ok(claimed)
    }

    /// A never-authorized attempt the machine's own restart interrupted is dispatched again at
    /// once: nothing of it ran, and the restart was not its failure. Called after exact
    /// termination.
    pub(crate) fn requeue_unstarted(&mut self, id: &str) -> io::Result<Execution> {
        self.update(id, |record| {
            if record.state != State::Starting || record.pending_completion.is_some() {
                return Err(db_error(
                    "only a never-authorized attempt without an outcome may return to queued",
                ));
            }
            record.process = None;
            record.waiting_reason = None;
            record.state = if record.cancel_actor.is_some() {
                State::Canceled
            } else {
                State::Queued
            };
            Ok(true)
        })
    }

    /// A job that cannot start ends FAILED with its reason, never parked to wait or queued to
    /// fail again: every job ends completed or failed, and the user resubmits.
    pub(crate) fn fail_unstarted(&mut self, id: &str, failure: Failure) -> io::Result<Execution> {
        self.update(id, |record| {
            if !matches!(record.state, State::Queued | State::Starting) {
                return Ok(false);
            }
            record.process = None;
            record.waiting_reason = None;
            record.state = if record.cancel_actor.is_some() {
                State::Canceled
            } else {
                record.failure = Some(failure.clone().encode());
                State::Failed
            };
            Ok(true)
        })
    }

    /// Authorized, but the request never reached a handler: a retained executor's channel was
    /// gone before Invoke (PrepareRequest enters none). After its exact termination the attempt
    /// stays claimed, back to awaiting its first executor.
    pub(crate) fn redeliver(&mut self, id: &str) -> io::Result<Execution> {
        self.update(id, |record| {
            if !matches!(record.state, State::Starting | State::Running) || record.pending_completion.is_some() {
                return Err(db_error("only an active attempt without an outcome is redelivered"));
            }
            record.process = None;
            record.executor = None;
            record.starting_at_ms = timestamp().max(0) as u64;
            record.started_at_ms = 0;
            record.state = if record.cancel_actor.is_some() {
                State::Canceled
            } else {
                State::Starting
            };
            Ok(true)
        })
    }

    /// See [`Execution::wait_for_vram`].
    pub(crate) fn wait_for_vram(&mut self, id: &str, needs: u64) -> io::Result<Execution> {
        self.update(id, |record| record.wait_for_vram(needs).map(|()| true))
    }

    /// The GPUs root `id` took as its first call bound its lane (cl-1187): what its later calls and its time count.
    pub(crate) fn set_width(&mut self, id: &str, width: u32) -> io::Result<()> {
        self.stands(id, None, |record| {
            let changed = !record.state.terminal() && record.width != width;
            if changed {
                record.width = width;
            }
            Ok(changed)
        })
        .map(drop)
    }

    /// Its weights downloaded from `from` to `to` (Unix ms) while it waited on them (`access::meter`).
    pub(crate) fn fetched(&mut self, id: &str, from: u64, to: u64) -> io::Result<()> {
        self.update(id, |record| {
            if record.state.terminal() {
                return Ok(false);
            }
            record.fetched = Some((from, to));
            Ok(true)
        })
        .map(drop)
    }

    /// What its machine had of what it loads and what it fetches for it, as first reckoned: what a fetch before its call brought
    /// was fetched for it too.
    pub(crate) fn needs(&mut self, id: &str, account: Account) -> io::Result<()> {
        self.update(id, |record| {
            if record.state.terminal() || record.needs.is_some() && !account.unagreed {
                return Ok(false);
            }
            record.needs = Some(account);
            Ok(true)
        })
        .map(drop)
    }

    /// Its size as its plan read it (cl-1286), once.
    pub(crate) fn size(&mut self, id: &str, size: api::machine::JobSize) -> io::Result<()> {
        self.update(id, |record| {
            if record.state.terminal() || record.size.is_some() {
                return Ok(false);
            }
            (record.sized, record.size) = (size.declared, Some(size));
            Ok(true)
        })
        .map(drop)
    }

    /// Called once the attempt's executor exists, before its Invoke.
    pub(crate) fn register_process(&mut self, id: &str, process: Birth) -> io::Result<Execution> {
        self.stands(id, None, |record| {
            if record.state != State::Starting || record.process.is_some() {
                return Err(db_error("attempt is not awaiting its first executor"));
            }
            record.process = Some(process);
            Ok(true)
        })
    }

    /// Reserve a log cursor before the transition's snapshot cursor. A log cannot hide a
    /// terminal/status snapshot at the same cursor; both are written in the same transaction.
    fn phase_revision(record: &mut Execution) -> io::Result<()> {
        record.revision_ceiling = record.revision.max(record.revision_ceiling)
            .checked_add(1).ok_or_else(|| db_error("execution observation cursor exhausted"))?;
        Ok(())
    }
    /// The log line of `phase`, reached now.
    pub(crate) fn phase_line(mut phase: Value) -> io::Result<Vec<u8>> {
        phase["at_ns"] = (now().as_nanos().min(u64::MAX as u128) as u64).into();
        Ok(serde_json::to_vec(&serde_json::json!({"level": "info", "text": phase.to_string()}))?)
    }
    fn phase_log(tx: &rusqlite::Transaction<'_>, record: &Execution, phase: Value) -> io::Result<()> {
        let line = Self::phase_line(phase)?;
        let sequence = record.revision.checked_sub(1).ok_or_else(|| db_error("phase cursor absent"))?;
        tx.execute("INSERT INTO run_logs(execution,sequence,at_ms,record) VALUES(?1,?2,?3,?4)",
            params![record.id, sequence as i64, timestamp(), write_payload(tx, &record.id, &format!("log:{sequence}"), &line)?]).map_err(db_error)?;
        tx.execute("INSERT OR REPLACE INTO run_log_lengths(execution,sequence,length) VALUES(?1,?2,?3)", params![record.id, sequence as i64, line.len() as i64]).map_err(db_error)?;
        Ok(())
    }

    /// The owner has proved completion and revoked this invocation's cancellation delivery.
    /// Keep historical executor facts, but no live process obligation can follow its next use.
    pub(crate) fn returned_process(&mut self, id: &str, birth: &Birth, progress: Option<&ProgressSnapshot>) -> io::Result<Execution> {
        self.stands(id, progress, |record| {
            if !matches!(record.state, State::Starting | State::Running) || record.process.as_ref() != Some(birth) {
                return Err(db_error("returned executor does not own this active invocation"));
            }
            record.process = None;
            Ok(true)
        })
    }

    pub(crate) fn running(&mut self, id: &str, executor: Option<ExecutorFacts>) -> io::Result<Execution> {
        self.stands(id, None, |record| {
            if record.state != State::Starting || record.process.is_none() {
                return Err(db_error("attempt has no registered executor"));
            }
            if record.cancel_actor.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "stopped before package start authorization",
                ));
            }
            record.state = State::Running;
            record.running_revision = record.revision.max(record.revision_ceiling) + 1;
            record.started_at_ms = (timestamp().max(0) as u64).max(record.accepted_at_ms);
            record.executor = executor;
            Ok(true)
        })
    }

    /// Reserve another cursor window only when the previous one is exhausted.
    /// This rare allocation commit is not a per-event telemetry write.
    pub(crate) fn reserve_observations(
        &mut self,
        id: &str,
        progress: Option<&ProgressSnapshot>,
    ) -> io::Result<Execution> {
        self.stands(id, progress, |record| {
            if !record.observed() {
                return Err(db_error(
                    "only running or queued executions reserve observation cursors",
                ));
            }
            Ok(true)
        })
    }

    pub(crate) fn cancel_observed(
        &mut self,
        id: &str,
        actor: &str,
        progress: Option<&ProgressSnapshot>,
    ) -> io::Result<Execution> {
        if actor.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cancellation requires an actor",
            ));
        }
        let output = std::cell::Cell::new(false);
        self.update_with(id, progress, |record| {
            if record.state.terminal() || record.cancel_actor.is_some() {
                return Ok(false);
            }
            output.set(record.state == State::Running && record.process.is_none());
            if output.get() { Self::phase_revision(record)?; }
            record.cancel_actor = Some(actor.into());
            if record.state == State::Queued {
                record.state = State::Canceled;
                record.finished_at_ms = timestamp().max(0) as u64;
            }
            Ok(true)
        }, |tx, record| {
            if output.get() { Self::phase_log(tx, record, serde_json::json!({"phase": "output_cancelled"})) }
            else { Ok(()) }
        })
    }

    /// A run's children that have not finished.
    pub(crate) fn children(&self, parent: &str) -> io::Result<Vec<Execution>> {
        let mut statement = self
            .connection
            .prepare("SELECT record FROM executions WHERE state IN ('queued','starting','running') AND json_extract(invocation,'$.parent')=?1 ORDER BY id")
            .map_err(db_error)?;
        let records = statement
            .query_map([parent], |row| row.get::<_, String>(0))
            .map_err(db_error)?;
        records
            .map(|record| record.map_err(db_error))
            .collect::<io::Result<Vec<_>>>()
            .map(readable)
    }

    /// When root `root`'s first call on a GPU took it (Unix ms), ended or not; 0: none has yet (cl-1107).
    pub(crate) fn first_gpu_claim(&self, root: &str) -> io::Result<u64> {
        let after: i64 = root.parse().unwrap_or(0);
        let first: Option<i64> = self
            .connection
            .query_row(
                "SELECT MIN(took) FROM (SELECT COALESCE(NULLIF(json_extract(record,'$.starting_at_ms'),0),json_extract(record,'$.started_at_ms'),0) AS took FROM executions WHERE id>?1 AND state!='queued' AND json_extract(invocation,'$.root')=?2 AND json_extract(invocation,'$.degree')>0) WHERE took>0",
                params![after, root],
                |row| row.get(0),
            )
            .map_err(db_error)?;
        Ok(first.unwrap_or(0) as u64)
    }

    /// Hold a known outcome in the existing record, without releasing its reservation.
    pub(crate) fn defer_completion(
        &mut self, id: &str, outcome: Outcome, processes: Vec<Birth>,
        progress: Option<&ProgressSnapshot>,
    ) -> io::Result<Execution> {
        self.update_observed(id, progress, |record| {
            if record.state.terminal() || record.pending_completion.is_some() {
                return Ok(false);
            }
            if !matches!(record.state, State::Starting | State::Running) {
                return Err(db_error("only an active attempt can hold an outcome"));
            }
            if record.process.as_ref().is_none_or(|birth| !processes.contains(birth)) {
                return Err(db_error("a held outcome must name its exact executor birth"));
            }
            record.pending_completion = Some(PendingCompletion { outcome, processes });
            Ok(true)
        })
    }

    /// Caller must prove process termination and durable artifact custody first.
    pub(crate) fn finish(&mut self, id: &str, outcome: Outcome) -> io::Result<Execution> {
        self.finish_observed(id, outcome, None, None)
    }

    /// The run ends; a memoizable success's `held` memo is held in the same transaction.
    pub(crate) fn finish_observed(
        &mut self,
        id: &str,
        outcome: Outcome,
        progress: Option<&ProgressSnapshot>,
        held: Option<HeldMemo>,
    ) -> io::Result<Execution> {
        let output = std::cell::Cell::new(false);
        let hold = |tx: &rusqlite::Transaction<'_>, record: &Execution| {
            if let Some(held) = held.filter(|_| record.state == State::Completed) {
                hold_memo(tx, record.invocation.local_private.as_ref(), &held)?;
            }
            if output.get() { Self::phase_log(tx, record, serde_json::json!({"phase": "output_finished"}))?; }
            Ok(())
        };
        self.update_with(id, progress, |record| {
            if record.state.terminal() {
                return Ok(false);
            }
            if record.state == State::Queued {
                return Err(db_error("unstarted attempt cannot finish"));
            }
            output.set(record.state == State::Running && record.process.is_none());
            if output.get() { Self::phase_revision(record)?; }
            // This is the final serialized decision, after custody: an accepted cancellation
            // cannot be replaced by success from the earlier, now detached invocation.
            let outcome = if output.get() && record.cancel_actor.is_some() { Outcome::Canceled } else { outcome };
            match outcome {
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
                        return Err(db_error("an attempt cannot cancel without durable authority"));
                    }
                    record.state = State::Canceled;
                }
            }
            record.pending_completion = None;
            record.finished_at_ms = timestamp().max(0) as u64;
            Ok(true)
        }, hold)
    }
}

/// A retained failure carries its stable code separately from its plain detail.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct Failure {
    pub status: u8,
    pub cause: u8,
    pub origin: u8,
    pub code: String,
    pub message: String,
    /// The bytes of its models still to come as another run's took the disk's room (`access::Fetch::missed`); of one that had no room from
    /// the start, `Account::refused` says it.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub needs_bytes: u64,
}
impl Failure {
    pub(crate) fn executor(terminal: &str, origin: &str, code: &str, message: &str) -> Self {
        let (status, cause, origin) = match (terminal, origin, code) {
            ("refused", ..) | (_, "request", _) => (2, 1, 6),
            (_, "runtime", _) | (_, _, "device_out_of_memory") => (3, 7, 2),
            (_, "author", _) => (3, 6, 1),
            _ => (3, 7, 3),
        };
        Self {
            status,
            cause,
            origin,
            code: code.to_string(),
            message: message.to_string(),
            needs_bytes: 0,
        }
    }
    pub(crate) fn machine(code: &str, message: impl Into<String>) -> Self {
        Self {
            status: 3,
            cause: 7,
            origin: 3,
            code: code.into(),
            message: message.into(),
            needs_bytes: 0,
        }
    }
    pub(crate) fn folder_gone() -> Self {
        Self::machine("project_folder_gone", "This run's project folder couldn't be reached, so the run didn't finish. Check that the project is open and its drive is there, then run it again.")
    }
    pub(crate) fn abandoned(why: &str) -> Self {
        Self {
            status: 5,
            cause: 16,
            origin: 3,
            code: "executor_invalidated".into(),
            message: why.into(),
            needs_bytes: 0,
        }
    }
    pub(crate) fn custody(why: &str) -> Self {
        Self {
            status: 3,
            cause: 10,
            origin: 4,
            code: "result_custody_failed".into(),
            message: why.into(),
            needs_bytes: 0,
        }
    }
    /// As a run's record keeps it, for a person to read.
    pub(crate) fn encode(&self) -> String {
        let gone = self.message.contains(crate::private_io::DENIED).then(Self::folder_gone);
        serde_json::to_string(gone.as_ref().unwrap_or(self)).expect("failure fields are JSON strings and integers")
    }
    pub(crate) fn decode(text: &str) -> io::Result<Self> {
        serde_json::from_str(text).map_err(db_error)
    }
}
impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) enum Outcome {
    Completed(ResultRecord),
    Failed(Failure),
    Canceled,
}

/// Exact process identities retained with a known result, including observed followers.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct PendingCompletion {
    pub outcome: Outcome,
    pub processes: Vec<Birth>,
}
impl PendingCompletion {
    pub(crate) fn exited(&self) -> io::Result<bool> {
        // Re-read groups as well: a member born after custody was recorded may outlive its
        // leader. Unknown identities never count as exit proof.
        for birth in &self.processes {
            if Birth::own().is_ok_and(|own| own == *birth) {
                continue;
            }
            if !birth.ended()? {
                return Ok(false);
            }
            for member in platform::process::group_members(birth) {
                if !member.ended()? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

pub(crate) fn validate_scope(actor: &str, request_id: &str, submission_id: &str) -> io::Result<()> {
    if [actor, request_id, submission_id]
        .iter()
        .any(|value| value.is_empty() || value.len() > 512)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "actor, request and submission identities must contain 1..512 bytes",
        ));
    }
    Ok(())
}

fn public_prior(
    tx: &rusqlite::Transaction<'_>,
    actor: &str,
    request_id: &str,
    submission_id: &str,
) -> io::Result<Option<String>> {
    let request: Option<String> = tx
        .query_row(
            "SELECT record FROM executions WHERE actor=?1 AND request_id=?2",
            params![actor, stored_id(crate::private_io::current().as_ref(), request_id)],
            |row| row.get(0),
        )
        .optional()
        .map_err(db_error)?;
    if request.is_some() {
        return Ok(request);
    }
    tx.query_row(
        "SELECT record FROM executions WHERE actor=?1 AND submission_id=?2",
        params![actor, stored_id(crate::private_io::current().as_ref(), submission_id)],
        |row| row.get(0),
    )
    .optional()
    .map_err(db_error)
}

fn update_run_reserved(connection: &Connection, actor: &str, id: &str) -> io::Result<bool> {
    connection.query_row("SELECT EXISTS(SELECT 1 FROM update_run_ids WHERE actor=?1 AND id=?2)",
        params![actor, id], |row| row.get(0)).map_err(db_error)
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

/// Ensures pre-existing `root_times` tables carry the additive `memory_limit_bytes` column so
/// uncapped (`0`) and VRAM-capped duration histories stay isolated (`cl-1452`).
fn ensure_root_times_memory_limit_column(conn: &Connection) -> io::Result<()> {
    let mut stmt = conn.prepare("PRAGMA table_info(root_times)").map_err(db_error)?;
    let mut rows = stmt.query([]).map_err(db_error)?;
    while let Some(row) = rows.next().map_err(db_error)? {
        if row.get::<_, String>(1).ok().as_deref() == Some("memory_limit_bytes") {
            return Ok(());
        }
    }
    drop(rows);
    drop(stmt);
    conn.execute(
        "ALTER TABLE root_times ADD COLUMN memory_limit_bytes INTEGER NOT NULL DEFAULT 0",
        [],
    )
    .map_err(db_error)?;
    Ok(())
}

/// Whether any file of the journals under `dir` has `text` in its bytes, or as the numbers a record's bytes are written in (`Preparation`).
#[cfg(test)]
pub(crate) fn holds(dir: &Path, text: &str) -> bool {
    fn read(dir: &Path, raw: &mut Vec<Vec<u8>>) {
        for file in fs::read_dir(dir).unwrap().map(|file| file.unwrap()) {
            if file.file_type().unwrap().is_dir() {
                read(&file.path(), raw);
            } else if file.file_name().to_string_lossy().starts_with("executions.sqlite3") {
                raw.push(fs::read(file.path()).unwrap());
            }
        }
    }
    let mut raw = vec![];
    read(dir, &mut raw);
    assert!(!raw.is_empty());
    let numbers = serde_json::to_string(text.as_bytes()).unwrap();
    let forms = [text, numbers.trim_matches(['[', ']'])];
    raw.iter().any(|file| forms.iter().any(|form| file.windows(form.len()).any(|bytes| bytes == form.as_bytes())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_that_closed_in_a_pass_is_told_from_an_error() {
        use crate::sealed_vault::{downcast_locked, locked_io_error};
        let mut first = None;
        missed(&mut first, "1", &locked_io_error("project:a"));
        assert!(downcast_locked(first.as_ref().unwrap()).is_some());
        missed(&mut first, "2", &io::Error::other("broken"));
        assert_eq!(first.as_ref().unwrap().to_string(), "run 2: broken");
        missed(&mut first, "3", &locked_io_error("project:a"));
        missed(&mut first, "4", &io::Error::other("later"));
        assert_eq!(first.unwrap().to_string(), "run 2: broken");
    }

    /// What an earlier build wrote of its lists' items is in no byte of the journal once a start erased it.
    #[test]
    fn an_earlier_builds_list_items_leave_no_byte() {
        let dir = tempfile::tempdir().unwrap();
        let mut journal = Journal::open(dir.path()).unwrap();
        let items: Vec<String> = (0..300).map(|n| format!("{}{n}", if n % 2 == 0 { crate::ahead::PREPARE } else { crate::ahead::UPCOMING })).collect();
        for id in &items {
            let invocation = Invocation { package: "author/qz7sunflower".into(), entrypoint: "draw".into(), prepares: true, background: true, ..Default::default() };
            journal.accept_runs("actor", vec![Accepting { id, digest: "sha256:1", invocation, objects: &[], spec: b"qz7sunflower" }]).unwrap();
        }
        let run = Accepting { id: "a-run", digest: "sha256:2", invocation: Invocation::default(), objects: &[], spec: &[] };
        journal.accept_runs("actor", vec![run]).unwrap();
        assert!(holds(dir.path(), "qz7sunflower"));
        journal.forget_lists(|_| true).unwrap();
        assert!(!holds(dir.path(), "qz7sunflower"));
        assert!(journal.get_public(Some("actor"), "a-run").is_ok());
        drop(journal);
        assert!(!holds(dir.path(), "qz7sunflower"));
    }

    /// A run that another computer asks to delete takes along what's held of it for reuse, with the file this names, and an output that a
    /// lease kept, unless another run made the same. Purged after a run of this computer's own, all of it stays.
    #[test]
    fn a_whole_purge_takes_what_is_held_for_reuse() {
        for wholly in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut journal = Journal::open(dir.path()).unwrap();
            let run = Accepting { id: "qz7run", digest: "sha256:1", invocation: Invocation::default(), objects: &[], spec: b"{}" };
            let id = journal.accept_runs("actor", vec![run]).unwrap().remove(0).unwrap().0.id;
            let computation = "sha256:a-caption";
            let memo = CallMemo { computation: computation.into(), ..Default::default() };
            journal.bind_prepared(&id, Invocation::default(), "qz7run", memo, None).unwrap();
            let file = tensorfs::format::ObjectRef::of(b"a cut-out");
            journal.bind_object("actor", &file).unwrap();
            let held = HeldMemo { actor: "actor".into(), computation: computation.into(), record: b"a caption of a qz7sunflower".to_vec(), objects: vec![file.sha256.clone()] };
            let tx = journal.connection.transaction().unwrap();
            hold_memo(&tx, None, &held).unwrap();
            tx.commit().unwrap();
            let other = Accepting { id: "another", digest: "sha256:2", invocation: Invocation::default(), objects: &[], spec: b"{}" };
            let other = journal.accept_runs("actor", vec![other]).unwrap().remove(0).unwrap().0.id;
            let leased = ["lease-1", "lease-2"].map(|lease| (lease, tensorfs::format::ObjectRef::of(lease.as_bytes())));
            for (lease, latents) in &leased {
                journal.adopt_object("actor", &id, latents).unwrap();
                journal.create_artifact_lease(lease, "actor", latents, i64::MAX, 0).unwrap();
            }
            journal.adopt_object("actor", &other, &leased[1].1).unwrap();
            let marks = leased.each_ref().map(|(_, latents)| (latents.sha256.clone(), "qz7run".to_owned(), "latents".to_owned()));
            assert_eq!(journal.mark_outputs_saved("actor", &marks, 0).unwrap(), 2);
            journal.cancel_observed(&id, "actor", None).unwrap();

            let purged = journal.purge_execution(Some("actor"), "qz7run", wholly).unwrap();
            assert!(purged.purged);
            let files: std::collections::BTreeSet<&str> = purged.candidate_objects.iter().map(|object| &*object.sha256).collect();
            assert_eq!(files, if wholly { [&*file.sha256, &*leased[0].1.sha256].into() } else { [].into() });
            assert_eq!(leased.each_ref().map(|(lease, _)| journal.get_artifact_lease(lease).unwrap().is_some()), [!wholly, true]);
            assert_eq!(leased.each_ref().map(|(_, latents)| journal.is_output_saved(&latents.sha256).unwrap()), [!wholly, true]);
            assert_eq!(journal.mark_outputs_saved("actor", &marks, 0).unwrap(), 0, "it came too late");
            assert_eq!(journal.held_memo("actor", computation).unwrap().is_some(), !wholly);
            drop(journal);
            assert_eq!(["qz7sunflower", "qz7run"].map(|text| holds(dir.path(), text)), [!wholly; 2]);
        }
    }

    /// An earlier build's plans go once, but for those a run that isn't over or a warm set still needs. What the Hub answered of a model that's here stays.
    #[test]
    fn an_earlier_builds_plans_are_made_anew_once() {
        use tensorfs::format::ObjectRef;
        let dir = tempfile::tempdir().unwrap();
        let mut journal = Journal::open(dir.path()).unwrap();
        journal.bind_installation(Installation { actor: "actor".into(), alias: "held".into(), generation: "a".repeat(32), package: "author/package".into(), ..Default::default() }).unwrap();
        let plan = |journal: &mut Journal, id: &str| {
            let document = format!("a plan of qz7{id}").into_bytes();
            journal.plan_with(|at| {
                plans::bind(at, &Preparation { actor: "actor".into(), id: id.into(), installation: "held".into(), document })?;
                plans::bind_resolution(at, "actor", &format!("hub-{id}"), "author/package", id)?;
                plans::bind_named(at, &format!("[\"warnings\",\"hub-{id}\"]"), "qz7warning")
            }).unwrap();
        };
        for id in ["run", "over", "warm", "guess"] { plan(&mut journal, id); }
        for id in ["run", "over"] {
            let run = Accepting { id, digest: "sha256:1", invocation: Invocation::default(), objects: &[], spec: b"{}" };
            let number = journal.accept_runs("actor", vec![run]).unwrap().remove(0).unwrap().0.id;
            journal.bind_prepared(&number, Invocation::default(), id, CallMemo::default(), None).unwrap();
            if id == "over" { journal.cancel_observed(&number, "actor", None).unwrap(); }
        }
        journal.replace_warm_set("actor", &[serde_json::json!({ "installation": "held", "preparation": "warm" }).to_string()]).unwrap();
        for header in ["here", "gone"] {
            let answer = serde_json::json!({ "lane": format!("qz7{header}"), "header": ObjectRef::of(header.as_bytes()) }).to_string();
            journal.plan_with(|at| plans::bind_named(at, &format!("[\"resolve-v2\",\"{header}\"]"), &answer)).unwrap();
        }
        journal.connection.execute("INSERT INTO held_names(name,named,read_ms) VALUES('local-private:4:film:1f','qz7pointer',0)", []).unwrap();
        journal.record_reads("author/package/draw", &[FunctionRead { checkpoint: "sha256:2".into(), model: "author/qz7model".into(), components: vec![], bytes: 1 }]).unwrap();
        journal.connection.execute("UPDATE machine_metadata SET value='1' WHERE key='journal_format'", []).unwrap();
        let ids = |journal: &Journal| journal.planned(|at| plans::all(at, "actor", "held")).unwrap().into_iter().map(|plan| plan.id).collect::<std::collections::BTreeSet<_>>();
        journal.forget_lists(|header| *header == ObjectRef::of(b"here")).unwrap();
        assert_eq!(ids(&journal), ["run", "warm"].map(String::from).into());
        let resolved = journal.planned(|at| plans::resolution(at, "actor", "hub-run")).unwrap();
        assert_eq!((resolved, journal.function_reads().unwrap()), (None, vec![]));
        for gone in ["qz7over", "qz7guess", "qz7warning", "qz7model", "qz7gone", "qz7pointer"] { assert!(!holds(dir.path(), gone), "{gone}"); }
        for kept in ["qz7warm", "qz7here"] { assert!(holds(dir.path(), kept), "{kept}"); }
        plan(&mut journal, "guess");
        journal.forget_lists(|_| true).unwrap();
        assert_eq!(ids(&journal).len(), 3);
    }

    /// Encrypted projects' own packages that an earlier build installed here go at a start, but for a project with an unfinished run.
    #[test]
    fn an_earlier_builds_own_packages_go_unless_a_run_needs_them() {
        let dir = tempfile::tempdir().unwrap();
        let mut journal = Journal::open(dir.path()).unwrap();
        journal.bind_installation(Installation { actor: "actor".into(), alias: "everybodys".into(), generation: "a".repeat(32), package: "author/package".into(), ..Default::default() }).unwrap();
        for project in ["going", "without"] {
            let record = serde_json::json!({ "in_project": project, "package": "local/own" }).to_string();
            journal.connection.execute("INSERT INTO installations(actor,alias,record) VALUES(?1,?2,?3)", params![format!("local-private:{}:{project}:actor", project.len()), project, record]).unwrap();
        }
        let run = Accepting { id: "run", digest: "sha256:1", invocation: Invocation::default(), objects: &[], spec: b"{}" };
        journal.accept_runs("actor", vec![run]).unwrap().remove(0).unwrap();
        journal.connection.execute("UPDATE executions SET invocation=json_set(invocation,'$.local_private',json('{\"project_id\":\"going\"}'))", []).unwrap();
        let left = |journal: &mut Journal| -> Vec<String> {
            journal.forget_projects_plans().unwrap();
            let mut statement = journal.connection.prepare("SELECT alias FROM installations ORDER BY alias").unwrap();
            let rows = statement.query_map([], |row| row.get(0)).unwrap();
            rows.collect::<Result<_, _>>().unwrap()
        };
        assert_eq!(left(&mut journal), ["everybodys", "going"]);
        journal.connection.execute("UPDATE executions SET state='failed'", []).unwrap();
        assert_eq!(left(&mut journal), ["everybodys"]);
    }

    /// A power loss keeps a prefix of each database, not the same one: whichever fell behind, the run stands where its last flushed
    /// revision or its row says, and its next revision passes every one its observers had read.
    #[test]
    fn a_power_loss_costs_a_run_only_its_routine_revisions() {
        let dir = tempfile::tempdir().unwrap();
        let view = platform::durable::canonical(dir.path()).unwrap();
        let scope = api::machine::LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root: view.clone(), ordinary: true };
        let marker = api::machine::LocalPrivateMarker { format_version: 1, storage: scope.clone(), token: "a".repeat(64) };
        fs::write(view.join(api::machine::LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        crate::private_io::register(&scope, &marker.token, "actor").unwrap();
        let project = |sql: &str| crate::project_objects::on(&scope, |project| project.query_row(sql, [], |row| row.get::<_, i64>(0)).map_err(db_error)).unwrap();

        let (root, behind) = (view.join("engine"), view.join("behind"));
        fs::create_dir_all(&behind).unwrap();
        let mut journal = Journal::open(&root).unwrap();
        let invocation = || Invocation { local_private: Some(scope.clone()), ..Default::default() };
        let run = Accepting { id: "run-1", digest: "sha256:a", invocation: invocation(), objects: &[], spec: b"spec" };
        let id = journal.accept_runs("actor", vec![run]).unwrap().remove(0).unwrap().0.id;
        journal.bind_prepared(&id, invocation(), "prepared", CallMemo::default(), None).unwrap();
        let flushed = project("SELECT MAX(sequence) FROM payloads");
        journal.connection.execute("VACUUM INTO ?1", [behind.join(FILE).to_str().unwrap()]).unwrap();
        assert!(journal.claim(&id, 1).unwrap());
        let told = journal.append_log(&id, None, 0, b"{}").unwrap();
        drop(journal);

        // The machine journal behind its observers.
        let mut journal = Journal::open(&behind).unwrap();
        assert_eq!(journal.get(&id).unwrap().state, State::Queued);
        assert!(journal.cancel_observed(&id, "actor", None).unwrap().revision > told);
        drop(journal);

        // The project behind the machine journal.
        project(&format!("DELETE FROM payloads WHERE sequence>{flushed} RETURNING 0"));
        let mut journal = Journal::open(&root).unwrap();
        let kept = journal.get(&id).unwrap();
        assert_eq!((kept.state, kept.submission.unwrap().preparation_id.as_str()), (State::Starting, "prepared"));
        assert!(journal.logs(&id, 0).unwrap().is_empty());
        let again = journal.requeue_unstarted(&id).unwrap();
        assert_eq!(again.state, State::Queued);
        assert!(again.revision > told);
    }

    #[test]
    fn a_plan_bound_again_replaces_the_one_before() {
        use crate::gpu_service::{Plan, PlanSlot, PlanSource};
        use executor_api::Binding;
        use std::collections::BTreeMap;

        let dir = tempfile::tempdir().unwrap();
        let mut journal = Journal::open(&dir.path().join("executions.sqlite3")).unwrap();
        let installation = Installation {
            actor: "actor-1".into(),
            alias: "birefnet".into(),
            generation: "gen-birefnet-1".into(),
            package: "birefnet".into(),
            release: "0.1.0".into(),
            interface: b"{}".to_vec(),
            ..Installation::default()
        };
        journal.bind_installation(installation).unwrap();

        let make_plan = |executor: &str, executor_binary: Option<&str>, entrypoint: &str, snapshot: &str| Plan {
            id: "plan-birefnet-remove-bg".into(),
            construction: "gpu-birefnet-c1".into(),
            executor: executor.into(),
            executor_binary: executor_binary.map(str::to_owned),
            installation: "birefnet".into(),
            generation: "gen-birefnet-1".into(),
            entrypoint: entrypoint.into(),
            slots: vec![PlanSlot {
                binding: Binding {
                    application: "birefnet:app".into(),
                    snapshot: snapshot.into(),
                    ..Binding::default()
                },
                lane: "bf16".into(),
                precision: "bf16".into(),
                selected_encoded_bytes: 2048,
                on_demand: false,
                adapted: None,
                view: None,
            }],
            sources: vec![PlanSource {
                parameter: "weights".into(),
                manifest: "sha256:source-weights".into(),
                length: 1024,
                model: "org/model".into(),
                release: "1.0.0".into(),
                lane: "bf16".into(),
                precision: "bf16".into(),
                components: vec!["transformer".into()],
                strength: None,
            }],
            unbound: BTreeMap::new(),
            degree: 1,
        };

        // 1. Bind an initial unified Strassen preparation (`executor_binary: Some(...)`).
        let initial_plan = make_plan(
            "env-strassen-unified-1",
            Some("/usr/local/bin/cozy-runtime"),
            "remove_background",
            "sha256:birefnet-weights",
        );
        let initial_prep = Preparation {
            actor: "actor-1".into(),
            id: initial_plan.id.clone(),
            installation: "birefnet".into(),
            document: serde_json::to_vec(&initial_plan).unwrap(),
        };
        let mut bind = |plan: Preparation| {
            journal.plan_with(|at| plans::bind(at, &plan)).unwrap();
            journal.planned(|at| plans::plan(at, "actor-1", &plan.id)).unwrap().unwrap()
        };
        bind(initial_prep);

        // 2. Subsequent `cozy machine update --strassen` binary swap succeeds cleanly.
        let swapped_plan = make_plan(
            "env-strassen-unified-2",
            Some("/opt/cozy/bin/cozy-runtime"),
            "remove_background",
            "sha256:birefnet-weights",
        );
        let swapped_prep = Preparation {
            actor: "actor-1".into(),
            id: swapped_plan.id.clone(),
            installation: "birefnet".into(),
            document: serde_json::to_vec(&swapped_plan).unwrap(),
        };
        let bound_swapped = bind(swapped_prep);
        let restored_swapped = Plan::of(&bound_swapped).unwrap();
        assert_eq!(
            restored_swapped.executor_binary.as_deref(),
            Some("/opt/cozy/bin/cozy-runtime")
        );

        // 3. Switching between `executor_binary: Some(...)` and `None` (and updating host/resolution
        //    metadata such as expanded source components, selected_encoded_bytes, and unbound)
        //    succeeds cleanly across Engine upgrades.
        let mut upgraded_plan = make_plan(
            "env-birefnet",
            None,
            "remove_background",
            "sha256:birefnet-weights",
        );
        upgraded_plan.slots[0].selected_encoded_bytes = 4096;
        upgraded_plan.sources[0].components.push("tokenizer".into());
        upgraded_plan
            .unbound
            .insert("optional".into(), ("on_demand_unneeded".into(), "not needed".into()));
        let upgraded_prep = Preparation {
            actor: "actor-1".into(),
            id: upgraded_plan.id.clone(),
            installation: "birefnet".into(),
            document: serde_json::to_vec(&upgraded_plan).unwrap(),
        };
        let bound_none = bind(upgraded_prep);
        assert_eq!(Plan::of(&bound_none).unwrap().executor_binary, None);

        // And upgrading back from `None` -> `Some(...)` also succeeds cleanly.
        let back_to_some = make_plan(
            "env-strassen-unified-3",
            Some("/usr/local/bin/cozy:multi_call"),
            "remove_background",
            "sha256:birefnet-weights",
        );
        let back_prep = Preparation {
            actor: "actor-1".into(),
            id: back_to_some.id.clone(),
            installation: "birefnet".into(),
            document: serde_json::to_vec(&back_to_some).unwrap(),
        };
        let bound_back = bind(back_prep);
        assert_eq!(
            Plan::of(&bound_back).unwrap().executor_binary.as_deref(),
            Some("/usr/local/bin/cozy:multi_call")
        );

        // 4. Rebinding an updated preparation under the same `id` upserts cleanly (never bricks a
        //    run with BindingConflict after upgrades or card/schema changes).
        let updated_plan = make_plan(
            "env-strassen-unified-3",
            Some("/usr/local/bin/cozy:multi_call"),
            "different_entrypoint",
            "sha256:different-weights",
        );
        let updated_prep = Preparation {
            actor: "actor-1".into(),
            id: updated_plan.id.clone(),
            installation: "birefnet".into(),
            document: serde_json::to_vec(&updated_plan).unwrap(),
        };
        let bound_updated = bind(updated_prep);
        let restored_updated = Plan::of(&bound_updated).unwrap();
        assert_eq!(restored_updated.entrypoint, "different_entrypoint");
        assert_eq!(restored_updated.slots[0].binding.snapshot, "sha256:different-weights");
    }

    #[test]
    fn bind_installation_updates_same_package_interface_and_clears_stale_preparations() {
        use crate::gpu_service::{Plan, PlanSlot};
        use executor_api::Binding;
        use std::collections::BTreeMap;

        let dir = tempfile::tempdir().unwrap();
        let mut journal = Journal::open(&dir.path().join("executions.sqlite3")).unwrap();

        let alias = "native-v1:strassen:/usr/local/bin/cozy:multi_call";
        let initial = Installation {
            actor: "actor-1".into(),
            alias: alias.into(),
            generation: "gen-fir-v1".into(),
            package: "_/fire-red".into(),
            release: "0.29.0".into(),
            interface: br#"{"version":1}"#.to_vec(),
            hub: "https://tensorhub.com".into(),
            manifest: String::new(),
        };
        journal.bind_installation(initial).unwrap();

        let old_plan = Plan {
            id: "plan-fir-v1".into(),
            construction: "gpu-fir-c1".into(),
            executor: "env-fir-1".into(),
            executor_binary: Some("/usr/local/bin/cozy:multi_call".into()),
            installation: alias.into(),
            generation: "gen-fir-v1".into(),
            entrypoint: "edit".into(),
            slots: vec![PlanSlot {
                binding: Binding {
                    application: "fire_red:app".into(),
                    snapshot: "sha256:fir-weights".into(),
                    ..Binding::default()
                },
                lane: "bf16".into(),
                precision: "bf16".into(),
                selected_encoded_bytes: 1024,
                on_demand: false,
                adapted: None,
                view: None,
            }],
            sources: vec![],
            unbound: BTreeMap::new(),
            degree: 1,
        };
        let prepared = Preparation {
            actor: "actor-1".into(),
            id: old_plan.id.clone(),
            installation: alias.into(),
            document: serde_json::to_vec(&old_plan).unwrap(),
        };
        journal
            .plan_with(|at| {
                plans::bind(at, &prepared)?;
                plans::bind_resolution(at, "actor-1", "res-key-fir", "_/fire-red", &old_plan.id)
            })
            .unwrap();

        // Engine upgrade updates the embedded built-in card interface & generation under the same alias.
        let upgraded = Installation {
            actor: "actor-1".into(),
            alias: alias.into(),
            generation: "gen-fir-v2".into(),
            package: "_/fire-red".into(),
            release: "0.29.0".into(),
            interface: br#"{"version":2,"added_slot":true}"#.to_vec(),
            hub: "https://tensorhub.com".into(),
            manifest: String::new(),
        };
        let bound = journal
            .bind_installation(upgraded.clone())
            .expect("same-package interface/generation refresh must succeed cleanly");
        assert_eq!(bound, upgraded);
        assert_eq!(
            journal.installation("actor-1", alias).unwrap(),
            Some(upgraded)
        );
        // Stale preparation and cached resolution for the superseded generation must be cleared.
        assert!(journal.planned(|at| plans::plan(at, "actor-1", "plan-fir-v1")).unwrap().is_none());
        assert!(journal.planned(|at| plans::resolution(at, "actor-1", "res-key-fir")).unwrap().is_none());

        // Rebinding the alias (e.g. after a rename/upgrade) also upserts cleanly and clears stale rows.
        let replaced = Installation {
            actor: "actor-1".into(),
            alias: alias.into(),
            generation: "gen-other-v1".into(),
            package: "_/other-package".into(),
            release: "0.29.0".into(),
            interface: br#"{"version":1}"#.to_vec(),
            hub: "https://tensorhub.com".into(),
            manifest: String::new(),
        };
        let bound_replaced = journal
            .bind_installation(replaced.clone())
            .expect("bind_installation must upsert cleanly instead of failing with BindingConflict");
        assert_eq!(bound_replaced, replaced);
        assert_eq!(
            journal.installation("actor-1", alias).unwrap(),
            Some(replaced)
        );
    }

    #[test]
    fn root_times_isolates_uncapped_and_gpu_memory_limit_regimes() {
        const CAP_6G: u64 = 6 << 30;
        let dir = tempfile::tempdir().unwrap();
        let mut journal = Journal::open(&dir.path().join("journal")).unwrap();
        let make_exec = |id: &str, key: &str, ms: u64, cap: u64| Execution {
            id: id.into(),
            idempotency_key: key.into(),
            invocation: Invocation {
                package: "_/qwen-image-2".into(),
                entrypoint: "edit".into(),
                degree: 1,
                ..Invocation::default()
            },
            submission: None,
            state: State::Completed,
            revision: 1,
            accepted_at_ms: 1_000,
            finished_at_ms: 1_000 + ms,
            acceptance_boot_id: String::new(),
            revision_ceiling: 1,
            history: (0, 0),
            attempt: 1,
            waiting_reason: None,
            waiting: None,
            place: None,
            process: None,
            cancel_actor: None,
            canceled_before_acceptance: false,
            completed_units: 40,
            progress: None,
            progress_at_ms: 0,
            running_revision: 1,
            starting_at_ms: 1_000,
            started_at_ms: 1_000,
            executed_ms: ms,
            width: 1,
            fetched: None,
            needs: None,
            needs_vram: None,
            size: None,
            sized: false,
            executor: Some(ExecutorFacts::observed(1, "1".into(), "1".into()).with_memory_limit(cap)),
            result: None,
            pending_completion: None,
            failure: None,
            memo: CallMemo::default(),
        };

        // 1. Uncapped run finishes in 12s -> visible for uncapped (0), invisible under 6 GiB cap.
        let uncapped = make_exec("1", "k-uncapped", 12_000, 0);
        {
            let tx = journal.connection.transaction().unwrap();
            tx.execute(
                "INSERT INTO executions(id,idempotency_key,invocation,record,state,updated_ms) VALUES(1,'k-uncapped','{}','{}','completed',0)",
                [],
            ).unwrap();
            Journal::timed(&tx, &uncapped).unwrap();
            tx.commit().unwrap();
        }
        let fn_key = function_key("_/qwen-image-2", "edit");
        assert_eq!(journal.run_times(&fn_key, 5, 0).unwrap().len(), 1);
        assert!(journal.run_times(&fn_key, 5, CAP_6G).unwrap().is_empty());
        assert!(journal.all_run_times(5, CAP_6G).unwrap().is_empty());

        // 2. Capped 6 GiB run finishes in 200s -> recorded as cold for 6 GiB and isolated from uncapped.
        let capped = make_exec("2", "k-capped-6g", 200_000, CAP_6G);
        {
            let tx = journal.connection.transaction().unwrap();
            tx.execute(
                "INSERT INTO executions(id,idempotency_key,invocation,record,state,updated_ms) VALUES(2,'k-capped-6g','{}','{}','completed',0)",
                [],
            ).unwrap();
            Journal::timed(&tx, &capped).unwrap();
            tx.commit().unwrap();
        }
        let times_6g = journal.run_times(&fn_key, 5, CAP_6G).unwrap();
        assert_eq!(times_6g.len(), 1);
        assert_eq!(times_6g[0].ms, 200_000.0);
        assert!(times_6g[0].cold);
        let times_uncapped = journal.run_times(&fn_key, 5, 0).unwrap();
        assert_eq!(times_uncapped.len(), 1);
        assert_eq!(times_uncapped[0].ms, 12_000.0);
    }

    #[test]
    fn is_ephemeral_execution_covers_vlm_official_rewriters_and_prompt_enhancer() {
        let exec_of = |package: &str, entrypoint: &str| Execution {
            id: "1".into(),
            idempotency_key: "k".into(),
            invocation: Invocation {
                package: package.into(),
                entrypoint: entrypoint.into(),
                ..Invocation::default()
            },
            submission: None,
            state: State::Completed,
            revision: 1,
            accepted_at_ms: 0,
            finished_at_ms: 0,
            acceptance_boot_id: String::new(),
            revision_ceiling: 1,
            history: (0, 0),
            attempt: 1,
            waiting_reason: None,
            waiting: None,
            place: None,
            process: None,
            cancel_actor: None,
            canceled_before_acceptance: false,
            completed_units: 0,
            progress: None,
            progress_at_ms: 0,
            running_revision: 1,
            starting_at_ms: 0,
            started_at_ms: 0,
            executed_ms: 0,
            width: 1,
            fetched: None,
            needs: None,
            needs_vram: None,
            size: None,
            sized: false,
            executor: None,
            result: None,
            pending_completion: None,
            failure: None,
            memo: CallMemo::default(),
        };

        for (pkg, ep) in [
            ("_/prompt-enhancer", "enhance"),
            ("prompt-enhancer@0.1.0", "enhance"),
            ("_/qwen3.5", "ask"),
            ("qwen3.5@0.2.0", "ask"),
            ("_/qwen3.5", "caption"),
            ("_/qwen4", "ask"),
            ("_/qwen3", "caption"),
            ("_/flux.3-klein", "quantize"),
        ] {
            assert!(
                is_ephemeral_execution(&exec_of(pkg, ep)),
                "expected {pkg}/{ep} to be ephemeral"
            );
        }

        for (pkg, ep) in [
            ("_/flux.3-klein", "image"),
            ("_/minimax-h3-image", "generate"),
            ("_/qwen4", "write"),
            ("_/qwen3.5", "write"),
        ] {
            assert!(
                !is_ephemeral_execution(&exec_of(pkg, ep)),
                "expected {pkg}/{ep} NOT to be ephemeral"
            );
        }
    }
}
