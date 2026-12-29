//! Calcifer's local API: what the CLI sends Calcifer over loopback HTTP, the records it answers,
//! and the Responses-style events of one run (SSE, and `--json` NDJSON on the CLI).
//!
//! Durable events carry a `sequence_number`, per run and monotonic; a reconnect with
//! `starting_after=N` gets the run's current lifecycle event, each output item changed after N at
//! its newest revision, and every log line after N. Live events (`run.progress`, `run.waiting`)
//! carry none and are never replayed, but the latest of each is sent on connect.
//!
//! An output's bytes land on this computer after its revision is recorded: `output_item.landed`
//! carries the item with its `path` once its file holds the item's current revision (an item
//! that will not land is `output_item.done` again, carrying `export_error`). A reconnect replays
//! a landed item as `output_item.landed`, the whole item. The terminal events `run.completed`,
//! `run.failed` and `run.canceled` end the run; its stream ends after the terminal once each of
//! its outputs has landed or carries an `export_error`, but for what stays on its machine.
use std::{collections::BTreeMap, fmt, net::SocketAddr, path::PathBuf};

use serde::{Deserialize, Serialize};

use crate::ids::{Digest, RunId};

pub mod goes;
mod heard;
pub use heard::{Heard, News};
pub mod inspect;
pub mod hub;
pub mod project;
pub use crate::machine::{GpuReading, GpuUse, HeldAnswer, HeldObject, HeldRequest, RemoveModel, RemovedModel};
pub use crate::node_status::{NODE_PROTOCOL_VERSION, NodePhase, NodeStatus, PeerTier, node_cap};
pub mod report;
pub mod render_plan;
pub mod node;
pub mod tool;

/// What a run does on its machine (`RunSpec.kind`), or that Calcifer carries it out itself, on no machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "RunKind"))]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Call,
    Warm,
    Update,
    Remove,
    /// Calcifer's own work (`hub::job`): a lock, a publication, a commit recorded at the Hub, a removal. It has no machine,
    /// and one a Calcifer stopped under fails `calcifer_stopped`: asking again is safe.
    Here,
}

/// Where a run goes: `local`, a machine's name, `any`, or `new:<sku>`, a new rental of that card.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(type = "string"))]
#[serde(from = "String", into = "String")]
pub enum On {
    Machine(String),
    Any,
    /// Empty when no card was named, which `machine_set` refuses: the person picks the card (cl-1548).
    New(String),
}

/// `POST /v1/runs`, with an `Idempotency-Key` header: one key names one submission forever.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubmitRun {
    /// Canonical project owner. Absent only for validated project-independent maintenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    pub on: On,
    /// The Tensorhub origin the run belongs to.
    pub hub: String,
    pub kind: Kind,
    /// What it runs, for people (`org/pkg/fn@release`); a built-in names the Cozy release its machine runs it on, once it began.
    pub target: String,
    /// The spec as it is sent to the machine, frozen at submit.
    pub spec: crate::machine::RunSpec,
    /// Local files the run reads, copied once at submit and written to its machine before the
    /// send: what `spec.inputs` names and any other object the spec refers to
    /// (`object://sha256:<hex>/<file>`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<StagedInput>,
    /// Those of `spec.inputs` its machine already holds, which nothing here writes to it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<Digest>,
    /// Where its outputs land: its project's `.runs`, from which each is kept in `files/`. Absent for what is no person's run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out: Option<PathBuf>,
    /// What the CLI noticed while binding the run (fields it dropped, …), kept with the run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
    /// The quote a `new` run's renter agreed to (`POST /v1/run-quotes`): Calcifer refuses a `new`
    /// run without one, and a dearer rental rents nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agreed: Option<Agreed>,
    /// Its outputs that stay on its machine, by name: the result's `Latents` fields.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stays: Vec<String>,
    /// Its machine is placement's pick (its project's machines, or where a run naming none goes), not its caller's: one that ends
    /// places it again. A machine its caller named (`--on`, a render naming one) pins it there (cl-1316).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub placed: bool,
    /// How its prompt was asked, where `spec` doesn't say.
    #[serde(default, skip_serializing_if = "AskedPrompt::is_empty")]
    pub prompt: AskedPrompt,
    /// It's longer than its model makes in one go: `spec` is its first, and these are all of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goes: Option<Box<goes::Goes>>,
}

/// `POST /v1/run-quotes`: what a `new` run would rent, and its price. `null` for a run that rents nothing: one Calcifer carries out itself.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RunQuote {
    pub sku: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
    pub quote: Quote,
    /// What is still open as it is priced: `model=auto` picks its tool once it runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Something noticed about a run that did not stop it: a stable code and a message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Warning {
    pub code: String,
    pub message: String,
}

/// A run's `Warning` code for a mention its function can't use, left out (cl-944): a note, nothing to act on.
pub const MENTION_UNUSED: &str = "mention_unused";

/// A run's `Reason` code when its machine ended under it (shut down, released, or lost), and a box's failure for it (cl-1085): `cozy run
/// retry` and the page's Retry ask it again where it finishes soonest now.
pub const MACHINE_LOST: &str = "machine_lost";

/// A run that has not moved: since when, and on which machine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Stalled {
    pub since_ms: i64,
    pub machine: String,
}

/// A local file a run reads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedInput {
    pub path: PathBuf,
    pub digest: Digest,
    pub length: u64,
}

/// `POST /v1/runs` and `POST /v1/run-quotes`: a run as people ask for it, which Calcifer resolves and
/// binds against its function's interface. Under one `Idempotency-Key` it is one run, whose integer
/// `seed`, when the request omits one, derives from the key.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RunRequest {
    /// `[org/]pkg/fn[@release]`; with `code`, the function of it (empty: none named). Or one of Calcifer's own jobs
    /// (`hub::job`, `cozy/…`), its fields in `input`.
    pub target: String,
    /// Local code, sent by content (cl-819): Calcifer reads no client's folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<crate::code::LocalCode>,
    /// `local`, a machine's name, several machines (the one of them that finishes it soonest), `any`, or `new:<sku>`. None,
    /// Calcifer's to say: a call goes to its project's machines (cl-873), else where it finishes soonest, and a job that makes
    /// something present on a machine to this computer's, else any rental it has.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub on: Vec<On>,
    /// The Tensorhub origin; empty: Calcifer's.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hub: String,
    /// The payload as an object; `terms` override it. A file field holds an uploaded file's
    /// `sha256:<hex>`, a hash prefix of a file of its project's, or a key of `paths`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<serde_json::Map<String, serde_json::Value>>,
    /// The payload as JSON or YAML text, its files named as `input`'s are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_text: Option<String>,
    /// `key=value` (typed as the field is declared), `key:=<json>`, `model.<slot>=<ref>`, one
    /// positional value, and input files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terms: Vec<String>,
    /// Attached files, each into a named input, a labelled occurrence of the declared files, or
    /// those files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileTerm>,
    /// `label-or-index=auto|low|medium|high`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fidelities: Vec<String>,
    /// `[slot=]ref[,strength]`, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<String>,
    /// The client's files and folders the request names by a path, each as written there, sent
    /// first by content (`PUT /v1/files`). Calcifer reads no client's disk: a path not here names no file.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub paths: BTreeMap<String, Sent>,
    /// At most this many GPUs; absent: every GPU its slots support.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
    /// The main model's lane; absent: the Hub's pick for the machine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane: Option<String>,
    /// `KERNEL` or `[SLOT/]COMPONENT=KERNEL`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_kernel: Option<String>,
    /// Dev-only: the Runtime's attention capture spec (JSON), passed to its executors verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_capture: Option<String>,
    /// Keep the function at this level instead of running it (`off` takes it out).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm: Option<crate::machine::WarmLevel>,
    /// The project it belongs to: its id or name, or its folder on Calcifer's computer by its absolute path. A run needs one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Calls a package's `quantize`, which `cozy run` refuses: `cozy model quantize` runs it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub recipes: bool,
    /// The quote a `new` run's renter agreed to (`POST /v1/run-quotes`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agreed: Option<Agreed>,
    /// Explicit user acknowledgement of first-use portable volume key loss disclosure (`--on new:<sku>`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub acknowledge_volume_key_loss: bool,
    /// Explicitly approved `(host_id -> sha256_identity_fingerprint)` pins for portable volume sealing.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub trusted_host_fingerprints: BTreeMap<String, String>,
    /// Keep all outputs of this run on its executing machine without downloading them locally (`--stays`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stays: bool,
    /// Prompt enhancer choice (`"auto"`, `"native"`, `"official"`, `"qwen4"`, `"off"`, or `<org>/<pkg>/<fn>`; Owner decision 2026-12-24).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter: Option<String>,
    /// Shorthand per-run opt-out of automatic prompt enhancement (`--no-enhance` / `--raw`; Owner decision 2026-12-18).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_enhance: bool,
    /// Calcifer's own to say: its words are plain, and a `<title>` in them names no box of its project.
    #[serde(skip)]
    pub plain: bool,
    /// The same, of what Calcifer asks for by itself: `machine::RunSpec::downloads` of the render it's for.
    #[serde(skip)]
    pub downloads: crate::machine::Allowed,
    /// Calcifer's own to say: nobody pressed anything for it. It goes only to a machine that can run it and has its model, as nobody's told
    /// of a download.
    #[serde(skip)]
    pub ahead: bool,
    /// Calcifer's own to say: `Interactive` where someone waits for the answer (a chat, Enhance, a caption, a routed prompt).
    #[serde(skip)]
    pub priority: crate::machine::Priority,
}

impl RunRequest {
    /// One of Calcifer's own jobs (`hub::job`): `target` with `input` as its fields.
    pub fn job(target: &str, input: &impl Serialize, on: Option<On>, hub: String, code: Option<crate::code::LocalCode>) -> Self {
        let input = match serde_json::to_value(input) {
            Ok(serde_json::Value::Object(input)) => Some(input),
            _ => None,
        };
        Self { target: target.to_owned(), input, on: on.into_iter().collect(), hub, code, ..Self::default() }
    }
}

/// One attached file: `name` is an input's field path (`image`, `frames.0`) or a label, absent for
/// one of the declared files; `file` is an uploaded file's `sha256:<hex>`, a hash prefix of a file
/// of its project's, or a key of the request's `paths`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct FileTerm {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub file: String,
}

impl FileTerm {
    /// `--file`'s grammar, `[NAME=]FILE`: an explicit path is never split on `=`.
    pub fn parse(raw: &str) -> Self {
        let bare = || Self { name: None, file: raw.to_owned() };
        if crate::target::written_as_path(raw) {
            return bare();
        }
        match raw.split_once('=') {
            Some((name, file)) => Self { name: Some(name.trim().to_owned()), file: file.trim().to_owned() },
            None => bare(),
        }
    }
}

/// A file or folder a client sent by content (`PUT /v1/files`): a file's digest, or a folder's
/// tree document's (`api::tree`), sent after each file it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum Sent {
    File(Digest),
    Tree(Digest),
}

/// What a path is sent under in a request's `paths`: as written, without the `@` a file may be written with.
pub fn path_key(written: &str) -> &str {
    let written = written.trim();
    written.strip_prefix('@').unwrap_or(written).trim()
}

/// `PUT /v1/files/sha256:<hex>`: a file Calcifer holds for runs to name, by its content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "HeldFile"))]
pub struct File {
    pub digest: Digest,
    pub length: u64,
    pub media_type: String,
}

/// `GET /v1/targets?target=`: what a run of `target` calls, resolved as `POST /v1/runs` resolves it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Target {
    /// `org/pkg`, or local code's `local/<name>`.
    pub package: String,
    /// The function, as the interface spells it; absent: the target names none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<String>,
    /// The release, or local code's source digest.
    pub release: String,
    pub release_from: ReleaseFrom,
    /// What the package does, in a line.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub summary: String,
    /// The package's interface document (`cozy.package/1`).
    pub interface: serde_json::Value,
    /// What a person runs of it, in the order offered: no internal function or recipe.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub functions: Vec<TargetFunction>,
    /// The named function's contract as people read it (`cozy run … --describe`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<String>,
    /// The named function's request schema (`--describe --json`), with the release and why when it is a published one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<serde_json::Value>,
    /// Whether a run of the named function has its prompt rewritten first, unless Settings or the run say otherwise.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rewrites: bool,
    /// Commands to run next.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
}

/// One function a person runs of a package, and what it does.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct TargetFunction {
    pub function: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
}

/// Why a run binds and runs the release it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum ReleaseFrom {
    /// The target named it.
    Asked,
    /// The newest release its machine holds that isn't yanked.
    Installed,
    /// The Hub's newest: its machine holds none, so it installs this.
    Latest,
    /// Local code: its source as it is now.
    Local,
    /// A first-party package from a dev home's packages checkout (xs-195): its source at the checkout's commit.
    Source,
}

impl ReleaseFrom {
    /// Whether it runs code from this computer, not a release.
    pub fn local(self) -> bool {
        matches!(self, ReleaseFrom::Local | ReleaseFrom::Source)
    }
}

impl fmt::Display for ReleaseFrom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ReleaseFrom::Asked => "asked",
            ReleaseFrom::Installed => "installed",
            ReleaseFrom::Latest => "the Hub's latest",
            ReleaseFrom::Local => "local",
            ReleaseFrom::Source => "from source",
        })
    }
}

/// The answer to a submit: 202 when this call recorded the run, 200 (`replay`) when the key had.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Submitted {
    pub run: Run,
    pub replay: bool,
    /// What resolving and binding the request said, in order (dropped fields, cut clips, a machine
    /// without a GPU), for its client to show.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<Note>,
    /// `run` makes the target ready (local code's install): follow it, then send the same request
    /// under the same key again for the call.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preparing: bool,
}

/// Something a request's handling said.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Note {
    pub level: NoteLevel,
    pub message: String,
}

/// A note's weight: information or a warning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum NoteLevel {
    Info,
    Warning,
}

/// Where a run is: queued, in progress, or completed, failed or canceled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "RunStatus"))]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Not yet accepted by a machine (still in the outbox, or sent and unconfirmed).
    Queued,
    InProgress,
    Completed,
    Failed,
    Canceled,
    /// A run status this reader does not know.
    #[serde(other)]
    Unknown,
}

/// Where the plan sent a run, and what that machine's offer quoted when it went (cl-967): `cozy run watch --once`'s `placed`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Placed {
    pub machine: String,
    /// When it was quoted, and the finish the quote said, on this computer's clock. None: unknown, nothing measured timing it there.
    pub quoted_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_at_ms: Option<i64>,
    pub basis: crate::machine::Basis,
    /// Its time is the function's warm one there.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub warm: bool,
    /// Its install, download and load there, part of its finish.
    #[serde(default)]
    pub prepare_ms: u64,
    /// Its weights' bytes it downloads there first.
    #[serde(default)]
    pub fetch_bytes: u64,
    /// Its request's size as its plan read it (cl-1286): its function's own variables, else the guess.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub size: std::collections::BTreeMap<String, f64>,
    /// Its time there on one GPU by its function's own formula (cl-1286); none: it declares none, or it gave none there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formula_ms: Option<u64>,
}

/// One run as Calcifer holds it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Run {
    /// Its id; `<machine>/<number>` for one another client of this account sent.
    pub id: RunId,
    /// This controller's number for it; 0 for one another client sent.
    pub number: u64,
    /// What names it to a person from any folder (cl-987): `KEY-N`, its project's key and its number there; empty for one of
    /// Calcifer's jobs (cl-1028) or one another client sent, which its id names.
    #[serde(default)]
    pub name: String,
    /// Its number on its machine, whose log names it so; none until the machine has taken it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_number: Option<u64>,
    pub kind: Kind,
    pub target: String,
    /// Single-authority human-readable model/tool display label computed once in Calcifer
    /// (consulting built-ins and installed `.wasm` packages). Empty for redacted outsider runs.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub display_label: String,
    pub hub: String,
    pub machine: Option<String>,
    /// The name of the project its outputs land in; none for what is no person's run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// That project's id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    pub status: Status,
    #[serde(default)]
    pub cancel_requested: bool,
    /// The machine's own word for the run: `preparing`, `queued`, `running`, ….
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_state: Option<String>,
    /// Why a run that did not succeed ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<Reason>,
    #[serde(default)]
    pub output: Vec<OutputItem>,
    pub created_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accepted_at_ms: Option<i64>,
    /// When its machine began executing it; its time counts from here, never its queue's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settled_at_ms: Option<i64>,
    /// Live: why a queued run waits, from Calcifer's memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting: Option<String>,
    /// Live: the machine's latest progress.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<Progress>,
    /// Live, while it runs: the words each text output has so far (xs-209), from Calcifer's memory alone; its result holds them whole.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub text: Vec<OutputText>,
    /// With `?detail=full`: verified video segment frame ranges and published completion, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_progress: Option<VideoProgress>,
    /// Live, once it ended: its results coming here (`downloading the result`), their bytes in
    /// place of all of them, their rate and the time that leaves, until they land.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arriving: Option<Progress>,
    /// A run waiting for its turn: its place in its machine's line (1 is next: only the work
    /// running is ahead of it), or among the runs waiting for a machine to be chosen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_position: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
    /// How its machine served the request other than as sent, once settled.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adjustments: Vec<Adjustment>,
    /// The result's canonical JSON, once settled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_ms: Option<u64>,
    /// A memoizable run's computation, once settled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memo: Option<Memo>,
    /// With `?detail=full`: what the machine measured (stages, steps, GPUs, attention).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurements: Option<serde_json::Value>,
    /// It has made no progress for a while. Shown and said once, never acted on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stalled: Option<Stalled>,
    /// With `?detail=full`: the run's settled calls, in the order they ended.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<Call>,
    /// With `?detail=full`: its measurements and its calls', worked out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<crate::calcifer::report::Report>,
    /// With `?detail=full`: what was asked of it, to show and to ask again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<RunAsked>,
    /// The GPU it ran on, by name, once settled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    /// Where the plan sent it, and what it quoted there (cl-967); none for a run no plan placed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placed: Option<Placed>,
    /// Past its first attempt (cl-1173): which it is and why the one before stopped. None on its first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry: Option<Retry>,
    /// Auto-routing provenance when the run was routed via `model: "auto"` or `cozy/auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routed: Option<crate::calcifer::project::AutoRouteProvenance>,
    /// Number of GPUs allocated to execute this run (`1` for single-GPU, `>= 2` for multi-GPU gang); none when not yet placed or CPU-only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_width: Option<u32>,
}

impl Run {
    /// Whether it's a shot that ended before all of it was made (`goes`).
    pub fn short(&self) -> bool {
        self.warnings.iter().any(|warning| warning.code == goes::SHORT)
    }

    /// What a reader outside an encrypted project may know of one of its runs (cl-1242, the release coordinator's ruling): that it
    /// is there, its id and number, its kind, its machine, its state and times, and how many steps it has gone. Nothing its project
    /// wrote or chose: not its project's name, nor its key (`KEY-N` is made from that name), its tool, its stage, its outputs or their
    /// files, its words, its log lines, why it waits or ended, what it asked. The one rule for both kinds of outsider: another project
    /// on its computer (Calcifer's `Machines::picture_for`) and another computer on the account (the engine's queue, `estimate::roots`,
    /// which gives it no function, stage or models). Another run's words name it as the engine's `others::Others` rules (cl-1223): by
    /// its id only to its own project's readers. Each field is said here, so one added to `Run` is decided, never passed on.
    pub fn outsider(&self) -> Run {
        Run {
            id: self.id.clone(),
            number: self.number,
            name: String::new(),
            machine_number: self.machine_number,
            kind: self.kind,
            target: String::new(),
            display_label: String::new(),
            hub: String::new(),
            machine: self.machine.clone(),
            project: None,
            project_id: self.project_id.clone(),
            status: self.status,
            cancel_requested: self.cancel_requested,
            machine_state: self.machine_state.clone(),
            reason: None,
            output: vec![],
            created_at_ms: self.created_at_ms,
            accepted_at_ms: self.accepted_at_ms,
            started_at_ms: self.started_at_ms,
            settled_at_ms: self.settled_at_ms,
            waiting: None,
            progress: self.progress.as_ref().map(|progress| Progress {
                completed: progress.completed,
                total: progress.total,
                at_ms: progress.at_ms,
                ..Progress::default()
            }),
            text: vec![],
            video_progress: None,
            arriving: None,
            queue_position: self.queue_position,
            warnings: vec![],
            adjustments: vec![],
            result: None,
            execution_ms: self.execution_ms,
            memo: None,
            measurements: None,
            stalled: None,
            calls: vec![],
            report: None,
            request: None,
            gpu: None,
            placed: None,
            retry: None,
            routed: None,
            gpu_width: None,
        }
    }
}

/// A run sent again, its machine lost under it or its GPU failed (cl-1132, cl-935): "attempt 2 of 3: stand-r shut down".
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Retry {
    pub attempt: u32,
    pub attempts: u32,
    /// The earlier attempt whose reasoning this attempt repeated exactly. Live completion only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replayed_reasoning: Option<u32>,
    /// Why the attempt before stopped, in one line; empty when that wasn't kept.
    #[serde(default)]
    pub why: String,
}

impl std::fmt::Display for Retry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "attempt {} of {}", self.attempt, self.attempts)?;
        match self.why.is_empty() {
            true => Ok(()),
            false => write!(f, ": {}", self.why),
        }
    }
}

/// A text output's words so far, as its machine streams them (xs-209): `index` 0 for a single output, from 1 a list's item.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct OutputText {
    pub output: String,
    pub index: u32,
    pub text: String,
    /// All of it is said: what's left is to keep it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ended: bool,
}

/// A video's verified segment plan and the completed prefix, in absolute shot frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct VideoProgress {
    pub fps: u32,
    /// Frames kept from an earlier video; no computation is claimed for them in this run.
    pub resumed_at: u64,
    /// End of the published completed prefix, including the frames kept before this run.
    pub completed_frames: u64,
    pub segments: Vec<VideoSegmentProgress>,
}

/// One actual generated segment of a video run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct VideoSegmentProgress {
    pub from_frame: u64,
    pub to_frame: u64,
    pub status: VideoSegmentStatus,
}

/// Completed means this segment's output was published, not an estimated elapsed share.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum VideoSegmentStatus {
    Pending,
    InProgress,
    Completed,
    /// A segment status this reader does not know.
    #[serde(other)]
    Unknown,
}

/// What a run was asked, as it was bound. Read-only: asking it again is a new `POST /v1/runs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RunAsked {
    pub target: String,
    /// Its payload, each file by its `sha256:`, and `models` for the models and LoRAs it chose: what `input` takes.
    pub input: serde_json::Map<String, serde_json::Value>,
    /// Its integer seed, given or derived from its key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "AskedPrompt::is_empty")]
    pub prompt: AskedPrompt,
}

/// How a person asked for a prompt, where the run's input doesn't say: what asking it again starts from (cl-1648).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AskedPrompt {
    /// The words they typed, by field, where the input holds a rewriter's. Empty for a field they left out.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub typed: BTreeMap<String, String>,
    /// The rewriter they chose for this run, as `RunRequest.rewriter` takes it; `off` for none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter: Option<String>,
    /// Invocation parameters inferred by the prompt enhancer for user-unset inferable fields (`xs-291`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inferred_params: BTreeMap<String, serde_json::Value>,
    /// Semantic reference IDs selected for the model invocation (`cl-1851`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected_references: Vec<String>,
    /// Semantic reference IDs omitted by the prompt enhancer (`cl-1851`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted_references: Vec<String>,
    /// The shot of a video's timeline that the run makes. It's asked again there, not by its run: only its video has a place for its film.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shot: Option<String>,
}

impl AskedPrompt {
    pub fn is_empty(&self) -> bool {
        self.typed.is_empty()
            && self.rewriter.is_none()
            && self.inferred_params.is_empty()
            && self.selected_references.is_empty()
            && self.omitted_references.is_empty()
            && self.shot.is_none()
    }
}

/// One request field a run's executor served other than as sent (`Outcome.adjustments`).
pub use crate::machine::Adjustment;

/// A memoizable run's or call's computation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct Memo {
    /// `sha256:<hex>`.
    pub computation: String,
    /// Answered from a result its machine held: nothing ran.
    pub memoized: bool,
    /// What keyed its code (`machine::Outcome::memo_basis`); empty from a machine that predates it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub basis: String,
}

/// One settled call of a run (the run's own function or a child call).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Call {
    pub run: String,
    pub index: u32,
    pub function: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    pub status: String,
    pub called_at_ms: i64,
    pub finished_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurements: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<Reason>,
    #[serde(default)]
    pub memoized: bool,
    /// What keyed a memoizable call's code (`Memo::basis`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub memo_basis: String,
}

impl Call {
    /// Where it sits under its run: its request less the run's (`0`; call 1 of call 0: `0/1`).
    pub fn path(&self) -> String {
        self.run.split_once('/').map_or_else(|| self.index.to_string(), |(_, path)| path.to_owned())
    }
}

/// Why a run or call did not succeed, as its machine said it (with its traceback) or as
/// Calcifer did.
pub use crate::machine::Reason;

/// Where an output is: still arriving, complete, or final in a run that did not complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    InProgress,
    Completed,
    Incomplete,
    /// An item status this reader does not know.
    #[serde(other)]
    Unknown,
}

/// One output of a run at its newest revision, rewritten in place.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct OutputItem {
    /// `<number>/<name>`, or `<number>/<name>/<i>` for a list's item `i`.
    pub id: String,
    pub name: String,
    /// A list item's 1-based index; 0 for a single output.
    pub index: u32,
    pub rev: u64,
    pub length: u64,
    pub media_type: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    pub status: ItemStatus,
    /// The final bytes' digest, once done.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Digest>,
    /// Calcifer's own: the file holding this revision's bytes once they landed. Never on the wire: a client fetches `url`.
    #[serde(skip)]
    pub path: Option<PathBuf>,
    /// Where Calcifer serves those bytes once they landed, an API path; a folder's is its tree document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// The file in its project's folder that holds them, by its path there (`files/<sha256>.webp`). None of an encrypted project, whose
    /// files are readable only while it's open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// A picture's or video's size, measured as this revision landed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// A video's or sound's length: measured as this revision landed, else its machine's word.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Why this revision's bytes will not land (its machine ended, or holds them no more).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_error: Option<String>,
    /// A checkpoint already written to TensorFS; it has no output bytes to export here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<crate::machine::CheckpointRef>,
    /// Untyped bytes, such as a model's latents, of a run that made something else: its machine keeps them, they aren't
    /// brought here unless something needs them, and nothing waits for them. A person isn't told of them.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stays: bool,
    /// Zero-round-trip artifact handle (`artifact:sha256:<hex>`) when the output is retained on its machine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
    /// Run-scoped output reference (`run:<id>/<output>[/<index>]`) when the output is retained on its machine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_ref: Option<String>,
    /// Active remote artifact lease ID on the executing machine, if leased.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_id: Option<String>,
    /// Unix timestamp (ms) when the remote artifact lease expires, if leased.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_expires_at_ms: Option<i64>,
}

/// `POST /v1/artifacts/release`: explicitly release a remote artifact lease early.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseArtifactRequest {
    /// Lease ID (`lease-...`), `artifact:sha256:<hex>`, `run:<id>/<output>`, or `sha256:<hex>`.
    pub reference: String,
    /// Optional machine name override when releasing a raw lease ID not tracked locally.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    /// Optional project context for resolving `run:<name>/<output>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
}

/// One released remote artifact lease.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleasedLease {
    pub lease_id: String,
    pub machine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
}

/// Response to `POST /v1/artifacts/release`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleasedArtifact {
    pub released: Vec<ReleasedLease>,
}

/// `PUT /v1/upcoming`: request a machine to prefetch upcoming models or functions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchRequest {
    /// Targets (`[org/]pkg[/fn][@release]`) or model references (`org/model[@release]`) to prefetch.
    pub models: Vec<String>,
    /// Machine to prefetch on (`local` or a machine name). Defaults to an active rental or `local`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<String>,
    /// Optional TensorHub origin; empty uses Calcifer's default.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hub: String,
    /// Optional precision lane override (bf16, fp8, int8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane: Option<String>,
}

/// Response to `PUT /v1/upcoming`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prefetched {
    pub machine: String,
    pub queued: Vec<String>,
}

/// Response to `DELETE /v1/upcoming`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchCanceled {
    pub machines: Vec<String>,
}

impl OutputItem {
    /// A checkpoint reference needs no local byte export.
    pub fn is_checkpoint(&self) -> bool {
        self.checkpoint.is_some()
    }

    /// Still owed to Calcifer: its last revision neither landed nor failed.
    pub fn owed(&self) -> bool {
        !self.is_checkpoint() && !self.stays && self.url.is_none() && self.export_error.is_none()
    }
}

/// Canonical leading-dot file extension (e.g. `.png`, `.mp4`, or `""`) for a media MIME type.
pub fn output_extension(media_type: &str) -> &'static str {
    let media_type = media_type.split(';').next().unwrap_or("").trim();
    match media_type.to_ascii_lowercase().as_str() {
        "image/png" => ".png",
        "image/jpeg" | "image/jpg" => ".jpg",
        "image/webp" => ".webp",
        "image/gif" => ".gif",
        "image/avif" => ".avif",
        "video/mp4" => ".mp4",
        "video/webm" => ".webm",
        "audio/wav" | "audio/x-wav" | "audio/wave" => ".wav",
        "audio/mpeg" => ".mp3",
        "audio/flac" => ".flac",
        "audio/ogg" => ".ogg",
        "application/json" => ".json",
        "text/plain" => ".txt",
        _ => "",
    }
}

/// An export filename with complete output name/index identity, shared by Calcifer and client downloads.
/// Sanitizing or truncating the readable part cannot merge distinct slots; TensorFS objects stay content-addressed.
pub fn output_file_name(number: u64, name: &str, index: u32, media_type: &str) -> String {
    use sha2::{Digest as _, Sha256};
    let mut identity = Sha256::new();
    identity.update((name.len() as u64).to_le_bytes());
    identity.update(name.as_bytes());
    identity.update(index.to_le_bytes());
    let identity = hex::encode(identity.finalize());
    let name: String = (name.chars().take(128))
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '.' | '_' | '-' => c,
            _ => '_',
        })
        .collect();
    let stem = match index {
        0 => format!("{number}-{name}"),
        i => format!("{number}-{name}-{i}"),
    };
    let extension = output_extension(media_type);
    format!("{stem}-{identity}{extension}")
}

/// The machine's progress report, as it last sent it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Progress {
    pub stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fraction: Option<f64>,
    /// How far this stage is, when it says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_fraction: Option<f64>,
    #[serde(default)]
    pub completed: u64,
    #[serde(default)]
    pub total: u64,
    /// What `completed` counts: empty for steps; `tokens` for a decode's, whose `total` is only its cap: a count, never a share of
    /// it; anything else (`slices`) is a share of its stage. Only steps say how long the run still takes.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub unit: String,
    #[serde(default)]
    pub bytes_done: u64,
    #[serde(default)]
    pub bytes_total: u64,
    #[serde(default)]
    pub step_ms: f64,
    /// The stage's steady step time: the median of its last five steps after the first; 0 before
    /// its second.
    #[serde(default)]
    pub step_steady_ms: f64,
    /// When the machine last saw it move (Unix ms; 0: unknown): how long a run has not.
    #[serde(default)]
    pub at_ms: i64,
    /// How far the run is, as Calcifer reads it: its own fraction, else its stage's, else its
    /// steps', else its bytes'.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_fraction: Option<f64>,
    /// The stage's bytes a second over its last 10 s, once a second of them is seen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_per_s: Option<f64>,
    /// The seconds the run has left, all of it, as Calcifer estimates them (CALCIFER-API.md "Time
    /// left"): what runs like it took before, and its own steps as they come. None: no basis yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_s: Option<i64>,
    /// How far to trust `eta_s`, 0 to 1: higher with closer history and more of the run done.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_confidence: Option<f64>,
    /// What `eta_s` stands on; `first_run` with none: nothing like it ran on any card this computer knows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_basis: Option<EtaBasis>,
    /// The number of its newest preview of what it's making (`GET /v1/runs/{id}/preview`), from 1;
    /// none until its machine made one for a client asking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<u64>,
    /// The downloads and installs it waits on (cl-1205, cl-1218), by their `Operation::id` in its machine's `status.activity`,
    /// installs first: its box and row say it waits and link there, and show no bytes of their own.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub waiting_on: Vec<String>,
    /// The bytes those downloads have fetched of what they have to, together (0: nobody knows yet), for who follows only the run: a
    /// terminal. The page's rows say each download's own.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub fetched: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub to_fetch: u64,
}

impl Progress {
    /// It counts a decode's tokens, whose total is only a cap.
    pub fn tokens(&self) -> bool {
        self.unit == TOKENS
    }

    /// The part of the whole it is in, as a scope of its stage's path names it up front (`Segment 2 of 3 / denoise`): its number, 1
    /// first, and how many there are.
    pub fn part(&self) -> Option<(u64, u64)> {
        self.stage.split(" / ").find_map(|scope| {
            let mut words = scope.rsplit(' ');
            let of: u64 = words.next()?.parse().ok()?;
            (words.next()? == "of").then_some(())?;
            let at: u64 = words.next()?.parse().ok()?;
            (at >= 1 && at <= of).then_some((at, of))
        })
    }

    /// Its stage without the scopes it is in: `decode_video` of `Segment 2 of 3 / decode_video`.
    pub fn own_stage(&self) -> &str {
        self.stage.rsplit(" / ").next().unwrap_or(&self.stage)
    }
}

/// The unit of a decode's count (`Progress::unit`).
pub const TOKENS: &str = "tokens";

/// What a time left stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum EtaBasis {
    /// Runs like it on this machine, and its own steps as they come.
    Machine,
    /// Runs like it on other machines of this GPU, and its own steps.
    Gpu,
    /// Another card's time for it, scaled to this one as their benchmarks compare (`Basis::Scaled`), and its own steps.
    Card,
    /// Its own steps alone: nothing like it ran anywhere this computer knows.
    Steps,
    /// The bytes it moves now, left at their rate, alone: its time left is at least this.
    Bytes,
    /// Nothing yet: no run like it on any card this computer knows, and no step of its own.
    FirstRun,
    /// An ETA basis this reader does not know.
    #[serde(other)]
    Unknown,
}

/// `POST /v1/run-estimates` (cl-816): when each machine a run may go to would finish it, as each
/// says now. Nothing is sent or reserved.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RunEstimate {
    /// One per machine that answered, for each copy in turn, the soonest finish first.
    pub machines: Vec<MachineEstimate>,
    /// Where the run would go: the soonest finish, a rental before `local` on a tie.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub soonest: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<Note>,
}

/// One machine's quote for a run, or for one of `count` copies of it. Times are ms from the answer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MachineEstimate {
    pub machine: String,
    /// Which copy, 0 first.
    pub job: u32,
    /// It can run there at all; one that can't says why (`refusal`) and has no times.
    pub fits: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<Reason>,
    /// The GPUs it would run on; 0: none.
    pub width: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_ms: Option<u64>,
    /// Its code's install and, its weights not there, their download and load: part of `start_ms`.
    pub prepare_ms: u64,
    /// How many runs start there before it.
    pub queue_position: u32,
    pub basis: crate::machine::Basis,
    /// A machine on its way (a rental booting or ordered): when it should serve, part of `start_ms` (cl-915).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ready_ms: Option<u64>,
    /// The request's size as its plan read it (cl-1286): its function's own variables, else the guess.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub size: std::collections::BTreeMap<String, f64>,
    /// Its time there on one GPU by its function's own formula (cl-1286); none: it declares none, or it gave none there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formula_ms: Option<u64>,
}

/// A run waiting for GPUs another run or its machine's own work holds, as its machine says it (the engine's `GpuAllocation` wait): how
/// many, and about how long until they're free, as its machine times it (cl-1187); 0: it can't.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct GpuWait {
    pub width: u32,
    pub left_ms: u64,
}

/// One event of a run's stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "RunEvent"))]
#[serde(tag = "type")]
pub enum Event {
    #[serde(rename = "run.created")]
    Created { sequence_number: u64, run: Run },
    #[serde(rename = "run.queued")]
    Queued { sequence_number: u64, run: Run },
    #[serde(rename = "run.in_progress")]
    InProgress { sequence_number: u64, run: Run },
    #[serde(rename = "run.completed")]
    Completed { sequence_number: u64, run: Run },
    #[serde(rename = "run.failed")]
    Failed { sequence_number: u64, run: Run },
    #[serde(rename = "run.canceled")]
    Canceled { sequence_number: u64, run: Run },
    #[serde(rename = "output_item.added")]
    OutputAdded {
        sequence_number: u64,
        output_index: u32,
        item: OutputItem,
    },
    #[serde(rename = "output_item.delta")]
    OutputDelta {
        sequence_number: u64,
        output_index: u32,
        item_id: String,
        rev: u64,
        length: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        appended_from: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        checkpoint: Option<crate::machine::CheckpointRef>,
    },
    #[serde(rename = "output_item.done")]
    OutputDone {
        sequence_number: u64,
        output_index: u32,
        item: OutputItem,
    },
    /// The item landed in Calcifer at its current revision (`item.url`).
    #[serde(rename = "output_item.landed")]
    OutputLanded {
        sequence_number: u64,
        output_index: u32,
        item: OutputItem,
    },
    #[serde(rename = "run.log")]
    Log {
        sequence_number: u64,
        at_ms: i64,
        level: String,
        text: String,
    },
    /// A settled call of the run (its own function's or a child's).
    #[serde(rename = "run.call")]
    Call { sequence_number: u64, call: Call },
    #[serde(rename = "run.progress")]
    Progress { progress: Progress },
    /// Why the run waits now; an empty reason: it waits no longer. `gpus`: it waits for GPUs, as its machine said (cl-1247).
    #[serde(rename = "run.waiting")]
    Waiting {
        reason: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gpus: Option<GpuWait>,
    },
    /// Its results coming here once it ended, each second until they land (`Run::arriving`).
    #[serde(rename = "run.arriving")]
    Arriving { progress: Progress },
    /// Words a text output made, as the Responses API's `response.output_text.delta` says them (xs-209): live, appended to what came
    /// before. `item_id` is the output's name, `<name>/<n>` for a list's item `n`. `attempt` is which attempt at the run says so: a
    /// later one that answers otherwise begins every item's words again, and those before them are no part of its answer. One that
    /// says the same goes on from them.
    #[serde(rename = "output_text.delta")]
    OutputTextDelta {
        #[serde(default)]
        attempt: u32,
        output_index: u32,
        item_id: String,
        delta: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        part_index: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sequence: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        byte_offset: Option<u64>,
    },
    /// What a model thinks before it answers, live and appended as `output_text.delta` is, but never part of the answer: once its
    /// run ended no record or result holds it, but beside the calls it led to. `byte_offset` counts the thinking alone.
    #[serde(rename = "reasoning_text.delta")]
    ReasoningTextDelta {
        attempt: u32,
        output_index: u32,
        item_id: String,
        delta: String,
        byte_offset: u64,
    },
}

impl Event {
    /// The lifecycle event that says `run` as it is now; `created` for its first.
    pub fn lifecycle(sequence_number: u64, run: Run, created: bool) -> Self {
        match run.status {
            Status::Queued | Status::Unknown if created => Event::Created {
                sequence_number,
                run,
            },
            Status::Queued | Status::Unknown => Event::Queued {
                sequence_number,
                run,
            },
            Status::InProgress => Event::InProgress {
                sequence_number,
                run,
            },
            Status::Completed => Event::Completed {
                sequence_number,
                run,
            },
            Status::Failed => Event::Failed {
                sequence_number,
                run,
            },
            Status::Canceled => Event::Canceled {
                sequence_number,
                run,
            },
        }
    }

    /// The event's place in its run's durable stream; `None` for a live event.
    pub fn sequence_number(&self) -> Option<u64> {
        match self {
            Event::Created {
                sequence_number, ..
            }
            | Event::Queued {
                sequence_number, ..
            }
            | Event::InProgress {
                sequence_number, ..
            }
            | Event::Completed {
                sequence_number, ..
            }
            | Event::Failed {
                sequence_number, ..
            }
            | Event::Canceled {
                sequence_number, ..
            }
            | Event::OutputAdded {
                sequence_number, ..
            }
            | Event::OutputDelta {
                sequence_number, ..
            }
            | Event::OutputDone {
                sequence_number, ..
            }
            | Event::OutputLanded {
                sequence_number, ..
            }
            | Event::Log {
                sequence_number, ..
            }
            | Event::Call {
                sequence_number, ..
            } => Some(*sequence_number),
            Event::Progress { .. } | Event::Waiting { .. } | Event::Arriving { .. } | Event::OutputTextDelta { .. }
            | Event::ReasoningTextDelta { .. } => None,
        }
    }

    /// Whether the run ends here: nothing about it changes after it but its outputs landing.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Event::Completed { .. } | Event::Failed { .. } | Event::Canceled { .. }
        )
    }
}

/// `GET /v1/runs`, newest first.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RunList {
    pub runs: Vec<Run>,
    /// How many more runs match beyond the limit.
    #[serde(default)]
    pub older: u64,
    /// The machine `?machine=` named, by its name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    /// Matching runs the store cannot read, each as `run N: why`, left out of `runs`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unreadable: Vec<String>,
    /// With `?machine=`, newest first: its runs other clients of this account sent, as it reports
    /// them now (`Run::machine_number`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub others: Vec<Run>,
}

/// `PUT /v1/events/{stream}`: the projects a page on that stream shows, which Calcifer holds open
/// while it lasts or until it shows others, and whether it shows a machine's view: its runs that
/// are no project's (installs, updates). A page stream hears a run only of what it shows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Shown {
    pub projects: Vec<String>,
    /// Per-project cursor the client's cached copy already stands at (cl-1360).
    /// When present and behind the project's current cursor, Calcifer replays what changed since
    /// on this stream ahead of live events (or sends `whole: true` when incremental replay isn't possible).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub have: BTreeMap<String, ProjectEventCursor>,
    /// Hold the event reader without updating recency or starting speculative downloads.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub observe_only: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub machines: bool,
    /// It shows machines' GPU use (cl-1191): every machine's is read each second while one does, and sent as `machine.gpus`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub gpus: bool,
}

/// The Readers installed by `PUT /v1/events/{stream}`. IDs not in `held` are not acknowledged;
/// at most 64 IDs are attempted, and attempted IDs that could not open retain their refusal.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ProjectShowReply {
    pub held: Vec<String>,
    pub refused: BTreeMap<String, ProjectShowRefusal>,
    /// Current cursor for each held project at the time `show` installed its reader (cl-1360).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cursors: BTreeMap<String, ProjectEventCursor>,
}

/// One requested project's refusal, independent of the other projects on the same stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ProjectShowRefusal {
    pub status: u16,
    pub error: crate::error::Error,
}

/// A project event's position in one controller process. Generations never compare across
/// restarts; a full snapshot covers only positions captured before its read began.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ProjectEventCursor {
    pub generation: String,
    pub sequence: u64,
}

/// `GET /v1/events`: what a client keeps on screen, on one stream, each thing whole as its route
/// answers it. No backlog: a client subscribes, then reads what it holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "type")]
pub enum StreamEvent {
    /// First on every stream. `stream` names it for `PUT /v1/events/{stream}`.
    #[serde(rename = "hello")]
    Hello { version: String, stream: String },
    #[serde(rename = "run.updated")]
    RunUpdated { run: Box<Run> },
    #[serde(rename = "machine.updated")]
    MachineUpdated { machine: Box<Machine> },
    /// It left the list.
    #[serde(rename = "machine.removed")]
    MachineRemoved { name: String },
    /// Its GPUs' use that second (cl-1191), only to a stream whose page shows it (`Shown::gpus`), and never kept.
    #[serde(rename = "machine.gpus")]
    MachineGpus { name: String, reading: GpuUse },
    /// `rev` is opaque, and changes whenever the project does. Optional
    /// `cursor` is its emission position, comparable only with the same controller generation.
    #[serde(rename = "project.changed")]
    ProjectChanged {
        id: String,
        rev: String,
        /// The assets whose row is another now. Absent when `whole` is true.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        assets: Option<Vec<String>>,
        /// Inline changed asset rows (cl-1142, cl-1360) so clients apply deltas without `/read`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rows: Option<Vec<crate::calcifer::project::Asset>>,
        /// Document heads at which `rows` were read.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        heads: Vec<String>,
        /// The project's revision `rows`, `gone` and `state` were read at, as a project's `seq`. None when `whole` is true.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seq: Option<u64>,
        /// Those gone from it.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gone: Vec<String>,
        /// What's said of the project besides its assets changed.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        head: bool,
        /// Inline project head state (`?assets=false`) when `head` changed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        state: Option<Box<crate::calcifer::project::State>>,
        /// Canvas rows folded into replay (key -> Some(card) or None if deleted).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        canvas: Option<BTreeMap<String, Option<crate::calcifer::project::Card>>>,
        /// Canvas revision sequence corresponding to folded `canvas` rows.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        canvas_seq: Option<u64>,
        /// Project runs updated since the client's cursor (on replay).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        runs: Vec<Run>,
        /// Thumbnails completed since the client's cursor (on replay).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        thumbs: Vec<String>,
        /// True when Calcifer cannot replay incrementally from `have` (different generation,
        /// evicted history, or >256 rows): the client reads `GET /v1/projects/{id}` once unless
        /// already at `>= cursor`.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        whole: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cursor: Option<ProjectEventCursor>,
    },
    /// Public protection metadata reaches every tab, including tabs showing another project.
    #[serde(rename = "project.vault")]
    ProjectVault { id: String, state: String },
    /// Before a lock, a storage change or a stop closes the project, to each page showing it: send what's typed of it now, then answer
    /// `POST /v1/events/{stream}/saved` (cl-1067). A page that doesn't know it skips it, as any type it doesn't know.
    #[serde(rename = "project.saving")]
    ProjectSaving { id: String },
    /// Its folder is gone (deleted, moved away, on a drive that isn't there): where it was. Nothing of it reads, so a stream showing it
    /// is told this in place of `project.changed`, and asks it nothing more (cl-980). Deleted here, every stream hears it (cl-1097).
    #[serde(rename = "project.gone")]
    ProjectGone { id: String, path: String },
    /// The index changed (a project renamed or deleted): `GET /v1/projects` again.
    #[serde(rename = "projects.changed")]
    ProjectsChanged,
    /// What `GET /v1/tools` lists changed: a dev home's first-party package read from its source (cl-1126). `GET /v1/tools` again.
    #[serde(rename = "tools.changed")]
    ToolsChanged,
    /// How the page looks everywhere (`GET /v1/appearance`) changed.
    #[serde(rename = "appearance")]
    Appearance { appearance: Appearance },
    /// The rows of a project's canvas that changed, at revision `seq`; none is a row gone.
    #[serde(rename = "canvas")]
    Canvas { id: String, seq: u64, cards: BTreeMap<String, Option<crate::calcifer::project::Card>> },
    /// A project's render as it stands now, whole, when more than one job changed: it began or ended, said something, or a machine or
    /// a shot joined it. `GET /v1/projects/{id}` has it as `board`; a client keeps the one with the highest `seq`.
    #[serde(rename = "board.updated")]
    BoardUpdated { project: String, board: Box<crate::calcifer::project::Board> },
    /// One job of a project's render as it stands now, whole; `GET /v1/projects/{id}` has them all under `board`.
    #[serde(rename = "job.updated")]
    JobUpdated { project: String, job: Box<crate::calcifer::project::Job>, seq: u64 },
    /// What a machine is fetching ahead of a project's queued jobs, as it stands now.
    #[serde(rename = "ahead.updated")]
    AheadUpdated { project: String, ahead: Box<crate::calcifer::project::Ahead> },
    /// A project's history moved: an edit, an undo or a redo. `undo` and `redo` are what each would take now.
    #[serde(rename = "history")]
    History {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        undo: Option<Box<crate::calcifer::project::HistoryEntry>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        redo: Option<Box<crate::calcifer::project::HistoryEntry>>,
    },
    /// A thumbnail of a project's file was made, or can't be (cl-982): one asked for before it was answered `202 thumb_pending`; it's
    /// asked again.
    #[serde(rename = "thumb")]
    Thumb { project: String, sha256: String },
    /// This stream fell behind: read again what you hold.
    #[serde(rename = "resync")]
    Resync,
}

/// What a machine is to Calcifer: this computer's, a rental, or another computer's paired or added peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum MachineKind {
    /// This computer's machine.
    Local,
    /// A machine rented through a Hub.
    Rental,
    /// Another computer's machine, paired or added by address.
    Peer,
    /// A machine kind this reader does not know.
    #[serde(other)]
    Unknown,
}

/// Where a machine is in its life, as Calcifer sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum MachineState {
    /// No address yet: runs to it wait in the outbox.
    Booting,
    Ready,
    /// Its end is asked of its Hub, which has not yet affirmed it.
    Ending,
    Ended,
    /// `local` is not running: it starts when something uses it.
    Stopped,
    /// A state this reader does not know (a newer Calcifer's): shown as unknown, never refused.
    #[serde(other)]
    Unknown,
}

/// One machine as Calcifer knows it: its kind, state, address, rental, latest status and runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Machine {
    /// A rental's name is its host's, as its Hub names it once it places it there (Paul 11-12: one host, one name).
    pub name: String,
    /// What a rental is said as, in its name's place, until its Hub names the host it's placed on: `Renting an RTX 4090…`.
    /// Its name meanwhile is a handle, never shown. Placed again on another host, it's said so again until that host's word.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    pub kind: MachineKind,
    pub state: MachineState,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hub: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rental_id: Option<String>,
    /// The name it had before its Hub named it; it keeps resolving.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    /// Candidate `host:port` endpoints for a peer machine (e.g. LAN, Tailscale, public), tried in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub addresses: Vec<String>,
    /// Trust tier for a peer machine (`compute` or `vault_peer`); absent for local and rental machines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<PeerTier>,
    /// The sha256 of its pinned TLS leaf.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<Digest>,
    /// Why it ended; while `ending`, why by its Hub's word when the Hub ends it (its provider stopped it: cl-1203). A rental is
    /// up, ending or ended, never offline in between (Paul 11-17).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Why nothing can run on it (cl-977): its own word (`stuck_in_driver`: the engine before its own can't exit, and its GPUs
    /// can't be opened), or this computer's (`silent_after_update`: a rental that hasn't answered since an update restarted it; `key_lost`: one whose key is gone).
    /// It takes no work; a rental is released, by itself or by the computer that ordered it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broken: Option<crate::machine::Broken>,
    /// The Hub's word, for a rental.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rental: Option<Rental>,
    /// How to log in, for a rental rented with an SSH key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh: Option<Ssh>,
    /// The machine's own latest Status, once it answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<MachineStatus>,
    /// Why its Status cannot be read now (`status` is then the last it read), and since when.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unreachable: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unreachable_since_ms: Option<i64>,
    /// How far a booting rental is, for people; what `local` downloads for its graphics card, while it does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boot: Option<String>,
    /// A booting rental's acquisition attempt, as its Hub says it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<Attempt>,
    /// Its function runs, its GPUs' work, every client's: this computer's by its records, another's as the machine says (cl-1193).
    /// Installs, downloads, updates and removals aren't counted (cl-889).
    #[serde(default)]
    pub running: u32,
    #[serde(default)]
    pub queued: u32,
    /// Calcifer's jobs on it (an install, a download, an upload, a quantization, an update, a removal; on `local` also its own:
    /// a lock, a publication, cozy's update), cl-1028: those going, and the last that ended of each job type (install, download,
    /// upload, quantize, warm, remove, update, lock, publish) and outcome (completed, failed, canceled). They are no project's runs: none is
    /// listed with runs, and an ended one is kept until a newer one of its type and outcome ends here a minute or more after it, or its
    /// machine goes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jobs: Vec<Run>,
    /// Its Hub did not answer the last listing.
    #[serde(default)]
    pub unverified: bool,
    /// On `local`: where other computers reach it while an offer is open or a peer is admitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reach: Option<String>,
    /// On `local`: peers admitted in `keys/peers.json`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peers: Vec<AdmittedPeer>,
    /// On `local`: Unix milliseconds until which a pairing offer is open, when one is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairing_open_until_ms: Option<i64>,
    /// On a peer migrated from legacy `owner.pem`: must be re-paired with `cozy machine share` / `join`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub needs_pairing: bool,
    /// What an ending machine waits for before its end is carried out: its runs' outputs to land
    /// here. None once its end is under way, or when nothing holds it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ending: Option<String>,
    /// Why its last end failed (this computer's sign-in, or the Hub's refusal): nothing was ended,
    /// and a rental may still bill. Ending it again asks again; Calcifer also asks again, paced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_failed: Option<String>,
    /// An ending rental its Hub took the release of minutes ago and has not said is gone: it may still
    /// bill, and Calcifer keeps asking (cl-977).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_unconfirmed: Option<String>,
    /// In a dev home (`dev = true`), a rental this computer ordered and the open RC's builds (cl-922).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rc: Option<RcFollow>,
    /// The software an update by hand held it on, in that update's words: it moves to neither the open RC nor a package's floor
    /// until `cozy machine update <name>` names nothing (cl-952).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<String>,
    /// What it runs that its hold names otherwise (`Runtime 0.48.0.dev2319 · cozy 0.27.0-dev`), while no update of it is going: the
    /// hold is what was asked, this what it runs (cl-1196).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unheld: Option<String>,
    /// On `local`, while its machine doesn't run: its disk is full (cl-1857).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_full: Option<DiskFull>,
    /// What Calcifer itself does with it (cl-1761), beside what the machine does (`status.activity`): said without a status too.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<Operation>,
}

/// This computer's disk with too little room for its machine to start: what a person reads, and the models they can remove
/// (`POST /v1/machines/local/models/remove`), least recently used first. None on another disk is listed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DiskFull {
    pub line: String,
    pub models: Vec<project::Removable>,
}

/// A dev home's rental and the open RC's newest builds (cl-922).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RcFollow {
    /// The open RC: `0.25.0`.
    pub rc: String,
    /// `current`: it runs the RC's builds; `behind`: it moves to them once it has no work; `held`: an update by hand held it on
    /// other software, which `detail` says it runs or not; `none`: the RC has no build for it, or can't be read now.
    pub state: String,
    /// What it runs or moves to, what holds it, or why there is none, in words.
    pub detail: String,
}

/// A duration as Paul writes it: `41s`, `3m 12s`, `2h 5m`.
pub fn clock(ms: i64) -> String {
    let s = (ms / 1000).max(0);
    match (s / 3600, s % 3600 / 60, s % 60) {
        (0, 0, s) => format!("{s}s"),
        (0, m, 0) => format!("{m}m"),
        (0, m, s) => format!("{m}m {s}s"),
        (h, 0, _) => format!("{h}h"),
        (h, m, _) => format!("{h}h {m}m"),
    }
}

/// A booting rental's acquisition attempt: the first is 1. `state` is the Hub's: obligated or
/// ambiguous while its create is answered, booting, or replanning between attempts. Times are
/// the Hub's clock (unix ms).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Attempt {
    pub number: u32,
    pub state: String,
    /// The phase of its boot and what it's at, in the Hub's words: `runtime: machine: rc-autoupdate`. `Machine::boot` says it for people.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_progress_at_ms: Option<i64>,
    pub observed_at_ms: i64,
    /// The attempt this one replaced: its number, why it failed, and when.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaced: Option<Replaced>,
}

/// The attempt a newer one replaced: its number, why it failed, and when it ended.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Replaced {
    pub number: u32,
    pub failure: String,
    pub ended_at_ms: i64,
}

/// A rental as its Hub says it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Rental {
    /// The product asked for, or the card when another client rented it.
    pub sku: String,
    pub accelerator: String,
    pub gpus: u32,
    pub usd_micros_per_hour: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spend_usd_micros: Option<i64>,
    /// `charged`, `unmetered` or `estimate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spend_basis: Option<String>,
    pub rented_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at_ms: Option<i64>,
    pub disk_gb: u32,
    /// The Hub's failure code, for a rental that failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// Why it runs off the requester's continent: nothing nearer fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_note: Option<String>,
    /// Since when the Hub cannot reach it, though its provider reports it running.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unreachable_since_ms: Option<i64>,
    /// The worker image it boots, by digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_worker_image_digest: Option<String>,
    /// `host:port` of its sshd, when it was rented with an SSH key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh: Option<String>,
    /// It was rented with an SSH key: root logs in at `ssh` once it is ready.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ssh_key: bool,
    /// Where it runs and whether its pod mounted the datacenter's NFS drive: a Hub admin's read, or
    /// a renter's who named the provider (dev-only `--provider`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datacenter: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub nfs_drive: bool,
    /// Optional portable encrypted volume identifier attached to this rental (non-secret).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_id: Option<String>,
}

/// A machine's `Status`, as it last sent it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct MachineStatus {
    /// Shared node status fields flattened at the top level of the JSON object.
    #[serde(flatten)]
    pub node: NodeStatus,
    /// An update in progress there: what it waits for, else its state.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub update: String,
    /// When a rental releases itself, or this computer's machine exits, if it stays idle; none
    /// while it works or is kept up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_deadline_ms: Option<i64>,
    #[serde(default)]
    pub gpus: Vec<Gpu>,
    #[serde(default)]
    pub disk_total_bytes: u64,
    #[serde(default)]
    pub disk_free_bytes: u64,
    /// What fills the disk, by kind (`machine::Disk`); 0 from an older machine.
    #[serde(default)]
    pub disk_models_bytes: u64,
    #[serde(default)]
    pub disk_environments_bytes: u64,
    #[serde(default)]
    pub disk_runtime_bytes: u64,
    #[serde(default)]
    pub disk_runs_bytes: u64,
    /// What a download may take there: free past the reserve, with what its store could free (`machine::Disk::room`, cl-1175).
    #[serde(default)]
    pub disk_room_bytes: u64,
    /// What a download leaves free there (`machine::Disk::reserve_bytes`): 50 GB on a person's own computer (cl-1762).
    #[serde(default)]
    pub disk_leaves_bytes: u64,
    /// The most that models may take there, as its person set it (`machine.models_budget`); 0: not set.
    #[serde(default)]
    pub disk_budget_bytes: u64,
    /// The room its usual models need, when it has less (`machine::Disk::short_of`): `cozy doctor` and the Machines panel warn. 0: it
    /// has room.
    #[serde(default)]
    pub disk_needs_bytes: u64,
    /// This controller's queued, preparing or running runs there, as the machine says.
    #[serde(default)]
    pub runs: Vec<LiveRun>,
    #[serde(default)]
    pub models: Vec<Model>,
    #[serde(default)]
    pub environments: Vec<Environment>,
    #[serde(default)]
    pub warm: Vec<WarmItem>,
    /// What it does for this controller's runs besides their own work, each once however many wait on it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub activity: Vec<Operation>,
    /// What it did that took a moment and is over, newest first: a model removed for another (cl-1762).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub finished: Vec<Operation>,
    /// When its GPUs are free of the runs it holds, on this computer's clock to 10 s, as placement's quotes count them
    /// (`api::estimate::busy_ms`, cl-1107); none: none holds or waits for one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub busy_until_ms: Option<i64>,
    /// This controller's predicted requests there (`PUT /v1/upcoming`, `/v1/prepare`), and how ready it is for each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ahead: Vec<Readied>,
    /// The runs other clients sent there, as the machine says them (cl-1193): whose, and how far, never their project's content.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub others: Vec<ClientRun>,
    /// When a keepalive last restarted its idle clock, while the clock counts from it (cl-1193).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept_alive_ms: Option<i64>,
    /// Encrypted projects locked there: what they hold isn't counted anywhere here.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub locked_projects: u32,
    /// Why no work of an encrypted project goes there, and what to do; empty: it may.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub takes_no_encrypted: String,
}

/// A predicted request on a machine (cl-1123): its item's id there (`cozy:upcoming:<key>`, `cozy:prepare:<key>`), its run's state
/// (`succeeded` once its weights are there), and how ready the machine is for it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct Readied {
    pub id: String,
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readiness: Option<crate::machine::Readiness>,
    /// Human-readable label for what is being preloaded (e.g. `Qwen-4`, or a model/package name).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// Single-authority human-readable display label computed once in Calcifer
    /// (consulting built-ins, installed `.wasm` packages, and component roles).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub display_label: String,
    /// Model repository slug being preloaded, when known (e.g. `openuncensored/qwen4-35b-a3b-uncensored`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// True when this item is speculative (`cozy:prepare:*`: never counts as activity against the idle timer).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub speculative: bool,
}

impl MachineStatus {
    /// What makes its runs slow now, one line each: a GPU held back for heat or held to a power limit under its default.
    pub fn slowed(&self) -> Vec<String> {
        self.node
            .heat
            .iter()
            .map(|hot| {
                let replayed = if hot.replayed { " (replayed readings)" } else { "" };
                match hot.power_limit_w {
                    0 => format!(
                        "GPU {} slowed down from heat for {:.0}% of its last run ({} °C, {} of {} MHz){replayed}",
                        hot.gpu,
                        hot.share * 100.0,
                        hot.temperature_max_c,
                        hot.sm_mhz_mean,
                        hot.sm_mhz_limit
                    ),
                    limit => format!(
                        "GPU {} held to {limit} W of its {} W by its host for {:.0}% of its last run ({} of {} MHz){replayed}",
                        hot.gpu,
                        hot.power_default_w,
                        hot.share * 100.0,
                        hot.sm_mhz_mean,
                        hot.sm_mhz_limit
                    ),
                }
            })
            .collect()
    }
}

/// What an operation does. Every kind has its row in the page (`KINDS`, `panels/machines/activity.ts`), which doesn't compile without it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum OperationKind {
    /// A model arrives on a machine.
    Download,
    /// A package is installed on a machine.
    Install,
    /// A model went by itself to make room for another: over at once, so it's in `MachineStatus::finished`, and its `bytes_done` were freed.
    Remove,
    /// A machine cleared old results and caches by itself: over at once, as `Remove`, and only the last one is said.
    Clear,
    /// A run's result comes here from its machine, once the run has ended.
    Result,
    /// Files go to a machine ahead of the run that will read them.
    Send,
    Encrypt,
    Decrypt,
    /// An encrypted project and its copy on another computer are brought in step, or the copy comes here.
    Sync,
    /// A package goes to the Hub.
    Publish,
    /// This computer's Cozy.
    Update,
    /// A file comes into a project, from a link or the Hub.
    Import,
    /// An Edit's film is put together on this computer.
    Edit,
    /// A dataset comes to this computer's store from the Hub.
    DatasetPull,
    /// A dataset's files go to the Hub.
    DatasetPush,
    /// What a newer machine or Cozy does and this one has no word for.
    #[default]
    #[serde(other)]
    Other,
}

impl OperationKind {
    /// A machine's own word for it (`machine::Operation::kind`).
    pub fn of(kind: &str) -> Self {
        match kind {
            "download" => Self::Download,
            "install" => Self::Install,
            "remove" => Self::Remove,
            "clear" => Self::Clear,
            _ => Self::Other,
        }
    }
}

impl std::fmt::Display for OperationKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Download => "download",
            Self::Install => "install",
            Self::Remove => "removal",
            Self::Clear => "clearing",
            Self::Result => "result",
            Self::Send => "upload",
            Self::Encrypt => "encryption",
            Self::Decrypt => "decryption",
            Self::Sync => "sync",
            Self::Publish => "publication",
            Self::Update => "update",
            Self::Import => "import",
            Self::Edit => "edit",
            Self::DatasetPull => "dataset_pull",
            Self::DatasetPush => "dataset_push",
            Self::Other => "operation",
        })
    }
}

/// One thing that takes a while, a disk or a network: what a machine does (`machine::Operation`), with the runs waiting on it, or what
/// Calcifer does itself.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Operation {
    /// The same for as long as it lasts.
    pub id: String,
    pub kind: OperationKind,
    /// The model's repository (or provider source), the package, or what else it's about; empty: this reader may not know.
    pub subject: String,
    /// A download's release and components (none: the whole checkpoint), as its machine says: the download row says them.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub release: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<String>,
    /// Of a model that was removed: which lane of its release went, and comes again if it's wanted back.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub lane: String,
    /// Where it is, in words.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stage: String,
    /// Bytes fetched of those it has to fetch (0: unknown), never what was here already: a download's each object once.
    #[serde(default)]
    pub bytes_done: u64,
    #[serde(default)]
    pub bytes_total: u64,
    /// What of it was here already (shared with another model, or pulled before).
    #[serde(default)]
    pub bytes_here: u64,
    /// Its bytes a second over its last 10 s, once a second of them is seen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_per_s: Option<f64>,
    /// The seconds its bytes still take at that rate, as its machine says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_s: Option<i64>,
    /// How much of it is done, 0 to 1, where that's not said in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share: Option<f64>,
    pub started_at_ms: i64,
    /// When it was over (`MachineStatus::finished`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at_ms: Option<i64>,
    /// When a run last read the model that was removed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_ms: Option<i64>,
    /// It can be stopped (`DELETE /v1/operations/{id}`). One that runs wait on ends with them.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stops: bool,
    /// The runs waiting on it, by number: this computer's own runs, or those of `project`.
    #[serde(default)]
    pub runs: Vec<u64>,
    /// The same runs by name, `KEY-N` (cl-987).
    #[serde(default)]
    pub names: Vec<String>,
    /// The runs waiting on it this reader can't name (another project's, a locked one's, another client's), counted (cl-1205): what
    /// the machine does is its own, which runs wait is their project's.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub unnamed: u32,
    /// The project whose runs wait on it, shown to its own views only; none for this computer's own work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// True when every waiter is speculative (`cozy:prepare:*`: never counts as activity against the idle timer).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub speculative: bool,
    /// Human-readable label for a speculative preload (e.g. `Qwen-4`, or a model/package name).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// Single-authority human-readable display label computed once in Calcifer
    /// (consulting built-ins, installed `.wasm` packages, and component roles).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub display_label: String,
}

/// A run a machine holds for this controller, beside this controller's record of it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct LiveRun {
    /// Its id there; none for a locked project's.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// The machine's word for it: queued, preparing or running.
    pub state: String,
    /// Why it waits there.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub waiting: String,
    /// None when this controller keeps no record of it; a settled one was left behind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<Run>,
    /// A run of a project locked or locking (cl-1130): its state alone, nothing of its project's.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub locked: bool,
    /// Machine GPU indices this run currently holds (empty while queued or on CPU).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<u32>,
}

impl LiveRun {
    /// A locked project's run, in `state` there.
    pub fn locked(state: String) -> Self {
        Self { state, locked: true, ..Self::default() }
    }
}

/// A run another client sent a machine, as the machine says it (cl-1193): what it runs, for which computer, and how far it is. Nothing of
/// its project's: no inputs or outputs, and an encrypted project's names no function, stage or models.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ClientRun {
    /// `<package>/<function>`; empty: an encrypted project's.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub function: String,
    /// Single-authority human-readable display label computed once in Calcifer; empty for encrypted runs.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub display_label: String,
    /// The computer that sent it, as it names itself; empty: unnamed.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub client: String,
    /// It left its queue: it starts or runs.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub running: bool,
    /// When it began executing (unix ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ms: Option<i64>,
    /// The GPUs it holds.
    #[serde(default)]
    pub width: u32,
    /// How far it is: its stage, and its step of `steps` (0: none said).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stage: String,
    #[serde(default)]
    pub step: u64,
    #[serde(default)]
    pub steps: u64,
    /// The models it waits to download, and their bytes still to come.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    #[serde(default)]
    pub bytes_left: u64,
    /// Machine GPU indices this run currently holds (empty while queued or on CPU).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<u32>,
}

/// One of a machine's GPUs: its name, memory, driver and family.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Gpu {
    pub index: u32,
    pub name: String,
    pub memory_bytes: u64,
    #[serde(default)]
    pub driver: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_class: Option<String>,
    /// The most of `memory_bytes` the machine uses; 0: all of it.
    #[serde(default, skip_serializing_if = "unlimited")]
    pub memory_limit_bytes: u64,
    /// It draws a screen now: a render on it makes the screen lag.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub display: bool,
    /// Why nothing is placed on it now (cl-935); empty: in service.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub out_of_service: String,
}

fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

fn is_zero_u64(n: &u64) -> bool {
    *n == 0
}

fn unlimited(bytes: &u64) -> bool {
    *bytes == 0
}

/// A model repository the machine holds.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Model {
    // The supported machine protocol still names this field repository.
    #[serde(rename = "repository")]
    pub model: String,
    pub total_bytes: u64,
    pub unique_bytes: u64,
    #[serde(default)]
    pub checkpoints: Vec<Checkpoint>,
}

/// One checkpoint of a held model: its release, lane, precision and header.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Checkpoint {
    #[serde(default)]
    pub release: String,
    pub lane: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub precision: String,
    pub manifest: String,
    /// `model`, `lora`, or `unknown`; empty from older machines.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    /// Whether every object in the header's closure is cached. None from older machines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complete: Option<bool>,
}

/// `ssh` into a rental, as root, trusting its host key the first time, in a known-hosts file of that rental's own.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Ssh {
    /// The command and its arguments, for what runs it.
    pub args: Vec<String>,
    /// The same as one line to paste.
    pub line: String,
}

/// `GET /v1/machines/{name}/packages`: what a machine holds installed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MachinePackages {
    pub machine: String,
    pub packages: Vec<HeldPackage>,
}

/// One package a machine holds.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct HeldPackage {
    pub machine: String,
    pub package: String,
    pub release: String,
    /// The cozy-runtime in its environment.
    pub runtime: String,
    pub level: String,
    pub hub: String,
    /// `local`, `hub`, another Hub's URL, or a repository's commit (`git+<url>@<commit>`, cl-1127).
    pub source: String,
    /// What its runs are told of the Runtime pair it holds (one of the machine's it did not take,
    /// and why); empty for nothing.
    pub warning: String,
}

/// `GET /v1/machines/{name}/models`: the models a machine holds. Its store's total counts shared content once.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MachineModels {
    pub machine: String,
    pub models: Vec<HeldModel>,
    /// It has reported no Status yet, so nothing is known of what it holds.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub silent: bool,
    /// The repositories in its store, and their bytes.
    #[serde(default)]
    pub repositories: u64,
    #[serde(default)]
    pub bytes: u64,
    /// Everything its store takes on the disk, models or not (cut downloads, objects no model
    /// names any more); 0 from a machine that does not measure it.
    #[serde(default)]
    pub stored_bytes: u64,
}

/// One checkpoint a machine holds, and its repository's bytes there.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct HeldModel {
    pub machine: String,
    pub model: String,
    pub release: String,
    pub lane: String,
    /// Its header's precision lane (`int8`, …).
    pub precision: String,
    pub checkpoint: String,
    /// `model`, `lora`, or `unknown`; empty from older machines.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    /// Whether every object in this checkpoint is cached. None from older machines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complete: Option<bool>,
    pub bytes: u64,
    /// The repository's bytes other held models share.
    pub shared_bytes: u64,
}

/// Where an installation came from, for a client of `hub`: `local` code, the Hub, or another Hub by its URL.
pub fn package_source(installed_from: &str, hub: &str) -> String {
    let other = |origin: &str| crate::config::Origin::parse(origin).is_ok_and(|origin| origin.to_string() != hub);
    match installed_from {
        "" => "local".into(),
        other_hub if other(other_hub) => other_hub.into(),
        _ => "hub".into(),
    }
}

impl Machine {
    /// Missing fields on an older worker or controller fail closed before any source is sent.
    pub fn require_remote_build(&self) -> Result<(), crate::error::Error> {
        if self.kind != MachineKind::Rental
            || self.state != MachineState::Ready
            || self.unreachable.is_some()
            || !self.status.as_ref().is_some_and(|s| {
                s.node.dev && s.node.has_capability(node_cap::REMOTE_BUILD) && s.node.phase == NodePhase::Ready
            })
        {
            return Err(crate::error::Error::new(crate::error::Kind::Validation, "dev_rental_required",
                format!("{} must be your ready development rental with source update support", self.name))
                .remedy(format!("Enable dev mode in the controller and update the worker once with `cozy machine update {} --engine /path/to/compatible/linux/cozy`", self.name)));
        }
        Ok(())
    }

    /// What people see it called: its name, or while its Hub hasn't named its host, its placeholder.
    pub fn called(&self) -> &str {
        self.placeholder.as_deref().unwrap_or(&self.name)
    }

    /// What a command names it by: its name, or while it has none, its rental id (an order its Hub hasn't answered: its handle).
    pub fn handle(&self) -> &str {
        match &self.placeholder {
            Some(_) => self.rental_id.as_deref().unwrap_or(&self.name),
            None => &self.name,
        }
    }

    /// The packages it holds, read by a client of `hub`.
    pub fn packages(&self, hub: &str) -> MachinePackages {
        let held = |env: &Environment| HeldPackage {
            machine: self.name.clone(),
            package: env.package.clone(),
            release: env.release.clone(),
            runtime: env.runtime.clone(),
            level: env.level.clone(),
            hub: env.hub.clone(),
            source: match env.origin.as_str() {
                "" => package_source(&env.hub, hub),
                origin => origin.to_owned(),
            },
            warning: env.warning.clone(),
        };
        MachinePackages { machine: self.name.clone(), packages: self.status.iter().flat_map(|s| &s.environments).map(held).collect() }
    }

    /// The models it holds.
    pub fn models(&self) -> MachineModels {
        let mut held = MachineModels { machine: self.name.clone(), silent: self.status.is_none(), ..Default::default() };
        let Some(status) = &self.status else { return held };
        (held.repositories, held.bytes, held.stored_bytes) = (status.models.len() as u64, status.node.models_bytes, status.disk_models_bytes);
        for model in &status.models {
            let row = |release: &str, lane: &str, precision: &str, checkpoint: &str, role: &str, complete| HeldModel {
                machine: self.name.clone(),
                model: model.model.clone(),
                release: release.into(),
                lane: lane.into(),
                precision: precision.into(),
                checkpoint: checkpoint.into(),
                role: role.into(),
                complete,
                bytes: model.total_bytes,
                shared_bytes: model.total_bytes.saturating_sub(model.unique_bytes),
            };
            if model.checkpoints.is_empty() {
                held.models.push(row("", "", "", "", "unknown", None));
            }
            held.models.extend(model.checkpoints.iter().map(|c| row(&c.release, &c.lane, &c.precision, &c.manifest, &c.role, c.complete)));
        }
        held
    }
}

/// A package environment the machine holds for this controller.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Environment {
    pub installation: String,
    pub package: String,
    #[serde(default)]
    pub release: String,
    #[serde(default)]
    pub hub: String,
    /// The cozy-runtime installed in it: the machine's, or a newer one its package needs.
    #[serde(default)]
    pub runtime: String,
    /// What it holds now: `installed`, `downloaded`, `imported`, `host` or `gpu`.
    #[serde(default)]
    pub level: String,
    /// What its runs are told of the Runtime pair it holds (one of the machine's it did not take,
    /// and why); empty for nothing.
    #[serde(default)]
    pub warning: String,
    /// Local code fetched from a public repository: where, `git+<url>@<commit>[#subdirectory=<folder>]` (cl-1127); empty otherwise.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub origin: String,
}

/// One member of this controller's warm set on the machine.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct WarmItem {
    /// `org/name[@release]`, or an installation id.
    pub source: String,
    #[serde(default)]
    pub entrypoint: String,
    /// The level asked for, and the one it holds now.
    pub level: String,
    #[serde(default)]
    pub holds: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub held_back: String,
}

/// `GET /v1/machines` (`?refresh=true` lists every Hub again first).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MachineList {
    pub machines: Vec<Machine>,
    /// When each Hub last answered a listing.
    #[serde(default)]
    pub hubs: Vec<HubListing>,
    /// Hubs whose last listing failed: their rows are `unverified`.
    #[serde(default)]
    pub unanswered: Vec<HubProblem>,
    /// Hubs this computer holds no login for.
    #[serde(default)]
    pub signed_out: Vec<String>,
    /// The live rentals listed, summed.
    pub rentals: LiveRentals,
}

impl MachineList {
    /// Where a render goes with no machine named (`render_set`).
    pub fn render_set(&self) -> Vec<On> {
        render_set(&self.machines)
    }
}

/// Where a render goes with no machine named, the plan placing each job on whichever ends it first (Paul, 11-05): every rental of the
/// account up or on its way, whichever of its computers ordered it (cl-1224), any other computer's that's up, then this one, the last
/// choice, which starts when used. With none of them, `local`, which says why it can't where it can't. Never a test pod, a rental whose
/// GPU memory is capped (a VRAM-capped matrix pod): it runs only what names it (cl-920), nor a broken, unreachable, ending, or
/// zero-serving-GPU machine. The rentals up come first, then those with free GPUs and the lowest GPU-normalized load, every client's
/// runs counted: what takes the first of the set (local code, which installs where it resolves; a run no machine quoted) takes the
/// idlest relative to its GPU count, never a saturated 1-GPU pod ahead of a half-idle multi-GPU pod (cl-1224).
pub fn render_set(machines: &[Machine]) -> Vec<On> {
    let capped = |machine: &Machine| machine.status.as_ref().is_some_and(|status| status.gpus.iter().any(|gpu| gpu.memory_limit_bytes > 0));
    let zero_serving = |machine: &Machine| {
        machine.status.as_ref().is_some_and(|status| {
            status.node.phase == NodePhase::Ready
                && !status.gpus.is_empty()
                && status.gpus.iter().all(|gpu| !gpu.out_of_service.is_empty())
        })
    };
    let serving_gpus = |machine: &Machine| -> u32 {
        if let Some(status) = &machine.status
            && !status.gpus.is_empty()
        {
            return status.gpus.iter().filter(|gpu| gpu.out_of_service.is_empty()).count() as u32;
        }
        machine.rental.as_ref().map_or(1, |rental| rental.gpus.max(1))
    };
    let load_key = |machine: &&Machine| {
        let gpus = serving_gpus(machine);
        let load = machine.running.saturating_add(machine.queued);
        let saturated = gpus == 0 || load >= gpus;
        let load_per_gpu_milli = u64::from(load).saturating_mul(1000) / u64::from(gpus.max(1));
        let free_gpus = gpus.saturating_sub(load);
        (
            machine.state != MachineState::Ready,
            saturated,
            load_per_gpu_milli,
            std::cmp::Reverse(free_gpus),
            load,
        )
    };
    let healthy = |machine: &&Machine| {
        !capped(machine)
            && !zero_serving(machine)
            && machine.broken.is_none()
            && machine.unreachable.is_none()
            && machine.ending.is_none()
    };
    let mut rented: Vec<&Machine> = machines
        .iter()
        .filter(|machine| {
            machine.kind == MachineKind::Rental
                && matches!(machine.state, MachineState::Ready | MachineState::Booting)
                && healthy(machine)
        })
        .collect();
    rented.sort_by_key(load_key);
    let mut peers: Vec<&Machine> = machines
        .iter()
        .filter(|machine| {
            machine.kind == MachineKind::Peer
                && machine.state == MachineState::Ready
                && healthy(machine)
        })
        .collect();
    peers.sort_by_key(load_key);
    let mut set: Vec<On> = rented.into_iter().chain(peers).map(|machine| On::Machine(machine.name.clone())).collect();
    if set.is_empty() || platform::Os::CURRENT.local_inference() {
        set.push(On::Machine("local".into()));
    }
    set
}

/// Live rentals summed: how many, what they cost an hour now, and what they accrued so far.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct LiveRentals {
    pub count: u32,
    pub usd_micros_per_hour: i64,
    /// Over the rentals whose Hub said what they cost; none when none did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accrued_usd_micros: Option<i64>,
    /// The weakest basis among them: `charged`, `unmetered`, or `estimate` (also when a rental's
    /// Hub said nothing, and the sum is then `accrued_floor`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accrued_basis: Option<String>,
    /// Some rental's Hub said nothing of its cost: the sum is at least this.
    #[serde(default)]
    pub accrued_floor: bool,
}

impl LiveRentals {
    /// Sums `rentals`.
    pub fn of<'a>(rentals: impl IntoIterator<Item = &'a Rental>) -> Self {
        let mut live = Self::default();
        let mut known = 0;
        for r in rentals {
            live.count += 1;
            live.usd_micros_per_hour += r.usd_micros_per_hour;
            if let Some(micros) = r.spend_usd_micros {
                known += 1;
                *live.accrued_usd_micros.get_or_insert(0) += micros;
                let basis = r.spend_basis.clone().unwrap_or_else(|| "estimate".into());
                live.accrued_basis = Some(weakest(live.accrued_basis.as_deref().unwrap_or(""), &basis, "charged"));
            }
        }
        if live.accrued_usd_micros.is_some() && known < live.count {
            live.accrued_floor = true;
            live.accrued_basis = Some("estimate".into());
        }
        live
    }
}

/// The weaker of two cost bases (`settled` is the known one: `charged`, or `provider_billed`): an
/// estimate is weaker than anything known, unmetered than charged.
pub(crate) fn weakest(held: &str, next: &str, settled: &str) -> String {
    let rank = |basis: &str| match basis {
        "" => 0,
        b if b == settled => 1,
        "unmetered" => 2,
        _ => 3,
    };
    if rank(next) > rank(held) { next } else { held }.to_owned()
}

/// When a Hub last answered a machine listing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct HubListing {
    pub hub: String,
    pub listed_at_ms: i64,
}

/// A Hub whose last machine listing failed, and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct HubProblem {
    pub hub: String,
    pub code: String,
    pub message: String,
}

/// `POST /v1/machines` with `Rent`: 202, or 200 when the key had asked already (`replay`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Rented {
    pub machine: Machine,
    /// The Hub's quote the order was placed at.
    pub quote: Quote,
    pub replay: bool,
}

/// The Hub's price for the exact rental asked (`POST /v1/rental-quotes`): one price an hour, the
/// machine with its disk and traffic, and what an hour plus its download is expected to cost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Quote {
    /// What a person is shown and charged.
    pub usd_micros_per_hour: i64,
    pub disk_gb: u32,
    pub expected_hours: f64,
    pub expected_download_gb: u32,
    pub expected_total_usd_micros: i64,
    /// The order's cap, which a renter sends back as it came: the Hub rents nothing dearer.
    pub agreed: Agreed,
    /// What the Hub changed of the ask to quote it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Where the quoted offer is, for an ask that named its provider or a Hub admin's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datacenter: Option<String>,
    /// Whether the quoted offer supports client-sealed portable encrypted volumes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub portable_volume_supported: bool,
    /// Plain-English first-use loss disclosure shown before creating this account's local
    /// encrypted volume key for the first time; absent once acknowledged or already created.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_key_loss_disclosure: Option<String>,
}

/// The most a renter agreed to pay an hour: the order's `max_usd_micros_per_hour` at the Hub.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Agreed {
    pub usd_micros_per_hour: i64,
    /// Explicit user acknowledgement of first-use portable volume key loss disclosure.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub acknowledge_volume_key_loss: bool,
}

/// An hourly price as it's told: `$1.44`, or `$1.441` where the Hub's has a tenth of a cent. Never less than it is: nobody
/// pays more than they were shown.
pub fn usd_an_hour(micros: i64) -> String {
    let mills = micros.saturating_add(999) / 1000;
    let places = if mills % 10 == 0 { 2 } else { 3 };
    format!("${:.places$}", mills as f64 / 1e3)
}

/// `DELETE /v1/machines/{name}[?force=true]`: `changed` is false when it had ended already. While
/// its runs' outputs have not landed it is refused `outputs_exporting`, unless `force`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Ended {
    pub machine: Machine,
    pub changed: bool,
    /// Outputs of its runs that had not landed when `force` ended it, given up: `run 12 big`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub abandoned: Vec<String>,
}

/// `GET /v1/runs/{id}/play?output=<name[/i]>&expires_s=N`: how a browser plays one run output
/// straight from its machine over WebRTC.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Play {
    /// `host:port` the browser dials.
    pub address: String,
    /// SHA-256 hex of the certificate the machine's DTLS presents.
    pub fingerprint: String,
    /// A Cozy-Cap for that run output alone.
    pub token: String,
    /// The hosted player's link, with all of the above in its fragment.
    pub url: String,
    /// How long `token` and `url` work, from now.
    pub expires_s: u64,
}

/// `POST /v1/machines/{name}/keepalive`, once the machine acknowledged it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Keepalive {
    pub acknowledged_at_ms: i64,
    /// None while a job is queued or running there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_deadline_ms: Option<i64>,
}

/// Request body for `POST /v1/machines/{name}/evict`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct EvictMachineRequest {
    /// When true, resumes speculative prewarm on the machine without evicting idle executors.
    #[serde(default)]
    pub resume_prewarm: bool,
}

/// Response to `POST /v1/machines/{name}/evict` (`cozy machine evict <NAME> [--resume]`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MachineEvicted {
    pub machine: String,
    pub evicted_executors: u32,
    pub evicted_daemons: u32,
    pub active_runs: u32,
    pub prewarm_paused: bool,
}

/// One peer admitted in this computer's allowlist (`keys/peers.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AdmittedPeer {
    pub name: String,
    pub tier: PeerTier,
    pub added_at_ms: i64,
    pub public_key: String,
}

/// Answer to `DELETE /v1/machines/local/peers/{name}` (`cozy machine unshare <name>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct UnsharedPeer {
    pub name: String,
    pub removed: bool,
    pub machine: Machine,
}

/// `POST /v1/machines`: rent one (with an `Idempotency-Key`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NewMachine {
    Rent {
        sku: String,
        /// Empty: Calcifer's configured Hub.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        hub: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gpus: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disk_gb: Option<u32>,
        /// The one provider to buy from (`runpod`, `vast`): dev-only `--provider`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider: Option<String>,
        /// The quote the renter agreed to (`POST /v1/rental-quotes`): a dearer one rents nothing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        agreed: Option<Agreed>,
        /// An OpenSSH public key root logs in with (`cozy machine ssh`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ssh_key: Option<String>,
        /// Optional worker image override (e.g. `"strassen-cu132-linux-x86"`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        image: Option<String>,
        /// Optional region name scoping this account's local portable volume key file.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        volume_region: Option<String>,
        /// Explicit user acknowledgement of first-use portable volume key loss disclosure.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        acknowledge_volume_key_loss: bool,
        /// Explicitly approved `(host_id -> sha256_identity_fingerprint)` pins when sealing an
        /// existing volume key to a newly encountered remote host.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        trusted_host_fingerprints: BTreeMap<String, String>,
    },
}

/// `POST /v1/machines/{name}/wake`: wakes a parked rental, directly proving the target host and
/// sealing this account's local portable volume key when required.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct WakeMachineRequest {
    /// Optional region name scoping this account's local portable volume key file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_region: Option<String>,
    /// Explicitly approved `(host_id -> sha256_identity_fingerprint)` pins when authorizing a
    /// new or changed host identity during wake.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub trusted_host_fingerprints: BTreeMap<String, String>,
}

/// `GET /v1/machines/{name}/logs/{log}`: the logs a machine keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum MachineLog {
    /// The engine's own log.
    Engine,
    Tensorfs,
    Memory,
}

/// `GET /v1/machines/{name}/logs/{log}` with `Accept: text/event-stream`: each batch of whole lines
/// as the machine appends it; `after` (also the event's `id:`) resumes the follow after it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LogEvent {
    #[serde(rename = "lines")]
    Lines { after: String, text: String },
}

/// `POST /v1/machines/{name}/update` (with an `Idempotency-Key`): the machine's engine (its `cozy`
/// binary), Strassen runtime, and settings in one update run. Each is a release, or a file on this
/// computer (a dev build). With none named, each moves to its Hub's target.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MachineUpdate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<Component>,
    /// Strassen sidecars: a dev build from this computer (sidecar file or bundle); release tags are no longer published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strassen: Option<Component>,
    /// Development only: the most of each GPU's memory the machine uses, in bytes; 0 lifts it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_memory_limit: Option<u64>,
    /// Shared/Dedicated category, applied after the ordinary drain and restart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<crate::config::MachineMode>,
}

/// One component of a `MachineUpdate`: `{"version": "0.33.1"}`, or a dev build sent first
/// (`PUT /v1/files`): `{"file": {sha256, name, version?}}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum Component {
    Version(String),
    File(DevBuild),
    // Explicit variant so a pre-source-build Calcifer fails closed on receipt.
    Source(DevBuild),
}

/// A dev build by content: a wheel named `<distribution>-<version>-….whl`, or a `cozy` binary and
/// the release it says it is (`cozy --version`), when it says one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DevBuild {
    pub sha256: Digest,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// The answer to `POST /v1/machines/{name}/update`: `202` with its update run, followed like any
/// run; `200` with none when the machine runs its Hub's target already. An update run that
/// completes without the machine running what it asked for fails `update_unapplied`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Updating {
    pub machine: Machine,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<Run>,
    /// What it asks for, in words: `runtime 0.33.1 (prerelease), cozy 0.16.2 (installed)`.
    pub target: String,
}

/// `POST /v1/machines/share`: creates a single-use pairing token for this computer's machine.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ShareMachine {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<PeerTier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_secs: Option<u64>,
}

/// The answer to `POST /v1/machines/share`: a single-use pairing token and its reach addresses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MachineShare {
    pub token: String,
    pub expires_at_ms: i64,
    pub tier: PeerTier,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub addresses: Vec<String>,
}

/// `POST /v1/machines/join`: pairs this computer with another machine using a single-use pairing token.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct JoinMachine {
    pub token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// `GET /v1/rental-skus[?hub=]`: what is for rent now, cheapest first by its fewest GPUs, as the
/// Hub offers it. A product the Hub cannot sell now, for whatever reason, is not listed.
#[derive(Debug, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RentalSkus {
    pub rental_skus: Vec<RentalSku>,
}

/// One product (a GPU card, or the CPU machine) with the widths buyable now.
#[derive(Debug, Default, Deserialize, Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RentalSku {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub accelerator_model: String,
    #[serde(default)]
    pub base_worker_profile: String,
    /// major.minor; empty for the CPU product.
    #[serde(default)]
    pub compute_capability: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_arch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_class: Option<String>,
    #[serde(default)]
    pub vram_gb: i64,
    /// The GPU counts buyable now, ascending.
    #[serde(default, deserialize_with = "null_is_empty")]
    pub widths: Vec<RentalSkuWidth>,
}

/// One GPU count of a product and its one price an hour, the machine with its disk and traffic.
#[derive(Debug, Deserialize, Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RentalSkuWidth {
    #[serde(default)]
    pub accelerator_count: i64,
    #[serde(default)]
    pub price_usd_micros_per_hour: i64,
    #[serde(default)]
    pub container_disk_gb: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vcpu_count: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_gb: Option<i64>,
    #[serde(default)]
    pub expected_price: RentalPriceEstimate,
}

/// What a rental is expected to cost at its prices, for the expected hours plus its download.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct RentalPriceEstimate {
    pub hours: f64,
    pub download_gb: i64,
    pub gpu_usd_micros: i64,
    pub disk_usd_micros: i64,
    pub download_usd_micros: i64,
    pub total_usd_micros: i64,
}

/// A JSON `null` read as the type's empty value.
pub(crate) fn null_is_empty<'de, D: serde::Deserializer<'de>, T: Default + Deserialize<'de>>(
    deserializer: D,
) -> Result<T, D::Error> {
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// `GET /v1/rentals[?since_ms=&hub=]`: every rental of this account at the Hub, ended ones too and
/// rented from any computer, newest first, with what each cost and the sums per UTC day and in
/// all. Not paged: `since_ms` is the window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RentalHistory {
    /// Rentals started at or after this instant; none: every one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since_ms: Option<i64>,
    pub rentals: Vec<RentalRow>,
    /// Newest day first.
    pub days: Vec<RentalSum>,
    pub total: RentalSum,
}

/// One rental in the history: its product, state, times and what it cost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RentalRow {
    pub rental_id: String,
    pub name: String,
    pub sku: String,
    pub gpus: u32,
    /// The Hub's word: `ready`, `released`, `failed`, …
    pub state: String,
    pub started_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at_ms: Option<i64>,
    /// From its order to its end, or to now while it lives.
    pub ran_s: i64,
    /// What it cost its renter, on its basis: `charged`, `unmetered` (priced, not charged) or
    /// `estimate`.
    pub spend_usd_micros: i64,
    pub spend_basis: String,
    /// What its provider billed Tensorhub, on its basis (`provider_billed` or `estimate`): the
    /// Hub tells an operator only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_cost_usd_micros: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_cost_basis: Option<String>,
}

/// Rentals' costs summed, each on its weakest basis.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RentalSum {
    /// A UTC day, `2026-10-30`; none for the whole total.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub day: Option<String>,
    pub rentals: u32,
    pub spend_usd_micros: i64,
    pub spend_basis: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_cost_usd_micros: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_cost_basis: Option<String>,
}

impl RentalSum {
    pub fn add(&mut self, row: &RentalRow) {
        self.rentals += 1;
        self.spend_usd_micros += row.spend_usd_micros;
        self.spend_basis = weakest(&self.spend_basis, &row.spend_basis, "charged");
        if let (Some(micros), Some(basis)) = (row.provider_cost_usd_micros, &row.provider_cost_basis) {
            *self.provider_cost_usd_micros.get_or_insert(0) += micros;
            let held = self.provider_cost_basis.take().unwrap_or_default();
            self.provider_cost_basis = Some(weakest(&held, basis, "provider_billed"));
        }
    }
}

/// `POST /v1/down`: Calcifer stops; machines keep running what they accepted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Down {
    pub stopping: bool,
    /// What Calcifer still owes, which the next Calcifer resumes.
    pub owed: Vec<String>,
}

/// How the page looks (cl-1097): a theme, and that theme's own options by name (Paper's `landscape`: `shown` or `hidden`). `GET` and
/// `PUT /v1/appearance` keep it for every page of this Calcifer; a project's own (`ProjectAppearance`) is over it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Appearance {
    pub theme: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub options: BTreeMap<String, String>,
}

impl Appearance {
    /// Fit to keep: a theme and options named in lower-case letters, digits and `-`, their values short. Refused, it's a client's bug.
    pub fn check(&self) -> Result<(), String> {
        let word = |text: &str| (1..=32).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        if !word(&self.theme) { return Err(format!("{:?} isn't a theme's name", self.theme)); }
        if self.options.len() > 16 { return Err("a theme has at most 16 options".into()); }
        match self.options.iter().find(|(name, value)| !word(name) || value.len() > 64) {
            Some((name, _)) => Err(format!("the option {name:?} isn't one a theme can keep")),
            None => Ok(()),
        }
    }
}

/// Where one effective configuration value came from (`cozy config`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum ConfigSource {
    Default,
    ConfigToml,
    RentalContract,
}

impl ConfigSource {
    pub fn label(self) -> &'static str {
        match self {
            ConfigSource::Default => "default",
            ConfigSource::ConfigToml => "config.toml",
            ConfigSource::RentalContract => "rental contract",
        }
    }
}

/// One configuration key known to this build, with its effective value and source (`cl-1380`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ConfigEntry {
    pub key: String,
    pub value: String,
    pub source: ConfigSource,
    #[serde(default)]
    pub secret: bool,
    #[serde(default)]
    pub dev_only: bool,
    #[serde(default)]
    pub applies_live: bool,
}

/// `PATCH /v1/settings`: set or unset a single key in `~/.cozy/config.toml`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ConfigSetRequest {
    pub key: String,
    /// `Some(raw)` sets the key; `None` removes it from `config.toml` (reverting to default).
    pub value: Option<String>,
}

/// Response from `PATCH /v1/settings`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ConfigSetResponse {
    pub entry: ConfigEntry,
    pub applied_live: bool,
}

/// `GET /v1/settings`: this computer's settings Calcifer holds, in `config.toml`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Settings {
    /// Top-level `dev = true`: unhides dev-only CLI options, config keys, and `calcifer.use_ssh`.
    #[serde(default)]
    pub dev: bool,
    /// Automatically attach the local default SSH public key to every rental; requires `dev = true`.
    #[serde(default)]
    pub use_ssh: bool,
    /// Global prompt enhancement mode (`"qwen4"`, `"official"`, or `"off"`).
    #[serde(default)]
    pub prompt_enhancer: String,
    /// Full list of effective configuration keys known to this build (`cozy config`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entries: Vec<ConfigEntry>,
}

/// `GET /v1/status`: this Calcifer at a glance. It never waits on a Hub.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct CalciferStatus {
    pub version: String,
    /// `linux`, `macos` or `windows`.
    pub os: String,
    /// Whether this computer runs models itself ([`local_usable`]).
    pub local_usable: bool,
    /// Whether this computer holds a device key for its Hub. `GET /v1/account` asks the Hub whether it still counts.
    pub signed_in: bool,
    /// Bytes Calcifer's code has allocated and not freed: what it holds, which its resident memory also counts with what its
    /// allocator keeps of what was freed.
    #[serde(default)]
    pub heap_bytes: u64,
    /// This person's home folder on Calcifer's computer: where the page's New suggests a first project's folder (cl-980).
    #[serde(default)]
    pub home: PathBuf,
    /// The OS account Calcifer runs as (uid, or SID on Windows): the CLI and the page read it before a passphrase or recovery secret
    /// leaves, which goes only to their own account's Calcifer (cl-1066).
    #[serde(default)]
    pub os_user: String,
}

/// The header each request of a `cozy` process carries: its pid, so Calcifer tells its requests from everyone else's (cl-962).
pub const PROCESS_HEADER: &str = "cozy-process";

/// `GET /v1/activity` (cl-962): who uses this Calcifer now, which a `cozy` of another version reads before it would restart it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalciferActivity {
    pub version: String,
    /// Pages with a stream open.
    pub pages: u32,
    /// Runs not yet settled, Calcifer's own among them (`here`).
    pub runs: u32,
    /// Runs not yet settled that a restart would cut off: Calcifer's own (an upload, a publish) and those on this computer.
    pub here: u32,
    /// Requests it is serving now, other than this one: an upload, a submission, a page's write.
    pub requests: u32,
    /// The newest request of anyone but the asking process (`PROCESS_HEADER`): a page, another `cozy`, one that sends no pid.
    pub others_request_ms: Option<i64>,
    pub now_ms: i64,
}

// Credentials are never printed.
impl fmt::Debug for Play {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Play").field("address", &self.address).field("expires_s", &self.expires_s).finish_non_exhaustive()
    }
}

impl fmt::Debug for Holder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Holder")
            .field("address", &self.address)
            .field("pid", &self.pid)
            .field("version", &self.version)
            .field("started_at_ms", &self.started_at_ms)
            .finish_non_exhaustive()
    }
}

/// The file in Calcifer's directory (`~/.cozy/calcifer`) that says, as an `error::Envelope`, why
/// the last start failed; a successful start deletes it.
pub const REFUSED: &str = "refused.json";

/// What a serving Calcifer publishes beside its lock (`calcifer.lock.holder`, 0600, one JSON
/// line): where its API listens and the bearer it wants, fresh at every start. Absent while the
/// lock is held: Calcifer is still opening its store.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Holder {
    pub address: SocketAddr,
    pub token: String,
    pub pid: u32,
    pub version: String,
    pub started_at_ms: i64,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Call => "call",
            Kind::Warm => "warm",
            Kind::Update => "update",
            Kind::Remove => "remove",
            Kind::Here => "here",
        }
    }

    /// The kind [`Self::as_str`] spells as `text`; none for any other.
    pub fn parse(text: &str) -> Option<Self> {
        [Kind::Call, Kind::Warm, Kind::Update, Kind::Remove, Kind::Here]
            .into_iter()
            .find(|kind| kind.as_str() == text)
    }
}

/// Refuses `machine` when it is this computer's (`local`) on an OS whose local inference is off
/// ([`platform::Os::local_inference`]): every verb that would use it, and Calcifer, refuse alike.
pub fn local_usable(machine: &str) -> Result<(), crate::error::Error> {
    let os = platform::Os::CURRENT;
    if !machine.eq_ignore_ascii_case("local") || os.local_inference() {
        return Ok(());
    }
    let message = format!("This computer can't run models on {os} yet.");
    Err(crate::error::Error::new(crate::error::Kind::Unavailable, "local_unavailable", message)
        .remedy("Rent a Linux GPU, or run it on a machine you already have.")
        .next("cozy run … --on new:<card>")
        .next("cozy machine rent"))
}

/// `--on`'s grammar: one place, or several machines by name, `a,b`, each refused as `local_usable` refuses it.
pub fn on_set(text: &str) -> Result<Vec<On>, crate::error::Error> {
    let mut set: Vec<On> = vec![];
    for on in text.split(',').map(str::trim).filter(|word| !word.is_empty()).map(|word| On::from(word.to_owned())) {
        local_usable(&on.to_string())?;
        if !set.contains(&on) {
            set.push(on);
        }
    }
    machine_set(&set)?;
    Ok(set)
}

/// A new rental names its card, and several places are machines: `any` and `new:<sku>` stand alone.
pub fn machine_set(set: &[On]) -> Result<(), crate::error::Error> {
    if set.iter().any(|on| matches!(on, On::New(sku) if sku.is_empty())) {
        return Err(crate::error::Error::new(crate::error::Kind::Usage, "rental_card_unnamed", "Name the card to rent: `--on new:<card>`, for example `--on new:rtx-4090`.")
            .remedy("`cozy machine rent` lists the cards and their prices.")
            .next("cozy machine rent"));
    }
    if set.len() < 2 || set.iter().all(|on| matches!(on, On::Machine(_))) {
        return Ok(());
    }
    let said = format!("`{}` mixes machine names with `any` or a new rental. List machines by name, or use `any` or `new:<card>` on its own.", set.iter().map(On::to_string).collect::<Vec<_>>().join(","));
    Err(crate::error::Error::new(crate::error::Kind::Usage, "on_set", said).next("cozy machine ls"))
}

impl On {
    /// This computer's machine.
    pub fn is_local(&self) -> bool {
        matches!(self, On::Machine(name) if name == "local")
    }
}

impl From<String> for On {
    fn from(text: String) -> Self {
        // Machine names and products are never case-sensitive.
        let text = text.trim().to_ascii_lowercase();
        match text.as_str() {
            "any" => On::Any,
            "new" => On::New(String::new()),
            _ => match text.strip_prefix("new:") {
                Some(sku) => On::New(sku.trim().to_owned()),
                None => On::Machine(text),
            },
        }
    }
}

impl From<On> for String {
    fn from(on: On) -> Self {
        on.to_string()
    }
}

impl fmt::Display for On {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            On::Machine(name) => f.write_str(name),
            On::Any => f.write_str("any"),
            On::New(sku) if sku.is_empty() => f.write_str("new"),
            On::New(sku) => write!(f, "new:{sku}"),
        }
    }
}

/// `gpus`: 1 or more. Where a run uses the CPU is its function's and its machine's to say.
pub fn gpu_count(text: &str) -> Result<u32, String> {
    match text.parse::<u32>() {
        Ok(0) => Err(
            "a function that needs no GPU runs on the CPU by itself, as does every run on a \
             machine without one: `--on new:cpu` rents a machine with none"
                .into(),
        ),
        Ok(n) => Ok(n),
        Err(_) => Err(format!("{text:?} isn't a number of GPUs")),
    }
}

/// `attention_kernel`, in the grammar the Runtime reads (`KERNEL` or `[SLOT/]COMPONENT=KERNEL`, no
/// whitespace); the Runtime judges the names.
pub fn attention_pin(pin: &str) -> Result<String, String> {
    let formed = match pin.split_once('=') {
        None => !pin.is_empty(),
        Some((scope, kernel)) => !scope.is_empty() && !kernel.is_empty() && !kernel.contains('='),
    };
    match formed && !pin.contains(char::is_whitespace) {
        true => Ok(pin.to_owned()),
        false => Err("use KERNEL or [SLOT/]COMPONENT=KERNEL, with no whitespace".into()),
    }
}

/// A file fidelity's form; which file it names is checked as the run binds.
pub fn fidelity(term: &str) -> Result<String, String> {
    match term.rsplit_once('=') {
        Some((asset, "auto" | "low" | "medium" | "high")) if !asset.is_empty() => Ok(term.into()),
        _ => Err("use LABEL-OR-INDEX=auto|low|medium|high".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_machine_rent_image_serde_is_wire_backward_compatible() {
        // Legacy client payload without `image` deserializes cleanly as `image: None`.
        let legacy = serde_json::json!({
            "kind": "rent",
            "sku": "rtx-5090"
        });
        let parsed: NewMachine = serde_json::from_value(legacy).unwrap();
        assert_eq!(
            parsed,
            NewMachine::Rent {
                sku: "rtx-5090".into(),
                hub: String::new(),
                gpus: None,
                disk_gb: None,
                provider: None,
                agreed: None,
                ssh_key: None,
                image: None,
                volume_region: None,
                acknowledge_volume_key_loss: false,
                trusted_host_fingerprints: BTreeMap::new(),
            }
        );
        // When `image` is `None`, it is omitted on the wire.
        let wire_none = serde_json::to_value(&parsed).unwrap();
        assert!(wire_none.get("image").is_none());

        // When `image` is `Some`, it serializes and round-trips faithfully.
        let with_image = NewMachine::Rent {
            sku: "rtx-5090".into(),
            hub: String::new(),
            gpus: Some(1),
            disk_gb: None,
            provider: None,
            agreed: None,
            ssh_key: None,
            image: Some("strassen-cu132-linux-x86".into()),
            volume_region: None,
            acknowledge_volume_key_loss: false,
            trusted_host_fingerprints: BTreeMap::new(),
        };
        let wire_some = serde_json::to_value(&with_image).unwrap();
        assert_eq!(wire_some["image"], "strassen-cu132-linux-x86");
        let roundtrip: NewMachine = serde_json::from_value(wire_some).unwrap();
        assert_eq!(roundtrip, with_image);
    }

    #[test]
    fn machine_status_executor_backend_serde_is_wire_backward_compatible() {
        let mut status = MachineStatus::default();
        let wire_empty = serde_json::to_value(&status).unwrap();
        assert!(wire_empty.get("executor_backend").is_none());

        status.node.executor_backend = "strassen".into();
        let wire_strassen = serde_json::to_value(&status).unwrap();
        assert_eq!(wire_strassen["executor_backend"], "strassen");
        let parsed: MachineStatus = serde_json::from_value(wire_strassen).unwrap();
        assert_eq!(parsed.node.executor_backend, "strassen");
    }

    fn test_rental(name: &str, state: &str, gpus: u32, running: u32, queued: u32) -> Machine {
        let mut machine: Machine = serde_json::from_value(serde_json::json!({
            "name": name,
            "kind": "rental",
            "state": state,
            "running": running,
            "queued": queued,
        }))
        .unwrap();
        if state == "ready" {
            let gpu_list: Vec<Gpu> = (0..gpus)
                .map(|index| Gpu {
                    index,
                    name: "NVIDIA H100".into(),
                    memory_bytes: 80 << 30,
                    ..Default::default()
                })
                .collect();
            machine.status = Some(MachineStatus {
                node: NodeStatus { phase: NodePhase::Ready, ..Default::default() },
                gpus: gpu_list,
                ..Default::default()
            });
        } else {
            machine.rental = Some(Rental {
                sku: "h100".into(),
                accelerator: "H100".into(),
                gpus,
                usd_micros_per_hour: 1_000_000,
                spend_usd_micros: None,
                spend_basis: None,
                rented_at_ms: 0,
                ended_at_ms: None,
                disk_gb: 200,
                failure: None,
                placement_note: None,
                unreachable_since_ms: None,
                base_worker_image_digest: None,
                ssh: None,
                ssh_key: false,
                provider: None,
                datacenter: None,
                nfs_drive: false,
                volume_id: None,
            });
        }
        machine
    }

    #[test]
    fn dev_source_refuses_stale_or_unsupported_targets_before_transfer() {
        let mut target = test_rental("dev", "ready", 0, 0, 0);
        assert!(target.require_remote_build().is_err());
        target.status.as_mut().unwrap().node.dev = true;
        // A dev flag on an older engine does not imply source support.
        assert!(target.require_remote_build().is_err());
        target.status.as_mut().unwrap().node.capabilities.push(node_cap::REMOTE_BUILD.into());
        target.require_remote_build().unwrap();
        target.unreachable = Some("disconnected".into());
        assert!(target.require_remote_build().is_err());
        target.unreachable = None;
        target.kind = MachineKind::Peer;
        assert!(target.require_remote_build().is_err());
        target.kind = MachineKind::Rental;
        target.state = MachineState::Ended;
        assert!(target.require_remote_build().is_err());
    }

    #[test]
    fn machine_kind_peer_roundtrips_and_rejects_legacy_added_alias() {
        assert_eq!(
            serde_json::from_str::<MachineKind>(r#""peer""#).unwrap(),
            MachineKind::Peer
        );
        assert_eq!(
            serde_json::from_str::<MachineKind>(r#""added""#).unwrap(),
            MachineKind::Unknown
        );
        assert_eq!(
            serde_json::to_string(&MachineKind::Peer).unwrap(),
            r#""peer""#
        );

        let peer_machine: Machine = serde_json::from_value(serde_json::json!({
            "name": "desktop-5090",
            "kind": "peer",
            "state": "ready",
            "address": "192.168.1.50:8443",
            "addresses": ["192.168.1.50:8443", "100.64.12.34:8443"],
            "tier": "vault_peer"
        }))
        .unwrap();
        assert_eq!(peer_machine.kind, MachineKind::Peer);
        assert_eq!(peer_machine.tier, Some(PeerTier::VaultPeer));
        assert_eq!(
            peer_machine.addresses,
            vec!["192.168.1.50:8443", "100.64.12.34:8443"]
        );

        let wire = serde_json::to_value(&peer_machine).unwrap();
        assert_eq!(wire["kind"], "peer");
        assert_eq!(wire["tier"], "vault_peer");
        assert_eq!(
            wire["addresses"],
            serde_json::json!(["192.168.1.50:8443", "100.64.12.34:8443"])
        );
    }

    #[test]
    fn render_set_normalizes_load_by_gpu_count() {
        // Alphabetically first 1-GPU pod is saturated (1/1), while 2-GPU and 8-GPU pods have free GPUs.
        let alpha_1 = test_rental("alpha", "ready", 1, 1, 0);
        let zodd_2 = test_rental("zodd", "ready", 2, 1, 0);
        let omega_8 = test_rental("omega", "ready", 8, 1, 0);
        let set = render_set(&[alpha_1, zodd_2, omega_8]);
        let remotes: Vec<&str> = set
            .iter()
            .filter_map(|on| match on {
                On::Machine(name) if name != "local" => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(remotes, vec!["omega", "zodd", "alpha"]);
    }

    #[test]
    fn render_set_prefers_more_free_gpus_on_idle_tie_and_filters_unhealthy_rentals() {
        let idle_1 = test_rental("gremmy", "ready", 1, 0, 0);
        let idle_2 = test_rental("zodd", "ready", 2, 0, 0);
        let mut broken = test_rental("broken-pod", "ready", 2, 0, 0);
        broken.broken = Some(crate::machine::Broken {
            code: "stuck_in_driver".into(),
            message: "stuck".into(),
        });
        let mut unreachable = test_rental("unreachable-pod", "ready", 2, 0, 0);
        unreachable.unreachable = Some("timed out".into());
        let mut ending = test_rental("ending-pod", "ready", 2, 0, 0);
        ending.ending = Some("draining".into());
        let mut zero_serving = test_rental("lost-gpu-pod", "ready", 1, 0, 0);
        zero_serving.status.as_mut().unwrap().gpus[0].out_of_service = "faulted".into();
        let booting = test_rental("booting-pod", "booting", 4, 0, 0);

        let set = render_set(&[
            idle_1,
            idle_2,
            broken,
            unreachable,
            ending,
            zero_serving,
            booting,
        ]);
        let remotes: Vec<&str> = set
            .iter()
            .filter_map(|on| match on {
                On::Machine(name) if name != "local" => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(remotes, vec!["zodd", "gremmy", "booting-pod"]);
    }

    #[test]
    fn live_and_client_run_gpus_backwards_compatible() {
        let legacy_live: LiveRun = serde_json::from_value(serde_json::json!({
            "id": "run-1",
            "state": "running"
        }))
        .unwrap();
        assert!(legacy_live.gpus.is_empty());
        assert!(serde_json::to_value(&legacy_live).unwrap().get("gpus").is_none());

        let active_live = LiveRun {
            id: "run-2".into(),
            state: "running".into(),
            gpus: vec![0, 1],
            ..Default::default()
        };
        let wire = serde_json::to_value(&active_live).unwrap();
        assert_eq!(wire["gpus"], serde_json::json!([0, 1]));
        assert_eq!(serde_json::from_value::<LiveRun>(wire).unwrap().gpus, vec![0, 1]);

        let legacy_client: ClientRun = serde_json::from_value(serde_json::json!({
            "running": true,
            "width": 1
        }))
        .unwrap();
        assert!(legacy_client.gpus.is_empty());
        assert!(serde_json::to_value(&legacy_client).unwrap().get("gpus").is_none());

        let active_client = ClientRun {
            running: true,
            width: 1,
            gpus: vec![1],
            ..Default::default()
        };
        let wire = serde_json::to_value(&active_client).unwrap();
        assert_eq!(wire["gpus"], serde_json::json!([1]));
        assert_eq!(serde_json::from_value::<ClientRun>(wire).unwrap().gpus, vec![1]);
    }

    #[test]
    fn run_gpu_width_roundtrips_is_backwards_compatible_and_stripped_for_outsider() {
        let mut run: Run = serde_json::from_value(serde_json::json!({
            "id": "run-legacy", "number": 1, "kind": "call", "target": "ltx-2.5/generate",
            "hub": "https://tensorhub.com", "machine": "pod-2gpu", "status": "in_progress", "created_at_ms": 100
        })).unwrap();
        assert_eq!(run.gpu_width, None);
        assert!(serde_json::to_value(&run).unwrap().get("gpu_width").is_none());
        for width in [1u32, 2u32] {
            run.gpu_width = Some(width);
            let wire = serde_json::to_value(&run).unwrap();
            assert_eq!(wire["gpu_width"], serde_json::json!(width));
            assert_eq!(serde_json::from_value::<Run>(wire).unwrap().gpu_width, Some(width));
            assert_eq!(run.outsider().gpu_width, None);
        }
    }
}
