//! Calcifer's project API (xs-151, cl-758): the projects this computer knows, a project folder
//! opened by its path, its assets as they stand and their versions (a video's are takes), the runs
//! that make them, what happens as they go, and its files and cuts. The CLI's asset verbs
//! are one client of it.
use std::{collections::BTreeMap, path::{Path, PathBuf}};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{calcifer::On, error::{Error, Kind}};

/// The canvas view, saved inside its project's database.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ProjectView {
    #[serde(default)]
    pub viewport: Option<ProjectViewport>,
    #[serde(default)]
    pub selection: Vec<String>,
    /// The takes that cards show in place of the one that stands, as a person looked at them last, by id.
    #[serde(default)]
    pub viewed: Vec<String>,
    /// The chat with the assistant is shut in this project. A new project says that it's open; none, one from before there was a chat: it's shut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_shut: Option<bool>,
    /// The assistant's takes that a person stopped and then asked for after all: each with the take they got.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub retaken: BTreeMap<String, String>,
}

/// Supplied view fields replace the corresponding saved fields.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ProjectViewPatch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viewport: Option<ProjectViewport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viewed: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_shut: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retaken: Option<BTreeMap<String, String>>,
}

/// A canvas position and zoom level.
#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ProjectViewport {
    pub x: f64,
    pub y: f64,
    pub zoom: f64,
}

/// `POST /v1/projects`: a new project at `path` (absolute, on Calcifer's computer), named for its folder, with the starter film
/// when `starter`. `cozy new` and the page's New both make one so (cl-980). A project is its id, kept in its `project.db`: the
/// folder is only where it lives. An existing one is named in a route (`NAMED_BY`) and needs no call here.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Open {
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub starter: bool,
    /// Explicitly create ordinary local storage instead of the default encrypted project.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unencrypted: bool,
    /// New encrypted projects require a user-supplied passphrase. Never cache this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passphrase: Option<String>,
}

/// The project `POST /v1/projects` made: its id, folder and name.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Opened {
    pub id: String,
    /// Its stable, nine-character public URL code.
    #[serde(default)]
    pub code: String,
    /// What its runs are named by: `KEY-N` (cl-987).
    #[serde(default)]
    pub key: String,
    /// Where it lives on Calcifer's computer.
    pub path: PathBuf,
    /// Its name, unique among the projects Calcifer knows: what `-p` takes.
    pub name: String,
    /// Commands to run next.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
    /// What opening it did to it, said once.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub said: Vec<String>,
    /// Disclosed once for a new encrypted project; never persist this response in a request cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_secret: Option<String>,
}

/// How a client names a project: its id, public code or name, or its folder on Calcifer's computer by its absolute path (cl-819). The
/// CLI project commands resolve their current directory and send its absolute path.
pub const NAMED_BY: &str = "a project's name, id or public code, or its folder on Calcifer's computer by its absolute path";

/// Keys no project takes: `RUN`, as a run's id starts `run-`.
pub const RESERVED_KEYS: &[&str] = &["RUN"];

/// A project key as written, in any case (cl-987, as Jira's): A–Z and 0–9, a letter first, 2 to 10 long. Upper case.
pub fn key(text: &str) -> Option<String> {
    let key = text.trim().to_ascii_uppercase();
    let spelled = key.bytes().all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit());
    ((2..=10).contains(&key.len()) && spelled && key.starts_with(|c: char| c.is_ascii_uppercase())).then_some(key)
}

/// What names run `number` of the project keyed `key` (cl-987, cl-1075): `KEY-N`, N its number there, counted from 1.
pub fn run_label(key: &str, number: u64) -> String {
    format!("{key}-{number}")
}

/// A run's name, `KEY-N` in any case: its project's key and its number there.
pub fn run_name(text: &str) -> Option<(String, u64)> {
    let (key, number) = text.trim().rsplit_once('-')?;
    if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) { return None; }
    Some((self::key(key)?, number.parse().ok().filter(|number| *number > 0)?))
}

/// `GET|PUT /v1/projects/{id}/key` (cl-987): the key its runs are named by, `KEY-N`, and the keys it had here, which name them still.
/// `PUT`'s body is one with only `key`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ProjectKey"))]
pub struct Key {
    pub key: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub former: Vec<String>,
}

/// A run asked in no project (cl-1028): every run is kept in its project.
pub fn unnamed() -> Error {
    Error::new(Kind::Usage, "not_in_a_project", "Run this from inside a project folder, or create a project first.").next("cozy new <directory>")
}

/// A fresh encrypted project needs an empty destination.
pub fn folder_not_empty(dir: &Path) -> Error {
    Error::new(Kind::Conflict, "project_not_empty", format!("{} isn't empty. An encrypted project needs an empty folder.", dir.display()))
        .next("cozy new <new-directory>")
        .next("cozy new --unencrypted <directory>")
}

/// Where a card sits on a project's canvas: one row of its canvas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Card {
    pub x: f64,
    pub y: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w: Option<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub collapsed: bool,
}

/// Stable public identifier for an explicit render action. It is also the
/// project's existing write key, so acknowledging a request and committing
/// its intended work are one transaction.
pub fn render_action_key(name: &str) -> Option<String> {
    let valid = !name.is_empty()
        && name.len() <= 96
        && name.as_bytes()[0].is_ascii_alphanumeric()
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    valid.then(|| format!("render:{name}"))
}

/// `POST /v1/projects/{id}/runs`: what the ask found. `GET /v1/events` tells its board's changes from here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Asked {
    pub id: String,
    /// This render, which the `ended` that names it ends. None when it joined one going and added nothing: that one's end is its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ask: Option<String>,
    pub path: PathBuf,
    /// A render was going already: this ask joined it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub joined: bool,
    /// What it added to the walk; 0 with `joined` is no new work.
    #[serde(default)]
    pub added: u32,
    /// The takes that answer it, by id: those it added, and those going already that it joined (`Runs::join`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub takes: Vec<String>,
    /// What it added, each with what is ahead of it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued: Vec<QueuedNow>,
    /// What the ask found of what it names, each line once: what it skips and why, a flag it ignores.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub said: Vec<Said>,
    /// Commands to run next.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
    /// The render as this ask left it: `board.updated` and `job.updated` on `GET /v1/events` say each change from here.
    pub board: Board,
}

/// `POST /v1/projects/{id}/runs/{run}/retry` (cl-1085): a box's take rendered again, answered as its render is, or another run asked again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Retried {
    Render(Box<Asked>),
    Run(Box<crate::calcifer::Submitted>),
}

/// Which function a box's words ask its model for (`workflow::Runs`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct BoxRuns {
    /// `minimax-h3/edit`. Empty where its words can't be made.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tool: String,
    /// What decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<crate::workflow::By>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyword: Option<String>,
    /// The mention the keyword is for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<String>,
    /// Why a render of its words is refused, and what helps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
}

/// One thing an ask queued, and the names ahead of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct QueuedNow {
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ahead: Vec<String>,
}

/// One thing a project has to do: running, with its run's number once it has one, else queued.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Queued {
    pub name: String,
    #[serde(default)]
    pub running: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
    /// None of its machines has room on its disk for its models (cl-1175): it waits, nothing of it downloaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_room: Option<NoRoom>,
    /// None of its machines can run it for another reason: it waits, nothing of it sent or downloaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_machine: Option<NoMachine>,
    /// It waits for a person's word before it downloads anything to their computer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asks: Option<Asks>,
    /// It waits for rewrites: its own prompt's, or those of others it goes with.
    #[serde(default)]
    pub rewriting: bool,
    /// What it downloads before it begins, and from where: `Source from desk`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fetching: Option<String>,
}

/// A render waiting for a machine that can run it: its machines have no GPU, and nothing measured says its function runs without one
/// (cl-1279), too few GPUs, or too little memory for an encrypted project's files (cl-1585).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct NoMachine {
    /// What they lack: `a GPU`.
    pub needs: String,
    /// Why, once: `This computer has no GPU, and this needs one: render it on a new rental.`
    pub line: String,
}

/// A render waiting because none of its machines has room on its disk for its models (cl-1175). It goes on by itself once there's room,
/// or another machine that can run it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct NoRoom {
    /// What it lacks and what can be done, once: `This needs 37 GB of models, and this computer has room for 12 GB. 62 GB is free, and Cozy
    /// leaves 50 GB free. Free 25 GB more and it renders here, or render it on a new rental.`
    pub line: String,
    /// Its first sentence alone, what it lacks.
    pub why: String,
    /// Its second, why there's no more room.
    pub detail: String,
    /// Then what can be done, but for the models to remove.
    pub ways: String,
    /// What the disk of the machine it would go to lacks for them, after all its store could free, as the line says it: `25 GB`. Empty: only
    /// other downloads are taking the space.
    pub short: String,
    /// The machine whose disk it is.
    pub machine: String,
    /// The models a person can remove from it for this one (`POST /v1/machines/{name}/models/remove`), least recently used first: none it
    /// reads itself, and none that's only there (cl-1762). Empty on a disk too small for it even when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<Removable>,
    /// The model that rewrites its prompt, where the render can go sooner without it
    /// (`POST /v1/projects/{id}/assets/{name}/as-written`): it's this that has no room, or all that's left to remove.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter: Option<String>,
    /// It's what the models may take that has no room for it, not the disk: the budget that would.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    /// The machine that was rented for it and never came up, until it's sent again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missed: Option<MissedRental>,
}

/// A render waiting on a person's own computer for their word on what it downloads there first (cl-1762): once, on how much Cozy's models
/// may take of it; after that only where they allowed less than Cozy needs to run well. A rental never waits for it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Asks {
    /// `Cozy keeps its models on this computer, up to 100 GB.` Or `This downloads 19 GB first (FLUX.3 Klein).`
    pub line: String,
    /// What is free, what the models take, and what this render downloads.
    pub detail: String,
    /// What it downloads: `19 GB`.
    pub size: String,
    /// That in bytes, and of which models: what a yes to it says again (`Downloads`).
    pub bytes: u64,
    pub models: Vec<String>,
    /// What this computer's disk lacks for it, whatever they agree to: there is nothing to agree to then. 0: it has the room.
    #[serde(default)]
    pub short_bytes: u64,
    /// The budget to agree to, or to change. None: there's one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    /// `NoRoom::missed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missed: Option<MissedRental>,
}

/// What Cozy's models may take in all on a person's own computer (`machine.models_budget`), as it's offered to them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Budget {
    pub offered_bytes: u64,
    /// The disk allows no more.
    pub most_bytes: u64,
    /// With less than this Cozy asks before each download.
    pub enough_bytes: u64,
}

/// What a run or render that nobody can be asked about ends with, where it would download something large before there's a budget.
pub const NO_BUDGET: &str = "models_budget_unset";

/// `POST /v1/projects/{id}/assets/{name}/downloads`: its renders that wait (`Asks`, `NoRoom::budget`) may download what they need.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct Downloads {
    /// What the person was shown as they agreed (`Asks`): if more or something else is asked for by now, nothing is agreed to. 0: nothing was
    /// asked, and they only allow Cozy's models more.
    pub bytes: u64,
    pub models: Vec<String>,
    /// Cozy's models may take this much of the computer from now on. None: as before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_bytes: Option<u64>,
}

/// A rental that ended before it ever came up, though nobody ended it (cl-1799).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MissedRental {
    /// `The new RTX A4000 didn't come up and cost nothing: no rtx-a4000 x1 is on sale from any provider.`
    pub line: String,
    /// The card it was ordered with, and how many: what another try orders. None: not known, or as many as its order's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sku: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
}

/// A model a person can remove to make room: what goes with it, and when a run last read it (Unix ms; 0: not known).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Removable {
    #[serde(rename = "repository")]
    pub model: String,
    /// Its name for people: `FLUX.3 Klein`.
    pub label: String,
    pub bytes: u64,
    /// `bytes` as the line says bytes: `24 GB`.
    pub size: String,
    pub used_ms: i64,
}

/// `POST /v1/projects/{id}/cancel`: these assets' queued work dropped and their runs canceled, or `all`; and these takes, by id.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cancel {
    #[serde(default)]
    pub names: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub takes: Vec<String>,
}

/// A take of an asset that hasn't landed, by its id, from the render that asked it to its version (`VersionPrefix::id`): queued
/// until its turn, then sent, with its run once that has a number (cl-945). One that fails is gone: its failure is its asset's, said
/// once as it happens (cl-1070).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct TakeNow {
    pub id: String,
    /// The number it lands with. None: this computer makes it, and numbers it as it lands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub number: Option<u32>,
    /// When this take was asked, in epoch milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub queued: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
    /// A chat's: the question it answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asked: Option<Question>,
    /// A chat's: the id of the answer it goes on from. None: it opens a conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// A Character's: the destination Look id (`"default"` or a named Look's id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_look: Option<String>,
    /// What makes it in place of its box's own tool and fields (`Runs::with`): asked again by it, if its cancel is undone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<With>,
    /// The draft it's made of (`Runs::draft`), which stays while it's on its way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<String>,
    /// Queued, and none of the machines it may go to can run it, or what it waits for: why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    /// A chat's: it waits for a summary of older messages, as the conversation no longer fits its model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summing: Option<SumNow>,
    /// A chat's: the summary it goes on from in place of older messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<SummaryNow>,
    /// An upscale's: the id of its take.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upscale_of: Option<String>,
}

/// A summary of a chat's older messages under way (cl-1543).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SumNow {
    /// The answer it's made after, by its id, ahead of the next question. Empty: the question that says it asked for it. A cancel of that
    /// take stops it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub answer: String,
    /// The run that writes it, whose words come as any run's do.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
}

/// What a chat's model reads in place of older messages, in its own words.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SummaryNow {
    pub text: String,
    /// The files in those messages it doesn't see any more.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unseen: Vec<Unseen>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Unseen {
    /// What it was called where it was mentioned.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub kind: String,
    pub sha256: String,
}

/// What a person was looking at as they wrote to the assistant, all of it by id.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct LookedAt {
    /// The box in sight. None: the canvas, or one of a kind of its own.
    #[serde(rename = "box", default, skip_serializing_if = "Option::is_none")]
    pub box_id: Option<String>,
    /// A take of it, or a draft.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub take: Option<String>,
    /// From 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment: Option<u32>,
    /// Boxes chosen on the canvas.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected: Vec<String>,
}

/// `POST /v1/projects/{id}/assistant`: a message to the project's assistant, answered with all that wait in line (`MessageNow`). It goes on from
/// the end of the one conversation there is, once what's before it is done.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AssistantSay {
    /// The id its asker makes for the take that will answer it (`Runs::takes`).
    pub take: String,
    pub text: String,
    /// What of it was pasted, as `Runs::pasted`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pasted: Vec<(u32, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<LookedAt>,
    /// The machines that may answer it, as `Runs::on`. It rents none.
    #[serde(default)]
    pub on: Vec<On>,
}

/// `GET /v1/projects/{id}/assistant`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AssistantNow {
    /// Its box, once somebody has written to it: the row marked `assistant`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub tool: String,
    /// What a person calls it: `Qwen4`.
    pub title: String,
    /// Why it can't answer now, and what helps. A message sent all the same waits in line until it can.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cannot: Option<Error>,
}

/// A box that a chat's call made or changed, or rendered.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Made {
    /// Its id, which a rename leaves.
    #[serde(rename = "box")]
    pub box_id: String,
    /// What it was called then.
    pub name: String,
    /// The takes it started, by id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub takes: Vec<String>,
}

/// A chat's question: its words as its box said them, and the files it mentions, by hash, in order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Question {
    pub text: String,
    /// Its text is longer than a read of the project says: this is how it begins, and its version's `fields` hold all of it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cut: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    /// What of its text was pasted (`Runs::pasted`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pasted: Vec<(u32, u32)>,
    /// What the calls of the answer it goes on from returned.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub returned: Vec<Returned>,
    /// What its person was looking at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<LookedAt>,
}

/// A function a chat's answer calls, its `arguments` as JSON. Calcifer does Cozy's own; who asked does any other, and says what it returned.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Called {
    pub id: String,
    pub name: String,
    pub arguments: String,
    /// One of Cozy's functions (cl-1486).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub own: bool,
    /// What it did, in a few words, once it has: `Changed shot_2`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub did: String,
    /// It did nothing: `did` says so.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub failed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub made: Vec<Made>,
}

/// `GET /v1/projects/{id}/functions`: one of Cozy's functions, as a model is told of it (cl-1486). The model of every chat box
/// can call it, and `POST /v1/projects/{id}/functions/{name}` calls it from anywhere else.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Function {
    pub name: String,
    pub description: String,
    /// The JSON schema of its arguments.
    #[cfg_attr(feature = "ts", ts(type = "JsonValue"))]
    pub parameters: Value,
    /// Called by a chat, it waits for its person's yes. A client's call is its own to make.
    pub asks: bool,
}

/// `POST /v1/projects/{id}/functions/{name}`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FunctionCall {
    /// As its `parameters` say, or a model's own text of that.
    #[serde(default)]
    pub arguments: Value,
    /// The project's revision as last read here: an edit merges with what changed since, or is refused, as an apply's is. None: it's made
    /// on the box as it stands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rev: Option<String>,
}

/// What it did. A call that did nothing is refused, in the words a chat's model reads.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FunctionDid {
    /// As a model reads it.
    pub output: String,
    /// The same in a few words, for a person.
    pub said: String,
    /// The file it shows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<FunctionFile>,
    /// The revision it read, or left the project at: what the next edit of that box says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rev: Option<String>,
    /// The render it started, as `POST /v1/projects/{id}/render-actions` answers one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub renders: Option<Asked>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FunctionFile {
    /// The box that made it.
    pub name: String,
    pub kind: String,
    /// `files/<sha256>.<ext>`: `GET /v1/projects/{id}/{path}`.
    pub path: String,
}

/// A chat whose answer called functions (cl-1486): the answer whose calls Calcifer is doing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct WorkNow {
    /// The answer's id (`VersionPrefix::id`).
    pub answer: String,
    /// What one of them asks a person first, until they say (`WorkSay`). It holds nothing up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asks: Option<WorkAsks>,
    /// Its answer is over, and takes of its own renders are on their way: it goes on as they are.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub renders: bool,
}

/// What a call of a chat's would do once its person agrees (`Function::asks`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct WorkAsks {
    /// The call that asks (`Called::id`).
    pub call: String,
    /// After `It wants to`: `render shot_1 (2 takes) and shot_2`.
    pub what: String,
    /// Of a render, as Render of those boxes would make it: each box it makes new takes of, and how many.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub takes: BTreeMap<String, u32>,
}

/// `POST /v1/projects/{id}/assets/{name}/work`: what a person says to chat `name` as its calls are done, answered with what it's doing
/// then (`Asset::work`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "say", rename_all = "snake_case")]
pub enum WorkSay {
    /// Yes to what it asks, as they were shown it; a render, on these machines, at this price, as `Runs` says them. What would come to
    /// something else by now is asked again. `answer` is the one whose call asks (`WorkNow::answer`), as a box may hold several conversations.
    Agree {
        answer: String,
        asked: WorkAsks,
        #[serde(default)]
        on: Vec<On>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gpus: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        agreed: Option<crate::calcifer::Agreed>,
    },
    /// No to it.
    Refuse { answer: String, call: String },
    /// It goes on from answer `answer`, where it had stopped (`VersionPrefix::ended`).
    GoOn {
        answer: String,
        #[serde(default)]
        on: Vec<On>,
    },
}

/// A message in line in a chat (cl-1743): it's asked by itself once the answer before it is done.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MessageNow {
    /// The take that will answer it. A cancel of that take takes it back.
    pub take: String,
    pub text: String,
    /// What of it was pasted, as `Runs::pasted`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pasted: Vec<(u32, u32)>,
    /// `text` is only how it begins: `GET /v1/projects/{id}/assets/{name}/messages/{take}` has all of it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cut: bool,
    /// The turn it goes on from: an answer's id, there or under way, or the take of the message before it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// What its person was looking at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<LookedAt>,
    /// It isn't asked until a person says so (`MessageChange::send`): what it waited for was stopped or failed, or the project was locked.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub held: bool,
    /// Why it couldn't be asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<Error>,
}

/// `POST /v1/projects/{id}/assets/{name}/messages`: puts a message in line in chat `name`, answered with all that are (`MessageNow`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MessageSay {
    /// The id its asker makes for the take that will answer it (`Runs::takes`).
    pub take: String,
    pub text: String,
    /// What of it was pasted, as `Runs::pasted`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pasted: Vec<(u32, u32)>,
    /// The turn it goes on from (`MessageNow::after`). None: it opens a conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub returned: Vec<Returned>,
    /// The machines that may answer it, as `Runs::on`. It rents none.
    #[serde(default)]
    pub on: Vec<On>,
}

/// `PATCH /v1/projects/{id}/assets/{name}/messages/{take}`: changes a message in line, or sends it, answered as `MessageSay` is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MessageChange {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// What of `text` was pasted, as `Runs::pasted`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pasted: Vec<(u32, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub send: Option<MessageSend>,
}

/// A person says that a message goes: on from `after`, or as a conversation of its own, as soon as nothing goes on there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MessageSend {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    #[serde(default)]
    pub on: Vec<On>,
}

/// What the call of id `call` returned.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Returned {
    pub call: String,
    pub output: String,
}

/// What a cancel did: the names dropped from the queue, and the runs asked to stop.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cancelled {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub canceled: Vec<u64>,
}

/// `GET /v1/projects`: the projects this computer's Calcifer has opened, last used first.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Projects {
    pub projects: Vec<Known>,
    /// How many more are older than this page.
    #[serde(default)]
    pub older: u64,
}

/// One project in the index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "KnownProject"))]
pub struct Known {
    pub id: String,
    /// Its stable, nine-character public URL code.
    #[serde(default)]
    pub code: String,
    /// What its runs are named by: `KEY-N` (cl-987). Empty until it opens here.
    #[serde(default)]
    pub key: String,
    /// Its name: what `-p` takes.
    pub name: String,
    pub path: PathBuf,
    pub used_at_ms: i64,
    /// Its runs are being made, or asked and not yet sent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub busy: bool,
    /// Its folder can't be seen now: its drive is away, or may not be read. It's listed until it's back or taken off the list.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub away: bool,
}

/// `GET /v1/projects/{id}/address`: project identity without evaluating its assets; accepts a containing directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ProjectAddress"))]
pub struct Address {
    pub id: String,
    pub code: String,
    /// What its runs are named by: `KEY-N` (cl-987).
    #[serde(default)]
    pub key: String,
    /// Its folder is gone: where it was (cl-980). Nothing of it reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gone: Option<String>,
    /// Current vault status so opening a plain project skips a separate `/vault` read (cl-1399).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<VaultStatus>,
}

/// `GET /v1/projects/{id}`: its assets in order, and what reading the project said.
/// Optional `covered` describes only a successful full snapshot: project-event emissions
/// before its read began. Head-only and partial/error-derived states do not claim coverage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ProjectState"))]
pub struct State {
    pub id: String,
    /// Its stable, nine-character public URL code.
    #[serde(default)]
    pub code: String,
    /// What its runs are named by: `KEY-N` (cl-987).
    #[serde(default)]
    pub key: String,
    pub path: PathBuf,
    pub assets: Vec<Asset>,
    /// The project document's heads its boxes were read at: what words typed on them were typed on (`AssetPatch.typed`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heads: Vec<String>,
    /// The project's revision its boxes were read at: one more with each commit, whoever made it. What's said of a box at a lower one is older.
    /// The answer to a write says in `Cozy-Revision` which revision has it.
    #[serde(default)]
    pub seq: u64,
    /// What is running and what is queued, in the order it goes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queue: Vec<Queued>,
    /// Assets with no version yet.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<String>,
    /// Assets the project keeps versions of that it no longer names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub orphans: Vec<Orphan>,
    /// Whether its walk is going: runs being made, or asked and not yet sent.
    pub busy: bool,
    /// How many files the project names are not on this computer.
    #[serde(default)]
    pub absent: u64,
    /// The files its chats were shown or looked at that were deleted for good since, by hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deleted_files: Vec<String>,
    /// How many files `cozy run`s left here, that belong to no asset.
    #[serde(default)]
    pub run_files: u64,
    /// What its `cozy/cut` assets made.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cuts: Vec<Cut>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
    /// What its boxes' text mentions that their tools can't use, one line each: left out of their renders, nothing to act on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<Warning>,
    /// Commands to run next, given what it holds and lacks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
    /// Its render going, or its last since Calcifer started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board: Option<Board>,
    /// What kept its last render from reaching a machine, each once, until another is asked.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unsent: Vec<Error>,
    /// The machines its runs go to, each to the one of them that finishes it soonest; none: any machine (`ProjectMachines`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub machines: Vec<String>,
    /// How the page looks with it open, over `GET /v1/appearance`; none: as everywhere (`ProjectAppearance`, cl-1097).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<super::Appearance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covered: Option<super::ProjectEventCursor>,
}

/// What reading a project said: of the asset or entity `name`, or of the project as a whole.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ProjectWarning"))]
pub struct Warning {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub message: String,
    /// What dismisses it (`DELETE /v1/projects/{id}/warnings/{warning}`), of one that stays until its person has seen it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

impl Warning {
    /// A warning about the asset or entity `name`.
    pub fn of(name: &str, message: String) -> Self {
        Self { name: Some(name.to_owned()), message, id: None }
    }

    /// A warning about the project as a whole.
    pub fn of_project(message: String) -> Self {
        Self { name: None, message, id: None }
    }
}

/// A `<mention>` an asset's text makes that names something: an asset, an entity, a sub-entity, or a link of one, as the project names it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Read {
    pub name: String,
    /// The one version of it the text fixes: `<name.2>`, `<self.2>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    /// Where its text says so: `prompt`, `tracks.0.clips.1`, `style` for what defaults gave it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub at: Vec<String>,
    /// What it sends now, as twelve hex digits: its version's files and its box's description, or a text box's words. It moves as what's read
    /// does, and only then. None while it has no state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
}

/// A mention a box's tool can't use where it's written, and why (cl-944): never sent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Unused {
    /// As written, without its brackets: `Image1`, `amy.2`, `walk:48-120`.
    pub mention: String,
    /// Where: `prompt`.
    pub at: String,
    /// For people: `MOSS-Image doesn't support reference images`.
    pub why: String,
}

impl Unused {
    /// The one line said of it for `of`, a box or a run.
    pub fn line(&self, of: &str) -> String {
        format!("{of}: <{}> can't be used: {}", self.mention, self.why)
    }
}

/// A model a box's tool chose for it by its own rule (cl-1281): a slot of its function whose `needs` rule holds for the box's request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Chosen {
    /// Its key in the box's `models`.
    pub slot: String,
    /// What it holds: the box's `models.<slot>.ref`, else the slot's default.
    pub model: String,
}

/// An asset the project keeps versions of that it no longer names: the bytes `reclaim`
/// would free of it (none that anything else names, and each file once across the orphans), and,
/// when the project has exactly one new asset of its kind with none, that asset: renamed, it would
/// be this (`POST /v1/projects/{id}/rename`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Orphan {
    pub name: String,
    pub kind: String,
    pub versions: u32,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub renamed_to: Option<String>,
}

/// A file the project uses: its path in the project (`files/<sha256>.<ext>`, `GET
/// /v1/projects/{id}/files/{sha256}.{ext}`) and its sha256.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ProjectFile"))]
pub struct File {
    pub path: String,
    pub sha256: String,
    /// Its bytes aren't on this computer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub absent: bool,
    /// The machine that keeps them, when one does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    /// What a version's file says of itself beyond its type, as its function declared it or a person set it: `orbit` turns a video.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
}

/// `POST /v1/projects/{id}/imports`, under an `Idempotency-Key`: the file at `source` kept in the project, as one constant more of
/// the project, with `at` a card on its canvas. `source` is a held file (`sha256:<hex>`, moved rather than copied), a file of the project's
/// by its hash or the start of it, or an `http(s)` URL.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Import {
    pub source: String,
    /// What to call it, through `as_name` with `.` as `_`; a taken name gets `_2`. Absent: the stem of a path or URL, lower-cased, else `file`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Card>,
    /// The words for whatever mentions it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// A person typed `name`: refused if the project has it, not numbered.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub exact: bool,
    /// What its drop pushed aside, written with it, each only if no other client wrote it after the revision in `placed`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub moves: BTreeMap<String, Card>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub placed: BTreeMap<String, u64>,
}

/// What an import made: the element's name, its file's hash, the field that names one of its type (`image`, `video`, `audio`), and its path in the project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Imported {
    pub name: String,
    /// Stable immutable box identity from `project.db`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    pub sha256: String,
    pub field: String,
    pub path: String,
    /// Its bytes were in `files/` already, so nothing was copied.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub already: bool,
    /// Each of its `moves` another wrote since, left as it is: its row now (null: none).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kept: BTreeMap<String, Option<Card>>,
}

/// `GET /v1/projects/{id}/canvas`: each element's row, by name. A name with no row isn't listed, and the page places it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Canvas {
    /// The project's revision these rows are of.
    pub seq: u64,
    pub cards: BTreeMap<String, Card>,
}

/// `PATCH /v1/projects/{id}/canvas`: these rows set, a null one gone. Last move wins, but for a name in `placed`, the client's own working:
/// its row is set only if no other client wrote it after the revision it was worked out from, so it can't clobber a newer one (cl-800).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct CanvasPatch {
    pub cards: BTreeMap<String, Option<Card>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub placed: BTreeMap<String, u64>,
}

/// What a canvas patch left: the new revision and the `placed` rows it kept.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct CanvasPatched {
    pub seq: u64,
    /// Each of `placed` another wrote since, left as it is: its row now (null: none).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kept: BTreeMap<String, Option<Card>>,
}

/// An Edit's `fields.timeline`: its tracks, each a row of clips, from the lowest. Where two have a clip, the higher one's is seen.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Timeline {
    #[serde(default)]
    pub tracks: Vec<Track>,
}

/// One track of an Edit's timeline: its clips in order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Track {
    /// The film's own row, whose sound the film has. Where none says so, it's the lowest.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub main: bool,
    #[serde(default)]
    pub clips: Vec<Clip>,
}

/// How a clip of another shape lies in its Edit's frame: over all of it, cropped at the middle, or whole, with black beside it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "lowercase")]
pub enum Framing {
    #[default]
    Fill,
    Fit,
}

/// A clip: an asset, and the part of it. Its place in the list is its place on the track, right behind the one before it, or later where it's
/// put `at` a frame of its own. Points are frames at the Edit's rate.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Clip {
    /// `<name>`.
    pub clip: String,
    /// A video's in point, from 0.
    #[serde(rename = "in", default, skip_serializing_if = "Option::is_none")]
    pub first: Option<u64>,
    /// A video's out point, exclusive. None: its end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out: Option<u64>,
    /// A still's duration. None: 3 s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u64>,
    /// None: as its Edit's `framing`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub framing: Option<Framing>,
    /// The frame of the film it begins at, black and silent up to there. None, or before the clip ahead of it ends: right behind that one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<u64>,
    /// On a version's clip: how many rows above the film's own it was, below it less than none. None: in the film's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row: Option<i32>,
    /// On a version's clip: the file it cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// An Edit's clips as they read now, or as they read when a version of it was rendered.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct TimelineNow {
    pub fps: f64,
    /// Its frame as its fields said it: its shape, its short edge and how clips of another shape lie in it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub framing: Option<Framing>,
    pub tracks: Vec<TrackNow>,
}

/// One track's clips as they read now.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct TrackNow {
    /// The film's own row, where that isn't the lowest.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub main: bool,
    pub clips: Vec<ClipNow>,
}

/// A clip and what it reads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ClipNow {
    #[serde(flatten)]
    pub clip: Clip,
    pub name: String,
    /// `video` or `image`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// How many frames a video holds at the Edit's rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holds: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u64>,
    /// A video's displayed width divided by its height, including pixel aspect and rotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_aspect: Option<f64>,
    /// Why a render goes on without it: it has no file to read here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<String>,
}

/// A version's number and the hash prefix a box's `approved` names its file by.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct VersionPrefix {
    pub number: u32,
    /// Its id: the take's that made it, from the render that asked for it on.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// When this take was asked or created, in epoch milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_ms: Option<i64>,
    pub prefix: String,
    /// The take it picked up from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup: Option<Pickup>,
    /// A chat's: the question it answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asked: Option<Question>,
    /// A chat's: the id of the answer it goes on from. None: it opens a conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// A chat's: the summary its question goes on from in place of older messages. Those stay, and so does going on from them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<SummaryNow>,
    /// A chat's: why its older messages couldn't be summed up after its answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsummed: Option<String>,
    /// A chat's: the GPU that answered had no room for all of it, and it isn't summed up, so the next answers can be slow.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub slow: bool,
    /// A chat's: with more free RAM where it was answered it could get longer before it's summed up.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub short_of_ram: bool,
    /// A chat's: the functions its answer calls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<Called>,
    /// A chat's that worked on the project: why it stopped here. It goes on if a person says so (`WorkSay::GoOn`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ended: String,
    /// A chat's: takes of its own renders that its person stopped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stopped: Vec<String>,
    /// The machine keeping its latents, when one does: the box warns before a pickup if that machine is gone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latents: Option<String>,
    /// How long its runs took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_ms: Option<u64>,
    /// The last run that made it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
    /// Its main file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main: Option<MainFile>,
    /// A Character's: the Look id this version belongs to (`"default"` or a named Look's id), for both succeeded and failed takes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_look: Option<String>,
    /// A Character's: the face sheet for this version (including when inherited from an earlier Look/version).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face: Option<MainFile>,
    /// The tool it was asked with in place of its box's own (`Runs.with`), for this take alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<String>,
    /// Its upscales, in the order they were made. The one that's `picked` is what plays, what's downloaded and what a timeline shows; with none
    /// it's this take's own file, `main`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub upscales: Vec<Upscale>,
    /// Those on their way, which are among no box's `takes`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub upscaling: Vec<TakeNow>,
    /// Why its last upscale failed, until it's upscaled again: nothing else of the take or its box did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upscale_failed: Option<UpscaleFailed>,
    /// What its run said of it, a line each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub said: Vec<String>,
    /// The shape its render asked for, `16:9`, whatever size its model made: what its box says of it. None: Auto, or no render's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    /// A cut's: what it was cut from, `<asset> <version>` each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub from: Vec<String>,
    /// A cut's: what it was cut without, `<piece>: <why>` each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub without: Vec<String>,
    /// An Edit's: the clips that made this version, which an edit can carry on from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeline: Option<TimelineNow>,
    /// Why this attempt failed, when its run ended with an error rather than a file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<Error>,
}

/// The file people mean by a version, and what is measured of it so far.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct MainFile {
    /// Its output's name in the version, which `GET /v1/runs/{id}/play` takes.
    pub output: String,
    pub path: String,
    pub sha256: String,
    /// The field that names one of its type: `image`, `video`, `audio`, `text`.
    pub field: String,
    /// A box of words' version: its words, as its file holds them (xs-204).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u64>,
    /// A video's displayed width divided by its height, including pixel aspect and rotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_aspect: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// A video's frames per second, for timecode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<f64>,
    /// Part of it is fully transparent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub alpha: bool,
    /// Its bytes aren't on this computer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub absent: bool,
    /// The machine that keeps them, when one does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    /// A video's frames, measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u64>,
    /// What it says of itself beyond its type: `orbit: {degrees, direction, loops}` shows a video turnable, not played.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
}

/// Pick up from here: a take, by mention, and the frame its new part starts at: one render's own, or a draft's, as its `pickup`. The take it makes records it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Pickup {
    /// `<shot_1.3>`: one of the box's own takes, or another box's.
    pub take: String,
    pub out_frame: u32,
}

impl Pickup {
    /// `clash: take 3 picks up <clash.2> at frame 243`.
    pub fn said(&self, name: &str, number: u32) -> String {
        format!("{name}: take {number} picks up {} at frame {}", self.take, self.out_frame)
    }
}

/// A `cozy/cut` asset's film at the project's root (`GET /v1/projects/{id}/cuts/{cut}`; its timeline
/// beside it, `<name>.otio`): its file, when it was last cut and how many frames long at `fps`
/// (None: not yet), the takes it retimed to that rate (`<asset> (<fps> fps)`), and what it cuts that
/// has nothing made yet, which it skips.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Cut {
    pub cut: String,
    pub path: PathBuf,
    pub fps: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub retimed: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skips: Vec<String>,
    /// The film that stands was cut without these: `<piece>: <why>`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub without: Vec<String>,
}

/// How an asset stands, for a client that shows it rather than says it (`status` says it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum Standing {
    /// It has a state: its approved version, else its newest.
    Current,
    /// A run is making a version of it now.
    Making,
    /// It has no state and no version to show for it. Also what a reader shows of a standing it doesn't know.
    #[default]
    #[serde(other)]
    Missing,
}

/// What a render of a video's timeline makes, and pays for.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct WillMake {
    /// Of the whole video.
    pub video: ToMake,
    /// Of one shot alone, by its id.
    pub shots: BTreeMap<String, ToMake>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ToMake {
    /// The shots it makes, by id, in the order they're made. None: the films are there.
    pub shots: Vec<String>,
    /// Why it can't be asked now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct UpscaleFailed {
    /// The upscale's, from the render that asked for it.
    pub id: String,
    pub error: Error,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
}

/// A take's picture or clip, larger (cl-1912): `2K`, the second of that size. No take, and it has no number among them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Upscale {
    pub id: String,
    /// `2K`, `1080p`. Empty until its file is measured.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub size: String,
    /// 1, 2, 3 of that size, and never given again.
    #[serde(default)]
    pub nth: u32,
    /// It stands for its take.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub picked: bool,
    /// The tool that made it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main: Option<MainFile>,
}

/// `POST /v1/projects/{id}/assets/{name}/versions/{number}/upscale`: which of a take's upscales stands for it. None: its own file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct UpscalePick {
    #[serde(default)]
    pub id: Option<String>,
}

/// The film of one shot of a video's timeline. It's no take of the box, and the plan doesn't name it: it's found by what the shot says.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ShotFilm {
    pub id: String,
    /// The shot's id in the plan.
    pub shot: String,
    /// 1, 2, 3 of its box's films.
    pub number: u32,
    /// Its shot plays it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub plays: bool,
    /// It was made for what its shot says now. The shot is made again by a render if the film it plays wasn't.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub suits: bool,
    /// Where in the file its shot begins, and how many of its frames are the shot's.
    #[serde(default)]
    pub offset: u32,
    pub holds: u32,
    /// The length its shot had as it was made: a longer one needs another film.
    pub frames: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main: Option<MainFile>,
}

/// An asset: a stable name holding a set of files.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Asset {
    pub name: String,
    /// Stable immutable box identity from `project.db`, preserved across renames.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    #[serde(default)]
    pub standing: Standing,
    /// The runs making a version of it now (`GET /v1/runs/{id}` says how far).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub making: Vec<u64>,
    /// Its takes asked for and not landed, in the order they go, each by its id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub takes: Vec<TakeNow>,
    /// Its file's type: `image`, `video` or `audio`.
    pub kind: String,
    /// What its alternatives are called: `take` (one that holds a video) or `version`.
    pub noun: String,
    /// The tool that makes it. None for a file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    /// Which function of it a render runs, as its words are now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runs: Option<BoxRuns>,
    /// How many it has.
    pub versions: u32,
    /// The highest number a take of it was given, landed or not: the next one's is past it.
    #[serde(default)]
    pub last_number: u32,
    /// Each one's hash prefix, what a box's `approved` names it by.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefixes: Vec<VersionPrefix>,
    /// The films of its timeline's shots: each shot's together, the one that plays first. Those of shots the plan no longer has come last.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub films: Vec<ShotFilm>,
    /// What a render of it makes. Only of a video whose timeline is made shot by shot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub will_make: Option<WillMake>,
    /// The version that is its state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    /// The number (1 first, never reused) of the version `approve` or `--approve` pinned. Its state until `unpin`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved: Option<u32>,
    /// Its state is a file its box approves: nothing is made.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pinned: bool,
    /// A person starred it, to find it again (cl-892): `starred: true` in its fields, which `PATCH` sets. Never part of its key.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub starred: bool,
    /// The answers of it whose calls Calcifer is doing there now.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub work: Vec<WorkNow>,
    /// The summaries of its older messages being made ahead of the next question.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sums: Vec<SumNow>,
    /// What's written to it while it answers, in line, in the order written (cl-1743).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<MessageNow>,
    /// Its memo key's inputs now; None while something it reads has no state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs: Option<String>,
    /// What a full text written now is written from: its prompt and what it references. Whether the one it has holds is `full`'s to say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<String>,
    /// Its full text for the model it has now. None: none is written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full: Option<FullText>,
    /// Its state by output name (`video`, `image`, `latents`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub files: BTreeMap<String, File>,
    /// The file people mean by it, for people who want it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// The hash of that file, the field that names one of its type, and what is measured of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u64>,
    /// A video's displayed width divided by its height, including pixel aspect and rotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_aspect: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Part of that file is fully transparent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub alpha: bool,
    /// That file's bytes aren't on this computer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub absent: bool,
    /// The machine that keeps them, when one does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    /// The function that made its state, `org/package/function@release`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub made_by: Option<String>,
    /// For people, in its own noun: approved take 2, take 3, no take yet, rendering (run N), …
    pub status: String,
    /// What it reads by a mention, in the order its text says them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<Read>,
    /// Its inputs, flat, each by a control's `field`: what `PATCH /v1/projects/{id}/assets/{name}` sets, as it applies now.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub fields: Map<String, Value>,
    /// Names its fields as they are: equal to `PATCH`'s `was`, nobody else wrote them in between. An edit of another node doesn't move it. None for what has no lines of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub etag: Option<String>,
    /// What stopped its last try: until a version lands, it's tried again, or its inputs change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<Error>,
    /// The names its text reads that are nothing in the project, as far as its package's tags are known: it can't run until they are.
    /// A pin lists them too, for its text: it stands, and only fails if it is run again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<String>,
    /// What its text mentions that its tool can't use, where: never sent, and shown struck through. Known once its package is.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unused: Vec<Unused>,
    /// The models its tool's rules chose for it (cl-1281): the page draws a LoRA's triggers among them as it draws those of a LoRA put
    /// on it. None until its package is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen: Option<Vec<Chosen>>,
    /// An Edit's: its clips as they read now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeline: Option<TimelineNow>,
    /// An Edit being rendered here: how far, 0 to 1. It runs on no machine, so it has no run to ask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendering: Option<f64>,
    /// The versions that landed beside an approved one that this person hasn't looked at (cl-928). Calcifer's own (`state.db`), never the
    /// project's: each person has theirs. `POST …/versions/{number}/seen` clears one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unseen: Vec<u32>,
    /// Its drafts, on every computer of the project; none if it had none since the project was opened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafts: Option<Drafts>,
    /// Live status of a queued or in-progress prompt enhancement for this box (`cl-1855`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enhancing: Option<EnhancingNow>,
    /// Its chat with Qwen4 about its timeline, once somebody has written there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub director: Option<DirectorNow>,
    /// The project's conversation with its assistant, which the canvas doesn't show.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub assistant: bool,
}

/// The chat about a video's timeline, as far as its box shows it: somebody has written there, or it waits for a person's word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum DirectorNow {
    Begun,
    Asks,
}

/// A box's prompt in full, in its model's own form, made of its short one. The text itself is `fields.enhanced[model]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct FullText {
    pub model: String,
    pub by: WrittenBy,
    /// A render sends it as things stand. Else something it was written from has changed, or another rewriter is set, or none.
    pub holds: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum WrittenBy {
    Assistant,
    Rewriter,
}

/// Live status of a box's queued or in-progress speculative prompt enhancement (`cl-1855`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct EnhancingNow {
    /// `"queued"` while waiting behind an active job on a busy GPU, or `"enhancing"` while actively running.
    pub phase: String,
    /// Human-readable rewriter label (e.g. `"Qwen-4"`, `"Official"`).
    pub rewriter_label: String,
    /// Active model key this enhancement targets (prevents leaking status across model switches).
    pub model_key: String,
    /// Machine hosting the queued/running enhancement, if placed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
}

/// A box's drafts, newest first, as they were at `rev`: of two answers the one with the higher `rev` is later.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Drafts {
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub rev: u64,
    pub takes: Vec<Draft>,
}

/// What a take of a box would be made of. The `active` one is what the box itself says now: its own `fields` are from when it was last left.
/// Also what `PUT /v1/projects/{id}/assets/{name}/drafts/{draft}` takes, where the address has its `id`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Draft {
    #[serde(default)]
    pub id: String,
    /// 0 asks for the next one.
    #[serde(default)]
    pub number: u32,
    /// 0 is now.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub at_ms: i64,
    #[serde(default)]
    pub active: bool,
    /// The assistant's answer that wrote it. None: a person did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// The take that was made of it (`Runs::draft`), as long as it says no more than that. Calcifer's to say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub made: Option<String>,
    pub tool: Option<String>,
    #[serde(default)]
    pub fields: Map<String, Value>,
}

/// `PATCH /v1/projects/{id}/assets/{name}/drafts/{draft}`: what it names of this draft, open or not, as `AssetPatch` does of a box.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DraftPatch {
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub fields: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    /// As `AssetPatch::made_on` and `after`, of the draft.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub made_on: BTreeMap<String, Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Unanswered>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typed: Option<Typed>,
    /// True opens it: the box says this one from now, and what it said stays in the draft it was. False: the box has no open draft.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active: Option<bool>,
}

/// Its answer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DraftPatched {
    pub drafts: Drafts,
    /// What the draft says now, and what it said before: the box's own while it's open. The same if nothing changed; empty once it's gone, as one is that's
    /// left after its take.
    pub etag: String,
    pub was: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Each field written, whole, as the draft has it at `heads`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heads: Vec<String>,
}

/// `POST /v1/projects/{id}/read`: these boxes, as they stand, at once: what a page reads of what the stream said changed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ReadAssets {
    pub names: Vec<String>,
}

/// Its answer: each box named that's there, as a project read has it, and each that isn't. Gone is an answer, never a 404, which a browser
/// logs as an error.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AssetsRead {
    pub found: Vec<Asset>,
    pub gone: Vec<String>,
    /// The project document's heads they were read at.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heads: Vec<String>,
    /// The project's revision they were read at, as a project's `seq`.
    #[serde(default)]
    pub seq: u64,
    /// These boxes are at least as new as this event; what a later one says of them is newer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covered: Option<super::ProjectEventCursor>,
}

/// `GET /v1/projects/{id}/assets/{name}/scene`: a Scene as the page plays it. Each shot's grey clip is at `…/scene/{n}.mp4` and its first picture at
/// `…/scene/{n}.png`, `n` from 1. Metres and degrees, as seen from the front; a turn of 0 looks there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SceneFilm {
    /// Another one once anything of it changes: the clips and the pictures are asked for with it.
    pub rev: String,
    /// Each person's colour, `#rrggbb`.
    pub people: std::collections::BTreeMap<String, String>,
    pub shots: Vec<SceneShot>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SceneShot {
    pub name: String,
    pub place: String,
    pub seconds: f64,
    /// The camera runs on from the shot before.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub goes_on: bool,
    /// False: whom and what it's to show isn't there, so there's no clip of it.
    pub filmed: bool,
    /// Width and depth. None: outdoors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room: Option<[f64; 2]>,
    /// What stands there as it begins.
    pub things: Vec<SceneThing>,
    /// What happens, and from which second on.
    pub does: Vec<(f64, String)>,
    /// Four times a second.
    pub moments: Vec<SceneMoment>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SceneThing {
    pub name: String,
    pub at: [f64; 2],
    pub size: [f64; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SceneMoment {
    pub people: Vec<ScenePerson>,
    /// Where the camera stands, and what it looks at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<[[f64; 2]; 2]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ScenePerson {
    pub name: String,
    pub at: [f64; 2],
    pub turn: f64,
    /// Where the top of their head is in the picture, as shares of its width and height. None: it's outside.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<[f64; 2]>,
}

/// `GET /v1/projects/{id}/assets/{name}`: an asset and each of its versions, 1 first.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AssetVersions {
    pub asset: Asset,
    pub versions: Vec<Version>,
    /// The project document's heads it was read at, as a project's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heads: Vec<String>,
    /// The numbers discarded that `PUT` can still bring back: `reclaim` ends that.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discarded: Vec<u32>,
    /// With `?call=true`: the call its binder would send now, as `cozy run --input` takes it, and what binding it said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub call_warnings: Vec<String>,
}

/// `POST /v1/projects/{id}/assets`: a tool dropped on the canvas. Under an `Idempotency-Key`, a retry makes no `_2`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct NewAsset {
    /// A tool's `id`, from `GET /v1/tools`. Empty: text in `fields.text`, or a blank media container selected by `kind`.
    #[serde(default)]
    pub tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Card>,
    /// What to call it, through `as_name` with `.` as `_`; a taken name gets `_2`. Absent: the tool's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub fields: Map<String, Value>,
    /// A person typed `name`: refused if the project has it, not numbered.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub exact: bool,
    /// What the tool makes, or image/video/audio for an empty-tool container. Calcifer persists this as reserved `fields.node_kind`; intrinsic cozy/edit uses video. Absent: infer the tool or text kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// A box of another kind its tool was let go on (xs-204): its mention goes where the tool reads that kind, its first required slot of it,
    /// else the start of its first prompt that takes it. Refused where the tool can't read that kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reads: Option<String>,
    /// What its drop pushed aside, written with it, each only if no other client wrote it after the revision in `placed`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub moves: BTreeMap<String, Card>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub placed: BTreeMap<String, u64>,
}

/// What a write of an asset answers: its name, and its ETag from here on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AssetMade {
    pub name: String,
    /// Stable immutable box identity from `project.db`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    pub etag: String,
    /// Each of its `moves` another wrote since, left as it is: its row now (null: none).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kept: BTreeMap<String, Option<Card>>,
}

/// `POST /v1/projects/{id}/copies`: boxes copied, in one transaction and one entry of the history. Under an `Idempotency-Key`, a retry makes no more.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Copies {
    pub boxes: Vec<CopyOf>,
    /// What their drop pushed aside, written with them, each only if no other client wrote it after the revision in `placed`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub moves: BTreeMap<String, Card>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub placed: BTreeMap<String, u64>,
}

/// A copy of box `from`: a new box called its name counted up (`hei_2`), with its tool, fields and words, and its versions and approval, their
/// files the same files by hash. `<self…>` in its words is the copy, a mention of a box copied with it names that box's copy, and any other is unchanged.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct CopyOf {
    pub from: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Card>,
}

/// What `POST /v1/projects/{id}/copies` made: each copy, in the order asked.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Copied {
    pub made: Vec<AssetMade>,
    /// Each of its `moves` another wrote since, left as it is: its row now (null: none).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kept: BTreeMap<String, Option<Card>>,
}

/// `PATCH /v1/projects/{id}/assets/{name}`: these inputs set, each by a control's `field`, and nothing else moved. A null clears one.
/// `tool` changes what makes it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AssetPatch {
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub fields: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    /// The project document's heads each of `fields` was made on (a read's): what was written since then merges with it, and stands beside it. Where
    /// both changed the same value, this one stands. A field without heads is put whole.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub made_on: BTreeMap<String, Vec<String>>,
    /// A page closes before a save of these fields is answered, so `made_on` is from before that one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Unanswered>,
    /// Words typed, as splices made on the project at `heads`: merged by character with whatever was written since (cl-904).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typed: Option<Typed>,
}

/// A save whose answer nobody waited for: if it was done, the fields it set were changed on from what it said.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Unanswered {
    /// Its `Idempotency-Key`.
    pub key: String,
    pub fields: Map<String, Value>,
}

/// Splices of a box's words, by where they are: a field, or words in one (`prompt`), made on the project document as it
/// stood at `heads` (a read's).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Typed {
    pub heads: Vec<String>,
    pub fields: BTreeMap<String, Vec<Splice>>,
    /// What the typer's words say with them: words that say it already are left as they are, so the same edit sent twice (a last
    /// write as a page goes, and a save on its way) lands once.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub to: BTreeMap<String, String>,
}

/// `delete` Unicode code points of the words at `at`, and `insert` in their place.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Splice {
    pub at: u32,
    pub delete: u32,
    pub insert: String,
}

/// What a `PATCH` answers. `was` is the ETag it wrote over: equal to what a window read means nobody else wrote since.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AssetPatched {
    pub name: String,
    pub etag: String,
    pub was: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Each field written, whole, as it stands at `heads` once merged: what the page types on from.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heads: Vec<String>,
}

/// What `DELETE /v1/projects/{id}/assets/{name}` took, and where its box sat: undo puts it back, its versions with it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AssetDeleted {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Card>,
}

/// `DELETE /v1/projects/{id}/assets/{name}/versions/{number}` and `POST …/versions`: a version discarded, or joined.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct VersionMoved {
    pub name: String,
    pub number: u32,
    /// `take` or `version`.
    pub noun: String,
    /// It was the approved one: `approved:` went with it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub approved: bool,
    /// What the asset stands on now, else its newest. None: it has none left.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stands: Option<u32>,
    /// What names this version in its text: `<name.2>`. Gone, a render of them fails until it's back.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_by: Vec<String>,
    /// A version held that file already: it's that one, and nothing changed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub already: bool,
}

/// `PATCH /v1/projects/{id}/assets/{name}/versions/{number}`: its main file's metadata, whole; `{}` clears it. Keys Calcifer doesn't
/// know are kept as written.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct VersionPatch {
    pub metadata: Map<String, Value>,
}

/// What `PATCH …/versions/{number}` left: its main file's metadata now.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct VersionPatched {
    pub name: String,
    pub number: u32,
    pub metadata: Map<String, Value>,
}

/// `POST /v1/projects/{id}/assets/{name}/versions`: a picture joins it. `source` as an import's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NewVersion {
    pub source: String,
}

/// One LoRA selected by the `cozy/auto` router for a take.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AutoRouteLora {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
}

/// The model that would have suited a take better, where Auto took another: that one isn't on its computer, or has no room there.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AutoBetter {
    pub tool: String,
    /// What a person reads of it: `MiniMax-H3-Image would suit this better and takes 57 GB.`
    pub line: String,
    /// Why it suits better, in the router's words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
}

/// Full routing provenance recorded on a take generated via `cozy/auto`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AutoRouteProvenance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_model: Option<String>,
    pub tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<AutoRouteLora>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Value>,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub better: Option<AutoBetter>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// One version (a take, if it holds a video).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Version {
    pub number: u32,
    /// When this version was asked or created, in epoch milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_ms: Option<i64>,
    /// By output name.
    pub files: BTreeMap<String, File>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub made_by: Option<String>,
    /// The seed Calcifer drew for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// The runs that made it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runs: Vec<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub approved: bool,
    /// What its function said of it, and what was left out of its request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The take it picked up from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup: Option<Pickup>,
    /// How long its runs took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_ms: Option<u64>,
    /// The words it was made from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Its saved editable inputs, before prompt binding, including model choices; absent when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<Map<String, Value>>,
    /// Auto-routing provenance when this version was generated via `cozy/auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routed: Option<AutoRouteProvenance>,
    /// Invocation parameters inferred by the prompt enhancer for user-unset inferable fields (`xs-291`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inferred_params: BTreeMap<String, Value>,
    /// Semantic reference IDs selected for the model invocation (`cl-1851`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected_references: Vec<String>,
    /// Semantic reference IDs omitted by the prompt enhancer (`cl-1851`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted_references: Vec<String>,
    /// Why this attempt failed, when its run ended with an error rather than a file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<Error>,
}

/// `POST /v1/projects/{id}/runs`: `n` new versions of each of `names`, with new seeds, a pinned one's to look at, and nothing else: each
/// reads what it reads has now (cl-1192). It joins the project's walk, which sends each once this render's takes of what it reads have
/// landed; `on` lists the machines they may go to. None: Calcifer's to say, as for a `cozy run` naming none.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Runs {
    #[serde(default)]
    pub names: Vec<String>,
    #[serde(default = "one")]
    pub n: u32,
    pub on: Vec<On>,
    /// The Hub its functions are read from and its runs belong to. Absent: Calcifer's configured Hub.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hub: String,
    /// The new version is approved when it lands; only with `n` 1.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub approve: bool,
    /// A take already rendering that is what this asks for answers it, in place of a new one (`cozy render`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub join: bool,
    /// Pick up from here: one box's new take goes on from this take's frame, or a chat's from this answer (its frame is nothing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup: Option<Pickup>,
    /// What one chat box is asked, in place of the words its prompt field holds: the field is only its composer, and isn't written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<String>,
    /// What of `question` was pasted, each part as `[from, to)`: its model is told that it's no word of the person's. Counted in characters,
    /// a `<…>` as one, so that it still holds once a box it mentions is renamed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pasted: Vec<(u32, u32)>,
    /// Prepare one Character Look in the project walker using this stable Look id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_look: Option<String>,
    /// One shot of the box's timeline alone, and before it only those whose picture it needs and that have no film. The video is put together again
    /// if nothing of it is missing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_shot: Option<String>,
    /// The shots its asker was told it makes (`WillMake`). If it would make another one, it's refused and nothing is sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_makes: Option<Vec<String>>,
    /// Legacy v1 alias for `video_shot`: render one saved span by stable ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_span: Option<String>,
    /// What each function the answer in `pickup` called returned: the model goes on from there, `question` or none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub returned: Vec<Returned>,
    /// Explicit per-take seeds (`cozy render --seed A,B,C`), overriding any seed saved on the node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seeds: Vec<u64>,
    /// The ids of the takes it asks for, one each, made by whoever asks (the page, as Render is pressed): a take is known by its id
    /// from here to its version. Only for one box named; asked again with an id it already has, it's the same take. None: Calcifer's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub takes: Vec<String>,
    /// With `on` `new:<sku>`, how many GPUs that rental has; none: one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
    /// With `on` `new:<sku>`, the price its asker agreed to (`POST /v1/projects/{id}/render-quotes`): one rental for all it sends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agreed: Option<crate::calcifer::Agreed>,
    /// This render's prompt enhancer (`"auto"`, `"native"`, `"qwen4"` or `"off"`; Owner decision 2026-12-18).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter: Option<String>,
    /// Within a budget that's set it downloads to this computer without asking, however small that is: a terminal says so and goes on.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub downloads: bool,
    /// Nobody is there to make room for it: where none of its machines can run it and no room comes by itself, it ends with why instead of waiting.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unattended: bool,
    /// Shorthand per-render opt-out of automatic prompt enhancement (`--no-enhance` / `--raw`; Owner decision 2026-12-18).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_enhance: bool,
    /// Made with this tool and these fields in place of all the box's own, which stay as they are: one box's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<With>,
    /// One box's draft, by its id: its takes are made of this one, whichever is open. Once one of them has landed and none is on its way, the draft is
    /// gone, unless it was changed since. An open one goes when it's left.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<String>,
}

/// What one take of a box is made with in place of the box's own tool and fields (cl-1912).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct With {
    pub tool: String,
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(type = "Record<string, unknown>"))]
    pub fields: Map<String, Value>,
    /// The id of the take this is an upscale of. It lands beside that take (`VersionPrefix.upscales`), and not as a take of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub of: Option<String>,
}

impl Runs {
    /// Target shot ID for single-shot timeline regeneration (`video_shot`, falling back to legacy `video_span`).
    pub fn target_video_shot(&self) -> Option<&str> {
        self.video_shot.as_deref().or(self.video_span.as_deref())
    }
}

fn one() -> u32 {
    1
}

/// `POST /v1/projects/{id}/fit`: what a render of `names` on this computer (`local`) would do poorly, and how long each box named
/// takes where a render of it would go now.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct FitAsk {
    #[serde(default)]
    pub names: Vec<String>,
    /// As a render asked with it (`Runs.with`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<With>,
    /// As a render asked with it (`Runs.draft`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<String>,
}

/// How this computer would do what a render asks: each tool it would do poorly. Empty: well enough, or nothing says otherwise.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Fit {
    pub tools: Vec<ToolFit>,
    /// Each box named, where a render of it would go now and how long it runs there (cl-1004).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub estimates: Vec<BoxEstimate>,
}

/// `GET /v1/projects/{id}/benchmarks?package=`: a package's benchmarks from this project's runs of it (cl-1024).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BenchmarksAsk {
    /// `[org/]name`: its functions' runs in this project, whichever release or local copy ran.
    pub package: String,
}

/// What `GET /v1/projects/{id}/benchmarks` answers: each function, GPU, count and request this project ran warm, as a release declares
/// it (`benchmarks.json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Benchmarks {
    pub benchmarks: Vec<crate::estimate::Benchmark>,
}

/// A box's typical inference time where a render of it would go now (cl-1004): the machine placement would choose, quoted from what each
/// machine last said, nothing started, updated or rented.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct BoxEstimate {
    pub name: String,
    pub machine: String,
    /// Its GPU in a person's words: `RTX 4090`. Empty: none, so its CPU.
    pub card: String,
    /// The run itself there, at the GPUs it would take: no queue, install, download or load. None: unknown, nothing measured timing it
    /// there.
    pub run_ms: Option<u64>,
    pub basis: crate::machine::Basis,
    /// What its release's benchmarks measured on a card for rent, where that is more than 3× faster and a minute sooner, or it would run
    /// here on a CPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub faster: Option<Faster>,
}

/// A rented GPU that runs a box far faster than where it would go: said to a person, who picks the card they rent (cl-1548).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Faster {
    /// Its run there, as `BoxEstimate::run_ms`.
    pub run_ms: u64,
    /// Both times, in a line: `On this computer's RTX 4070 this takes about 38 min; on a rented RTX 5090, about 6 min.`
    pub line: String,
}

/// One tool this computer would run poorly.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ToolFit {
    pub tool: String,
    pub label: String,
    /// The assets of it the render makes.
    pub names: Vec<String>,
    /// How it would go here, in a line.
    pub line: String,
    /// Its weights' bytes, as its machine would load them; 0: unknown.
    #[serde(default)]
    pub bytes: u64,
}

/// `POST /v1/projects/{id}/approve`: `name` approved at `version`: a short run of digits is its version (1 first),
/// anything else a hash prefix of any file in the project's `files/`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Approve {
    pub name: String,
    pub version: String,
}

/// What an approve pinned: the asset's version and files.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Approved {
    pub name: String,
    pub noun: String,
    /// The version it is; 0 for a file that is none of its versions.
    pub number: u32,
    pub files: BTreeMap<String, File>,
    /// The file people mean by it.
    pub path: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Its ETag from here on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub etag: Option<String>,
}

/// `POST /v1/projects/{id}/unpin`: `name`'s approval gone, so it stands on its newest version again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Unpin {
    pub name: String,
}

/// What an unpin left: the version it had pinned.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Unpinned {
    pub name: String,
    /// The version it had pinned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    /// What settling it said.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Its ETag from here on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub etag: Option<String>,
}

/// `PUT /v1/projects/{id}/machines` (cl-873): the machines the project's runs and renders go to, each to the one of them that finishes
/// it soonest, unless a run names its own, which is binding; none: any machine. Answered as kept: each by its name, once.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ProjectMachines"))]
pub struct Machines {
    pub machines: Vec<String>,
    /// Answered: which of them takes nothing of this project, and why, as it's passed over then.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub said: Vec<String>,
}

/// `PUT /v1/projects/{id}/appearance` (cl-1097): how the page looks with this project open; none: as everywhere. Kept in its
/// `project.db`, no history step and no export, as its machines are.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ProjectAppearance"))]
pub struct AppearanceKept {
    #[serde(default)]
    pub appearance: Option<super::Appearance>,
}

/// `PUT /v1/projects/{id}/name` (cl-1097): the project called `name`. Its folder is its name, so the folder is renamed beside where it is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ProjectName"))]
pub struct Name {
    pub name: String,
}

/// A project renamed, or moved to the trash: where it is now.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ProjectMoved"))]
pub struct Moved {
    pub id: String,
    pub name: String,
    /// Its folder: renamed, or where it was before the trash.
    pub path: PathBuf,
    /// Where the trash keeps it, when the OS says (not the Windows Recycle Bin).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trashed: Option<PathBuf>,
    /// Deleted: a line for each copy from an earlier storage change that Cozy had kept, as the project's record of them goes with it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept: Vec<String>,
}

/// `POST /v1/projects/{id}/rename`: box `from` called `to`, with its versions, its canvas row and every `<from>` in the
/// project's words. Nothing on disk moves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Rename {
    pub from: String,
    pub to: String,
}

/// A rename done: `from`, `to`, and how many versions it kept.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Renamed {
    pub from: String,
    pub to: String,
    pub versions: u32,
}

/// `GET /v1/projects/{id}/check-files`: some of the project's files read whole, each compared with the hash it's named by, on from the one
/// after `after`. It changes nothing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CheckFiles {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FilesChecked {
    /// Read this time.
    pub files: u64,
    pub bytes: u64,
    /// All there are, in the first answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all: Option<FilesToCheck>,
    /// What the next one goes on after.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// That was all.
    pub done: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub damaged: Vec<DamagedFile>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FilesToCheck {
    pub files: u64,
    pub bytes: u64,
}

/// A file that can't be read, or whose bytes aren't those its hash says.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DamagedFile {
    pub path: String,
    pub why: String,
    /// The takes it's a file of, `shot_1.3`, and the runs that left it here, `run 12`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub of: Vec<String>,
    /// Another computer's machine that made it and may still have it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
}

/// `GET /v1/projects/{id}/leftovers`: files that the project's renders made and nothing in it uses any more, the newest first.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Leftovers {
    #[serde(default)]
    pub files: Vec<Leftover>,
    #[serde(default)]
    pub bytes: u64,
}

/// One of them: its path in the project, what it is, and the run that made it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Leftover {
    pub path: String,
    pub sha256: String,
    pub media_type: String,
    pub bytes: u64,
    pub made_at_ms: i64,
    pub run: String,
}

/// `POST /v1/projects/{id}/reclaim`: lists what it would delete: orphans' versions, and any file nothing else names. With
/// `yes` it's refused for now, as one of them may be a take that its box lost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reclaim {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub yes: bool,
}

/// What a reclaim listed or deleted: orphans' versions, files nothing names, and their bytes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reclaimed {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub orphans: Vec<Orphan>,
    /// The files nothing but the orphans names, or nothing at all, and their bytes.
    pub files: u64,
    pub bytes: u64,
    /// Of what nothing names, what nothing has a record of: it may be all that's left of a take, so `yes` leaves it.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unrecorded: u64,
    /// Whether they are gone (`yes`), or only listed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub deleted: bool,
    /// Commands to run next.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
    /// Why `yes` would be refused: its lock was lost, so these files may be all that's left of its takes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lost: Option<String>,
    /// What runs left in `.runs/` that `files/` doesn't hold by its bytes, which `yes` leaves: it may be an output's only copy.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unheld: Vec<Unheld>,
}

/// A file or folder a run left in `.runs/`, where its run's record names it, with bytes `files/` doesn't hold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Unheld {
    /// From the project's folder: `.runs/<name>`.
    pub path: String,
    /// A file's; a folder has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub bytes: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// What a walk landed: how many takes and versions, how long it took, and its runs' execution time summed, which is more
/// than that when they ran at once.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Rendered {
    pub takes: u32,
    pub versions: u32,
    pub elapsed_ms: u64,
    pub execution_ms: u64,
}

/// A render as a view draws it: everything it covers, what has ended first, then what is going, then what waits. It is
/// the whole of what a client needs to show how a render goes, so a client follows no run of its own.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Board {
    /// Goes up with each change, across a Calcifer restart: a client keeps the highest it heard.
    pub seq: u64,
    /// The machines it may go to.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub on: Vec<String>,
    pub began_at_ms: i64,
    /// How long it took, once its walk ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// How many shots it will make, what's queued too: what a job's `shot` counts up to. It grows only as another render joins.
    #[serde(default)]
    pub shots: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jobs: Vec<Job>,
    /// What machines are fetching ahead of what's queued, one per function.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ahead: Vec<Ahead>,
    /// What it said as it went, each line once, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub said: Vec<Said>,
    /// What failed of no one asset, each once; what does not read it goes on. A job's failure is its own `error`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<Error>,
    /// How its walk ended, once it has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended: Option<Ended>,
}

/// A line a render said, once however often it came: of the assets `names` (a warning's are those whose runs gave it), or of the
/// render.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Said {
    pub level: crate::calcifer::NoteLevel,
    pub message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub names: Vec<String>,
}

/// How a render's walk ended: nothing it was asked is left to send or follow, and every take it made is whole here. `error` is the
/// first thing that failed, or when more than that was asked, `render_incomplete`: how far it got, that failure, and the command for
/// the rest.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "RenderEnded"))]
pub struct Ended {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<Error>,
    /// What it landed, if it landed anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered: Option<Rendered>,
    /// The renders it ended, by `Asked::ask`: an ask made as another walk ends is the next one's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub asks: Vec<String>,
}

/// The code and weights a machine has ready ahead of a job (cl-967): an upcoming job's, or with no job yet a guess's, what a render of
/// the boxes it names would run on the machine it would go to (cl-1104). No job's run; wrong, it costs bytes, and the job's run
/// fetches what it needs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Ahead {
    /// `org/package/function`.
    pub function: String,
    pub machine: String,
    /// Its run, kept out of the list people read.
    pub run: u64,
    /// The boxes it prepares for: each shows it as its own preparation while it waits. None: a guess that is one no more.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub names: Vec<String>,
    /// `installing it`, `downloading its weights`, …; none once it ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    /// What it waits for on its machine, as the machine says: its place in a line there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting: Option<String>,
    #[serde(default)]
    pub done: u64,
    #[serde(default)]
    pub total: u64,
    /// It's all there.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ready: bool,
    /// Why it stopped short: the disk has no room, or it was canceled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_back: Option<String>,
    /// A guess's, with no job yet: ready, its boxes say so beside Render.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub guess: bool,
}

/// How a job stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Running,
    Done,
    Failed,
    Canceled,
    /// Its machines stopped taking work, so it was never sent.
    NotSent,
    /// It waits its turn, here or in its machine's line. Also what a reader shows of a state it doesn't know.
    #[default]
    #[serde(other)]
    Waiting,
}

/// One version of one asset being made.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Job {
    /// The same for as long as the render goes, whatever it does: what `job.updated` names it by.
    #[serde(default)]
    pub id: String,
    pub asset: String,
    pub state: JobState,
    /// What its alternatives are called: `take` or `version`.
    pub noun: String,
    /// Its take or version, once one is reserved for it. None for a file that comes with another's take.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub number: Option<u32>,
    /// Which of the render's shots it makes, 1 first, for the whole render: a `kind: video` its package makes. None for a cut or a still.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shot: Option<u32>,
    /// The assets it waits for, by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub needs: Vec<String>,
    /// How many GPUs it is planned on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
    /// When it should start and end, as the walker works it out from what has run here: to the nearest 10 s, as a guess.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub starts_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ends_at_ms: Option<i64>,
    /// A sentence: what it waits for (`after a, b`, `comes with c`, `waiting for a GPU, held by d`), or what came of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    /// The run making it now, or that last did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    /// When its machine began it. Its time counts from here, never its queue's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ms: Option<i64>,
    /// How long its runs executed, once they ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub took_ms: Option<u64>,
    /// Where it is, in words: `segment 2/2, denoise`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    /// How far through that: `14/30`, `12 GiB/52 GiB`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// How far through the whole run, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fraction: Option<f64>,
    /// It has stopped moving.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stalled: Option<crate::calcifer::Stalled>,
    /// What it has shown so far while it goes on: never the take or version itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<Preview>,
    /// Its file in the project, once done: `files/<sha256>.<ext>`, or a cut's film.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// A cut's length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    /// Why it failed, and what to run next.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<Error>,
}

/// A file a run watched before it ended: its package's word for it, in a sentence (`segment 1/2`), and its path in the project.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Preview {
    pub label: String,
    pub path: String,
}

/// Who made a change to a project: the page (`client` names its tab), the CLI, a chat box of the project (`client` is its name), or another client of the API.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct By {
    /// `page`, `cli`, `chat` or `api`.
    pub via: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
}

/// One edit of a project as its history keeps it: what it did in plain words, and whether it's undone.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct HistoryEntry {
    /// The same on every computer that has the project, and no other entry's.
    pub id: String,
    pub at_ms: i64,
    pub by: By,
    pub words: String,
    /// The assets it touched.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub names: Vec<String>,
    /// The page's own ids for the edit (`Cozy-Edit`), which undo and redo take as well as `id`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edits: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undone: Option<Undone>,
    /// History scope (`"canvas"` for canvas-level edits, `"node:<box_id>"` for single-node internal edits).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub scope: String,
}

/// When a history entry was undone, and by whom.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Undone {
    pub at_ms: i64,
    pub by: By,
    /// The boxes in which something of it stayed, as it was changed since: a chat's edits go back without those.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub except: Vec<String>,
}

/// `GET /v1/projects/{id}/deleted`: what was deleted and can still come back, newest first (cl-1860).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Deleted {
    pub items: Vec<DeletedItem>,
    /// Another computer has a copy of the project (`cozy vault sync`): what's deleted for good here stays there.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub synced: bool,
}

/// A deleted box, or with `take` one take of a box that's there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DeletedItem {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub take: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noun: Option<String>,
    pub at_ms: i64,
    /// When its files go for good; none for a take, which stays until the project's space is freed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gone_ms: Option<i64>,
    /// What it shows, by hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// How many takes come back with it.
    pub takes: u32,
    /// The start of a box's words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<String>,
}

/// `POST /v1/projects/{id}/deleted/{item}`: what came back, and what it was called if another has its name by now.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Restored {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub was: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub take: Option<u32>,
}

/// `GET /v1/projects/{id}/history`: newest first, and the entries undo and redo would take now.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct History {
    pub entries: Vec<HistoryEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redo: Option<String>,
}

/// `POST /v1/projects/{id}/history/undo` and `…/redo`: one entry by its `id` or the page's `edit`; with nothing, the next (optionally scoped).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct HistoryStep {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit: Option<String>,
    /// Optional history scope (`"canvas"` or `"node:<box_id>"`). When set without `entry`/`edit`, steps strictly within this scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

/// What a step undid or redid; `already` when the entry asked was so already, or nothing was left of any.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct HistoryStepped {
    pub entries: Vec<HistoryEntry>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub already: bool,
    /// What came back without its files or not at all, as a person says it: a box whose undo window ended (cl-919), a field where a sync kept
    /// another computer's edit.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lost: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redo: Option<String>,
}

/// Local project encryption. Plain projects never need a mount provider or credentials.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct VaultStatus {
    pub encrypted: bool,
    /// plain, unlocked, locking (`holding` says what it waits for), locked: nothing of it is open or mounted, or
    /// storage_update_required: its folder has an unfinished storage change, or readable files copied with it. Its next unlock sees to both.
    pub state: String,
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<i64>,
    #[serde(default = "default_vault_idle_seconds")]
    pub idle_timeout_s: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
    /// While locking, what it waits for: `runs` (its runs, which the lock ended, still finishing), `files` (an app with its files
    /// open), `view` (its files being closed, which a slow disk holds up) or `left` (a lock: its files are still open from before
    /// Calcifer last started); empty: not said.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub holding: String,
    /// With `files`, the programs that have them open, by name and pid.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub held_by: String,
    /// A line for each copy from an earlier storage change, for as long as it's there: one still in the project's folder, which its
    /// next unlock removes or takes in, or one Cozy moved out beside it or took into it, for the person to check and delete.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept: Vec<String>,
    /// The joined computers that have runs of it, if it isn't encrypted: deleting the project leaves those there.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joined: Vec<String>,
}

/// The default local project unlock window; explicit zero still disables idle expiry.
pub const DEFAULT_VAULT_IDLE_SECONDS: u64 = 1800;
fn default_vault_idle_seconds() -> u64 { DEFAULT_VAULT_IDLE_SECONDS }

/// POST /v1/projects/{id}/vault. Credentials are deliberately not Debug; neither the request nor its response is cached in history.
#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct VaultAsk {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passphrase: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_secret: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_duration_s: Option<u64>,
}

/// A vault operation can disclose a new recovery secret exactly to the caller. Do not persist this response in request/history caches.
#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct VaultChanged {
    pub vault: VaultStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_secret: Option<String>,
    /// The project's runs a lock canceled first, by number.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ended: Vec<u64>,
    /// Already-missing retained media skipped during conversion. Their project records remain missing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_files: Vec<PathBuf>,
    /// The runs whose outputs a lock cut, their save gone silent, by name (cl-1060): not saved, each run failed saying so.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unsaved: Vec<String>,
    /// The runs whose save a lock stopped while their remote machine didn't answer (cl-1060): still owed, saved when it answers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deferred: Vec<String>,
    /// What a lock says when this computer's machine didn't answer it (cl-1064): its clean-up runs when it next answers. Or that the
    /// disk refuses to keep that it ended the project's renders (cl-1733).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owed: Option<String>,
    /// Why what comes after the change couldn't be finished. The change itself is made: only this answer has its recovery secret.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unfinished: Option<String>,
    /// The machines whose synced copy still opens with the passphrase, recovery secret or keys this change replaced, until its
    /// next sync.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stale_copies: Vec<String>,
}

/// A private vault-operation stream. Progress counts copied bytes and completed files, not an estimated percentage.
/// Only the terminal reply can contain a recovery secret; never record these events in history or shared event streams.
#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VaultEvent {
    Accepted { action: String },
    Progress {
        phase: String,
        files_done: u64,
        bytes_done: u64,
        #[serde(default)]
        files_total: u64,
        #[serde(default)]
        bytes_total: u64,
    },
    Completed { changed: VaultChanged },
    Failed { error: Error },
}

/// `POST /v1/projects/{id}/vault/sync`: sync an unlocked encrypted project with a paired `VaultPeer` machine.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultSyncRequest {
    /// Paired peer machine name (must hold `PeerTier::VaultPeer`).
    pub machine: String,
}

/// What a synced copy opens with, beside this project's own passphrase and recovery secret.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultCopyKeys {
    pub passphrase: VaultCopyKey,
    pub recovery: VaultCopyKey,
}

/// A synced copy's passphrase, or its recovery secret, beside this project's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VaultCopyKey {
    /// The same.
    Current,
    /// One this project has replaced since: the next sync updates the copy.
    Outdated,
    /// One this project never had, or had before Cozy kept track. Another device may have set it later than this one set its own,
    /// so a sync leaves it.
    Different,
}

/// `POST /v1/projects/{id}/vault/sync` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultSyncResult {
    pub project_id: String,
    pub vault_id: String,
    pub machine: String,
    pub generation: u64,
    pub pushed_deltas: u64,
    pub pulled_deltas: u64,
    pub uploaded_blobs: u64,
    pub downloaded_blobs: u64,
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
    pub remote_latest_seq: u64,
    pub local_deltas: u64,
    pub local_blobs: u64,
    pub remote_bytes: u64,
    pub remote_quota_bytes: u64,
    pub synced_at_ms: i64,
    /// Boxes with another name since this sync, because another box has theirs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub renamed: Vec<VaultRenamed>,
    /// What the copy opens with now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keys: Option<VaultCopyKeys>,
    /// The copy isn't the one of this project's last sync there: it was lost, or an older one was put back. What it lacked was sent again.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub replaced: bool,
}

/// A box a sync renamed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultRenamed {
    pub from: String,
    pub to: String,
    /// This computer had it before the sync; else it came with it.
    pub ours: bool,
}

/// Per-peer sync cursor and remote usage summary reported by `GET /v1/projects/{id}/vault/status`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultPeerSyncState {
    pub machine: String,
    pub last_synced_seq: u64,
    pub last_sync_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_latest_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_quota_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_error: Option<String>,
    /// What the copy opens with, as the machine or else the last sync said; none when neither did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keys: Option<VaultCopyKeys>,
}

/// `GET /v1/projects/{id}/vault/status` response: local vs remote encrypted vault sync state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultSyncStatus {
    pub project_id: String,
    pub vault_id: String,
    pub encrypted: bool,
    pub state: String,
    pub generation: u64,
    pub local_deltas: u64,
    pub local_blobs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_sync_machine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_sync_at_ms: Option<i64>,
    pub last_synced_seq: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peers: Vec<VaultPeerSyncState>,
}

/// `POST /v1/vaults/clone`: pull an encrypted project vault from a paired `VaultPeer` and materialize it locally.
/// Credentials are deliberately not `Debug`.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultCloneRequest {
    /// Paired peer machine name (must hold `PeerTier::VaultPeer`).
    pub machine: String,
    /// Opaque 64-hex-char vault identifier on the peer.
    pub vault_id: String,
    /// Destination directory for the cloned local project.
    pub dest_dir: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passphrase: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_secret: Option<String>,
    /// Materialize into an unencrypted local folder (skips encrypted mount provider).
    #[serde(default)]
    pub unencrypted: bool,
}

/// `POST /v1/vaults/clone` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultCloneResult {
    pub project_id: String,
    pub code: String,
    pub key: String,
    pub vault_id: String,
    pub machine: String,
    pub path: PathBuf,
    pub encrypted: bool,
    pub generation: u64,
    pub deltas_applied: u64,
    pub blobs_downloaded: u64,
    pub bytes_downloaded: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct TimelineSyncCursor {
    #[serde(default)]
    pub last_seen_op_id: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub last_seen_undone_uids: BTreeMap<String, i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seen_timeline: Option<Value>,
    #[serde(default)]
    pub last_seen_etag: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorTurnView {
    pub turn_id: String,
    pub ord: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_id: Option<String>,
    pub at_ms: i64,
    #[serde(default)]
    pub user_text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pasted: Vec<(u32, u32)>,
    #[serde(default)]
    pub answer_text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<Called>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ended: String,
    #[serde(default)]
    pub timeline_committed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo_tag: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorThread {
    pub box_id: String,
    pub box_name: String,
    #[serde(default)]
    pub turns: Vec<DirectorTurnView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_cursor: Option<TimelineSyncCursor>,
    #[serde(default)]
    pub running: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_turn_id: Option<String>,
    /// What the message under way waits for its person's word on: it goes on by itself once they agree (`Downloads`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asks: Option<Asks>,
    #[serde(default)]
    pub timeline_etag: String,
    #[serde(default)]
    pub loop_enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_state: Option<DirectorLoopView>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorSend {
    pub message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pasted: Vec<(u32, u32)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub on: Vec<On>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hub: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agreed: Option<crate::calcifer::Agreed>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorSendReply {
    pub box_id: String,
    pub box_name: String,
    pub turn: DirectorTurnView,
    #[serde(default)]
    pub turns_added: Vec<DirectorTurnView>,
    #[serde(default)]
    pub timeline_committed: bool,
    #[serde(default)]
    pub retry_exhausted: bool,
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub timeline_etag: String,
    pub sync_cursor: TimelineSyncCursor,
    #[serde(default)]
    pub loop_enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_state: Option<DirectorLoopView>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorCleared {
    pub box_id: String,
    pub cleared: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorStopped {
    pub box_id: String,
    pub stopped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorLoopShot {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// How long its render takes where the loop goes. None: not known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_ms: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum DirectorLoopStatus {
    #[default]
    Proposed,
    Running,
    Pausing,
    Paused,
    Stopped,
    Completed,
    /// All its renders are used.
    #[serde(alias = "budget_reached")]
    LimitReached,
    NeedsChoice,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorLoopCandidateFilm {
    pub shot_id: String,
    pub film_id: String,
    pub attempt: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thumb_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnosis: Option<String>,
    #[serde(default)]
    pub plays: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorLoopView {
    pub box_id: String,
    pub proposal_id: String,
    pub status: DirectorLoopStatus,
    #[serde(default)]
    pub shots: Vec<DirectorLoopShot>,
    pub max_renders: u32,
    pub renders_used: u32,
    pub max_retries_per_shot: u32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attempts_by_shot: BTreeMap<String, u32>,
    /// How long what's left takes, if each shot succeeds at its next render. None: not known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_ms: Option<u64>,
    /// Qwen4's answers are in `left_ms`; else it's the renders alone, as nobody knows how long those take.
    #[serde(default)]
    pub answers_counted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_machine: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub rationale: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub status_message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_undo_tag: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidate_films: Vec<DirectorLoopCandidateFilm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_shot_id: Option<String>,
    /// It's paused, its machine isn't ready any more, and this one is: Go on there takes the person's click (`DirectorLoopResume::on`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other_machine: Option<DirectorLoopMachine>,
}

/// A machine that a loop could go on on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorLoopMachine {
    pub name: String,
    /// `DirectorLoopView::left_ms` there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_ms: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorLoopToggle {
    pub enabled: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorLoopToggled {
    pub box_id: String,
    pub loop_enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_state: Option<DirectorLoopView>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorLoopStart {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposal_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_renders: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_retries_per_shot: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub on: Vec<On>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hub: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DirectorLoopResume {
    /// The loop that was paused; another one isn't gone on with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposal_id: Option<String>,
    /// Another machine than the loop's own: the one it was offered (`DirectorLoopView::other_machine`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub on: Vec<On>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hub: String,
}
