//! Node-scoped MiniMax-H3 Director Chat (`cl-1846` §1, §3, §4, §5).
//!
//! Bound to a video node's stable immutable `Boxed.id` (never spawning hidden canvas boxes and
//! never overloading rendered video `Asset.versions`). Persists turns durably in `project.db`
//! (`director_turns`) mirrored under Automerge `ROOT["director_chat"][box_id]`: the user's question
//! turn is persisted before invoking the model, and each assistant/tool timeline edit commits in
//! the exact same transaction as its `folder.edit` write under a single message-scoped Undo tag
//! (`history::as_director`, `cl-1842`). Turn execution runs in a Calcifer-owned task per
//! `(project_id, box_id)` so HTTP disconnects never cancel in-flight work, while
//! `POST .../director/stop` cancels the active VLM run cleanly.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};

use api::{
    calcifer::{
        Agreed, On,
        project::{
            Asks, Called, DirectorCleared, DirectorLoopResume, DirectorLoopStart, DirectorLoopToggle,
            DirectorLoopToggled, DirectorLoopView, DirectorSend, DirectorSendReply,
            DirectorStopped, DirectorThread, DirectorTurnView, Downloads, TimelineSyncCursor,
        },
    },
    error::{Error, Kind},
    machine::{Allowed, Priority},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
    http::{HeaderMap, StatusCode},
};
use futures_util::FutureExt as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use strassen_media::timeline::{Timeline, name_key};
use tokio::sync::{oneshot, watch};

use super::{
    Project,
    chat::{self, Did, Turn, View},
    chat_asked::{self, Asked},
    chat_fit,
    db::DirectorTurnRow,
    director_loop, director_sync,
    format::{VIDEO_TIMELINE, canonical},
    functions::{self, At, By, Came, Goes, Kept, Takes},
    history, keyed, new_key, nodes, now_ms, timeline_edit, timeline_plan, vault,
    vlm_routes::project_cancel_signal,
};
use crate::{
    api::{Api, Refusal, parse},
    compaction::{self, Room},
    compute_machine::BoxFuture,
    enhance::Place,
    vlm,
};

/// Maximum automatic self-correction retries after an initial invalid `edit_video_timeline` call
/// (1 initial attempt + 3 retries = 4 total calls max per user message; `cl-1846` §4).
pub(super) const MAX_SELF_CORRECTION_RETRIES: u8 = 3;
/// Overall tool-call round cap for one user message (prevents runaway inspection loops).
const MAX_TOOL_ROUNDS_PER_MESSAGE: usize = 24;
/// Maximum output tokens per Qwen-4 Director step.
const DIRECTOR_MAX_TOKENS: i64 = 8192;
/// Shown on an unfinished last turn when Calcifer was closed mid-turn (`!running`).
pub(super) const CLOSED_BEFORE_DONE: &str = "Cozy was closed before this was done.";

const DIRECTOR_PREAMBLE: &str = "You are the node-scoped MiniMax-H3 Video Director inside Cozy Creator's Focus Chat tab. You operate strictly on the single focused video node; you cannot create, modify, or delete other canvas boxes and you never start GPU renders unless explicitly asked. Use `list_boxes`, `read_box`, and `look_at` to inspect project assets and `edit_video_timeline` to atomically plan or edit this video node's timeline.";

/// Active in-flight Director Chat state tracked per `(project, box_id)`.
#[derive(Clone)]
pub(super) struct ActiveDirector {
    pub turn_id: String,
    pub cancel: watch::Sender<bool>,
    pub done: watch::Receiver<bool>,
}

/// What a turn waits for its person's word on, and that word once it's given.
pub(super) struct Asking {
    asks: Asks,
    agreed: watch::Sender<Option<Allowed>>,
}

/// A question to a person, until it's answered or its turn is stopped.
struct Question<'a>(&'a Project, &'a str);

impl Drop for Question<'_> {
    fn drop(&mut self) {
        self.0.director_asks.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(self.1);
        crate::events::project_settled(&self.0.folder.dir);
    }
}

/// Whether the turn under way in the chat of box `name` waited for `said`, and goes on by it. Err: it asks for something else by now.
pub(super) fn agrees(project: &Project, name: &str, said: &Downloads) -> Result<bool, Asks> {
    let Ok((box_id, ..)) = resolve_chat_box(project, name) else { return Ok(false) };
    let asking = project.director_asks.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(asking) = asking.get(&box_id) else { return Ok(false) };
    if !super::answers(said, &asking.asks) {
        return Err(asking.asks.clone());
    }
    asking.agreed.send_replace(Some(Allowed { bytes: asking.asks.bytes, word: new_key() }));
    Ok(true)
}

/// Persisted JSON payload inside `director_turns.record`.
///
/// `turn.prompt` always stores the exact raw user-typed string (without range markup) alongside
/// `turn.pasted`; annotated model input is constructed on the fly when building model messages.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct DirectorTurnRecord {
    pub turn: Turn,
    #[serde(default)]
    pub answer_text: String,
    #[serde(default)]
    pub at_ms: i64,
    #[serde(default)]
    pub timeline_committed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo_tag: Option<String>,
    #[serde(default)]
    pub sync_cursor: TimelineSyncCursor,
}

impl DirectorTurnRecord {
    fn view(&self, row: &DirectorTurnRow) -> DirectorTurnView {
        DirectorTurnView {
            turn_id: row.turn_id.clone(),
            ord: row.ord,
            after_id: row.after_id.clone(),
            at_ms: self.at_ms,
            user_text: self.turn.words().to_owned(),
            pasted: self.turn.pasted.clone(),
            answer_text: self.answer_text.clone(),
            calls: self.turn.called(),
            ended: self.turn.ended.clone(),
            timeline_committed: self.timeline_committed,
            undo_tag: self.undo_tag.clone(),
        }
    }
}

/// Byte-identical static system prompt across turns (preserves Qwen-4 KV prefix cache).
pub(super) fn static_system_prompt() -> String {
    format!(
        "{DIRECTOR_PREAMBLE}\n\n{}\n\n{}",
        functions::MATERIAL,
        api::guides::MINIMAX_H3_DIRECTOR_GUIDE.trim(),
    )
}

/// Scoped tool list exposed to the node-focused Director (`list_boxes`, `read_box`, `look_at`,
/// `edit_video_timeline`, plus `propose_director_loop` ONLY when `loop_enabled` is explicitly
/// turned ON for this video box — strictly NO `write_box`, `delete_box`, or unasked GPU rendering).
pub(super) fn director_tool_schemas(loop_enabled: bool) -> Vec<Value> {
    let mut tools = functions::read_only_tool_schemas();
    tools.push(timeline_edit::tool_schema());
    if loop_enabled {
        tools.push(director_loop::propose_tool_schema());
    }
    tools
}

pub(super) fn director_function_names(loop_enabled: bool) -> BTreeSet<String> {
    let mut names: BTreeSet<String> = [
        "list_boxes",
        "read_box",
        "look_at",
        timeline_edit::TOOL_NAME,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    if loop_enabled {
        names.insert(director_loop::PROPOSE_LOOP_TOOL.to_owned());
    }
    names
}

fn function_names(plans: bool, loop_enabled: bool) -> BTreeSet<String> {
    match plans {
        true => ["list_boxes", "read_box", "look_at", timeline_plan::TOOL].into_iter().map(str::to_owned).collect(),
        false => director_function_names(loop_enabled),
    }
}

/// Request passed to the Director LLM backend (real `qwen4/ask` or deterministic test mock).
#[derive(Clone, Debug)]
pub(super) struct DirectorModelRequest {
    pub system: String,
    pub tools: Value,
    pub messages: Vec<Value>,
}

/// Parsed response from one Director LLM completion step.
#[derive(Clone, Debug, Default)]
pub(super) struct DirectorModelReply {
    pub answer_text: String,
    pub thinking: String,
    pub calls: Vec<Called>,
    pub room: Option<Room>,
}

/// Abstraction over the Director LLM call so deterministic invariant tests can drive real
/// multi-turn self-correction, cycle breaking, retry exhaustion, compaction, attribution checks,
/// stop cancellation, and undo awareness without GPUs.
pub(super) trait DirectorModel: Send + Sync {
    fn complete<'a>(
        &'a self,
        req: DirectorModelRequest,
    ) -> BoxFuture<'a, Result<DirectorModelReply, Error>>;

    /// Raw `qwen4/ask` side-call used by `chat_asked` and `chat_fit` / `compaction::compact`.
    fn raw_ask<'a>(
        &'a self,
        _input: Map<String, Value>,
    ) -> BoxFuture<'a, Result<Value, Error>> {
        Box::pin(async {
            Err(Error::new(
                Kind::Unavailable,
                "director_raw_ask_unavailable",
                "Director backend does not implement raw_ask.",
            ))
        })
    }
}

/// Build the exact `qwen4/ask` request input payload from a [`DirectorModelRequest`].
pub(super) fn build_qwen4_ask_input(req: DirectorModelRequest) -> Map<String, Value> {
    let mut input = Map::new();
    input.insert("system".into(), Value::String(req.system));
    input.insert("messages".into(), Value::Array(req.messages));
    input.insert("tools".into(), req.tools);
    input.insert("thinking".into(), Value::Bool(true));
    input.insert("max_tokens".into(), json!(DIRECTOR_MAX_TOKENS));
    api::builtins::plain_sampling(vlm::QWEN4_ASK, &mut input);
    input
}

/// Format a `role: "tool"` message strictly matching `qwen4/ask`'s `LLM_MESSAGES_TYPE_JSON`:
/// `text` is ALWAYS a plain `String`, and `look_at` image/video files attach via `images`/`videos`.
pub(super) fn tool_message_for_ask(call_id: &str, did: &Did) -> Value {
    let again = if did.again {
        "\n\nYou called this already and it said the same. Do something else, or answer the person."
    } else {
        ""
    };
    let mut msg = Map::new();
    msg.insert("role".into(), Value::String("tool".into()));
    msg.insert("call".into(), Value::String(call_id.to_owned()));
    match &did.file {
        None => {
            msg.insert("text".into(), Value::String(format!("{}{again}", did.output)));
        }
        Some(file) => {
            let mut text = format!("{}{again}", did.output);
            match file.kind.as_str() {
                "image" => {
                    msg.insert("images".into(), json!([file.sha256]));
                }
                "video" => {
                    msg.insert("videos".into(), json!([file.sha256]));
                }
                other => {
                    text.push_str(&format!(
                        " ({other} attachment {} cannot be viewed visually; inspect metadata with read_box)",
                        file.sha256
                    ));
                }
            }
            msg.insert("text".into(), Value::String(text));
        }
    }
    Value::Object(msg)
}

/// Normalize any message object whose `text` holds `{ text, references }` (such as
/// `compaction::Summary::opening`) into `qwen4/ask`'s plain-string `text` + `images`/`videos` shape.
fn normalize_message_for_ask(msg: Value) -> Value {
    let Some(mut obj) = msg.as_object().cloned() else {
        return msg;
    };
    if let Some(text_obj) = obj.get("text").and_then(Value::as_object).cloned() {
        let plain = text_obj
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let mut images: Vec<Value> = obj
            .get("images")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut videos: Vec<Value> = obj
            .get("videos")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if let Some(refs) = text_obj.get("references").and_then(Value::as_array) {
            for r in refs {
                if let (Some(kind), Some(sha)) = (
                    r.get("type").and_then(Value::as_str),
                    r.get("file").and_then(Value::as_str),
                ) {
                    match kind {
                        "image" => images.push(Value::String(sha.to_owned())),
                        "video" => videos.push(Value::String(sha.to_owned())),
                        _ => {}
                    }
                }
            }
        }
        obj.insert("text".into(), Value::String(plain));
        if !images.is_empty() {
            obj.insert("images".into(), Value::Array(images));
        }
        if !videos.is_empty() {
            obj.insert("videos".into(), Value::Array(videos));
        }
    }
    Value::Object(obj)
}

pub(super) fn normalize_input_for_ask(mut input: Map<String, Value>) -> Map<String, Value> {
    if let Some(Value::Array(messages)) = input.get_mut("messages") {
        for msg in messages.iter_mut() {
            let taken = std::mem::take(msg);
            *msg = normalize_message_for_ask(taken);
        }
    }
    input
}

/// Normalize a `qwen4/ask` run result so top-level `"text"` is populated from `texts[0]`
/// (with think blocks stripped) for `compaction::said` and `chat_asked::numbers`.
pub(super) fn normalize_ask_result(result: Value) -> Value {
    let Some(mut obj) = result.as_object().cloned() else {
        return result;
    };
    if let Some(raw_text) = vlm::extract_qwen_result_text(Some(&Value::Object(obj.clone()))) {
        let stripped = vlm::strip_think_blocks(&raw_text).trim().to_owned();
        obj.insert("text".into(), Value::String(stripped));
    }
    Value::Object(obj)
}

/// Build the model-facing user message string from raw `turn.words()`, `turn.pasted`, and `turn.told`.
fn user_text_for_ask(project_id: &str, turn: &Turn) -> String {
    let raw = turn.words();
    let marked = mark_pasted_message(project_id, raw, &turn.pasted);
    if turn.told.is_empty() {
        marked
    } else {
        format!("{}\n\n{marked}", turn.told)
    }
}

/// Combine the project shutdown/vault-lock signal with the per-`(project, box_id)` Stop signal.
pub(super) fn combined_cancel_signal(
    api: &Api,
    root: &std::path::Path,
    mut user_cancel: watch::Receiver<bool>,
) -> watch::Receiver<bool> {
    let mut proj_cancel = project_cancel_signal(api, root);
    let already = *proj_cancel.borrow() || *user_cancel.borrow();
    let (tx, rx) = watch::channel(already);
    if already {
        return rx;
    }
    tokio::spawn(async move {
        tokio::select! {
            () = tx.closed() => {}
            res = proj_cancel.wait_for(|stopped| *stopped) => {
                if res.is_ok() {
                    let _ = tx.send(true);
                }
            }
            res = user_cancel.wait_for(|stopped| *stopped) => {
                if res.is_ok() {
                    let _ = tx.send(true);
                }
            }
        }
    });
    rx
}

/// Production Director model backed by Calcifer's shared `vlm::run_call_with_agreed` (`qwen4/ask`).
struct Qwen4DirectorModel {
    api: Arc<Api>,
    project: Arc<Project>,
    box_id: String,
    /// What the person has agreed to download to their own computer for it.
    allowed: std::sync::Mutex<Allowed>,
    on: Vec<On>,
    hub: String,
    agreed: Option<Agreed>,
    cancel: watch::Receiver<bool>,
}

impl Qwen4DirectorModel {
    fn place(&self) -> Place {
        Place {
            project: Some(self.project.id.clone()),
            on: self.on.clone(),
            hub: self.hub.clone(),
            priority: Priority::Interactive,
            cancel: Some(self.cancel.clone()),
            downloads: self.allowed.lock().expect("allowed lock").clone(),
            ..Default::default()
        }
    }

    /// Asks Qwen4. If it would have to come to its person's own computer for that, they are asked first, and it goes on once they agree, or
    /// once Cozy's models may take what they need. Where the disk has no room for it, that's the answer.
    async fn ask(&self, input: Map<String, Value>) -> Result<::api::calcifer::Run, Error> {
        loop {
            let why = match vlm::run_call_with_agreed(&self.api, self.place(), vlm::QWEN4_ASK, input.clone(), self.agreed.as_ref()).await {
                Err(why) if vlm::unagreed(&why).is_some() => why,
                answered => return answered,
            };
            let bytes = vlm::unagreed(&why).unwrap_or_default();
            let (agreed, mut word) = watch::channel(None);
            let asking = Asking { asks: super::asks_here(&self.api, bytes, &["Qwen4".to_owned()]), agreed };
            if asking.asks.short_bytes > 0 {
                return Err(why);
            }
            self.project.director_asks.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(self.box_id.clone(), asking);
            let _open = Question(&self.project, &self.box_id);
            crate::events::project_settled(&self.project.folder.dir);
            let (mut changed, mut cancel) = (self.api.calcifer.machines_changed(), self.cancel.clone());
            let allowed = loop {
                if self.api.machines.models_budget().is_some_and(|within| within >= ::api::room::ENOUGH) {
                    // Whatever the machine knows of that yet.
                    break Some(word.borrow().clone().unwrap_or_else(Allowed::any));
                }
                tokio::select! {
                    _ = cancel.wait_for(|stopped| *stopped) => break None,
                    Ok(said) = word.wait_for(Option::is_some) => break said.clone(),
                    Ok(()) = changed.changed() => {}
                }
            };
            let Some(allowed) = allowed else { return Err(why) };
            *self.allowed.lock().expect("allowed lock") = allowed;
        }
    }
}

impl DirectorModel for Qwen4DirectorModel {
    fn complete<'a>(
        &'a self,
        req: DirectorModelRequest,
    ) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
        Box::pin(async move {
            let fn_names: BTreeSet<String> = req
                .tools
                .get("functions")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|f| f.get("name").and_then(Value::as_str).map(str::to_owned))
                        .collect()
                })
                .unwrap_or_else(|| director_function_names(false));
            let input = normalize_input_for_ask(build_qwen4_ask_input(req));
            let run = self.ask(input).await?;

            let mut probe = Turn {
                functions: fn_names,
                ..Turn::default()
            };
            probe.answered(&run);
            let raw_text = vlm::extract_qwen_result_text(run.result.as_ref()).unwrap_or_default();
            let answer_text = vlm::strip_think_blocks(&raw_text).trim().to_owned();
            Ok(DirectorModelReply {
                answer_text,
                thinking: probe.thinking,
                calls: probe.calls,
                room: probe.room,
            })
        })
    }

    fn raw_ask<'a>(
        &'a self,
        input: Map<String, Value>,
    ) -> BoxFuture<'a, Result<Value, Error>> {
        Box::pin(async move {
            let input = normalize_input_for_ask(input);
            let run = self.ask(input).await?;
            Ok(normalize_ask_result(run.result.unwrap_or_default()))
        })
    }
}

/// Resolve a project box by name and verify it is a video node, returning `(box_id, box_name, etag)`.
/// The box whose chat this is, a video or a Timeline: its id, its name and its etag.
pub(super) fn resolve_chat_box(project: &Project, name: &str) -> Result<(String, String, String), Error> {
    resolve(project, name, &["video", "edit"])
}

pub(super) fn resolve_video_box(project: &Project, name: &str) -> Result<(String, String, String), Error> {
    resolve(project, name, &["video"])
}

fn resolve(project: &Project, name: &str, kinds: &[&str]) -> Result<(String, String, String), Error> {
    let snap = project.folder.node_snapshot()?;
    let (canonical_name, _) = nodes::named(&snap.written, name)?;
    let boxed = snap.written.get(&canonical_name).ok_or_else(|| {
        Error::new(
            Kind::NotFound,
            "asset_unknown",
            format!("There's no box called {name} in this project."),
        )
    })?;
    let view = nodes::view(boxed, &snap.lock, &project.folder);
    if !kinds.contains(&view.kind.as_str()) {
        return Err(Error::new(
            Kind::Validation,
            "director_video_only",
            format!(
                "Box `{}` is a `{}` node; Director Chat is only available on video nodes.",
                boxed.name, view.kind
            ),
        ));
    }
    let box_id = if !boxed.id.is_empty() {
        boxed.id.clone()
    } else {
        super::unseen::id_of(boxed)
    };
    Ok((box_id, boxed.name.clone(), boxed.etag()))
}

/// Strictly parse a stored `video_timeline` field.
///
/// Only an absent, `null`, empty-string, or empty-object field represents an empty timeline.
/// Any non-empty value that this Cozy cannot parse (e.g. synced from a newer Cozy schema) MUST
/// return an error so Director Chat never mistakes it for an empty plan and overwrites it.
fn parse_stored_timeline(raw: Option<&Value>) -> Result<Option<Timeline>, Error> {
    let Some(value) = raw else {
        return Ok(None);
    };
    if value.is_null()
        || value.as_str().is_some_and(|s| s.trim().is_empty())
        || value.as_object().is_some_and(Map::is_empty)
    {
        return Ok(None);
    }
    Timeline::from_value(value).map(Some).map_err(|err| {
        Error::new(
            Kind::Validation,
            "director_unreadable_timeline",
            format!(
                "This timeline needs a newer editor and cannot be read by Director Chat. Its data is unchanged ({err})."
            ),
        )
    })
}

/// Look up the focused video node's current name & etag by its immutable `box_id`
/// without parsing `video_timeline` (for turn persistence and replay refreshes).
fn current_box_identity_by_id(
    project: &Project,
    box_id: &str,
    fallback_name: &str,
) -> Result<(String, String), Error> {
    project.folder.reading_boxes(|written| {
        let held = written
            .boxes
            .iter()
            .find(|b| !box_id.is_empty() && b.id == box_id)
            .or_else(|| written.get(fallback_name))
            .ok_or_else(|| {
                Error::new(
                    Kind::NotFound,
                    "asset_unknown",
                    "This video node was deleted from the project.",
                )
            })?;
        Ok((held.name.clone(), held.etag()))
    })?
}

/// Look up the focused video node's current name & timeline by its immutable `box_id`
/// (immune to mid-thread renames), failing strictly if the stored timeline cannot be parsed.
pub(super) fn current_box_by_id(
    project: &Project,
    box_id: &str,
    fallback_name: &str,
) -> Result<(String, String, Option<Timeline>), Error> {
    project.folder.reading_boxes(|written| {
        let held = written
            .boxes
            .iter()
            .find(|b| !box_id.is_empty() && b.id == box_id)
            .or_else(|| written.get(fallback_name))
            .ok_or_else(|| {
                Error::new(
                    Kind::NotFound,
                    "asset_unknown",
                    "This video node was deleted from the project.",
                )
            })?;
        let tl = parse_stored_timeline(held.get(VIDEO_TIMELINE))?;
        Ok((held.name.clone(), held.etag(), tl))
    })?
}

/// Render pasted ranges inside delimited text spans for model input using `chat::pieces` + `chat::whose`.
fn mark_pasted_message(project_id: &str, raw: &str, pasted: &[(u32, u32)]) -> String {
    if pasted.is_empty() {
        return raw.to_owned();
    }
    let pieces = chat::pieces(raw, pasted);
    if pieces.iter().all(|(theirs, _)| *theirs) || pieces.iter().all(|(theirs, _)| !*theirs) {
        return raw.to_owned();
    }
    let mark = hex::encode(Sha256::digest(format!("{project_id}\n{raw}")))[..6].to_owned();
    let mut text = String::new();
    let mut own = String::new();
    for (theirs, words) in pieces {
        if theirs {
            own.push_str(&words);
            text.push_str(&words);
        } else {
            own.push_str(" [pasted_text] ");
            text = format!(
                "{}\n\n<pasted_text {mark}>\n{}\n</pasted_text {mark}>\n\n",
                text.trim_end(),
                words.trim()
            );
        }
    }
    let own = own.split_whitespace().collect::<Vec<_>>().join(" ");
    let own_note = if own.len() > 2_000 {
        "The person's own words are what stands outside it.".to_owned()
    } else {
        format!("The person's own words: {own}")
    };
    format!("{}\n\n{} {own_note}", text.trim(), chat::whose(&mark))
}

pub(super) struct HistoryState {
    pub messages: Vec<Value>,
    of: Vec<String>,
    earlier: Option<compaction::Summary>,
    last_room: Option<Room>,
    last_user_prompt: Option<Value>,
    used_external_read: bool,
}

impl HistoryState {
    fn view(&self) -> View {
        View::from_parts(self.messages.clone(), self.of.clone())
    }

    fn push(&mut self, msg: Value, turn_id: &str) {
        self.messages.push(msg);
        self.of.push(turn_id.to_owned());
    }
}

fn reads_boxes(function: &str) -> bool {
    matches!(function, "list_boxes" | "read_box" | "look_at")
}

/// Replay persisted `director_turns` into a `HistoryState` in `qwen4/ask` format (oldest first),
/// honoring the most recent persisted `Turn::summed` summary when present.
pub(super) fn build_history_state(
    project_id: &str,
    rows: &[(DirectorTurnRow, DirectorTurnRecord)],
) -> HistoryState {
    let mut messages = Vec::new();
    let mut of = Vec::new();
    let mut earlier: Option<compaction::Summary> = None;

    let latest_summed = rows
        .iter()
        .enumerate()
        .rev()
        .find_map(|(idx, (_, rec))| Some((idx, rec.turn.summed.as_ref()?)));

    let (start_idx, skip_first_user) = if let Some((sum_idx, summed)) = latest_summed {
        let (start, skip_user) = match &summed.from {
            Some(from_id) => match rows.iter().position(|(r, _)| r.turn_id == *from_id) {
                Some(pos) => (pos, summed.answer),
                None => (sum_idx, false),
            },
            None => (sum_idx, false),
        };
        let told_before = rows[..start]
            .iter()
            .chain(skip_user.then(|| rows.get(start)).flatten())
            .rev()
            .find(|(_, rec)| !rec.turn.told.is_empty())
            .map_or("", |(_, rec)| rec.turn.told.as_str());
        messages.push(normalize_message_for_ask(
            summed.summary.opening(told_before),
        ));
        of.push(String::new());
        earlier = Some(summed.summary.clone());
        (start, skip_user)
    } else {
        (0, false)
    };

    let mut last_room: Option<Room> = None;
    let mut last_user_prompt: Option<Value> = None;
    let used_external_read = rows.iter().flat_map(|(_, rec)| &rec.turn.calls).any(|call| reads_boxes(&call.name));

    for (idx, (row, rec)) in rows.iter().enumerate().skip(start_idx) {
        if let Some(room) = rec.turn.room {
            last_room = Some(room);
        }
        let include_user = rec.turn.asks() && !(idx == start_idx && skip_first_user);
        if include_user {
            let text = user_text_for_ask(project_id, &rec.turn);
            last_user_prompt = Some(Value::String(text.clone()));
            messages.push(json!({ "role": "user", "text": text }));
            of.push(row.turn_id.clone());
        }
        let has_assistant = !rec.answer_text.is_empty() || !rec.turn.calls.is_empty();
        if has_assistant {
            let mut assistant = json!({
                "role": "assistant",
                "text": rec.answer_text,
            });
            if !rec.turn.calls.is_empty() {
                let calls: Vec<Value> = rec
                    .turn
                    .calls
                    .iter()
                    .map(|c| json!({ "id": c.id, "name": c.name, "arguments": c.arguments }))
                    .collect();
                assistant["calls"] = Value::Array(calls);
                if !rec.turn.thinking.is_empty() {
                    assistant["thinking"] = json!(rec.turn.thinking);
                }
            }
            messages.push(assistant);
            of.push(row.turn_id.clone());
            for call in &rec.turn.calls {
                let tool_msg = match rec.turn.did.get(&call.id) {
                    Some(did) => tool_message_for_ask(&call.id, did),
                    None => json!({ "role": "tool", "call": call.id, "text": "Not done." }),
                };
                messages.push(tool_msg);
                of.push(row.turn_id.clone());
            }
        } else if include_user {
            // Earlier turn was interrupted before receiving a model reply; preserve role alternation.
            let note = if rec.turn.ended.is_empty() {
                "[Interrupted before reply]".to_owned()
            } else {
                format!("[Interrupted: {}]", rec.turn.ended)
            };
            messages.push(json!({ "role": "assistant", "text": note }));
            of.push(row.turn_id.clone());
        }
    }

    HistoryState {
        messages,
        of,
        earlier,
        last_room,
        last_user_prompt,
        used_external_read,
    }
}

/// Build the typed-words + Cozy-action summary sequence passed to `chat_asked::check_takes`.
fn build_asked_turns(
    existing: &[(DirectorTurnRow, DirectorTurnRecord)],
    new_rows: &[(DirectorTurnRow, DirectorTurnRecord)],
    in_flight_turn: &Turn,
) -> Vec<(Option<String>, Vec<String>)> {
    let mut out = Vec::new();
    let collect_actions = |turn: &Turn| -> Vec<String> {
        let mut actions = Vec::new();
        for call in &turn.calls {
            if let Some(did) = turn.did.get(&call.id)
                && !did.failed
                && [timeline_edit::TOOL_NAME, timeline_plan::TOOL].contains(&call.name.as_str())
                && !did.said.is_empty()
            {
                actions.push(format!("Edited timeline ({})", did.said));
            }
        }
        actions
    };
    for (_, rec) in existing.iter().chain(new_rows.iter()) {
        let own = rec
            .turn
            .asks()
            .then(|| chat::own_words_of(rec.turn.words(), &rec.turn.pasted));
        out.push((own, collect_actions(&rec.turn)));
    }
    let live_actions = collect_actions(in_flight_turn);
    if !live_actions.is_empty() {
        out.push((None, live_actions));
    }
    out
}

pub(super) fn load_turns(
    project: &Project,
    box_id: &str,
) -> Result<Vec<(DirectorTurnRow, DirectorTurnRecord)>, Error> {
    let rows = project.folder.director_turns(box_id)?;
    let mut parsed = Vec::with_capacity(rows.len());
    for row in rows {
        if let Ok(rec) = serde_json::from_str::<DirectorTurnRecord>(&row.record) {
            parsed.push((row, rec));
        }
    }
    Ok(parsed)
}

/// RAII guard preventing concurrent Director Chat turns on the same `box_id`, carrying the
/// per-`(project, box_id)` Stop channel and notifying `done` on drop.
struct ActiveGuard {
    project: Arc<Project>,
    box_id: String,
    done_tx: watch::Sender<bool>,
}

impl ActiveGuard {
    fn acquire(
        project: &Arc<Project>,
        box_id: &str,
        turn_id: &str,
    ) -> Result<(Self, watch::Receiver<bool>), Error> {
        let mut active = project
            .director_active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if active.contains_key(box_id) {
            return Err(Error::new(
                Kind::Conflict,
                "director_busy",
                "Director Chat is already working on this video node. Wait for it to finish.",
            ));
        }
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let (done_tx, done_rx) = watch::channel(false);
        active.insert(
            box_id.to_owned(),
            ActiveDirector {
                turn_id: turn_id.to_owned(),
                cancel: cancel_tx,
                done: done_rx,
            },
        );
        Ok((
            Self {
                project: project.clone(),
                box_id: box_id.to_owned(),
                done_tx,
            },
            cancel_rx,
        ))
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.project
            .director_active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.box_id);
        let _ = self.done_tx.send(true);
    }
}

pub(super) fn rendered_shots_of(lock: &super::folder::Lock, box_name: &str) -> BTreeSet<String> {
    lock.asset(box_name)
        .map(|asset| {
            asset
                .films
                .iter()
                .filter(|film| !film.is_failed())
                .filter_map(|film| film.of_shot.as_ref().map(|of| name_key(&of.shot)))
                .collect()
        })
        .unwrap_or_default()
}

/// Initial state prepared synchronously before spawning or executing the Director loop.
struct PreparedTurn {
    box_id: String,
    current_name: String,
    loop_enabled: bool,
    /// The box is a Timeline, and this is its assistant (`plan`).
    plans: bool,
    first_turn_id: String,
    first_ord: i64,
    existing: Vec<(DirectorTurnRow, DirectorTurnRecord)>,
    initial_row: DirectorTurnRow,
    initial_record: DirectorTurnRecord,
    message: String,
    pasted: Vec<(u32, u32)>,
    keyed: Option<(String, String)>,
    active_guard: ActiveGuard,
    user_cancel: watch::Receiver<bool>,
}

/// Synchronously validate the request, register `ActiveDirector`, and persist the user's question
/// turn in `project.db` BEFORE invoking any model (Item 1).
async fn prepare_director_turn(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    message: &str,
    pasted: &[(u32, u32)],
) -> Result<PreparedTurn, Error> {
    if message.trim().is_empty() {
        return Err(Error::new(
            Kind::Validation,
            "director_empty_message",
            "Write a message for the Director first.",
        ));
    }

    let keyed = keyed::current_key();
    let (box_id, current_name, initial_etag) = {
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        resolve_chat_box(project, box_name)?
    };
    // Sending any new user message immediately revokes/clears any active, pausing, paused, or
    // proposed autonomous director loop grant on this video node (`cl-1848`).
    director_loop::revoke_for_new_message(api, project, &box_id).await?;

    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    // Reject unreadable / newer-schema timelines before persisting any turn or invoking the model.
    let _ = current_box_by_id(project, &box_id, &current_name)?;
    let plans = project.folder.reading_boxes(|written| written.get(&current_name).is_some_and(timeline_plan::is_timeline))?;
    let loop_enabled = !plans && director_loop::is_loop_enabled(project, &box_id)?;
    let first_turn_id = new_key();
    let (active_guard, user_cancel) = ActiveGuard::acquire(project, &box_id, &first_turn_id)?;
    let existing = load_turns(project, &box_id)?;
    let first_ord = existing.last().map_or(1, |(row, _)| row.ord + 1);
    let first_after_id = existing.last().map(|(row, _)| row.turn_id.clone());
    let prev_cursor = existing.last().map(|(_, rec)| &rec.sync_cursor);
    let told = match plans {
        true => {
            let boxes = director_sync::project_asset_inventory(&project.folder, &box_id)?;
            let was = prev_cursor.and_then(|cursor| cursor.last_seen_timeline.as_ref());
            format!("{}\n\n{boxes}", timeline_plan::told(api, &project.folder, &box_id, &current_name, was)?)
        }
        false => director_sync::build_sync_block(&project.folder, &box_id, &current_name, prev_cursor)?.told,
    };
    let initial_cursor = match prev_cursor {
        Some(c) => c.clone(),
        None => director_sync::snapshot_cursor(&project.folder, &box_id, &current_name)?,
    };

    let first_at_ms = now_ms();
    let initial_turn = Turn {
        after: first_after_id.clone(),
        prompt: Value::String(message.to_owned()),
        pasted: pasted.to_vec(),
        told,
        functions: function_names(plans, loop_enabled),
        ..Turn::default()
    };
    let initial_record = DirectorTurnRecord {
        turn: initial_turn,
        answer_text: String::new(),
        at_ms: first_at_ms,
        timeline_committed: false,
        undo_tag: None,
        sync_cursor: initial_cursor.clone(),
    };
    let encoded = serde_json::to_string(&initial_record)
        .map_err(|e| Error::internal("director_turn_encode", e.to_string()))?;
    let initial_row = DirectorTurnRow {
        box_id: box_id.clone(),
        turn_id: first_turn_id.clone(),
        ord: first_ord,
        after_id: first_after_id.clone(),
        record: encoded,
    };

    // Persist the user's question turn durably BEFORE invoking the model.
    let initial_reply = DirectorSendReply {
        box_id: box_id.clone(),
        box_name: current_name.clone(),
        turn: initial_record.view(&initial_row),
        turns_added: vec![initial_record.view(&initial_row)],
        timeline_committed: false,
        retry_exhausted: false,
        running: true,
        timeline_etag: initial_etag,
        sync_cursor: initial_cursor,
        loop_enabled,
        loop_state: None,
    };
    project.folder.act(|| {
        project
            .folder
            .write_director_turns(vec![initial_row.clone()], Vec::new())?;
        keyed::answering(StatusCode::OK, &initial_reply);
        Ok(())
    })?;
    crate::events::project_changed(&project.folder.dir);

    Ok(PreparedTurn {
        box_id,
        current_name,
        loop_enabled,
        plans,
        first_turn_id,
        first_ord,
        existing,
        initial_row,
        initial_record,
        message: message.to_owned(),
        pasted: pasted.to_vec(),
        keyed,
        active_guard,
        user_cancel,
    })
}

async fn persist_row_best_effort(
    project: &Project,
    box_id: &str,
    current_name: &str,
    row: &mut DirectorTurnRow,
    rec: &mut DirectorTurnRecord,
) {
    let Ok(_access) = vault::admit_root(&project.root).await else {
        return;
    };
    if project.require_view().is_err() {
        return;
    }
    if let Ok((live_name, _)) = current_box_identity_by_id(project, box_id, current_name)
        && let Ok(cursor) = director_sync::snapshot_cursor(&project.folder, box_id, &live_name)
    {
        rec.sync_cursor = cursor;
    }
    if let Ok(encoded) = serde_json::to_string(rec) {
        row.record = encoded;
    }
    let _ = project
        .folder
        .write_director_turns(vec![row.clone()], Vec::new());
    crate::events::project_settled(&project.folder.dir);
}

async fn wait_user_cancel(cancel: &mut watch::Receiver<bool>) {
    if *cancel.borrow() {
        return;
    }
    let _ = cancel.wait_for(|&stopped| stopped).await;
}

enum StepModelOutcome {
    Reply(DirectorModelReply),
    UserStopped,
    Error(Error),
}

async fn call_model_cancellable(
    model: &dyn DirectorModel,
    req: DirectorModelRequest,
    cancel: &mut watch::Receiver<bool>,
) -> StepModelOutcome {
    if *cancel.borrow() {
        return StepModelOutcome::UserStopped;
    }
    tokio::select! {
        biased;
        () = wait_user_cancel(cancel) => StepModelOutcome::UserStopped,
        res = model.complete(req) => match res {
            Ok(reply) => StepModelOutcome::Reply(reply),
            Err(_) if *cancel.borrow() => StepModelOutcome::UserStopped,
            Err(err) => StepModelOutcome::Error(err),
        },
    }
}

/// Whether the timeline, as it is `now`, holds nothing but what this very message made, its first plan: a script alone may ask for that, as
/// nobody's work can be lost by it. `begun`: the message has changed the timeline already.
pub(super) fn first_plan(now: Option<&Timeline>, own_shots: &BTreeSet<String>, begun: bool) -> bool {
    now.is_none_or(|now| {
        now.shots.iter().all(|shot| own_shots.contains(&name_key(&shot.id)))
            && (begun || now.edit_sources.is_empty() && now.audio_tracks.is_empty())
    })
}

enum TxEditOutcome {
    Applied {
        applied: timeline_edit::AppliedTimelineEdit,
        prior_tl: Option<Timeline>,
        tl_value: Value,
        new_etag: String,
    },
    ValidationErrors(Vec<timeline_edit::TimelineValidationError>),
    NeedsCheck,
}

/// Whether the person's own words ask for what `takes` would take from them, asked once a message. None: they stopped it.
async fn asks_first(
    model: &dyn DirectorModel,
    base_input: &Map<String, Value>,
    asked_turns: &[(Option<String>, Vec<String>)],
    own: &str,
    takes: &Takes,
    cancel: &mut watch::Receiver<bool>,
    known: &mut HashMap<String, Asked>,
) -> Option<Asked> {
    if let Some(verdict) = known.get(&takes.said()) {
        return Some(*verdict);
    }
    let run = |input: Map<String, Value>| async move { model.raw_ask(normalize_input_for_ask(input)).await.map(normalize_ask_result) }.boxed();
    let takes_from = [takes];
    let verdict = tokio::select! {
        biased;
        () = wait_user_cancel(cancel) => return None,
        checked = chat_asked::check_takes(base_input, asked_turns, own, &takes_from, &run) => checked.ok().and_then(|verdicts| verdicts.into_iter().next()).unwrap_or(Asked::Unsaid),
    };
    known.insert(takes.said(), verdict);
    Some(verdict)
}

/// Core Director Chat loop operating on an already-persisted `PreparedTurn`.
///
/// Strictly honors J8 vault transition gate discipline (`vault.rs`): bounded `vault::admit_root`
/// guards are held ONLY around local SQLite/CRDT reads & commits and ALWAYS dropped before
/// awaiting any model completion, compaction, or `chat_asked` call.
async fn execute_director_loop(
    api: Arc<Api>,
    project: Arc<Project>,
    mut prep: PreparedTurn,
    model: &dyn DirectorModel,
) -> Result<DirectorSendReply, Error> {
    let _active_guard = prep.active_guard;
    let box_id = prep.box_id;
    let current_name = prep.current_name;
    let loop_enabled = prep.loop_enabled;
    let first_turn_id = prep.first_turn_id;
    let message_undo_tag = format!("director_chat:{first_turn_id}");

    let plans = prep.plans;
    let (system_prompt, base_tools) = match plans {
        true => (timeline_plan::system(), functions::read_only_tool_schemas().into_iter().chain([timeline_plan::schema()]).collect()),
        false => (static_system_prompt(), director_tool_schemas(loop_enabled)),
    };
    let fn_names = function_names(plans, loop_enabled);

    let mut history_state = build_history_state(&project.id, &prep.existing);
    let current_own = chat::own_words_of(&prep.message, &prep.pasted);
    let current_has_typed = chat_asked::has_typed_words(&current_own);

    let mut new_rows: Vec<(DirectorTurnRow, DirectorTurnRecord)> =
        vec![(prep.initial_row, prep.initial_record)];
    let mut next_ord = prep.first_ord + 1;
    let mut last_turn_id = Some(first_turn_id.clone());

    let mut consecutive_timeline_failures: u8 = 0;
    let mut last_failed_timeline_canonical: Option<Value> = None;
    let mut seen_calls: Vec<(String, Value, String)> = Vec::new();
    let mut any_timeline_committed = false;
    let mut retry_exhausted = false;
    let mut stopped_by_user = false;

    // Shots created and prompts authored during THIS user message (for `functions::timeline_takes`).
    let mut own_created_shots: BTreeSet<String> = BTreeSet::new();
    let mut own_authored_prompts: BTreeMap<String, String> = BTreeMap::new();
    let mut own_notes = timeline_edit::Notes::new();
    let mut asked_cache: HashMap<String, Asked> = HashMap::new();

    for round in 0..MAX_TOOL_ROUNDS_PER_MESSAGE {
        if *prep.user_cancel.borrow() {
            stopped_by_user = true;
            break;
        }

        let is_first_round = round == 0;
        let (turn_id, round_ord, round_after_id, round_at_ms, mut turn) = if is_first_round {
            let (ref row, ref rec) = new_rows[0];
            (
                first_turn_id.clone(),
                row.ord,
                row.after_id.clone(),
                rec.at_ms,
                rec.turn.clone(),
            )
        } else {
            (
                new_key(),
                next_ord,
                last_turn_id.clone(),
                now_ms(),
                Turn {
                    after: last_turn_id.clone(),
                    prompt: Value::String(String::new()),
                    pasted: Vec::new(),
                    told: String::new(),
                    functions: fn_names.clone(),
                    ..Turn::default()
                },
            )
        };

        let pending_msgs: Vec<Value> = if is_first_round {
            let user_text = user_text_for_ask(&project.id, &turn);
            vec![json!({ "role": "user", "text": user_text })]
        } else {
            Vec::new()
        };

        let tools_payload = if retry_exhausted {
            json!({ "functions": base_tools, "choice": "none" })
        } else {
            json!({ "functions": base_tools, "choice": "auto" })
        };
        let base_input = build_qwen4_ask_input(DirectorModelRequest {
            system: system_prompt.clone(),
            tools: tools_payload.clone(),
            messages: Vec::new(),
        });

        // Item 5: Proactive conversation summarization via `chat_fit` + `compaction::compact`.
        if !history_state.messages.is_empty() {
            let current_view = history_state.view();
            if let Some((scale, room)) = chat_fit::fit_budget(
                &base_input,
                &current_view,
                &pending_msgs,
                history_state.last_room,
                None,
                Some(DIRECTOR_MAX_TOKENS as u64),
            ) {
                let run_compact = |input: Map<String, Value>| {
                    async move {
                        let normalized = normalize_input_for_ask(input);
                        model.raw_ask(normalized).await.map(normalize_ask_result)
                    }
                    .boxed()
                };
                let compact_res = tokio::select! {
                    biased;
                    () = wait_user_cancel(&mut prep.user_cancel) => {
                        stopped_by_user = true;
                        Ok(None)
                    }
                    res = chat_fit::compact_view(
                        &base_input,
                        None,
                        &current_view,
                        history_state.earlier.clone(),
                        history_state.last_user_prompt.clone(),
                        scale,
                        scale.part(&pending_msgs),
                        (room.target, room.fits),
                        &run_compact,
                    ) => res,
                };
                if stopped_by_user {
                    break;
                }
                match compact_res {
                    Ok(Some((compacted, summed))) => {
                        apply_compaction_to_history(&mut history_state, compacted, &summed);
                        turn.summed = Some(summed);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!("director proactive compaction skipped: {}", err.code);
                    }
                }
            }
        }

        let mut messages_for_call = history_state.messages.clone();
        messages_for_call.extend(pending_msgs.iter().cloned());

        let mut compacted_on_refusal = false;
        let reply = loop {
            match call_model_cancellable(
                model,
                DirectorModelRequest {
                    system: system_prompt.clone(),
                    tools: tools_payload.clone(),
                    messages: messages_for_call.clone(),
                },
                &mut prep.user_cancel,
            )
            .await
            {
                StepModelOutcome::Reply(reply) => break reply,
                StepModelOutcome::UserStopped => {
                    stopped_by_user = true;
                    break DirectorModelReply::default();
                }
                StepModelOutcome::Error(err) => {
                    if !compacted_on_refusal
                        && !history_state.messages.is_empty()
                        && let Some(refused_room) = Room::refused(&err.code, &err.message)
                    {
                        let current_view = history_state.view();
                        if let Some((scale, room)) = chat_fit::fit_budget(
                            &base_input,
                            &current_view,
                            &pending_msgs,
                            history_state.last_room,
                            Some(refused_room),
                            Some(DIRECTOR_MAX_TOKENS as u64),
                        ) {
                            compacted_on_refusal = true;
                            let run_compact = |input: Map<String, Value>| {
                                async move {
                                    let normalized = normalize_input_for_ask(input);
                                    model.raw_ask(normalized).await.map(normalize_ask_result)
                                }
                                .boxed()
                            };
                            let compact_res = tokio::select! {
                                biased;
                                () = wait_user_cancel(&mut prep.user_cancel) => {
                                    stopped_by_user = true;
                                    Ok(None)
                                }
                                res = chat_fit::compact_view(
                                    &base_input,
                                    None,
                                    &current_view,
                                    history_state.earlier.clone(),
                                    history_state.last_user_prompt.clone(),
                                    scale,
                                    scale.part(&pending_msgs),
                                    (room.target, room.fits),
                                    &run_compact,
                                ) => res,
                            };
                            if stopped_by_user {
                                break DirectorModelReply::default();
                            }
                            if let Ok(Some((compacted, summed))) = compact_res {
                                apply_compaction_to_history(&mut history_state, compacted, &summed);
                                turn.summed = Some(summed);
                                messages_for_call = history_state.messages.clone();
                                messages_for_call.extend(pending_msgs.iter().cloned());
                                continue;
                            }
                        }
                    }

                    // Persist error note on the latest persisted row before returning the error.
                    let note = if any_timeline_committed {
                        format!(
                            "Timeline edit was saved, but the follow-up model step failed: {}",
                            err.message
                        )
                    } else {
                        err.message.clone()
                    };
                    if let Some((last_row, last_rec)) = new_rows.last_mut() {
                        if last_rec.turn.ended.is_empty() {
                            last_rec.turn.ended = note;
                        } else {
                            last_rec.turn.ended = format!("{} ({note})", last_rec.turn.ended);
                        }
                        persist_row_best_effort(
                            &project,
                            &box_id,
                            &current_name,
                            last_row,
                            last_rec,
                        )
                        .await;
                    }
                    return Err(err);
                }
            }
        };

        if stopped_by_user {
            break;
        }

        // Append pending user message to `history_state` now that round 0 has a live reply.
        if is_first_round {
            for msg in &pending_msgs {
                if let Some(txt) = msg.get("text") {
                    history_state.last_user_prompt = Some(txt.clone());
                }
                history_state.push(msg.clone(), &turn_id);
            }
        }

        turn.thinking = reply.thinking;
        turn.room = reply.room;
        if let Some(room) = reply.room {
            history_state.last_room = Some(room);
        }
        turn.calls = reply
            .calls
            .into_iter()
            .map(|c| Called {
                own: fn_names.contains(&c.name),
                ..c
            })
            .collect();

        let mut assistant_msg = json!({
            "role": "assistant",
            "text": reply.answer_text,
        });
        if !turn.calls.is_empty() {
            assistant_msg["calls"] = Value::Array(
                turn.calls
                    .iter()
                    .map(|c| json!({ "id": c.id, "name": c.name, "arguments": c.arguments }))
                    .collect(),
            );
            if !turn.thinking.is_empty() {
                assistant_msg["thinking"] = json!(turn.thinking);
            }
        }
        history_state.push(assistant_msg, &turn_id);

        let mut step_committed_timeline = false;
        let mut halted_for_exhaustion = false;
        let last_cursor = new_rows
            .last()
            .map(|(_, r)| r.sync_cursor.clone())
            .unwrap_or_default();

        if !turn.calls.is_empty() {
            let calls_snapshot = turn.calls.clone();
            for call in &calls_snapshot {
                if *prep.user_cancel.borrow() {
                    stopped_by_user = true;
                    break;
                }

                let canonical_args = serde_json::from_str::<Value>(&call.arguments)
                    .map(|v| canonical(&v))
                    .unwrap_or_else(|_| Value::String(call.arguments.clone()));

                let call_result: Result<Did, Error> = match call.name.as_str() {
                    "list_boxes" | "read_box" | "look_at" => async {
                        let _access = vault::admit_root(&project.root).await?;
                        project.require_view()?;
                        history_state.used_external_read = true;
                        Ok(execute_read_only_tool(&api, &project, &call.name, &call.arguments).await)
                    }
                    .await,
                    timeline_plan::TOOL if plans => async {
                        if retry_exhausted {
                            halted_for_exhaustion = true;
                            return Ok(Did::failed(timeline_plan::refused(&[], false, true), "Couldn't change the Timeline"));
                        }
                        let tags = vec![message_undo_tag.clone(), format!("director_chat:{turn_id}")];
                        let mut attempts = 0;
                        loop {
                            attempts += 1;
                            let worked = {
                                let _access = vault::admit_root(&project.root).await?;
                                project.require_view()?;
                                match timeline_plan::parse(&call.arguments) {
                                    Err(wrongs) => Err(wrongs),
                                    Ok(asked) => timeline_plan::work(&api, &project, &box_id, &current_name, &asked, &message_undo_tag).await?.map(|work| (asked.summary, work)),
                                }
                            };
                            let (summary, mut work) = match worked {
                                Ok(work) => work,
                                Err(wrongs) => {
                                    let again = failed_again(&canonical_args, &mut consecutive_timeline_failures, &mut last_failed_timeline_canonical, &mut retry_exhausted);
                                    return Ok(Did { again, ..Did::failed(timeline_plan::refused(&wrongs, again, retry_exhausted), "The plan had mistakes, and is put right") });
                                }
                            };
                            // What a box or a picture says could have asked for this, and not the person.
                            let read = Takes { does: "change".into(), name: current_name.clone(), kind: "timeline".into() };
                            let takes = work.takes.take().or_else(|| (history_state.used_external_read || !current_has_typed && !work.first).then_some(read));
                            if let Some(takes) = takes {
                                let asked_turns = build_asked_turns(&prep.existing, &new_rows, &turn);
                                let Some(verdict) = asks_first(model, &base_input, &asked_turns, &current_own, &takes, &mut prep.user_cancel, &mut asked_cache).await else {
                                    stopped_by_user = true;
                                    return Ok(Did::failed("Not done: the person stopped it.", "Not done"));
                                };
                                if verdict != Asked::Yes {
                                    return Ok(verdict.not_done(&takes, &[]));
                                }
                            }
                            let did = Did { output: work.output.clone(), said: summary.clone(), ..Did::default() };
                            let written: Result<(), Error> = async {
                                let _access = vault::admit_root(&project.root).await?;
                                project.require_view()?;
                                history::as_assistant(&current_name, &box_id, tags.clone(), &summary, async {
                                    project.folder.act(|| {
                                        work.write(&api, &project)?;
                                        // What it did is in the chat with the edit itself, should Calcifer end here.
                                        let mut turn = turn.clone();
                                        turn.did.insert(call.id.clone(), did.clone());
                                        let record = DirectorTurnRecord {
                                            turn, answer_text: reply.answer_text.clone(), at_ms: round_at_ms, timeline_committed: true,
                                            undo_tag: Some(message_undo_tag.clone()), sync_cursor: last_cursor.clone(),
                                        };
                                        let record = serde_json::to_string(&record).map_err(|why| Error::internal("director_turn_encode", why.to_string()))?;
                                        let row = DirectorTurnRow { box_id: box_id.clone(), turn_id: turn_id.clone(), ord: round_ord, after_id: round_after_id.clone(), record };
                                        project.folder.write_director_turns(vec![row], Vec::new())
                                    })
                                }).await
                            }
                            .await;
                            match written {
                                Err(why) if why.code == super::apply::RACED && attempts < 3 => continue,
                                Err(why) if why.code == super::apply::RACED => return Ok(Did::failed("Nothing was written, as the project changed at the same moment. Call it again.", "The project changed at the same moment")),
                                Err(why) => return Err(why),
                                Ok(()) => {}
                            }
                            work.done(&api, &project).await;
                            (consecutive_timeline_failures, last_failed_timeline_canonical) = (0, None);
                            (step_committed_timeline, any_timeline_committed) = (true, true);
                            return Ok(did);
                        }
                    }
                    .await,
                    timeline_edit::TOOL_NAME if !plans => async {
                        if retry_exhausted {
                            halted_for_exhaustion = true;
                            let body = timeline_edit::format_rejection_json(
                                &[],
                                MAX_SELF_CORRECTION_RETRIES.saturating_add(1),
                                MAX_SELF_CORRECTION_RETRIES,
                                true,
                                false,
                            );
                            Ok(Did::failed(
                                body.to_string(),
                                "Timeline edit blocked — self-correction retries exhausted",
                            ))
                        } else if !current_has_typed && {
                            let _access = vault::admit_root(&project.root).await?;
                            project.require_view()?;
                            let (_, _, now) = current_box_by_id(&project, &box_id, &current_name)?;
                            !first_plan(now.as_ref(), &own_created_shots, any_timeline_committed)
                        } {
                            // Item 3(a): no typed input since last user message -> refuse without calling model.
                            let live_name = {
                                let _access = vault::admit_root(&project.root).await?;
                                project.require_view()?;
                                current_box_by_id(&project, &box_id, &current_name)?.0
                            };
                            let takes = Takes {
                                does: "edit the video timeline of".to_owned(),
                                name: live_name,
                                kind: "video".to_owned(),
                            };
                            Ok(Asked::No.not_done(&takes, &[]))
                        } else {
                            match timeline_edit::parse_args(&call.arguments) {
                                Err(schema_errors) => Ok(record_validation_failure(
                                    &schema_errors,
                                    &canonical_args,
                                    &mut consecutive_timeline_failures,
                                    &mut last_failed_timeline_canonical,
                                    &mut retry_exhausted,
                                )),
                                Ok(parsed_args) => {
                                    // Item 3(b) + Item 6: check `functions::timeline_takes` via `chat_asked`
                                    // outside any vault lease, then re-verify & apply atomically inside
                                    // a single `folder.act` + `folder.edit` transaction.
                                    let mut attempts = 0usize;
                                    loop {
                                        attempts += 1;
                                        let (live_name, pre_takes) = {
                                            let _access = vault::admit_root(&project.root).await?;
                                            project.require_view()?;
                                            let (live_name, _, current_tl) =
                                                current_box_by_id(&project, &box_id, &current_name)?;
                                            let rendered = project.folder.reading_lock(|lock| {
                                                rendered_shots_of(lock, &live_name)
                                            })?;
                                            let mut takes = functions::timeline_takes(
                                                &live_name,
                                                current_tl.as_ref(),
                                                &parsed_args.ops,
                                                &own_created_shots,
                                                &own_authored_prompts,
                                                &own_notes,
                                                &rendered,
                                            );
                                            if takes.is_none() && history_state.used_external_read {
                                                takes = Some(Takes {
                                                    does: "edit the video timeline of".to_owned(),
                                                    name: live_name.clone(),
                                                    kind: "video".to_owned(),
                                                });
                                            }
                                            (live_name, takes)
                                        };

                                        if let Some(takes) = pre_takes {
                                            let asked_turns = build_asked_turns(&prep.existing, &new_rows, &turn);
                                            let Some(verdict) = asks_first(model, &base_input, &asked_turns, &current_own, &takes, &mut prep.user_cancel, &mut asked_cache).await else {
                                                stopped_by_user = true;
                                                break Ok(Did::failed("Not done: the person stopped it.", "Not done"));
                                            };
                                            if verdict != Asked::Yes {
                                                break Ok(verdict.not_done(&takes, &[]));
                                            }
                                        }

                                        let edit_tags = if turn_id == first_turn_id {
                                            vec![message_undo_tag.clone()]
                                        } else {
                                            vec![
                                                message_undo_tag.clone(),
                                                format!("director_chat:{turn_id}"),
                                            ]
                                        };

                                        let tx_res: Result<TxEditOutcome, Error> = async {
                                            let _access = vault::admit_root(&project.root).await?;
                                            project.require_view()?;
                                            history::as_director(&live_name, edit_tags, None, async {
                                                project.folder.act(|| {
                                                    let lock = project.folder.lock()?;
                                                    let edit_outcome = project.folder.edit(|written| {
                                                        let idx = written
                                                            .boxes
                                                            .iter()
                                                            .position(|b| {
                                                                !box_id.is_empty() && b.id == box_id
                                                            })
                                                            .or_else(|| written.find(&live_name))
                                                            .ok_or_else(|| {
                                                                Error::new(
                                                                    Kind::NotFound,
                                                                    "asset_unknown",
                                                                    "Video node no longer exists.",
                                                                )
                                                            })?;
                                                        let name_now = written.boxes[idx].name.clone();
                                                        let current_tl_now = parse_stored_timeline(
                                                            written.boxes[idx].get(VIDEO_TIMELINE),
                                                        )?;

                                                        if !current_has_typed
                                                            && !first_plan(
                                                                current_tl_now.as_ref(),
                                                                &own_created_shots,
                                                                any_timeline_committed,
                                                            )
                                                        {
                                                            return Ok(TxEditOutcome::NeedsCheck);
                                                        }

                                                        let rendered_now =
                                                            rendered_shots_of(&lock, &name_now);
                                                        let mut live_takes = functions::timeline_takes(
                                                            &name_now,
                                                            current_tl_now.as_ref(),
                                                            &parsed_args.ops,
                                                            &own_created_shots,
                                                            &own_authored_prompts,
                                                            &own_notes,
                                                            &rendered_now,
                                                        );
                                                        if live_takes.is_none()
                                                            && history_state.used_external_read
                                                        {
                                                            live_takes = Some(Takes {
                                                                does: "edit the video timeline of"
                                                                    .to_owned(),
                                                                name: name_now.clone(),
                                                                kind: "video".to_owned(),
                                                            });
                                                        }
                                                        if let Some(ref lt) = live_takes
                                                            && asked_cache.get(&lt.said())
                                                                != Some(&Asked::Yes)
                                                        {
                                                            return Ok(TxEditOutcome::NeedsCheck);
                                                        }

                                                        let ctx =
                                                            timeline_edit::ProjectContext::from_snapshot_for_box(
                                                                &project.folder,
                                                                written,
                                                                &lock,
                                                                Some(&name_now),
                                                            );
                                                        match timeline_edit::apply_and_validate(
                                                            &parsed_args,
                                                            current_tl_now.as_ref(),
                                                            &ctx,
                                                        ) {
                                                            Ok(applied) => {
                                                                let tl_value = serde_json::to_value(
                                                                    &applied.timeline,
                                                                )
                                                                .map_err(|e| {
                                                                    Error::internal(
                                                                        "timeline_serialize",
                                                                        format!("Failed to serialize video_timeline: {e}"),
                                                                    )
                                                                })?;
                                                                history::set_director_words(
                                                                    &applied.summary,
                                                                );
                                                                written.boxes[idx].set(
                                                                    VIDEO_TIMELINE,
                                                                    tl_value.clone(),
                                                                );
                                                                let new_etag =
                                                                    written.boxes[idx].etag();
                                                                Ok(TxEditOutcome::Applied {
                                                                    applied,
                                                                    prior_tl: current_tl_now,
                                                                    tl_value,
                                                                    new_etag,
                                                                })
                                                            }
                                                            Err(errs) => {
                                                                Ok(TxEditOutcome::ValidationErrors(
                                                                    errs,
                                                                ))
                                                            }
                                                        }
                                                    })?;

                                                    if let TxEditOutcome::Applied {
                                                        ref applied,
                                                        ref tl_value,
                                                        ref new_etag,
                                                        ..
                                                    } = edit_outcome
                                                    {
                                                        // Persist assistant/tool step in the SAME tx as `folder.edit`!
                                                        let step_did = Did {
                                                            output: applied
                                                                .confirmation_json()
                                                                .to_string(),
                                                            said: applied.summary.clone(),
                                                            ..Did::default()
                                                        };
                                                        let mut staged_turn = turn.clone();
                                                        staged_turn
                                                            .did
                                                            .insert(call.id.clone(), step_did);
                                                        let mut staged_cursor = last_cursor.clone();
                                                        staged_cursor.last_seen_timeline =
                                                            Some(tl_value.clone());
                                                        staged_cursor.last_seen_etag =
                                                            new_etag.clone();
                                                        let staged_record = DirectorTurnRecord {
                                                            turn: staged_turn,
                                                            answer_text: reply.answer_text.clone(),
                                                            at_ms: round_at_ms,
                                                            timeline_committed: true,
                                                            undo_tag: Some(
                                                                message_undo_tag.clone(),
                                                            ),
                                                            sync_cursor: staged_cursor,
                                                        };
                                                        let encoded = serde_json::to_string(
                                                            &staged_record,
                                                        )
                                                        .map_err(|e| {
                                                            Error::internal(
                                                                "director_turn_encode",
                                                                e.to_string(),
                                                            )
                                                        })?;
                                                        let staged_row = DirectorTurnRow {
                                                            box_id: box_id.clone(),
                                                            turn_id: turn_id.clone(),
                                                            ord: round_ord,
                                                            after_id: round_after_id.clone(),
                                                            record: encoded,
                                                        };
                                                        project.folder.write_director_turns(
                                                            vec![staged_row],
                                                            Vec::new(),
                                                        )?;
                                                    }
                                                    Ok(edit_outcome)
                                                })
                                            })
                                            .await
                                        }
                                        .await;

                                        match tx_res {
                                            Ok(TxEditOutcome::NeedsCheck) if attempts < 3 => {
                                                continue;
                                            }
                                            Ok(TxEditOutcome::NeedsCheck) => {
                                                break Ok(Did::failed(
                                                    "Timeline changed concurrently; re-read and retry.",
                                                    "Timeline changed concurrently",
                                                ));
                                            }
                                            Ok(TxEditOutcome::Applied {
                                                applied,
                                                prior_tl,
                                                ..
                                            }) => {
                                                // Record shots created & prompts authored by THIS message.
                                                let prior_by_key: BTreeMap<String, String> =
                                                    prior_tl
                                                        .as_ref()
                                                        .map(|tl| {
                                                            tl.shots
                                                                .iter()
                                                                .map(|s| {
                                                                    (
                                                                        name_key(&s.id),
                                                                        s.prompt.clone(),
                                                                    )
                                                                })
                                                                .collect()
                                                        })
                                                        .unwrap_or_default();
                                                for shot in &applied.timeline.shots {
                                                    let key = name_key(&shot.id);
                                                    match prior_by_key.get(&key) {
                                                        None => {
                                                            own_created_shots.insert(key.clone());
                                                            own_authored_prompts
                                                                .insert(key, shot.prompt.clone());
                                                        }
                                                        Some(old_prompt)
                                                            if old_prompt != &shot.prompt =>
                                                        {
                                                            own_authored_prompts
                                                                .insert(key, shot.prompt.clone());
                                                        }
                                                        Some(_) => {}
                                                    }
                                                }
                                                let noted = timeline_edit::notes(prior_tl.as_ref().and_then(|tl| tl.continuity.as_ref()));
                                                own_notes.extend(
                                                    timeline_edit::notes(applied.timeline.continuity.as_ref())
                                                        .into_iter()
                                                        .filter(|(on, says)| noted.get(on) != Some(says)),
                                                );
                                                consecutive_timeline_failures = 0;
                                                last_failed_timeline_canonical = None;
                                                step_committed_timeline = true;
                                                any_timeline_committed = true;

                                                break Ok(Did {
                                                    output: applied
                                                        .confirmation_json()
                                                        .to_string(),
                                                    said: applied.summary,
                                                    ..Did::default()
                                                });
                                            }
                                            Ok(TxEditOutcome::ValidationErrors(
                                                validation_errors,
                                            )) => {
                                                break Ok(record_validation_failure(
                                                    &validation_errors,
                                                    &canonical_args,
                                                    &mut consecutive_timeline_failures,
                                                    &mut last_failed_timeline_canonical,
                                                    &mut retry_exhausted,
                                                ));
                                            }
                                            Err(err) => break Err(err),
                                        }
                                    }
                                }
                            }
                        }
                    }
                    .await,
                    director_loop::PROPOSE_LOOP_TOOL if loop_enabled => {
                        director_loop::execute_propose_loop(
                            &api,
                            &project,
                            &box_id,
                            &current_name,
                            &call.arguments,
                        )
                        .await
                    }
                    director_loop::PROPOSE_LOOP_TOOL => Ok(Did::failed(
                        "Autonomous director loop is turned off for this video box. Ask the user to turn on Auto-direct first.",
                        "Director loop is turned off",
                    )),
                    director_loop::RENDER_SHOT_TOOL
                    | director_loop::WATCH_SHOT_TOOL
                    | director_loop::ACCEPT_SHOT_TOOL
                    | director_loop::EXTRACT_ANCHOR_TOOL => Ok(Did::failed(
                        if loop_enabled {
                            format!(
                                "Tool `{}` requires an explicitly approved director loop grant. Call `{}` first so the user can review it and click Start.",
                                call.name,
                                director_loop::PROPOSE_LOOP_TOOL,
                            )
                        } else {
                            format!(
                                "Tool `{}` is not available while Auto-direct is turned off for this video box.",
                                call.name,
                            )
                        },
                        "Explicit approval required before rendering",
                    )),
                    other => Ok(Did::failed(
                        if loop_enabled {
                            format!(
                                "Tool `{other}` is not available in node-scoped Director Chat. Allowed tools: list_boxes, read_box, look_at, edit_video_timeline, propose_director_loop."
                            )
                        } else {
                            format!(
                                "Tool `{other}` is not available in node-scoped Director Chat. Allowed tools: list_boxes, read_box, look_at, edit_video_timeline."
                            )
                        },
                        format!("Tool `{other}` not allowed"),
                    )),
                };

                if stopped_by_user {
                    break;
                }

                let mut did = match call_result {
                    Ok(did) => did,
                    Err(err) => {
                        let note = if any_timeline_committed {
                            format!(
                                "Timeline edit was saved, but the follow-up step failed: {}",
                                err.message
                            )
                        } else {
                            err.message.clone()
                        };
                        let mut failed_turn = turn.clone();
                        failed_turn.ended = note;
                        let mut failed_rec = DirectorTurnRecord {
                            turn: failed_turn,
                            answer_text: reply.answer_text.clone(),
                            at_ms: round_at_ms,
                            timeline_committed: step_committed_timeline,
                            undo_tag: step_committed_timeline.then(|| message_undo_tag.clone()),
                            sync_cursor: TimelineSyncCursor::default(),
                        };
                        let mut failed_row = DirectorTurnRow {
                            box_id: box_id.clone(),
                            turn_id: turn_id.clone(),
                            ord: round_ord,
                            after_id: round_after_id.clone(),
                            record: String::new(),
                        };
                        persist_row_best_effort(
                            &project,
                            &box_id,
                            &current_name,
                            &mut failed_row,
                            &mut failed_rec,
                        )
                        .await;
                        return Err(err);
                    }
                };

                if seen_calls.iter().any(|(n, args, out)| {
                    *n == call.name && *args == canonical_args && *out == did.output
                }) {
                    did.again = true;
                }
                seen_calls.push((call.name.clone(), canonical_args, did.output.clone()));

                let tool_msg = tool_message_for_ask(&call.id, &did);
                turn.did.insert(call.id.clone(), did);
                history_state.push(tool_msg, &turn_id);
            }
        }

        if stopped_by_user {
            turn.halted("the person stopped it", "You stopped it.");
        } else if halted_for_exhaustion {
            turn.ended = format!(
                "Stopped after {MAX_SELF_CORRECTION_RETRIES} self-correction retries without a valid timeline edit."
            );
        }

        let is_last_round_cap =
            !stopped_by_user && !turn.calls.is_empty() && !halted_for_exhaustion && round + 1 == MAX_TOOL_ROUNDS_PER_MESSAGE;
        if is_last_round_cap {
            turn.ended = format!(
                "Stopped after {MAX_TOOL_ROUNDS_PER_MESSAGE} tool steps for one message."
            );
        }

        // Persist the finalized step durably with live `sync_cursor`!
        let (row, record) = {
            let _access = vault::admit_root(&project.root).await?;
            project.require_view()?;
            let (live_name, _) = current_box_identity_by_id(&project, &box_id, &current_name)?;
            let cursor = director_sync::snapshot_cursor(&project.folder, &box_id, &live_name)?;
            let record = DirectorTurnRecord {
                turn: turn.clone(),
                answer_text: reply.answer_text,
                at_ms: round_at_ms,
                timeline_committed: step_committed_timeline,
                undo_tag: step_committed_timeline.then(|| message_undo_tag.clone()),
                sync_cursor: cursor,
            };
            let encoded = serde_json::to_string(&record)
                .map_err(|e| Error::internal("director_turn_encode", e.to_string()))?;
            let row = DirectorTurnRow {
                box_id: box_id.clone(),
                turn_id: turn_id.clone(),
                ord: round_ord,
                after_id: round_after_id,
                record: encoded,
            };
            project
                .folder
                .write_director_turns(vec![row.clone()], Vec::new())?;
            (row, record)
        };
        crate::events::project_changed(&project.folder.dir);

        if is_first_round {
            new_rows[0] = (row, record);
        } else {
            next_ord += 1;
            last_turn_id = Some(turn_id);
            new_rows.push((row, record));
        }

        let should_stop =
            stopped_by_user || turn.calls.is_empty() || halted_for_exhaustion || is_last_round_cap;
        if should_stop {
            break;
        }
    }

    // If stopped between rounds (before a new round produced any model reply), stamp `"You stopped it."`
    // onto the latest persisted row and flush it cleanly.
    if stopped_by_user
        && let Some((last_row, last_rec)) = new_rows.last_mut()
        && last_rec.turn.ended.is_empty()
    {
        last_rec.turn.ended = "You stopped it.".to_owned();
        persist_row_best_effort(&project, &box_id, &current_name, last_row, last_rec).await;
    }

    let (final_name, final_etag, final_cursor, final_loop_enabled, loop_state) = {
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        let (final_name, final_etag) =
            current_box_identity_by_id(&project, &box_id, &current_name)?;
        let final_cursor = director_sync::snapshot_cursor(&project.folder, &box_id, &final_name)?;
        if let Some((last_row, last_rec)) = new_rows.last_mut()
            && last_rec.sync_cursor != final_cursor
        {
            last_rec.sync_cursor = final_cursor.clone();
            last_row.record = serde_json::to_string(last_rec)
                .map_err(|e| Error::internal("director_turn_encode", e.to_string()))?;
            project
                .folder
                .write_director_turns(vec![last_row.clone()], Vec::new())?;
        }
        let final_loop_enabled = director_loop::is_loop_enabled(&project, &box_id).unwrap_or(false);
        let loop_state = if final_loop_enabled {
            director_loop::read_view(&api, &project, &box_id, &final_name)
                .ok()
                .flatten()
        } else {
            None
        };
        (final_name, final_etag, final_cursor, final_loop_enabled, loop_state)
    };
    crate::events::project_settled(&project.folder.dir);

    let turns_added: Vec<DirectorTurnView> =
        new_rows.iter().map(|(row, rec)| rec.view(row)).collect();
    let final_turn = turns_added.last().cloned().unwrap_or_default();

    let final_reply = DirectorSendReply {
        box_id,
        box_name: final_name,
        turn: final_turn,
        turns_added,
        timeline_committed: any_timeline_committed,
        retry_exhausted,
        running: false,
        timeline_etag: final_etag,
        sync_cursor: final_cursor,
        loop_enabled: final_loop_enabled,
        loop_state,
    };
    if let Some((key, digest)) = prep.keyed.as_ref()
        && let Ok(_access) = vault::admit_root(&project.root).await
        && project.require_view().is_ok()
        && let Ok(bytes) = serde_json::to_vec(&final_reply)
    {
        let _ = project.folder.keep_answer(
            key,
            digest,
            StatusCode::OK.as_u16(),
            "application/json",
            &bytes,
        );
    }
    Ok(final_reply)
}

fn apply_compaction_to_history(
    history_state: &mut HistoryState,
    compacted: compaction::Compacted,
    summed: &chat::Summed,
) {
    let kept_msgs = history_state.messages[compacted.from..].to_vec();
    let kept_of = history_state.of[compacted.from..].to_vec();
    let opening = normalize_message_for_ask(summed.summary.opening(""));
    let mut next_msgs = Vec::with_capacity(1 + kept_msgs.len());
    next_msgs.push(opening);
    next_msgs.extend(kept_msgs);
    let mut next_of = Vec::with_capacity(1 + kept_of.len());
    next_of.push(String::new());
    next_of.extend(kept_of);
    history_state.messages = next_msgs;
    history_state.of = next_of;
    history_state.earlier = Some(summed.summary.clone());
    history_state.last_room = None;
}

/// One more wrong call of a message: whether it's the same as the one before, and whether it was the last it may make.
fn failed_again(args: &Value, failures: &mut u8, last: &mut Option<Value>, exhausted: &mut bool) -> bool {
    *failures = failures.saturating_add(1);
    *exhausted |= *failures > MAX_SELF_CORRECTION_RETRIES;
    last.replace(args.clone()).as_ref() == Some(args)
}

fn record_validation_failure(
    validation_errors: &[timeline_edit::TimelineValidationError],
    canonical_args: &Value,
    consecutive_timeline_failures: &mut u8,
    last_failed_timeline_canonical: &mut Option<Value>,
    retry_exhausted: &mut bool,
) -> Did {
    let repeated_identical = failed_again(canonical_args, consecutive_timeline_failures, last_failed_timeline_canonical, retry_exhausted);
    let err_json = timeline_edit::format_rejection_json(
        validation_errors,
        *consecutive_timeline_failures,
        MAX_SELF_CORRECTION_RETRIES,
        *retry_exhausted,
        repeated_identical,
    );
    let said = if *retry_exhausted {
        format!(
            "Timeline edit rejected ({} issues) — retries exhausted",
            validation_errors.len()
        )
    } else {
        format!(
            "Timeline edit rejected ({} issues) — self-correcting",
            validation_errors.len()
        )
    };
    Did {
        again: repeated_identical,
        ..Did::failed(err_json.to_string(), said)
    }
}

/// Core testable Director Chat execution engine (inline borrow of `&dyn DirectorModel`).
pub(super) async fn run_director_turn(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    message: &str,
    pasted: &[(u32, u32)],
    model: &dyn DirectorModel,
) -> Result<DirectorSendReply, Error> {
    let prep = prepare_director_turn(api, project, box_name, message, pasted).await?;
    execute_director_loop(api.clone(), project.clone(), prep, model).await
}

/// Detached background launcher used by `POST .../director` and detachment/Stop tests:
/// persists the user question synchronously before spawning a Calcifer-owned task (`project.spawn`)
/// that outlives the HTTP request, returning `(turn_id, result_rx)`.
pub(super) async fn start_director_turn<F>(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    message: &str,
    pasted: &[(u32, u32)],
    make_model: F,
) -> Result<(String, oneshot::Receiver<Result<DirectorSendReply, Error>>), Error>
where
    F: FnOnce(watch::Receiver<bool>) -> Arc<dyn DirectorModel>,
{
    let prep = prepare_director_turn(api, project, box_name, message, pasted).await?;
    let turn_id = prep.first_turn_id.clone();
    let model = make_model(prep.user_cancel.clone());
    let (tx, rx) = oneshot::channel();
    let api_bg = api.clone();
    let project_bg = project.clone();
    project.spawn(async move {
        let _activity = api_bg
            .projects
            .track_submit(&api_bg, &project_bg.root);
        let res = execute_director_loop(api_bg, project_bg, prep, model.as_ref()).await;
        let _ = tx.send(res);
    });
    Ok((turn_id, rx))
}

pub(super) async fn execute_read_only_tool(
    api: &Arc<Api>,
    project: &Arc<Project>,
    name: &str,
    arguments: &str,
) -> Did {
    let args_val = Value::String(arguments.to_owned());
    let at = At {
        api,
        project,
        by: By::Client(None),
    };
    let doing = match functions::doing(&at, name, &args_val).await {
        Ok(d) => d,
        Err(err) => {
            return Did::failed(
                functions::failed(name, &err),
                format!("Couldn't {}", functions::meant(name, &args_val)),
            );
        }
    };
    let captured = std::sync::Mutex::new(None::<Did>);
    let came = |came: Came| {
        if let Came::Did(did) = came {
            *captured.lock().expect("capture lock") = Some(did);
        }
        Ok(())
    };
    let kept = Kept {
        wanted: &|| Ok(()),
        came: &came,
        asked: None,
    };
    match doing.done(api, project, Goes::default(), kept).await {
        Ok(()) => captured
            .into_inner()
            .expect("capture lock")
            .unwrap_or_default(),
        Err(err) => Did::failed(
            functions::failed(name, &err),
            format!("Couldn't {}", functions::meant(name, &args_val)),
        ),
    }
}

/// Refresh a stored `Idempotency-Key` replay for `POST .../director` against live persisted turns
/// and active execution state so retries never see a stale question-only snapshot (`running: false`).
pub(super) fn refresh_keyed_replay(
    project: &Project,
    kept: Option<&(u16, String, Vec<u8>)>,
) -> Option<(u16, String, Vec<u8>)> {
    project.require_view().ok()?;
    let (status, content_type, body) = kept?;
    if *status != StatusCode::OK.as_u16() {
        return None;
    }
    let stored: DirectorSendReply = serde_json::from_slice(body).ok()?;
    let first_turn_id = stored
        .turns_added
        .first()
        .map(|t| t.turn_id.as_str())
        .unwrap_or(stored.turn.turn_id.as_str());
    if first_turn_id.is_empty() || stored.box_id.is_empty() {
        return None;
    }
    let loaded = load_turns(project, &stored.box_id).ok()?;
    let start_idx = loaded.iter().position(|(row, _)| row.turn_id == first_turn_id)?;
    let end_idx = loaded[start_idx + 1..]
        .iter()
        .position(|(_, rec)| rec.turn.asks())
        .map_or(loaded.len(), |offset| start_idx + 1 + offset);
    let slice = &loaded[start_idx..end_idx];

    let active_turn_id = project
        .director_active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&stored.box_id)
        .map(|a| a.turn_id.clone());
    let running = active_turn_id.as_deref() == Some(first_turn_id);

    let mut turns_added: Vec<DirectorTurnView> =
        slice.iter().map(|(row, rec)| rec.view(row)).collect();
    if !running
        && let Some(last) = turns_added.last_mut()
        && last.ended.trim().is_empty()
        && (last.answer_text.trim().is_empty() || !last.calls.is_empty())
    {
        last.ended = CLOSED_BEFORE_DONE.to_owned();
    }
    let timeline_committed = turns_added.iter().any(|t| t.timeline_committed);
    let retry_exhausted = stored.retry_exhausted
        || turns_added
            .iter()
            .any(|t| t.ended.contains("self-correction retries"));
    let final_turn = turns_added.last().cloned().unwrap_or_default();
    let sync_cursor = slice
        .last()
        .map(|(_, rec)| rec.sync_cursor.clone())
        .unwrap_or(stored.sync_cursor);
    let (box_name, timeline_etag) =
        current_box_identity_by_id(project, &stored.box_id, &stored.box_name)
            .unwrap_or((stored.box_name, stored.timeline_etag));

    let loop_enabled = director_loop::is_loop_enabled(project, &stored.box_id).unwrap_or(false);
    let loop_state = if loop_enabled {
        project
            .folder
            .director_loop(&stored.box_id)
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str::<director_loop::DirectorLoopState>(&raw).ok())
            .map(|s| s.to_view())
    } else {
        None
    };

    let refreshed = DirectorSendReply {
        box_id: stored.box_id,
        box_name,
        turn: final_turn,
        turns_added,
        timeline_committed,
        retry_exhausted,
        running,
        timeline_etag,
        sync_cursor,
        loop_enabled,
        loop_state,
    };
    let encoded = serde_json::to_vec(&refreshed).ok()?;
    Some((*status, content_type.clone(), encoded))
}

/// `GET /v1/projects/{id}/assets/{name}/director`: read the focused video node's Director thread.
pub(super) async fn read(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
) -> Result<Json<DirectorThread>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    // The thread is read all the same if nobody can say where its loop would go now.
    let _ = director_loop::look_again(&api, &project, &name).await;
    let _access = vault::admit_root(&project.root).await.map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    let (box_id, box_name, timeline_etag) = resolve_chat_box(&project, &name).map_err(Refusal)?;
    let loaded = load_turns(&project, &box_id).map_err(Refusal)?;
    let sync_cursor = loaded.last().map(|(_, rec)| rec.sync_cursor.clone());
    let mut turns: Vec<DirectorTurnView> = loaded.iter().map(|(row, rec)| rec.view(row)).collect();
    let active_turn_id = project
        .director_active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&box_id)
        .map(|a| a.turn_id.clone());
    let loop_active = project
        .director_loop_active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&box_id);
    let running = active_turn_id.is_some() || loop_active;
    if !running
        && let Some(last) = turns.last_mut()
        && last.ended.trim().is_empty()
        && (last.answer_text.trim().is_empty() || !last.calls.is_empty())
    {
        last.ended = CLOSED_BEFORE_DONE.to_owned();
    }
    let loop_enabled = director_loop::is_loop_enabled(&project, &box_id).map_err(Refusal)?;
    let loop_state = if loop_enabled {
        director_loop::read_view(&api, &project, &box_id, &box_name).map_err(Refusal)?
    } else {
        None
    };
    let asks = project.director_asks.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&box_id).map(|asking| asking.asks.clone());
    Ok(Json(DirectorThread {
        asks,
        box_id,
        box_name,
        turns,
        sync_cursor,
        running,
        active_turn_id,
        timeline_etag,
        loop_enabled,
        loop_state,
    }))
}

/// `POST /v1/projects/{id}/assets/{name}/director`: send one user message to the video node's
/// Qwen-4 Director Chat, running in a Calcifer-owned task so HTTP disconnects never cancel it.
pub(super) async fn send(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<DirectorSendReply>, Refusal> {
    let ask: DirectorSend = parse(&body?)?;
    let target = super::chat_line::target(&api, ask.on).map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    let api_for_model = api.clone();
    let project_for_model = project.clone();
    let on = target.on;
    let hub = ask.hub;
    let agreed = ask.agreed;
    let (box_id, ..) = resolve_chat_box(&project, &name).map_err(Refusal)?;
    let (_, rx) = start_director_turn(
        &api,
        &project,
        &name,
        &ask.message,
        &ask.pasted,
        move |user_cancel| {
            let cancel = combined_cancel_signal(&api_for_model, &project_for_model.root, user_cancel);
            Arc::new(Qwen4DirectorModel {
                api: api_for_model,
                project: project_for_model,
                box_id,
                allowed: Default::default(),
                on,
                hub,
                agreed,
                cancel,
            })
        },
    )
    .await
    .map_err(Refusal)?;

    let reply = rx
        .await
        .map_err(|_| {
            Refusal(Error::new(
                Kind::Unavailable,
                "director_stopped",
                "Director task stopped before completing.",
            ))
        })?
        .map_err(Refusal)?;
    Ok(Json(reply))
}

/// `POST /v1/projects/{id}/assets/{name}/director/stop`: explicitly cancel any active Director
/// Chat turn AND any active or paused autonomous director loop on this video node, preserving
/// committed edits and message-scoped Undo.
pub(super) async fn stop(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
) -> Result<Json<DirectorStopped>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let box_id = {
        let _access = vault::admit_root(&project.root).await.map_err(Refusal)?;
        project.require_view().map_err(Refusal)?;
        resolve_chat_box(&project, &name).map_err(Refusal)?.0
    };
    let loop_stopped = director_loop::stop_loop(&api, &project, &box_id)
        .await
        .map_err(Refusal)?;
    let active = project
        .director_active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&box_id)
        .cloned();
    let Some(active) = active else {
        return Ok(Json(DirectorStopped {
            box_id,
            stopped: loop_stopped,
            turn_id: None,
        }));
    };
    let turn_id = active.turn_id.clone();
    let _ = active.cancel.send(true);
    let mut done = active.done;
    let _ = done.wait_for(|&finished| finished).await;
    Ok(Json(DirectorStopped {
        box_id,
        stopped: true,
        turn_id: Some(turn_id),
    }))
}

/// `POST /v1/projects/{id}/assets/{name}/director/loop/start`: explicit user click approval to
/// start a proposed autonomous director loop (`Idempotency-Key` required, `allow_rent: false`).
pub(super) async fn loop_start(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<DirectorLoopView>, Refusal> {
    let has_key = headers
        .get("idempotency-key")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| !s.trim().is_empty());
    if !has_key {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "idempotency_key_required",
            "Starting a director loop requires an Idempotency-Key header.",
        )));
    }
    let req: DirectorLoopStart = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let api_m = api.clone();
    let proj_m = project.clone();
    let (view, _rx) = director_loop::spawn_start_with(
        &api,
        &project,
        &name,
        req,
        move |user_cancel, on, hub, active_run, on_run_began| {
            let cancel = combined_cancel_signal(&api_m, &proj_m.root, user_cancel);
            director_loop::qwen4_loop_model(api_m, proj_m, on, hub, cancel, active_run, on_run_began)
        },
        Arc::new(director_loop::CalciferLoopExecutor),
    )
    .await
    .map_err(Refusal)?;
    Ok(Json(view))
}

/// `POST /v1/projects/{id}/assets/{name}/director/loop/pause`: pause cleanly after the current
/// shot finishes and saves its film (`Pausing -> Paused`).
pub(super) async fn loop_pause(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
) -> Result<Json<DirectorLoopView>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let view = director_loop::pause_loop(&api, &project, &name)
        .await
        .map_err(Refusal)?;
    Ok(Json(view))
}

/// `POST /v1/projects/{id}/assets/{name}/director/loop/resume`: `"Go on"` — clears the pause flag
/// (`Paused -> Running`), preserving render counts and shot scope.
pub(super) async fn loop_resume(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<DirectorLoopView>, Refusal> {
    let bytes = body?;
    let req: DirectorLoopResume = if bytes.is_empty() {
        DirectorLoopResume::default()
    } else {
        parse(&bytes)?
    };
    let project = api.projects.get(&api, &id)?;
    let api_m = api.clone();
    let proj_m = project.clone();
    let (view, _rx) = director_loop::spawn_resume_with(
        &api,
        &project,
        &name,
        req,
        move |user_cancel, on, hub, active_run, on_run_began| {
            let cancel = combined_cancel_signal(&api_m, &proj_m.root, user_cancel);
            director_loop::qwen4_loop_model(api_m, proj_m, on, hub, cancel, active_run, on_run_began)
        },
        Arc::new(director_loop::CalciferLoopExecutor),
    )
    .await
    .map_err(Refusal)?;
    Ok(Json(view))
}

/// `POST /v1/projects/{id}/assets/{name}/director/loop/toggle`: enable or disable opt-in
/// Autonomous Director Loop on a single video box (default OFF; `cl-1848`).
pub(super) async fn loop_toggle(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<DirectorLoopToggled>, Refusal> {
    let req: DirectorLoopToggle = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let toggled = director_loop::toggle_loop(&api, &project, &name, req.enabled)
        .await
        .map_err(Refusal)?;
    Ok(Json(toggled))
}

/// `DELETE /v1/projects/{id}/assets/{name}/director`: clear the video node's Director thread.
pub(super) async fn clear(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
) -> Result<Json<DirectorCleared>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let _access = vault::admit_root(&project.root).await.map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    let (box_id, _, _) = resolve_chat_box(&project, &name).map_err(Refusal)?;
    if project
        .director_loop_active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&box_id)
    {
        return Err(Refusal(Error::new(
            Kind::Conflict,
            "director_loop_busy",
            "Stop the active director loop before clearing Director Chat.",
        )));
    }
    let clear_key = format!("clear:{}", new_key());
    let (_guard, _) = ActiveGuard::acquire(&project, &box_id, &clear_key).map_err(Refusal)?;
    let existing = project.folder.director_turns(&box_id).map_err(Refusal)?;
    let cleared = existing.len() as u32;
    if cleared > 0 {
        project
            .folder
            .write_director_turns(Vec::new(), vec![box_id.clone()])
            .map_err(Refusal)?;
    }
    let _ = project.folder.delete_director_loop(&box_id);
    Ok(Json(DirectorCleared { box_id, cleared }))
}
