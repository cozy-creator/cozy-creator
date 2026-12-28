//! Node-scoped MiniMax-H3 Director Chat (`cl-1846` §1, §3, §4, §5).
//!
//! Bound to a video node's stable immutable `Boxed.id` (never spawning hidden canvas boxes and
//! never overloading rendered video `Asset.versions`). Persists turns in `project.db`
//! (`director_turns`) mirrored under Automerge `ROOT["director_chat"][box_id]`, reuses
//! `chat::Turn` / `chat::Did` / `functions::doing` (`list_boxes`, `read_box`, `look_at`),
//! commits valid `edit_video_timeline` calls atomically under `history::as_director` (`cl-1842`),
//! enforces bounded self-correction (`MAX_SELF_CORRECTION_RETRIES = 3`), and injects
//! `[Node Timeline Sync]` change & undo notifications before every user turn.
use std::{
    collections::BTreeSet,
    sync::Arc,
};

use api::{
    calcifer::{
        Agreed, On,
        project::{
            Called, DirectorCleared, DirectorSend, DirectorSendReply, DirectorThread,
            DirectorTurnView, TimelineSyncCursor,
        },
    },
    error::{Error, Kind},
    machine::Priority,
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use strassen_media::timeline::Timeline;

use super::{
    Project,
    chat::{self, Did, Turn},
    db::DirectorTurnRow,
    director_sync,
    format::{VIDEO_TIMELINE, canonical},
    functions::{self, At, By, Came, Goes, Kept},
    history, new_key, nodes, now_ms, timeline_edit, vault,
    vlm_routes::project_cancel_signal,
};
use crate::{
    api::{Api, Refusal, parse},
    compaction::Room,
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

const DIRECTOR_PREAMBLE: &str = "You are the node-scoped MiniMax-H3 Video Director inside Cozy Creator's Focus Chat tab. You operate strictly on the single focused video node; you cannot create, modify, or delete other canvas boxes and you never start GPU renders unless explicitly asked. Use `list_boxes`, `read_box`, and `look_at` to inspect project assets and `edit_video_timeline` to atomically plan or edit this video node's timeline.";

/// Persisted JSON payload inside `director_turns.record`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct DirectorTurnRecord {
    pub turn: Turn,
    #[serde(default)]
    pub answer_text: String,
    #[serde(default)]
    pub at_ms: i64,
    #[serde(default)]
    pub timeline_committed: bool,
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
            answer_text: self.answer_text.clone(),
            calls: self.turn.called(),
            ended: self.turn.ended.clone(),
            timeline_committed: self.timeline_committed,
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
/// and `edit_video_timeline` — strictly NO `write_box`, `delete_box`, or unasked `render`).
pub(super) fn director_tool_schemas() -> Vec<Value> {
    let mut tools = functions::read_only_tool_schemas();
    tools.push(timeline_edit::tool_schema());
    tools
}

pub(super) fn director_function_names() -> BTreeSet<String> {
    ["list_boxes", "read_box", "look_at", timeline_edit::TOOL_NAME]
        .into_iter()
        .map(str::to_owned)
        .collect()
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
/// multi-turn self-correction, cycle breaking, retry exhaustion, and undo awareness without GPUs.
pub(super) trait DirectorModel: Send + Sync {
    fn complete<'a>(
        &'a self,
        req: DirectorModelRequest,
    ) -> BoxFuture<'a, Result<DirectorModelReply, Error>>;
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

fn user_text_for_ask(turn: &Turn) -> String {
    match turn.question() {
        Value::String(s) => s,
        Value::Object(mut obj) => obj
            .remove("text")
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default(),
        other => other.to_string(),
    }
}

/// Production Director model backed by Calcifer's shared `vlm::run_call_with_agreed` (`qwen4/ask`).
struct Qwen4DirectorModel {
    api: Arc<Api>,
    project: Arc<Project>,
    on: Vec<On>,
    hub: String,
    agreed: Option<Agreed>,
}

impl DirectorModel for Qwen4DirectorModel {
    fn complete<'a>(
        &'a self,
        req: DirectorModelRequest,
    ) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
        Box::pin(async move {
            let input = build_qwen4_ask_input(req);

            let place = Place {
                project: Some(self.project.id.clone()),
                on: self.on.clone(),
                hub: self.hub.clone(),
                priority: Priority::Interactive,
                cancel: Some(project_cancel_signal(&self.api, &self.project.root)),
                ..Default::default()
            };
            let run = vlm::run_call_with_agreed(
                &self.api,
                place,
                vlm::QWEN4_ASK,
                input,
                self.agreed.as_ref(),
            )
            .await?;

            let mut probe = Turn {
                functions: director_function_names(),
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
}

/// Resolve a project box by name and verify it is a video node, returning `(box_id, box_name, etag)`.
fn resolve_video_box(project: &Project, name: &str) -> Result<(String, String, String), Error> {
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
    if view.kind != "video" {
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

/// Look up the focused video node's current name & timeline by its immutable `box_id`
/// (immune to mid-thread renames).
fn current_box_by_id(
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
        let tl = held
            .get(VIDEO_TIMELINE)
            .filter(|v| !v.is_null())
            .and_then(|v| Timeline::from_value(v).ok());
        Ok((held.name.clone(), held.etag(), tl))
    })?
}

/// Wrap pasted ranges inside prompt-injection borders using `chat::pieces` + `chat::whose`.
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

/// Replay persisted `director_turns` into Qwen-4 `messages[]` format (oldest first).
fn build_history_messages(rows: &[(DirectorTurnRow, DirectorTurnRecord)]) -> Vec<Value> {
    let mut messages = Vec::new();
    for (_, rec) in rows {
        if rec.turn.asks() {
            messages.push(json!({
                "role": "user",
                "text": user_text_for_ask(&rec.turn),
            }));
        }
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
        for call in &rec.turn.calls {
            if let Some(did) = rec.turn.did.get(&call.id) {
                messages.push(tool_message_for_ask(&call.id, did));
            }
        }
    }
    messages
}

fn load_turns(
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

/// RAII guard preventing concurrent Director Chat turns on the same `box_id`.
struct BusyGuard {
    project: Arc<Project>,
    box_id: String,
}

impl BusyGuard {
    fn acquire(project: &Arc<Project>, box_id: &str) -> Result<Self, Error> {
        let mut busy = project
            .director_busy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !busy.insert(box_id.to_owned()) {
            return Err(Error::new(
                Kind::Conflict,
                "director_busy",
                "Director Chat is already working on this video node. Wait for it to finish.",
            ));
        }
        Ok(Self {
            project: project.clone(),
            box_id: box_id.to_owned(),
        })
    }
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.project
            .director_busy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.box_id);
    }
}

/// Best-effort persistence when a mid-turn error occurs AFTER `edit_video_timeline` has already
/// committed a timeline mutation, keeping `director_turns` and inline Undo (`director_chat:{id}`)
/// consistent. Uses a bounded vault admission lease and never panics if the vault was locked.
async fn persist_committed_turns_on_error(
    project: &Project,
    box_id: &str,
    current_name: &str,
    new_rows: &mut [(DirectorTurnRow, DirectorTurnRecord)],
    err: &Error,
) {
    if new_rows.is_empty() {
        return;
    }
    let note = format!(
        "Timeline edit was saved, but the follow-up model step failed: {}",
        err.message
    );
    if let Some((last_row, last_rec)) = new_rows.last_mut() {
        if last_rec.turn.ended.is_empty() {
            last_rec.turn.ended = note;
        } else {
            last_rec.turn.ended = format!("{} ({note})", last_rec.turn.ended);
        }
        if let Ok(encoded) = serde_json::to_string(last_rec) {
            last_row.record = encoded;
        }
    }
    let Ok(_access) = vault::admit_root(&project.root).await else {
        return;
    };
    if project.require_view().is_err() {
        return;
    }
    if let Ok((live_name, _, _)) = current_box_by_id(project, box_id, current_name)
        && let Ok(cursor) = director_sync::snapshot_cursor(&project.folder, box_id, &live_name)
        && let Some((last_row, last_rec)) = new_rows.last_mut()
    {
        last_rec.sync_cursor = cursor;
        if let Ok(encoded) = serde_json::to_string(last_rec) {
            last_row.record = encoded;
        }
    }
    let db_rows: Vec<DirectorTurnRow> = new_rows.iter().map(|(r, _)| r.clone()).collect();
    let _ = project.folder.write_director_turns(db_rows, Vec::new());
}

/// Core testable Director Chat execution engine (used by both `POST /director` and unit tests).
///
/// Strictly honors J8 vault transition gate discipline (`vault.rs`): bounded `vault::admit_root`
/// guards are held ONLY around local SQLite/CRDT reads & commits and ALWAYS dropped before
/// awaiting `model.complete(...)`.
pub(super) async fn run_director_turn(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    message: &str,
    pasted: &[(u32, u32)],
    model: &dyn DirectorModel,
) -> Result<DirectorSendReply, Error> {
    if message.trim().is_empty() {
        return Err(Error::new(
            Kind::Validation,
            "director_empty_message",
            "Write a message for the Director first.",
        ));
    }

    // Bounded local read: resolve box, acquire busy guard, load history & compute sync block.
    // `_access` drops at the end of this block before any LLM/network wait.
    let (box_id, current_name, _busy, existing, sync_report) = {
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        let (box_id, current_name, _) = resolve_video_box(project, box_name)?;
        let busy = BusyGuard::acquire(project, &box_id)?;
        let existing = load_turns(project, &box_id)?;
        let prev_cursor = existing.last().map(|(_, rec)| &rec.sync_cursor);
        let sync_report = director_sync::build_sync_block(
            &project.folder,
            &box_id,
            &current_name,
            prev_cursor,
        )?;
        (box_id, current_name, busy, existing, sync_report)
    };

    let mut next_ord = existing.last().map_or(1, |(row, _)| row.ord + 1);
    let mut last_turn_id = existing.last().map(|(row, _)| row.turn_id.clone());

    let mut messages = build_history_messages(&existing);
    let user_prompt_text = mark_pasted_message(&project.id, message, pasted);
    let system_prompt = static_system_prompt();
    let base_tools = director_tool_schemas();
    let fn_names = director_function_names();

    let mut new_rows: Vec<(DirectorTurnRow, DirectorTurnRecord)> = Vec::new();
    let mut consecutive_timeline_failures: u8 = 0;
    let mut last_failed_timeline_canonical: Option<Value> = None;
    let mut seen_calls: Vec<(String, Value, String)> = Vec::new();
    let mut any_timeline_committed = false;
    let mut retry_exhausted = false;

    for round in 0..MAX_TOOL_ROUNDS_PER_MESSAGE {
        let is_first_round = round == 0;
        let turn_id = new_key();
        let mut turn = Turn {
            after: last_turn_id.clone(),
            prompt: if is_first_round {
                Value::String(user_prompt_text.clone())
            } else {
                Value::String(String::new())
            },
            pasted: if is_first_round {
                pasted.to_vec()
            } else {
                Vec::new()
            },
            told: if is_first_round {
                sync_report.told.clone()
            } else {
                String::new()
            },
            functions: fn_names.clone(),
            ..Turn::default()
        };

        if is_first_round {
            messages.push(json!({
                "role": "user",
                "text": user_text_for_ask(&turn),
            }));
        }

        // When retry budget is exhausted, disable tool calls so Qwen-4 produces a clean
        // explanation for the user instead of attempting a 5th invalid timeline edit.
        let tools_payload = if retry_exhausted {
            json!({ "functions": base_tools, "choice": "none" })
        } else {
            json!({ "functions": base_tools, "choice": "auto" })
        };

        // Never hold `vault::admit_root` across `model.complete(...)` (J8 vault transition gate).
        let reply = match model
            .complete(DirectorModelRequest {
                system: system_prompt.clone(),
                tools: tools_payload,
                messages: messages.clone(),
            })
            .await
        {
            Ok(reply) => reply,
            Err(err) => {
                if any_timeline_committed {
                    persist_committed_turns_on_error(
                        project,
                        &box_id,
                        &current_name,
                        &mut new_rows,
                        &err,
                    )
                    .await;
                }
                return Err(err);
            }
        };

        turn.thinking = reply.thinking;
        turn.room = reply.room;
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
        messages.push(assistant_msg);

        let mut step_committed_timeline = false;
        let mut halted_for_exhaustion = false;

        if !turn.calls.is_empty() {
            let calls_snapshot = turn.calls.clone();
            for call in &calls_snapshot {
                let canonical_args = serde_json::from_str::<Value>(&call.arguments)
                    .map(|v| canonical(&v))
                    .unwrap_or_else(|_| Value::String(call.arguments.clone()));

                let call_result: Result<Did, Error> = match call.name.as_str() {
                    "list_boxes" | "read_box" | "look_at" => async {
                        let _access = vault::admit_root(&project.root).await?;
                        project.require_view()?;
                        Ok(execute_read_only_tool(api, project, &call.name, &call.arguments).await)
                    }
                    .await,
                    timeline_edit::TOOL_NAME => {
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
                        } else {
                            async {
                                let _access = vault::admit_root(&project.root).await?;
                                project.require_view()?;
                                let (live_name, _, current_tl) =
                                    current_box_by_id(project, &box_id, &current_name)?;
                                let snap = project.folder.node_snapshot()?;
                                let ctx = timeline_edit::ProjectContext::from_snapshot(
                                    &project.folder,
                                    &snap.written,
                                    &snap.lock,
                                );
                                match timeline_edit::parse_apply_and_validate(
                                    &call.arguments,
                                    current_tl.as_ref(),
                                    &ctx,
                                ) {
                                    Ok(applied) => {
                                        let tl_value = serde_json::to_value(&applied.timeline)
                                            .map_err(|e| {
                                                Error::internal(
                                                    "timeline_serialize",
                                                    format!("Failed to serialize video_timeline: {e}"),
                                                )
                                            })?;
                                        let edit_tag = format!("director_chat:{turn_id}");
                                        let summary_label = applied.summary.clone();
                                        let write_name = live_name.clone();
                                        history::as_director(
                                            &write_name,
                                            edit_tag,
                                            Some(summary_label.clone()),
                                            async {
                                                project.folder.edit(|written| {
                                                    let idx = written
                                                        .boxes
                                                        .iter()
                                                        .position(|b| {
                                                            !box_id.is_empty() && b.id == box_id
                                                        })
                                                        .or_else(|| written.find(&write_name))
                                                        .ok_or_else(|| {
                                                            Error::new(
                                                                Kind::NotFound,
                                                                "asset_unknown",
                                                                "Video node no longer exists.",
                                                            )
                                                        })?;
                                                    written.boxes[idx]
                                                        .set(VIDEO_TIMELINE, tl_value.clone());
                                                    Ok(())
                                                })
                                            },
                                        )
                                        .await?;

                                        consecutive_timeline_failures = 0;
                                        last_failed_timeline_canonical = None;
                                        step_committed_timeline = true;
                                        any_timeline_committed = true;

                                        Ok(Did {
                                            output: applied.confirmation_json().to_string(),
                                            said: summary_label,
                                            ..Did::default()
                                        })
                                    }
                                    Err(validation_errors) => {
                                        consecutive_timeline_failures =
                                            consecutive_timeline_failures.saturating_add(1);
                                        let repeated_identical = last_failed_timeline_canonical
                                            .as_ref()
                                            == Some(&canonical_args);
                                        last_failed_timeline_canonical =
                                            Some(canonical_args.clone());
                                        if consecutive_timeline_failures
                                            > MAX_SELF_CORRECTION_RETRIES
                                        {
                                            retry_exhausted = true;
                                        }
                                        let err_json = timeline_edit::format_rejection_json(
                                            &validation_errors,
                                            consecutive_timeline_failures,
                                            MAX_SELF_CORRECTION_RETRIES,
                                            retry_exhausted,
                                            repeated_identical,
                                        );
                                        let said = if retry_exhausted {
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
                                        Ok(Did {
                                            again: repeated_identical,
                                            ..Did::failed(err_json.to_string(), said)
                                        })
                                    }
                                }
                            }
                            .await
                        }
                    }
                    other => Ok(Did::failed(
                        format!(
                            "Tool `{other}` is not available in node-scoped Director Chat. Allowed tools: list_boxes, read_box, look_at, edit_video_timeline."
                        ),
                        format!("Tool `{other}` not allowed"),
                    )),
                };

                let mut did = match call_result {
                    Ok(did) => did,
                    Err(err) => {
                        if step_committed_timeline {
                            let record = DirectorTurnRecord {
                                turn: turn.clone(),
                                answer_text: reply.answer_text.clone(),
                                at_ms: now_ms(),
                                timeline_committed: true,
                                sync_cursor: TimelineSyncCursor::default(),
                            };
                            if let Ok(encoded_record) = serde_json::to_string(&record) {
                                new_rows.push((
                                    DirectorTurnRow {
                                        box_id: box_id.clone(),
                                        turn_id: turn_id.clone(),
                                        ord: next_ord,
                                        after_id: last_turn_id.clone(),
                                        record: encoded_record,
                                    },
                                    record,
                                ));
                            }
                        }
                        if any_timeline_committed {
                            persist_committed_turns_on_error(
                                project,
                                &box_id,
                                &current_name,
                                &mut new_rows,
                                &err,
                            )
                            .await;
                        }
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
                messages.push(tool_msg);
            }
        }

        if halted_for_exhaustion {
            turn.ended = format!(
                "Stopped after {MAX_SELF_CORRECTION_RETRIES} self-correction retries without a valid timeline edit."
            );
        }

        let cursor_res: Result<TimelineSyncCursor, Error> = async {
            let _access = vault::admit_root(&project.root).await?;
            project.require_view()?;
            let (live_name, _, _) = current_box_by_id(project, &box_id, &current_name)?;
            director_sync::snapshot_cursor(&project.folder, &box_id, &live_name)
        }
        .await;
        let cursor = match cursor_res {
            Ok(cursor) => cursor,
            Err(err) => {
                if step_committed_timeline {
                    let record = DirectorTurnRecord {
                        turn: turn.clone(),
                        answer_text: reply.answer_text.clone(),
                        at_ms: now_ms(),
                        timeline_committed: true,
                        sync_cursor: TimelineSyncCursor::default(),
                    };
                    if let Ok(encoded_record) = serde_json::to_string(&record) {
                        new_rows.push((
                            DirectorTurnRow {
                                box_id: box_id.clone(),
                                turn_id: turn_id.clone(),
                                ord: next_ord,
                                after_id: last_turn_id.clone(),
                                record: encoded_record,
                            },
                            record,
                        ));
                    }
                }
                if any_timeline_committed {
                    persist_committed_turns_on_error(
                        project,
                        &box_id,
                        &current_name,
                        &mut new_rows,
                        &err,
                    )
                    .await;
                }
                return Err(err);
            }
        };
        let record = DirectorTurnRecord {
            turn: turn.clone(),
            answer_text: reply.answer_text,
            at_ms: now_ms(),
            timeline_committed: step_committed_timeline,
            sync_cursor: cursor,
        };
        let encoded_record = serde_json::to_string(&record)
            .map_err(|e| Error::internal("director_turn_encode", e.to_string()))?;
        let row = DirectorTurnRow {
            box_id: box_id.clone(),
            turn_id: turn_id.clone(),
            ord: next_ord,
            after_id: last_turn_id.clone(),
            record: encoded_record,
        };
        next_ord += 1;
        last_turn_id = Some(turn_id);
        let should_stop = turn.calls.is_empty() || halted_for_exhaustion;
        new_rows.push((row, record));

        if should_stop {
            break;
        }
        if round + 1 == MAX_TOOL_ROUNDS_PER_MESSAGE {
            if let Some((last_row, last_rec)) = new_rows.last_mut() {
                last_rec.turn.ended = format!(
                    "Stopped after {MAX_TOOL_ROUNDS_PER_MESSAGE} tool steps for one message."
                );
                last_row.record = serde_json::to_string(last_rec)
                    .map_err(|e| Error::internal("director_turn_encode", e.to_string()))?;
            }
            break;
        }
    }

    // Bounded local write: refresh final cursor after all steps complete and persist all new turns.
    let (final_name, final_etag, final_cursor) = {
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        let (final_name, final_etag, _) = current_box_by_id(project, &box_id, &current_name)?;
        let final_cursor = director_sync::snapshot_cursor(&project.folder, &box_id, &final_name)?;
        if let Some((last_row, last_rec)) = new_rows.last_mut() {
            last_rec.sync_cursor = final_cursor.clone();
            last_row.record = serde_json::to_string(last_rec)
                .map_err(|e| Error::internal("director_turn_encode", e.to_string()))?;
        }
        let db_rows: Vec<DirectorTurnRow> = new_rows.iter().map(|(r, _)| r.clone()).collect();
        project.folder.write_director_turns(db_rows, Vec::new())?;
        (final_name, final_etag, final_cursor)
    };

    let turns_added: Vec<DirectorTurnView> =
        new_rows.iter().map(|(row, rec)| rec.view(row)).collect();
    let final_turn = turns_added.last().cloned().unwrap_or_default();

    Ok(DirectorSendReply {
        box_id,
        box_name: final_name,
        turn: final_turn,
        turns_added,
        timeline_committed: any_timeline_committed,
        retry_exhausted,
        timeline_etag: final_etag,
        sync_cursor: final_cursor,
    })
}

async fn execute_read_only_tool(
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
        Ok(()) => captured.into_inner().expect("capture lock").unwrap_or_default(),
        Err(err) => Did::failed(
            functions::failed(name, &err),
            format!("Couldn't {}", functions::meant(name, &args_val)),
        ),
    }
}

/// `GET /v1/projects/{id}/assets/{name}/director`: read the focused video node's Director thread.
pub(super) async fn read(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
) -> Result<Json<DirectorThread>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let _access = vault::admit_root(&project.root).await.map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    let (box_id, box_name, timeline_etag) = resolve_video_box(&project, &name).map_err(Refusal)?;
    let loaded = load_turns(&project, &box_id).map_err(Refusal)?;
    let sync_cursor = loaded.last().map(|(_, rec)| rec.sync_cursor.clone());
    let turns = loaded.iter().map(|(row, rec)| rec.view(row)).collect();
    let running = project
        .director_busy
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&box_id);
    Ok(Json(DirectorThread {
        box_id,
        box_name,
        turns,
        sync_cursor,
        running,
        timeline_etag,
    }))
}

/// `POST /v1/projects/{id}/assets/{name}/director`: send one user message to the video node's
/// Qwen-4 Director Chat, running scoped inspection & self-correcting `edit_video_timeline` loops.
pub(super) async fn send(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<DirectorSendReply>, Refusal> {
    let ask: DirectorSend = parse(&body?)?;
    api::calcifer::machine_set(&ask.on).map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    let model = Qwen4DirectorModel {
        api: api.clone(),
        project: project.clone(),
        on: ask.on,
        hub: ask.hub,
        agreed: ask.agreed,
    };
    let reply = run_director_turn(&api, &project, &name, &ask.message, &ask.pasted, &model)
        .await
        .map_err(Refusal)?;
    Ok(Json(reply))
}

/// `DELETE /v1/projects/{id}/assets/{name}/director`: clear the video node's Director thread.
pub(super) async fn clear(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
) -> Result<Json<DirectorCleared>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let _access = vault::admit_root(&project.root).await.map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    let (box_id, _, _) = resolve_video_box(&project, &name).map_err(Refusal)?;
    let _busy = BusyGuard::acquire(&project, &box_id).map_err(Refusal)?;
    let existing = project.folder.director_turns(&box_id).map_err(Refusal)?;
    let cleared = existing.len() as u32;
    if cleared > 0 {
        project
            .folder
            .write_director_turns(Vec::new(), vec![box_id.clone()])
            .map_err(Refusal)?;
    }
    Ok(Json(DirectorCleared { box_id, cleared }))
}
