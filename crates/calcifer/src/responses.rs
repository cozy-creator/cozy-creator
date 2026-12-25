//! `POST /v1/projects/{id}/openai/responses` (xs-209): OpenAI's Responses API over Calcifer's runs, for any program that speaks it (the
//! official SDKs). Its base URL is the project's own address for apps, `http://<Calcifer>/v1/projects/<id>/openai` (cl-1485).
//! A request is one ordinary run of the function `model` names, in the project its address names: recorded, placed and followed
//! as any run is, so `cozy run list` shows it. Its words come as its machine makes them (`Event::OutputTextDelta`); `stream: true` says
//! each as a server-sent event as it comes, else the Response is answered once the run ends. A client that leaves a streamed response
//! cancels its run. It is under Calcifer's one access rule (`loopback::admitted`) and needs no key: whatever an SDK sends as one is ignored.
//!
//! `model` is the function as `cozy run` names it, `[org/]pkg/fn[@release]`, and `:<checkpoint>` after it sets its model slot
//! (`qwen3/write`, `qwen3/ask:huihui-ai/huihui-qwen3.5-0.8b-abliterated@0.1.0`). `input` is a string, one user message, or a whole
//! conversation: messages of `input_text`, `input_image` and `input_video` parts (Cozy's, shaped as `input_image`, with `video_url`), and
//! earlier answers as the SDKs echo them, `assistant` messages of `output_text` after their `reasoning` items. A picture or video comes as
//! a `data:` URL or as `file_id`, a file Calcifer holds by its `sha256:<hex>`. No URL is fetched. A request sends the conversation again, or
//! goes on from `previous_response_id`: that response's run holds what it was asked and its answer, so nothing else is kept.
//! A conversation is the function's `messages`; a function without them answers one question. A function with a prompt (`write`) reads the
//! last question as it, each file where it stands (`<image_1>`), and what came before as its `messages`; one with `prompt`, `images` and
//! `videos` (`ask`) reads the words, then the files. What a program says is plain words: it mentions no box of the project.
//! `instructions` is its `system`, `max_output_tokens` its `max_tokens`, `text.format` its `schema`; `temperature` and `top_p` as named,
//! and unset the model's own; `reasoning.effort` `none` turns `thinking` off, any other on at that `reasoning_effort`. Each request has a
//! fresh `seed`, so asking again answers anew.
//! What the model thinks is a `reasoning` item before its message, streamed as `response.reasoning_text.delta`; it's never in the answer.
//! `tools` are functions the model may call, also in a `namespace`, and Cozy runs none of them: an answer's `function_call` items are the
//! app's to run, and the conversation goes on with a `function_call_output` for each, in `input` or after `previous_response_id`.
//! `tool_choice` and `parallel_tool_calls` hold as they say. A function's arguments are held to its schema, but for `strict: false`, or no
//! `strict` and a schema with a rule that can't be held (`pattern`, `oneOf`): those are as the model wrote them. A call is said whole once
//! the run ends: what can't be read as one is words. OpenAI's own tools aren't here: a request for one is refused, but web search, which
//! agents ask for with every request, is left out. The response's `tools` are those the model was given.
//! A conversation longer than its model reads is refused, unless the request asks for it to be summed up (`compacting`).
mod compacting;
mod functions;

use std::{collections::VecDeque, convert::Infallible, sync::Arc};

use axum::{
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
    response::{IntoResponse as _, Response, sse::{self, KeepAlive, Sse}},
    Json,
};
use ::api::{
    calcifer::{Event, Heard, News, Run, RunRequest, Status},
    error::{Error, Kind},
    ids::RunId,
    machine::Priority,
};
use base64::Engine as _;
use futures_util::{FutureExt as _, future::BoxFuture};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::{broadcast, watch};

use crate::{api::{Api, Refusal}, compaction::{self, Room, Summary}, store::RunJournal};
use compacting::{Summed, Window};
use functions::Offered;

/// Its routes, as `api::router` names them: a program there can't know the bearer, so `loopback::admitted` doesn't ask it for one.
pub(crate) const CREATE: &str = "/v1/projects/{id}/openai/responses";
pub(crate) const COMPACT: &str = "/v1/projects/{id}/openai/responses/compact";
pub(crate) const MODELS: &str = "/v1/projects/{id}/openai/models";

/// `GET /v1/projects/{id}/openai/models` (xs-209): the tools that write words, as OpenAI's model list says them, each by the name `cozy run`
/// and `responses` take it (`qwen3/write`), so a program that lists models first finds them.
pub(crate) async fn models(State(api): State<Arc<Api>>, Path(project): Path<String>) -> Result<Response, Refusal> {
    crate::project::named(&api, &project).map_err(Refusal)?;
    let tools = crate::toolbox::listed(&api).await?;
    let data: Vec<Value> = (tools.iter().filter(|tool| tool.makes == "text"))
        .map(|tool| {
            let owner = tool.package.split_once('/').map_or("cozy", |(org, _)| org);
            json!({"id": tool.id, "object": "model", "created": 0, "owned_by": owner})
        })
        .collect();
    Ok(Json(json!({"object": "list", "data": data})).into_response())
}

/// The most a request's body holds: its pictures and videos ride in it as `data:` URLs.
pub(crate) const MAX_BODY: usize = 256 << 20;

#[derive(Deserialize)]
pub(crate) struct Asked {
    model: String,
    #[serde(default)]
    input: Option<Input>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<u64>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    reasoning: Option<Reasoning>,
    #[serde(default)]
    text: Option<Wording>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
    #[serde(default)]
    stream: Option<bool>,
    /// The response it goes on from.
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    /// The three before, read.
    #[serde(skip)]
    offered: Offered,
    /// That its conversation is summed up once it passes so many tokens.
    #[serde(default)]
    context_management: Option<Vec<Managed>>,
    /// What it asks that no function here serves: refused where it would change the answer, else let be.
    #[serde(default)]
    conversation: Option<Value>,
    #[serde(default)]
    background: Option<bool>,
}

impl Asked {
    /// The JSON schema its answer must follow. None: plain words.
    fn schema(&self) -> Result<Option<Value>, Refusal> {
        let Some(format) = self.text.as_ref().and_then(|text| text.format.as_ref()) else { return Ok(None) };
        match format["type"].as_str() {
            Some("json_schema") if format["schema"].is_object() => Ok(Some(format["schema"].clone())),
            Some("json_schema") => Err(invalid("invalid_request", "`text.format.schema` must be a JSON schema, an object.")),
            Some("json_object") => Ok(Some(json!({"type": "object"}))),
            _ => Ok(None),
        }
    }
}

#[derive(Deserialize)]
struct Managed {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    compact_threshold: Option<u64>,
}

/// How the answer is written: `text.format`.
#[derive(Deserialize)]
struct Wording {
    #[serde(default)]
    format: Option<Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    Items(Vec<Item>),
}

#[derive(Default, Deserialize)]
struct Item {
    #[serde(default, rename = "type")]
    kind: String,
    #[serde(default)]
    role: String,
    #[serde(default)]
    content: Option<Content>,
    /// A `reasoning` item's, from a server that keeps its thinking to itself.
    #[serde(default)]
    summary: Option<Vec<Part>>,
    /// A `function_call`'s, and which one a `function_call_output` answers.
    #[serde(default)]
    call_id: String,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    name: String,
    #[serde(default)]
    arguments: String,
    #[serde(default)]
    output: Option<Content>,
    /// A `compaction` item's.
    #[serde(default)]
    encrypted_content: String,
}

impl Item {
    /// What a `reasoning` item says was thought: its text, else its summary.
    fn thinking(&self) -> String {
        let said = |parts: &[Part]| parts.iter().map(|part| part.text.as_str()).collect::<Vec<_>>().join("\n\n");
        let text = match &self.content {
            Some(Content::Text(text)) => text.clone(),
            Some(Content::Parts(parts)) => said(parts),
            None => String::new(),
        };
        if text.is_empty() { said(self.summary.as_deref().unwrap_or_default()) } else { text }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
struct Part {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    refusal: String,
    /// The Responses API's string; Chat Completions' `{url}` is read too.
    #[serde(default)]
    image_url: Option<Value>,
    #[serde(default)]
    video_url: Option<Value>,
    #[serde(default)]
    file_id: Option<String>,
}

#[derive(Deserialize)]
struct Reasoning {
    #[serde(default)]
    effort: Option<String>,
}

/// One piece of a message, in order: words, or a file by its digest and kind.
#[derive(Clone)]
enum Piece {
    Words(String),
    File { kind: &'static str, file: String },
}

/// The fields that hold a question's files, and the kind each holds.
const FILES: [(&str, &str); 2] = [("images", "image"), ("videos", "video")];

/// One turn of the conversation: who spoke, what was said, and for an answer what was thought before it and called after it.
#[derive(Clone, Default)]
struct Turn {
    role: &'static str,
    thinking: String,
    pieces: Vec<Piece>,
    /// `{id, name, arguments}` each.
    calls: Vec<Value>,
    /// The id of the call a `tool` turn answers.
    call: String,
    /// It's what the conversation begins with in place of its older messages.
    summary: Option<Summary>,
}

impl Turn {
    /// The turn a function's own `message` was: `{role, text, images, videos, thinking, calls, call}`, its text a prompt's `{text, references}` or words.
    fn of(role: &'static str, message: &Map<String, Value>, text: &str) -> Self {
        let mut pieces = vec![];
        for (field, kind) in FILES {
            let files = message.get(field).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str);
            pieces.extend(files.map(|file| Piece::File { kind, file: file.to_owned() }));
        }
        let said = message.get(text).unwrap_or(&Value::Null);
        let words = said.as_str().or_else(|| said["text"].as_str()).unwrap_or_default();
        let mut files: Vec<(usize, usize, Piece)> = vec![];
        for reference in said["references"].as_array().into_iter().flatten() {
            let (Some(key), Some(file)) = (reference["key"].as_str(), reference["file"].as_str()) else { continue };
            let kind = if reference["type"] == "video" { "video" } else { "image" };
            let mention = format!("<{key}>");
            let at = words.find(&mention);
            files.push((at.unwrap_or(0), at.map_or(0, |_| mention.len()), Piece::File { kind, file: file.to_owned() }));
        }
        files.sort_by_key(|&(at, ..)| at);
        let mut from = 0;
        for (at, len, file) in files {
            pieces.extend(words.get(from..at).filter(|words| !words.is_empty()).map(|words| Piece::Words(words.to_owned())));
            pieces.push(file);
            from = from.max(at + len);
        }
        pieces.extend(words.get(from..).filter(|words| !words.is_empty()).map(|words| Piece::Words(words.to_owned())));
        let own = |field: &str| message.get(field).and_then(Value::as_str).unwrap_or_default().to_owned();
        let calls = message.get("calls").and_then(Value::as_array).cloned().unwrap_or_default();
        Self { role, thinking: own("thinking"), pieces, calls, call: own("call"), summary: None }
    }

    /// The turn one of a function's `messages` was, a `system` one aside.
    fn from_message(message: &Map<String, Value>) -> Self {
        let role = match message.get("role").and_then(Value::as_str) {
            Some("assistant") => "assistant",
            Some("tool") => "tool",
            _ => "user",
        };
        Self::of(role, message, "text")
    }

    /// It as a prompt says it: its words, each file mentioned where it stands (`<image_1>`, or the next number its words don't say
    /// themselves), and the files those mentions name.
    fn prompt(&self) -> Value {
        let (mut text, mut references) = (String::new(), vec![]);
        let (mut images, mut videos) = (0, 0);
        let typed = |mention: &str| self.pieces.iter().any(|piece| matches!(piece, Piece::Words(words) if words.contains(mention)));
        for piece in &self.pieces {
            let words = match piece {
                Piece::Words(words) => words.clone(),
                Piece::File { kind, file } => {
                    let n = if *kind == "image" { &mut images } else { &mut videos };
                    let key = loop {
                        *n += 1;
                        let key = format!("{kind}_{n}");
                        if !typed(&format!("<{key}>")) {
                            break key;
                        }
                    };
                    references.push(json!({"key": key, "type": kind, "file": file}));
                    format!("<{key}>")
                }
            };
            if !text.is_empty() && !text.ends_with(char::is_whitespace) && !words.starts_with(char::is_whitespace) {
                text.push(' ');
            }
            text.push_str(&words);
        }
        json!({"text": text, "references": references})
    }

    /// It as one of the `messages` of a function with a prompt.
    fn prompted(&self) -> Value {
        if let Some(summary) = &self.summary {
            return summary.opening("");
        }
        let mut message = json!({"role": self.role, "text": self.prompt(), "thinking": self.thinking});
        self.called(message.as_object_mut().expect("an object was just made"));
        message
    }

    fn called(&self, message: &mut Map<String, Value>) {
        if !self.calls.is_empty() {
            message.insert("calls".into(), Value::from(self.calls.clone()));
        }
        if self.role == "tool" {
            message.insert("call".into(), Value::from(self.call.clone()));
        }
    }

    fn think(&mut self, thinking: &str) {
        if !self.thinking.is_empty() && !thinking.is_empty() {
            self.thinking.push_str("\n\n");
        }
        self.thinking.push_str(thinking);
    }

    fn words(&self) -> String {
        let words: Vec<&str> = self.pieces.iter().filter_map(|piece| match piece { Piece::Words(words) => Some(words.as_str()), Piece::File { .. } => None }).collect();
        words.join("\n")
    }

    /// Its files, each into its field of `into`.
    fn files(&self, into: &mut Map<String, Value>) {
        for (field, kind) in FILES {
            let files: Vec<Value> = self.pieces.iter().filter_map(|piece| match piece { Piece::File { kind: of, file } if *of == kind => Some(Value::from(file.clone())), _ => None }).collect();
            if !files.is_empty() {
                into.insert(field.into(), Value::Array(files));
            }
        }
    }

    /// It as one of a function's `messages`.
    fn message(&self) -> Value {
        if let Some(summary) = &self.summary {
            return Self::from_message(summary.opening("").as_object().expect("a message is an object")).message();
        }
        let mut message = Map::new();
        message.insert("role".into(), Value::from(self.role));
        message.insert("text".into(), Value::from(self.words()));
        if !self.thinking.is_empty() {
            message.insert("thinking".into(), Value::from(self.thinking.clone()));
        }
        self.files(&mut message);
        self.called(&mut message);
        Value::Object(message)
    }
}

fn invalid(code: &str, message: impl Into<String>) -> Refusal {
    Refusal(Error::new(Kind::Validation, code, message))
}

impl Asked {
    pub(crate) fn read(body: &[u8]) -> Result<Self, Refusal> {
        let mut asked: Asked = serde_json::from_slice(body).map_err(|e| invalid("invalid_request", format!("Cozy couldn't read this Responses request: {e}")))?;
        let unserved = [
            ("conversation", asked.conversation.is_some(), "Go on from `previous_response_id`, or send the whole conversation in `input`."),
            ("background", asked.background == Some(true), "Use `stream`, or wait for the answer."),
        ];
        if let Some((name, _, instead)) = unserved.iter().find(|(_, asked, _)| *asked) {
            return Err(invalid("unsupported_parameter", format!("`{name}` isn't served. {instead}")));
        }
        if asked.context_management.iter().flatten().any(|managed| managed.kind != "compaction" || managed.compact_threshold.is_some_and(|tokens| tokens < 1000)) {
            return Err(invalid("invalid_context_management", "`context_management` takes `{\"type\": \"compaction\", \"compact_threshold\": 100000}`, with a threshold of 1000 tokens or more, or none."));
        }
        asked.offered = functions::offered(asked.tools.as_deref().unwrap_or_default(), asked.tool_choice.as_ref(), asked.parallel_tool_calls)?;
        Ok(asked)
    }

    /// The tokens past which its conversation is summed up, when it asks for that, if it names any.
    fn compacts_at(&self) -> Option<Option<u64>> {
        Some(self.context_management.as_ref()?.first()?.compact_threshold)
    }
}

/// What's asked of the project `named`: its id, and the conversation up to there.
async fn conversation(api: &Arc<Api>, named: &str, asked: &Arc<Asked>) -> Result<(String, Question), Refusal> {
    let (project, before) = {
        let store = api.projects.store(api, named).await.map_err(Refusal)?;
        let before = asked.previous_response_id.as_deref().map(|id| previous(api, &store, id)).transpose()?;
        (store.project_id().to_owned(), before)
    };
    let (q_api, q_project, q_asked) = (api.clone(), project.clone(), asked.clone());
    let question = tokio::task::spawn_blocking(move || question(&q_api, &q_project, &q_asked, before))
        .await
        .map_err(|e| Refusal(Error::new(Kind::Internal, "responses_task", e.to_string())))??;
    Ok((project, question))
}

/// The run that answers what was asked.
#[cfg(test)]
pub(crate) async fn run_of(api: &Arc<Api>, project: &str, asked: &Arc<Asked>) -> Result<RunRequest, Refusal> {
    let (project, question) = conversation(api, project, asked).await?;
    question.asks()?;
    call(api, &project, asked, question.system.clone()).await?.asking(&question.turns)
}

/// `POST /v1/projects/{id}/openai/responses`.
pub(crate) async fn create(State(api): State<Arc<Api>>, Path(project): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<Response, Refusal> {
    let asked = Arc::new(Asked::read(&body?)?);
    let answerer = api.clone();
    let within = project.clone();
    crate::project::vault::project_reply(&api, Some(&project), async move {
        let api = answerer;
        let (project, question) = conversation(&api, &within, &asked).await?;
        let key = format!("responses-{}", hex::encode(random()));
        let answering = if question.compacts {
            let call = call(&api, &project, &asked, question.system.clone()).await?;
            Answering::compacting(&api, &asked, call, key, question)
        } else {
            question.asks()?;
            let call = call(&api, &project, &asked, question.system.clone()).await?;
            let (run, tail) = compacting::submitted(&api, &key, &call.asking(&question.turns)?).await.map_err(Refusal)?;
            let id = run.id.to_string();
            if question.turns[0].summary.is_some() {
                compacting::keep_going(&api, &project, &id, &Window::of(&question.own, &question.turns), &run.id).await.map_err(Refusal)?;
            }
            let managed = asked.compacts_at().map(|at| Arc::new(Conversation { id, call, key, question, at }));
            Answering::new(&api, &asked, run, tail, managed)
        };
        if asked.stream == Some(true) {
            let stream = futures_util::stream::unfold(answering, Answering::next);
            return Ok(Sse::new(stream).keep_alive(KeepAlive::default()).into_response());
        }
        let response = answering.wait().await;
        Ok(Json(response).into_response())
    })
    .await
}

/// `POST /v1/projects/{id}/openai/responses/compact`: the conversation it names, summed up. Its `output` is the next request's `input`.
pub(crate) async fn compact(State(api): State<Arc<Api>>, Path(project): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<Response, Refusal> {
    let asked = Arc::new(Asked::read(&body?)?);
    let answerer = api.clone();
    let within = project.clone();
    crate::project::vault::project_reply(&api, Some(&project), async move {
        let api = answerer;
        let (project, question) = conversation(&api, &within, &asked).await?;
        let call = call(&api, &project, &asked, question.system.clone()).await?;
        let id = hex::encode(random());
        let (window, usage, _) = compacting::window_of(&api, &call, &format!("responses-{id}"), &question.own, &question.turns).await?;
        Ok(Json(json!({
            "id": format!("resp_{id}"),
            "object": "response.compaction",
            "created_at": crate::store::now_ms() / 1000,
            "output": [{"type": "compaction", "id": format!("cmp_{id}"), "encrypted_content": window.written()}],
            "usage": usage,
            "safety_identifier": null,
        }))
        .into_response())
    })
    .await
}

fn random() -> [u8; 12] {
    let mut bytes = [0; 12];
    getrandom::fill(&mut bytes).expect("the OS provides randomness");
    bytes
}

/// A seed no request had before, small enough for any JSON reader (53 bits).
fn seed() -> u64 {
    random().iter().take(7).fold(0_u64, |seed, byte| (seed << 8) | u64::from(*byte)) >> 3
}

/// What was said up to the end of a response, as its run holds it.
struct Before {
    system: String,
    turns: Vec<Turn>,
    /// The run it's kept by.
    run: String,
}

/// The conversation the response `id` ended: what its run was asked, then its answer, one stopped partway too; what was left of it, if any of
/// it was summed up (`compacting::keep`). Only a run of the project asked in, `store`: another's words, an encrypted one's among them, never go into this one's record.
fn previous(api: &Arc<Api>, store: &crate::project::ProjectStore, id: &str) -> Result<Before, Refusal> {
    let gone = || Refusal(Error::new(Kind::NotFound, "previous_response_not_found", format!("This project has no answered response {id}.")).remedy("Ask at the address of the project it was answered in, or send the whole conversation in `input`: after a compaction, its `compaction` item."));
    let run = id.strip_prefix("resp_").ok_or_else(gone)?;
    let answer = |run: &str| -> Result<(crate::store::RunRow, Turn), Refusal> {
        let row = store.run(run).ok().flatten().ok_or_else(gone)?;
        let answer = answer_of(&api.calcifer.record(&row)?).ok_or_else(gone)?;
        Ok((row, answer))
    };
    if let Some((by, window, answered)) = compacting::kept(store, run) {
        let mut turns = window.turns();
        if answered {
            turns.push(answer(&by)?.1);
        }
        return Ok(Before { system: window.system, turns, run: by });
    }
    let (row, answer) = answer(run)?;
    let asked: Map<String, Value> = row.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok()).ok_or_else(gone)?;
    let mut system: Vec<String> = asked.get("system").and_then(Value::as_str).map(str::to_owned).into_iter().collect();
    let mut turns = vec![];
    for message in asked.get("messages").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_object) {
        match message.get("role").and_then(Value::as_str) {
            Some("system") => system.push(Turn::of("system", message, "text").words()),
            _ => turns.push(Turn::from_message(message)),
        }
    }
    turns.extend(Some(Turn::of("user", &asked, "prompt")).filter(|turn| !turn.pieces.is_empty()));
    turns.push(answer);
    system.retain(|said| !said.is_empty());
    Ok(Before { system: system.join("\n\n"), turns, run: run.to_owned() })
}

/// What `run` answered, as a turn of the conversation. None: nothing.
fn answer_of(run: &Run) -> Option<Turn> {
    let (calls, thinking) = called(run.result.as_ref(), run.id.as_str());
    let answer = answers(run.result.as_ref()).into_iter().map(|(_, text)| text).find(|text| !text.trim().is_empty());
    (answer.is_some() || !calls.is_empty()).then(|| Turn { role: "assistant", thinking, pieces: answer.into_iter().map(Piece::Words).collect(), calls, ..Turn::default() })
}

/// What a request asks.
struct Question {
    /// Its system turn: `instructions` and any system or developer message, else that of what it goes on from.
    system: String,
    /// The same without `instructions`, which an app sends again.
    own: String,
    /// The conversation, oldest first.
    turns: Vec<Turn>,
    /// It asks for that to be summed up, and for no answer.
    compacts: bool,
    /// The run that keeps what it goes on from.
    after: Option<String>,
}

impl Question {
    /// Refuses one that asks nothing.
    fn asks(&self) -> Result<(), Refusal> {
        let Some(last) = self.turns.last() else {
            return Err(invalid("input_empty", "The request asks nothing: it has no user message."));
        };
        if last.role == "assistant" {
            return Err(invalid("unsupported_input", "The last item must be a user's message, or what a function returned: Cozy's models answer it, and don't go on with an answer."));
        }
        if last.role == "user" && (last.summary.is_some() || !last.pieces.iter().any(|piece| match piece { Piece::Words(words) => !words.trim().is_empty(), Piece::File { .. } => true })) {
            return Err(invalid("input_empty", "The request asks nothing: its last user message is empty."));
        }
        Ok(())
    }
}

/// What the request asks, each picture or video held for its project's runs. What one side says in several messages in a row is one turn.
fn question(api: &Arc<Api>, project: &str, asked: &Asked, before: Option<Before>) -> Result<Question, Refusal> {
    let mut system: Vec<String> = vec![];
    let mut compacts = false;
    let (held, mut turns, after) = before.map_or_else(Default::default, |before| (before.system, before.turns, Some(before.run)));
    // What was thought before the answer that follows it.
    let mut thought: Vec<String> = vec![];
    let plain;
    let items = match &asked.input {
        Some(Input::Text(text)) => {
            plain = [Item { content: Some(Content::Text(text.clone())), ..Item::default() }];
            &plain[..]
        }
        Some(Input::Items(items)) => items,
        None => &[],
    };
    for item in items {
        if compacts {
            return Err(invalid("unsupported_input", "A `compaction_trigger` is the last item of `input`."));
        }
        match item.kind.as_str() {
            "" | "message" => {}
            "reasoning" => {
                thought.extend(Some(item.thinking()).filter(|text| !text.is_empty()));
                continue;
            }
            "function_call" => {
                let thinking = std::mem::take(&mut thought).join("\n\n");
                let name = functions::joined(item.namespace.as_deref(), &item.name);
                let turn = turn_of(&mut turns, "assistant");
                turn.think(&thinking);
                turn.calls.push(json!({"id": item.call_id, "name": name, "arguments": item.arguments}));
                continue;
            }
            "function_call_output" => {
                let made = turns.iter().rev().find(|turn| turn.role != "tool");
                if !made.is_some_and(|made| made.calls.iter().any(|call| call["id"] == item.call_id.as_str())) {
                    return Err(invalid("unsupported_input", format!("The `function_call_output` of {:?} has no `function_call` just before it.", item.call_id)));
                }
                let pieces = pieces(api, project, item.output.as_ref())?;
                turns.push(Turn { role: "tool", pieces, call: item.call_id.clone(), ..Turn::default() });
                continue;
            }
            // It stands for everything before it.
            "compaction" => {
                let window = Window::read(&item.encrypted_content).ok_or_else(|| invalid("invalid_compaction", "Cozy didn't write this `compaction` item, or it was changed. Send the messages it stands for."))?;
                turns = window.turns();
                system = Some(window.system).filter(|said| !said.is_empty()).into_iter().collect();
                thought.clear();
                continue;
            }
            "compaction_trigger" => {
                compacts = true;
                continue;
            }
            kind => return Err(invalid("unsupported_input", format!("Cozy's models read messages, function calls and what those returned, not `{kind}` items."))),
        }
        if matches!(item.role.as_str(), "system" | "developer")
            && let Some(Content::Parts(parts)) = &item.content
            && parts.iter().any(|part| matches!(part.kind.as_str(), "input_image" | "input_video"))
        {
            return Err(invalid("unsupported_input", "System and developer messages accept text only."));
        }
        let parts = pieces(api, project, item.content.as_ref())?;
        let role = match item.role.as_str() {
            "system" | "developer" => {
                system.extend(parts.into_iter().filter_map(|piece| match piece {
                    Piece::Words(words) => Some(words),
                    Piece::File { .. } => None,
                }));
                continue;
            }
            "" | "user" => "user",
            "assistant" => "assistant",
            role => return Err(invalid("unsupported_input", format!("Cozy's models read `user`, `assistant`, `system` and `developer` messages, not a `{role}` one."))),
        };
        let thinking = std::mem::take(&mut thought).join("\n\n");
        let turn = turn_of(&mut turns, role);
        turn.pieces.extend(parts);
        if role == "assistant" {
            turn.think(&thinking);
        }
    }
    let instructions = asked.instructions.iter().filter(|said| !said.is_empty()).cloned();
    if system.is_empty() && asked.instructions.as_ref().is_none_or(String::is_empty) {
        system.push(held);
    }
    let own = system.join("\n\n");
    let system = instructions.chain(system).collect::<Vec<_>>().join("\n\n");
    Ok(Question { system, own, turns, compacts, after })
}

/// The turn `role` is speaking in, begun if the other side spoke last.
fn turn_of<'a>(turns: &'a mut Vec<Turn>, role: &'static str) -> &'a mut Turn {
    if turns.last().is_none_or(|turn| turn.role != role || turn.summary.is_some()) {
        turns.push(Turn { role, ..Turn::default() });
    }
    turns.last_mut().expect("a turn was just made")
}

fn pieces(api: &Arc<Api>, project: &str, content: Option<&Content>) -> Result<Vec<Piece>, Refusal> {
    match content {
        Some(Content::Text(text)) => Ok(vec![Piece::Words(text.clone())]),
        Some(Content::Parts(parts)) => parts.iter().map(|part| piece(api, project, part)).collect(),
        None => Ok(vec![]),
    }
}

fn piece(api: &Arc<Api>, project: &str, part: &Part) -> Result<Piece, Refusal> {
    let kind = match part.kind.as_str() {
        "input_text" | "output_text" | "text" => return Ok(Piece::Words(part.text.clone())),
        "refusal" => return Ok(Piece::Words(part.refusal.clone())),
        "input_image" => "image",
        "input_video" => "video",
        other => return Err(invalid("unsupported_input", format!("Cozy's models read words, pictures and videos, not `{other}`."))),
    };
    if let Some(file) = part.file_id.as_deref().filter(|file| !file.is_empty()) {
        return Ok(Piece::File { kind, file: file.to_owned() });
    }
    let url = match (kind, &part.image_url, &part.video_url) {
        ("image", Some(url), _) | ("video", _, Some(url)) => url.as_str().or_else(|| url.get("url").and_then(Value::as_str)).unwrap_or_default(),
        _ => "",
    };
    let Some((_, data)) = url.strip_prefix("data:").and_then(|rest| rest.split_once(";base64,")) else {
        return Err(invalid("url_input_unsupported", format!("Send the {kind} as a `data:` URL, or as `file_id`: a file Calcifer holds, by its sha256.")));
    };
    let bytes = base64::engine::general_purpose::STANDARD.decode(data.trim()).map_err(|_| invalid("invalid_data_url", format!("The {kind}'s `data:` URL isn't base64.")))?;
    let digest = crate::runs::files::hold_in(api, project, &bytes).map_err(Refusal)?;
    Ok(Piece::File { kind, file: digest.to_string() })
}

/// The function `model` names as a request calls it, but for the conversation.
#[derive(Clone)]
struct Call {
    run: RunRequest,
    /// Its fields' names.
    fields: Vec<String>,
    /// The field its question goes in, for one that reads each file where it's mentioned.
    prompt: Option<String>,
    /// Its fields filled from the request. A `system` it has no field for goes with its messages.
    input: Map<String, Value>,
}

impl Call {
    /// The project it's asked in, by its id.
    fn project(&self) -> &str {
        self.run.project.as_deref().unwrap_or_default()
    }

    fn has(&self, name: &str) -> bool {
        self.fields.iter().any(|field| field == name)
    }

    /// The run of `input`.
    fn with(&self, mut input: Map<String, Value>) -> RunRequest {
        let apart = self.has("system") && (self.prompt.is_some() || !input.contains_key("messages"));
        if !apart
            && let Some(system) = input.remove("system")
            && self.prompt.is_none()
            && let Some(Value::Array(messages)) = input.get_mut("messages")
        {
            messages.insert(0, json!({"role": "system", "text": system}));
        }
        RunRequest { input: Some(input), ..self.run.clone() }
    }

    /// The run that answers `turns`, the last of them the question.
    fn asking(&self, turns: &[Turn]) -> Result<RunRequest, Refusal> {
        let target = &self.run.target;
        let mut input = self.input.clone();
        let (last, earlier) = turns.split_last().expect("a question has its turn");
        if !earlier.is_empty() && !self.has("messages") {
            return Err(invalid("conversation_unsupported", format!("{target} answers one question and reads no conversation: send one user message, or name a function that reads one in `model`, as `qwen3.5/write`.")));
        }
        if let Some(prompt) = &self.prompt {
            // What a function returned is no prompt: the conversation ends with it.
            let earlier = if last.role == "tool" { turns } else { earlier };
            if last.role != "tool" {
                input.insert(prompt.clone(), last.prompt());
            }
            if !earlier.is_empty() {
                input.insert("messages".into(), earlier.iter().map(Turn::prompted).collect());
            }
        } else if !earlier.is_empty() || (last.words().trim().is_empty() && self.has("messages")) {
            // One question with words goes as `prompt` does; anything more, as `messages`.
            input.insert("messages".into(), turns.iter().map(Turn::message).collect());
        } else if !self.has("prompt") {
            return Err(invalid("model_reads_no_text", format!("{target} takes no prompt: name a function that answers words, as `qwen3.5/write`.")));
        } else if last.words().trim().is_empty() {
            return Err(invalid("input_empty", format!("{target} needs words: its user message has none.")));
        } else {
            input.insert("prompt".into(), Value::from(last.words()));
            last.files(&mut input);
        }
        Ok(self.with(input))
    }
}

async fn call(api: &Arc<Api>, project: &str, asked: &Asked, system: String) -> Result<Call, Refusal> {
    let (target, checkpoint) = match asked.model.split_once(':') {
        Some((target, checkpoint)) => (target.trim(), Some(checkpoint.trim())),
        None => (asked.model.trim(), None),
    };
    if target.is_empty() {
        return Err(invalid("model_required", "Name the function that answers in `model`, as `cozy run` names it: `qwen3/write`."));
    }
    let hub = crate::runs::hub(api, "");
    let on = crate::placement::candidates(api, &crate::placement::Work::for_project(Some(project)))
        .map_err(Refusal)?
        .machines
        .into_iter()
        .next()
        .unwrap_or_else(|| crate::runs::default_on(api));
    let root = crate::project::named(api, project).map_err(Refusal)?;
    let scope = crate::private_io::of_output(&crate::project::landing(&root)).map_err(Refusal)?;
    let described = crate::private_io::context(scope, crate::runs::target::describe(api, &hub, target, None, None, &on)).await.map_err(Refusal)?;
    let fields: Vec<(String, Value)> = (described.request.as_ref().and_then(|request| request["fields"].as_array()).into_iter().flatten())
        .filter_map(|field| Some((field["name"].as_str()?.to_owned(), field["type"].clone())))
        .collect();
    let has = |name: &str| fields.iter().any(|(field, _)| field == name);
    let mut input = Map::new();
    let schema = asked.schema()?;
    if schema.is_some() && !has("schema") {
        return Err(invalid("unsupported_parameter", format!("{target} can't hold its answer to a JSON schema: leave out `text.format`.")));
    }
    let tools = asked.offered.tools.clone();
    if tools.is_some() && !has("tools") {
        return Err(invalid("unsupported_parameter", format!("{target} calls no functions: leave out `tools`, or name a function that does in `model`, as `qwen3.5/write`.")));
    }
    if !system.is_empty() {
        input.insert("system".into(), system.into());
    }
    let mut set = |field: &str, value: Option<Value>| {
        if let Some(value) = value.filter(|_| has(field)) {
            input.insert(field.into(), value);
        }
    };
    set("max_tokens", asked.max_output_tokens.map(Value::from));
    set("temperature", asked.temperature.map(Value::from));
    set("top_p", asked.top_p.map(Value::from));
    set("seed", Some(Value::from(seed())));
    set("schema", schema);
    set("tools", tools);
    match asked.reasoning.as_ref().and_then(|reasoning| reasoning.effort.as_deref()) {
        Some("none") => set("thinking", Some(Value::Bool(false))),
        Some(effort) => {
            set("thinking", Some(Value::Bool(true)));
            set("reasoning_effort", Some(Value::from(effort)));
        }
        None => {}
    }
    let slot = |entry: &Value| -> Vec<String> {
        ::api::interface::models(entry).iter().filter_map(::api::interface::slot_param).map(str::to_owned).collect()
    };
    let terms = match checkpoint {
        Some(checkpoint) => {
            let slots = described.function.as_deref().and_then(|function| ::api::interface::entrypoint(&described.interface, function)).map(slot).unwrap_or_default();
            let slot = slots.iter().find(|slot| *slot == "model").or_else(|| slots.first()).cloned().unwrap_or_else(|| "model".into());
            vec![format!("model.{slot}={checkpoint}")]
        }
        None => vec![],
    };
    let prompt = fields.iter().find(|(_, ty)| ty.get("prompt").is_some()).map(|(prompt, _)| prompt.clone());
    let run = RunRequest { target: target.to_owned(), terms, project: Some(project.to_owned()), hub, plain: true, priority: urgency(&described.interface, described.function.as_deref()), ..Default::default() };
    Ok(Call { run, fields: fields.into_iter().map(|(name, _)| name).collect(), prompt, input })
}

/// How urgent a call of `function` is: someone waits for words (`answers`); a picture or a video is a render like any other (cl-1607).
fn urgency(interface: &Value, function: Option<&str>) -> Priority {
    let interface = ::api::interface::Interface::parse(interface).ok();
    let callable = function.zip(interface.as_ref()).and_then(|(name, interface)| interface.callables.iter().find(|callable| callable.name == name));
    let answers = callable.is_some_and(|callable| {
        ::api::calcifer::tool::output_kind(callable).is_none() && callable.result.fields.iter().any(|field| matches!(field.name.as_str(), "text" | "texts"))
    });
    if answers { Priority::Interactive } else { Priority::Normal }
}

/// One output item as it is answered: its key (`text`, `texts/2`), its id and the words said of it. `thinking`: it's the `reasoning` item
/// before that answer, and `done` once it's whole. `call`: it's a call after that answer, `{id, name}`, and its words are the arguments.
struct Said {
    key: String,
    thinking: bool,
    call: Option<Value>,
    id: String,
    words: String,
    done: bool,
}

/// A `compaction` item's key. Its words are its content.
const COMPACTION: &str = "compaction";

impl Said {
    /// Its one part, saying `text`.
    fn part(&self, text: &str) -> Value {
        match self.thinking {
            true => json!({"type": "reasoning_text", "text": text}),
            false => json!({"type": "output_text", "text": text, "annotations": []}),
        }
    }

    /// It as an item of the Responses API, of a response at `status`, with `content`.
    fn item(&self, status: &str, content: Value) -> Value {
        let status = match status {
            _ if self.done => "completed",
            "in_progress" | "completed" => status,
            _ => "incomplete",
        };
        if self.key == COMPACTION {
            return json!({"type": "compaction", "id": self.id, "encrypted_content": content});
        }
        if let Some(call) = &self.call {
            let (namespace, name) = functions::split(call["name"].as_str().unwrap_or_default());
            let mut item = json!({"type": "function_call", "id": self.id, "call_id": call["id"], "name": name, "arguments": content, "status": status});
            if let Some(namespace) = namespace {
                item["namespace"] = namespace.into();
            }
            return item;
        }
        match self.thinking {
            true => json!({"type": "reasoning", "id": self.id, "status": status, "summary": [], "content": content}),
            false => json!({"type": "message", "id": self.id, "status": status, "role": "assistant", "content": content}),
        }
    }

    fn whole(&self, status: &str) -> Value {
        let plain = self.call.is_some() || self.key == COMPACTION;
        let content = if plain { Value::from(self.words.as_str()) } else { json!([self.part(&self.words)]) };
        self.item(status, content)
    }
}

/// A response's conversation, summed up once it's `long`.
struct Conversation {
    /// The response's id, without `resp_`.
    id: String,
    call: Call,
    /// Its run's key.
    key: String,
    question: Question,
    /// The tokens its app named for that.
    at: Option<u64>,
}

impl Conversation {
    /// Past what its app named, up to what can be read; else as a chat is.
    fn long(&self, room: Room) -> bool {
        self.at.map_or_else(|| room.tight(), |at| room.tokens >= at || Room { target: room.limit, ..room }.tight())
    }

    /// `run` answered it, and left it too long.
    async fn answered(self: Arc<Self>, api: Arc<Api>, run: Run) -> Worked {
        let turns: Vec<Turn> = self.question.turns.iter().cloned().chain(answer_of(&run)).collect();
        let summed = async {
            let Some(Summed { turns, by, .. }) = compacting::sum_up(&api, &self.call, &self.key, &turns, Room::left(run.result.as_ref()), None).await? else { return Ok::<_, Error>(None) };
            let window = Window::of(&self.question.own, &turns);
            compacting::keep(&api, self.call.project(), &self.id, &window, &by, false).await?;
            Ok(Some(window.written()))
        };
        match summed.await {
            Ok(item) => Worked { item, ..Worked::default() },
            Err(failed) => Worked { failed: Some(failed), ..Worked::default() },
        }
    }

    /// Its model refused it, at `room`: summed up, it's asked again.
    async fn refused(self: Arc<Self>, api: Arc<Api>, room: Room) -> Worked {
        let again = async {
            let turns = &self.question.turns;
            // What a function returned stays with its call.
            let (asked, earlier) = turns.split_last().filter(|(last, _)| last.role == "user").map_or((None, &turns[..]), |(last, earlier)| (Some(last), earlier));
            let summed = compacting::sum_up(&api, &self.call, &self.key, earlier, Some(room), asked).await?;
            let Some(Summed { turns, .. }) = summed else { return Err(compacting::too_long(&self.call, earlier, asked, room)) };
            let turns: Vec<Turn> = turns.into_iter().chain(asked.cloned()).collect();
            let (own, key) = (self.question.own.clone(), format!("{}-next", self.key));
            let window = Window::of(&own, &turns);
            let (run, tail) = compacting::submitted(&api, &key, &self.call.asking(&turns).map_err(|refusal| refusal.0)?).await?;
            compacting::keep_going(&api, self.call.project(), &self.id, &window, &run.id).await?;
            let question = Question { system: self.question.system.clone(), own, turns, compacts: false, after: self.question.after.clone() };
            Ok((window.written(), Self { id: self.id.clone(), call: self.call.clone(), key, question, at: self.at }, run, tail))
        };
        match again.await {
            Ok((item, conversation, run, tail)) => Worked { item: Some(item), next: Some((Arc::new(conversation), run, tail)), ..Worked::default() },
            Err(error) if error.code == compaction::TOO_LONG => Worked { failed: Some(error), ..Worked::default() },
            Err(error) => {
                let said = format!("This conversation is {} tokens and its model reads {} at most. Cozy couldn't sum it up: {}.", room.tokens, room.limit, crate::project::inner(&error.message));
                Worked { failed: Some(Error::new(Kind::Validation, compaction::TOO_LONG, said)), ..Worked::default() }
            }
        }
    }
}

/// What came of summing a response's conversation up.
#[derive(Default)]
struct Worked {
    /// Its `compaction` item's content. None: there was nothing to sum up.
    item: Option<String>,
    usage: Value,
    /// The run that answers it then.
    next: Option<(Arc<Conversation>, Run, broadcast::Receiver<(RunId, Event)>)>,
    failed: Option<Error>,
}

/// A response as its run goes: what is to be said next, and what was.
struct Answering {
    api: Arc<Api>,
    id: String,
    /// The run that answers it. None: it's only summed up.
    run: Option<RunId>,
    /// The id of that run's project.
    project: Option<String>,
    /// Asked to be summed up when it gets long.
    managed: Option<Arc<Conversation>>,
    /// Its conversation being summed up, and how its answer ended before that.
    work: Option<BoxFuture<'static, Worked>>,
    last: Option<(&'static str, Value, Value)>,
    echo: Value,
    created_at: i64,
    tail: broadcast::Receiver<(RunId, Event)>,
    stop: watch::Receiver<bool>,
    sequence: u64,
    pending: VecDeque<Value>,
    /// Each event is sent as it comes, so words said can't be taken back.
    streams: bool,
    heard: Heard,
    items: Vec<Said>,
    /// Its run ended: its last events are queued, and leaving cancels nothing.
    ended: bool,
}

impl Answering {
    /// The response to `run` as it was recorded: made and going, or (a memoized answer) ended at once.
    fn new(api: &Arc<Api>, asked: &Asked, run: Run, tail: broadcast::Receiver<(RunId, Event)>, managed: Option<Arc<Conversation>>) -> Self {
        let mut answering = Self::begun(api, asked, run.id.to_string(), run.created_at_ms / 1000, tail);
        answering.managed = managed;
        answering.follow(run);
        answering
    }

    /// The response to a request that `question`'s conversation be summed up, and no more.
    fn compacting(api: &Arc<Api>, asked: &Asked, call: Call, key: String, question: Question) -> Self {
        let mut answering = Self::begun(api, asked, hex::encode(random()), crate::store::now_ms() / 1000, api.calcifer.subscribe());
        answering.compaction();
        let (api, id) = (api.clone(), answering.id.clone());
        answering.work = Some(
            async move {
                let item = async {
                    let (window, usage, by) = compacting::window_of(&api, &call, &key, &question.own, &question.turns).await?;
                    // Sent whole, with nothing to sum up, it has no run to belong to: its item is all there is of it.
                    if let Some(by) = by.or(question.after) {
                        compacting::keep(&api, call.project(), &id, &window, &by, false).await.map_err(Refusal)?;
                    }
                    Ok::<_, Refusal>((window.written(), usage))
                };
                match item.await {
                    Ok((item, usage)) => Worked { item: Some(item), usage, ..Worked::default() },
                    Err(Refusal(failed)) => Worked { failed: Some(failed), ..Worked::default() },
                }
            }
            .boxed(),
        );
        answering
    }

    fn begun(api: &Arc<Api>, asked: &Asked, id: String, created_at: i64, tail: broadcast::Receiver<(RunId, Event)>) -> Self {
        let echo = json!({
            "model": asked.model,
            "instructions": asked.instructions,
            "max_output_tokens": asked.max_output_tokens,
            "temperature": asked.temperature,
            "top_p": asked.top_p,
            "metadata": asked.metadata.clone().unwrap_or_default(),
            "previous_response_id": asked.previous_response_id,
            "parallel_tool_calls": asked.parallel_tool_calls.unwrap_or(true),
            "tool_choice": asked.tool_choice.clone().unwrap_or_else(|| "auto".into()),
            "tools": asked.offered.given,
            "text": {"format": asked.text.as_ref().and_then(|text| text.format.clone()).unwrap_or_else(|| json!({"type": "text"}))},
        });
        let mut answering = Self {
            api: api.clone(),
            id,
            run: None,
            project: None,
            managed: None,
            work: None,
            last: None,
            echo,
            created_at,
            tail,
            stop: api.stop_signal(),
            sequence: 0,
            pending: VecDeque::new(),
            streams: asked.stream == Some(true),
            heard: Heard::default(),
            items: vec![],
            ended: false,
        };
        answering.say(json!({"type": "response.created", "response": answering.response("in_progress", Value::Null)}));
        answering.say(json!({"type": "response.in_progress", "response": answering.response("in_progress", Value::Null)}));
        answering
    }

    fn follow(&mut self, run: Run) {
        (self.run, self.project, self.heard) = (Some(run.id.clone()), run.project_id.clone(), Heard::default());
        if matches!(run.status, Status::Completed | Status::Failed | Status::Canceled) {
            self.finish(&run);
        }
    }

    /// The `compaction` item being made, said as added the first time.
    fn compaction(&mut self) -> usize {
        if let Some(at) = self.items.iter().position(|item| item.key == COMPACTION && !item.done) {
            return at;
        }
        let at = self.items.len();
        let id = format!("cmp_{}_{at}", self.id);
        let item = Said { key: COMPACTION.to_owned(), thinking: false, call: None, id: id.clone(), words: String::new(), done: false };
        self.say(json!({"type": "response.output_item.added", "output_index": at, "item": item.whole("in_progress")}));
        self.say(json!({"type": "response.compaction.compacting", "output_index": at, "item_id": id}));
        self.items.push(item);
        at
    }

    /// Its conversation was summed up, or wasn't.
    fn worked(&mut self, Worked { item, usage, next, failed }: Worked) {
        if let Some(content) = item {
            let at = self.compaction();
            (self.items[at].words, self.items[at].done) = (content, true);
            let item = self.items[at].whole("completed");
            self.say(json!({"type": "response.output_item.done", "output_index": at, "item": item}));
        }
        if let Some((conversation, run, tail)) = next {
            (self.managed, self.tail) = (Some(conversation), tail);
            return self.follow(run);
        }
        self.ended = true;
        match (failed, self.last.take()) {
            (Some(error), None) => {
                self.items.retain(|item| item.done);
                self.fail(&error.code, &error.message);
            }
            // Its answer stands all the same.
            (failed, Some((status, usage, incomplete))) => {
                if let Some(error) = failed {
                    tracing::warn!(response = %self.id, "a conversation wasn't summed up: {}", error.code);
                }
                self.end(status, usage, incomplete);
            }
            (None, None) => self.end("completed", usage, Value::Null),
        }
    }

    fn end(&mut self, status: &str, usage: Value, incomplete_details: Value) {
        let response = self.response_with_meta(status, Value::Null, usage, incomplete_details);
        self.say(json!({"type": format!("response.{status}"), "response": response}));
    }

    /// The Response as it stands, at `status`.
    fn response(&self, status: &str, error: Value) -> Value {
        self.response_with_meta(status, error, Value::Null, Value::Null)
    }

    fn response_with_meta(
        &self,
        status: &str,
        error: Value,
        usage: Value,
        incomplete_details: Value,
    ) -> Value {
        let mut response = json!({
            "id": format!("resp_{}", self.id),
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "error": error,
            "incomplete_details": incomplete_details,
            "output": self.items.iter().map(|item| item.whole(status)).collect::<Vec<_>>(),
            "usage": usage,
        });
        if let (Some(response), Some(echo)) = (response.as_object_mut(), self.echo.as_object()) {
            response.extend(echo.clone());
        }
        response
    }

    fn say(&mut self, mut event: Value) {
        event["sequence_number"] = self.sequence.into();
        self.sequence += 1;
        self.pending.push_back(event);
    }

    fn place(&self, key: &str, thinking: bool) -> Option<usize> {
        self.items.iter().position(|item| item.key == key && item.thinking == thinking && item.call.is_none())
    }

    /// Item `key`'s place, or its thinking's, said as added the first time. Its thinking is whole once its words begin.
    fn item(&mut self, key: &str, thinking: bool) -> usize {
        if let Some(at) = self.place(key, thinking) {
            return at;
        }
        if !thinking && let Some(thought) = self.place(key, true) {
            self.thought(thought);
        }
        let at = self.items.len();
        let id = format!("{}_{}_{}", if thinking { "rs" } else { "msg" }, self.id, key.replace('/', "_"));
        let item = Said { key: key.to_owned(), thinking, call: None, id: id.clone(), words: String::new(), done: false };
        self.say(json!({"type": "response.output_item.added", "output_index": at, "item": item.item("in_progress", json!([]))}));
        self.say(json!({"type": "response.content_part.added", "item_id": id, "output_index": at, "content_index": 0, "part": item.part("")}));
        self.items.push(item);
        at
    }

    /// The thinking at `at` is whole.
    fn thought(&mut self, at: usize) {
        self.items[at].done = true;
        let item = &self.items[at];
        let (id, text, part, whole) = (item.id.clone(), item.words.clone(), item.part(&item.words), item.whole("completed"));
        self.say(json!({"type": "response.reasoning_text.done", "item_id": id, "output_index": at, "content_index": 0, "text": text}));
        self.say(json!({"type": "response.content_part.done", "item_id": id, "output_index": at, "content_index": 0, "part": part}));
        self.say(json!({"type": "response.output_item.done", "output_index": at, "item": whole}));
    }

    /// The model's `call` in the answer `key`, whole.
    fn call(&mut self, key: &str, mut call: Value) {
        let at = self.items.len();
        let arguments = call["arguments"].take().as_str().unwrap_or_default().to_owned();
        let id = call["id"].as_str().unwrap_or_default().replacen("call", "fc", 1);
        let mut item = Said { key: key.to_owned(), thinking: false, call: Some(call), id: id.clone(), words: arguments.clone(), done: false };
        self.say(json!({"type": "response.output_item.added", "output_index": at, "item": item.item("in_progress", "".into())}));
        self.say(json!({"type": "response.function_call_arguments.delta", "item_id": id, "output_index": at, "delta": arguments}));
        self.say(json!({"type": "response.function_call_arguments.done", "item_id": id, "output_index": at, "arguments": arguments}));
        item.done = true;
        self.say(json!({"type": "response.output_item.done", "output_index": at, "item": item.whole("completed")}));
        self.items.push(item);
    }

    fn words(&mut self, key: &str, thinking: bool, new: &str) {
        let at = self.item(key, thinking);
        if new.is_empty() || self.items[at].done {
            return;
        }
        self.items[at].words.push_str(new);
        let id = self.items[at].id.clone();
        self.say(match thinking {
            true => json!({"type": "response.reasoning_text.delta", "item_id": id, "output_index": at, "content_index": 0, "delta": new}),
            false => json!({"type": "response.output_text.delta", "item_id": id, "output_index": at, "content_index": 0, "delta": new, "logprobs": []}),
        });
    }

    /// What was said is no part of the run's answer: another attempt at it answers otherwise. A stream can't take words back, so it
    /// ends here; an answer not sent yet starts over.
    fn over(&mut self) {
        if !self.streams {
            self.items.retain(|item| item.key == COMPACTION);
            return;
        }
        self.give_up("answer_restarted", "The run started over and answers differently. Words already sent can't be taken back, so this response ends here. Ask again.");
    }

    /// Ends the response before its run ended, and the run with it.
    fn give_up(&mut self, code: &str, message: &str) {
        if !std::mem::replace(&mut self.ended, true) {
            self.cancel("a response that can't go on");
        }
        self.fail(code, message);
    }

    fn fail(&mut self, code: &str, message: &str) {
        let response = self.response("failed", json!({"code": code, "message": message}));
        self.say(json!({"type": "response.failed", "response": response}));
    }

    fn cancel(&self, what: &str) {
        if let Some(run) = &self.run
            && let Err(e) = self.api.calcifer.cancel(run)
        {
            tracing::warn!(%run, "canceling {what}: {e}");
        }
    }

    /// What is live of its run now, past what was said, and its end if it ended: after a stream that fell behind.
    async fn caught_up(&mut self) {
        let Some(run) = self.run.clone().filter(|_| self.work.is_none()) else { return };
        for event in self.api.calcifer.live_text(&run) {
            self.heard(event);
        }
        if self.ended {
            return;
        }
        match crate::api::as_it_stands(&self.api, self.project.as_deref(), &run).await {
            Ok(run) if matches!(run.status, Status::Completed | Status::Failed | Status::Canceled) => self.finish(&run),
            Ok(_) => {}
            Err(error) => self.give_up(&error.code, &error.message),
        }
    }

    /// Its run ended: each item's words whole as its result holds them, then the response as it ended.
    fn finish(&mut self, run: &Run) {
        if self.ended || self.work.is_some() {
            return;
        }
        let refused = run.reason.as_ref().and_then(|reason| Room::refused(&reason.code, &reason.message));
        // Asked again, it's summed up already.
        if let (Some(room), Some(managed)) = (refused, self.managed.clone().filter(|_| self.items.is_empty())) {
            self.work = Some(managed.refused(self.api.clone(), room).boxed());
            return;
        }
        self.ended = true;
        if run.status != Status::Completed {
            let code = run.reason.as_ref().map_or("failed", |reason| reason.code.as_str()).to_owned();
            let message = run.reason.as_ref().map_or_else(|| "The run failed.".to_owned(), |reason| reason.message.clone());
            let status = if run.status == Status::Canceled { "cancelled" } else { "failed" };
            let response = self.response(status, json!({"code": code, "message": message}));
            self.say(json!({"type": "response.failed", "response": response}));
            return;
        }
        let answers = answers(run.result.as_ref());
        if self.heard.stale_reasoning(run) || answers
            .iter()
            .any(|(key, text)| self.heard.rest(key, text).is_none())
        {
            self.over();
            if self.streams {
                return;
            }
        }
        let (usage, incomplete_details) = extract_response_metadata(run.result.as_ref());
        let status = if incomplete_details.is_null() { "completed" } else { "incomplete" };
        let (mut calls, _) = called(run.result.as_ref(), run.id.as_str());
        for (key, text) in answers {
            if text.trim().is_empty() && !calls.is_empty() {
                if let Some(thought) = self.place(&key, true) {
                    self.thought(thought);
                }
                calls.drain(..).for_each(|call| self.call(&key, call));
                continue;
            }
            let rest = self.heard.rest(&key, &text).unwrap_or(&text).to_owned();
            self.words(&key, false, &rest);
            let at = self.item(&key, false);
            self.items[at].words = text.clone();
            let item = &self.items[at];
            let (id, part, whole) = (item.id.clone(), item.part(&text), item.whole(status));
            self.say(json!({"type": "response.output_text.done", "item_id": id, "output_index": at, "content_index": 0, "text": text, "logprobs": []}));
            self.say(json!({"type": "response.content_part.done", "item_id": id, "output_index": at, "content_index": 0, "part": part}));
            self.say(json!({"type": "response.output_item.done", "output_index": at, "item": whole}));
            calls.drain(..).for_each(|call| self.call(&key, call));
        }
        let room = Room::left(run.result.as_ref());
        if let Some(managed) = self.managed.clone().filter(|managed| room.is_some_and(|room| managed.long(room))) {
            (self.ended, self.last) = (false, Some((status, usage, incomplete_details)));
            self.work = Some(managed.answered(self.api.clone(), run.clone()).boxed());
            return;
        }
        self.end(status, usage, incomplete_details);
    }

    /// Says what `event` brings; true if some before it were missed.
    fn heard(&mut self, mut event: Event) -> bool {
        if self.ended {
            return false;
        }
        match self.heard.hear(&mut event) {
            News::On => {}
            News::Over => {
                self.over();
                if self.ended {
                    return false;
                }
            }
            News::Known => return false,
            News::Missed => return true,
        }
        match event {
            Event::OutputTextDelta { item_id, delta, .. } => self.words(&item_id, false, &delta),
            Event::ReasoningTextDelta { item_id, delta, .. } => self.words(&item_id, true, &delta),
            Event::Completed { run, .. } | Event::Failed { run, .. } | Event::Canceled { run, .. } => self.finish(&run),
            _ => {}
        }
        false
    }

    /// Waits for what its run says next; false once there is no more to hear.
    async fn listen(&mut self) -> bool {
        let received = tokio::select! {
            worked = done(&mut self.work) => {
                self.work = None;
                self.worked(worked);
                return true;
            }
            received = self.tail.recv() => received,
            () = stopping(&mut self.stop) => {
                // Calcifer stopping ends the stream, not the run. One that only ended would read as a whole answer.
                if self.streams {
                    self.say(json!({"type": "error", "code": ::api::error::STOPPING, "message": "Cozy stopped or restarted, so the end of this answer is missing here. The project keeps all of it with its run.", "param": null}));
                }
                return false;
            }
        };
        let missed = match received {
            Ok((id, event)) => self.run.as_ref() == Some(&id) && self.heard(event),
            Err(broadcast::error::RecvError::Lagged(_)) => true,
            Err(broadcast::error::RecvError::Closed) => return false,
        };
        if missed {
            self.caught_up().await;
        }
        true
    }

    async fn next(mut self) -> Option<(Result<sse::Event, Infallible>, Self)> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                let name = event["type"].as_str().unwrap_or("message").to_owned();
                let sent = sse::Event::default().event(name).data(event.to_string());
                return Some((Ok(sent), self));
            }
            if self.ended {
                return None;
            }
            self.ended = !self.listen().await || self.ended;
        }
    }

    /// The Response once its run ends.
    async fn wait(mut self) -> Value {
        while !self.ended && self.listen().await {}
        if !self.ended {
            self.ended = true;
            return self.response("in_progress", Value::Null);
        }
        self.pending.iter().rev().find_map(|event| event.get("response").cloned()).unwrap_or(Value::Null)
    }
}

/// A streamed response its client left before its run ended cancels the run: no one waits for its words.
impl Drop for Answering {
    fn drop(&mut self) {
        // Its run ended if it's being summed up, which leaving stops too (`compacting::Going`).
        if !self.ended && self.work.is_none() {
            self.cancel("a response its client left");
        }
    }
}

async fn done(work: &mut Option<BoxFuture<'static, Worked>>) -> Worked {
    match work {
        Some(work) => work.await,
        None => std::future::pending().await,
    }
}

async fn stopping(stop: &mut watch::Receiver<bool>) {
    let _ = stop.wait_for(|stop| *stop).await;
}

/// Declared answer selectors rendered as OpenAI Responses message items (`text` or `texts/1`, …).
///
/// Metadata fields (`arch`, `backend`, `finish_reason`, `response_kind`, `usage`, `timing`, etc.)
/// MUST NEVER be swept as extra assistant messages (Codex review #2).
pub(crate) fn answers(result: Option<&Value>) -> Vec<(String, String)> {
    let Some(obj) = result.and_then(Value::as_object) else {
        return Vec::new();
    };
    let mut said = Vec::new();
    if let Some(Value::String(text)) = obj.get("text") {
        said.push(("text".to_owned(), text.clone()));
    }
    if let Some(Value::Array(texts)) = obj.get("texts")
        && texts.iter().all(Value::is_string)
    {
        for (n, text) in texts.iter().enumerate() {
            said.push((
                format!("texts/{}", n + 1),
                text.as_str().unwrap_or_default().to_owned(),
            ));
        }
    }
    said
}

/// The calls the first answer of `run`'s result makes, each with an id no other run's has, and what the model thought before them.
fn called(result: Option<&Value>, run: &str) -> (Vec<Value>, String) {
    let item = result.map_or(&Value::Null, |result| &result["items"][0]);
    let mut calls = item["calls"].as_array().cloned().unwrap_or_default();
    for call in &mut calls {
        call["id"] = call["id"].as_str().unwrap_or_default().replacen("call", &format!("call_{run}"), 1).into();
    }
    (calls, item["thinking"].as_str().unwrap_or_default().to_owned())
}

/// Extract OpenAI Responses `usage` and `incomplete_details` metadata from a completed run result.
fn extract_response_metadata(result: Option<&Value>) -> (Value, Value) {
    let Some(obj) = result.and_then(Value::as_object) else {
        return (Value::Null, Value::Null);
    };
    let usage = obj
        .get("usage")
        .and_then(Value::as_object)
        .map(|u| {
            let input = u
                .get("input_tokens")
                .or_else(|| u.get("prompt_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let output = u
                .get("output_tokens")
                .or_else(|| u.get("completion_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let total = u
                .get("total_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(input.saturating_add(output));
            let mut out = json!({
                "input_tokens": input,
                "output_tokens": output,
                "total_tokens": total,
            });
            if let Some(cached) = u.get("cached_tokens").and_then(Value::as_u64) {
                out["input_tokens_details"] = json!({ "cached_tokens": cached });
            }
            out
        })
        .unwrap_or(Value::Null);

    let incomplete_details = match obj.get("finish_reason").and_then(Value::as_str) {
        Some("length") => json!({ "reason": "max_output_tokens" }),
        Some("capacity") if obj.get("capacity_resource").and_then(Value::as_str) == Some("kv_cache") =>
            json!({ "reason": "kv_cache", "retryable": true }),
        Some("capacity") => json!({ "reason": "context_length_exceeded" }),
        _ => Value::Null,
    };
    (usage, incomplete_details)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::follow_tests::{accept_test_run, attempt};

    /// The response to a run whose first machine says `first` and is lost, and whose next says `second`, then ends.
    async fn answered(
        stream: bool,
        first: &[(bool, &str)],
        second: &[(bool, &str)],
        answer: &str,
    ) -> Vec<Value> {
        ended(stream, first, second, json!({ "text": answer })).await
    }

    /// The same, whose run ends with `result`.
    async fn ended(stream: bool, first: &[(bool, &str)], second: &[(bool, &str)], result: Value) -> Vec<Value> {
        let dir = tempfile::tempdir().unwrap();
        let (api, id, mut answering) = asked(dir.path(), stream).await;
        attempt(&api.calcifer, &id, first, None).await;
        attempt(&api.calcifer, &id, second, Some(result)).await;
        if !stream {
            return vec![answering.wait().await];
        }
        while !answering.ended && answering.listen().await {}
        answering.pending.drain(..).collect()
    }

    /// A response asked of a Calcifer in `dir`, whose run a machine holds.
    async fn asked(dir: &std::path::Path, stream: bool) -> (Arc<Api>, RunId, Answering) {
        let home = platform::paths::Home::under(dir);
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let mut config = ::api::config::Config::default();
        config.calcifer.send_performance_data = Some(false);
        let machines = crate::machines::Machines::start_with_resume(
            calcifer.clone(),
            home,
            dir,
            &config,
            false,
        );
        let api = Api::new(calcifer.clone(), machines, "responses-test");
        let id = accept_test_run(&calcifer, dir, 4, "k-response");
        let asked = serde_json::from_value(
            json!({"model": "qwen3/write", "input": "a fox?", "stream": stream}),
        )
        .unwrap();
        let run = calcifer
            .record(
                &calcifer
                    .maintenance_store()
                    .run(id.as_str())
                    .unwrap()
                    .unwrap(),
            )
            .unwrap();
        let answering = Answering::new(&api, &asked, run, calcifer.subscribe(), None);
        (api, id, answering)
    }

    fn said(events: &[Value]) -> String {
        events
            .iter()
            .filter(|event| event["type"] == "response.output_text.delta")
            .filter_map(|event| event["delta"].as_str())
            .collect()
    }

    /// A stream that just ended would read as a whole answer (cl-1500). Its run isn't canceled: it goes on.
    #[tokio::test]
    async fn a_stream_cut_by_a_stop_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let (api, id, mut answering) = asked(dir.path(), true).await;
        attempt(&api.calcifer, &id, &[(false, "The fox")], None).await;
        while said(answering.pending.make_contiguous()).is_empty() { answering.listen().await; }
        api.stop();
        while answering.listen().await {}
        assert_eq!(answering.pending.pop_back().unwrap()["code"], ::api::error::STOPPING);
        while let Some((_, next)) = answering.next().await { answering = next; }
        assert!(!api.calcifer.maintenance_store().run(id.as_str()).unwrap().unwrap().cancel_requested);
    }

    #[tokio::test]
    async fn a_response_never_joins_two_attempts() {
        let (fox, cat) = (
            [(false, "The fox"), (false, " is")],
            [(false, "A cat"), (false, " sat down")],
        );
        let streamed = answered(true, &fox, &cat, "A cat sat down").await;
        let end = streamed.last().unwrap();
        assert_eq!(
            (said(&streamed).as_str(), end["type"].as_str()),
            ("The fox is", Some("response.failed"))
        );
        assert_eq!(end["response"]["error"]["code"], "answer_restarted");

        let terminal_only = answered(true, &[(true, "old thought")], &[], "new answer").await;
        assert_eq!(terminal_only.last().unwrap()["response"]["error"]["code"], "answer_restarted");
        assert_eq!(said(&terminal_only), "");

        let replay = answered(
            true, &[(true, "same"), (false, "The fox")],
            &[(true, "same"), (false, "The fox is red")], "The fox is red",
        ).await;
        assert_eq!(replay.last().unwrap()["type"], "response.completed");
        assert_eq!(said(&replay), "The fox is red");
        let repeated = answered(true, &[(true, "same")], &[(true, "same"), (false, "Yes")], "Yes").await;
        assert_eq!(repeated.last().unwrap()["type"], "response.completed");
        assert_eq!(said(&repeated), "Yes");

        // One not sent yet starts over, and so does a stream that has said nothing.
        let whole = answered(false, &fox, &cat, "A cat sat down").await;
        assert_eq!(
            (
                &whole[0]["status"],
                &whole[0]["output"][0]["content"][0]["text"]
            ),
            (&json!("completed"), &json!("A cat sat down"))
        );
        let streamed = answered(true, &[], &cat, "A cat sat down").await;
        assert_eq!(
            (
                said(&streamed).as_str(),
                streamed.last().unwrap()["type"].as_str()
            ),
            ("A cat sat down", Some("response.completed"))
        );

        // The same words go on.
        let streamed = answered(
            true,
            &fox,
            &[(false, "The fox is"), (false, " red")],
            "The fox is red",
        )
        .await;
        assert_eq!(
            (
                said(&streamed).as_str(),
                streamed.last().unwrap()["type"].as_str()
            ),
            ("The fox is red", Some("response.completed"))
        );

        // Its second answer was cut short of the words already sent.
        let streamed = answered(true, &fox, &[(false, "The fox")], "The fox").await;
        assert_eq!(
            streamed.last().unwrap()["response"]["error"]["code"],
            "answer_restarted"
        );
    }

    #[tokio::test]
    async fn a_call_is_said_as_an_item_of_its_own() {
        let calls = json!([
            {"id": "call_1", "name": "get_weather", "arguments": "{\"city\": \"Rome\"}"},
            {"id": "call_2", "name": "goals.get_goal", "arguments": "{}"},
        ]);
        let result = |text: &str| json!({"text": text, "items": [{"index": 0, "calls": calls, "thinking": "Hm."}]});
        let events = ended(true, &[], &[(true, "Hm.")], result("")).await;
        let kinds: Vec<&str> = events.iter().filter_map(|event| event["type"].as_str()?.strip_prefix("response.")).collect();
        let call = ["output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done"];
        let thought = ["output_item.added", "content_part.added", "reasoning_text.delta", "reasoning_text.done", "content_part.done", "output_item.done"];
        let expected = [&["created", "in_progress"][..], &thought, &call, &call, &["completed"]].concat();
        assert_eq!(kinds, expected);
        let output = &events.last().unwrap()["response"]["output"];
        assert_eq!((output.as_array().unwrap().len(), &output[0]["type"]), (3, &json!("reasoning")));
        assert_eq!((&output[1]["name"], &output[1]["arguments"], output[1].get("namespace")), (&json!("get_weather"), &calls[0]["arguments"], None));
        assert_eq!((&output[2]["name"], &output[2]["namespace"], &output[2]["status"]), (&json!("get_goal"), &json!("goals"), &json!("completed")));
        assert_eq!(events[events.len() - 2]["item"], output[2]);
        assert!(output[1]["call_id"].as_str().unwrap().ends_with("_1") && output[1]["call_id"] != output[2]["call_id"]);

        // Words before a call are a message before it.
        let whole = ended(false, &[], &[(false, "I'll look.")], result("I'll look.")).await;
        let kinds: Vec<&Value> = whole[0]["output"].as_array().unwrap().iter().map(|item| &item["type"]).collect();
        assert_eq!(kinds, ["message", "function_call", "function_call"]);
    }

    #[test]
    fn only_words_are_waited_for() {
        let of = |package: &str, function: &str| {
            let package = ::api::builtins::find(package).unwrap();
            assert!(package.interface().callables.iter().any(|callable| callable.name == function), "{function}");
            urgency(&package.interface_value(), Some(function))
        };
        for (package, function) in [("qwen4", "write"), ("qwen4", "ask"), ("qwen4", "caption")] {
            assert_eq!(of(package, function), Priority::Interactive, "{package}/{function}");
        }
        for (package, function) in [("minimax-h3", "generate"), ("minimax-h3-image", "generate"), ("seedvr2", "upscale")] {
            assert_eq!(of(package, function), Priority::Normal, "{package}/{function}");
        }
    }

    /// What Codex CLI and the Agents SDK send with every request.
    #[test]
    fn a_request_offers_its_functions_and_leaves_out_web_search() {
        let function = |name: &str| json!({"type": "function", "name": name, "description": "Does.", "parameters": {"type": "object"}, "strict": false});
        let within = json!({"type": "namespace", "name": "goals", "description": "Goals.", "tools": [function("get_goal")]});
        let tools = [function("exec_command"), within, json!({"type": "web_search", "external_web_access": false})];
        let offered = |choice: Value| functions::offered(&tools, Some(&choice), None);
        let auto = offered(json!("auto")).ok().unwrap();
        assert_eq!(auto.given, tools[..2]);
        assert_eq!(auto.tools.unwrap(), json!({"functions": [
            {"name": "exec_command", "description": "Does.", "parameters": {"type": "object"}, "strict": false},
            {"name": "goals.get_goal", "description": "Goals.\n\nDoes.", "parameters": {"type": "object"}, "strict": false},
        ], "choice": "auto", "allowed": [], "parallel": true}));

        let read = |choice: Value| offered(choice).ok().and_then(|offered| offered.tools).map(|tools| json!([tools["choice"], tools["allowed"], tools["parallel"]]));
        assert_eq!(read(json!({"type": "function", "name": "get_goal", "namespace": "goals"})), Some(json!(["required", ["goals.get_goal"], false])));
        let some = |mode: &str, tools: Value| json!({"type": "allowed_tools", "mode": mode, "tools": tools});
        assert_eq!(read(some("auto", json!([{"type": "function", "name": "exec_command"}]))), Some(json!(["auto", ["exec_command"], true])));
        assert_eq!(read(some("auto", json!([{"type": "web_search"}]))), Some(json!(["none", [], true])));
        for refused in [some("required", json!([{"type": "web_search"}])), json!({"type": "web_search"}), json!({"type": "function", "name": "get_goal"}), json!("any")] {
            assert_eq!(read(refused.clone()), None, "{refused}");
        }
        let alone = |tool: Value, choice: Value| functions::offered(&[tool], Some(&choice), None);
        assert!(alone(tools[2].clone(), json!("auto")).is_ok_and(|offered| offered.tools.is_none()));
        assert!(alone(tools[2].clone(), json!("required")).is_err());
        for kind in ["file_search", "mcp", "custom"] {
            assert!(alone(json!({"type": kind, "name": "x"}), json!("auto")).is_err(), "{kind}");
        }
        assert!(alone(function("a.b"), json!("auto")).is_err());
        for name in [Value::Null, json!(""), json!(5), json!("a b")] {
            let refused = alone(json!({"type": "namespace", "name": name, "tools": [function("get_goal")]}), json!("auto")).err();
            assert!(refused.is_some_and(|refused| refused.0.code == "invalid_tool"), "{name}");
        }
        assert!(alone(json!({"type": "namespace", "tools": [function("get_goal")]}), json!("auto")).is_err());
    }

    /// A picture goes where it stands, whatever its message says itself.
    #[test]
    fn a_typed_mention_never_takes_a_pictures_place() {
        let picture = || Piece::File { kind: "image", file: "sha256:ab".into() };
        let words = |words: &str| Piece::Words(words.into());
        let turn = Turn {
            role: "user",
            thinking: String::new(),
            pieces: vec![picture(), words("What does <image_2> mean here: "), picture()],
            ..Turn::default()
        };
        let prompt = turn.prompt();
        assert_eq!(prompt["text"], "<image_1> What does <image_2> mean here: <image_3>");
        let asked = Map::from_iter([("prompt".to_owned(), prompt.clone())]);
        let again = Turn::of("user", &asked, "prompt");
        assert_eq!(again.pieces.len(), 3);
        assert_eq!(again.prompt(), prompt);
    }

    #[test]
    fn an_answer_cut_short_says_why() {
        let cap = json!({
            "texts": ["partial answer"],
            "finish_reason": "capacity",
            "usage": {"prompt_tokens": 200, "completion_tokens": 57, "total_tokens": 257}
        });
        assert_eq!(
            answers(Some(&cap)),
            vec![("texts/1".to_owned(), "partial answer".to_owned())]
        );
        let (usage, incomplete) = extract_response_metadata(Some(&cap));
        assert_eq!(usage["input_tokens"], json!(200));
        assert_eq!(usage["output_tokens"], json!(57));
        assert_eq!(incomplete["reason"], json!("context_length_exceeded"));
        let mut pressure = cap;
        pressure["capacity_resource"] = json!("kv_cache");
        assert_eq!(extract_response_metadata(Some(&pressure)).1, json!({"reason":"kv_cache", "retryable":true}));
    }

    #[test]
    fn responses_renders_only_declared_answer_selectors_and_preserves_metadata() {
        // Codex reproduced failure #2: metadata keys (`arch`, `backend`, `finish_reason`,
        // `response_kind`) must NEVER become extra assistant messages!
        let single_with_meta = json!({
            "texts": ["Hello"],
            "arch": "qwen3_5",
            "backend": "strassen-llm",
            "finish_reason": "stop",
            "response_kind": "ask_texts",
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        });
        assert_eq!(
            answers(Some(&single_with_meta)),
            vec![("texts/1".to_owned(), "Hello".to_owned())]
        );
        let (usage, incomplete) = extract_response_metadata(Some(&single_with_meta));
        assert_eq!(usage["input_tokens"], json!(5));
        assert_eq!(usage["output_tokens"], json!(2));
        assert_eq!(usage["total_tokens"], json!(7));
        assert!(incomplete.is_null());

        // String-valued JSON output stays a single declared `text` item.
        let json_str_result = json!({
            "text": "{\"capital\":\"Paris\"}",
            "json": {"capital": "Paris"},
            "finish_reason": "stop"
        });
        assert_eq!(
            answers(Some(&json_str_result)),
            vec![("text".to_owned(), "{\"capital\":\"Paris\"}".to_owned())]
        );

        // Two items in `texts` produce exactly `texts/1` and `texts/2`, and length truncation
        // populates `incomplete_details` without corrupting answer items.
        let two_truncated = json!({
            "texts": ["First answer", "Second answer"],
            "finish_reason": "length",
            "usage": {"prompt_tokens": 12, "completion_tokens": 64, "cached_tokens": 8}
        });
        assert_eq!(
            answers(Some(&two_truncated)),
            vec![
                ("texts/1".to_owned(), "First answer".to_owned()),
                ("texts/2".to_owned(), "Second answer".to_owned()),
            ]
        );
        let (usage2, incomplete2) = extract_response_metadata(Some(&two_truncated));
        assert_eq!(usage2["input_tokens_details"]["cached_tokens"], json!(8));
        assert_eq!(incomplete2["reason"], json!("max_output_tokens"));
    }
}
