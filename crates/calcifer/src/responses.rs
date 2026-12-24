//! `POST /v1/openai/responses` (xs-209): OpenAI's Responses API over Calcifer's runs, for any program that speaks it (the official SDKs,
//! their base URL `http://<Calcifer>/v1/openai`: OpenAI's own paths, `models` and `files`, are Cozy's under `/v1`).
//! A request is one ordinary run of the function `model` names, in the project `metadata.project` names: recorded, placed and followed
//! as any run is, so `cozy run list` shows it. Its words come as its machine makes them (`Event::OutputTextDelta`); `stream: true` says
//! each as a server-sent event as it comes, else the Response is answered once the run ends. A client that leaves a streamed response
//! cancels its run. It is one more route under Calcifer's one access rule: a program brings one of the owner's API keys (`api_keys.rs`).
//!
//! The project is `metadata.project`, else the `OpenAI-Project` header (the SDKs' `project`), else that of the response it goes on from.
//! One sent with an API key is its key's project's, and is refused if it names another.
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
use std::{collections::VecDeque, convert::Infallible, sync::Arc};

use axum::{
    body::Bytes,
    extract::{Extension, State, rejection::BytesRejection},
    http::HeaderMap,
    response::{IntoResponse as _, Response, sse::{self, KeepAlive, Sse}},
    Json,
};
use ::api::{
    calcifer::{Event, Heard, News, Run, RunRequest, Status},
    error::{Error, Kind},
    ids::RunId,
};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::{broadcast, watch};

use crate::{api::{Api, Refusal}, loopback::Client, store::RunJournal};

/// Where OpenAI's API is: an SDK's base URL, and all an API key opens.
pub(crate) const BASE: &str = "/v1/openai";

/// `GET /v1/openai/models` (xs-209): the tools that write words, as OpenAI's model list says them, each by the name `cozy run` and
/// `POST /v1/openai/responses` take it (`qwen3/write`), so a program that lists models first finds them.
pub(crate) async fn models(State(api): State<Arc<Api>>) -> Result<Response, Refusal> {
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
struct Asked {
    model: String,
    input: Input,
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
    /// What it asks that no function here serves: refused where it would change the answer, else let be.
    #[serde(default)]
    tools: Option<Vec<Value>>,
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

#[derive(Deserialize)]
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
enum Piece {
    Words(String),
    File { kind: &'static str, file: String },
}

/// The fields that hold a question's files, and the kind each holds.
const FILES: [(&str, &str); 2] = [("images", "image"), ("videos", "video")];

/// One turn of the conversation: who spoke, what was said, and for an answer what was thought before it.
struct Turn {
    role: &'static str,
    thinking: String,
    pieces: Vec<Piece>,
}

impl Turn {
    /// The turn a function's own `message` was: `{role, text, images, videos, thinking}`, its text a prompt's `{text, references}` or words.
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
        let thinking = message.get("thinking").and_then(Value::as_str).unwrap_or_default().to_owned();
        Self { role, thinking, pieces }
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
        json!({"role": self.role, "text": self.prompt(), "thinking": self.thinking})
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
        let mut message = Map::new();
        message.insert("role".into(), Value::from(self.role));
        message.insert("text".into(), Value::from(self.words()));
        if !self.thinking.is_empty() {
            message.insert("thinking".into(), Value::from(self.thinking.clone()));
        }
        self.files(&mut message);
        Value::Object(message)
    }
}

fn invalid(code: &str, message: impl Into<String>) -> Refusal {
    Refusal(Error::new(Kind::Validation, code, message))
}

/// What a request with an API key hears when it names what isn't its project's. It never says whether another project has it.
fn beyond_key(why: &str) -> Refusal {
    let said = format!("This API key works only in the project it was made in, {why}.");
    Refusal(Error::new(Kind::Forbidden, "api_key_project", said).remedy("Leave the project out, or use a key made in that project."))
}

/// The header the SDKs name a project in.
const PROJECT: &str = "openai-project";

/// `POST /v1/openai/responses`.
pub(crate) async fn create(
    State(api): State<Arc<Api>>,
    Extension(client): Extension<Client>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let body = body?;
    let asked: Asked = serde_json::from_slice(&body).map_err(|e| invalid("invalid_request", format!("Cozy couldn't read this Responses request: {e}")))?;
    let unserved = [
        ("conversation", asked.conversation.is_some(), "Go on from `previous_response_id`, or send the whole conversation in `input`."),
        ("tools", asked.tools.as_ref().is_some_and(|tools| !tools.is_empty()), "Cozy's models call no tools."),
        ("background", asked.background == Some(true), "Use `stream`, or wait for the answer."),
    ];
    if let Some((name, _, instead)) = unserved.iter().find(|(_, asked, _)| *asked) {
        return Err(invalid("unsupported_parameter", format!("`{name}` isn't served. {instead}")));
    }
    // Some apps send a setting left blank: it names none.
    let said = |name: &&str| !name.trim().is_empty();
    let in_body = asked.metadata.as_ref().and_then(|metadata| metadata.get("project")).and_then(Value::as_str).filter(said);
    let in_header = headers.get(PROJECT).and_then(|name| name.to_str().ok()).filter(said);
    let keyed = matches!(client, Client::App { .. });
    let project = match (client, in_body.or(in_header), &asked.previous_response_id) {
        (Client::App { project }, ..) => {
            let own = crate::project::known(&api, &project).map_err(Refusal)?;
            if [in_body, in_header].into_iter().flatten().any(|named| !crate::project::names(named, &own)) {
                return Err(beyond_key("and the request names another"));
            }
            project
        }
        (_, Some(project), _) => project.to_owned(),
        (_, None, Some(id)) => ran_in(&api, id)?,
        (_, None, None) => return Err(invalid("project_required", "Name the project its run belongs to in the `OpenAI-Project` header (an SDK's `project`) or in `metadata.project`.")),
    };
    let answerer = api.clone();
    let asked = Arc::new(asked);
    let within = project.clone();
    crate::project::vault::project_reply(&api, Some(&project), async move {
        let api = answerer;
        let (project_id, before) = {
            let store = api.projects.store(&api, &within).await.map_err(Refusal)?;
            let before = asked.previous_response_id.as_deref().map(|id| {
                previous(&api, &store, id).map_err(|refusal| match keyed && refusal.0.kind == Kind::NotFound {
                    true => beyond_key(&format!("which has no answered response {id}")),
                    false => refusal,
                })
            });
            let before = before.transpose()?;
            (store.project_id().to_owned(), before)
        };
        let (q_api, q_project, q_asked) = (api.clone(), project_id.clone(), asked.clone());
        let (system, turns) = tokio::task::spawn_blocking(move || question(&q_api, &q_project, &q_asked, before))
            .await
            .map_err(|e| Refusal(Error::new(Kind::Internal, "responses_task", e.to_string())))??;
        let ask = request(&api, &project_id, &asked, system, &turns).await?;
        let key = format!("responses-{}", hex::encode(random()));
        // Follow any `preparing` run (e.g. `model=auto` routing run, cl-1368) inside Calcifer,
        // then submit the routed run under the same key.
        let (submitted, tail) = loop {
            let mut tail = api.calcifer.subscribe();
            let submitted = crate::runs::request_with_priority(&api, &key, ask.clone(), ::api::machine::RequestPriority::Interactive).await.map_err(Refusal)?;
            if !submitted.preparing {
                break (submitted, tail);
            }
            // Its failure is the answer: asked again, it would only install again.
            let lookup = |run: &RunId| {
                let row = api.calcifer.run_store(run.as_str()).and_then(|store| Ok(store.run(run.as_str())?)).ok().flatten()?;
                api.calcifer.record(&row).ok()
            };
            crate::vlm::wait_for_preparing_run(&submitted.run, &mut tail, &mut api.stop_signal(), None, lookup).await.map_err(Refusal)?;
        };
        let answering = Answering::new(&api, &asked, submitted.run, tail);
        if asked.stream == Some(true) {
            let stream = futures_util::stream::unfold(answering, Answering::next);
            return Ok(Sse::new(stream).keep_alive(KeepAlive::default()).into_response());
        }
        let response = answering.wait().await;
        Ok(Json(response).into_response())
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
}

/// The project the response `id` ran in, of those open now, for a request that names none.
fn ran_in(api: &Arc<Api>, id: &str) -> Result<String, Refusal> {
    let row = id.strip_prefix("resp_").and_then(|run| api.calcifer.run_store(run).and_then(|store| Ok(store.run(run)?)).ok().flatten());
    let project = row.map(|row| api.calcifer.record(&row)).transpose()?.and_then(|run| run.project_id);
    project.ok_or_else(|| {
        let said = format!("No project open now has the response {id}. Name its project in the `OpenAI-Project` header (an SDK's `project`) or in `metadata.project`.");
        Refusal(Error::new(Kind::NotFound, "previous_response_not_found", said))
    })
}

/// The conversation the response `id` ended: what its run was asked, then its answer, one stopped partway too. Only a run of the project
/// asked in, `store`: another's words, an encrypted one's among them, never go into this one's record.
fn previous(api: &Arc<Api>, store: &crate::project::ProjectStore, id: &str) -> Result<Before, Refusal> {
    let gone = || Refusal(Error::new(Kind::NotFound, "previous_response_not_found", format!("This project has no answered response {id}.")).remedy("Name the project it was answered in, or send the whole conversation in `input`."));
    let run = id.strip_prefix("resp_").ok_or_else(gone)?;
    let row = store.run(run).ok().flatten().ok_or_else(gone)?;
    let record = api.calcifer.record(&row)?;
    let (_, answer) = answers(record.result.as_ref()).into_iter().find(|(_, text)| !text.trim().is_empty()).ok_or_else(gone)?;
    let asked: Map<String, Value> = row.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok()).ok_or_else(gone)?;
    let mut system: Vec<String> = asked.get("system").and_then(Value::as_str).map(str::to_owned).into_iter().collect();
    let mut turns = vec![];
    for message in asked.get("messages").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_object) {
        match message.get("role").and_then(Value::as_str) {
            Some("system") => system.push(Turn::of("system", message, "text").words()),
            Some("assistant") => turns.push(Turn::of("assistant", message, "text")),
            _ => turns.push(Turn::of("user", message, "text")),
        }
    }
    turns.extend(Some(Turn::of("user", &asked, "prompt")).filter(|turn| !turn.pieces.is_empty()));
    turns.push(Turn { role: "assistant", thinking: String::new(), pieces: vec![Piece::Words(answer)] });
    system.retain(|said| !said.is_empty());
    Ok(Before { system: system.join("\n\n"), turns })
}

/// What the request asks: its system turn (`instructions` and any system or developer message, else that of what it goes on from) and the
/// conversation, oldest first and the user's last, each picture or video held for its project's runs. What one side says in several
/// messages in a row is one turn.
fn question(api: &Arc<Api>, project: &str, asked: &Asked, before: Option<Before>) -> Result<(String, Vec<Turn>), Refusal> {
    let mut system: Vec<String> = asked.instructions.iter().filter(|said| !said.is_empty()).cloned().collect();
    let (held, mut turns) = before.map_or_else(Default::default, |before| (before.system, before.turns));
    // What was thought before the answer that follows it.
    let mut thought: Vec<String> = vec![];
    let plain;
    let items = match &asked.input {
        Input::Text(text) => {
            plain = [Item { kind: String::new(), role: String::new(), content: Some(Content::Text(text.clone())), summary: None }];
            &plain[..]
        }
        Input::Items(items) => items,
    };
    for item in items {
        match item.kind.as_str() {
            "" | "message" => {}
            "reasoning" => {
                thought.extend(Some(item.thinking()).filter(|text| !text.is_empty()));
                continue;
            }
            kind => return Err(invalid("unsupported_input", format!("Cozy's models read messages, not `{kind}` items."))),
        }
        if matches!(item.role.as_str(), "system" | "developer")
            && let Some(Content::Parts(parts)) = &item.content
            && parts.iter().any(|part| matches!(part.kind.as_str(), "input_image" | "input_video"))
        {
            return Err(invalid("unsupported_input", "System and developer messages accept text only."));
        }
        let parts = match &item.content {
            Some(Content::Text(text)) => vec![Piece::Words(text.clone())],
            Some(Content::Parts(parts)) => parts.iter().map(|part| piece(api, project, part)).collect::<Result<_, _>>()?,
            None => vec![],
        };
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
        if turns.last().is_none_or(|turn| turn.role != role) {
            turns.push(Turn { role, thinking: String::new(), pieces: vec![] });
        }
        let turn = turns.last_mut().expect("a turn was just made");
        turn.pieces.extend(parts);
        if role == "assistant" && !thinking.is_empty() {
            if !turn.thinking.is_empty() {
                turn.thinking.push_str("\n\n");
            }
            turn.thinking.push_str(&thinking);
        }
    }
    let Some(last) = turns.last() else {
        return Err(invalid("input_empty", "The request asks nothing: it has no user message."));
    };
    if last.role != "user" {
        return Err(invalid("unsupported_input", "The last message must be the user's: Cozy's models answer it, and don't go on with an answer."));
    }
    if !last.pieces.iter().any(|piece| match piece { Piece::Words(words) => !words.trim().is_empty(), Piece::File { .. } => true }) {
        return Err(invalid("input_empty", "The request asks nothing: its last user message is empty."));
    }
    if system.is_empty() {
        system.push(held);
    }
    Ok((system.join("\n\n"), turns))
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

/// The run that answers it: `model`'s function, its fields filled from the request as its interface names them.
async fn request(api: &Arc<Api>, project: &str, asked: &Asked, mut system: String, turns: &[Turn]) -> Result<RunRequest, Refusal> {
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
    let prompt = fields.iter().find(|(_, ty)| ty.get("prompt").is_some()).map(|(prompt, _)| prompt.clone());
    let (last, earlier) = turns.split_last().expect("a question has its turn");
    if !earlier.is_empty() && !has("messages") {
        return Err(invalid("conversation_unsupported", format!("{target} answers one question and reads no conversation: send one user message, or name a function that reads one in `model`, as `qwen3.5/write`.")));
    }
    if let Some(prompt) = prompt {
        input.insert(prompt, last.prompt());
        if !earlier.is_empty() {
            input.insert("messages".into(), earlier.iter().map(Turn::prompted).collect());
        }
    } else if !earlier.is_empty() || (last.words().trim().is_empty() && has("messages")) {
        // One question with words goes as `prompt` does; anything more, as `messages`.
        let system = Some(std::mem::take(&mut system)).filter(|system| !system.is_empty());
        let messages = system.map(|system| json!({"role": "system", "text": system})).into_iter().chain(turns.iter().map(Turn::message));
        input.insert("messages".into(), messages.collect());
    } else if !has("prompt") {
        return Err(invalid("model_reads_no_text", format!("{target} takes no prompt: name a function that answers words, as `qwen3.5/write`.")));
    } else if last.words().trim().is_empty() {
        return Err(invalid("input_empty", format!("{target} needs words: its user message has none.")));
    } else {
        input.insert("prompt".into(), Value::from(last.words()));
        last.files(&mut input);
    }
    let schema = asked.schema()?;
    if schema.is_some() && !has("schema") {
        return Err(invalid("unsupported_parameter", format!("{target} can't hold its answer to a JSON schema: leave out `text.format`.")));
    }
    let mut set = |field: &str, value: Option<Value>| {
        if let Some(value) = value.filter(|_| has(field)) {
            input.insert(field.into(), value);
        }
    };
    set("system", (!system.is_empty()).then(|| Value::from(system)));
    set("max_tokens", asked.max_output_tokens.map(Value::from));
    set("temperature", asked.temperature.map(Value::from));
    set("top_p", asked.top_p.map(Value::from));
    set("seed", Some(Value::from(seed())));
    set("schema", schema);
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
    Ok(RunRequest { target: target.to_owned(), input: Some(input), terms, project: Some(project.to_owned()), hub, plain: true, ..Default::default() })
}

/// One output item as it is answered: its key (`text`, `texts/2`), its id and the words said of it. `thinking`: it's the `reasoning` item
/// before that answer, and `done` once it's whole.
struct Said {
    key: String,
    thinking: bool,
    id: String,
    words: String,
    done: bool,
}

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
        match self.thinking {
            true => json!({"type": "reasoning", "id": self.id, "status": status, "summary": [], "content": content}),
            false => json!({"type": "message", "id": self.id, "status": status, "role": "assistant", "content": content}),
        }
    }

    fn whole(&self, status: &str) -> Value {
        self.item(status, json!([self.part(&self.words)]))
    }
}

/// A response as its run goes: what is to be said next, and what was.
struct Answering {
    api: Arc<Api>,
    id: RunId,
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
    fn new(api: &Arc<Api>, asked: &Asked, run: Run, tail: broadcast::Receiver<(RunId, Event)>) -> Self {
        let echo = json!({
            "model": asked.model,
            "instructions": asked.instructions,
            "max_output_tokens": asked.max_output_tokens,
            "temperature": asked.temperature,
            "top_p": asked.top_p,
            "metadata": asked.metadata.clone().unwrap_or_default(),
            "previous_response_id": asked.previous_response_id,
            "parallel_tool_calls": false,
            "tool_choice": "auto",
            "tools": [],
            "text": {"format": asked.text.as_ref().and_then(|text| text.format.clone()).unwrap_or_else(|| json!({"type": "text"}))},
        });
        let mut answering = Self {
            api: api.clone(),
            id: run.id.clone(),
            echo,
            created_at: run.created_at_ms / 1000,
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
        if matches!(run.status, Status::Completed | Status::Failed | Status::Canceled) {
            answering.finish(&run);
        }
        answering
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
        self.items.iter().position(|item| item.key == key && item.thinking == thinking)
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
        let item = Said { key: key.to_owned(), thinking, id: id.clone(), words: String::new(), done: false };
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
            self.items.clear();
            return;
        }
        if !std::mem::replace(&mut self.ended, true)
            && let Err(e) = self.api.calcifer.cancel(&self.id)
        {
            tracing::warn!(run = %self.id, "canceling a response that can't go on: {e}");
        }
        self.fail("answer_restarted", "The run started over and answers differently. Words already sent can't be taken back, so this response ends here. Ask again.");
    }

    fn fail(&mut self, code: &str, message: &str) {
        let response = self.response("failed", json!({"code": code, "message": message}));
        self.say(json!({"type": "response.failed", "response": response}));
    }

    /// What is live of its run now, past what was said, and its end if it ended: after a stream that fell behind.
    fn caught_up(&mut self) {
        for event in self.api.calcifer.live_text(&self.id) {
            self.heard(event);
        }
        if let Some(run) = self.record()
            && matches!(
                run.status,
                Status::Completed | Status::Failed | Status::Canceled
            )
        {
            self.finish(&run);
        }
    }

    fn record(&self) -> Option<Run> {
        let calcifer = &self.api.calcifer;
        let row = calcifer.run_store(self.id.as_str()).and_then(|store| store.run(self.id.as_str())).ok()??;
        calcifer.record(&row).ok()
    }

    /// Its run ended: each item's words whole as its result holds them, then the response as it ended.
    fn finish(&mut self, run: &Run) {
        if self.ended {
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
        for (key, text) in answers {
            let rest = self.heard.rest(&key, &text).unwrap_or(&text).to_owned();
            self.words(&key, false, &rest);
            let at = self.item(&key, false);
            self.items[at].words = text.clone();
            let item = &self.items[at];
            let (id, part, whole) = (item.id.clone(), item.part(&text), item.whole(status));
            self.say(json!({"type": "response.output_text.done", "item_id": id, "output_index": at, "content_index": 0, "text": text, "logprobs": []}));
            self.say(json!({"type": "response.content_part.done", "item_id": id, "output_index": at, "content_index": 0, "part": part}));
            self.say(json!({"type": "response.output_item.done", "output_index": at, "item": whole}));
        }
        let response = self.response_with_meta(status, Value::Null, usage, incomplete_details);
        self.say(json!({"type": format!("response.{status}"), "response": response}));
    }

    fn heard(&mut self, mut event: Event) {
        if self.ended {
            return;
        }
        match self.heard.hear(&mut event) {
            News::On => {}
            News::Over => {
                self.over();
                if self.ended {
                    return;
                }
            }
            News::Known => return,
            News::Missed => return self.caught_up(),
        }
        match event {
            Event::OutputTextDelta { item_id, delta, .. } => self.words(&item_id, false, &delta),
            Event::ReasoningTextDelta { item_id, delta, .. } => self.words(&item_id, true, &delta),
            Event::Completed { run, .. } | Event::Failed { run, .. } | Event::Canceled { run, .. } => self.finish(&run),
            _ => {}
        }
    }

    /// Waits for what its run says next; false once there is no more to hear.
    async fn listen(&mut self) -> bool {
        let received = tokio::select! {
            received = self.tail.recv() => received,
            () = stopping(&mut self.stop) => return false,
        };
        match received {
            Ok((id, event)) if id == self.id => self.heard(event),
            Ok(_) => {}
            Err(broadcast::error::RecvError::Lagged(_)) => self.caught_up(),
            Err(broadcast::error::RecvError::Closed) => return false,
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
            if self.ended || !self.listen().await {
                // Calcifer stopping ends the stream, not the run.
                self.ended = true;
                return None;
            }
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
        if !self.ended {
            if let Err(e) = self.api.calcifer.cancel(&self.id) {
                tracing::warn!(run = %self.id, "canceling a response its client left: {e}");
            }
        }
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
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let mut config = ::api::config::Config::default();
        config.calcifer.send_performance_data = Some(false);
        let machines = crate::machines::Machines::start_with_resume(
            calcifer.clone(),
            home,
            dir.path(),
            &config,
            false,
        );
        let api = Api::new(calcifer.clone(), machines, "responses-test");
        let id = accept_test_run(&calcifer, dir.path(), 4, "k-response");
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
        let mut answering = Answering::new(&api, &asked, run, calcifer.subscribe());
        attempt(&calcifer, &id, first, None).await;
        attempt(&calcifer, &id, second, Some(json!({ "text": answer }))).await;
        if !stream {
            return vec![answering.wait().await];
        }
        while !answering.ended && answering.listen().await {}
        answering.pending.drain(..).collect()
    }

    fn said(events: &[Value]) -> String {
        events
            .iter()
            .filter(|event| event["type"] == "response.output_text.delta")
            .filter_map(|event| event["delta"].as_str())
            .collect()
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

    /// A picture goes where it stands, whatever its message says itself.
    #[test]
    fn a_typed_mention_never_takes_a_pictures_place() {
        let picture = || Piece::File { kind: "image", file: "sha256:ab".into() };
        let words = |words: &str| Piece::Words(words.into());
        let turn = Turn {
            role: "user",
            thinking: String::new(),
            pieces: vec![picture(), words("What does <image_2> mean here: "), picture()],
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
