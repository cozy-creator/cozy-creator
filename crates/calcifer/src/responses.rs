//! `POST /v1/openai/responses` (xs-209): OpenAI's Responses API over Calcifer's runs, for any program that speaks it (the official SDKs,
//! their base URL `http://<Calcifer>/v1/openai`: OpenAI's own paths, `models` and `files`, are Cozy's under `/v1`).
//! A request is one ordinary run of the function `model` names, in the project `metadata.project` names: recorded, placed and followed
//! as any run is, so `cozy run list` shows it. Its words come as its machine makes them (`Event::OutputTextDelta`); `stream: true` says
//! each as a server-sent event as it comes, else the Response is answered once the run ends. A client that leaves a streamed response
//! cancels its run. It is one more route under Calcifer's one access rule: a program brings the CLI's bearer as its API key.
//!
//! `model` is the function as `cozy run` names it, `[org/]pkg/fn[@release]`, and `:<checkpoint>` after it sets its model slot
//! (`qwen3/write`, `qwen3/ask:huihui-ai/huihui-qwen3.5-0.8b-abliterated@0.1.0`). `input` is a string, one user message, or a whole
//! conversation: messages of `input_text`, `input_image` and `input_video` parts (Cozy's, shaped as `input_image`, with `video_url`), and
//! earlier answers as the SDKs echo them, `assistant` messages of `output_text` after their `reasoning` items. A picture or video comes as
//! a `data:` URL or as `file_id`, a file Calcifer holds by its `sha256:<hex>`. No URL is fetched. Nothing is kept between requests: each
//! sends the conversation again.
//! A conversation is the function's `messages` (`ask`); a function without them answers one question. Of one question, a function with a
//! prompt (`write`) reads its words with each file mentioned where it stands (`<image_1>`); one with `prompt`, `images` and `videos`
//! (`ask`) reads the words, then the files. `instructions` is its `system`, `max_output_tokens` its `max_tokens`; `temperature` and `top_p`
//! as named, and unset the model's own; `reasoning.effort` `none` turns `thinking` off, any other on at that `reasoning_effort`. Each
//! request has a fresh `seed`, so asking again answers anew.
//! What the model thinks is a `reasoning` item before its message, streamed as `response.reasoning_text.delta`; it's never in the answer.
use std::{collections::VecDeque, convert::Infallible, sync::Arc};

use axum::{
    body::Bytes,
    extract::{State, rejection::BytesRejection},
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

use crate::{api::{Api, Refusal}, store::RunJournal};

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
    metadata: Map<String, Value>,
    #[serde(default)]
    stream: bool,
    /// What it asks that no function here serves: refused where it would change the answer, else let be.
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    conversation: Option<Value>,
    #[serde(default)]
    background: bool,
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

/// `POST /v1/openai/responses`.
pub(crate) async fn create(State(api): State<Arc<Api>>, body: Result<Bytes, BytesRejection>) -> Result<Response, Refusal> {
    let body = body?;
    let asked: Asked = serde_json::from_slice(&body).map_err(|e| invalid("invalid_request", format!("Cozy couldn't read this Responses request: {e}")))?;
    let whole = "Cozy keeps no conversation between requests: send all of it in `input`, each earlier answer as an `assistant` message.";
    let unserved = [
        ("previous_response_id", asked.previous_response_id.is_some(), whole),
        ("conversation", asked.conversation.is_some(), whole),
        ("tools", !asked.tools.is_empty(), "Cozy's models call no tools."),
        ("background", asked.background, "Use `stream`, or wait for the answer."),
    ];
    if let Some((name, _, instead)) = unserved.iter().find(|(_, asked, _)| *asked) {
        return Err(invalid("unsupported_parameter", format!("`{name}` isn't served. {instead}")));
    }
    let Some(project) = asked.metadata.get("project").and_then(Value::as_str).map(str::to_owned) else {
        return Err(invalid("project_required", "Name the project its run belongs to in `metadata.project`."));
    };
    let project_id = api.projects.store(&api, &project).await.map_err(Refusal)?.project_id().to_owned();
    let answerer = api.clone();
    let asked = Arc::new(asked);
    crate::project::vault::project_reply(&api, Some(&project), async move {
        let api = answerer;
        let (q_api, q_project, q_asked) = (api.clone(), project_id.clone(), asked.clone());
        let (system, turns) = tokio::task::spawn_blocking(move || question(&q_api, &q_project, &q_asked))
            .await
            .map_err(|e| Refusal(Error::new(Kind::Internal, "responses_task", e.to_string())))??;
        let ask = request(&api, &project_id, &asked, system, &turns).await?;
        let key = format!("responses-{}", hex::encode(random()));
        // Follow any `preparing` run (e.g. `model=auto` routing run, cl-1368) inside Calcifer,
        // then submit the routed run under the same key.
        let (submitted, tail) = loop {
            let mut tail = api.calcifer.subscribe();
            let submitted = crate::runs::request(&api, &key, ask.clone()).await.map_err(Refusal)?;
            if !submitted.preparing {
                break (submitted, tail);
            }
            let prep_id = submitted.run.id.clone();
            if matches!(
                submitted.run.status,
                Status::Completed | Status::Failed | Status::Canceled
            ) {
                continue;
            }
            loop {
                match tail.recv().await {
                    Ok((id, Event::Completed { .. } | Event::Failed { .. } | Event::Canceled { .. }))
                        if id == prep_id =>
                    {
                        break;
                    }
                    Ok(_) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        let done = api
                            .calcifer
                            .run_store(prep_id.as_str())
                            .and_then(|s| s.run(prep_id.as_str()))
                            .ok()
                            .flatten()
                            .is_some_and(|row| row.state == crate::store::State::Settled);
                        if done {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        };
        let answering = Answering::new(&api, &asked, submitted.run, tail);
        if asked.stream {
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

/// What the request asks: its system turn (`instructions` and any system or developer message) and the conversation, oldest first and the
/// user's last, each picture or video held for its project's runs. What one side says in several messages in a row is one turn.
fn question(api: &Arc<Api>, project: &str, asked: &Asked) -> Result<(String, Vec<Turn>), Refusal> {
    let mut system: Vec<String> = asked.instructions.iter().filter(|said| !said.is_empty()).cloned().collect();
    let mut turns: Vec<Turn> = vec![];
    // What was thought before the answer that follows it.
    let mut thought: Vec<String> = vec![];
    let items = match &asked.input {
        Input::Text(text) => {
            let turn = Turn { role: "user", thinking: String::new(), pieces: vec![Piece::Words(text.clone())] };
            return Ok((system.join("\n\n"), vec![turn]));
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
    // One question with words goes as a prompt does; anything more, as `messages`.
    let one = match turns {
        [turn] if !turn.words().trim().is_empty() => Some(turn),
        _ => None,
    };
    if let (None, true) = (one, has("messages")) {
        let system = Some(std::mem::take(&mut system)).filter(|system| !system.is_empty());
        let messages = system.map(|system| json!({"role": "system", "text": system})).into_iter().chain(turns.iter().map(Turn::message));
        input.insert("messages".into(), Value::Array(messages.collect()));
    } else if turns.len() > 1 {
        return Err(invalid("conversation_unsupported", format!("{target} answers one question and reads no conversation: send one user message, or name a function that reads one in `model`, as `qwen3.5/ask`.")));
    } else if one.is_none() {
        return Err(invalid("input_empty", format!("{target} needs words: its user message has none.")));
    } else if let (Some(turn), Some((prompt, _))) = (one, fields.iter().find(|(_, ty)| ty.get("prompt").is_some())) {
        // Its words, each file mentioned where it stands, and the files as the run's own references, which its mentions send.
        let (text, references) = mentioned(&turn.pieces);
        input.insert(prompt.clone(), Value::from(text));
        if !references.is_empty() {
            input.insert("references".into(), Value::Array(references));
        }
    } else if let (Some(turn), true) = (one, has("prompt")) {
        input.insert("prompt".into(), Value::from(turn.words()));
        turn.files(&mut input);
    } else {
        return Err(invalid("model_reads_no_text", format!("{target} takes no prompt: name a function that answers words, as `qwen3/write`.")));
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
    Ok(RunRequest { target: target.to_owned(), input: Some(input), terms, project: Some(project.to_owned()), hub, ..Default::default() })
}

/// A prompt of `pieces`: their words, each file mentioned where it stands (`<image_1>`), and the run's own references that name
/// those files (`[{name, image|video: <file>}]`, as the binder takes them).
fn mentioned(pieces: &[Piece]) -> (String, Vec<Value>) {
    let (mut text, mut references) = (String::new(), vec![]);
    let (mut images, mut videos) = (0, 0);
    for piece in pieces {
        let words = match piece {
            Piece::Words(words) => words.clone(),
            Piece::File { kind, file } => {
                let n = if *kind == "image" { &mut images } else { &mut videos };
                *n += 1;
                let key = format!("{kind}_{n}");
                let mut reference = Map::new();
                reference.insert("name".into(), Value::from(key.as_str()));
                reference.insert((*kind).into(), Value::from(file.as_str()));
                references.push(Value::Object(reference));
                format!("<{key}>")
            }
        };
        if !text.is_empty() && !text.ends_with(char::is_whitespace) && !words.starts_with(char::is_whitespace) {
            text.push(' ');
        }
        text.push_str(&words);
    }
    (text, references)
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
            "metadata": asked.metadata,
            "parallel_tool_calls": false,
            "tool_choice": "auto",
            "tools": [],
            "text": {"format": {"type": "text"}},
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
            streams: asked.stream,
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
