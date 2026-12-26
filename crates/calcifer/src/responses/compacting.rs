//! A response's conversation summed up (cl-1543), as the Responses API has it: on its own once it passes `context_management`'s
//! `compact_threshold`, or asked for by a `compaction_trigger` or at `responses/compact`. The function that answers it writes the summary
//! (`compaction`), in runs of their own beside the response's. What's left of the conversation is a `compaction` item, which stands for
//! everything before it in the next request's `input`. It is encoded, not encrypted: it holds only what the app said and was answered.
//! The project keeps the same by the response's id, for a request that names that as `previous_response_id`.
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

use ::api::{
    calcifer::{Event, Run, RunRequest, Status},
    error::{Error, Kind},
    ids::RunId,
};
use base64::Engine as _;
use futures_util::{FutureExt as _, future::BoxFuture};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::broadcast;

use super::{Call, Turn, answers};
use crate::{
    api::{Api, Refusal},
    compaction::{self, Compacted, Room, Scale, Summary, Talk},
    store::RunJournal,
};

/// What a `compaction` item holds.
#[derive(Default, Deserialize, Serialize)]
pub(super) struct Window {
    /// What system and developer messages said.
    #[serde(default)]
    pub system: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summary: Option<Summary>,
    /// What came after that, as a function with a prompt reads them.
    messages: Vec<Map<String, Value>>,
}

impl Window {
    pub(super) fn of(system: &str, turns: &[Turn]) -> Self {
        let summary = turns.first().and_then(|turn| turn.summary.clone());
        let messages = turns.iter().filter(|turn| turn.summary.is_none()).map(|turn| match turn.prompted() {
            Value::Object(message) => message,
            _ => Map::new(),
        });
        Self { system: system.to_owned(), messages: messages.collect(), summary }
    }

    pub(super) fn written(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(json!(self).to_string())
    }

    pub(super) fn read(content: &str) -> Option<Self> {
        serde_json::from_slice(&base64::engine::general_purpose::STANDARD.decode(content).ok()?).ok()
    }

    pub(super) fn turns(&self) -> Vec<Turn> {
        self.summary.iter().map(opening).chain(self.messages.iter().map(Turn::from_message)).collect()
    }
}

/// A conversation summed up: what's left of it, and what its last summary's run used.
pub(super) struct Summed {
    pub turns: Vec<Turn>,
    pub usage: Value,
    /// That run.
    pub by: String,
}

fn opening(summary: &Summary) -> Turn {
    Turn { role: "user", summary: Some(summary.clone()), ..Turn::default() }
}

/// As the function `call` calls reads them.
fn messages(call: &Call, turns: &[Turn]) -> Vec<Value> {
    turns.iter().map(|turn| if call.prompt.is_some() { turn.prompted() } else { turn.message() }).collect()
}

/// `turns` with a summary in place of the older ones, asked of the function `call` calls (`compaction::compact`). None: there's nothing
/// older. `room`: how long it is by a run that counted it, with the question `next` if there's one.
async fn summed<'a>(call: &'a Call, turns: &[Turn], room: Option<Room>, next: Option<&Turn>, run: &'a Ask<'a>) -> Result<Option<Vec<Turn>>, Error> {
    let (messages, next) = (messages(call, turns), messages(call, next.map(std::slice::from_ref).unwrap_or_default()));
    let scale = match room {
        Some(room) => Scale::new(&call.input, messages.iter().chain(&next), room.tokens),
        None => Scale::guessed(&call.input, &messages),
    };
    let (limit, reads) = room.map_or((compaction::UNKNOWN, compaction::UNKNOWN), |room| (room.target, room.limit));
    let talk = Talk {
        input: &call.input,
        prompt: call.prompt.as_deref(),
        max_tokens: call.has("max_tokens"),
        messages,
        earlier: turns.first().and_then(|turn| turn.summary.clone()),
        asked: turns.iter().rev().find(|turn| turn.role == "user" && turn.summary.is_none()).map(Turn::prompt),
        scale,
        next: scale.part(&next),
        limit,
        reads,
    };
    let Some(Compacted { summary, from }) = compaction::compact(talk, run).await? else { return Ok(None) };
    Ok(Some(std::iter::once(opening(&summary)).chain(turns.iter().skip(from).cloned()).collect()))
}

/// Why `turns` with the question `next`, refused at `room`, can't be made to fit.
pub(super) fn too_long(call: &Call, turns: &[Turn], next: Option<&Turn>, room: Room) -> Error {
    let (messages, next) = (messages(call, turns), messages(call, next.map(std::slice::from_ref).unwrap_or_default()));
    let returned = messages.iter().rposition(|message| message["role"] != "tool").map_or(0, |at| at + 1);
    Scale::new(&call.input, messages.iter().chain(&next), room.tokens).too_long(room.limit, next.first(), &messages[returned..])
}

type Ask<'a> = dyn Fn(Map<String, Value>) -> BoxFuture<'a, Result<Value, Error>> + Send + Sync + 'a;

/// What `run` answered, its words as `text`; else why it didn't.
fn answered(run: &Run) -> Result<Value, Error> {
    match (run.status, &run.reason) {
        (Status::Completed, _) => {
            let mut result = run.result.clone().unwrap_or_default();
            if result.get("text").is_none() && result.is_object() {
                result["text"] = answers(run.result.as_ref()).into_iter().next().map(|(_, text)| text).into();
            }
            Ok(result)
        }
        (_, Some(reason)) => Err(Error::new(Kind::Unavailable, &reason.code, &reason.message)),
        (_, None) => Err(Error::new(Kind::Unavailable, compaction::FAILED, "the run that sums it up was stopped")),
    }
}

/// `turns` of the response under `key` summed up, in runs of their own. `room` and `next`: as `summed`'s.
pub(super) async fn sum_up(api: &Arc<Api>, call: &Call, key: &str, turns: &[Turn], room: Option<Room>, next: Option<&Turn>) -> Result<Option<Summed>, Error> {
    let (nth, last) = (AtomicUsize::new(0), std::sync::Mutex::new((Value::Null, String::new())));
    let run = |input: Map<String, Value>| {
        let key = format!("{key}-sum-{}", nth.fetch_add(1, Ordering::Relaxed));
        let last = &last;
        async move {
            let run = ran(api, &key, call.with(input)).await?;
            *last.lock().expect("summary lock") = (super::extract_response_metadata(run.result.as_ref()).0, run.id.to_string());
            answered(&run)
        }
        .boxed()
    };
    let turns = summed(call, turns, room, next, &run).await?;
    let (usage, by) = std::mem::take(&mut *last.lock().expect("summary lock"));
    Ok(turns.map(|turns| Summed { turns, usage, by }))
}

/// What a project keeps of a response whose conversation was summed up, by its id.
#[derive(Deserialize, Serialize)]
struct Kept {
    window: Window,
    /// The answer comes after that, in the run it's kept by.
    answered: bool,
}

/// The conversation of response `id`, as it goes on from there, is `window`, with run `by`'s answer after it if that `answered` it. It's kept
/// as long as that run.
pub(super) async fn keep(api: &Arc<Api>, project: &str, id: &str, window: &Window, by: &str, answered: bool) -> Result<(), Error> {
    let store = api.projects.store(api, project).await?;
    let held = json!({"window": window, "answered": answered}).to_string();
    store.keep_response(id, by, &held).map_err(|error| Error::new(Kind::Unavailable, "project_journal", error.to_string()))
}

/// What `keep` kept of response `id`: the run, the window, and whether that run's answer comes after it.
pub(super) fn kept(store: &crate::project::ProjectStore, id: &str) -> Option<(String, Window, bool)> {
    let (by, held) = store.response(id).ok()??;
    let Kept { window, answered } = serde_json::from_str(&held).ok()?;
    Some((by, window, answered))
}

/// The run of `ask` under `key`, submitted, and what's said of it from there. One Calcifer first prepares for (an update of a
/// machine or of Cozy) is submitted again under the same key once that ended.
pub(super) async fn submitted(api: &Arc<Api>, key: &str, ask: &RunRequest) -> Result<(Run, broadcast::Receiver<(RunId, Event)>), Error> {
    loop {
        let mut tail = api.calcifer.subscribe();
        let submitted = crate::runs::request_with_priority(api, key, ask.clone(), ::api::machine::RequestPriority::Interactive).await?;
        if !submitted.preparing {
            return Ok((submitted.run, tail));
        }
        // Its failure is the answer: asked again, it would only install again.
        crate::vlm::wait_for_preparing_run(&submitted.run, &mut tail, &mut api.stop_signal(), None, |run| api.calcifer.run_now(run)).await?;
    }
}

/// A run someone waits for: canceled if they leave before it ends.
struct Going(Arc<Api>, Option<RunId>);

impl Drop for Going {
    fn drop(&mut self) {
        if let Some(run) = &self.1
            && let Err(e) = self.0.calcifer.cancel(run)
        {
            tracing::warn!(%run, "canceling a run no one waits for: {e}");
        }
    }
}

/// `keep`, of response `id`, which `run` is about to answer: without that it's canceled.
pub(super) async fn keep_going(api: &Arc<Api>, project: &str, id: &str, window: &Window, run: &RunId) -> Result<(), Error> {
    let mut going = Going(api.clone(), Some(run.clone()));
    keep(api, project, id, window, run.as_str(), true).await?;
    going.1 = None;
    Ok(())
}

/// `ask`'s run under `key`, once it ended.
async fn ran(api: &Arc<Api>, key: &str, ask: RunRequest) -> Result<Run, Error> {
    let (run, mut tail) = submitted(api, key, &ask).await?;
    let mut stop = api.stop_signal();
    let mut going = Going(api.clone(), Some(run.id.clone()));
    let ended = |run: &Run| matches!(run.status, Status::Completed | Status::Failed | Status::Canceled);
    let mut now = Some(run.clone());
    loop {
        if let Some(run) = now.take().filter(ended) {
            going.1 = None;
            return Ok(run);
        }
        let received = tokio::select! {
            received = tail.recv() => received,
            () = super::stopping(&mut stop) => Err(broadcast::error::RecvError::Closed),
        };
        now = match received {
            Ok((id, Event::Completed { run: ended, .. } | Event::Failed { run: ended, .. } | Event::Canceled { run: ended, .. })) if id == run.id => Some(ended),
            Ok(_) => None,
            Err(broadcast::error::RecvError::Lagged(_)) => Some(crate::api::as_it_stands(api, run.project_id.as_deref(), &run.id).await?),
            Err(broadcast::error::RecvError::Closed) => return Err(Error::new(Kind::Unavailable, ::api::error::STOPPING, "Cozy stopped.")),
        };
    }
}

/// `POST /v1/projects/{id}/openai/responses/compact`'s answer, or a `compaction_trigger`'s: what stands for all of `turns`, what the last run
/// that summed it up used, and that run. No run: nothing is older than what stays.
pub(super) async fn window_of(api: &Arc<Api>, call: &Call, key: &str, system: &str, turns: &[Turn]) -> Result<(Window, Value, Option<String>), Refusal> {
    if turns.is_empty() {
        return Err(super::invalid("input_empty", "There's nothing to sum up: the request has no messages."));
    }
    let (turns, usage, by) = match sum_up(api, call, key, turns, None, None).await.map_err(Refusal)? {
        Some(Summed { turns, usage, by }) => (turns, usage, Some(by)),
        // As short as it gets.
        None => (turns.to_vec(), json!({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}), None),
    };
    Ok((Window::of(system, &turns), usage, by))
}
