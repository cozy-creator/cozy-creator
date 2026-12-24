//! A response's conversation summed up (cl-1543), as the Responses API has it: on its own once it passes `context_management`'s
//! `compact_threshold`, or asked for by a `compaction_trigger` or at `responses/compact`. The function that answers it writes the summary
//! (`compaction`), in runs of their own beside the response's, whose keys begin with its own, so that `previous_response_id` finds them.
//! What's left of the conversation is a `compaction` item, which stands for everything before it in the next request's `input`. It is
//! encoded, not encrypted: it holds only what the app said and was answered.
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
    compaction::{self, Compacted, Room, Talk},
    store::RunJournal,
};

/// What follows a response's own key in those of the runs that sum its conversation up, and of the one that answers it then.
const SUMS: &str = "-sum-";
const ANSWERS: &str = "-next";

/// What a `compaction` item holds.
#[derive(Default, Deserialize, Serialize)]
pub(super) struct Window {
    /// What system and developer messages said.
    #[serde(default)]
    pub system: String,
    /// As a function with a prompt reads them.
    messages: Vec<Map<String, Value>>,
}

impl Window {
    pub(super) fn of(system: &str, turns: &[Turn]) -> Self {
        let messages = turns.iter().map(|turn| match turn.prompted() {
            Value::Object(message) => message,
            _ => Map::new(),
        });
        Self { system: system.to_owned(), messages: messages.collect() }
    }

    pub(super) fn written(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(json!(self).to_string())
    }

    pub(super) fn read(content: &str) -> Option<Self> {
        serde_json::from_slice(&base64::engine::general_purpose::STANDARD.decode(content).ok()?).ok()
    }

    pub(super) fn turns(&self) -> Vec<Turn> {
        self.messages.iter().map(Turn::from_message).collect()
    }
}

/// A conversation summed up: what's left of it, and what its last summary's run used.
pub(super) struct Summed {
    pub turns: Vec<Turn>,
    pub usage: Value,
}

/// `turns` with a summary in place of the older ones, asked of the function `input` calls (`compaction::compact`). None: there's nothing
/// older. `room`: how long it is by a run that counted it, with the question `next` if there's one.
async fn summed<'a>(input: &'a Map<String, Value>, prompt: Option<&'a str>, max_tokens: bool, turns: &[Turn], room: Option<Room>, next: Option<&Turn>, run: &'a Ask<'a>) -> Result<Option<Vec<Turn>>, Error> {
    let message = |turn: &Turn| if prompt.is_some() { turn.prompted() } else { turn.message() };
    let mut messages: Vec<Value> = turns.iter().map(message).collect();
    // A call is read with what it returned.
    for call in turns.last().into_iter().flat_map(|last| &last.calls) {
        messages.push(json!({"role": "tool", "call": call["id"], "text": "It hasn't returned yet."}));
    }
    let asked = turns.iter().rev().find(|turn| turn.role == "user" && !turn.opens());
    let room = room.unwrap_or_else(|| Room::guessed(&messages));
    let talk = Talk { input, prompt, max_tokens, messages, asked: asked.map(Turn::words).unwrap_or_default(), room, next: next.map(message), reads: room.limit };
    let Some(Compacted { summary, from }) = compaction::compact(talk, run).await? else { return Ok(None) };
    let opening = summary.opening("");
    let opening = Turn::from_message(opening.as_object().expect("a message is an object"));
    Ok(Some(std::iter::once(opening).chain(turns.iter().skip(from).cloned()).collect()))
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
    let (nth, usage) = (AtomicUsize::new(0), std::sync::Mutex::new(Value::Null));
    let run = |input: Map<String, Value>| {
        let key = format!("{key}{SUMS}{}", nth.fetch_add(1, Ordering::Relaxed));
        let usage = &usage;
        async move {
            let run = ran(api, &key, call.with(input)).await?;
            *usage.lock().expect("usage lock") = super::extract_response_metadata(run.result.as_ref()).0;
            answered(&run)
        }
        .boxed()
    };
    let turns = summed(&call.input, call.prompt.as_deref(), call.has("max_tokens"), turns, room, next, &run).await?;
    let usage = usage.lock().expect("usage lock").take();
    Ok(turns.map(|turns| Summed { turns, usage }))
}

/// The key of the run that answers the response under `key`, once its model refused it as too long and it was summed up.
pub(super) fn next_key(key: &str) -> String {
    format!("{key}{ANSWERS}")
}

/// What was left of `turns`, the conversation up to the answer of the response under `key`, when it was summed up after that: worked out
/// again from the runs that did. None: it wasn't.
pub(super) fn summed_before(api: &Api, store: &crate::project::ProjectStore, key: &str, asked: &Map<String, Value>, system: &str, turns: &[Turn], room: Option<Room>) -> Option<Vec<Turn>> {
    let held = |n: usize| store.keyed(&format!("{key}{SUMS}{n}")).ok().flatten();
    held(0)?;
    let mut input = asked.clone();
    let messages = input.remove("messages").unwrap_or_default();
    // A function with a prompt reads it, and each message, as text and what that names.
    let prompt = input.remove("prompt").unwrap_or_else(|| messages[0]["text"].clone()).is_object().then_some("prompt");
    if !system.is_empty() {
        input.insert("system".into(), system.into());
    }
    let nth = AtomicUsize::new(0);
    let run = |input: Map<String, Value>| {
        let row = held(nth.fetch_add(1, Ordering::Relaxed));
        // One that summed up other messages than it would now says nothing of these.
        let count = |input: &Map<String, Value>| input.get("messages").and_then(Value::as_array).map(Vec::len);
        let result = row
            .filter(|row| row.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok()).is_some_and(|sent: Map<String, Value>| count(&sent) == count(&input)))
            .and_then(|row| api.calcifer.record(&row).ok())
            .ok_or_else(|| Error::new(Kind::NotFound, compaction::FAILED, "that summary isn't there"))
            .and_then(|run| answered(&run));
        std::future::ready(result).boxed()
    };
    summed(&input, prompt, false, turns, room, None, &run).now_or_never()?.ok()?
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
        crate::vlm::wait_for_preparing_run(&submitted.run, &mut tail, &mut api.stop_signal(), None, |run| record(api, run)).await?;
    }
}

pub(super) fn record(api: &Api, run: &RunId) -> Option<Run> {
    let row = api.calcifer.run_store(run.as_str()).and_then(|store| Ok(store.run(run.as_str())?)).ok().flatten()?;
    api.calcifer.record(&row).ok()
}

/// A run someone waits for: canceled if they leave before it ends.
struct Going(Arc<Api>, Option<RunId>);

impl Drop for Going {
    fn drop(&mut self) {
        if let Some(run) = &self.1
            && let Err(e) = self.0.calcifer.cancel(run)
        {
            tracing::warn!(%run, "canceling a summary no one waits for: {e}");
        }
    }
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

/// `POST /v1/projects/{id}/openai/responses/compact`'s answer, or a `compaction_trigger`'s: the item that stands for all of `turns`.
pub(super) async fn item_of(api: &Arc<Api>, call: &Call, key: &str, system: &str, turns: &[Turn]) -> Result<(String, Value), Refusal> {
    if turns.is_empty() {
        return Err(super::invalid("input_empty", "There's nothing to sum up: the request has no messages."));
    }
    let summed = sum_up(api, call, key, turns, None, None).await.map_err(Refusal)?;
    let (turns, usage) = match &summed {
        Some(Summed { turns, usage }) => (turns.as_slice(), usage.clone()),
        // As short as it gets.
        None => (turns, json!({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})),
    };
    Ok((Window::of(system, turns).written(), usage))
}
