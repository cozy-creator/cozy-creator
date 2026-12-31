//! The project's one conversation with its assistant (cl-1925): a chat box like any other (`chat`, `chat_work`, `chat_line`), known by its id, which
//! the canvas doesn't show. A message goes on from the end of it, says what its person was looking at, and rents nothing. What the assistant may do
//! unasked is settled here, whatever its guide says.
use std::{collections::BTreeSet, sync::Arc};

use api::{
    calcifer::project::{AssistantNow, AssistantSay, LookedAt, MessageNow},
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
    http::StatusCode,
};
use serde_json::{Value, json};

use super::{
    Project,
    chat,
    chat_line::{self, Goes, Message},
    folder::{self, Folder, Lock},
    format::{self, NODE_KIND, TEXT},
    functions::{self, Wants},
    graph::name_key,
    vlm_routes,
    written::{Boxed, TOOL, Written},
};
use crate::api::{Api, Refusal, parse};

/// Its box's id, on every computer that has the project: made on two of them, it's one box.
pub(super) const ID: &str = "assistant";
const NAME: &str = "assistant";
/// The most takes it starts for one message without its person's yes, over all its calls.
const UNASKED: usize = 4;
/// What it's told first, in place of a chat box's `functions::HERE` and `ABLE`. The same from one message to the next, so that what's saved of the
/// conversation still fits.
pub(super) const HERE: &str = "You are the assistant of a project in Cozy Creator, a program that makes pictures, videos, sound and words with AI models. The project is a canvas of boxes, each with a name. One that makes something has a tool, a prompt, and takes: what it made so far. In a prompt, <name> stands for what the box of that name shows.";
pub(super) const ABLE: &str = "Do what the person wants with your functions. They name a box in words of their own: find it, read it, then change it. If you can't tell what they mean, ask one short question. Answer a question without changing anything. Write a prompt that says everything, as the model that draws sees nothing of this talk. Render a box once it says what they want, unless they want to see it first. Go on until what they asked for is done, and do no more than that. Look at what you made: if something isn't as asked, say in a sentence what and how you'd mend it, and offer to make it anew. Make it anew by yourself only if it failed, or if they've asked you to go on until it's right. Answer briefly, in their language.";

fn found(written: &Written) -> Option<&Boxed> {
    written.boxes.iter().find(|held| held.id == ID)
}

/// Whether chat `name` is the assistant's.
pub(super) fn is(folder: &Folder, name: &str) -> Result<bool, Error> {
    folder.reading_boxes(|written| found(written).is_some_and(|held| name_key(&held.name) == name_key(name)))
}

/// The tool that `model` holds a conversation with, and the model's title.
pub(crate) fn answers_with(api: &Api, model: &str) -> Result<(String, String), Error> {
    let refused = |why: String| Error::new(Kind::Validation, "assistant_model", why).remedy("Choose another model for the assistant in Settings.");
    let (_, title, _, interface) = vlm_routes::resolve_tool_interface(api, model).ok_or_else(|| refused(format!("There's no model {model} here for the assistant.")))?;
    let talks = interface.callables.iter().find(|callable| chat::prompt_of(&callable.request).is_some());
    let talks = talks.ok_or_else(|| refused(format!("{title} holds no conversation, so it can't be the assistant.")))?;
    Ok((format!("{model}/{}", talks.name), title))
}

/// Its box by name, made if there's none yet, and set to answer with `tool`.
fn there(folder: &Folder, tool: &str) -> Result<String, Error> {
    folder.act(|| {
        if let Some((name, same)) = folder.reading_boxes(|written| found(written).map(|held| (held.name.clone(), held.get(TOOL).and_then(Value::as_str) == Some(tool))))? {
            if !same {
                folder.edit(|written| {
                    let held = written.boxes.iter_mut().find(|held| held.id == ID).expect("it was there under the same lock");
                    held.fields.retain(|(field, _)| field != TOOL);
                    held.fields.insert(0, (TOOL.to_owned(), json!(tool)));
                    Ok(())
                })?;
            }
            return Ok(name);
        }
        let names = folder.reading_boxes(Written::names)?;
        let name = folder.reading_lock(|lock| format::free_of(|name| names.contains(&name_key(name)), lock, NAME))?;
        let fields = vec![(TOOL.to_owned(), json!(tool)), (NODE_KIND.to_owned(), json!(TEXT))];
        folder.edit(|written| {
            written.boxes.push(Boxed { id: ID.into(), name: name.clone(), fields, at: None });
            Ok(())
        })?;
        Ok(name)
    })
}

/// The turn the conversation ends on, there or under way: the last message in line that isn't held, else the last one asked. One that failed without a
/// word is passed over: nothing goes on from there, and there is no other conversation to turn to.
///
/// `but`: messages it can't be, as they wait for the one that asks.
pub(super) fn end(lock: &Lock, name: &str, but: &BTreeSet<String>) -> Option<String> {
    let line = lock.walk.messages.iter().rev().find(|message| message.of == ID && message.goes != Goes::Held && !but.contains(&message.key)).map(|message| message.key.clone());
    let asked = || lock.walk.asks.iter().flat_map(|ask| &ask.takes).filter(|take| take.chat.is_some() && name_key(&take.asset) == name_key(name)).map(|take| take.key.clone()).last();
    let sent = || lock.pending.iter().find(|(_, pending)| pending.version.turn.is_some() && name_key(&pending.asset) == name_key(name)).map(|(key, pending)| pending.job_of(key).to_owned());
    let landed = || lock.asset(name)?.versions.iter().filter(|version| version.answers()).max_by_key(|version| version.number).map(|version| version.id.clone());
    line.or_else(asked).or_else(sent).or_else(landed)
}

/// `GET /v1/projects/{id}/assistant`.
pub(super) async fn now(State(api): State<Arc<Api>>, Path(id): Path<String>) -> Result<Json<AssistantNow>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let named = project.folder.reading_boxes(|written| found(written).map(|held| held.name.clone())).map_err(Refusal)?;
    let model = api.machines.assistant();
    let (tool, title) = match answers_with(&api, &model) {
        Ok(found) => found,
        Err(why) => return Ok(Json(AssistantNow { name: named, tool: model.clone(), title: model, cannot: Some(why) })),
    };
    let ready = super::director_loop::ready_machine(&api, &project, &[]).map_err(Refusal)?.name.is_some() || super::director_loop::comes_up(&api, &project, &[]);
    let nowhere = || Error::new(Kind::Unavailable, "no_machine", format!("No machine is ready that {title} could run on.")).remedy("Start this computer's machine or rent one. What you write waits until then.");
    let cannot = api::builtins::servable(&tool).err().map(|why| Error::new(Kind::Unavailable, why.code(), format!("{title} can't run here: {why}."))).or_else(|| (!ready).then(nowhere));
    Ok(Json(AssistantNow { name: named, tool, title, cannot }))
}

/// `POST /v1/projects/{id}/assistant`.
pub(super) async fn say(State(api): State<Arc<Api>>, Path(id): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<(StatusCode, Json<Vec<MessageNow>>), Refusal> {
    let AssistantSay { take, text, pasted, at, on } = parse(&body?)?;
    let target = chat_line::target(&api, on).map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    let name = there(&project.folder, &answers_with(&api, &api.machines.assistant()).map_err(Refusal)?.0).map_err(Refusal)?;
    let message = Message { key: take, of: ID.into(), text, pasted, after: None, returned: vec![], target, at, goes: Goes::Next, failure: None };
    // It goes on from where the conversation is as it's written down. Past an answer that was stopped or failed too: its person has just said so.
    chat_line::put(&api, &project, message, |lock, message| {
        message.after = end(lock, &name, &BTreeSet::new());
        if message.after.as_ref().is_none_or(|after| !chat_line::going(lock, after)) {
            message.goes = Goes::Now;
        }
    }).map(|now| (StatusCode::ACCEPTED, Json(now))).map_err(Refusal)
}

/// What the model is told of what its person was looking at as they wrote. Empty: nothing that's still there.
pub(super) fn looking(folder: &Folder, at: &LookedAt) -> Result<String, Error> {
    let called = |id: &String| folder.reading_boxes(|written| written.boxes.iter().find(|held| held.id == *id).map(|held| held.name.clone()));
    let mut said = vec![];
    if let Some(name) = at.box_id.as_ref().map(called).transpose()?.flatten() {
        let take = match &at.take {
            Some(id) => folder.reading_lock(|lock| lock.asset(&name)?.by_id(id).map(|version| version.number))?.map_or(", a draft of it".to_owned(), |number| format!(", take {number}")),
            None => String::new(),
        };
        let segment = at.segment.map(|n| format!(", segment {}", n + 1)).unwrap_or_default();
        said.push(format!("looks at <{name}>{take}{segment}"));
    }
    let chosen: Vec<String> = at.selected.iter().map(called).collect::<Result<Vec<_>, _>>()?.into_iter().flatten().map(|name| format!("<{name}>")).collect();
    if !chosen.is_empty() {
        said.push(format!("has chosen {}", chosen.join(", ")));
    }
    if said.is_empty() {
        return Ok(String::new());
    }
    Ok(format!("[The person {}.]", said.join(" and ")))
}

/// The most boxes it's told of as a conversation begins.
const NAMED: usize = 40;

/// The names and kinds of the project's boxes, those used last first: once, as a conversation begins, as Qwen's own coding agent is told of a folder's
/// files (https://github.com/QwenLM/qwen-code/blob/main/packages/core/src/core/environmentContext.ts). Without that it made up people who had a box.
pub(super) fn names(folder: &Folder) -> Result<String, Error> {
    let read = folder.node_snapshot()?;
    let boxes = functions::boxes_of(&read);
    if boxes.is_empty() {
        return Ok(String::new());
    }
    let named: Vec<String> = boxes.iter().take(NAMED).map(|held| format!("{} ({})", held.name, super::nodes::view(held, &read.lock, folder).kind)).collect();
    let more = if boxes.len() > NAMED { format!(" and {} more", boxes.len() - NAMED) } else { String::new() };
    Ok(format!("[The project's boxes: {}{more}]", named.join(", ")))
}

/// Whether chat `name` may do the render that `wants` describes, for the message that answer `answer` belongs to, without asking: it's the assistant's, a
/// machine is ready, and with those it has started for it they aren't too many, or its person has said yes to takes of all these boxes already.
pub(super) fn unasked(api: &Arc<Api>, project: &Project, name: &str, answer: &str, wants: &Wants) -> Result<bool, Error> {
    if !is(&project.folder, name)? {
        return Ok(false);
    }
    let few = project.folder.reading_lock(|lock| {
        let Some(line) = lock.asset(name).and_then(|held| Some(chat::line(held, held.by_id(answer)?).0)) else { return false };
        let Some(began) = chat::began(&line) else { return false };
        let more: usize = wants.takes.values().map(|n| *n as usize).sum();
        let (mut started, mut agreed) = (0, BTreeSet::new());
        // Oldest first: what went past the count, somebody has said yes to. That outlasts a message in between, which is counted anew.
        for (_, turn) in line[..=began].iter().rev() {
            if turn.asks() {
                started = 0;
            }
            for did in turn.own().filter_map(|call| turn.did.get(&call.id)) {
                started += did.made.iter().map(|made| made.takes.len()).sum::<usize>();
                if started > UNASKED {
                    agreed.extend(did.made.iter().filter(|made| !made.takes.is_empty()).map(|made| &made.box_id));
                }
            }
        }
        started + more <= UNASKED || wants.takes.keys().all(|name| wants.of.iter().any(|(id, of)| of == name && agreed.contains(id)))
    })?;
    Ok(few && super::director_loop::ready_machine(api, project, &[])?.name.is_some())
}
