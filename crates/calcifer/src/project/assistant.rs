//! The project's one conversation with its assistant (cl-1925): a chat box like any other (`chat`, `chat_work`, `chat_line`), known by its id, which
//! the canvas doesn't show. A message goes on from the end of it, says what its person was looking at, and rents nothing. What the assistant may do
//! unasked is settled here, whatever its guide says.
use std::{collections::{BTreeMap, BTreeSet}, sync::Arc};

use api::{
    calcifer::project::{AssistantNow, AssistantSay, LookedAt, MessageNow},
    error::{Error, Kind},
    machine as v1,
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
    chat::{self, Did},
    chat_asked,
    chat_line::{self, Goes, Message},
    folder::{self, Folder, Lock},
    format::{self, NODE_KIND, TEXT},
    functions,
    graph::name_key,
    nodes, vlm_routes,
    written::{Boxed, TOOL, Written},
};
use crate::api::{Api, Refusal, parse};

/// Its box's id, on every computer that has the project: made on two of them, it's one box.
pub(super) const ID: &str = "assistant";
const NAME: &str = "assistant";
/// The most takes it starts for one message without its person's yes, over all its calls.
const UNASKED: usize = 4;
/// How many boxes it's told of with a message, and how much of each one's words.
const LISTED: usize = 40;
const BEGINS: usize = 48;
/// How it's told of one that isn't there any more.
const GONE: &str = " is gone";

/// What it's told first, in place of a chat box's `functions::HERE` and `ABLE`. The same from one message to the next, so that what's saved of the
/// conversation still fits.
pub(super) const HERE: &str = "You are the assistant of a project in Cozy Creator, a program that makes pictures, videos, sound and words with AI models. The project is a canvas of boxes, each with a name. A box holds a picture, a video, a sound or words. One that makes something also has a tool, its settings, such as a prompt, and its takes: what it made so far. In a prompt, <name> stands for what the box of that name holds.";
pub(super) const ABLE: &str = "You do what the person wants with your functions. A line before a message says what they look at as they write it: that's what \"this\" most likely means. They name a box as <Ferry> or in words of their own, such as \"the ferry\": find it in the list of boxes, or with list_boxes and look_at. Answer a question without changing anything.\n\nWrite a prompt as the person would, in one to four short, plain sentences: Cozy writes it out for the model by itself. It has to say everything, as the model sees nothing of this conversation: never \"as before\". Render a box as soon as it says what they want. When they say \"just make it\" or \"let me see first\", that holds from then on.\n\nYou can't rent machines or reach other projects, other files or Cozy's settings. Say only what your functions returned: never that something is done that they didn't tell you. Answer briefly, in their language.";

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

/// What an answer needs: the function, its package and name, and its models, `(slot, checkpoint)`.
struct Needs {
    tool: String,
    package: String,
    function: String,
    models: Vec<(String, String)>,
}

impl Needs {
    fn now(api: &Api) -> Option<Self> {
        let (tool, _) = answers_with(api, &api.machines.assistant()).ok()?;
        let (package, _, function, interface) = vlm_routes::resolve_tool_interface(api, &tool)?;
        let callable = interface.callables.iter().find(|callable| callable.name == function)?;
        let models = callable.models.iter().filter(|slot| !slot.on_demand).map(|slot| Some((slot.param.clone(), slot.default.clone()?))).collect::<Option<_>>()?;
        Some(Self { tool, package, function, models })
    }

    /// Whether all of its models are among `held`, whole and in the release it names: another would have to be downloaded.
    fn held(&self, held: &[v1::Model]) -> bool {
        let whole = |held: &v1::Checkpoint| held.complete != Some(false) && held.held_bytes >= held.bytes;
        self.models.iter().all(|(_, checkpoint)| {
            let (model, release) = checkpoint.split_once('@').unwrap_or((checkpoint, ""));
            held.iter().any(|held| held.model == model && held.checkpoints.iter().any(|held| whole(held) && (release.is_empty() || held.release == release)))
        })
    }
}

/// What the machine that a message would be answered on gets ready as the chat is open (cl-1936): the assistant's models, read into its RAM where
/// there's room. None: none is up, or it doesn't hold them, as nothing is downloaded for that.
pub(super) fn ahead(api: &Arc<Api>, project: &Project) -> Option<(String, String, v1::Predicted)> {
    let needs = Needs::now(api)?;
    let machine = super::director_loop::ready_machine(api, project, &[]).ok()?.name?;
    needs.held(&api.machines.frame(&machine)?.models).then(|| {
        let models = needs.models.iter().map(|(slot, checkpoint)| (slot.as_str(), checkpoint.as_str()));
        let item = crate::prefetch::models_item(&needs.package, &needs.function, models);
        (machine, needs.tool.clone(), v1::Predicted { soon: true, ..item })
    })
}

/// Somebody opened the chat themselves, or writes in it: this computer's machine starts, if the answer would be made here and nothing has to be
/// downloaded for that. A rented one is never woken.
pub(super) fn wanted(api: &Arc<Api>, project: &Arc<Project>) {
    if !answers_here(api, project) {
        return;
    }
    let Some(needs) = Needs::now(api).filter(|needs| !needs.models.is_empty()) else { return };
    let api = api.clone();
    tokio::spawn(async move {
        if !needs.held(&api.machines.models_here().await) {
            return;
        }
        let home = api.machines.hubs.home().clone();
        let ready = tokio::task::spawn_blocking(move || engine::card_is_ready(&home, platform::exe::running().ok().as_deref()));
        if ready.await.unwrap_or(false) && let Err(error) = api.machines.local_up().await {
            tracing::warn!("this computer's machine didn't start for the assistant: {}", error.message);
        }
    });
}

/// Whether a message would be answered by this computer's machine, which isn't up yet.
pub(super) fn answers_here(api: &Arc<Api>, project: &Project) -> bool {
    let another = super::director_loop::ready_machine(api, project, &[]).ok().and_then(|there| there.name).is_some_and(|name| name != "local");
    !another && super::director_loop::comes_up(api, project, &[])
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

/// The boxes it's told of beside a message, so that it finds what "the ferry" or "the last one" means: each one's name, kind, newest take and how its
/// words begin. In a large project those used last; the rest it finds with `list_boxes`. Said whole once, and from then on only what's new or
/// changed, or a long conversation would be full of it. `after`: the turn the message goes on from.
pub(super) fn boxes(folder: &Folder, name: &str, after: Option<&String>) -> Result<String, Error> {
    let read = folder.node_snapshot()?;
    let others: Vec<&Boxed> = read.written.boxes.iter().filter(|held| held.id != ID).collect();
    let used = |at: &usize| (read.lock.asset(&others[*at].name).and_then(|held| held.versions.iter().filter_map(|version| version.created_at_ms).max()), *at);
    let mut last: Vec<usize> = (0..others.len()).collect();
    last.sort_by_key(|at| std::cmp::Reverse(used(at)));
    last.truncate(LISTED);
    last.sort_unstable();
    let newest = (0..others.len()).filter(|at| used(at).0.is_some()).max_by_key(used);
    let row = |at: usize| {
        let view = nodes::view(others[at], &read.lock, folder);
        let take = read.lock.asset(&view.name).and_then(folder::Asset::latest_succeeded).map(|version| format!(", take {}{}", version.number, if newest == Some(at) { ", the last made" } else { "" })).unwrap_or_default();
        let words: String = functions::begins(functions::words_of(&view)).chars().take(BEGINS).collect();
        let words = if words.is_empty() { words } else { format!(": {words}") };
        format!("<{}> ({}{take}){words}", view.name, view.kind)
    };
    // What the model still reads of earlier lists: the newest line of each box.
    let named = |line: &str| Some(name_key(line.strip_prefix('<')?.split_once('>')?.0));
    let mut known: BTreeMap<String, String> = BTreeMap::new();
    if let Some((held, after)) = read.lock.asset(name).and_then(|held| Some((held, held.by_id(after?)?))) {
        let line = chat::line(held, after).0;
        for (_, turn) in chat::sent(&line, None).0 {
            turn.told.lines().filter_map(|line| Some((named(line)?, line))).for_each(|(key, line)| drop(known.entry(key).or_insert_with(|| line.to_owned())));
        }
    }
    let first = known.is_empty();
    let mut said: Vec<String> = last.into_iter().map(row).filter(|line| named(line).is_none_or(|key| known.get(&key) != Some(line))).collect();
    for line in known.iter().filter(|(key, line)| read.written.get(key).is_none() && !line.ends_with(GONE)).map(|(_, line)| line) {
        said.extend(line.split_once('>').map(|(name, _)| format!("{name}>{GONE}")));
    }
    if said.is_empty() {
        return Ok(String::new());
    }
    let more = if first && others.len() > LISTED { format!("\nand {} more, which list_boxes finds", others.len() - LISTED) } else { String::new() };
    let head = if first { functions::BOXES_NOW } else { "[New or changed among the boxes" };
    Ok(format!("{head}:\n{}{more}\n]", said.join("\n")))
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
    Ok(format!("[As they write this, the person {}. \"This\" and \"it\" most likely mean that.]", said.join(" and ")))
}

/// Whether chat `name` may start `more` takes for the message that answer `answer` belongs to without asking: it's the assistant's, its person wrote
/// that message, a machine is ready, and with those it has started for it they aren't too many.
pub(super) fn unasked(api: &Arc<Api>, project: &Project, name: &str, answer: &str, more: usize) -> Result<bool, Error> {
    if !is(&project.folder, name)? {
        return Ok(false);
    }
    let few = project.folder.reading_lock(|lock| {
        let Some(line) = lock.asset(name).and_then(|held| Some(chat::line(held, held.by_id(answer)?).0)) else { return false };
        let Some(asked) = line.iter().position(|(_, turn)| turn.asks()) else { return false };
        let started: usize = line[..=asked].iter().flat_map(|(_, turn)| turn.did.values()).flat_map(|did: &Did| &did.made).map(|made| made.takes.len()).sum();
        started + more <= UNASKED && chat::own_words(line[asked].0).is_some_and(|own| chat_asked::has_typed_words(&own))
    })?;
    Ok(few && super::director_loop::ready_machine(api, project, &[])?.name.is_some())
}
