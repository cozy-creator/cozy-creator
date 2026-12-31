//! What a person writes while their chat still answers (cl-1743): messages in line, each asked by itself once the answer before it is
//! there and what that called for is over, or between two steps of that (cl-1946, `chat_work::between`). They're in the walk's record (`Owed::messages`), so no page need be open, and a restart goes on with them. Only a message's words
//! are kept: what they mention is read as it's asked, as of one sent then. The write that asks it takes it out of the line, so it's asked
//! once, and never lost between the two.
//!
//! Nothing is asked by itself past an answer that was stopped or failed, nor once the project was locked: then a person says so.
use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

use api::{
    calcifer::{
        Event, NoteLevel, On,
        project::{LookedAt, MessageChange, MessageNow, MessageSay, Pickup, Question, Returned},
    },
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
    http::StatusCode,
    response::Response,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::warn;

use super::{
    PLAN_CHANGED, Project, Terms, Walk,
    apply::RACED,
    begin, chat,
    chat_work::{self, Working, runs},
    folder::{Ask, Lock, Target, WalkFile},
    graph, jobs::Told, keep_job, keyed, new_key, planned, takes_held, unseen, vault, written,
};
use crate::{
    api::{Api, Refusal, parse},
    store::RunJournal as _,
};

/// A message in line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Message {
    /// The take that will answer it.
    pub key: String,
    /// Its chat's box, by its id.
    pub of: String,
    pub text: String,
    /// What of it was pasted (`Runs::pasted`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pasted: Vec<(u32, u32)>,
    /// The turn it goes on from: an answer, there or under way, or a message before it, by its take. None: it opens a conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub returned: Vec<Returned>,
    pub target: Target,
    /// What its person was looking at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<LookedAt>,
    #[serde(default)]
    pub goes: Goes,
    /// Why it couldn't be asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<Error>,
}

/// When a message is asked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Goes {
    /// Once the turn before it is answered, and its work is over or between two steps.
    #[default]
    Next,
    /// Once its person says so.
    Held,
    /// They did: as soon as nothing goes on before it, however that ended.
    Now,
}

impl Message {
    pub(super) fn renamed(&mut self, from: &str, to: &str) {
        let mut text = Value::String(std::mem::take(&mut self.text));
        written::rename_field_mentions("prompt", &mut text, &|name| graph::mention_moved(name, from, to));
        self.text = text.as_str().unwrap_or_default().to_owned();
    }

    fn holds(&mut self, failure: Option<Error>) {
        (self.goes, self.failure) = (Goes::Held, failure);
    }

    fn now(&self, whole: bool) -> MessageNow {
        let end = if whole { self.text.len() } else { self.text.floor_char_boundary(super::WORDS_MAX) };
        MessageNow {
            take: self.key.clone(),
            text: self.text[..end].to_owned(),
            pasted: self.pasted.clone(),
            cut: end < self.text.len(),
            after: self.after.clone(),
            at: self.at.clone(),
            held: self.goes == Goes::Held,
            failure: self.failure.clone(),
        }
    }
}

/// The messages in line, by their box's id, in the order written.
pub(super) fn messages_now(walk: &WalkFile) -> HashMap<String, Vec<MessageNow>> {
    let mut now: HashMap<String, Vec<MessageNow>> = HashMap::new();
    walk.walk.messages.iter().for_each(|message| now.entry(message.of.clone()).or_default().push(message.now(false)));
    now
}

/// Whether a message goes on from answer `answer` by itself.
pub(super) fn next(lock: &Lock, answer: &str) -> bool {
    lock.walk.messages.iter().any(|message| message.goes != Goes::Held && message.after.as_deref() == Some(answer))
}

/// Of `messages`, each that `which` names and that goes on from no other one waits for its person: those behind it wait for it.
fn hold(messages: &mut [Message], which: impl Fn(&Message) -> bool) {
    let line: BTreeSet<String> = messages.iter().map(|message| message.key.clone()).collect();
    for message in messages.iter_mut().filter(|message| message.after.as_ref().is_none_or(|after| !line.contains(after)) && which(message)) {
        message.holds(None);
    }
}

/// Message `key`, there or not, and all that wait for it.
fn waiting_for(messages: &[Message], key: &str) -> BTreeSet<String> {
    let mut line = BTreeSet::from([key.to_owned()]);
    while let Some(message) = messages.iter().find(|message| !line.contains(&message.key) && message.after.as_ref().is_some_and(|after| line.contains(after))) {
        line.insert(message.key.clone());
    }
    line
}

/// `after` can be what message `key` goes on from: it waits for no message that waits for it.
fn follows(messages: &[Message], key: &str, after: Option<&String>) -> Result<(), Error> {
    match after.is_some_and(|after| waiting_for(messages, key).contains(after)) {
        true => Err(Error::new(Kind::Conflict, "message_order", "A message can't go after one that waits for it.")),
        false => Ok(()),
    }
}

/// How the turn before a message stands.
#[derive(Clone, Copy, PartialEq)]
enum Before {
    Going,
    /// Answered, by this version.
    Done(u32),
    /// Stopped or failed, or there's nothing of it.
    Over(Option<u32>),
}

/// The turn a chat `name` has come to from turn `from`, whoever asked those after it. `named`: its person named `from`, so only what an
/// answer called for goes on from there, by itself or by what a person said it returned, and nothing past the last answer.
fn come_to(lock: &Lock, name: &str, from: &str, named: bool) -> String {
    let (mut at, mut seen) = (from.to_owned(), BTreeSet::new());
    while seen.insert(at.clone()) {
        let after = |asks: bool, after: Option<&String>| after == Some(&at) && !(named && asks);
        let asked = lock.walk.asks.iter().flat_map(|ask| &ask.takes).find(|take| take.chat.as_ref().is_some_and(|next| after(next.asks, next.after.as_ref()))).map(|take| &take.key);
        let goes_on = |turn: Option<&chat::Turn>| turn.is_some_and(|turn| after(turn.asks(), turn.after.as_ref()));
        let sent = || lock.pending.iter().find(|(_, pending)| goes_on(pending.version.turn.as_ref())).map(|(key, pending)| pending.job_of(key));
        let landed = || lock.asset(name)?.versions.iter().filter(|version| goes_on(version.turn.as_ref()) && (!named || version.answers())).max_by_key(|version| version.number).map(|version| version.id.as_str());
        let Some(next) = asked.map(String::as_str).or_else(sent).or_else(landed) else { break };
        at = next.to_owned();
    }
    at
}

/// Whether turn `id` is in line, being answered, or its answer's calls are being done.
pub(super) fn going(lock: &Lock, id: &str) -> bool {
    lock.walk.messages.iter().any(|message| message.key == id)
        || lock.walk.works.contains_key(id)
        || lock.walk.asks.iter().flat_map(|ask| &ask.takes).any(|take| take.key == id)
        || lock.pending.iter().any(|(key, pending)| pending.job_of(key) == id)
}

/// None: it opens a conversation.
fn before(lock: &Lock, name: &str, message: &Message) -> Option<Before> {
    let at = come_to(lock, name, message.after.as_deref()?, message.goes == Goes::Now);
    if going(lock, &at) && !chat_work::between(lock, &at) {
        return Some(Before::Going);
    }
    let Some(version) = lock.asset(name).and_then(|held| held.by_id(&at)) else { return Some(Before::Over(None)) };
    let turn = version.turn.as_ref();
    // What a call of its app's returned is its person's to say first.
    if turn.is_some_and(|turn| turn.calls.iter().any(|call| !call.own)) && !version.is_failed() {
        return Some(Before::Going);
    }
    let over = version.is_failed() || version.stopped() || turn.is_none_or(|turn| !turn.ended.is_empty());
    Some(if over { Before::Over(Some(version.number)) } else { Before::Done(version.number) })
}

/// Whether a message is asked now that goes on from answer `answer`, whose work is between two steps.
pub(super) fn reads(project: &Project, answer: &str) -> Result<bool, Error> {
    let lock = project.folder.lock()?;
    if lock.walk.messages.is_empty() || !chat_work::between(&lock, answer) {
        return Ok(false);
    }
    for message in lock.walk.messages.iter().filter(|message| message.goes != Goes::Held) {
        let (Some(name), Some(after)) = (called(project, &message.of)?, &message.after) else { continue };
        if come_to(&lock, &name, after, message.goes == Goes::Now) == answer {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The name box `of` has now.
fn called(project: &Project, of: &str) -> Result<Option<String>, Error> {
    project.folder.reading_boxes(|written| written.boxes.iter().find(|held| unseen::id_of(held) == of).map(|held| held.name.clone()))
}

/// Goes on with every message `project` has in line, each in a task of its own: one going already looks again before it ends.
pub(super) fn go_on(api: &Arc<Api>, project: &Arc<Project>) {
    let Ok(walk) = project.folder.walk_now() else { return };
    for message in walk.walk.messages.into_iter().filter(|message| message.goes != Goes::Held) {
        // Not the answer's own key, or its calls and its summary would take this for theirs, and not begin.
        if let Some(working) = Working::new(project, &format!("in line {}", message.key)) {
            project.spawn(drive(api.clone(), project.clone(), message.key, working));
        }
    }
}

async fn drive(api: Arc<Api>, project: Arc<Project>, key: String, mut working: Working) {
    let walk = Walk::new(&api, &project);
    loop {
        match step(&api, &project, &key).await {
            Ok(()) => {}
            // Worked out on what has changed since: again, on what there is now.
            Err(error) if matches!(error.code.as_str(), RACED | PLAN_CHANGED | GONE) => continue,
            Err(error) if walk.held_up(&error) => {
                walk.until_free().await;
                continue;
            }
            Err(error) => warn!("a message in line: {}", error.code),
        }
        walk.taken();
        if working.over() {
            // Held or taken back, it's nothing that the work before it waits for.
            let waits = project.folder.walk_now().is_ok_and(|walk| walk.walk.messages.iter().any(|message| message.key == key && message.goes != Goes::Held));
            if !waits {
                chat_work::go_on(&api, &project);
            }
            return;
        }
    }
}

/// Message `key` asked, if its turn has come.
async fn step(api: &Arc<Api>, project: &Arc<Project>, key: &str) -> Result<(), Error> {
    // A locked project keeps it for when it's opened again.
    if vault::closes(project).await {
        return Ok(());
    }
    let lock = project.folder.lock()?;
    let Some(message) = lock.walk.messages.iter().find(|message| message.key == key && message.goes != Goes::Held).cloned() else { return Ok(()) };
    let Some(name) = called(project, &message.of)? else { return holds(project, &message, None) };
    let turn = before(&lock, &name, &message);
    match turn {
        Some(Before::Going) => return Ok(()),
        Some(Before::Over(_)) if message.goes == Goes::Next => return holds(project, &message, None),
        Some(Before::Over(None)) => return holds(project, &message, Some(chat::deleted(&name))),
        _ => {}
    }
    drop(lock);
    match asks(api, project, &message, &name, turn).await {
        Err(error) if !matches!(error.code.as_str(), RACED | PLAN_CHANGED | GONE | "file_held" | "project_io") => {
            // Not its fault: the project was locked under it.
            if vault::closes(project).await { Ok(()) } else { holds(project, &message, Some(error)) }
        }
        asked => asked,
    }
}

const GONE: &str = "chat_message_gone";

fn gone() -> Error {
    Error::new(Kind::Conflict, GONE, "That message was sent or taken back already.")
}

async fn asks(api: &Arc<Api>, project: &Arc<Project>, message: &Message, name: &str, turn: Option<Before>) -> Result<(), Error> {
    let after = match turn {
        Some(Before::Over(after)) => after,
        Some(Before::Done(after)) => Some(after),
        Some(Before::Going) | None => None,
    };
    let mut asked = runs(vec![name.to_owned()], 1, message.target.on.clone());
    asked.hub.clone_from(&message.target.hub);
    asked.question = Some(message.text.clone());
    asked.pasted.clone_from(&message.pasted);
    asked.returned.clone_from(&message.returned);
    asked.takes = vec![message.key.clone()];
    asked.pickup = after.map(|after| Pickup { take: format!("<{name}.{after}>"), out_frame: 0 });
    let with = |_: &Ask| {
        // Another was asked there since.
        if before(&project.folder.lock()?, name, message) != turn {
            return Err(Error::new(Kind::Conflict, RACED, "The chat has gone on since. Try again."));
        }
        let mut there = false;
        project.folder.update_walk(|walk| {
            walk.walk.messages.retain(|held| {
                there |= held == message;
                held != message
            });
        })?;
        if there { Ok(()) } else { Err(gone()) }
    };
    let how = Terms { with: Some(&with), at: message.at.as_ref(), ..Terms::default() };
    let plan = planned(api, &project.id, asked, &how).await.map_err(|Refusal(why)| why)?;
    let asked = begin(api, plan, &how).map_err(|Refusal(why)| why)?;
    // Nobody waits for this answer, so its render says what it warns of.
    for said in asked.said.into_iter().filter(|said| said.level == NoteLevel::Warning) {
        keep_job(&project.folder, project.jobs.told(Told::Warning { message: said.message, name: Some(name.to_owned()) }));
    }
    Ok(())
}

/// `message` isn't asked by itself any more, unless it was changed since.
fn holds(project: &Project, message: &Message, failure: Option<Error>) -> Result<(), Error> {
    project.folder.update_walk(|walk| walk.walk.messages.iter_mut().filter(|held| *held == message).for_each(|held| held.holds(failure.clone())))?;
    crate::events::project_settled(&project.folder.dir);
    Ok(())
}

/// What `wanted` names, by its box and take, was stopped by a person: a message whose own take is in `takes` is taken back, and one that
/// waited for what was stopped waits for their word. `lock`: from before that stopped.
pub(super) fn stopped(project: &Project, lock: &Lock, takes: &[String], wanted: &dyn Fn(&str, &str) -> bool) -> Result<(), Error> {
    if lock.walk.messages.is_empty() {
        return Ok(());
    }
    fn first<'a>(lock: &'a Lock, message: &'a Message) -> &'a Message {
        let mut at = message;
        while let Some(held) = at.after.as_ref().and_then(|after| lock.walk.messages.iter().find(|held| held.key == *after)) {
            at = held;
        }
        at
    }
    let mut over = BTreeSet::new();
    for message in &lock.walk.messages {
        let name = called(project, &message.of)?.unwrap_or_default();
        let first = first(lock, message);
        let at = first.after.as_ref().map(|after| come_to(lock, &name, after, first.goes == Goes::Now)).unwrap_or_default();
        if !takes.contains(&message.key) && wanted(&name, &at) {
            over.insert(message.key.clone());
        }
    }
    project.folder.update_walk(|walk| {
        let back: Vec<Message> = walk.walk.messages.extract_if(.., |message| takes.contains(&message.key)).collect();
        for message in &mut walk.walk.messages {
            while let Some(gone) = message.after.as_ref().and_then(|after| back.iter().find(|gone| gone.key == *after)) {
                message.after.clone_from(&gone.after);
            }
        }
        hold(&mut walk.walk.messages, |message| over.contains(&message.key));
    })
}

/// `project` is being locked, before its runs end: what its person wrote stays, and nothing of it is asked by itself once it's open again. A
/// question whose answer has no word yet, sent or not, is such a message too from here. Tried again, it keeps none twice.
pub(super) fn locked(api: &Api, project: &Project) -> Result<(), Error> {
    let store = api.calcifer.project_store(&project.id).ok();
    // One that ended keeps its question with what it said, or why it failed.
    let answered = |run: u64| {
        let run = store.as_ref().and_then(|store| store.run_by_number(run).ok()?);
        run.is_some_and(|run| run.settled_at_ms.is_some() || api.calcifer.live_text(&run.id).iter().any(|event| matches!(event, Event::OutputTextDelta { .. })))
    };
    project.folder.act_beside(|| {
        let walk = project.folder.walk_now()?;
        let mut asked: Vec<(&str, &str, Question, Option<String>, &Target)> = vec![];
        for (key, pending) in walk.pending.iter().filter(|(_, pending)| !pending.stopped && !answered(pending.run)) {
            let (Some(turn), Some(question)) = (&pending.version.turn, chat::asked(&pending.version)) else { continue };
            asked.push((pending.job_of(key), &pending.asset, question, turn.after.clone(), &pending.target));
        }
        for ask in &walk.walk.asks {
            let Some(doc) = project.read_for(ask) else { continue };
            for take in &ask.takes {
                let (Some(next), Some(i)) = (&take.chat, doc.find(&take.asset)) else { continue };
                let text = doc.authoring_fields(i).get(&next.field).and_then(Value::as_str).unwrap_or_default().to_owned();
                let question = Question { text, cut: false, files: vec![], pasted: next.pasted.clone(), returned: next.returned.clone(), at: next.at.clone() };
                asked.push((&take.key, &take.asset, question, next.after.clone(), &take.target));
            }
        }
        let mut kept: Vec<(&str, Message)> = vec![];
        for (take, name, Question { text, pasted, returned, at, .. }, after, target) in asked.into_iter().filter(|(_, _, question, ..)| !question.text.trim().is_empty() || !question.returned.is_empty()) {
            let Some(of) = project.folder.reading_boxes(|written| written.get(name).map(unseen::id_of))? else { continue };
            if walk.walk.messages.iter().any(|message| message.of == of && message.after == after && message.text == text) {
                continue;
            }
            // Where it was going isn't what its person named.
            let named = target.on.iter().filter(|on| !target.any && !matches!(on, On::New(_)));
            let on = named.cloned().collect::<Vec<_>>();
            let target = Target { any: on.is_empty(), on, hub: target.hub.clone() };
            kept.push((take, Message { key: new_key(), of, text, pasted, after, returned, target, at, goes: Goes::Held, failure: None }));
        }
        project.folder.update_walk(|walk| {
            for message in &mut walk.walk.messages {
                if let Some((_, first)) = message.after.as_ref().and_then(|after| kept.iter().find(|(was, _)| was == after)) {
                    message.after = Some(first.key.clone());
                }
            }
            walk.walk.messages.splice(..0, kept.into_iter().map(|(_, message)| message));
            hold(&mut walk.walk.messages, |_| true);
        })
    })
}

/// Whether question `turn` of box `name` is in line, as `locked` kept it.
pub(super) fn is_kept(project: &Project, name: &str, turn: &chat::Turn) -> Result<bool, Error> {
    let of = project.folder.reading_boxes(|written| written.get(name).map(unseen::id_of))?;
    let walk = project.folder.walk_now()?;
    Ok(walk.walk.messages.iter().any(|message| message.goes == Goes::Held && Some(&message.of) == of.as_ref() && message.after == turn.after && turn.prompt.as_str() == Some(&message.text)))
}

/// `messages` in a copy of their project, or in one another Calcifer had: they stay, for a person to send.
pub(super) fn elsewhere(mut messages: Vec<Message>) -> Vec<Message> {
    hold(&mut messages, |_| true);
    messages
}

fn answers(project: &Project, of: &str) -> Result<Vec<MessageNow>, Error> {
    Ok(messages_now(&project.folder.walk_now()?).remove(of).unwrap_or_default())
}

/// Where a message goes. It rents nothing: what it goes on from has its machine.
pub(super) fn target(api: &Api, on: Vec<On>) -> Result<Target, Error> {
    api::calcifer::machine_set(&on)?;
    if on.iter().any(|on| matches!(on, On::New(_))) {
        return Err(Error::new(Kind::Usage, "message_rents", "A message in line goes to a machine that's there. Rent one first."));
    }
    Ok(Target { any: on.is_empty(), on, hub: api.machines.hubs.hub.to_string() })
}

fn empty(text: &str, returned: &[Returned]) -> Result<(), Error> {
    if text.trim().is_empty() && returned.is_empty() {
        return Err(Error::new(Kind::Validation, "chat_empty", "Write a message first."));
    }
    Ok(())
}

/// The id of chat `name`'s box.
fn box_of(project: &Project, name: &str) -> Result<String, Error> {
    project.folder.reading_boxes(|written| written.get(name).map(unseen::id_of))?
        .ok_or_else(|| Error::new(Kind::NotFound, "asset_unknown", format!("There's no box called {name} in this project.")))
}

/// `POST /v1/projects/{id}/assets/{name}/messages`.
pub(super) async fn add(State(api): State<Arc<Api>>, Path((id, name)): Path<(String, String)>, body: Result<Bytes, BytesRejection>) -> Result<(StatusCode, Json<Vec<MessageNow>>), Refusal> {
    let said: MessageSay = parse(&body?)?;
    let target = target(&api, said.on).map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    let message = Message { key: said.take, of: box_of(&project, &name).map_err(Refusal)?, text: said.text, pasted: said.pasted, after: said.after, returned: said.returned, target, at: None, goes: Goes::Next, failure: None };
    let now = put(&api, &project, message, |_, _| {}).map_err(Refusal)?;
    Ok((StatusCode::ACCEPTED, Json(now)))
}

/// `message` put in line, `placed` in the transaction that writes it, and all that are in line then.
pub(super) fn put(api: &Arc<Api>, project: &Arc<Project>, mut message: Message, placed: impl FnOnce(&Lock, &mut Message)) -> Result<Vec<MessageNow>, Error> {
    empty(&message.text, &message.returned)?;
    if !super::is_key(&message.key) {
        return Err(Error::new(Kind::Usage, "take_id", format!("{} isn't a take id. A take id is `project-` followed by 32 hex digits.", message.key)));
    }
    let now = project.folder.act(|| {
        // Sent again, or taken back before it came.
        let there = project.canceled_ids.lock().expect("canceled lock").has(&message.key, 0) || {
            let lock = project.folder.lock()?;
            takes_held(&lock).contains(message.key.as_str()) || lock.walk.messages.iter().any(|held| held.key == message.key)
        };
        if !there {
            placed(&project.folder.lock()?, &mut message);
            let line = project.folder.walk_now()?.walk.messages;
            // Another page put one there first: it goes after that one.
            while let Some(first) = line.iter().find(|held| held.of == message.of && held.goes != Goes::Held && held.after.is_some() && held.after == message.after) {
                message.after = Some(first.key.clone());
            }
            follows(&line, &message.key, message.after.as_ref())?;
            project.folder.update_walk(|walk| walk.walk.messages.push(message.clone()))?;
        }
        let now = answers(project, &message.of)?;
        keyed::answering(StatusCode::ACCEPTED, &now);
        Ok(now)
    })?;
    crate::events::project_settled(&project.folder.dir);
    go_on(api, project);
    Ok(now)
}

/// `GET /v1/projects/{id}/assets/{name}/messages/{take}`: all of it.
pub(super) async fn read(State(api): State<Arc<Api>>, Path((id, _, take)): Path<(String, String, String)>) -> Result<Response, Refusal> {
    let project = api.projects.get(&api, &id)?;
    vault::project_reply(&api, Some(&id), async {
        let walk = project.folder.walk_now().map_err(Refusal)?;
        let message = walk.walk.messages.iter().find(|message| message.key == take).ok_or_else(|| Refusal(gone()))?;
        Ok(Json(message.now(true)))
    }).await
}

/// `PATCH /v1/projects/{id}/assets/{name}/messages/{take}`.
pub(super) async fn change(State(api): State<Arc<Api>>, Path((id, _, take)): Path<(String, String, String)>, body: Result<Bytes, BytesRejection>) -> Result<Json<Vec<MessageNow>>, Refusal> {
    let MessageChange { text, pasted, send } = parse(&body?)?;
    let send = send.map(|send| Ok::<_, Error>((send.after, target(&api, send.on)?))).transpose().map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    let now = project.folder.act(|| {
        let mut of = None;
        // The assistant's one conversation goes on from its end, wherever a page thinks that is.
        let mut send = send.clone();
        if let Some((after, _)) = &mut send
            && project.folder.walk_now()?.walk.messages.iter().any(|message| message.key == take && message.of == super::assistant::ID)
        {
            let lock = project.folder.lock()?;
            let waiting = waiting_for(&lock.walk.messages, &take);
            *after = called(&project, super::assistant::ID)?.and_then(|name| super::assistant::end(&lock, &name, &waiting));
        }
        if let Some((after, _)) = &send {
            follows(&project.folder.walk_now()?.walk.messages, &take, after.as_ref())?;
        }
        project.folder.update_walk(|walk| {
            // Sent, it goes after what's in line by now, and what waits for it with it.
            if send.is_some() {
                let line = waiting_for(&walk.walk.messages, &take);
                walk.walk.messages.sort_by_key(|message| line.contains(&message.key));
            }
            let Some(message) = walk.walk.messages.iter_mut().find(|message| message.key == take) else { return };
            if let Some(text) = text.filter(|text| empty(text, &message.returned).is_ok()) {
                (message.text, message.pasted, message.failure) = (text, pasted, None);
            }
            if let Some((after, target)) = send {
                (message.after, message.target, message.goes, message.failure) = (after, target, Goes::Now, None);
            }
            of = Some(message.of.clone());
        })?;
        let now = answers(&project, &of.ok_or_else(gone)?)?;
        keyed::answering(StatusCode::OK, &now);
        Ok(now)
    }).map_err(Refusal)?;
    crate::events::project_settled(&project.folder.dir);
    go_on(&api, &project);
    Ok(Json(now))
}
