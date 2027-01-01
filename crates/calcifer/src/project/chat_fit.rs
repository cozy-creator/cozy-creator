//! A chat made to fit its model (cl-1543): the model that answered last sums up the older turns (`compaction`), as an ordinary run of the
//! project. That happens ahead of time, once an answer leaves little room: behind everything anyone asked for, and out of the way of what
//! waits for its machine or, until its first word, for that machine's. A question that fits the GPU isn't held up by it; one that doesn't waits for the summary under way, or for one of
//! its own.
//!
//! A summary under way ahead of time is in the walk's record (`Owed::sums`) from the write that lists its answer, and goes as it's kept
//! there (`Turn::ahead`) or as why there's none is (`Turn::unsummed`). Its run's key says all it was asked, so a restart finds that run.
use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

use api::{
    calcifer::{Event, MACHINE_LOST, On, Run, Status, project::SumNow},
    error::{Error, Kind},
    ids::RunId,
    machine::Priority,
};
use futures_util::FutureExt as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::{
    GONE, OnTheWay, Project, Walk, binder,
    chat::{self, Turn, View},
    chat_work::{Working, turn_of},
    folder::{Lock, Owed, Pending, Target, Version, WalkFile},
    format::{Doc, ENHANCED, REWRITER, Standing},
    functions,
    graph::name_key,
    host::{self, Package},
    inner, vault,
};
use crate::{
    api::Api,
    compaction::{self, Room, Scale, Talk},
};

/// The fields that say which model answers.
const MODELS: [&str; 2] = ["models", "lora"];

/// A summary being made ahead of time, of the conversation up to an answer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Sum {
    /// The chat's box.
    pub name: String,
    /// The machine that answered, which kept what it read.
    pub target: Target,
}

/// Why a conversation up to an answer has no summary, when it was `tokens` long: it isn't tried again until it's noticeably longer, or the
/// person asks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Unsummed {
    pub why: String,
    pub tokens: u64,
    /// They stopped it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,
}

impl Sum {
    /// What the answer `listed`, which `pending`'s run made, leaves to be summed up ahead of the next question.
    pub(super) fn due(lock: &Lock, pending: &Pending, listed: &Version, run: &Run) -> Option<Self> {
        let turn = listed.turn.as_ref().filter(|turn| turn.calls.is_empty())?;
        // A message in line asks for its own if it needs one, and would call this one off.
        if super::chat_line::next(lock, &listed.id) {
            return None;
        }
        let room = turn.room.filter(|room| room.tight())?;
        let line = lock.asset(&pending.asset).map_or_else(|| vec![(listed, turn)], |held| chat::line(held, listed).0);
        let fresh = chat::fresh(&line);
        if fresh.iter().any(|(version, turn)| turn.ahead.is_some() || lock.walk.sums.contains_key(&version.id)) || chat::unsummed(fresh, room).is_some() {
            return None;
        }
        let on = vec![On::Machine(run.machine.as_ref()?.to_string())];
        Some(Self { name: pending.asset.clone(), target: Target { on, any: false, hub: pending.target.hub.clone() } })
    }
}

/// Who asks for a summary: a chat's question on its way, or its answer ahead of the next one. With its box as its render has it.
pub(super) struct Asking<'a> {
    /// The question's take, or the answer's id.
    pub key: &'a str,
    pub name: &'a str,
    pub doc: &'a Doc,
    pub i: usize,
    pub stand: &'a [Standing],
    pub lock: &'a Lock,
    pub target: &'a Target,
    /// Whether it's still wanted.
    pub stands: &'a (dyn Fn(&Owed) -> bool + Send + Sync),
    pub how: How<'a>,
}

#[derive(Clone, Copy)]
pub(super) enum How<'a> {
    /// `waited`: someone waits for the answer. The question's place is among the runs sent with it, which don't wait for a summary.
    Question { waited: bool, member: &'a host::Member },
    Ahead,
}

/// One of a package's functions as a chat calls it.
pub(super) struct Model {
    pub package: Package,
    made: Map<String, Value>,
    pub prompt: String,
    pub input: Map<String, Value>,
    /// It's the question's own, so its machine was chosen for it.
    own: bool,
}

/// The summaries under way: the run of each by who asks for it, and the questions that wait for one made ahead of time, by its answer.
#[derive(Default)]
pub(super) struct Sums {
    runs: HashMap<String, (RunId, u64)>,
    waiting: HashMap<String, String>,
}

impl Sums {
    /// What take `key` waits for: no summary, or one, whose run has a number once it's sent.
    pub(super) fn of(&self, key: &str) -> Option<SumNow> {
        let run = |key: &str| self.runs.get(key).map(|(_, number)| *number);
        match self.waiting.get(key) {
            Some(answer) => Some(SumNow { answer: answer.clone(), run: run(answer) }),
            None => Some(SumNow { answer: String::new(), run: Some(run(key)?) }),
        }
    }

    /// Whether a question waits for the one made ahead at `answer`.
    fn awaited(&self, answer: &str) -> bool {
        self.waiting.values().any(|waits| waits == answer)
    }
}

/// `key`'s place in `Sums`, as long as it waits.
struct Place<'a>(&'a Project, &'a str);

impl<'a> Place<'a> {
    fn summing(project: &'a Project, key: &'a str, run: &Run) -> Self {
        project.sums.send_modify(|sums| drop(sums.runs.insert(key.to_owned(), (run.id.clone(), run.number))));
        crate::events::project_settled(&project.folder.dir);
        Self(project, key)
    }

    fn waiting(project: &'a Project, key: &'a str, answer: &str) -> Self {
        project.sums.send_modify(|sums| drop(sums.waiting.insert(key.to_owned(), answer.to_owned())));
        crate::events::project_settled(&project.folder.dir);
        Self(project, key)
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0.sums.send_modify(|sums| {
            sums.runs.remove(self.1);
            sums.waiting.remove(self.1);
        });
    }
}

/// The summaries being made ahead of time, by name key.
pub(super) fn sums_now(project: &Project, walk: &WalkFile) -> HashMap<String, Vec<SumNow>> {
    let sums = project.sums.borrow();
    let mut now: HashMap<String, Vec<SumNow>> = HashMap::new();
    for (answer, sum) in &walk.walk.sums {
        now.entry(name_key(&sum.name)).or_default().push(SumNow { answer: answer.clone(), run: sums.runs.get(answer).map(|(_, number)| *number) });
    }
    now
}

/// What a question stopped while its summary was being made answers: it sends nothing, and fails nothing.
pub(super) const STOPPED: &str = "question_stopped";

fn stopped() -> Error {
    Error::new(Kind::Conflict, STOPPED, "The question was stopped.")
}

/// A function's name without its release.
fn function(tool: &str) -> &str {
    tool.split('@').next().unwrap_or(tool)
}

/// It was stopped, or its machine went: that says nothing about the conversation.
fn passes(error: &Error) -> bool {
    error.code == STOPPED || GONE.contains(&error.code.as_str())
}

/// Project context scale and token usage for a conversation whose prior `view` ended with `last_room`
/// (or a model refusal `refused`), matching `Walk::fitted`. Returns `None` when the conversation still
/// fits within `room.target` for an answer of up to `most` tokens.
pub(super) fn fit_budget(
    base_input: &Map<String, Value>,
    view: &View,
    pending: &[Value],
    last_room: Option<Room>,
    refused: Option<Room>,
    most: Option<u64>,
) -> Option<(Scale, Room)> {
    let (said, returned) = view.messages.split_at(view.answered());
    let (scale, room) = match (refused, last_room) {
        (Some(room), _) => (
            Scale::new(base_input, view.messages.iter().chain(pending.iter()), room.tokens),
            room,
        ),
        (None, Some(room)) => {
            let scale = Scale::new(base_input, said, room.tokens);
            (
                scale,
                Room {
                    tokens: room.tokens + scale.part(returned) + scale.part(pending),
                    ..room
                },
            )
        }
        (None, None) => return None,
    };
    if refused.is_none() && room.answers(most) {
        return None;
    }
    Some((scale, room))
}

/// Compact a conversation's `view` using `compaction::compact`, returning `(Compacted, chat::Summed)`
/// so callers (canvas chats and node-scoped Director Chat) share the exact same summarization path.
#[allow(clippy::too_many_arguments)]
pub(super) async fn compact_view<'a>(
    base_input: &'a Map<String, Value>,
    prompt: Option<&'a str>,
    view: &View,
    earlier: Option<compaction::Summary>,
    asked: Option<Value>,
    scale: Scale,
    next: u64,
    (limit, reads): (u64, u64),
    run: &'a (dyn Fn(Map<String, Value>) -> futures_util::future::BoxFuture<'a, Result<Value, Error>> + Send + Sync),
) -> Result<Option<(compaction::Compacted, chat::Summed)>, Error> {
    let talk = Talk {
        input: base_input,
        prompt,
        max_tokens: true,
        messages: view.messages.clone(),
        earlier,
        asked,
        scale,
        next,
        limit,
        reads,
    };
    Ok(compaction::compact(talk, run)
        .await?
        .map(|compacted| {
            let summed = view.summed(compacted.clone());
            (compacted, summed)
        }))
}

impl Walk {
    /// What the model of `asking`'s question, `turn`, is sent before it: `view`, or its latest turns and a summary of the others, which
    /// `turn` then keeps, when all of it doesn't fit. `input` is its call of `package`'s function, whose question is its field `prompt`.
    /// `refused`: its model said it's too long, sent with that summary.
    pub(super) async fn fitted(&self, asking: &Asking<'_>, package: &Package, prompt: &str, input: &Map<String, Value>, refused: Option<(Room, Option<chat::Summed>)>, turn: &mut Turn, view: View) -> Result<View, Error> {
        let Asking { name, doc, i, .. } = *asking;
        let Some(after) = turn.after.clone() else { return Ok(view) };
        let made = &doc.assets[i].made;
        let tool = package.maker()?.map(|maker| maker.target()).unwrap_or_default();
        let question = json!({"role": "user", "text": input.get(prompt)});
        let most = input.get("max_tokens").and_then(Value::as_u64);
        let (refused, tried) = refused.map_or((None, None), |(room, tried)| (Some(room), tried));
        let view = match &tried {
            Some(tried) => chat::view(self.folder(), asking.lock, name, &after, &turn.returned, Some(tried))?,
            None => view,
        };
        let named = |error: Error| {
            let said = format!("{name}: {}", error.message);
            error.with_message(said)
        };
        let mut now: Option<Lock> = None;
        loop {
            let lock = now.as_ref().unwrap_or(asking.lock);
            let asking = Asking { lock, ..*asking };
            let held = lock.asset(name).ok_or_else(|| chat::deleted(name))?;
            let last = held.by_id(&after).ok_or_else(|| chat::deleted(name))?;
            let same = last.tool.as_deref().map(function) == Some(function(&tool)) && MODELS.iter().all(|field| last.fields.as_ref().and_then(|fields| fields.get(*field)) == made.get(*field));
            let left = last.turn.as_ref().and_then(|turn| turn.room);
            let (said, returned) = view.messages.split_at(view.answered());
            let (scale, room) = match (refused, left.filter(|_| same)) {
                (Some(room), _) => (Scale::new(input, view.messages.iter().chain([&question]), room.tokens), room),
                (None, Some(room)) => {
                    let scale = Scale::new(input, said, room.tokens);
                    (scale, Room { tokens: room.tokens + scale.part(returned) + scale.part([&question]), ..room })
                }
                // How much another model holds, it says itself.
                (None, None) => return Ok(view),
            };
            if refused.is_none() && room.answers(most) {
                return Ok(view);
            }
            let (line, _) = chat::line(held, last);
            let fresh = if tried.is_some() { &[][..] } else { chat::fresh(&line) };
            let ready = chat::ahead(fresh);
            let shorter = ready.as_ref().map(|ready| chat::view(self.folder(), lock, name, &after, &turn.returned, Some(ready))).transpose()?;
            let sent = shorter.as_ref().map_or(room, |view| Room { tokens: scale.whole(view.messages.iter().chain([&question])), ..room });
            // Too long whatever is summed up: its model reads it all the same if only the GPU has no room for it, and refuses it if not.
            let fits = scale.whole([&question]) < room.target;
            // Past its target but not past what fits its GPU, it goes at once and is summed up after the answer.
            let at_once = refused.is_none() && (!fits || Room { target: room.fits, ..sent }.answers(most));
            if at_once || (shorter.is_some() && sent.answers(most)) {
                turn.summed = ready;
                return Ok(shorter.unwrap_or(view));
            }
            if let Some((version, _)) = fresh.iter().find(|(version, _)| lock.walk.sums.contains_key(&version.id)) {
                self.waits(&asking, &version.id).await?;
                now = Some(self.folder().lock()?);
                continue;
            }
            // One that failed is only asked for again when nothing else helps and the person asks the same again.
            let failed = chat::unsummed(fresh, room).filter(|failed| !failed.stopped);
            if refused.is_none() && failed.is_some() {
                return Ok(view);
            }
            let too_long = || named(scale.too_long(room.fits, Some(&question), returned));
            if !fits {
                return Err(too_long());
            }
            let why = |why: &str| format!("{name}: this conversation is longer than its model can read, and Cozy couldn't sum up the older messages: {}. Answer again and it tries once more, or start a new conversation.", inner(why));
            let asked = doc.authoring_fields(i).get(prompt).cloned();
            let again = held.versions.iter().any(|version| version.is_failed() && version.turn.as_ref().is_some_and(|turn| turn.after.as_ref() == Some(&after) && Some(&turn.prompt) == asked.as_ref()));
            if let Some(failed) = failed.filter(|_| !again) {
                return Err(Error::new(Kind::Conflict, compaction::FAILED, why(&failed.why)));
            }
            let from = tried.as_ref().or(ready.as_ref());
            let base = shorter.as_ref().unwrap_or(&view);
            let compacted = async {
                let model = match same {
                    true => Model { package: package.clone(), made: made.clone(), prompt: prompt.to_owned(), input: input.clone(), own: true },
                    // It can't read all of it: the model that answered last could.
                    false => self.answered(&asking, last).await?,
                };
                let reads = if same { room.fits } else { left.map_or(compaction::UNKNOWN, |left| left.fits) };
                self.sums_up(&asking, &model, base, &line, from, scale, scale.part([&question]), (room.target, reads)).await
            };
            return match compacted.await {
                Ok(Some(summed)) => {
                    let view = chat::view(self.folder(), lock, name, &after, &turn.returned, Some(&summed))?;
                    if refused.is_some() && scale.whole(view.messages.iter().chain([&question])) >= room.fits {
                        return Err(too_long());
                    }
                    turn.summed = Some(summed);
                    Ok(view)
                }
                Ok(None) if refused.is_none() => Ok(view.clone()),
                Ok(None) => Err(too_long()),
                // Stopped, or its machine went: the question is placed again, and all of this with it. What fails as its project
                // locks isn't a summary that failed.
                Err(error) if passes(&error) || stops(&self.project).await => Err(error),
                Err(error) => {
                    if error.code != MACHINE_LOST {
                        let unsummed = Unsummed { why: inner(&error.message).to_owned(), tokens: room.tokens, stopped: false };
                        self.folder().update_lock(|lock| turn_of(lock, name, &after).into_iter().for_each(|turn| turn.unsummed = Some(unsummed.clone())))?;
                    }
                    match refused {
                        // It may fit all the same.
                        None => {
                            // Its message is in the project's record; no log says anything of a project.
                            tracing::warn!("a chat isn't summed up: {}", error.code);
                            Ok(view.clone())
                        }
                        Some(_) => Err(Error::new(Kind::Conflict, error.code.clone(), why(&error.message))),
                    }
                }
            };
        }
    }

    /// `view` of `line`, which goes on from `from`, summed up by `model` to fit `limit` with a question `next` tokens long. `reads`: how much
    /// that model holds.
    #[allow(clippy::too_many_arguments)]
    async fn sums_up(&self, asking: &Asking<'_>, model: &Model, view: &View, line: &[(&Version, &Turn)], from: Option<&chat::Summed>, scale: Scale, next: u64, (limit, reads): (u64, u64)) -> Result<Option<chat::Summed>, Error> {
        if let How::Question { member, .. } = asking.how {
            member.leave();
        }
        // As `chat::view` has it: without what was deleted for good since.
        let seen = asking.lock.asset(asking.name).into_iter().flat_map(super::folder::Asset::seen);
        let gone = self.folder().gone(asking.lock, seen)?;
        let mut earlier = chat::sent(line, from).1.map(|summed| summed.summary.clone());
        earlier.iter_mut().for_each(|summary| summary.without(&gone));
        let mut asked = line.iter().find(|(_, turn)| turn.asks()).map(|(_, turn)| turn.prompt.clone());
        asked.iter_mut().for_each(|prompt| compaction::forget(prompt, &gone));
        let talk = Talk {
            input: &model.input,
            prompt: Some(&model.prompt),
            max_tokens: model.package.maker()?.is_some_and(|maker| maker.accepts.contains("max_tokens")),
            messages: view.messages.clone(),
            earlier,
            asked,
            scale,
            next,
            limit,
            reads,
        };
        let run = |input| self.summed(asking, model, input).boxed();
        Ok(compaction::compact(talk, &run).await?.map(|compacted| view.summed(compacted)))
    }

    /// The call of its model that gave chat `asking`'s answer `last`, without a question. Its box may have another model by now.
    pub(super) async fn answered(&self, asking: &Asking<'_>, last: &Version) -> Result<Model, Error> {
        let Asking { key, name, doc, i, stand, lock, target, .. } = *asking;
        let tool = last.tool.clone().unwrap_or_default();
        let gone = |why: &str| {
            let said = format!("{} answered last and is the one that could read all of it, but Cozy can't use it any more: {}", function(&tool), inner(why));
            Error::new(Kind::NotFound, compaction::FAILED, said)
        };
        let package = self.again(|| self.host.package(&target.hub, &tool, &self.folder().dir, &target.on, key, None)).await.map_err(|error| if passes(&error) { error } else { gone(&error.message) })?;
        let maker = package.maker().map_err(|error| gone(&error.message))?.ok_or_else(|| gone("it isn't there"))?;
        let callable = package.callable(&maker.function).ok_or_else(|| gone("it isn't there"))?;
        let prompt = chat::prompt_of(&callable.request).ok_or_else(|| gone("it reads no conversation"))?.to_owned();
        let mut fields = last.fields.clone().unwrap_or_default();
        let made = MODELS.iter().filter_map(|field| Some(((*field).to_owned(), fields.remove(*field)?))).collect();
        for other in [ENHANCED, REWRITER] {
            fields.remove(other);
        }
        // Its own question is said already.
        fields.insert(prompt.clone(), json!("Go on"));
        let (reserved, title) = (package.reserved(), package.title());
        let gone_files = BTreeSet::new();
        let call = binder::Call { name, tool: &tool, package: &package.name, title: &title, callable: &callable, fields: &fields, reserved: &reserved, doc, own: Some(i), lock, stand, gone: &gone_files, pickup: None, inline: &[], enhanced: None };
        let mut input = binder::bind(&call)?.payload;
        functions::offered(&mut input, &maker.accepts, true, doc.assets[i].id == super::assistant::ID, super::scene_plan::any(&doc.assets));
        Ok(Model { package, made, prompt, input, own: false })
    }

    /// `input` answered by `model`, in a run of its own: its result. The same asked again is the same run, for another take of a question or
    /// after a restart, unless that one came to nothing.
    pub(super) async fn summed(&self, asking: &Asking<'_>, model: &Model, input: Map<String, Value>) -> Result<Value, Error> {
        let Asking { key, name, target, stands, how, .. } = *asking;
        let maker = model.package.maker()?.ok_or_else(|| Error::new(Kind::NotFound, compaction::FAILED, "its model isn't there"))?;
        let digest = hex::encode(Sha256::digest(json!([maker.target(), model.made, input]).to_string()));
        // Not while its project locks: that ends its run, and another would keep it open.
        let wanted = || Ok::<_, Error>(!vault::hidden(&self.project.root) && stands(&self.folder().walk_now()?.walk));
        let mut n = 0;
        loop {
            let under = format!("compact-{}-{n}", &digest[..32]);
            let (run, on_the_way) = match self.host.sent(&under)? {
                Some(run) if matches!(run.status, Status::Failed | Status::Canceled) || (run.status == Status::Completed && !compaction::wrote(run.result.as_ref())) => {
                    n += 1;
                    continue;
                }
                Some(run) => (run, None),
                None => {
                    if !wanted()? {
                        return Err(stopped());
                    }
                    let priority = match how {
                        How::Question { waited: false, .. } => Priority::Normal,
                        How::Ahead if !self.project.sums.borrow().awaited(key) => Priority::Batch,
                        _ => Priority::Interactive,
                    };
                    let job = if model.own { key } else { &under };
                    let member = match how {
                        How::Question { member, .. } => Some(member),
                        _ => None,
                    };
                    let ready = self.ready(&under, job, input.clone(), &model.package, name, &model.made, target, priority, &[], member).await?;
                    let submit = self.of_project(ready.submit);
                    let on_the_way = OnTheWay::new(&self.on_the_way, key);
                    (self.again(|| self.host.submit_same(&under, submit.clone())).await?, Some(on_the_way))
                }
            };
            let _place = Place::summing(&self.project, key, &run);
            // In a stop's own turn to write: one from here on finds this run, and one before it is seen here.
            if !self.folder().act(wanted)? {
                self.project.unsummed(key, &self.host.api());
                return Err(stopped());
            }
            drop(on_the_way);
            // It's being stopped for another question, which its machine is still to hear of.
            if self.host.any(&run.id).is_some_and(|run| run.cancel_requested) {
                n += 1;
                continue;
            }
            let ended = match how {
                How::Question { .. } => self.host.ended(&run.id).await?,
                How::Ahead => match self.out_of_the_way(asking, &run).await? {
                    Some(ended) => ended,
                    None => continue,
                },
            };
            return match (ended.status, ended.reason) {
                (Status::Completed, _) => Ok(ended.result.unwrap_or_default()),
                _ if !wanted()? => Err(stopped()),
                (Status::Canceled, _) if matches!(how, How::Ahead) => Err(stopped()),
                (_, Some(reason)) => Err(Error::new(Kind::Unavailable, reason.code, reason.message)),
                (_, None) => Err(Error::new(Kind::Unavailable, compaction::FAILED, "the run that did was stopped")),
            };
        }
    }

    /// `run`, a summary made ahead of time, once it ended. None: it was called off, to be asked for again now, as a question waits for it that
    /// it would be queued behind others of, or as another run waited for its machine, or came before its first word, and that one ended.
    async fn out_of_the_way(&self, asking: &Asking<'_>, run: &Run) -> Result<Option<Run>, Error> {
        let (api, key) = (self.host.api(), asking.key);
        let awaited = || self.project.sums.borrow().awaited(key);
        let (mut heard, mut changed) = (api.calcifer.subscribe(), self.project.sums.subscribe());
        let behind = self.host.priority(&run.id) == Some(Priority::Batch);
        let ends = self.host.ended(&run.id);
        tokio::pin!(ends);
        let in_line = |id: &RunId| api.calcifer.in_line(id);
        let there = |id: &RunId| self.host.any(id).and_then(|run| run.machine);
        // It waits for its turn while this one runs there. What goes beside this one isn't in line, and one in line itself holds nothing up.
        let holds_up = |id: &RunId| in_line(id) && !in_line(&run.id) && there(id) == there(&run.id) && self.host.priority(id) != Some(Priority::Batch);
        // Someone waits for its words. While this one still reads its conversation, side by side, they'd wait for that too.
        let slows = |id: &RunId| there(id) == there(&run.id) && self.host.priority(id) == Some(Priority::Interactive);
        let mut writes = self.host.any(&run.id).is_some_and(|run| run.text.iter().any(|text| !text.text.is_empty()));
        let mut moved = true;
        let other = loop {
            // Its machine takes it at once, however long it's in line there.
            if moved && behind && awaited() && (in_line(&run.id) || self.host.numbered(run.number).is_some_and(|run| run.status == Status::Queued)) {
                break None;
            }
            moved = tokio::select! {
                ended = &mut ends => return ended.map(Some),
                _ = changed.changed() => true,
                event = heard.recv() => match event {
                    Ok((id, event)) if id == run.id => {
                        writes |= matches!(event, Event::OutputTextDelta { .. } | Event::ReasoningTextDelta { .. } | Event::CallWriting { .. });
                        matches!(event, Event::Queued { .. } | Event::Waiting { .. })
                    }
                    Ok((id, Event::Created { .. } | Event::Queued { .. } | Event::InProgress { .. })) if behind && !writes && !awaited() && slows(&id) => break Some(id),
                    Ok((id, Event::Waiting { .. })) if !awaited() && holds_up(&id) => break Some(id),
                    Ok(_) => false,
                    Err(_) => true,
                },
            };
        };
        api.calcifer.cancel(&run.id).map_err(|error| Error::new(Kind::Internal, "run_cancel", error.to_string()))?;
        let ended = ends.await?;
        if ended.status != Status::Canceled {
            return Ok(Some(ended));
        }
        if let Some(other) = other {
            let ends = self.host.any_ended(&other);
            tokio::pin!(ends);
            while !awaited() && self.folder().walk_now().is_ok_and(|walk| (asking.stands)(&walk.walk)) {
                tokio::select! {
                    () = &mut ends => break,
                    _ = changed.changed() => {}
                }
            }
        }
        Ok(None)
    }

    /// `asking`'s question waits for the summary under way at `answer`, till that ended one way or another.
    async fn waits(&self, asking: &Asking<'_>, answer: &str) -> Result<(), Error> {
        if let How::Question { member, .. } = asking.how {
            member.leave();
        }
        let mut changed = self.project.sums.subscribe();
        let _place = Place::waiting(&self.project, asking.key, answer);
        loop {
            changed.borrow_and_update();
            drop(vault::admit_work(&self.project).await?);
            let walk = self.folder().walk_now()?;
            if !(asking.stands)(&walk.walk) {
                return Err(stopped());
            }
            if !walk.walk.sums.contains_key(answer) {
                return Ok(());
            }
            go_on(&self.host.api(), &self.project);
            let _ = changed.changed().await;
        }
    }

    /// The conversation up to `answer` summed up, and what came of it kept there.
    async fn sums_ahead(&self, answer: &str) -> Result<(), Error> {
        drop(vault::admit_work(&self.project).await?);
        let lock = self.folder().lock()?;
        let Some(Sum { name, target }) = lock.walk.sums.get(answer).cloned() else { return Ok(()) };
        let doc = Doc::load(self.folder())?;
        let found = doc.find(&name).zip(lock.asset(&name).and_then(|held| Some((held, held.by_id(answer)?))));
        let Some((i, (held, last))) = found else { return self.keeps(answer, |_| {}) };
        let Some(room) = last.turn.as_ref().and_then(|turn| turn.room) else { return self.keeps(answer, |_| {}) };
        let (stand, (line, _)) = (doc.stand(&lock), chat::line(held, last));
        let stands = |owed: &Owed| owed.sums.contains_key(answer);
        let asking = Asking { key: answer, name: &name, doc: &doc, i, stand: &stand, lock: &lock, target: &target, stands: &stands, how: How::Ahead };
        let came = async {
            let model = self.answered(&asking, last).await?;
            let view = chat::view(self.folder(), &lock, &name, answer, &[], None)?;
            let scale = Scale::new(&model.input, &view.messages, room.tokens);
            self.sums_up(&asking, &model, &view, &line, None, scale, 0, (room.target, room.fits)).await
        };
        match came.await {
            Ok(summed) => self.keeps(answer, |turn| turn.ahead = summed),
            Err(_) if !stands(&self.folder().walk_now()?.walk) => Ok(()),
            // What a closed or moved project stops goes on where it's opened next.
            Err(error) if stops(&self.project).await => Err(error),
            Err(error) if error.code == STOPPED => self.keeps(answer, |turn| turn.unsummed = Some(Unsummed::stopped(room))),
            Err(error) if passes(&error) || error.code == MACHINE_LOST => self.keeps(answer, |_| {}),
            Err(error) if self.held_up(&error) => Err(error),
            Err(error) => {
                let why = inner(&error.message).to_owned();
                self.keeps(answer, |turn| turn.unsummed = Some(Unsummed { why, tokens: room.tokens, stopped: false }))
            }
        }
    }

    /// The summary owed at `answer` is owed no more, and `keep` says there what came of it.
    fn keeps(&self, answer: &str, keep: impl FnOnce(&mut Turn)) -> Result<(), Error> {
        self.folder().update_lock(|lock| {
            if let Some(sum) = lock.walk.sums.remove(answer)
                && let Some(turn) = turn_of(lock, &sum.name, answer)
            {
                keep(turn);
            }
        })
    }
}

impl Unsummed {
    fn stopped(room: Room) -> Self {
        Self { why: "you stopped it".into(), tokens: room.tokens, stopped: true }
    }
}

/// Whether nothing goes on for `project` here: it's locking or closing, or its folder was moved.
async fn stops(project: &Arc<Project>) -> bool {
    !project.in_place() || vault::closes(project).await
}

/// Goes on with every summary `project` owes ahead of time, each in a task of its own.
pub(super) fn go_on(api: &Arc<Api>, project: &Arc<Project>) {
    let Ok(walk) = project.folder.walk_now() else { return };
    for answer in walk.walk.sums.into_keys() {
        // An answer that's summed up calls nothing, so its id is free among those at work.
        let Some(working) = Working::new(project, &answer) else { continue };
        let (api, project) = (api.clone(), project.clone());
        project.clone().spawn(async move {
            let walk = Walk::new(&api, &project);
            while let Err(error) = walk.sums_ahead(&answer).await {
                if stops(&project).await {
                    break;
                }
                if walk.held_up(&error) {
                    walk.until_free().await;
                    continue;
                }
                tracing::warn!("a chat's summary: {}", error.code);
                let _ = walk.keeps(&answer, |_| {});
                break;
            }
            walk.taken();
            drop(working);
            project.sums.send_modify(|_| {});
            crate::events::project_settled(&project.folder.dir);
        });
    }
}

/// What `wanted` names, by its box and answer, was stopped by a person: no summary of it is made ahead of time any more. A lock stops
/// everything, but its project still owes those summaries: they're asked for again once it's open.
pub(super) fn halted(api: &Api, project: &Project, wanted: &dyn Fn(&str, &str) -> bool) -> Result<(), Error> {
    if vault::hidden(&project.root) {
        return Ok(());
    }
    let sums = project.folder.walk_now()?.walk.sums;
    let stops: Vec<String> = sums.into_iter().filter(|(answer, sum)| wanted(&sum.name, answer)).map(|(answer, _)| answer).collect();
    if stops.is_empty() {
        return Ok(());
    }
    project.folder.update_lock(|lock| {
        for answer in &stops {
            let Some(sum) = lock.walk.sums.remove(answer) else { continue };
            if let Some(turn) = turn_of(lock, &sum.name, answer) {
                turn.unsummed = turn.room.map(Unsummed::stopped);
            }
        }
    })?;
    stops.iter().for_each(|answer| project.unsummed(answer, api));
    Ok(())
}

impl Project {
    /// `key` waits for no summary any more: its run stops, unless something else waits for the same.
    pub(super) fn unsummed(&self, key: &str, api: &Api) {
        let mut stops = None;
        self.sums.send_modify(|sums| {
            sums.waiting.remove(key);
            stops = sums.runs.remove(key).map(|(run, _)| run).filter(|run| !sums.runs.values().any(|(other, _)| other == run));
        });
        if let Some(run) = stops
            && let Err(error) = api.calcifer.cancel(&run)
        {
            tracing::warn!(%run, "canceling a summary nothing waits for: {error}");
        }
    }
}
