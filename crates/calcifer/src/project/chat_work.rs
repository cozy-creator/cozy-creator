//! What a chat's answer calls for, done (cl-1486): Calcifer does the calls of Cozy's own functions (`functions`), one after another, and
//! asks its model on with what they did, until an answer calls none. One whose row says a person agrees first waits for them. A call of any
//! other function waits for whoever offered it to say what it returned. No page need be open.
//!
//! What's owed is in the walk's record (`Owed::works`), put there as the answer lands; what a call did is on its answer (`Did`), written
//! with what it changed; and the answer's row goes as its model is asked on, in the write that asks. So a restart finds each call done
//! or not, never half, and goes on from there.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};

use api::{
    calcifer::{
        On, Run,
        project::{Called, DirectorGrant, Pickup, Runs, WorkAsks, WorkNow, WorkSay},
        tool::FieldType,
    },
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::warn;

use super::{
    Terms, Project, Walk,
    apply::RACED,
    begin,
    chat::{self, Did, Looked, Turn},
    chat_asked::Asked,
    director::{self, DirectorBudget},
    folder::{Ask, Folder, Lock, Pending, Target, WalkFile},
    format::canonical,
    functions::{self, At, By, Came, Goes, Kept, Known, Started, Wants},
    graph::name_key,
    history, planned, vault,
    written::Written,
};
use crate::{
    api::{Api, Refusal, parse},
    toolbox,
};

/// The most calls one question may take before a person says to go on.
const MOST: usize = 50;
/// An answer whose calls are being done.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Work {
    /// The chat's box.
    pub name: String,
    /// Where its next answer is made: where this one was.
    pub target: Target,
    /// The call it waits at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waits: Option<Waits>,
    /// Of the calls that take something of a person's, by id, whether they asked for that.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub asked: BTreeMap<String, Asked>,
    /// Server-enforced budget for an opt-in autonomous video director loop (`cl-1848`).
    /// Persisted in `Owed::works` so restarts never reset retry/spend counters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub director: Option<DirectorBudget>,
}

/// A call that waits, and for what.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Waits {
    pub call: String,
    #[serde(rename = "for")]
    pub what: Waited,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Waited {
    /// A person's yes to what it wants, and what it's given for that, its boxes under the names they have now.
    Yes { wants: Wants, given: Value },
    /// The end of what it started.
    End(Started),
}

impl Work {
    /// What the answer `pending` lands with calls for, made by `run`.
    pub(super) fn of(pending: &Pending, run: &Run) -> Self {
        let mut target = pending.target.clone();
        if target.any {
            target.on.clear();
        } else if target.on.iter().any(|on| matches!(on, On::New(_))) {
            // The machine rented for it: going on rents no other.
            target.on = run.machine.iter().map(|machine| On::Machine(machine.to_string())).collect();
        }
        Self {
            name: pending.asset.clone(),
            target,
            waits: None,
            asked: BTreeMap::new(),
            director: pending.version.turn.as_ref().and_then(|t| t.director.clone()),
        }
    }

    pub(super) fn renamed(&mut self, from: &str, to: &str) {
        let renamed = |name: &mut String| if name_key(name) == name_key(from) { to.clone_into(name) };
        renamed(&mut self.name);
        match self.waits.as_mut().map(|waits| &mut waits.what) {
            Some(Waited::End(started)) => started.jobs.iter_mut().for_each(|(_, name)| renamed(name)),
            // Asked again by what it would do now, once they say yes.
            Some(Waited::Yes { wants, given }) => {
                functions::renamed(given, from, to);
                wants.of.values_mut().for_each(renamed);
                wants.takes = std::mem::take(&mut wants.takes).into_iter().map(|(mut name, n)| { renamed(&mut name); (name, n) }).collect();
            }
            None => {}
        }
    }

    fn now(&self, answer: &str) -> WorkNow {
        let asks = self.waits.as_ref().and_then(|waits| match &waits.what {
            Waited::Yes { wants: Wants { what, takes, director_eligible, .. }, .. } => Some(WorkAsks {
                call: waits.call.clone(),
                what: what.clone(),
                takes: takes.clone(),
                director_eligible: *director_eligible,
            }),
            Waited::End(_) => None,
        });
        WorkNow {
            answer: answer.to_owned(),
            renders: self.waits.is_some() && asks.is_none(),
            asks,
            director: self.director.as_ref().map(DirectorBudget::to_progress),
        }
    }
}

/// What each chat is doing now, by name key.
pub(super) fn works_now(walk: &WalkFile) -> HashMap<String, Vec<WorkNow>> {
    let mut now: HashMap<String, Vec<WorkNow>> = HashMap::new();
    walk.walk.works.iter().for_each(|(answer, work)| now.entry(name_key(&work.name)).or_default().push(work.now(answer)));
    now
}

/// Goes on with every answer `project` owes calls of, each in a task of its own: one going already looks again before it ends.
pub(super) fn go_on(api: &Arc<Api>, project: &Arc<Project>) {
    let Ok(walk) = project.folder.walk_now() else { return };
    for answer in walk.walk.works.into_keys() {
        if let Some(working) = Working::new(project, &answer) {
            project.spawn(drive(api.clone(), working));
        }
    }
}

/// An answer being gone on with, by one task at a time.
pub(super) struct Working {
    project: Arc<Project>,
    answer: String,
    over: bool,
}

impl Working {
    /// None: `answer` has one already, which looks again before it ends.
    pub(super) fn new(project: &Arc<Project>, answer: &str) -> Option<Self> {
        let mut working = project.working.lock().expect("working lock");
        if let Some(again) = working.get_mut(answer) {
            *again = true;
            return None;
        }
        working.insert(answer.to_owned(), false);
        Some(Self { project: project.clone(), answer: answer.to_owned(), over: false })
    }

    /// Whether it's done here, with nothing said since that it should look at.
    pub(super) fn over(&mut self) -> bool {
        let mut working = self.project.working.lock().expect("working lock");
        if let Some(again) = working.get_mut(&self.answer).filter(|again| **again) {
            *again = false;
            return false;
        }
        working.remove(&self.answer);
        self.over = true;
        true
    }
}

impl Drop for Working {
    fn drop(&mut self) {
        if !self.over {
            self.project.working.lock().expect("working lock").remove(&self.answer);
        }
    }
}

async fn drive(api: Arc<Api>, mut working: Working) {
    let project = working.project.clone();
    let walk = Walk::new(&api, &project);
    loop {
        match step(&api, &project, &working.answer).await {
            Ok(true) => {
                crate::events::project_settled(&project.folder.dir);
                walk.taken();
                continue;
            }
            Ok(false) => {}
            // Worked out on what has changed since: again, on what there is now.
            Err(error) if error.code == RACED => continue,
            Err(error) if walk.held_up(&error) => {
                walk.until_free().await;
                continue;
            }
            Err(error) => warn!("a chat's work on its project: {}", error.code),
        }
        if working.over() {
            // What waits in line for it looks whether it's done.
            super::chat_line::go_on(&api, &project);
            return;
        }
    }
}

/// Whether `error` says nothing of the call it ended: it's tried again.
fn passes(error: &Error) -> bool {
    matches!(error.code.as_str(), RACED | "file_held" | "project_io")
}

/// An answer's work as its project has it.
struct Now {
    work: Work,
    /// The answer's number, and its turn.
    number: u32,
    turn: Turn,
    /// Each call done since a person last spoke: its name, what it was given and what it said.
    done: Vec<(String, Value, String)>,
    /// Neither this answer nor the one before did anything new.
    stuck: bool,
}

fn given(call: &Called) -> Value {
    serde_json::from_str(&call.arguments).map_or_else(|_| Value::String(call.arguments.clone()), |given| canonical(&given))
}

/// None: it's owed no more.
fn now(project: &Project, answer: &str) -> Result<Option<Now>, Error> {
    let lock = project.folder.lock()?;
    let Some(work) = lock.walk.works.get(answer).cloned() else { return Ok(None) };
    let found = lock.asset(&work.name).and_then(|held| Some((held, held.by_id(answer)?)));
    let Some((held, version, turn)) = found.and_then(|(held, version)| Some((held, version, version.turn.as_ref()?))) else {
        // Its answer was deleted, and its work with it.
        halted(&project.folder, answer, "", "")?;
        return Ok(None);
    };
    let (mut line, _) = chat::line(held, version);
    let spoke = line.iter().position(|(_, turn)| turn.asks() || turn.again).map_or(line.len(), |at| at + 1);
    line.truncate(spoke);
    let idle = |turn: &Turn| turn.own().next().is_some() && turn.own().all(|call| turn.did.get(&call.id).is_some_and(|did| did.again));
    let done = line.iter().flat_map(|(_, turn)| turn.own().filter_map(|call| Some((call.name.clone(), given(call), turn.did.get(&call.id)?.output.clone())))).collect();
    Ok(Some(Now {
        number: version.number,
        done,
        stuck: line.len() > 1 && line[..2].iter().all(|(_, turn)| idle(turn)),
        turn: turn.clone(),
        work,
    }))
}

/// The turn of answer `answer` of box `name`, to say what its calls did.
pub(super) fn turn_of<'a>(lock: &'a mut Lock, name: &str, answer: &str) -> Option<&'a mut Turn> {
    lock.assets.get_mut(&name_key(name))?.versions.iter_mut().find(|version| version.id == answer)?.turn.as_mut()
}

/// One step of answer `answer`'s work. False: nothing more goes on from here till someone says so, or something lands.
pub(super) async fn step(api: &Arc<Api>, project: &Arc<Project>, answer: &str) -> Result<bool, Error> {
    // One locked keeps what it owes for when it's opened again.
    if vault::closes(project).await {
        return Ok(false);
    }
    let was = project.folder.node_snapshot()?.written;
    let Some(now) = now(project, answer)? else { return Ok(false) };
    let undone = now.turn.undone();
    if let Some(Waits { call, what }) = &now.work.waits {
        let Waited::End(started) = what else { return Ok(false) };
        let Some(did) = functions::over(project, started)? else { return Ok(false) };
        let metered_usd = started
            .director_shot
            .as_ref()
            .and_then(|info| director::meter_render_shot_usd_micros(api, project, info));
        project.folder.act(|| {
            functions::forgets(&project.folder, started)?;
            keep(project, answer, call, did)?;
            if let (Some(info), Some(actual)) = (&started.director_shot, metered_usd) {
                project.folder.update_walk(|walk| {
                    if let Some(work) = walk.walk.works.get_mut(answer)
                        && let Some(budget) = &mut work.director
                    {
                        budget.reconcile_spend(info.estimated_usd_micros, actual);
                    }
                })?;
            }
            Ok::<_, Error>(())
        })?;
        // Re-read fresh `work.director` AFTER `folder.act(...)` so any concurrent `WorkSay::Pause`
        // or cancel arriving while waiting on `Waited::End` is never missed (`cl-1848` §2.2).
        let fresh_director = project
            .folder
            .walk_now()?
            .walk
            .works
            .get(answer)
            .and_then(|w| w.director.clone());
        if let Some(budget) = fresh_director {
            if budget.canceled {
                return ended(project, answer, STOPPED.0, STOPPED.1);
            }
            if budget.pause_after_current {
                return ended(
                    project,
                    answer,
                    "the person paused the director loop after this shot",
                    "Paused after completing the shot.",
                );
            }
        }
        return Ok(true);
    }
    let call_cap = now.work.director.as_ref().map_or(MOST, DirectorBudget::turn_call_cap);
    if now.done.len() >= call_cap {
        return ended(project, answer, &format!("you had done {call_cap} things for one question"), &format!("It did {call_cap} things for this, so it stopped."));
    }
    match undone {
        Some(call) => call_done(api, project, answer, &now, call).await,
        None => asked_on(api, project, answer, &now, &was).await,
    }
}

/// Does `call`, and says so on its answer, in one transaction; or asks its person, when it's one they agree to first.
async fn call_done(api: &Arc<Api>, project: &Arc<Project>, answer: &str, now: &Now, call: &Called) -> Result<bool, Error> {
    let name = &now.work.name;
    let arguments = Value::String(call.arguments.clone());
    let (known, refused) = learned(project, name, answer)?;
    let at = At { api, project, by: By::Chat(name, &known) };
    let did = |did: Did| {
        let again = now.done.iter().any(|(name, was, output)| *name == call.name && *output == did.output && *was == given(call));
        Did { again, ..did }
    };
    let failed = |error: &Error| {
        let said = format!("Couldn't {}", functions::meant(&call.name, &arguments));
        keep(project, answer, &call.id, did(Did::failed(functions::failed(&call.name, error), said))).map(|_| true)
    };
    let doing = match functions::doing(&at, &call.name, &arguments).await {
        Err(error) if passes(&error) => return Err(error),
        // Not the call's fault: the project was locked under it.
        Err(_) if vault::closes(project).await => return Ok(false),
        Err(error) => return failed(&error),
        Ok(doing) => doing,
    };
    for shows in doing.shows() {
        if !sees(api, project, name, shows).await? {
            let said = format!("{} is {} {}, which your model can't take.", shows.name, if matches!(&*shows.kind, "image" | "audio") { "an" } else { "a" }, shows.kind);
            return failed(&Error::new(Kind::Validation, "function_call", said));
        }
    }
    if functions::asks(&call.name) {
        let wants = doing.asks.clone().unwrap_or_else(|| Wants { what: functions::meant(&call.name, &arguments), ..Wants::default() });
        // Their no stands until they write again.
        if wants.of.values().any(|name| refused.contains(&(call.name.clone(), name_key(name)))) {
            let output = format!("Not done: the person said no to this: {}. They weren't asked again.", wants.what);
            return keep(project, answer, &call.id, did(Did::failed(output, "Not asked again: you said no"))).map(|_| true);
        }
        // Opt-in autonomous director loop (`cl-1848` §2.2): if an active user-approved
        // `DirectorBudget` covers `render_shot` or `extract_subject_anchor` (without silently
        // renting a new GPU), enforce hard retry/session/spend limits and auto-execute!
        if matches!(call.name.as_str(), "render_shot" | "extract_subject_anchor")
            && let Some(mut budget) = now.work.director.clone()
        {
            let render_on = if !budget.render_on.is_empty() {
                budget.render_on.clone()
            } else {
                now.work.target.on.clone()
            };
            let rents_new = render_on.iter().any(|on| matches!(on, On::New(_)));
            if !rents_new {
                let estimated_usd = if call.name == "render_shot" {
                    director::estimate_render_usd_micros(
                        api,
                        project,
                        &render_on,
                        None,
                        doing.director_shots.len(),
                    )
                } else {
                    director::estimate_extraction_usd_micros(api, project, &render_on, None)
                };
                let check = if call.name == "render_shot" {
                    budget.check_render(&doing.director_shots, estimated_usd)
                } else {
                    budget.check_extraction(estimated_usd)
                };
                match check {
                    Err(refusal) => {
                        let takes = doing
                            .director_target
                            .as_ref()
                            .and_then(|(box_name, shot_id)| {
                                director::resolve_video_box_name(project, Some(box_name), None)
                                    .ok()
                                    .map(|(_, tl)| director::shot_takes_summary(&tl, shot_id))
                            })
                            .unwrap_or_default();
                        let shot_id = doing.director_target.as_ref().map(|(_, s)| s.as_str());
                        let output = refusal.to_tool_json(shot_id, takes).to_string();
                        let said = match refusal.status() {
                            "paused" => "Director paused",
                            "canceled" => "Director canceled",
                            _ => "Director budget exhausted",
                        };
                        return keep(project, answer, &call.id, did(Did::failed(output, said))).map(|_| true);
                    }
                    Ok(()) => {
                        if call.name == "render_shot" {
                            budget.record_render(&doing.director_shots, estimated_usd);
                        } else {
                            budget.record_extraction(estimated_usd);
                        }
                        let shot_attempt = doing
                            .director_target
                            .as_ref()
                            .map_or(1, |(_, s)| budget.attempts_for(s).max(1));
                        let director_meta = Some((
                            shot_attempt,
                            budget.max_attempts_per_shot(),
                            budget.total_renders,
                            budget.max_session_renders,
                        ));
                        let goes = Goes {
                            on: render_on,
                            director_meta,
                            estimated_usd_micros: estimated_usd,
                            ..Goes::default()
                        };
                        match done_with_director(api, project, name, answer, call, doing, Some(goes), false, Some(budget), &did).await {
                            Err(error) if error.code == GONE => {}
                            Err(error) if passes(&error) => return Err(error),
                            Err(error) => return failed(&error),
                            Ok(()) => {}
                        }
                        return Ok(true);
                    }
                }
            }
        }
        project.folder.act(|| match owed(project, answer, call, false)? {
            true => waiting(&project.folder, answer, Some(Waits { call: call.id.clone(), what: Waited::Yes { wants, given: given(call) } })),
            false => Ok(()),
        })?;
        return Ok(true);
    }
    if let Some(what) = functions::takes(project, &edit_of(project, name, answer)?, &call.name, &arguments)? {
        match now.work.asked.get(&call.id) {
            Some(Asked::Yes) => {}
            Some(asked) => {
                let stopped = |call: &&Called| now.work.asked.get(&call.id).is_some_and(|asked| *asked != Asked::Yes);
                let last = now.turn.own().filter(stopped).all(|other| other.id == call.id || now.turn.did.contains_key(&other.id));
                let named = now.turn.own().filter(|_| last).filter(stopped).flat_map(|call| functions::boxes_given(&Value::String(call.arguments.clone())));
                return keep(project, answer, &call.id, did(asked.not_done(&what, &functions::still_there(project, named)?))).map(|_| true);
            }
            None => return judged(api, project, answer, now).await,
        }
    }
    match done(api, project, name, answer, call, doing, None, &did).await {
        Err(error) if error.code == GONE => {}
        Err(error) if passes(&error) => return Err(error),
        Err(error) => return failed(&error),
        Ok(()) => {}
    }
    Ok(true)
}

/// Each call of answer `answer` still to be done that takes something of the person's, judged in one question: whether they asked for it.
async fn judged(api: &Arc<Api>, project: &Arc<Project>, answer: &str, now: &Now) -> Result<bool, Error> {
    let name = &now.work.name;
    let (edit, mut takes) = (edit_of(project, name, answer)?, vec![]);
    for call in now.turn.own().filter(|call| !now.turn.did.contains_key(&call.id)) {
        if let Some(what) = functions::takes(project, &edit, &call.name, &Value::String(call.arguments.clone()))? {
            takes.push((call.id.clone(), what));
        }
    }
    if takes.is_empty() {
        return Ok(true);
    }
    let walk = Walk::new(api, project);
    let asked = match walk.asked_for(name, answer, &now.work.target, &takes.iter().map(|(_, what)| what).collect::<Vec<_>>()).await {
        Ok(asked) => asked,
        Err(error) if passes(&error) || walk.held_up(&error) => return Err(error),
        // Stopped, or locked: asked again once it's open.
        Err(_) if vault::closes(project).await || self::now(project, answer)?.is_none() => return Ok(false),
        Err(error) => {
            warn!("whether a person asked for what their chat does: {}", error.code);
            vec![Asked::Unsaid; takes.len()]
        }
    };
    project.folder.update_walk(|walk| {
        if let Some(work) = walk.walk.works.get_mut(answer) {
            work.asked.extend(takes.into_iter().map(|(call, _)| call).zip(asked));
        }
    })?;
    Ok(true)
}

/// `doing` done, for call `call` of answer `answer`, under its chat's name, and what it came to kept with it. `goes`: its person agreed.
async fn done(api: &Arc<Api>, project: &Arc<Project>, name: &str, answer: &str, call: &Called, doing: functions::Doing, goes: Option<Goes>, did: &(dyn Fn(Did) -> Did + Send + Sync)) -> Result<(), Error> {
    let agreed = goes.is_some();
    done_with_director(api, project, name, answer, call, doing, goes, agreed, None, did).await
}

/// Shared execution core for normal calls, user-agreed calls (with optional `DirectorBudget`), and
/// auto-authorized director calls. Persists `next_director` atomically inside `came` so retryable
/// `CHANGED` / `PLAN_CHANGED` conflicts never mutate budget counters prematurely.
#[allow(clippy::too_many_arguments)]
async fn done_with_director(
    api: &Arc<Api>,
    project: &Arc<Project>,
    name: &str,
    answer: &str,
    call: &Called,
    doing: functions::Doing,
    goes: Option<Goes>,
    agreed: bool,
    next_director: Option<DirectorBudget>,
    did: &(dyn Fn(Did) -> Did + Send + Sync),
) -> Result<(), Error> {
    let estimated_usd = goes.as_ref().map_or(0, |g| g.estimated_usd_micros);
    let metered_usd = std::sync::Mutex::new(None::<u64>);
    let on_metered = |actual: u64| {
        *metered_usd.lock().expect("metered_usd lock") = Some(actual);
    };
    let wanted = || if owed(project, answer, call, agreed)? { Ok(()) } else { Err(gone()) };
    let came = |came: Came| {
        match came {
            Came::Did(done) => {
                keep(project, answer, &call.id, did(done))?;
            }
            Came::Started(started) => {
                waiting(&project.folder, answer, Some(Waits { call: call.id.clone(), what: Waited::End(started) }))?;
            }
        }
        if let Some(mut director) = next_director.clone() {
            if let Some(actual) = *metered_usd.lock().expect("metered_usd lock") {
                director.reconcile_spend(estimated_usd, actual);
            }
            project.folder.update_walk(|walk| {
                if let Some(work) = walk.walk.works.get_mut(answer) {
                    work.director = Some(director);
                }
            })?;
        }
        Ok(())
    };
    let kept = Kept { wanted: &wanted, came: &came, asked: None, metered_usd: Some(&on_metered) };
    let tag = match doing.edit_tag.clone() {
        Some(tag) => tag,
        None => edit_of(project, name, answer)?,
    };
    history::as_chat(name, tag, doing.done(api, project, goes.unwrap_or_default(), kept)).await
}

/// All that a person's message leads to is one step of the history, named by the answer that message got first: what answer `answer` of chat
/// `name` belongs to.
fn edit_of(project: &Project, name: &str, answer: &str) -> Result<String, Error> {
    let question = project.folder.reading_lock(|lock| {
        let line = lock.asset(name).and_then(|held| Some(chat::line(held, held.by_id(answer)?).0)).unwrap_or_default();
        line.iter().find(|(_, turn)| turn.asks()).map_or_else(|| answer.to_owned(), |(version, _)| version.id.clone())
    })?;
    Ok(format!("chat:{question}"))
}

/// Answer `answer` waits at this call, or no more.
fn waiting(folder: &Folder, answer: &str, waits: Option<Waits>) -> Result<(), Error> {
    folder.update_walk(|walk| {
        if let Some(work) = walk.walk.works.get_mut(answer) {
            work.waits = waits;
        }
    })
}

/// What the calls since a person last spoke, in the answers `answer` goes on from, left its model knowing, and what they said no to: each
/// function, with a box by its key.
fn learned(project: &Project, name: &str, answer: &str) -> Result<(Known, BTreeSet<(String, String)>), Error> {
    project.folder.reading_lock(|lock| {
        let (mut known, mut refused) = (Known::default(), BTreeSet::new());
        let Some((held, last)) = lock.asset(name).and_then(|held| Some((held, held.by_id(answer)?))) else { return (known, refused) };
        let line = chat::line(held, last).0;
        // It has read a box as long as it's still sent that.
        let summed = line.len() - chat::sent(&line, None).0.len();
        for (at, (_, turn)) in line.iter().rev().enumerate() {
            if turn.asks() {
                refused.clear();
            }
            for (call, did) in turn.own().filter_map(|call| Some((call, turn.did.get(&call.id)?))) {
                if at >= summed {
                    known.learns(did);
                }
                refused.extend(did.refused.iter().map(|name| (call.name.clone(), name_key(name))));
            }
        }
        (known, refused)
    })
}

/// Whether the model of chat `name` can be given `file`.
async fn sees(api: &Arc<Api>, project: &Arc<Project>, name: &str, file: &Looked) -> Result<bool, Error> {
    let tool = project.folder.reading_boxes(|written| written.get(name).and_then(|held| held.get("tool")?.as_str().map(str::to_owned)))?;
    let tool = toolbox::tool_of(api, &tool.unwrap_or_default(), &project.folder.dir).await?;
    let prompt = tool.fields.iter().find(|field| field.ty == FieldType::Prompt && !field.hidden);
    Ok(prompt.is_some_and(|prompt| prompt.takes.as_ref().is_none_or(|takes| takes.iter().any(|takes| *takes == file.kind || takes == "file"))))
}

/// Whether answer `answer` still owes `call`, as the write it's asked in finds it. `asked`: it waits for its person's yes, else for nothing.
fn owed(project: &Project, answer: &str, call: &Called, asked: bool) -> Result<bool, Error> {
    let Some(work) = project.folder.walk_now()?.walk.works.remove(answer) else { return Ok(false) };
    let asks = matches!(&work.waits, Some(Waits { call: waits, what: Waited::Yes { .. } }) if *waits == call.id);
    if asked != asks || (work.waits.is_some() && !asks) {
        return Ok(false);
    }
    project.folder.reading_lock(|lock| {
        let turn = lock.asset(&work.name).and_then(|held| held.by_id(answer)?.turn.as_ref());
        turn.is_some_and(|turn| !turn.did.contains_key(&call.id))
    })
}

/// `did` kept as what call `call` of answer `answer` did, if that's still owed.
fn keep(project: &Project, answer: &str, call: &str, did: Did) -> Result<bool, Error> {
    project.folder.act(|| {
        let Some(name) = project.folder.walk_now()?.walk.works.remove(answer).map(|work| work.name) else { return Ok(false) };
        waiting(&project.folder, answer, None)?;
        let mut kept = false;
        project.folder.update_lock(|lock| {
            if let Some(turn) = turn_of(lock, &name, answer).filter(|turn| !turn.did.contains_key(call)) {
                turn.did.insert(call.to_owned(), did);
                kept = true;
            }
        })?;
        Ok(kept)
    })
}

/// Asks the model on from answer `answer`, all its calls done; one that isn't Cozy's is whose app offered it to say. `was`: the project
/// from before `now` was read.
async fn asked_on(api: &Arc<Api>, project: &Arc<Project>, answer: &str, now: &Now, was: &Written) -> Result<bool, Error> {
    if now.turn.calls.iter().any(|call| !call.own) {
        project.folder.update_walk(|walk| drop(walk.walk.works.remove(answer)))?;
        crate::events::project_settled(&project.folder.dir);
        return Ok(false);
    }
    if now.stuck {
        return ended(project, answer, "you did the same again", "It kept doing the same thing and nothing changed, so it stopped.");
    }
    match on(api, project, answer, now, None).await {
        Ok(()) => Ok(false),
        Err(error) if passes(&error) => Err(error),
        Err(_) if vault::closes(project).await || self::now(project, answer)?.is_none() => Ok(false),
        // A box was renamed as this was worked out: again, by what each is called now. With none renamed, it'd only be refused again.
        Err(_) if project.folder.reading_boxes(|now| was.boxes.iter().any(|held| !now.calls(&held.id, &held.name)))? => Ok(true),
        Err(error) => ended(project, answer, "it couldn't go on", &error.message),
    }
}

/// The model asked on from answer `answer` with what its calls did. The write that asks it ends the answer's own row, so it's asked once.
/// `again`: a person let it, after that many cancels (`Canceled`); one that has come since stops it.
async fn on(api: &Arc<Api>, project: &Arc<Project>, answer: &str, now: &Now, again: Option<usize>) -> Result<(), Error> {
    let name = &now.work.name;
    let target = &now.work.target;
    let mut asked = runs(vec![name.clone()], 1, target.on.clone());
    asked.hub.clone_from(&target.hub);
    asked.pickup = Some(Pickup { take: format!("<{name}.{}>", now.number), out_frame: 0 });
    let with = |_: &Ask| {
        let walk = project.folder.walk_now()?;
        let going = walk.walk.asks.iter().flat_map(|ask| &ask.takes).any(|take| take.chat.as_ref().is_some_and(|next| next.after.as_deref() == Some(answer)))
            || walk.pending.values().any(|pending| pending.version.turn.as_ref().is_some_and(|turn| turn.after.as_deref() == Some(answer)));
        // Its row goes with the answer it goes on from: one a person lets go on has none by then.
        let stopped = again.is_some_and(|since| project.canceled_ids.lock().expect("canceled lock").has(answer, since));
        if going || stopped || walk.walk.works.contains_key(answer) == again.is_some() { Err(gone()) } else { Ok(()) }
    };
    let how = Terms { goes_on: Some(again.is_some()), with: Some(&with), director: now.work.director.as_ref(), ..Terms::default() };
    let plan = planned(api, &project.id, asked, &how).await.map_err(|Refusal(why)| why)?;
    begin(api, plan, &how).map(drop).map_err(|Refusal(why)| why)
}

/// `Runs` of `names`, `n` takes each, on `on`, and nothing else said.
pub(super) fn runs(names: Vec<String>, n: u32, on: Vec<On>) -> Runs {
    Runs { names, n, on, hub: String::new(), approve: false, join: false, pickup: None, question: None, pasted: vec![], character_look: None, video_shot: None, video_span: None, returned: vec![], seeds: vec![], takes: vec![], gpus: None, agreed: None, rewriter: None, no_enhance: false }
}

/// Answer `answer`'s work ends here: what's undone isn't done, as its model reads by `why`, and a person reads `said`.
fn ended(project: &Project, answer: &str, why: &str, said: &str) -> Result<bool, Error> {
    halted(&project.folder, answer, why, said)?;
    crate::events::project_settled(&project.folder.dir);
    Ok(false)
}

/// No more is done of what answer `answer` calls for, as its model reads by `why` and a person by `said`, if there's anything to say to
/// them. A render they agreed to goes on, as any they ask for does.
pub(super) fn halted(folder: &Folder, answer: &str, why: &str, said: &str) -> Result<(), Error> {
    folder.act(|| {
        let Some(work) = folder.walk_now()?.walk.works.remove(answer) else { return Ok(()) };
        if let Some(Waits { what: Waited::End(started), .. }) = &work.waits {
            functions::forgets(folder, started)?;
        }
        folder.update_lock(|lock| {
            lock.walk.works.remove(answer);
            let Some(turn) = turn_of(lock, &work.name, answer) else { return };
            // Persist updated `work.director` onto `turn.director` so `WorkSay::GoOn` (`again()`)
            // never rewinds `total_renders` / `shot_attempts` / `spent_usd_micros` or drops pause/cancel.
            if let Some(mut director) = work.director.clone() {
                if why == STOPPED.0 {
                    director.cancel();
                }
                turn.director = Some(director);
            }
            if let Some(Waits { call, what: Waited::End(_) }) = &work.waits {
                turn.did.entry(call.clone()).or_insert_with(|| Did { output: "Still rendering.".into(), said: "Left rendering".into(), ..Did::default() });
            }
            turn.halted(why, said);
        })
    })
}

/// What the model and the person read of an answer that person stopped.
pub(super) const STOPPED: (&str, &str) = ("the person stopped it", "You stopped it.");

/// What `wanted` names, by its box and id, was stopped by a person: the answers at work, and those still being made, which do nothing
/// they call for if they land all the same. `before` their jobs were stopped, some of those were going on from another answer, which offers
/// that again.
pub(super) fn stopped(folder: &Folder, before: &Lock, wanted: &dyn Fn(&str, &str) -> bool) -> Result<(), Error> {
    let walk = folder.walk_now()?;
    for (answer, _) in walk.walk.works.iter().filter(|(answer, work)| wanted(&work.name, answer)) {
        halted(folder, answer, STOPPED.0, STOPPED.1)?;
    }
    let making = |key: &str, pending: &Pending| pending.version.turn.is_some() && wanted(&pending.asset, pending.job_of(key));
    if walk.pending.iter().any(|(key, pending)| making(key, pending)) {
        folder.update_walk(|walk| {
            walk.pending
                .iter_mut()
                .filter(|(key, pending)| making(key, pending))
                .for_each(|(_, pending)| {
                    pending.stopped = true;
                    if let Some(director) = pending
                        .version
                        .turn
                        .as_mut()
                        .and_then(|turn| turn.director.as_mut())
                    {
                        director.cancel();
                    }
                });
        })?;
    }
    let asked = before.walk.asks.iter().flat_map(|ask| &ask.takes).filter(|take| wanted(&take.asset, &take.key)).filter_map(|take| Some((&take.asset, take.chat.as_ref()?.after.as_ref()?)));
    let sent = before.pending.iter().filter(|(key, pending)| making(key, pending)).filter_map(|(_, pending)| Some((&pending.asset, pending.version.turn.as_ref()?.after.as_ref()?)));
    let from: Vec<_> = asked.chain(sent).collect();
    if from.is_empty() {
        return Ok(());
    }
    folder.update_lock(|lock| {
        from.into_iter().for_each(|(name, answer)| stopped_after(lock, name, answer));
    })
}

/// One going on from answer `answer` of chat `name` was stopped before it said anything: `answer` offers that again.
pub(super) fn stopped_after(lock: &mut Lock, name: &str, answer: &str) {
    if let Some(turn) = turn_of(lock, name, answer).filter(|turn| turn.own().next().is_some()) {
        STOPPED.1.clone_into(&mut turn.ended);
    }
}

/// `takes`, and what the chat went on to by itself from any of them by now: stopped at an answer it has just gone on from, it stops there
/// too. What its person asked after that answer isn't stopped with it.
pub(super) fn with_next(lock: &Lock, takes: &[String]) -> Vec<String> {
    let after = |id: Option<&String>| id.is_some_and(|id| takes.contains(id));
    let asked = lock.walk.asks.iter().flat_map(|ask| &ask.takes).filter(|take| take.chat.as_ref().is_some_and(|next| !next.asks && after(next.after.as_ref()))).map(|take| take.key.clone());
    let sent = lock.pending.iter().filter(|(_, pending)| pending.version.turn.as_ref().is_some_and(|turn| !turn.asks() && after(turn.after.as_ref()))).map(|(key, pending)| pending.job_of(key).to_owned());
    takes.iter().cloned().chain(asked).chain(sent).collect()
}

const GONE: &str = "chat_work_gone";

fn gone() -> Error {
    Error::new(Kind::Conflict, GONE, "The chat has gone on, or was stopped, since this was shown.")
}

/// `POST /v1/projects/{id}/assets/{name}/work`.
pub(super) async fn say(State(api): State<Arc<Api>>, Path((id, name)): Path<(String, String)>, body: Result<Bytes, BytesRejection>) -> Result<Json<Vec<WorkNow>>, Refusal> {
    let said: WorkSay = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let since = project.canceled_ids.lock().expect("canceled lock").ever;
    match said {
        WorkSay::Agree { answer, asked, on, gpus, agreed, director } => {
            agree(&api, &project, &name, &answer, &asked, Goes { on, gpus, agreed, receipt: false, director_meta: None, estimated_usd_micros: 0 }, director).await.map_err(Refusal)?
        }
        WorkSay::Refuse { answer, call } => {
            let (_, wants, _) = asking(&project, &name, &answer, &call).map_err(Refusal)?;
            let output = format!("Not done: the person said no to this: {}. Don't ask for it again unless they do.", wants.what);
            let did = Did { refused: wants.of.into_values().collect(), ..Did::failed(output, "You said no") };
            if !keep(&project, &answer, &call, did).map_err(Refusal)? {
                return Err(Refusal(gone()));
            }
        }
        WorkSay::Pause { answer } => {
            let mut in_flight_render = false;
            let mut found = false;
            project.folder.update_walk(|walk| {
                if let Some(work) = walk.walk.works.get_mut(&answer)
                    && name_key(&work.name) == name_key(&name)
                {
                    found = true;
                    in_flight_render = matches!(&work.waits, Some(Waits { what: Waited::End(_), .. }));
                    if let Some(budget) = &mut work.director {
                        budget.pause();
                    } else {
                        let mut b = DirectorBudget::from_grant(&DirectorGrant {
                            max_retries_per_shot: 0,
                            max_session_renders: 1,
                            max_anchor_extractions: 0,
                            max_usd_micros: None,
                            shot_ids: Vec::new(),
                        });
                        b.pause();
                        work.director = Some(b);
                    }
                }
            }).map_err(Refusal)?;
            if !found {
                return Err(Refusal(gone()));
            }
            if !in_flight_render {
                halted(&project.folder, &answer, "the person paused the director loop", "Paused.").map_err(Refusal)?;
            }
        }
        WorkSay::GoOn { answer, on } => again(&api, &project, &name, &answer, on, since).await.map_err(Refusal)?,
    }
    crate::events::project_settled(&project.folder.dir);
    go_on(&api, &project);
    let walk = project.folder.walk_now().map_err(Refusal)?;
    Ok(Json(works_now(&walk).remove(&name_key(&name)).unwrap_or_default()))
}

/// Call `call` of answer `answer` of chat `name`, which waits for a person's yes, what it wants, and what it's given.
fn asking(project: &Project, name: &str, answer: &str, call: &str) -> Result<(Called, Wants, Value), Error> {
    let work = project.folder.walk_now()?.walk.works.remove(answer).filter(|work| name_key(&work.name) == name_key(name));
    let Some(Waits { call: waits, what: Waited::Yes { wants, given } }) = work.and_then(|work| work.waits) else { return Err(gone()) };
    let called = project.folder.reading_lock(|lock| {
        lock.asset(name).and_then(|held| held.by_id(answer)?.turn.as_ref()?.own().find(|own| own.id == call).cloned())
    })?;
    Ok((called.filter(|_| waits == call).ok_or_else(gone)?, wants, given))
}

/// A person's yes to what a call `asked`, as they were shown it. What it would do by now is worked out again, and if that's anything else
/// they're asked again: nothing is done that they weren't shown.
async fn agree(api: &Arc<Api>, project: &Arc<Project>, name: &str, answer: &str, asked: &WorkAsks, goes: Goes, grant: Option<DirectorGrant>) -> Result<(), Error> {
    let mut attempt_count = 0usize;
    loop {
        let (call, was, given) = asking(project, name, answer, &asked.call)?;
        let (known, _) = learned(project, name, answer)?;
        let couldnt = |error: &Error| keep(project, answer, &call.id, Did::failed(functions::failed(&call.name, error), format!("Couldn't {}", functions::meant(&call.name, &given)))).map(drop);
        let doing = match functions::doing(&At { api, project, by: By::Chat(name, &known) }, &call.name, &given).await {
            Ok(doing) => doing,
            Err(error) if passes(&error) || vault::closes(project).await => return Err(error),
            // It can't be done any more, as a box of it that was deleted can't be rendered: its model hears why.
            Err(error) => return couldnt(&error),
        };
        let wants = doing.asks.clone().unwrap_or_else(|| Wants { what: functions::meant(&call.name, &given), ..Wants::default() });
        let shown = wants == was && (&wants.what, &wants.takes) == (&asked.what, &asked.takes);
        if !shown || attempt_count >= 4 {
            return project.folder.act(|| {
                // Renamed since, it's asked again of what it's called by now.
                let (_, _, given) = asking(project, name, answer, &asked.call)?;
                waiting(&project.folder, answer, Some(Waits { call: call.id.clone(), what: Waited::Yes { wants, given } }))
            });
        }
        attempt_count += 1;
        let mut attempt_goes = goes.clone();
        let next_director = if let Some(grant) = &grant {
            let mut budget = DirectorBudget::from_grant(grant);
            if !attempt_goes.on.is_empty()
                && !attempt_goes.on.iter().any(|on| matches!(on, On::New(_)))
            {
                budget.render_on = attempt_goes.on.clone();
            }
            if call.name == "render_shot" {
                let estimated_usd = director::estimate_render_usd_micros(
                    api,
                    project,
                    &attempt_goes.on,
                    attempt_goes.agreed,
                    doing.director_shots.len(),
                );
                budget
                    .check_render(&doing.director_shots, estimated_usd)
                    .map_err(|r| Error::new(Kind::Validation, r.reason(), r.message()))?;
                budget.record_render(&doing.director_shots, estimated_usd);
                let attempt = doing
                    .director_target
                    .as_ref()
                    .map_or(1, |(_, s)| budget.attempts_for(s).max(1));
                attempt_goes.director_meta = Some((
                    attempt,
                    budget.max_attempts_per_shot(),
                    budget.total_renders,
                    budget.max_session_renders,
                ));
                attempt_goes.estimated_usd_micros = estimated_usd;
            } else if call.name == "extract_subject_anchor" {
                let estimated_usd = director::estimate_extraction_usd_micros(
                    api,
                    project,
                    &attempt_goes.on,
                    attempt_goes.agreed,
                );
                budget
                    .check_extraction(estimated_usd)
                    .map_err(|r| Error::new(Kind::Validation, r.reason(), r.message()))?;
                budget.record_extraction(estimated_usd);
                attempt_goes.estimated_usd_micros = estimated_usd;
            }
            Some(budget)
        } else {
            None
        };
        // Persist `next_director` ONLY inside `done_with_director`'s atomic `came` callback so
        // retryable `CHANGED` / `PLAN_CHANGED` conflicts never mutate `work.director` prematurely.
        match done_with_director(api, project, name, answer, &call, doing, Some(attempt_goes), true, next_director, &|did| did).await {
            Err(error) if matches!(&*error.code, functions::CHANGED | super::PLAN_CHANGED) => {}
            done => return done,
        }
    }
}

/// A person lets chat `name` go on from answer `answer`, where its work had stopped.
pub(super) async fn again(api: &Arc<Api>, project: &Arc<Project>, name: &str, answer: &str, on: Vec<On>, since: usize) -> Result<(), Error> {
    api::calcifer::machine_set(&on)?;
    let lock = project.folder.lock()?;
    let version = lock.asset(name).and_then(|held| held.by_id(answer)).ok_or_else(|| chat::deleted(name))?;
    let turn = version.turn.clone().filter(|turn| turn.own().next().is_some()).ok_or_else(gone)?;
    let target = Target { any: on.is_empty(), on, hub: String::new() };
    let now = Now { work: Work { name: name.to_owned(), target, waits: None, asked: BTreeMap::new(), director: turn.director.clone() }, number: version.number, turn, done: vec![], stuck: false };
    drop(lock);
    self::on(api, project, answer, &now, Some(since)).await
}
