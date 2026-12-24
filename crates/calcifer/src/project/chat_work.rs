//! A chat box working on its project (cl-1486): Calcifer does the calls of Cozy's own functions its answer makes (`chat_tools`), one
//! after another, and asks the model on with what they did, until an answer calls none. No page need be open.
//!
//! What's owed is in the walk's record (`Owed::works`), put there as the answer lands; what a call did is on its answer (`Did`), written
//! with what it changed; and the answer's row goes as its model is asked on, in the write that asks. So a restart finds each call done
//! or not, never half, and goes on from there.
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use api::{
    calcifer::{
        Agreed, On, Run,
        project::{Called, Job, JobState, Pickup, Runs, WorkNow, WorkRender, WorkSay},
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
    assets, begin,
    chat::{self, Did, Saw, Turn},
    chat_tools::{self, At, Doing, Then},
    folder::{Ask, Folder, Lock, Pending, Target, WalkFile},
    format::{WORKS_ON_PROJECT, canonical},
    graph::name_key,
    history, planned, render_scoped, vault,
};
use crate::api::{Api, Refusal, parse};

/// The most calls one question may take before a person says to go on.
const MOST: usize = 50;
/// A person's yes was to other takes than a render would make by now.
const CHANGED: &str = "chat_render_changed";

/// An answer whose calls are being done.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Work {
    /// The chat's box.
    pub name: String,
    /// Where its next answer is made: where this one was.
    pub target: Target,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render: Option<Render>,
}

/// The render a call asks a person for, then waits for.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Render {
    pub call: String,
    pub names: Vec<String>,
    pub n: u32,
    /// What they're asked: each box it makes takes of, and how many.
    pub takes: BTreeMap<String, u32>,
    /// What its model should know of it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub said: Vec<String>,
    /// Once they said yes: the render, and each of its takes, by id, with its box.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ask: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jobs: Vec<(String, String)>,
}

impl Render {
    fn asks(&self) -> bool {
        self.ask.is_empty()
    }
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
        Self { name: pending.asset.clone(), target, render: None }
    }

    pub(super) fn renamed(&mut self, from: &str, to: &str) {
        let renamed = |name: &mut String| if name_key(name) == name_key(from) { to.clone_into(name) };
        renamed(&mut self.name);
        if let Some(render) = &mut self.render {
            render.names.iter_mut().for_each(renamed);
            render.jobs.iter_mut().for_each(|(_, name)| renamed(name));
            render.takes = std::mem::take(&mut render.takes).into_iter().map(|(mut name, n)| { renamed(&mut name); (name, n) }).collect();
        }
    }

    fn now(&self, answer: &str) -> WorkNow {
        let asks = self.render.as_ref().filter(|render| render.asks()).map(|render| WorkRender { call: render.call.clone(), takes: render.takes.clone() });
        WorkNow { answer: answer.to_owned(), renders: self.render.is_some() && asks.is_none(), asks }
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
        {
            let mut working = project.working.lock().expect("working lock");
            if let Some(again) = working.get_mut(&answer) {
                *again = true;
                continue;
            }
            working.insert(answer.clone(), false);
        }
        let (api, working) = (api.clone(), Working { project: project.clone(), answer, over: false });
        tokio::spawn(drive(api, working));
    }
}

/// An answer being gone on with, by one task at a time.
struct Working {
    project: Arc<Project>,
    answer: String,
    over: bool,
}

impl Working {
    /// Whether it's done here, with nothing said since that it should look at.
    fn over(&mut self) -> bool {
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
            Err(error) => warn!("a chat's work on its project: {}", error.message),
        }
        if working.over() {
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
    /// The box still lets its chat work on the project.
    lets: bool,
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
        project.folder.update_walk(|walk| drop(walk.walk.works.remove(answer)))?;
        return Ok(None);
    };
    let (mut line, _) = chat::line(held, version);
    let spoke = line.iter().position(|(_, turn)| turn.asks() || turn.again).map_or(line.len(), |at| at + 1);
    line.truncate(spoke);
    let idle = |turn: &Turn| turn.own().next().is_some() && turn.own().all(|call| turn.did.get(&call.id).is_some_and(|did| did.again));
    let done = line.iter().flat_map(|(_, turn)| turn.own().filter_map(|call| Some((call.name.clone(), given(call), turn.did.get(&call.id)?.output.clone())))).collect();
    Ok(Some(Now {
        number: version.number,
        lets: lets(&project.folder, &work.name)?,
        done,
        stuck: line.len() > 1 && line[..2].iter().all(|(_, turn)| idle(turn)),
        turn: turn.clone(),
        work,
    }))
}

/// Whether box `name` lets its chat work on the project.
fn lets(folder: &Folder, name: &str) -> Result<bool, Error> {
    folder.reading_boxes(|written| written.get(name).and_then(|held| held.get(WORKS_ON_PROJECT)?.as_bool()).unwrap_or(false))
}

/// The turn of answer `answer` of box `name`, to say what its calls did.
fn turn_of<'a>(lock: &'a mut Lock, name: &str, answer: &str) -> Option<&'a mut Turn> {
    lock.assets.get_mut(&name_key(name))?.versions.iter_mut().find(|version| version.id == answer)?.turn.as_mut()
}

/// One step of answer `answer`'s work. False: nothing more goes on from here till someone says so, or something lands.
pub(super) async fn step(api: &Arc<Api>, project: &Arc<Project>, answer: &str) -> Result<bool, Error> {
    // One locked keeps what it owes for when it's opened again.
    if vault::admit_work(project).await.is_err() {
        return Ok(false);
    }
    let Some(now) = now(project, answer)? else { return Ok(false) };
    if !now.lets {
        return ended(project, answer, "the person no longer lets you work on the project", "You no longer let it work on this project.");
    }
    if let Some(render) = &now.work.render {
        return if render.asks() { Ok(false) } else { rendered(project, answer, render) };
    }
    if now.done.len() >= MOST {
        return ended(project, answer, &format!("you had done {MOST} things for one question"), &format!("It did {MOST} things for this, so it stopped."));
    }
    match now.turn.undone() {
        Some(call) => call_done(api, project, answer, &now, call).await,
        None => asked_on(api, project, answer, &now).await,
    }
}

/// Does `call`, and says so on its answer, in one transaction.
async fn call_done(api: &Arc<Api>, project: &Arc<Project>, answer: &str, now: &Now, call: &Called) -> Result<bool, Error> {
    let name = &now.work.name;
    let (seen, refused) = project.folder.reading_lock(|lock| {
        lock.asset(name).and_then(|held| Some(chat_tools::known(held, held.by_id(answer)?))).unwrap_or_default()
    })?;
    let at = At { api, project, chat: name, seen, refused };
    let failed = |error: &Error| Did::failed(&*error.message, format!("Couldn't {}", chat_tools::meant(call)));
    let doing = match chat_tools::doing(&at, call).await {
        Err(error) if passes(&error) => return Err(error),
        // Not the call's fault: the project was locked under it.
        Err(_) if vault::admit_work(project).await.is_err() => return Ok(false),
        Err(error) => Doing { did: failed(&error), then: Then::Done },
        Ok(doing) => doing,
    };
    let did = |did: Did| {
        let again = now.done.iter().any(|(name, was, output)| *name == call.name && *output == did.output && *was == given(call));
        Did { again, ..did }
    };
    let kept = history::as_chat(name, format!("chat:{answer}:{}", call.id), || {
        match write(api, project, answer, &call.id, &doing, &did) {
            Err(error) if !passes(&error) => keep(project, answer, &call.id, did(failed(&error))),
            kept => kept,
        }
    })?;
    crate::events::project_settled(&project.folder.dir);
    if let (true, Then::Write { worked, .. }) = (kept, doing.then)
        && let Err(error) = worked.done(api, project).await
    {
        warn!("after a chat's edit: {}", error.message);
    }
    Ok(true)
}

/// Whether answer `answer` still owes call `call`, as the write it's asked in finds it.
fn owed(project: &Project, answer: &str, call: &str) -> Result<bool, Error> {
    let Some(work) = project.folder.walk_now()?.walk.works.remove(answer) else { return Ok(false) };
    project.folder.reading_lock(|lock| {
        let turn = lock.asset(&work.name).and_then(|held| held.by_id(answer)?.turn.as_ref());
        turn.is_some_and(|turn| !turn.did.contains_key(call))
    })
}

/// `doing` done, for call `call`: false when it's not owed any more, and nothing was.
fn write(api: &Arc<Api>, project: &Arc<Project>, answer: &str, call: &str, doing: &Doing, did: &dyn Fn(Did) -> Did) -> Result<bool, Error> {
    project.folder.act(|| {
        let Some(work) = project.folder.walk_now()?.walk.works.remove(answer) else { return Ok(false) };
        if !owed(project, answer, call)? || !lets(&project.folder, &work.name)? {
            return Ok(false);
        }
        let mut done = doing.did.clone();
        match &doing.then {
            Then::Done => {}
            Then::Write { name, worked, unsure } => {
                worked.write(project)?;
                let (id, etag) = project.folder.reading_boxes(|written| written.get(name).map(|held| (held.id.clone(), held.etag())))?.unwrap_or_default();
                let left = unsure.clone().unwrap_or_default();
                done.saw = Some(Saw { name: name.clone(), id, etag: if unsure.is_some() { etag } else { String::new() }, rev: None, only: None, left });
            }
            Then::Delete { name, etag } => {
                let still = project.folder.reading_boxes(|written| written.get(name).is_some_and(|held| held.etag() == *etag))?;
                if !still {
                    return Err(chat_tools::changed(name));
                }
                assets::deleted(api, project, &project.id, name).map_err(|Refusal(why)| why)?;
            }
            Then::Ask(render) => {
                let render = Render { call: call.to_owned(), ..render.clone() };
                project.folder.update_walk(|walk| {
                    if let Some(work) = walk.walk.works.get_mut(answer) {
                        work.render = Some(render);
                    }
                })?;
                return Ok(true);
            }
        }
        keep(project, answer, call, did(done))
    })
}

/// `did` kept as what call `call` of answer `answer` did, if that's still owed.
fn keep(project: &Project, answer: &str, call: &str, did: Did) -> Result<bool, Error> {
    project.folder.act(|| {
        if !owed(project, answer, call)? {
            return Ok(false);
        }
        project.folder.update_lock(|lock| {
            let Some(work) = lock.walk.works.get_mut(answer) else { return };
            work.render = None;
            let name = work.name.clone();
            if let Some(turn) = turn_of(lock, &name, answer) {
                turn.did.insert(call.to_owned(), did);
            }
        })?;
        Ok(true)
    })
}

/// What the render a person agreed to came to, once all of it has.
fn rendered(project: &Arc<Project>, answer: &str, render: &Render) -> Result<bool, Error> {
    let folder = &project.folder;
    let walk = folder.walk_now()?;
    if walk.walk.asks.iter().any(|ask| ask.id == render.ask) || walk.pending.values().any(|pending| pending.ask == render.ask) {
        return Ok(false);
    }
    let mut jobs: Vec<Job> = render.jobs.iter().map(|(id, name)| Job { id: id.clone(), asset: name.clone(), ..Job::default() }).collect();
    folder.resolve_action_jobs(&mut jobs)?;
    let said = |job: &Job| {
        let why = || job.error.as_ref().map(|error| error.message.clone()).or_else(|| job.why.clone());
        match (job.state, job.number) {
            (JobState::Done, Some(number)) => format!("{} take {number} is done.", job.asset),
            (JobState::Done, None) => format!("{}: {}", job.asset, why().unwrap_or_else(|| "it was made already".into())),
            (JobState::Canceled, _) => format!("{} was canceled.", job.asset),
            _ => format!("{} didn't render: {}", job.asset, why().unwrap_or_else(|| "it was never sent".into())),
        }
    };
    let lines: Vec<String> = jobs.iter().map(said).chain(render.said.iter().cloned()).collect();
    let mut made: Vec<&str> = jobs.iter().filter(|job| job.state == JobState::Done).map(|job| job.asset.as_str()).collect();
    made.dedup();
    let did = match made.is_empty() {
        true => Did::failed(lines.join("\n"), "Couldn't render"),
        false => Did { output: lines.join("\n"), said: format!("Rendered {}", history::listing(&made)), ..Did::default() },
    };
    folder.act(|| {
        jobs.iter().try_for_each(|job| folder.untrack_job(&job.id))?;
        keep(project, answer, &render.call, did)
    })?;
    crate::events::project_settled(&folder.dir);
    Ok(true)
}

/// Asks the model on from answer `answer`, all its calls done; one that isn't Cozy's is whose app offered it to say.
async fn asked_on(api: &Arc<Api>, project: &Arc<Project>, answer: &str, now: &Now) -> Result<bool, Error> {
    if now.turn.calls.iter().any(|call| !call.own) {
        project.folder.update_walk(|walk| drop(walk.walk.works.remove(answer)))?;
        crate::events::project_settled(&project.folder.dir);
        return Ok(false);
    }
    if now.stuck {
        return ended(project, answer, "you did the same again", "It kept doing the same thing and nothing changed, so it stopped.");
    }
    match on(api, project, answer, now, false).await {
        Ok(()) => Ok(false),
        Err(error) if passes(&error) => Err(error),
        Err(_) if vault::admit_work(project).await.is_err() || self::now(project, answer)?.is_none() => Ok(false),
        Err(error) => ended(project, answer, "it couldn't go on", &error.message),
    }
}

/// The model asked on from answer `answer` with what its calls did. The write that asks it ends the answer's own row, so it's asked once.
async fn on(api: &Arc<Api>, project: &Arc<Project>, answer: &str, now: &Now, again: bool) -> Result<(), Error> {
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
        if going || walk.walk.works.contains_key(answer) == again { Err(gone()) } else { Ok(()) }
    };
    let how = Terms { goes_on: Some(again), with: Some(&with), ..Terms::default() };
    let plan = planned(api, &project.id, asked, &how).await.map_err(|Refusal(why)| why)?;
    begin(api, plan, &how).map(drop).map_err(|Refusal(why)| why)
}

/// `Runs` of `names`, `n` takes each, on `on`, and nothing else said.
pub(super) fn runs(names: Vec<String>, n: u32, on: Vec<On>) -> Runs {
    Runs { names, n, on, hub: String::new(), approve: false, pickup: None, question: None, returned: vec![], seeds: vec![], takes: vec![], agreed: None, rewriter: None, no_enhance: false, verify_plan: false }
}

/// Answer `answer`'s work ends here: what's undone isn't done, as its model reads by `why`, and a person reads `said`.
fn ended(project: &Project, answer: &str, why: &str, said: &str) -> Result<bool, Error> {
    let folder = &project.folder;
    folder.act(|| {
        let Some(name) = folder.walk_now()?.walk.works.remove(answer).map(|work| work.name) else { return Ok(()) };
        halted(folder, answer, why)?;
        folder.update_lock(|lock| {
            if let Some(turn) = turn_of(lock, &name, answer) {
                said.clone_into(&mut turn.ended);
            }
        })
    })?;
    crate::events::project_settled(&folder.dir);
    Ok(false)
}

/// No more is done of what answer `answer` calls for, as `why` says. A render a person agreed to goes on, as any they ask for does.
pub(super) fn halted(folder: &Folder, answer: &str, why: &str) -> Result<(), Error> {
    if !folder.walk_now()?.walk.works.contains_key(answer) {
        return Ok(());
    }
    folder.update_lock(|lock| {
        let Some(work) = lock.walk.works.remove(answer) else { return };
        let Some(turn) = turn_of(lock, &work.name, answer) else { return };
        if let Some(render) = work.render.filter(|render| !render.asks()) {
            turn.did.entry(render.call).or_insert_with(|| Did { output: "Still rendering.".into(), said: "Left rendering".into(), ..Did::default() });
        }
        turn.halted(why);
    })
}

/// What `wanted` names, by its box and id, was stopped by a person: the answers at work, and those still being made, which do nothing
/// they call for if they land all the same.
pub(super) fn stopped(folder: &Folder, wanted: &dyn Fn(&str, &str) -> bool) -> Result<(), Error> {
    let walk = folder.walk_now()?;
    for (answer, _) in walk.walk.works.iter().filter(|(answer, work)| wanted(&work.name, answer)) {
        halted(folder, answer, "the person stopped it")?;
    }
    let making = |key: &str, pending: &Pending| pending.version.turn.is_some() && wanted(&pending.asset, pending.job_of(key));
    if walk.pending.iter().any(|(key, pending)| making(key, pending)) {
        folder.update_walk(|walk| walk.pending.iter_mut().filter(|(key, pending)| making(key, pending)).for_each(|(_, pending)| pending.stopped = true))?;
    }
    Ok(())
}

/// `takes`, and what goes on from any of them by now: a chat stopped at an answer it has just gone on from stops there too.
pub(super) fn with_next(lock: &Lock, takes: &[String]) -> Vec<String> {
    let after = |id: Option<&String>| id.is_some_and(|id| takes.contains(id));
    let asked = lock.walk.asks.iter().flat_map(|ask| &ask.takes).filter(|take| after(take.chat.as_ref().and_then(|next| next.after.as_ref()))).map(|take| take.key.clone());
    let sent = lock.pending.iter().filter(|(_, pending)| after(pending.version.turn.as_ref().and_then(|turn| turn.after.as_ref()))).map(|(key, pending)| pending.job_of(key).to_owned());
    takes.iter().cloned().chain(asked).chain(sent).collect()
}

fn gone() -> Error {
    Error::new(Kind::Conflict, "chat_work_gone", "The chat has gone on, or was stopped, since this was shown.")
}

/// `POST /v1/projects/{id}/assets/{name}/work`.
pub(super) async fn say(State(api): State<Arc<Api>>, Path((id, name)): Path<(String, String)>, body: Result<Bytes, BytesRejection>) -> Result<Json<Vec<WorkNow>>, Refusal> {
    let said: WorkSay = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    match said {
        WorkSay::Render { asked, on, agreed } => agree(&api, &project, &name, &asked, on, agreed).await.map_err(Refusal)?,
        WorkSay::Refuse { call } => {
            let (answer, render) = asking(&project, &name, &call).map_err(Refusal)?;
            let names: Vec<&str> = render.takes.keys().map(String::as_str).collect();
            let output = format!("The person said no to rendering {}. Don't ask for it again unless they do.", history::listing(&names));
            let refused = render.names.iter().chain(render.takes.keys()).cloned().collect();
            let did = Did { refused, ..Did::failed(output, "You said no") };
            if !keep(&project, &answer, &call, did).map_err(Refusal)? {
                return Err(Refusal(gone()));
            }
        }
        WorkSay::GoOn { answer, on } => again(&api, &project, &name, &answer, on).await.map_err(Refusal)?,
    }
    crate::events::project_settled(&project.folder.dir);
    go_on(&api, &project);
    let walk = project.folder.walk_now().map_err(Refusal)?;
    Ok(Json(works_now(&walk).remove(&name_key(&name)).unwrap_or_default()))
}

/// The answer of chat `name` whose call `call` asks for a render now, and that render.
fn asking(project: &Project, name: &str, call: &str) -> Result<(String, Render), Error> {
    let walk = project.folder.walk_now()?;
    let asks = |work: &Work| work.render.clone().filter(|render| render.asks() && render.call == call && name_key(&work.name) == name_key(name));
    walk.walk.works.iter().find_map(|(answer, work)| Some((answer.clone(), asks(work)?))).ok_or_else(gone)
}

/// A person's yes to the render `asked`, as they were shown it. What it would make by now is worked out again, and if that's anything
/// else they're asked again: nothing renders that they weren't shown.
async fn agree(api: &Arc<Api>, project: &Arc<Project>, name: &str, asked: &WorkRender, on: Vec<On>, agreed: Option<Agreed>) -> Result<(), Error> {
    let folder = &project.folder;
    let mut on = Some((on, agreed));
    loop {
        let (answer, render) = asking(project, name, &asked.call)?;
        let (takes, said) = match chat_tools::would(api, project, &render.names, render.n).await {
            Ok(would) => would,
            Err(error) if passes(&error) || vault::admit_work(project).await.is_err() => return Err(error),
            // It can't be rendered any more, as a box of it that was deleted can't: its model hears why.
            Err(error) => return keep(project, &answer, &asked.call, Did::failed(&*error.message, "Couldn't render")).map(drop),
        };
        let shown = takes == render.takes && takes == asked.takes;
        let Some((on, agreed)) = on.take().filter(|_| shown) else {
            return folder.update_walk(|walk| {
                if let Some(render) = walk.walk.works.get_mut(&answer).and_then(|work| work.render.as_mut()).filter(|render| render.asks()) {
                    (render.takes, render.said) = (takes, said);
                }
            });
        };
        let with = |ask: &Ask| {
            asking(project, name, &asked.call)?;
            if chat_tools::counted(ask) != asked.takes {
                return Err(Error::new(Kind::Conflict, CHANGED, "What it would render has changed since you were asked."));
            }
            ask.takes.iter().try_for_each(|take| folder.track_job(&take.key))?;
            folder.update_walk(|walk| {
                if let Some(render) = walk.walk.works.get_mut(&answer).and_then(|work| work.render.as_mut()) {
                    render.ask.clone_from(&ask.id);
                    render.jobs = ask.takes.iter().map(|take| (take.key.clone(), take.asset.clone())).collect();
                }
            })
        };
        let runs = Runs { agreed, ..runs(render.names.clone(), render.n, on) };
        match render_scoped(api, &project.id, runs, Terms { whole: true, with: Some(&with), ..Terms::default() }).await {
            Err(Refusal(error)) if error.code == CHANGED => {}
            done => return done.map(drop).map_err(|Refusal(why)| why),
        }
    }
}

/// A person lets chat `name` go on from answer `answer`, where its work had stopped.
async fn again(api: &Arc<Api>, project: &Arc<Project>, name: &str, answer: &str, on: Vec<On>) -> Result<(), Error> {
    let lock = project.folder.lock()?;
    let version = lock.asset(name).and_then(|held| held.by_id(answer)).ok_or_else(|| chat::deleted(name))?;
    let turn = version.turn.clone().filter(|turn| turn.own().next().is_some()).ok_or_else(gone)?;
    let target = Target { any: on.is_empty(), on, hub: String::new() };
    let now = Now { work: Work { name: name.to_owned(), target, render: None }, number: version.number, turn, lets: true, done: vec![], stuck: false };
    drop(lock);
    self::on(api, project, answer, &now, true).await
}
