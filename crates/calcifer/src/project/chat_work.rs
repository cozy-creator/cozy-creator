//! What a chat's answer calls for, done (cl-1486): Calcifer does the calls of Cozy's own functions (`functions`), one after another, and
//! asks its model on with what they did, until an answer calls none. One whose row says a person agrees first stays open until they do (`Open`), and the rest goes on. A call of any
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
        project::{Called, Made, Pickup, Runs, WorkAsks, WorkNow, WorkSay},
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
    assistant, begin,
    chat::{self, Did, Looked, Turn},
    chat_line,
    folder::{Ask, Folder, Lock, Pending, Target, Version, WalkFile},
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

/// The most calls in a row, with no take of its own landing, before a person says to go on.
const MOST: usize = 50;
/// The most calls in a row that change a Scene before a person says to go on: a film of two minutes takes 25 to 80.
const MOST_TOLD: usize = 250;
/// What a model reads after its person's no, as coding agents are told it.
pub(super) const STOP: &str = "Stop here and call nothing more: tell them in a sentence what's there now and what you'd have done, and wait for what they say.";
/// An answer whose calls are being done.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Work {
    /// The chat's box.
    pub name: String,
    /// Where its next answer is made: where this one was.
    pub target: Target,
    /// Its answer is over, or only asks again how far its takes are, and one of them wakes it (`wakes`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rests: bool,
}

/// What a call asked its person, until they answer it or it's needless. It holds nothing up: what the chat does besides goes on, and so does the talk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Open {
    pub answer: String,
    pub call: String,
    /// The chat's box, and where what it goes on with is made.
    pub name: String,
    pub target: Target,
    pub wants: Wants,
    /// What the call is given, its boxes under the names they have now.
    pub given: Value,
    /// Its boxes as they stood then (`Boxed::etag`), by id: once one is another, they're shown what would be made now before it is.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stood: BTreeMap<String, String>,
}

impl Open {
    fn is(&self, answer: &str, call: &str) -> bool {
        self.answer == answer && self.call == call
    }

    /// They're asked again by what it would do now, once they say yes.
    pub(super) fn renamed(&mut self, from: &str, to: &str) {
        let renamed = |name: &mut String| if name_key(name) == name_key(from) { to.clone_into(name) };
        renamed(&mut self.name);
        functions::renamed(&mut self.given, from, to);
        self.wants.of.values_mut().for_each(renamed);
        self.wants.takes = std::mem::take(&mut self.wants.takes).into_iter().map(|(mut name, n)| { renamed(&mut name); (name, n) }).collect();
    }
}

/// How the boxes `wants` names stand now, by id.
fn stand(folder: &Folder, wants: &Wants) -> Result<BTreeMap<String, String>, Error> {
    folder.reading_boxes(|written| written.boxes.iter().filter(|held| wants.of.contains_key(&held.id)).map(|held| (held.id.clone(), held.etag())).collect())
}

/// The open question that call `call` of answer `answer` asked, if it's still one.
fn opened(project: &Project, answer: &str, call: &str) -> Result<Option<Open>, Error> {
    Ok(project.folder.walk_now()?.walk.open.into_iter().find(|open| open.is(answer, call)))
}

/// The questions of chat `name` about any of `boxes` (by id) are needless: it asks or renders them anew.
fn needless(project: &Project, name: &str, boxes: &BTreeMap<String, String>) -> Result<(), Error> {
    let gone = |open: &Open| name_key(&open.name) == name_key(name) && open.wants.of.keys().any(|id| boxes.contains_key(id));
    if project.folder.walk_now()?.walk.open.iter().any(gone) {
        project.folder.update_walk(|walk| walk.walk.open.retain(|open| !gone(open)))?;
    }
    Ok(())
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
        Self { name: pending.asset.clone(), target, rests: false }
    }

    /// An answer that called nothing, while takes of its chat's own renders are on their way.
    pub(super) fn resting(pending: &Pending, run: &Run) -> Self {
        Self { rests: true, ..Self::of(pending, run) }
    }

    pub(super) fn renamed(&mut self, from: &str, to: &str) {
        if name_key(&self.name) == name_key(from) {
            to.clone_into(&mut self.name);
        }
    }
}

/// What each chat is doing now, by name key.
pub(super) fn works_now(walk: &WalkFile) -> HashMap<String, Vec<WorkNow>> {
    let mut now: HashMap<String, Vec<WorkNow>> = HashMap::new();
    let mut is = |name: &str, work: WorkNow| now.entry(name_key(name)).or_default().push(work);
    walk.walk.works.iter().for_each(|(answer, work)| is(&work.name, WorkNow { answer: answer.clone(), asks: None, renders: work.rests }));
    walk.walk.open.iter().for_each(|Open { answer, call, name, wants: Wants { what, takes, .. }, .. }| {
        is(name, WorkNow { answer: answer.clone(), asks: Some(WorkAsks { call: call.clone(), what: what.clone(), takes: takes.clone() }), renders: false });
    });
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
            chat_line::go_on(&api, &project);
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
    /// How many of them since it was last told of a take of its own, and how many more that changed a Scene.
    since: usize,
    told: usize,
    /// Neither this answer nor the one before did anything new.
    stuck: bool,
}

/// Whether `call` changed a Scene. What it did stands there, and the same once more is another step: in the next shot somebody takes the cup again.
fn tells(call: &Called, did: &Did) -> bool {
    !did.failed && !did.made.is_empty() && functions::tells_scene(&call.name)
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
    let done = line.iter().flat_map(|(_, turn)| turn.own().filter_map(|call| Some((call.name.clone(), given(call), turn.did.get(&call.id)?.output.clone())))).collect();
    let told = line.iter().position(|(_, turn)| !turn.landed.is_empty()).map_or(line.len(), |at| at + 1);
    let since = line[..told].iter().flat_map(|(_, turn)| turn.own().filter_map(|call| Some((call, turn.did.get(&call.id)?))));
    let (changed, since): (Vec<_>, Vec<_>) = since.partition(|(call, did)| tells(call, did));
    Ok(Some(Now {
        number: version.number,
        done,
        since: since.len(),
        told: changed.len(),
        stuck: line.len() > 1 && line[..2].iter().all(|(_, turn)| turn.idle()),
        turn: turn.clone(),
        work,
    }))
}

/// The turn of answer `answer` of box `name`, to say what its calls did.
pub(super) fn turn_of<'a>(lock: &'a mut Lock, name: &str, answer: &str) -> Option<&'a mut Turn> {
    lock.assets.get_mut(&name_key(name))?.versions.iter_mut().find(|version| version.id == answer)?.turn.as_mut()
}

/// The renders that the talk of chat `name` up to answer `answer` began, as far as its model wasn't told of them.
fn begun(lock: &Lock, name: &str, answer: &str) -> Vec<chat::Begun> {
    lock.asset(name).and_then(|held| Some(chat::begun(&chat::line(held, held.by_id(answer)?).0))).unwrap_or_default()
}

/// Whether take `take` is still being made, waits, or has its file on the way here.
fn goes(lock: &Lock, take: &str) -> bool {
    lock.walk.runs.values().flatten().any(|coming| coming.id == take) || lock.walk.asks.iter().flat_map(|ask| &ask.takes).any(|asked| asked.key == take) || lock.pending.iter().any(|(key, pending)| pending.job_of(key) == take)
}

/// Whether answer `version` of chat `name`, which calls nothing, is woken once a take is over.
pub(super) fn rests(lock: &Lock, name: &str, version: &Version) -> bool {
    let over = version.is_failed() || version.stopped() || version.turn.as_ref().is_none_or(|turn| !turn.ended.is_empty());
    !over && lock.asset(name).is_some_and(|held| !chat::begun(&chat::line(held, version).0).is_empty())
}

/// Whether what is over by now wakes the chat that rests at answer `answer`: the first take of a render, so that the others can still be stopped, or
/// the last of them. Between those it isn't woken: on one card each waking has the models change places. Where they fit beside each other every take
/// could, and this is where that would be told apart.
fn wakes(project: &Project, name: &str, answer: &str) -> Result<bool, Error> {
    let lock = project.folder.lock()?;
    Ok(begun(&lock, name, answer).iter().any(|render| {
        let going = render.takes.iter().filter(|(take, ..)| goes(&lock, take)).count();
        going < render.takes.len() && (!render.told || going == 0)
    }))
}

/// What has become of the renders of a chat's own since its model was last told.
#[derive(Default)]
pub(super) struct Landed {
    pub takes: Vec<String>,
    /// Those of them that its person stopped.
    pub stopped: Vec<Made>,
    /// A sentence for each.
    said: Vec<String>,
}

impl Landed {
    /// What its model reads of it all, with its next step. `asked`: its person writes with that, so it waits for no word of theirs.
    pub(super) fn told(&self, asked: bool) -> String {
        let stop = (!asked && !self.stopped.is_empty()).then_some(STOP);
        let said: Vec<&str> = self.said.iter().map(String::as_str).chain(stop).collect();
        if said.is_empty() { String::new() } else { format!("[{}]", said.join(" ")) }
    }
}

/// The same, in the talk of chat `name` up to answer `after`. `asked`: its person writes now. Without that it's told once it's through with what they wrote
/// last: told in the middle, it turned to the take and left their question without an answer.
pub(super) fn landed(project: &Arc<Project>, lock: &Lock, name: &str, after: &str, asked: bool) -> Result<Landed, Error> {
    let works = || lock.asset(name).and_then(|held| held.by_id(after)?.turn.as_ref()).is_some_and(Turn::meanwhile);
    if !asked && works() {
        return Ok(Landed::default());
    }
    let over: Vec<_> = begun(lock, name, after).into_iter().flat_map(|render| render.takes).filter(|(take, ..)| !goes(lock, take)).collect();
    if over.is_empty() {
        return Ok(Landed::default());
    }
    let (mut said, stopped) = functions::became(project, &over)?;
    said.dedup();
    Ok(Landed { takes: over.into_iter().map(|(take, ..)| take).collect(), stopped, said })
}

/// Whether answer `answer` is over and only takes are on their way: what its person writes is asked then, and they go on.
pub(super) fn rests_at(lock: &Lock, answer: &str) -> bool {
    lock.walk.works.get(answer).is_some_and(|work| work.rests)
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
    if now.work.rests && !wakes(project, &now.work.name, answer)? {
        return Ok(false);
    }
    if now.since >= MOST && !now.work.rests {
        return ended(project, answer, &format!("you had done {MOST} things in a row"), &format!("It did {MOST} things in a row, so it stopped."));
    }
    if now.told >= MOST_TOLD {
        return ended(project, answer, &format!("you had changed the Scene {MOST_TOLD} times"), &format!("It changed the Scene {MOST_TOLD} times, so it stopped."));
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
        let again = !tells(call, &did) && now.done.iter().any(|(name, was, output)| *name == call.name && *output == did.output && *was == given(call));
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
    if let Some(shows) = doing.shows()
        && !sees(api, project, name, shows).await?
    {
        let said = format!("{} is {} {}, which your model can't take.", shows.name, if matches!(&*shows.kind, "image" | "audio") { "an" } else { "a" }, shows.kind);
        return failed(&Error::new(Kind::Validation, "function_call", said));
    }
    if functions::asks(&call.name) {
        let wants = doing.asks.clone().unwrap_or_else(|| Wants { what: functions::meant(&call.name, &arguments), ..Wants::default() });
        needless(project, name, &wants.of)?;
        // Their no stands until they write again.
        if wants.of.values().any(|name| refused.contains(&(call.name.clone(), name_key(name)))) {
            let output = format!("Not done: the person said no to this: {}. They weren't asked again. {STOP}", wants.what);
            return keep(project, answer, &call.id, did(Did::failed(output, "Not asked again: you said no"))).map(|_| true);
        }
        // After a no, nothing starts without a yes until they write again.
        if refused.is_empty() && assistant::unasked(api, project, name, answer, &wants)? {
            return match done(api, project, name, answer, call, doing, None, &did).await {
                // Planned otherwise by now: it's worked out again.
                Err(error) if matches!(&*error.code, functions::CHANGED | super::PLAN_CHANGED) => Err(Error::new(Kind::Conflict, RACED, error.message.clone())),
                Err(error) if error.code == GONE => Ok(true),
                Err(error) if passes(&error) => Err(error),
                Err(error) => failed(&error),
                Ok(()) => Ok(true),
            };
        }
        let open = Open { answer: answer.to_owned(), call: call.id.clone(), name: name.clone(), target: now.work.target.clone(), stood: stand(&project.folder, &wants)?, given: functions::whatever_goes(given(call)), wants };
        let output = format!("The person is asked first, by a card with Render and Don't: {}. It starts once they say yes. Go on with what doesn't need it.", open.wants.what);
        project.folder.act(|| {
            if keep(project, answer, &call.id, did(Did { output, ..Did::default() }))? {
                project.folder.update_walk(|walk| walk.walk.open.push(open.clone()))?;
            }
            Ok(())
        })?;
        return Ok(true);
    }
    let left = match doing.leaves_out() {
        Some(names) => match left_out(api, project, name, &known, names).await {
            Ok(left) => left,
            Err(error) if passes(&error) => return Err(error),
            Err(error) => return failed(&error),
        },
        None => None,
    };
    let did = |mut done: Did| {
        if let Some((said, output)) = &left {
            if call.name == "cancel_render" && done.made.is_empty() {
                (done.said, done.output) = (said.clone(), String::new());
            }
            done.output = [done.output.as_str(), output].into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join("\n");
        }
        did(done)
    };
    match done(api, project, name, answer, call, doing, None, &did).await {
        Err(error) if error.code == GONE => {}
        Err(error) if passes(&error) => return Err(error),
        Err(error) => return failed(&error),
        Ok(()) => {}
    }
    Ok(true)
}

/// Boxes `names` are taken out of what chat `name` has asked its person and they haven't answered: what's said of it, to them and to the model. Without
/// that the question stayed as it was, and the chat took the others for being rendered.
async fn left_out(api: &Arc<Api>, project: &Arc<Project>, name: &str, known: &Known, names: &[String]) -> Result<Option<(String, String)>, Error> {
    let (mut out, mut still) = (BTreeSet::new(), vec![]);
    for open in project.folder.walk_now()?.walk.open.into_iter().filter(|open| name_key(&open.name) == name_key(name)) {
        let gone: Vec<&String> = open.wants.of.values().filter(|of| names.contains(of)).collect();
        if gone.is_empty() {
            continue;
        }
        let rest = if gone.len() == open.wants.of.len() { None } else { functions::without(project, &open.given, names)? };
        if rest.is_none() && gone.len() < open.wants.of.len() {
            still.push(open.wants.what.clone());
            continue;
        }
        let asks = match rest {
            Some(given) => functions::doing(&At { api, project, by: By::Chat(name, known) }, "render", &given).await?.asks.map(|wants| Ok::<_, Error>((stand(&project.folder, &wants)?, wants, given))).transpose()?,
            None => None,
        };
        let changed = project.folder.act(|| {
            if opened(project, &open.answer, &open.call)?.as_ref() != Some(&open) {
                return Ok(false);
            }
            let Some((stood, wants, given)) = &asks else {
                return keep(project, &open.answer, &open.call, Did::failed("Not done: it was left out before the person had said yes.", "Left out"));
            };
            project.folder.update_walk(|walk| {
                if let Some(held) = walk.walk.open.iter_mut().find(|held| held.is(&open.answer, &open.call)) {
                    (held.stood, held.wants, held.given) = (stood.clone(), wants.clone(), given.clone());
                }
            })?;
            Ok(true)
        })?;
        if !changed {
            return Err(Error::new(Kind::Conflict, RACED, "What it asks has changed meanwhile."));
        }
        out.extend(gone.into_iter().cloned());
        still.extend(asks.map(|(_, wants, _)| wants.what));
    }
    if out.is_empty() && still.is_empty() {
        return Ok(None);
    }
    let of = history::listing(&out.iter().map(String::as_str).collect::<Vec<_>>());
    let gone = (!out.is_empty()).then(|| format!("Left out of what the person is asked: {of}."));
    let waits = (!still.is_empty()).then(|| format!("They're still asked: {}. Nothing of that is being rendered before they say yes.", still.join("; ")));
    Ok(Some((if out.is_empty() { String::new() } else { format!("Left out {of}") }, gone.into_iter().chain(waits).collect::<Vec<_>>().join(" "))))
}

/// `doing` done, for call `call` of answer `answer`, under its chat's name, and what it came to kept with it. `goes`: its person agreed.
async fn done(api: &Arc<Api>, project: &Arc<Project>, name: &str, answer: &str, call: &Called, doing: functions::Doing, goes: Option<Goes>, did: &(dyn Fn(Did) -> Did + Send + Sync)) -> Result<(), Error> {
    let agreed = goes.is_some();
    let wanted = || if owed(project, answer, call, agreed)? { Ok(()) } else { Err(gone()) };
    let came = |came: Came| match came {
        Came::Did(done) => {
            // Those of its own that it stopped are told no more.
            if call.name == "cancel_render" {
                let own: BTreeSet<String> = begun(&project.folder.lock()?, name, answer).into_iter().flat_map(|render| render.takes).map(|(take, ..)| take).collect();
                done.made.iter().flat_map(|made| &made.takes).filter(|take| own.contains(*take)).try_for_each(|take| project.folder.untrack_job(take))?;
            }
            keep(project, answer, &call.id, did(done)).map(drop)
        }
        Came::Started(started) => on_their_way(project, name, answer, &call.id, &started, opened(project, answer, &call.id)?),
    };
    let kept = Kept { wanted: &wanted, came: &came, asked: None };
    if doing.undoes() {
        return doing.done(api, project, Goes::default(), kept).await;
    }
    history::as_chat(name, edit_of(project, name, answer)?, doing.done(api, project, goes.unwrap_or_default(), kept)).await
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

/// What a model reads of a render that's on its way, or it asks about it again and again, and its person's next message waits (cl-1947).
pub(super) const TOLD: &str = "cancel_render stops them. You're told when the first is there, and when all are: don't wait for that, and don't ask how far they are.";

/// The takes of `started` are on their way: the call is answered with that at once, and its chat goes on. `later`: its person said yes to a question that
/// had stayed open, and the chat, at rest by now, is woken as by any other render of its own.
fn on_their_way(project: &Project, name: &str, answer: &str, call: &str, started: &Started, later: Option<Open>) -> Result<(), Error> {
    let made = functions::makes(&project.folder, started)?;
    if made.is_empty() {
        let output = if started.said.is_empty() { "Nothing to render: it's all there.".to_owned() } else { started.said.join("\n") };
        return keep(project, answer, call, Did { output, said: "Nothing to render".into(), ..Did::default() }).map(drop);
    }
    let each = made.iter().map(|made| if made.takes.len() > 1 { format!("{} ({} takes)", made.name, made.takes.len()) } else { made.name.clone() }).collect::<Vec<_>>().join(", ");
    let of = history::listing(&made.iter().map(|made| made.name.as_str()).collect::<Vec<_>>());
    let yes = if later.is_some() { "The person said yes to this. " } else { "" };
    let output = std::iter::once(format!("{yes}On their way: {each}. {TOLD}")).chain(started.said.iter().cloned()).collect::<Vec<_>>().join("\n");
    keep(project, answer, call, Did { output, said: format!("Rendering {of}"), made, later: true, ..Did::default() })?;
    let Some(open) = later else { return Ok(()) };
    let last = chat_line::come_to(&project.folder.lock()?, name, answer, false);
    let rests = |lock: &Lock| lock.asset(name).and_then(|held| held.by_id(&last)).is_some_and(|version| rests(lock, name, version));
    if !chat_line::going(&project.folder.lock()?, &last) && project.folder.reading_lock(rests)? {
        let work = Work { name: open.name, target: open.target, rests: true };
        project.folder.update_walk(|walk| drop(walk.walk.works.insert(last, work)))?;
    }
    Ok(())
}

/// What names the edits done for the messages before the one answer `answer` belongs to, and what its person has said no to since they wrote: each
/// function, with a box by its key.
fn learned(project: &Project, name: &str, answer: &str) -> Result<(Known, BTreeSet<(String, String)>), Error> {
    project.folder.reading_lock(|lock| {
        let line = lock.asset(name).and_then(|held| Some(chat::line(held, held.by_id(answer)?).0)).unwrap_or_default();
        let known = Known(line.iter().filter(|(_, turn)| turn.asks()).skip(1).map(|(version, _)| format!("chat:{}", version.id)).collect());
        let since = line.iter().position(|(_, turn)| turn.asks()).map_or(line.len(), |at| at + 1);
        let refused = line[..since].iter().flat_map(|(_, turn)| turn.own().filter_map(|call| Some((call, turn.did.get(&call.id)?))));
        // What they stopped is a no as well.
        let stopped = line[..since].iter().filter(|(_, turn)| !turn.asks()).flat_map(|(_, turn)| turn.stopped.iter().map(|made| ("render".to_owned(), name_key(&made.name))));
        (known, refused.flat_map(|(call, did)| did.refused.iter().map(|name| (call.name.clone(), name_key(name)))).chain(stopped).collect())
    })
}

/// Whether the model of chat `name` can be given `file`.
async fn sees(api: &Arc<Api>, project: &Arc<Project>, name: &str, file: &Looked) -> Result<bool, Error> {
    let tool = project.folder.reading_boxes(|written| written.get(name).and_then(|held| held.get("tool")?.as_str().map(str::to_owned)))?;
    let tool = toolbox::tool_of(api, &tool.unwrap_or_default(), &project.folder.dir).await?;
    let prompt = tool.fields.iter().find(|field| field.ty == FieldType::Prompt && !field.hidden);
    Ok(prompt.is_some_and(|prompt| prompt.takes.as_ref().is_none_or(|takes| takes.iter().any(|takes| *takes == file.kind || takes == "file"))))
}

/// Whether answer `answer` still owes `call`, as the write it's asked in finds it. `asked`: its person was asked, and hasn't answered.
fn owed(project: &Project, answer: &str, call: &Called, asked: bool) -> Result<bool, Error> {
    if asked {
        return Ok(opened(project, answer, &call.id)?.is_some());
    }
    let Some(work) = project.folder.walk_now()?.walk.works.remove(answer).filter(|work| !work.rests) else { return Ok(false) };
    project.folder.reading_lock(|lock| {
        let turn = lock.asset(&work.name).and_then(|held| held.by_id(answer)?.turn.as_ref());
        turn.is_some_and(|turn| !turn.did.contains_key(&call.id))
    })
}

/// `did` kept as what call `call` of answer `answer` did, if that's still owed.
fn keep(project: &Project, answer: &str, call: &str, did: Did) -> Result<bool, Error> {
    project.folder.act(|| {
        if let Some(open) = opened(project, answer, call)? {
            project.folder.update_walk(|walk| walk.walk.open.retain(|open| !open.is(answer, call)))?;
            project.folder.update_lock(|lock| if let Some(turn) = turn_of(lock, &open.name, answer) { turn.did.insert(call.to_owned(), did); })?;
            return Ok(true);
        }
        let Some(name) = project.folder.walk_now()?.walk.works.remove(answer).map(|work| work.name) else { return Ok(false) };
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
    // Nothing new to do while takes of its own are on their way: it asks how far they are. It rests, and they wake it.
    if now.turn.idle() && !now.work.rests && !begun(&project.folder.lock()?, &now.work.name, answer).is_empty() {
        project.folder.update_walk(|walk| if let Some(work) = walk.walk.works.get_mut(answer) { work.rests = true; })?;
        return Ok(true);
    }
    if now.stuck && !now.work.rests {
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
    let how = Terms { goes_on: Some(again.is_some()), with: Some(&with), ..Terms::default() };
    let plan = planned(api, &project.id, asked, &how).await.map_err(|Refusal(why)| why)?;
    begin(api, plan, &how).map(drop).map_err(|Refusal(why)| why)
}

/// `Runs` of `names`, `n` takes each, on `on`, and nothing else said.
pub(super) fn runs(names: Vec<String>, n: u32, on: Vec<On>) -> Runs {
    Runs { names, n, on, hub: String::new(), approve: false, join: false, pickup: None, question: None, pasted: vec![], character_look: None, video_shot: None, video_span: None, video_makes: None, returned: vec![], seeds: vec![], takes: vec![], gpus: None, agreed: None, rewriter: None, no_enhance: false, downloads: false, unattended: false, with: None, draft: None }
}

/// Answer `answer`'s work ends here: what's undone isn't done, as its model reads by `why`, and a person reads `said`.
fn ended(project: &Project, answer: &str, why: &str, said: &str) -> Result<bool, Error> {
    halted(&project.folder, answer, why, said)?;
    crate::events::project_settled(&project.folder.dir);
    Ok(false)
}

/// No more is done of what answer `answer` calls for, as its model reads by `why` and a person by `said`, if there's anything to say to
/// them. A render goes on, as any they ask for does; one of the assistant's is stopped with it when they stop it (`started`).
pub(super) fn halted(folder: &Folder, answer: &str, why: &str, said: &str) -> Result<(), Error> {
    folder.act(|| {
        let Some(work) = folder.walk_now()?.walk.works.remove(answer) else { return Ok(()) };
        folder.update_lock(|lock| {
            lock.walk.works.remove(answer);
            // Its person wrote something else: it had said all it had to.
            if said.is_empty() && work.rests {
                return;
            }
            if let Some(turn) = turn_of(lock, &work.name, answer) {
                turn.halted(why, said);
            }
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
        folder.update_walk(|walk| walk.pending.iter_mut().filter(|(key, pending)| making(key, pending)).for_each(|(_, pending)| pending.stopped = true))?;
    }
    let asked = before.walk.asks.iter().flat_map(|ask| &ask.takes).filter(|take| wanted(&take.asset, &take.key)).filter_map(|take| Some((&take.asset, take.chat.as_ref()?.after.as_ref()?, take.chat.as_ref()?.asks)));
    let sent = before.pending.iter().filter(|(key, pending)| making(key, pending)).filter_map(|(_, pending)| Some((&pending.asset, pending.version.turn.as_ref()?.after.as_ref()?, pending.version.turn.as_ref()?.asks())));
    let from: Vec<_> = asked.chain(sent).collect();
    // What their message asked them goes with it, whichever of its answers did; what an earlier one asked stays.
    let works = walk.walk.works.iter().filter(|(answer, work)| wanted(&work.name, answer)).map(|(answer, work)| (&work.name, answer));
    let mut over = BTreeSet::new();
    for (name, answer) in works.chain(from.iter().filter(|(.., asks)| !asks).map(|(name, answer, _)| (*name, *answer))) {
        let Some(line) = before.asset(name).and_then(|held| Some(chat::line(held, held.by_id(answer)?).0)) else { continue };
        over.extend(of_message(&line).iter().map(|(version, _)| version.id.clone()));
    }
    let asks: Vec<&Open> = walk.walk.open.iter().filter(|open| over.contains(&open.answer) || wanted(&open.name, &open.answer)).collect();
    if !asks.is_empty() {
        folder.update_walk(|walk| walk.walk.open.retain(|open| !asks.contains(&open)))?;
    }
    let ended = ends(folder, before, wanted)?;
    if from.is_empty() && asks.is_empty() && ended.is_empty() {
        return Ok(());
    }
    folder.update_lock(|lock| {
        for (name, answer, made) in &ended {
            if let Some(turn) = turn_of(lock, name, answer) {
                turn.stopped.extend(made.iter().cloned());
            }
        }
        for open in &asks {
            if let Some(turn) = turn_of(lock, &open.name, &open.answer) {
                turn.did.insert(open.call.clone(), Did::failed(format!("Not done: {}.", STOPPED.0), "Not done"));
            }
        }
        from.into_iter().for_each(|(name, answer, _)| stopped_after(lock, name, answer));
    })
}

/// One going on from answer `answer` of chat `name` was stopped before it said anything: `answer` offers that again.
pub(super) fn stopped_after(lock: &mut Lock, name: &str, answer: &str) {
    if let Some(turn) = turn_of(lock, name, answer).filter(|turn| turn.own().next().is_some()) {
        STOPPED.1.clone_into(&mut turn.ended);
    }
}

/// What Stop ends of the assistant's renders, where another chat leaves what its person agreed to: for each answer that `wanted` names, or that what's being
/// made goes on from, the takes on their way that it began for the message it belongs to. Resting beside them it has nothing else to stop, so then it's all
/// of its talk's.
fn ends(folder: &Folder, lock: &Lock, wanted: &dyn Fn(&str, &str) -> bool) -> Result<Vec<(String, String, Vec<Made>)>, Error> {
    let works = lock.walk.works.iter().filter(|(answer, work)| wanted(&work.name, answer)).map(|(answer, work)| (&work.name, answer, work.rests));
    // A message's own answer has begun nothing yet: what's on its way is an earlier one's.
    let asked = lock.walk.asks.iter().flat_map(|ask| &ask.takes).filter(|take| wanted(&take.asset, &take.key)).filter_map(|take| Some((&take.asset, take.chat.as_ref().filter(|next| !next.asks)?.after.as_ref()?, false)));
    let sent = lock.pending.iter().filter(|(key, pending)| wanted(&pending.asset, pending.job_of(key))).filter_map(|(_, pending)| Some((&pending.asset, pending.version.turn.as_ref().filter(|turn| !turn.asks())?.after.as_ref()?, false)));
    let mut ends = vec![];
    for (name, answer, rests) in works.chain(asked).chain(sent) {
        if !assistant::is(folder, name)? {
            continue;
        }
        let Some(line) = lock.asset(name).and_then(|held| Some(chat::line(held, held.by_id(answer)?).0)) else { continue };
        let own = if rests { &line[..] } else { of_message(&line) };
        let takes = chat::begun(own).into_iter().flat_map(|render| render.takes).filter(|(take, ..)| goes(lock, take));
        ends.push((name.clone(), answer.clone(), takes.map(|(take, box_id, name)| Made { box_id, name, takes: vec![take] }).collect()));
    }
    Ok(ends)
}

/// Those of `line`, newest first, that belong to what its person wrote last.
fn of_message<'a, 'b>(line: &'b [(&'a Version, &'a Turn)]) -> &'b [(&'a Version, &'a Turn)] {
    &line[..line.iter().position(|(_, turn)| turn.asks()).map_or(line.len(), |at| at + 1)]
}

/// The same takes, by id.
pub(super) fn started(folder: &Folder, lock: &Lock, wanted: &dyn Fn(&str, &str) -> bool) -> Result<Vec<String>, Error> {
    Ok(ends(folder, lock, wanted)?.into_iter().flat_map(|(.., made)| made).flat_map(|made| made.takes).collect())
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
        WorkSay::Agree { answer, asked, on, gpus, agreed } => agree(&api, &project, &name, &answer, &asked, Goes { on, gpus, agreed, receipt: false }).await.map_err(Refusal)?,
        WorkSay::Refuse { answer, call } => {
            let (_, Open { wants, .. }) = asking(&project, &name, &answer, &call).map_err(Refusal)?;
            let output = format!("Not done: the person said no to this: {}. {STOP}", wants.what);
            let did = Did { refused: wants.of.into_values().collect(), ..Did::failed(output, "You said no") };
            if !keep(&project, &answer, &call, did).map_err(Refusal)? {
                return Err(Refusal(gone()));
            }
        }
        WorkSay::GoOn { answer, on } => again(&api, &project, &name, &answer, on, since).await.map_err(Refusal)?,
    }
    crate::events::project_settled(&project.folder.dir);
    go_on(&api, &project);
    let walk = project.folder.walk_now().map_err(Refusal)?;
    Ok(Json(works_now(&walk).remove(&name_key(&name)).unwrap_or_default()))
}

/// Call `call` of answer `answer` of chat `name`, and what it asked, which a person hasn't answered.
fn asking(project: &Project, name: &str, answer: &str, call: &str) -> Result<(Called, Open), Error> {
    let open = opened(project, answer, call)?.filter(|open| name_key(&open.name) == name_key(name)).ok_or_else(gone)?;
    let called = project.folder.reading_lock(|lock| {
        lock.asset(name).and_then(|held| held.by_id(answer)?.turn.as_ref()?.own().find(|own| own.id == call).cloned())
    })?;
    Ok((called.ok_or_else(gone)?, open))
}

/// Its person is asked again, as it would do `wants` by now.
fn asks_again(project: &Project, answer: &str, call: &str, wants: &Wants) -> Result<(), Error> {
    let stood = stand(&project.folder, wants)?;
    project.folder.update_walk(|walk| {
        if let Some(open) = walk.walk.open.iter_mut().find(|open| open.is(answer, call)) {
            (open.wants, open.stood) = (wants.clone(), stood.clone());
        }
    })
}

/// A person's yes to what a call `asked`, as they were shown it. What it would do by now is worked out again, and if that's anything else
/// they're asked again: nothing is done that they weren't shown.
async fn agree(api: &Arc<Api>, project: &Arc<Project>, name: &str, answer: &str, asked: &WorkAsks, goes: Goes) -> Result<(), Error> {
    let mut goes = Some(goes);
    loop {
        let (call, Open { wants: was, given, stood, .. }) = asking(project, name, answer, &asked.call)?;
        let (known, _) = learned(project, name, answer)?;
        let couldnt = |error: &Error| keep(project, answer, &call.id, Did::failed(functions::failed(&call.name, error), format!("Couldn't {}", functions::meant(&call.name, &given)))).map(drop);
        let doing = match functions::doing(&At { api, project, by: By::Chat(name, &known) }, &call.name, &given).await {
            Ok(doing) => doing,
            Err(error) if passes(&error) || vault::closes(project).await => return Err(error),
            // It can't be done any more, as a box of it that was deleted can't be rendered: its model hears why.
            Err(error) => return couldnt(&error),
        };
        let wants = doing.asks.clone().unwrap_or_else(|| Wants { what: functions::meant(&call.name, &given), ..Wants::default() });
        let shown = stand(&project.folder, &wants)? == stood && wants == was && (&wants.what, &wants.takes) == (&asked.what, &asked.takes);
        let Some(goes) = goes.take().filter(|_| shown) else {
            return asks_again(project, answer, &call.id, &wants);
        };
        match done(api, project, name, answer, &call, doing, Some(goes), &|did| did).await {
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
    let turn = version.turn.clone().filter(|turn| turn.own().next().is_some() || !turn.ended.is_empty()).ok_or_else(gone)?;
    let target = Target { any: on.is_empty(), on, hub: String::new() };
    let now = Now { work: Work { name: name.to_owned(), target, rests: false }, number: version.number, turn, done: vec![], since: 0, told: 0, stuck: false };
    drop(lock);
    self::on(api, project, answer, &now, Some(since)).await
}
