//! A frame found in the film of a take and kept with that take under a name (cr-580): `<Quay.robot>`, or `<Quay.2.robot>` for take 2. It's no
//! box. It stands in its take's metadata beside what was looked for, so it goes, syncs and is encrypted with the take, and in the box's next
//! take the same is looked for before anything that mentions it is made.
use api::{
    calcifer::{Run, goes::{FOUND, FRAME_FINDER, Still}},
    error::{Error, Kind},
    machine::Priority,
};
use std::{borrow::Cow, sync::Arc};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{
    CANCELED, Doc, Project, Target, Walk, assets, cannot,
    folder::{self, Asset, Folder, Lock, Version},
    format::{self, Standing},
    graph::{self, name_key},
    history, host::Host, vault, vlm_routes,
};
use crate::{api::Api, placement, vlm};

/// The key of its file in a take's metadata of it.
const PICTURE: &str = "picture";
/// The first of the two that `<after:Quay>` is sent as: the last whole frame of Quay's take that shows everybody, kept with it under this name, beside notes of what the
/// take really showed (cl-1952). The shot after the cut is written from both.
pub(super) const ENDED: &str = "as_it_ended";
/// And the frame that shows the thing that matters at its best: with it, its design stayed (3.83 of 4, 2.33 without).
pub(super) const BEST: &str = "at_its_best";
const NOTES: &str = "notes";
/// What it's there for, where that isn't what it was asked for by.
const MEANT: &str = "meant";
/// The most characters of a shot's words in that question, which takes 4,096 in all.
const MOST_WORDS: usize = 2000;
/// The most of what an earlier shot showed of its things, in the same question.
const MOST_THINGS: usize = 700;
const EVERYBODY: &str = "The last moment that shows everybody who is in it, whole or nearly so, and most of the place.";
const MATTERS: &str = "The moment that best shows the thing that matters most for the story: large, whole, sharp and uncovered. No person, and nothing that belongs to the place.";
const ASKS: &str = "You keep the continuity notes of a film. The next shot is made from your notes by somebody who hasn't seen this one. Write down what the pictures show, \
    not what the words ask for, and be concrete: numbers, colours, materials, positions. Leave out what can't be seen. \
    Thing: only the name of the one that matters most for the story, in two to four words. \
    Place: what kind of place, what stands where in it. Light: time of day, weather, where the light comes from, colours. \
    People: each by the name that the words give in angle brackets: only where they stand as the shot ends, in the last picture: left, middle or right of it, in front or behind, and beside what; \
    which way their body and face point there; each piece of clothing with its colour, \
    what they hold, what is different on them from the beginning, how they seem. Things: those that matter for the story, at most three, each with shape, material, colours and marks, \
    so that it could be drawn again, and where it is at the end. Ground, sea, walls and furniture belong to the place. Others: how many people without a name, where, what they do. \
    As it ends: who and what is where in the last picture, in two sentences.";

/// What the thing at its best is called in `notes`. The writer copies it as it stands here, so it's a name and no sentence.
fn thing_in(notes: &str) -> String {
    let name = notes.trim_start().strip_prefix("Thing:").and_then(|rest| rest.split(['.', '\n', ':']).next()).map(str::trim);
    let name = name.filter(|name| !name.is_empty() && name.chars().count() <= 40).unwrap_or("thing seen best");
    let article = name.split_once(' ').is_some_and(|(first, _)| ["the", "a", "an"].contains(&first.to_lowercase().as_str()));
    if article { name.to_owned() } else { format!("the {name}") }
}

/// `text` with each `<after:Quay>` spelled out as the frames kept of Quay's take, `<Quay.as_it_ended> <Quay.at_its_best>`. Where nothing is kept yet, as
/// Quay isn't made or nobody has looked, it's gone; and where the shot begins on a picture of its own, which those frames would pull it away from.
pub(crate) fn with_frames<'t>(doc: &Doc, lock: &Lock, stand: &[Standing], own: Option<usize>, text: &'t str) -> Cow<'t, str> {
    let after: Vec<&str> = graph::mentions(text).into_iter().filter(|inner| graph::mention(inner).is_some_and(|read| read.comes_after())).collect();
    let begun = graph::mentions(text).into_iter().filter_map(graph::mention).any(|read| read.slot_key().as_deref() == Some("first_frame"));
    after.into_iter().fold(Cow::Borrowed(text), |text, inner| {
        let of = own.and_then(|i| doc.mentioned(i, inner)).and_then(|(j, number)| Some((&doc.assets[j].name, number, take(doc, lock, stand, j, number)?.1)));
        let frames = of.into_iter().flat_map(|(name, number, version)| {
            let number = number.map_or_else(String::new, |number| format!(".{number}"));
            [ENDED, BEST].into_iter().filter(|called| !begun && version.picture(called).is_some()).map(move |called| format!("<{name}{number}.{called}> "))
        }).collect::<String>();
        let said = format!("<{inner}>");
        Cow::Owned(text.replace(&format!("{said} "), &frames).replace(&said, frames.trim_end()))
    })
}

/// In the metadata of a reference: what whoever writes H3's sections is told of it besides its description.
pub(crate) const IN_SECTIONS: &str = "in_sections";

/// Said with a whole frame that's there for `what`.
pub(crate) fn here_for(what: &str) -> String { format!("It shows this, and is here for this alone: {what}.") }

/// The line of H3's sections for `what` in the picture `key`. Without it 12 of 16 texts took the holder along or called the thing by the frame's name, with it none (cr-580).
pub(crate) fn line(what: &str, key: &str) -> String {
    format!("In subject_definitions write \"<Subject N> is {what}, shown in <{key}>\", one such line for each thing or person meant, and from there on only <Subject N>, never <{key}>.")
}

/// The same where only `what` is meant of it.
pub(crate) fn alone(what: &str, key: &str) -> String { format!("{} Nobody else in the frame is meant.", line(what, key)) }

/// Of the frame `key` that shows how the shot before ended. The people in it aren't left out: they're in this shot, too.
pub(crate) fn as_it_ended(what: &str, key: &str) -> String {
    format!("A whole frame, here for {what} alone: what stands where, the light, and where everybody stood as the last shot ended. {} The people in it are those of their own pictures, and each is there once.", line(what, key))
}

/// What was asked of the film, as `FRAME_FINDER` is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Sought {
    pub query: String,
    /// From which second on. Less than 0 is before the film's end: -2, its last two seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_s: Option<f64>,
}

impl Sought {
    pub(super) fn asks(&self) -> Map<String, Value> {
        let mut asks = Map::from_iter([("queries".to_owned(), json!([self.query]))]);
        asks.extend(self.from_s.map(|from| ("from_s".to_owned(), json!(from))));
        asks
    }
}

/// The frame that shows it: a file of the project now, its second of the film, and what is seen in it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Found {
    pub sha256: String,
    pub at_s: f64,
    pub why: String,
}

impl Version {
    fn picture_said(&self, name: &str) -> Option<&Map<String, Value>> {
        self.metadata.iter().find(|(held, said)| name_key(held) == name_key(name) && said.contains_key(PICTURE)).map(|(_, said)| said)
    }

    /// The picture kept with it as `name`.
    pub(crate) fn picture(&self, name: &str) -> Option<&String> {
        match self.picture_said(name)?.get(PICTURE)? {
            Value::String(sha256) => Some(sha256),
            _ => None,
        }
    }

    /// What the picture kept with it as `name` is there for: nobody else knows which part of a whole frame is meant.
    pub(crate) fn meant(&self, name: &str) -> Option<&str> {
        let said = self.picture_said(name)?;
        said.get(MEANT).or_else(|| said.get("query"))?.as_str()
    }

    /// What it really showed, for the shot that comes after it. None: nobody has looked yet.
    pub(crate) fn notes(&self) -> Option<&str> {
        self.metadata.get(ENDED)?.get(NOTES)?.as_str()
    }

    /// The files of all that's kept with it.
    pub(crate) fn pictures(&self) -> impl Iterator<Item = &String> {
        self.metadata.values().filter_map(|said| match said.get(PICTURE)? {
            Value::String(sha256) => Some(sha256),
            _ => None,
        })
    }
}

/// What `name` was found by, in the newest take of `held` that has it.
fn sought(held: &Asset, name: &str) -> Option<Sought> {
    let newest = held.on_record().filter(|version| version.picture(name).is_some()).max_by_key(|version| version.number)?;
    serde_json::from_value(Value::Object(newest.picture_said(name)?.clone())).ok()
}

/// What `held`'s takes have pictures by the name of, each once.
pub(super) fn names(held: &Asset) -> Vec<String> {
    let all = held.on_record().flat_map(|version| version.metadata.iter().filter(|(_, said)| said.contains_key(PICTURE)).map(|(called, _)| called.clone()));
    all.collect::<std::collections::BTreeSet<_>>().into_iter().collect()
}

/// Whether a picture can be kept as `name`: a number would be a take, and what a take has by itself has these names.
pub(super) fn can_name(name: &str) -> bool {
    let taken = ["image", "video", "audio", "file", format::TEXT, format::CLEANED, folder::UPSCALE];
    graph::is_name(name) && !name.bytes().all(|byte| byte.is_ascii_digit()) && !taken.contains(&name_key(name).as_str())
}

/// Looks in film `film` for `sought`, for somebody who waits for it, on a machine that's there: it rents none.
pub(super) async fn look(api: &Arc<Api>, project: &Arc<Project>, film: &str, sought: &Sought) -> Result<Run, Error> {
    let taking = crate::Taking::new(&api.calcifer, film);
    let began = taking.clone();
    let place = crate::enhance::Place {
        project: Some(project.id.clone()),
        on: placement::candidates(api, &placement::Work::named(Some(&project.id), &[]))?.machines,
        priority: Priority::Interactive,
        cancel: Some(vlm_routes::project_cancel_signal(api, &project.root)),
        began: Some(Box::new(move |run| began.began(run))),
        ..Default::default()
    };
    let mut asks = sought.asks();
    asks.insert("video".to_owned(), json!(film));
    let run = Host::for_project(api, &project.id).wait(&vlm::run_call_with_rent(api, place, FRAME_FINDER, asks, None, false).await?.id).await?;
    drop(project.searched.lock().expect("searched lock").replace(taking));
    Ok(run)
}

/// The last search somebody asked for goes with its film.
pub(super) fn gone(project: &Project) -> Result<(), Error> {
    let mut held = project.searched.lock().expect("searched lock");
    let its = held.as_ref().map(|taking| project.folder.reading_lock(|lock| lock.files.contains_key(taking.film()))).transpose()?;
    let goes = if its == Some(false) { held.take() } else { None };
    drop(held);
    drop(goes);
    Ok(())
}

/// The frame that search `run` found, kept in the project. Or why there's none.
pub(super) fn found(folder: &Folder, run: &Run) -> Result<Result<Found, String>, Error> {
    let first = |list: &str| run.result.as_ref()?.get(list)?.get(0).cloned();
    let why = first("why").and_then(|why| why.as_str().map(str::to_owned)).unwrap_or_default();
    let Some((_, still)) = Still::of(run).into_iter().next() else { return Ok(Err(why)) };
    let file = run.output.iter().find(|output| output.name == FOUND && output.index == still.index).and_then(|output| output.path.as_deref());
    let file = file.ok_or_else(|| Error::new(Kind::Unavailable, "found_not_here", "What was found didn't arrive here."))?;
    let sha256 = folder.keep(&vault::resolve_path(file)?)?;
    Ok(Ok(Found { sha256, at_s: first("at_s").and_then(|at| at.as_f64()).unwrap_or(0.0), why }))
}

/// Keeps `one` with take `number` of box `name`, called `called`. In place of what was kept there by that name.
pub(super) fn keep(folder: &Folder, name: &str, number: u32, called: &str, one: &Found, sought: &Sought) -> Result<(), Error> {
    let Value::Object(mut said) = json!(sought) else { unreachable!("a struct is an object") };
    said.extend([(PICTURE.to_owned(), json!(one.sha256)), ("at_s".to_owned(), json!(one.at_s)), ("why".to_owned(), json!(one.why))]);
    folder.act(|| {
        let lock = folder.lock()?;
        let version = lock.asset(name).and_then(|held| held.version(number)).ok_or_else(|| cannot(name, format!("it has no take {number} any more")))?;
        let held = version.metadata.iter().find(|(held, said)| name_key(held) == name_key(called) && said.contains_key(PICTURE));
        let (key, before) = held.map_or_else(|| (called.to_owned(), Map::new()), |(key, before)| (key.clone(), before.clone()));
        folder.update_lock(|lock| assets::set_metadata(lock, name, number, &key, said.clone()))?;
        history::metadata(folder, name, number, "take", &key, before, said);
        Ok(())
    })
}

/// The take of box `j` that a mention of it means: `number`, else the one that stands, else its newest.
fn take<'a>(doc: &Doc, lock: &'a Lock, stand: &[Standing], j: usize, number: Option<u32>) -> Option<(&'a Asset, &'a Version)> {
    let held = lock.asset(&doc.assets[j].name)?;
    let number = number.or_else(|| stand.get(j)?.version()).or_else(|| Some(held.latest_succeeded()?.number))?;
    Some((held, held.version(number)?))
}

/// The picture kept as `name` with that take.
pub(super) fn picture(doc: &Doc, lock: &Lock, stand: &[Standing], j: usize, number: Option<u32>, name: &str) -> Option<String> {
    take(doc, lock, stand, j, number)?.1.picture(name).cloned()
}

/// Said of the picture kept as `name` with that take.
pub(super) fn meant(doc: &Doc, lock: &Lock, stand: &[Standing], j: usize, number: Option<u32>, name: &str) -> Option<String> {
    take(doc, lock, stand, j, number)?.1.meant(name).map(here_for)
}

/// A picture that a box mentions of a take which hasn't got it, though an earlier take had.
pub(super) struct Owed {
    of: String,
    number: u32,
    called: String,
    film: String,
    sought: Sought,
}

/// The one that `said`, a mention of box `i`'s, means, if it's owed.
fn owes(doc: &Doc, lock: &Lock, stand: &[Standing], i: usize, said: &str) -> Option<Owed> {
    let called = graph::mention(said)?.part?;
    let (j, number) = doc.mentioned(i, said)?;
    let (held, version) = take(doc, lock, stand, j, number)?;
    if version.files.contains_key(called) || version.picture(called).is_some() { return None }
    Some(Owed { of: doc.assets[j].name.clone(), number: version.number, called: called.to_owned(), film: version.files.get("video")?.clone(), sought: sought(held, called)? })
}

/// Whether what `said` means isn't there yet, but is looked for before box `i` is made.
pub(super) fn comes(doc: &Doc, lock: &Lock, stand: &[Standing], i: usize, said: &str) -> bool {
    owes(doc, lock, stand, i, said).is_some()
}

/// What box `i` is owed.
pub(super) fn owed(doc: &Doc, lock: &Lock, stand: &[Standing], i: usize) -> Vec<Owed> {
    let mut all: Vec<Owed> = vec![];
    for said in doc.effective_mentions_of(i) {
        if let Some(one) = owes(doc, lock, stand, i, &said).filter(|one| !all.iter().any(|held| held.of == one.of && held.number == one.number && name_key(&held.called) == name_key(&one.called))) {
            all.push(one);
        }
    }
    all
}

/// What the shots before box `i` showed of their things. A later shot may show one worse: a wooden box was noted as brass, and then made of it.
fn things_before(doc: &Doc, lock: &Lock, stand: &[Standing], i: usize) -> Option<String> {
    let notes = shots_before(doc, lock, stand, i)?;
    let things = notes.split("Things:").skip(1).filter_map(|rest| rest.split("Others:").next()?.split("As it ends:").next()).map(str::trim).collect::<Vec<_>>().join(" ");
    (!things.is_empty()).then(|| things.chars().take(MOST_THINGS).collect())
}

/// A take that box `i` comes after and that nobody has looked over yet.
pub(super) struct Before {
    of: String,
    number: u32,
    film: String,
    words: String,
    things: Option<String>,
}

/// How a shot hangs on the one that `said` names: after a cut, going on from it, or beginning on its last picture. None: it only shows it.
fn hangs(said: &str) -> Option<&'static str> {
    let read = graph::mention(said)?;
    match read.slot_key()?.as_str() {
        graph::AFTER => Some("the shot before the cut"),
        "pickup" => Some("this shot goes on from it without a cut"),
        "first_frame" if read.span.is_some() => Some("this shot begins on its last picture"),
        _ => None,
    }
}

/// What the shots that box `i` comes after really showed, each under its name. None: it comes after none, or nobody has looked.
pub(crate) fn shots_before(doc: &Doc, lock: &Lock, stand: &[Standing], i: usize) -> Option<String> {
    let notes = doc.effective_mentions_of(i).iter().filter_map(|said| {
        let (hangs, (j, number)) = (hangs(said)?, doc.mentioned(i, said)?);
        let notes = take(doc, lock, stand, j, number)?.1.notes().filter(|notes| !notes.trim().is_empty())?;
        Some(format!("{} ({hangs}): {}", doc.assets[j].name, notes.trim()))
    }).collect::<Vec<_>>();
    (!notes.is_empty()).then(|| notes.join("\n\n"))
}

/// Whether somebody has looked over a take that box `i` comes after, by a cut. What goes on from a take carries its last frames with it, and keeps the
/// full text that was planned.
pub(super) fn seen(doc: &Doc, lock: &Lock, stand: &[Standing], i: usize) -> bool {
    let after = |said: &String| graph::mention(said).filter(|read| read.comes_after()).and_then(|_| doc.mentioned(i, said));
    doc.effective_mentions_of(i).iter().filter_map(after).any(|(j, number)| take(doc, lock, stand, j, number).is_some_and(|(_, version)| version.notes().is_some()))
}

/// The takes that box `i` comes after, to be looked over before it's written out.
pub(super) fn unseen(doc: &Doc, lock: &Lock, stand: &[Standing], i: usize) -> Vec<Before> {
    let mut all: Vec<Before> = vec![];
    for said in doc.effective_mentions_of(i) {
        let Some(read) = hangs(&said).and_then(|_| graph::mention(&said)) else { continue };
        // What's planned in full for a shot that goes on is sent as it stands.
        if !read.comes_after() && stand.get(i).is_some_and(|now| now.enhanced) { continue }
        let Some((j, number)) = doc.mentioned(i, &said) else { continue };
        let Some((held, version)) = take(doc, lock, stand, j, number) else { continue };
        let Some(film) = version.files.get("video").filter(|_| version.notes().is_none()) else { continue };
        let of = doc.assets[j].name.clone();
        if !all.iter().any(|one| one.of == of) {
            all.push(Before { of, number: version.number, film: film.clone(), words: held.text_of(version.number).unwrap_or_default().to_owned(), things: things_before(doc, lock, stand, j) });
        }
    }
    all
}

impl Walk {
    /// Looks over the takes that box `name` comes after, before job `job` makes it: how each ended, and what it showed. Both stay with the take.
    pub(super) async fn looks_over(&self, job: &str, name: &str, before: &[Before], target: &Target, priority: Priority) -> Result<(), Error> {
        let _one_at_a_time = tokio::select! {
            turn = self.looking.lock() => turn,
            () = self.canceled(job) => return Err(Error::new(Kind::Validation, CANCELED, "The render was canceled.")),
        };
        for Before { of, number, film, words, things } in before {
            let there = self.folder().reading_lock(|lock| lock.asset(of).and_then(|held| held.version(*number)).is_none_or(|version| version.notes().is_some()))?;
            if there { continue }
            let ended = Sought { query: EVERYBODY.into(), from_s: Some(-2.0) };
            let whom = format!("how {of} ended");
            let (last, taking) = self.searched(job, name, film, (FRAME_FINDER, ended.asks()), &whom, target, priority).await?;
            let mut whole = Sought { query: MATTERS.into(), from_s: None }.asks();
            let things = things.as_ref().map(|things| format!(" An earlier shot showed these things, and the same thing keeps its shape, material, colours and marks from there; add only what this shot changed on it: {things}")).unwrap_or_default();
            whole.insert("also".into(), json!(format!("{ASKS}{things} The words that the video was made from: {}", words.chars().take(MOST_WORDS).collect::<String>())));
            let (notes, taking_too) = self.searched(job, name, film, (FRAME_FINDER, whole), &whom, target, priority).await?;
            let best = notes.clone();
            let notes = notes.result.as_ref().and_then(|said| said.get("answer")?.as_str()).unwrap_or_default().to_owned();
            let access = vault::admit_work(&self.project).await?;
            tokio::task::block_in_place(|| {
                let _read = access.here();
                let Value::Object(mut said) = json!(ended) else { unreachable!("a struct is an object") };
                let frame = |one: Found| [(PICTURE.to_owned(), json!(one.sha256)), ("at_s".to_owned(), json!(one.at_s)), ("why".to_owned(), json!(one.why))];
                // Without such a frame the notes alone are given.
                if let Ok(one) = found(self.folder(), &last)? {
                    said.extend(frame(one));
                }
                said.extend([(NOTES.to_owned(), json!(notes)), (MEANT.to_owned(), json!("the place"))]);
                let best = found(self.folder(), &best)?.ok().map(|one| {
                    let Value::Object(mut said) = json!(Sought { query: MATTERS.into(), from_s: None }) else { unreachable!("a struct is an object") };
                    said.extend(frame(one));
                    said.insert(MEANT.to_owned(), json!(thing_in(&notes)));
                    said
                });
                self.folder().act(|| self.folder().update_lock(|lock| {
                    if let Some(best) = &best {
                        assets::set_metadata(lock, of, *number, BEST, best.clone());
                    }
                    assets::set_metadata(lock, of, *number, ENDED, said.clone());
                }))?;
                drop((taking, taking_too));
                Ok::<_, Error>(())
            })?;
        }
        Ok(())
    }

    /// Looks for what box `name` is `owed` in the takes that it mentions it of, before job `job` makes it. Then what it reads is to be read again.
    pub(super) async fn finds_again(&self, job: &str, name: &str, owed: &[Owed], target: &Target, priority: Priority) -> Result<(), Error> {
        // Another take of it may look for the same: it's looked for once.
        let _one_at_a_time = tokio::select! {
            turn = self.looking.lock() => turn,
            () = self.canceled(job) => return Err(Error::new(Kind::Validation, CANCELED, "The render was canceled.")),
        };
        for Owed { of, number, called, film, sought } in owed {
            let there = self.folder().reading_lock(|lock| lock.asset(of).and_then(|held| held.version(*number)).is_none_or(|version| version.picture(called).is_some()))?;
            if there { continue }
            let (run, taking) = self.searched(job, name, film, (FRAME_FINDER, sought.asks()), &format!("{called} in {of}"), target, priority).await?;
            let access = vault::admit_work(&self.project).await?;
            tokio::task::block_in_place(|| {
                let _read = access.here();
                let best = found(self.folder(), &run)?.map_err(|_| {
                    cannot(name, format!("nothing in take {number} of {of} shows \"{}\"", sought.query)).remedy(format!("Take <{of}.{called}> out of {name}, or keep another frame of {of} by that name."))
                })?;
                keep(self.folder(), of, *number, called, &best, sought)?;
                drop(taking);
                Ok::<_, Error>(())
            })?;
        }
        Ok(())
    }
}
