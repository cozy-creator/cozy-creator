//! A frame found in the film of a take and kept with that take under a name (cr-580): `<Quay.robot>`, or `<Quay.2.robot>` for take 2. It's no
//! box. It stands in its take's metadata beside what was looked for, so it goes, syncs and is encrypted with the take, and in the box's next
//! take the same is looked for before anything that mentions it is made.
use api::{
    calcifer::{Run, goes::{FOUND, FRAME_FINDER, Still}},
    error::{Error, Kind},
    machine::Priority,
};
use std::sync::Arc;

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

/// In the metadata of a reference: what whoever writes H3's sections is told of it besides its description.
pub(crate) const IN_SECTIONS: &str = "in_sections";

/// Said with a whole frame that's there for `what`.
pub(crate) fn here_for(what: &str) -> String { format!("It shows this, and is here for this alone: {what}.") }

/// The line of H3's sections for `what` in the picture `key`. Without it 12 of 16 texts took the holder along or called the thing by the frame's name, with it none (cr-580).
pub(crate) fn line(what: &str, key: &str) -> String {
    format!("In subject_definitions write \"<Subject N> is {what}, shown in <{key}>\", one such line for each thing or person meant, and from there on only <Subject N>, never <{key}>.")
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
        self.picture_said(name)?.get("query")?.as_str()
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

impl Walk {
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
