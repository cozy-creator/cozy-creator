//! What a person does with the films of a video's shots (cl-1845): plays an older one, or deletes one. Nothing else takes a film away, and the plan
//! names none.
use std::{collections::BTreeSet, sync::Arc};

use api::error::{Error, Kind};
use axum::{Json, extract::{Path, State}, http::StatusCode};
use serde_json::Value;

use super::{Doc, Project, folder::{self, Asset, Version}, history::{self, Took}, nodes, video_timeline};
use crate::api::{Api, Refusal};

const NOUN: &str = "film";

/// Box `name` of `project` as it stands, its record, and its film `film`.
fn found(project: &Project, name: &str, film: &str) -> Result<(Doc, folder::Lock, usize, Version), Error> {
    let (doc, lock) = (Doc::load(&project.folder)?, project.folder.lock()?);
    let i = doc.find(name).ok_or_else(|| Error::new(Kind::NotFound, "asset_unknown", format!("There's no {name} in this project.")))?;
    let held = lock.asset(&doc.assets[i].name).into_iter().flat_map(|held: &Asset| &held.films).find(|held| held.id == film && held.of_shot.is_some()).cloned();
    let held = held.ok_or_else(|| Error::new(Kind::NotFound, "film_unknown", format!("{name} has no such film any more.")))?;
    Ok((doc, lock, i, held))
}

/// `GET /v1/projects/{id}/assets/{name}/films/{film}`: what it was made with, as a take read in full says it.
pub(super) async fn read(State(api): State<Arc<Api>>, Path((id, name, film)): Path<(String, String, String)>) -> Result<Json<Value>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let (_, lock, _, held) = found(&project, &name, &film).map_err(Refusal)?;
    nodes::film(&api, &project, &held, &lock).await.map(Json).map_err(Refusal)
}

pub(super) fn changed(project: &Project, name: &str) {
    project.walker.lock().expect("walker lock").readings.values_mut().for_each(|reading| reading.moved(name));
    project.asked.notify_one();
    crate::events::project_settled(&project.folder.dir);
}

/// `POST /v1/projects/{id}/assets/{name}/films/{film}`: its shot plays it from now on, whatever it was made for, until the shot says something else or
/// has a newer one.
pub(super) async fn choose(State(api): State<Arc<Api>>, Path((id, name, film)): Path<(String, String, String)>) -> Result<StatusCode, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let (doc, lock, i, held) = found(&project, &name, &film).map_err(Refusal)?;
    let name = doc.assets[i].name.clone();
    let of = held.of_shot.as_ref().expect("a film is of a shot");
    let plan = match &doc.assets[i].video_timeline { Some(plan) => video_timeline::parse(plan).map_err(Refusal)?, None => None };
    let gone = || Refusal(Error::new(Kind::Conflict, "film_shot_gone", format!("The shot that film was made for isn't in {name}'s timeline any more.")).remedy("Undo what removed the shot, then choose the film."));
    let (Some(plan), shot) = (&plan, &of.shot) else { return Err(gone()) };
    let shot = plan.shot(shot).ok_or_else(gone)?;
    if of.frames < shot.frames {
        return Err(Refusal(Error::new(Kind::Conflict, "film_too_short", "That film is shorter than its shot is now.").remedy("Shorten the shot, or render it again.")));
    }
    let order = plan.schedule().map_err(|_| Refusal(Error::new(Kind::Conflict, "timeline_dependency_cycle", "Some shots wait for each other. Undo that first.")))?.order;
    let says = video_timeline::shots_now(plan, &order, &doc, &lock, &doc.stand(&lock), i, &BTreeSet::new(), None).says.remove(&shot.id).unwrap_or_default();
    folder.update_lock(|lock| {
        let on_its_way = lock.pending.values().filter_map(|sent| sent.version.of_shot.as_ref()).map(|of| of.seq).max().unwrap_or(0);
        let held = lock.asset_mut(&name, "");
        let last = held.films.iter().filter_map(|film| film.of_shot.as_ref()).map(|of| of.seq).max().unwrap_or(0).max(on_its_way);
        if let Some(of) = held.films.iter_mut().find(|held| held.id == film).and_then(|film| film.of_shot.as_mut()) {
            of.seq = last + 1;
            of.made_for.insert(says.key(), says.clone());
        }
    }).map_err(Refusal)?;
    changed(&project, &name);
    Ok(StatusCode::NO_CONTENT)
}

/// `DELETE /v1/projects/{id}/assets/{name}/films/{film}`: as a take is discarded. Undo and "Recently deleted" bring it back.
pub(super) async fn discard(State(api): State<Arc<Api>>, Path((id, name, film)): Path<(String, String, String)>) -> Result<StatusCode, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let (doc, _, i, held) = found(&project, &name, &film).map_err(Refusal)?;
    let name = doc.assets[i].name.clone();
    folder.act(|| {
        folder.update_lock(|lock| lock.asset_mut(&name, "").discard(held.number))?;
        history::take(folder, &name, held.number, NOUN, Took::Listed, Took::Discarded);
        super::keyed::answering(StatusCode::NO_CONTENT, &());
        Ok(())
    }).map_err(Refusal)?;
    changed(&project, &name);
    Ok(StatusCode::NO_CONTENT)
}
