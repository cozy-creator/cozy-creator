//! A take's upscales (cl-1912): the same picture or clip, larger, as often as a person likes, as each comes out a little different. They lie beside
//! their take and are no takes themselves. A person picks which one stands for it; without a pick it's the take's own file.
use std::sync::Arc;

use api::{calcifer::project::{Upscale, UpscalePick}, error::{Error, Kind}};
use axum::{body::Bytes, extract::{Path, State, rejection::BytesRejection}, http::StatusCode};
use serde_json::Map;

use super::{Doc, films::changed, find, folder::{self, Folder, Lock, UPSCALE, Version}, history::{self, Took}, keyed};
use crate::api::{Api, Refusal, parse};

pub(super) fn unknown(name: &str) -> Error {
    Error::new(Kind::NotFound, "upscale_unknown", format!("{name} has no such upscale any more."))
}

/// Whether an upscale can be made of version `id` of `name`: of a take that's there, and not of an upscale.
pub(super) fn upscalable(lock: &Lock, name: &str, id: &str) -> Result<(), Error> {
    let held = lock.asset(name);
    if held.is_some_and(|held| held.upscale(id).is_some()) {
        return Err(Error::new(Kind::Usage, "upscale_of_upscale", "An upscale can't be upscaled again.").remedy("Upscale its take, to the size you want."));
    }
    match held.and_then(|held| held.by_id(id)).filter(|take| !take.is_failed()) {
        Some(_) => Ok(()),
        None => Err(Error::new(Kind::NotFound, "take_unknown", format!("{name} has no such take to upscale."))),
    }
}

/// The upscales of `take`, of box `held`, as a person sees them.
pub(super) fn listed(folder: &Folder, lock: &Lock, held: &folder::Asset, take: &Version) -> Vec<Upscale> {
    let picked = held.picked(take).map(|upscale| upscale.id.as_str());
    held.upscales(take, &lock.files).into_iter().map(|(upscale, of)| Upscale {
        id: upscale.id.clone(),
        size: of.size,
        nth: of.nth,
        picked: picked == Some(upscale.id.as_str()),
        with: upscale.with.clone(),
        seed: upscale.seed,
        created_at_ms: upscale.created_at_ms,
        execution_ms: (upscale.execution_ms > 0).then_some(upscale.execution_ms),
        run: upscale.run,
        main: super::main_file(folder, lock, upscale),
    }).collect()
}

/// `POST /v1/projects/{id}/assets/{name}/versions/{number}/upscale`: this upscale stands for the take from now on, or with none its own file.
pub(super) async fn pick(State(api): State<Arc<Api>>, Path((id, name, number)): Path<(String, String, u32)>, body: Result<Bytes, BytesRejection>) -> Result<StatusCode, Refusal> {
    let asked: UpscalePick = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let doc = Doc::load(folder).map_err(Refusal)?;
    let name = doc.assets[find(&doc, &name).map_err(Refusal)?].name.clone();
    folder.act(|| {
        let lock = folder.lock()?;
        let held = lock.asset(&name);
        let take = held.and_then(|held| held.version(number)).ok_or_else(|| Error::new(Kind::NotFound, "version_unknown", format!("{name} has no take {number}.")))?;
        if let Some(id) = &asked.id && !held.is_some_and(|held| held.films.iter().any(|film| film.id == *id && film.upscale_of.as_ref().is_some_and(|of| of.take == take.id))) {
            return Err(unknown(&name));
        }
        let before = take.metadata.get(UPSCALE).cloned().unwrap_or_default();
        let after = asked.id.as_deref().map_or_else(Map::new, folder::picking);
        if before != after {
            folder.update_lock(|lock| super::assets::set_metadata(lock, &name, number, UPSCALE, after.clone()))?;
            history::metadata(folder, &name, number, "take", UPSCALE, before, after.clone());
        }
        keyed::answering(StatusCode::NO_CONTENT, &());
        Ok(())
    }).map_err(Refusal)?;
    changed(&project, &name);
    Ok(StatusCode::NO_CONTENT)
}

/// `DELETE /v1/projects/{id}/assets/{name}/upscales/{upscale}`: as a take is discarded. Undo, "Recently deleted" and `bring_back` have it again.
pub(super) async fn discard(State(api): State<Arc<Api>>, Path((id, name, upscale)): Path<(String, String, String)>) -> Result<StatusCode, Refusal> {
    moved(&api, &id, &name, &upscale, Took::Listed, Took::Discarded)
}

/// `POST /v1/projects/{id}/assets/{name}/upscales/{upscale}`: one that was discarded is beside its take again.
pub(super) async fn bring_back(State(api): State<Arc<Api>>, Path((id, name, upscale)): Path<(String, String, String)>) -> Result<StatusCode, Refusal> {
    moved(&api, &id, &name, &upscale, Took::Discarded, Took::Listed)
}

/// After a sync, or as a project that was closed then opens: a take that another computer has deleted for good takes the upscales with it that
/// were made of it here since.
pub(super) fn follow(id: &str, folder: &Folder) -> Result<(), Error> {
    if folder.reading_lock(Lock::has_left_alone)? {
        folder.update_lock(|_| {})?;
        super::purge::due(id, super::now_ms());
    }
    Ok(())
}

fn moved(api: &Arc<Api>, id: &str, name: &str, upscale: &str, before: Took, after: Took) -> Result<StatusCode, Refusal> {
    let project = api.projects.get(api, id)?;
    let folder = &project.folder;
    let doc = Doc::load(folder).map_err(Refusal)?;
    let name = doc.assets[find(&doc, name).map_err(Refusal)?].name.clone();
    folder.act(|| {
        let lock = folder.lock()?;
        let held = lock.asset(&name).and_then(|held| Some((held, held.upscale(upscale)?)));
        let (held, version) = held.ok_or_else(|| unknown(&name))?;
        if held.films.iter().any(|film| film.id == upscale) == (before == Took::Listed) {
            folder.update_lock(|lock| {
                let held = lock.asset_mut(&name, "");
                match after {
                    Took::Listed => held.undiscard(version.number),
                    _ => held.discard(version.number),
                }
            })?;
            // As it's called now: it can have got its size with this write.
            let of = folder.reading_lock(|lock| lock.asset(&name)?.upscale(upscale)?.upscale_of.clone())?.unwrap_or_default();
            history::upscale(folder, &name, upscale, &of.size, of.nth, before, after);
        }
        keyed::answering(StatusCode::NO_CONTENT, &());
        Ok(())
    }).map_err(Refusal)?;
    changed(&project, &name);
    Ok(StatusCode::NO_CONTENT)
}
