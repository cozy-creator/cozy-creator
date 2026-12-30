//! What was deleted from a project and is still there (cl-1860; Paul, 12-28: "deleted nodes and deleted assets go into some trash folder that we
//! can use to recover them"): boxes until their undo window ends (`purge`), and takes set aside on a box until their files are freed.
//!
//! Nothing is kept for it: the history says what was deleted, with a box's words and place, and the lock holds the files. To bring one back is an
//! edit of its own, whatever was done since, so Undo takes it back and a sync sends it.
use std::{collections::BTreeSet, sync::Arc};

use api::{
    calcifer::project::{Card, Deleted, DeletedItem, Restored},
    error::{Error, Kind},
};
use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
};

use super::{
    folder::{Asset, Folder, Lock, TOMBSTONE, Version, shown},
    format,
    graph::name_key,
    history::{self, Deletion, Gone},
    now_ms, purge, vault_sync,
    written::{Boxed, Written},
};
use crate::api::{Api, Refusal};

/// How much of a box's words a list shows.
const SHOWN: usize = 160;

/// One thing deleted that can still come back.
struct There {
    of: Deletion,
    item: DeletedItem,
}

fn held<'a>(lock: &'a Lock, back: &Boxed) -> Option<&'a Asset> {
    lock.deleted_box(&back.name, &back.id)
}

/// The box that has take `id` among those set aside, else `name`'s take `number`.
fn set_aside<'a>(lock: &'a Lock, name: &str, id: &str, number: u32) -> Option<(&'a Asset, &'a Version)> {
    let one = |held: &'a Asset| held.discarded.iter().find(|take| if id.is_empty() { take.number == number } else { take.id == id }).map(|take| (held, take));
    if id.is_empty() { lock.asset(name).and_then(one) } else { lock.assets.iter().filter(|(key, _)| !key.contains(TOMBSTONE)).find_map(|(_, held)| one(held)) }
}

/// What a person sees of a box's words.
fn words(back: &Boxed) -> Option<String> {
    let said = ["prompt", "text", "description"].iter().find_map(|field| match back.get(field)? {
        serde_json::Value::String(said) => Some(said.trim()),
        prompt => prompt.get("text")?.as_str().map(str::trim),
    })?;
    (!said.is_empty()).then(|| said.chars().take(SHOWN).collect())
}

/// Names a deletion with the takes it holds, so that what's deleted for good is what was shown.
fn shown_id(of: &Deletion, takes: usize) -> String {
    format!("{}.{takes}", of.id)
}

/// Everything deleted that's still there, newest first.
fn there(folder: &Folder, written: &Written, lock: &Lock) -> Vec<There> {
    let now = now_ms();
    let live: BTreeSet<&str> = written.boxes.iter().map(|held| held.id.as_str()).filter(|id| !id.is_empty()).collect();
    let mut seen = BTreeSet::new();
    let mut found: Vec<There> = history::deletions(folder)
        .into_iter()
        .filter_map(|of| {
            let item = match &of.gone {
                Gone::Box { back, .. } => {
                    let is_live = if back.id.is_empty() { written.find(&back.name).is_some() } else { live.contains(back.id.as_str()) };
                    let known = if back.id.is_empty() { name_key(&back.name) } else { back.id.clone() };
                    if is_live || !seen.insert(known) {
                        return None;
                    }
                    // A row that's over or emptied is of an earlier deletion: Undo brought the box back without its files, and it held none as it went again.
                    let held = held(lock, back).filter(|held| held.holds() && !held.lapsed(now));
                    // A box that held no file has no row.
                    let at_ms = held.and_then(|held| held.deleted_ms).unwrap_or(of.at_ms);
                    if at_ms + purge::window_ms() <= now {
                        return None;
                    }
                    let approved = format::approved_file(back.get("approved"), lock);
                    let file = approved.or_else(|| held.and_then(|held| held.versions.iter().rev().find_map(Version::main).cloned().or_else(|| held.held.clone())));
                    let takes = held.map_or(0, |held| held.versions.len() as u32);
                    DeletedItem { id: shown_id(&of, held.map_or(0, |held| held.on_record().count())), name: back.name.clone(), take: None, noun: None, at_ms, gone_ms: Some(at_ms + purge::window_ms()), file, takes, words: words(back) }
                }
                Gone::Take { name, id, number, noun } => {
                    let (held, take) = set_aside(lock, name, id, *number)?;
                    if !seen.insert(format!("{}#{}", name_key(&held.name), take.number)) {
                        return None;
                    }
                    let name = written.get(&held.name).map(|held| held.name.clone())?;
                    // An upscale is beside its take: while that's deleted, it comes back, or goes for good, with it.
                    let (number, noun) = match &take.upscale_of {
                        Some(of) if !held.versions.iter().any(|take| take.id == of.take) => return None,
                        Some(of) => (of.nth, format!("{} upscale", of.size)),
                        None => (shown(take.number), noun.clone()),
                    };
                    DeletedItem { id: shown_id(&of, 1), name, take: Some(number), noun: Some(noun), at_ms: of.at_ms, gone_ms: None, file: take.main().cloned(), takes: 1, words: None }
                }
            };
            Some(There { of, item })
        })
        .collect();
    found.sort_by_key(|there| std::cmp::Reverse(there.item.at_ms));
    found
}

/// The deletion that `id` named when it was listed, with what it holds now.
fn one(folder: &Folder, id: &str) -> Result<There, Error> {
    let (written, lock) = (folder.written()?, folder.lock()?);
    let named = |there: &There| id.rsplit_once('.').is_some_and(|(of, _)| of == there.of.id);
    there(folder, &written, &lock).into_iter().find(named).ok_or_else(|| Error::new(Kind::NotFound, "deleted_unknown", "That isn't among what was deleted any more: it's back, or gone for good."))
}

/// `GET /v1/projects/{id}/deleted`.
pub(super) async fn list(State(api): State<Arc<Api>>, Path(id): Path<String>) -> Result<Json<Deleted>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let (written, lock) = (project.folder.written().map_err(Refusal)?, project.folder.lock().map_err(Refusal)?);
    let synced = vault_sync::synced(&project.folder).map_err(Refusal)?;
    Ok(Json(Deleted { items: there(&project.folder, &written, &lock).into_iter().map(|there| there.item).collect(), synced }))
}

/// `POST /v1/projects/{id}/deleted/{item}`: it back, by a name of its own if another has its old one by now.
pub(super) async fn restore(State(api): State<Arc<Api>>, Path((id, item)): Path<(String, String)>) -> Result<Json<Restored>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let (folder, id) = (&project.folder, project.id.clone());
    let restored = folder.act(|| {
        let There { of, item } = one(folder, &item)?;
        let restored = match of.gone {
            Gone::Box { back, card } => {
                let mut back = history::documented(folder, back)?;
                let was = back.name.clone();
                let written = folder.written()?;
                back.name = folder.reading_lock(|lock| format::free_of(|name| written.find(name).is_some(), lock, &was))?;
                // What it hung on may be gone.
                let card = card.map(|card: Card| Card { attached_to: card.attached_to.filter(|host| written.find(host).is_some()), ..card });
                let name = back.name.clone();
                super::assets::put_back_box(&project, &id, back, card).map_err(|Refusal(why)| why)?;
                Restored { was: (name != was).then_some(was), name, take: None }
            }
            Gone::Take { .. } => {
                history::bring_take_back(&api, &project, &of.id)?;
                Restored { name: item.name, was: None, take: item.take }
            }
        };
        // Its answer is kept with it, in its transaction (cl-885).
        super::keyed::answering(StatusCode::OK, &restored);
        Ok(restored)
    });
    let restored = restored.map_err(Refusal)?;
    project.walker.lock().expect("walker lock").readings.values_mut().for_each(|reading| reading.moved(&restored.name));
    super::draft_takes::boxes_moved(&project);
    project.asked.notify_one();
    Ok(Json(restored))
}

/// `DELETE /v1/projects/{id}/deleted/{item}`: gone for good now, not when its time ends. Only as it was listed: out of the history, and the purge takes
/// its files next, but for those something else still holds.
pub(super) async fn delete(State(api): State<Arc<Api>>, Path((id, item)): Path<(String, String)>) -> Result<StatusCode, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let ended = now_ms() - purge::window_ms() - 1;
    let done = folder.act(|| {
        let There { of, item: is } = one(folder, &item)?;
        if is.id != item {
            return Err(Error::new(Kind::Conflict, "deleted_changed", format!("{} has another take since you looked, so nothing was deleted.", is.name)));
        }
        let lock = folder.lock()?;
        // A box's row waits for such a render by itself (`purge`); a take's has no box any more to be known by.
        if is.take.is_some() && lock.asset(&is.name).is_some_and(|held| purge::Used::of(folder, &lock).uses(held)) {
            return Err(Error::new(Kind::Conflict, "deleted_in_use", format!("A render that waits or runs may still read {}. Delete it once that's over.", is.name)));
        }
        let entries = history::without(folder, &of.gone)?;
        folder.update_lock(|lock| match &of.gone {
            Gone::Box { back, .. } => lock.end(&back.name, &back.id, ended),
            Gone::Take { name, id, number, .. } => {
                let number = set_aside(lock, name, id, *number).map_or(*number, |(_, take)| take.number);
                lock.end_take(&is.name, number, ended);
            }
        })?;
        Ok((entries, of.gone))
    });
    let (entries, gone) = done.map_err(Refusal)?;
    history::committed(folder, Some(entries));
    if let Gone::Box { back, .. } = &gone {
        super::draft_takes::end(&project, back);
    }
    purge::deleted(&project.id, now_ms());
    Ok(StatusCode::NO_CONTENT)
}
