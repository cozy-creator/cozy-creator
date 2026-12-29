//! A box's drafts: what its next takes would be made of. In the project's own `project.db`, beside what's unseen, by box id, so a rename
//! keeps them. They stay on this computer: no part of what a sync sends.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use api::{
    calcifer::project::{Draft, Drafts},
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
};
use rusqlite::{Connection, Transaction, params};

use super::{Folder, Project, purge, unseen::{id_of, key_of}, written::Boxed};
use crate::{
    api::{Api, Refusal, parse},
    store,
};

pub(super) type Kept = BTreeMap<String, Drafts>;

/// Newer than any before it, a restart's too: by it a page tells which of two answers came later.
fn rev() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let next = |last: u64| last.max(super::now_ms() as u64 - 1) + 1;
    LAST.try_update(Ordering::SeqCst, Ordering::SeqCst, |last| Some(next(last))).map_or(0, next)
}

fn unavailable() -> Error {
    Error::new(Kind::Unavailable, "project_drafts", "Cozy couldn't read or save this project's drafts.")
}

/// The drafts of box `held`, or of every box, newest first. One whose record can't be read is left out, and stays kept.
fn rows(conn: &Connection, held: Option<&str>) -> store::Result<BTreeMap<String, Vec<Draft>>> {
    let mut statement = conn.prepare("SELECT box, id, number, at_ms, active, record FROM project_drafts WHERE ?1 IS NULL OR box = ?1 ORDER BY at_ms DESC, number DESC")?;
    let mut found: BTreeMap<String, Vec<Draft>> = BTreeMap::new();
    let mut read = statement.query([held])?;
    while let Some(row) = read.next()? {
        let id: String = row.get(1)?;
        let (tool, mut fields): (Option<String>, serde_json::Map<String, serde_json::Value>) = match serde_json::from_str(&row.get::<_, String>(5)?) {
            Ok(record) => record,
            Err(error) => {
                tracing::warn!(draft = %id, "a box's draft can't be read, so it isn't shown: {}", super::unparsed(&error));
                continue;
            }
        };
        super::video_timeline::upgrade_fields_map(&mut fields);
        let draft = Draft { id, number: row.get(2)?, at_ms: row.get(3)?, active: row.get(4)?, tool, fields };
        found.entry(row.get(0)?).or_default().push(draft);
    }
    Ok(found)
}

pub(super) fn read(folder: &Folder) -> Result<Kept, Error> {
    let found = folder.journal_read(|conn| rows(conn, None)).map_err(|_| unavailable())?;
    Ok(found.into_iter().map(|(held, takes)| (held, Drafts { rev: rev(), takes })).collect())
}

/// Every draft on record as it's stored, one that can't be read too, and those of a deleted box that Undo can bring back; but for those of the boxes
/// `gone`, each by its id and name.
pub(super) fn stored(folder: &Folder, gone: &[(String, String)]) -> Result<Vec<String>, Error> {
    let gone: Vec<String> = gone.iter().map(|(id, name)| key_of(id, name)).collect();
    let records = |conn: &Connection| Ok(conn.prepare("SELECT box, record FROM project_drafts")?.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?.collect::<rusqlite::Result<Vec<(String, String)>>>()?);
    let kept = folder.journal_read(records).map_err(|_| unavailable())?;
    Ok(kept.into_iter().filter(|(held, _)| !gone.contains(held)).map(|(_, record)| record).collect())
}

fn write(project: &Project, name: &str, write: impl FnOnce(&Transaction<'_>, &str) -> store::Result<()>) -> Result<(String, Drafts), Error> {
    let held = project.folder.reading_boxes(|written| written.get(name).map(id_of))?;
    let held = held.ok_or_else(|| Error::new(Kind::NotFound, "asset_unknown", format!("There's no box called {name} in this project.")))?;
    let mut kept = project.draft_takes.lock().expect("drafts lock");
    let takes = project.folder.journal_write(|tx| {
        write(tx, &held)?;
        Ok(rows(tx, Some(&held))?.remove(&held).unwrap_or_default())
    });
    let drafts = Drafts { rev: rev(), takes: takes.map_err(|_| unavailable())? };
    kept.insert(held.clone(), drafts.clone());
    drop(kept);
    crate::events::project_settled(&project.folder.dir);
    Ok((held, drafts))
}

/// `PUT /v1/projects/{id}/assets/{name}/drafts/{draft}`: this draft of the box, whole. An active one makes the box's others inactive.
pub(super) async fn put(State(api): State<Arc<Api>>, Path((id, name, draft)): Path<(String, String, String)>, body: Result<Bytes, BytesRejection>) -> Result<Json<Drafts>, Refusal> {
    let asked: Draft = parse(&body?)?;
    if draft.len() > 64 || asked.number == 0 {
        return Err(Refusal(Error::new(Kind::Validation, "draft_invalid", "A draft's id has up to 64 characters, and its number is 1 or more.")));
    }
    let _view = api.projects.store(&api, &id).await.map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    project.require_view().map_err(Refusal)?;
    let record = serde_json::to_string(&(&asked.tool, &asked.fields)).expect("a draft is JSON");
    let (held, drafts) = write(&project, &name, |tx, held| {
        if asked.active {
            tx.execute("UPDATE project_drafts SET active = 0 WHERE box = ?1", [held])?;
        }
        tx.execute(
            "INSERT INTO project_drafts (box, id, number, at_ms, active, record) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT (box, id) DO UPDATE SET number = excluded.number, active = excluded.active, record = excluded.record",
            params![held, draft, asked.number, asked.at_ms, asked.active, record],
        )?;
        Ok(())
    })
    .map_err(Refusal)?;
    api.enhancer.cancel_box(&project.id, &held);
    Ok(Json(drafts))
}

/// `DELETE /v1/projects/{id}/assets/{name}/drafts/{draft}`: gone, or never there.
pub(super) async fn delete(State(api): State<Arc<Api>>, Path((id, name, draft)): Path<(String, String, String)>) -> Result<Json<Drafts>, Refusal> {
    let _view = api.projects.store(&api, &id).await.map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    project.require_view().map_err(Refusal)?;
    let (held, drafts) = write(&project, &name, |tx, held| {
        tx.execute("DELETE FROM project_drafts WHERE box = ?1 AND id = ?2", [held, &draft])
            .map(drop)
            .map_err(Into::into)
    })
    .map_err(Refusal)?;
    api.enhancer.cancel_box(&project.id, &held);
    Ok(Json(drafts))
}

/// The drafts of boxes that are gone, by now: noted as gone, and forgotten once Undo no longer brings a box back whole (`purge`). When the
/// next are due, if any are.
pub(super) fn settle(folder: &Folder, now: i64) -> Result<Option<i64>, Error> {
    let held = |conn: &Connection| -> store::Result<Vec<(String, Option<i64>)>> {
        let mut statement = conn.prepare("SELECT DISTINCT box, gone_ms FROM project_drafts")?;
        Ok(statement.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?.collect::<rusqlite::Result<_>>()?)
    };
    let kept = folder.journal_read(held).map_err(|_| unavailable())?;
    if kept.is_empty() {
        return Ok(None);
    }
    let there: BTreeSet<String> = folder.reading_boxes(|written| written.boxes.iter().map(id_of).collect())?;
    let due = |gone: i64| gone + purge::window_ms();
    if kept.iter().any(|(held, gone)| there.contains(held) == gone.is_some() || gone.is_some_and(|gone| due(gone) <= now)) {
        folder.journal_write(|tx| {
            for (held, gone) in &kept {
                match gone {
                    Some(_) if there.contains(held) => tx.execute("UPDATE project_drafts SET gone_ms = NULL WHERE box = ?1", [held])?,
                    Some(gone) if due(*gone) <= now => tx.execute("DELETE FROM project_drafts WHERE box = ?1", [held])?,
                    None if !there.contains(held) => tx.execute("UPDATE project_drafts SET gone_ms = ?2 WHERE box = ?1", params![held, now])?,
                    _ => 0,
                };
            }
            Ok(())
        }).map_err(|_| unavailable())?;
    }
    Ok(kept.iter().filter(|(held, _)| !there.contains(held)).map(|(_, gone)| due(gone.unwrap_or(now))).filter(|at| *at > now).min())
}

/// Box `ended` is gone for good, and its drafts with it.
pub(super) fn end(project: &Project, ended: &Boxed) {
    let held = id_of(ended);
    match project.folder.journal_write(|tx| tx.execute("DELETE FROM project_drafts WHERE box = ?1", [&held]).map(drop).map_err(Into::into)) {
        Ok(()) => drop(project.draft_takes.lock().expect("drafts lock").remove(&held)),
        Err(_) => tracing::warn!("a deleted box's drafts stay until its time ends"),
    }
}

/// A box of `project` was deleted, or put back.
pub(super) fn boxes_moved(project: &Project) {
    match settle(&project.folder, super::now_ms()) {
        Ok(Some(at)) => purge::due(&project.id, at),
        Ok(None) => {}
        Err(error) => tracing::warn!(code = %error.code, "which drafts' boxes are gone is looked at again when the project next opens"),
    }
}

/// What `settle` forgot goes from what's held of an open project.
pub(super) fn forget(project: &Project) {
    // Held from before the read: a draft saved meanwhile stays.
    let mut held = project.draft_takes.lock().expect("drafts lock");
    if let Ok(kept) = read(&project.folder) {
        held.retain(|held, _| kept.contains_key(held));
    }
}

#[cfg(test)]
#[path = "draft_takes_tests.rs"]
mod tests;
