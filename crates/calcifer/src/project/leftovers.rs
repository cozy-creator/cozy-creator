//! Files that a project's renders made and that nothing in it uses any more (cl-1841): their takes are gone, and nothing says whose they are.
//! The project's own journal does: it has the hash of every file its renders made. A file here that it doesn't have is a person's, and so is
//! one they renamed, moved or changed. Neither is named. They are only shown: one may be a take that its box lost.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use api::{
    calcifer::project::{Leftover, Leftovers, run_label},
    error::{Error, Kind},
};
use axum::{
    Json,
    extract::{Path, State},
};

use super::{
    Doc, Project, blocking,
    folder::{Folder, Lock},
    history, purge, vault, walker,
};
use crate::{
    api::{Api, Refusal},
    store::{Made, RunJournal as _},
};

/// `GET /v1/projects/{id}/leftovers`: them, the newest first. None while it can't be told what's still used.
pub(super) async fn list(State(api): State<Arc<Api>>, Path(id): Path<String>) -> Result<Json<Leftovers>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let _access = vault::admit_work(&project).await.map_err(Refusal)?;
    let files = blocking(|| found(&project, &made(&api, &project)?).map_err(Refusal))?.unwrap_or_default();
    Ok(Json(Leftovers { bytes: files.iter().map(|file| file.bytes).sum(), files }))
}

/// `POST /v1/projects/{id}/leftovers/delete`: refused, from an older page too (`deletes_none`).
pub(super) async fn delete(State(api): State<Arc<Api>>, Path(id): Path<String>) -> Result<(), Refusal> {
    api.projects.get(&api, &id)?;
    Err(deletes_none())
}

/// That nothing holds a file is no proof that somebody let go of it: a box can lose a take (cl-1873), and its file is then all that's left.
/// The document's `purged` is none either, as every save sets it for a take that's missing. So Cozy shows these files and deletes none.
pub(super) fn deletes_none() -> Refusal {
    Refusal(Error::new(Kind::Conflict, "leftovers_kept", "Cozy doesn't delete these files for now, as one of them may be a take that its box lost. Nothing was deleted."))
}

/// What the project's journal has of its takes' runs, each file once, by its hash.
fn made(api: &Api, project: &Project) -> Result<BTreeMap<String, Made>, Refusal> {
    let made = api.calcifer.project_store(&project.id)?.made(walker::OWED)?;
    Ok(made.into_iter().filter(|made| walker::is_owed_key(&made.key)).map(|made| (made.digest.clone(), made)).collect())
}

/// What a project still needs of its files.
pub(super) struct Needed {
    kept: BTreeSet<String>,
    /// What a draft names, or an edit that Undo or Redo can bring back.
    named: history::Named,
    /// The renders whose files are on their way.
    runs: BTreeSet<u64>,
}

impl Needed {
    /// Or why it can't be told.
    pub(super) fn of(folder: &Folder, lock: &Lock) -> Result<Result<Self, Error>, Error> {
        let doc = Doc::load(folder)?;
        let used = purge::Used::of(folder, lock);
        if used.any || !folder.walk_now()?.unread.is_empty() {
            let said = "Cozy can't tell yet which files are left over, as something in this project is still being made. Try again once it's done.";
            return Ok(Err(Error::new(Kind::Conflict, "project_busy", said).next("cozy status")));
        }
        let mut kept = purge::kept(&doc, lock, &[], &BTreeSet::new());
        kept.extend(lock.recorded());
        kept.extend(used.files);
        // As `reclaim`: they may be all that's left of its takes.
        if let Some(why) = folder.history_lost(lock, &kept) {
            return Ok(Err(Error::new(Kind::Conflict, "project_history_lost", why).next("cozy status")));
        }
        let Some(mut named) = history::named(folder)? else {
            let said = "A newer Cozy has edited this project, and this one can't tell which files that still needs. Update Cozy, then look again.";
            return Ok(Err(Error::new(Kind::Conflict, "project_newer", said).next("cozy update")));
        };
        folder.reading_boxes(|written| written.boxes.iter().filter_map(|held| held.get(super::format::DRAFTS)).for_each(|drafts| named.add("", drafts)))?;
        Ok(Ok(Self { kept, named, runs: used.runs }))
    }

    pub(super) fn has(&self, sha256: &str) -> bool { self.kept.contains(sha256) || self.named.has(sha256) }
}

/// Those of `made` that are here as Cozy left them, and that nothing uses, nor names in a draft or an edit that Undo or Redo can bring back. Or why it can't be told.
fn found(project: &Project, made: &BTreeMap<String, Made>) -> Result<Result<Vec<Leftover>, Error>, Error> {
    let folder = &project.folder;
    let lock = folder.lock()?;
    let needed = match Needed::of(folder, &lock)? { Ok(needed) => needed, Err(why) => return Ok(Err(why)) };
    let going = |run: u64| needed.runs.contains(&run) || lock.pending.values().any(|pending| pending.run == run);
    let mut left: Vec<Leftover> = made.values()
        .filter(|made| !needed.has(&made.digest) && !going(made.run))
        .filter_map(|made| {
            let file = lock.files.get(&made.digest)?;
            let at = folder.path(&file.path)?;
            let here = std::fs::symlink_metadata(&at).ok().filter(|meta| meta.file_type().is_file() && meta.len() == made.length)?;
            Some(Leftover { path: file.path.clone(), sha256: made.digest.clone(), media_type: made.media_type.clone(), bytes: here.len(), made_at_ms: made.at_ms, run: run_label(&project.key(), made.run) })
        })
        .collect();
    left.sort_by(|a, b| (b.made_at_ms, &a.sha256).cmp(&(a.made_at_ms, &b.sha256)));
    Ok(Ok(left))
}

/// The takes of box `name` in the project at `dir` are gone, and their files stay, as an older Cozy could leave them. Another box has one.
#[cfg(test)]
pub(crate) fn lose_takes(dir: &std::path::Path, name: &str) {
    super::folder::Folder::at(dir).update_lock(|lock| {
        lock.assets.remove(&super::name_key(name));
        lock.asset_mut("Another", "text").list(super::folder::Version { number: 1, ..Default::default() });
    }).unwrap();
}

#[cfg(test)]
#[path = "leftovers_tests.rs"]
mod tests;
