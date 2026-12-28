//! Files that a project's renders made and that nothing in it uses any more (cl-1841): their takes are gone, and nothing says whose they are.
//! The project's own journal does: it has the hash of every file its renders made. A file here that it doesn't have is a person's, and so is
//! one they renamed, moved or changed. Neither is named or touched. Nothing goes by itself: the person looks and decides.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
    time::SystemTime,
};

use api::{
    calcifer::project::{DeleteLeftovers, Leftover, Leftovers, run_label},
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
    http::StatusCode,
};

use super::{Doc, Project, blocking, draft_takes, folder, history, keyed, purge, vault, walker};
use crate::{
    api::{Api, Refusal, parse},
    store::{Made, RunJournal as _},
};

/// `GET /v1/projects/{id}/leftovers`: them, the newest first. None while it can't be told what's still used.
pub(super) async fn list(State(api): State<Arc<Api>>, Path(id): Path<String>) -> Result<Json<Leftovers>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let _access = vault::admit_work(&project).await.map_err(Refusal)?;
    let files = blocking(|| found(&project, &made(&api, &project)?).map_err(Refusal))?.unwrap_or_default();
    Ok(Json(told(files.into_iter().map(|(file, _)| file).collect())))
}

/// `POST /v1/projects/{id}/leftovers/delete`: those of the files named that still are leftovers, gone for good. Answers which.
pub(super) async fn delete(State(api): State<Arc<Api>>, Path(id): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<Json<Leftovers>, Refusal> {
    let asked: DeleteLeftovers = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    // A read of its journal as well, and one beside it in `remove` is granted at once.
    let _access = vault::admit_work(&project).await.map_err(Refusal)?;
    let made = blocking(|| made(&api, &project))?;
    remove(&api, &project, &made, &asked.files).await.map(Json)
}

async fn remove(api: &Api, project: &Project, made: &BTreeMap<String, Made>, asked: &[String]) -> Result<Leftovers, Refusal> {
    // Held until the last file is gone, so no lock closes the project before that. One that waits while the files are read ends this.
    let _access = vault::admit_work(project).await.map_err(Refusal)?;
    blocking(|| {
        let listed = found(project, made).map_err(Refusal)?.map_err(Refusal)?;
        #[cfg(test)]
        tests::reads(&project.id);
        // Read before the project's turn is taken: a film is read whole. One that says something else by now is a person's.
        let mut same: BTreeMap<String, (u64, SystemTime)> = BTreeMap::new();
        for (file, at) in listed.into_iter().filter(|(file, _)| asked.contains(&file.sha256)) {
            let Some(stands) = stands(&at) else { continue };
            match folder::hash_unless(&at, || vault::lock_waiting(&project.root)) {
                Ok(None) => return Err(Refusal(Error::new(Kind::Conflict, "project_busy", "This project is about to be locked, so Cozy deleted nothing."))),
                Ok(Some(sha256)) if sha256 == file.sha256 => drop(same.insert(sha256, stands)),
                _ => {}
            }
        }
        let folder = &project.folder;
        // Held throughout: a file kept meanwhile isn't deleted.
        let _collecting = folder.collecting();
        let gone = folder.act(|| {
            let mut gone = found(project, made)??;
            gone.retain(|(file, at)| same.get(&file.sha256).is_some_and(|read| stands(at).as_ref() == Some(read)));
            folder.update_lock(|lock| lock.files.retain(|sha256, _| !gone.iter().any(|(file, _)| file.sha256 == *sha256)))?;
            keyed::answering(StatusCode::OK, &told(gone.iter().map(|(file, _)| file.clone()).collect()));
            Ok(gone)
        }).map_err(Refusal)?;
        let freed = gone.iter().map(|(file, _)| file.sha256.clone()).collect();
        purge::forget_derived(&folder.dir, &freed, &purge::caches(api));
        for (_, at) in &gone {
            if let Err(error) = std::fs::remove_file(at) && error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(kind = %error.kind(), "a leftover file stays");
            }
        }
        crate::events::project_settled(&folder.dir);
        Ok(told(gone.into_iter().map(|(file, _)| file).collect()))
    })
}

fn told(files: Vec<Leftover>) -> Leftovers {
    Leftovers { bytes: files.iter().map(|file| file.bytes).sum(), files }
}

/// How long the file at `at` is and when it was last written: what changes with its bytes.
fn stands(at: &std::path::Path) -> Option<(u64, SystemTime)> {
    let meta = std::fs::symlink_metadata(at).ok()?;
    Some((meta.len(), meta.modified().ok()?))
}

/// What the project's journal has of its takes' runs, each file once, by its hash.
fn made(api: &Api, project: &Project) -> Result<BTreeMap<String, Made>, Refusal> {
    let made = api.calcifer.project_store(&project.id)?.made(walker::OWED)?;
    Ok(made.into_iter().filter(|made| walker::is_owed_key(&made.key)).map(|made| (made.digest.clone(), made)).collect())
}

/// Those of `made` that are here as Cozy left them, and that nothing uses, nor names in a draft or an edit that Undo or Redo can bring back. Or why it can't be told.
fn found(project: &Project, made: &BTreeMap<String, Made>) -> Result<Result<Vec<(Leftover, PathBuf)>, Error>, Error> {
    let folder = &project.folder;
    let (doc, lock) = (Doc::load(folder)?, folder.lock()?);
    let used = purge::Used::of(folder, &lock);
    if used.any || !folder.walk_now()?.unread.is_empty() {
        let said = "Cozy can't tell yet which files are left over, as something in this project is still being made. Try again once it's done.";
        return Ok(Err(Error::new(Kind::Conflict, "project_busy", said).next("cozy status")));
    }
    let mut kept = purge::kept(&doc, &lock, &[], &BTreeSet::new());
    kept.extend(lock.recorded());
    kept.extend(used.files);
    // As `reclaim`: they may be all that's left of its takes.
    if let Some(why) = folder.history_lost(&lock, &kept) {
        return Ok(Err(Error::new(Kind::Conflict, "project_history_lost", why).next("cozy status")));
    }
    let Some(mut named) = history::named(folder)? else {
        let said = "A newer Cozy has edited this project, and this one can't tell which files that still needs. Update Cozy, then look again.";
        return Ok(Err(Error::new(Kind::Conflict, "project_newer", said).next("cozy update")));
    };
    draft_takes::stored(folder, None)?.into_iter().for_each(|draft| named.add("", &draft.into()));
    let going = |run: u64| used.runs.contains(&run) || lock.pending.values().any(|pending| pending.run == run);
    let mut left: Vec<(Leftover, PathBuf)> = made.values()
        .filter(|made| !kept.contains(&made.digest) && !named.has(&made.digest) && !going(made.run))
        .filter_map(|made| {
            let file = lock.files.get(&made.digest)?;
            let at = folder.path(&file.path)?;
            let here = std::fs::symlink_metadata(&at).ok().filter(|meta| meta.file_type().is_file() && meta.len() == made.length)?;
            let left = Leftover { path: file.path.clone(), sha256: made.digest.clone(), media_type: made.media_type.clone(), bytes: here.len(), made_at_ms: made.at_ms, run: run_label(&project.key(), made.run) };
            Some((left, at))
        })
        .collect();
    left.sort_by(|(a, _), (b, _)| (b.made_at_ms, &a.sha256).cmp(&(a.made_at_ms, &b.sha256)));
    Ok(Ok(left))
}

/// The takes of box `name` in the project at `dir` are gone, and their files stay, as an older Cozy could leave them. Another box has one.
#[cfg(test)]
pub(crate) fn lose_takes(dir: &std::path::Path, name: &str) {
    folder::Folder::at(dir).update_lock(|lock| {
        lock.assets.remove(&super::name_key(name));
        lock.asset_mut("Another", "text").list(folder::Version { number: 1, ..Default::default() });
    }).unwrap();
}

#[cfg(test)]
#[path = "leftovers_tests.rs"]
mod tests;
