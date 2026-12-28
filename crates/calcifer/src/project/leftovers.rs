//! Files that a project's renders made and that nothing in it uses any more (cl-1841): their takes are gone, and nothing says whose they are.
//! The project's own journal does: it has the hash of every file its renders made. A file here that it doesn't have is a person's, and so is
//! one they renamed, moved or changed. Neither is named or touched. Nothing goes by itself: the person looks and decides.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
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

use super::{Doc, Project, blocking, folder, keyed, purge, walker};
use crate::{
    api::{Api, Refusal, parse},
    store::{Made, RunJournal as _},
};

/// `GET /v1/projects/{id}/leftovers`: them, the newest first. None while it can't be told what a render still uses.
pub(super) async fn list(State(api): State<Arc<Api>>, Path(id): Path<String>) -> Result<Json<Leftovers>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let files = blocking(|| found(&project, &made(&api, &project)?).map_err(Refusal))?.unwrap_or_default();
    Ok(Json(told(files.into_iter().map(|(file, _)| file).collect())))
}

/// `POST /v1/projects/{id}/leftovers/delete`: those of the files named that still are leftovers, gone for good. Answers which.
pub(super) async fn delete(State(api): State<Arc<Api>>, Path(id): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<Json<Leftovers>, Refusal> {
    let asked: DeleteLeftovers = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    blocking(|| {
        let made = made(&api, &project)?;
        // Read before the project's turn is taken: a film is read whole. One that says something else by now is a person's.
        let same: BTreeSet<String> = (found(&project, &made).map_err(Refusal)?.ok_or_else(busy)?.into_iter())
            .filter(|(file, at)| asked.files.contains(&file.sha256) && folder::hash(at).is_ok_and(|sha256| sha256 == file.sha256))
            .map(|(file, _)| file.sha256)
            .collect();
        let folder = &project.folder;
        // Held throughout: a file kept meanwhile isn't deleted.
        let _collecting = folder.collecting();
        let gone = folder.act(|| {
            let mut gone = found(&project, &made)?.ok_or_else(|| busy().0)?;
            gone.retain(|(file, _)| same.contains(&file.sha256));
            folder.update_lock(|lock| lock.files.retain(|sha256, _| !gone.iter().any(|(file, _)| file.sha256 == *sha256)))?;
            keyed::answering(StatusCode::OK, &told(gone.iter().map(|(file, _)| file.clone()).collect()));
            Ok(gone)
        }).map_err(Refusal)?;
        let freed = gone.iter().map(|(file, _)| file.sha256.clone()).collect();
        purge::forget_derived(&folder.dir, &freed, &purge::caches(&api));
        for (_, at) in &gone {
            if let Err(error) = std::fs::remove_file(at) && error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(kind = %error.kind(), "a leftover file stays");
            }
        }
        crate::events::project_settled(&folder.dir);
        Ok(Json(told(gone.into_iter().map(|(file, _)| file).collect())))
    })
}

fn busy() -> Refusal {
    let said = "Cozy can't tell yet which files are left over, as something in this project is still being made. Try again once it's done.";
    Refusal(Error::new(Kind::Conflict, "project_busy", said).next("cozy status"))
}

fn told(files: Vec<Leftover>) -> Leftovers {
    Leftovers { bytes: files.iter().map(|file| file.bytes).sum(), files }
}

/// What the project's journal has of its takes' runs, each file once, by its hash.
fn made(api: &Api, project: &Project) -> Result<BTreeMap<String, Made>, Refusal> {
    let made = api.calcifer.project_store(&project.id)?.made(walker::OWED)?;
    Ok(made.into_iter().filter(|made| walker::is_owed_key(&made.key)).map(|made| (made.digest.clone(), made)).collect())
}

/// Those of `made` that are here as Cozy left them, and that nothing uses. None: it can't be told.
fn found(project: &Project, made: &BTreeMap<String, Made>) -> Result<Option<Vec<(Leftover, PathBuf)>>, Error> {
    let folder = &project.folder;
    let (doc, lock) = (Doc::load(folder)?, folder.lock()?);
    let used = purge::Used::of(folder, &lock);
    if used.any || !folder.walk_now()?.unread.is_empty() {
        return Ok(None);
    }
    let mut kept = purge::kept(&doc, &lock, &[], &BTreeSet::new());
    kept.extend(lock.recorded());
    kept.extend(used.files);
    let going = |run: u64| used.runs.contains(&run) || lock.pending.values().any(|pending| pending.run == run);
    let mut left: Vec<(Leftover, PathBuf)> = made.values()
        .filter(|made| !kept.contains(&made.digest) && !going(made.run))
        .filter_map(|made| {
            let file = lock.files.get(&made.digest)?;
            let at = folder.path(&file.path)?;
            let here = std::fs::symlink_metadata(&at).ok().filter(|meta| meta.file_type().is_file() && meta.len() == made.length)?;
            let left = Leftover { path: file.path.clone(), sha256: made.digest.clone(), media_type: made.media_type.clone(), bytes: here.len(), made_at_ms: made.at_ms, run: run_label(&project.key(), made.run) };
            Some((left, at))
        })
        .collect();
    left.sort_by(|(a, _), (b, _)| (b.made_at_ms, &a.sha256).cmp(&(a.made_at_ms, &b.sha256)));
    Ok(Some(left))
}

/// The takes of box `name` in the project at `dir` are gone, and their files stay, as an older Cozy could leave them.
#[cfg(test)]
pub(crate) fn lose_takes(dir: &std::path::Path, name: &str) {
    folder::Folder::at(dir).update_lock(|lock| drop(lock.assets.remove(&super::name_key(name)))).unwrap();
}
