//! Whether a project's files still hold the bytes they're named for (`cozy status --check-files`, cl-1771). It reads, and changes nothing.
use super::*;
use ::api::calcifer::project::{CheckFiles, DamagedFile, FilesChecked, FilesToCheck};

/// What one request reads, or one file larger than that: whoever asks shows how far it is after each.
const TURN: u64 = if cfg!(test) { 8 } else { 256 << 20 };

pub(super) async fn check(State(api): State<Arc<Api>>, Path(id): Path<String>, Query(asked): Query<CheckFiles>) -> Result<Json<FilesChecked>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let access = vault::admit_work(&project).await.map_err(Refusal)?;
    let lock = project.folder.lock().map_err(Refusal)?;
    let files = lock.files.values().filter(|file| file.here).filter_map(|file| Some((file.sha256.clone(), project.folder.path(&file.path)?)));
    let mut files: Vec<(String, PathBuf)> = files.collect();
    files.sort_unstable();
    let all = asked.after.is_none().then(|| {
        let sizes = files.iter().filter_map(|(_, path)| std::fs::metadata(path).ok()).map(|file| file.len());
        FilesToCheck { files: files.len() as u64, bytes: sizes.sum() }
    });
    if let Some(after) = &asked.after { files.retain(|(sha256, _)| sha256 > after); }
    let (tell, told) = tokio::sync::oneshot::channel();
    let root = project.root.clone();
    // A thread of its own, as it can't take its low priority back: after everybody else at the disk and the processor.
    let reader = std::thread::Builder::new().name("check-files".into()).spawn(move || {
        // Held by this thread now, until its last file is closed.
        let _access = access.here();
        platform::process::background_thread();
        // Whoever asked is gone, or a lock waits for the project: that one goes first, and the next request says that it's locked.
        let stop = || tell.is_closed() || vault::lock_waiting(&root);
        let (mut done, mut wrong) = (FilesChecked { all, after: asked.after, done: true, ..Default::default() }, vec![]);
        for (sha256, path) in files {
            if done.bytes >= TURN {
                done.done = false;
                break;
            }
            let why = match folder::hash_unless(&path, &stop) {
                Ok(None) => {
                    done.done = false;
                    break;
                }
                Ok(Some(got)) if got == sha256 => None,
                Ok(Some(_)) => Some("its bytes aren't the ones it was saved with".to_owned()),
                Err(error) => Some(format!("it can't be read: {}", inner(&error.message))),
            };
            done.files += 1;
            done.bytes += std::fs::metadata(&path).map_or(0, |file| file.len());
            done.after = Some(sha256.clone());
            wrong.extend(why.map(|why| (sha256, why)));
        }
        let _ = tell.send((done, wrong));
    });
    reader.map_err(|error| Refusal(Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't start reading: {error}."))))?;
    let (mut done, wrong) = told.await.map_err(|_| Refusal(Error::internal("check_files", "The check of the files broke off.")))?;
    if wrong.is_empty() { return Ok(Json(done)); }
    let scope = crate::private_io::of_output(&landing(&project.root)).map_err(Refusal)?;
    for (sha256, why) in wrong {
        let made = api.calcifer.project_store(&project.id).and_then(|store| store.find_output_by_digest(&sha256)).map_err(Refusal::from)?;
        // This computer's machine has the same file under a second name, not another copy.
        let machine = match made.and_then(|(run, _)| run.machine).filter(|machine| machine != "local") {
            Some(machine) => crate::private_io::context(scope.clone(), Host::new(&api).fetchable(&sha256, &machine)).await.then_some(machine),
            None => None,
        };
        done.damaged.push(DamagedFile { path: lock.files[&sha256].path.clone(), why, of: used_by(&lock, &sha256), machine });
    }
    Ok(Json(done))
}

/// The takes the file `sha256` is of, `shot.3`, and the runs that left it here, `run 12`.
fn used_by(lock: &Lock, sha256: &str) -> Vec<String> {
    let of = |asset: &folder::Asset| asset.on_record().filter(|version| version.kept().any(|file| file == sha256)).map(|version| format!("{}.{}", asset.name, version.number)).collect::<Vec<_>>();
    lock.assets.values().flat_map(of).chain(lock.runs.iter().filter(|file| file.sha256 == sha256).map(|file| format!("run {}", file.run))).collect()
}

/// Which file the one staged at `path` is, `sha256`, and what of its project it's of, if it's damaged. None: it isn't, or can't be read now.
pub(crate) fn damaged_file(path: &FsPath, sha256: &str) -> Option<(String, Vec<String>)> {
    if folder::hash(path).ok()? == sha256 { return None; }
    let named = || {
        let root = vault::logical(&source_project(path).ok()??);
        let lock = Folder::at(&vault::resolve_path(&root).ok()?).lock().ok()?;
        Some((lock.files.get(sha256)?.path.clone(), used_by(&lock, sha256)))
    };
    Some(named().unwrap_or_else(|| (path.display().to_string(), vec![])))
}
