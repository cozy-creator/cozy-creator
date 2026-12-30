//! Whether a project's files still hold the bytes they're named for (`cozy status --check-files`, cl-1771). It reads, and changes nothing.
use super::*;
use ::api::{calcifer::project::{CheckFiles, DamagedFile, FilesChecked, FilesToCheck}, ids::Digest};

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
                // It went meanwhile, as an earlier version's does.
                Err(_) if std::fs::symlink_metadata(&path).is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound) => {
                    done.after = Some(sha256);
                    continue;
                }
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
    // This computer's machine has the same file under a second name, not another copy.
    let others = api.calcifer.store().machines().map_err(Refusal::from)?.into_iter().map(|machine| machine.name).filter(|name| name != "local").collect::<Vec<_>>();
    let host = Host::new(&api);
    for (sha256, why) in wrong {
        let mut machine = None;
        for other in &others {
            if host.fetchable(&project.folder.dir, &sha256, other).await {
                machine = Some(other.clone());
                break;
            }
        }
        done.damaged.push(DamagedFile { path: lock.files[&sha256].path.clone(), why, of: used_by(&lock, &sha256), machine });
    }
    Ok(Json(done))
}

/// The takes the file `sha256` is of, `shot.3`, and the runs that left it here, `run 12`.
fn used_by(lock: &Lock, sha256: &str) -> Vec<String> {
    let of = |asset: &folder::Asset| asset.on_record().filter(|version| version.kept().any(|file| file == sha256)).map(|version| match (&version.of_shot, &version.upscale_of) {
        (Some(_), _) => format!("{}'s film {}", asset.name, folder::shown(version.number)),
        (_, Some(of)) => format!("{}'s {} upscale {}", asset.name, of.size, of.nth),
        _ => format!("{}.{}", asset.name, version.number),
    }).collect::<Vec<_>>();
    lock.assets.values().flat_map(of).chain(lock.runs.iter().filter(|file| file.sha256 == sha256).map(|file| format!("run {}", file.run))).collect()
}

/// A run's input `name`, staged at `path` as `sha256`, that its machine didn't take, or that isn't there. If it's damaged or gone, it's made anew
/// from the project's file (true). If that one isn't sound either, it goes, so that a sound file put in place is what the next run reads, and Err
/// says so. False: it's sound, or can't be told now, as a lock waits for the project.
pub(crate) fn put_right(name: &str, path: &FsPath, sha256: &Digest) -> Result<bool, Error> {
    let Ok(root) = source_project(path).map(|root| root.map(|root| vault::logical(&root))) else { return Ok(false) };
    // Now or not at all: a lock that waits for the project waits for this run as well.
    let read = root.as_ref().map(|root| vault::try_admit_root(root).ok().flatten());
    if matches!(read, Some(None)) { return Ok(false); }
    let stop = || root.as_ref().is_some_and(|root| vault::lock_waiting(root));
    let gone = |at: &FsPath| std::fs::symlink_metadata(at).is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound);
    let sound = |at: &FsPath| if gone(at) { Some(false) } else { folder::hash_unless(at, &stop).ok().flatten().map(|got| got == sha256.to_string()) };
    if sound(path) != Some(false) { return Ok(false); }
    let file = root.as_ref().and_then(|root| {
        let folder = Folder::at(&vault::resolve_path(root).ok()?);
        folder.path(&folder.lock().ok()?.files.get(&sha256.to_string())?.path)
    });
    match file.map(|file| (sound(&file), file)) {
        Some((None, _)) => Ok(false),
        Some((Some(true), file)) => staged_anew(&file, path, sha256).map(|()| true)
            .map_err(|why| Error::new(Kind::Unavailable, "project_io", format!("{name} couldn't be read from the project again: {why}."))),
        _ => {
            let _ = std::fs::remove_file(path);
            Err(damaged(name, path, sha256))
        }
    }
}

/// `file` under the name `path` as well, in the place of what has it: other runs read that name too, so it's never missing.
fn staged_anew(file: &FsPath, path: &FsPath, sha256: &Digest) -> Result<(), String> {
    let inputs = path.parent().ok_or("it has no folder")?;
    let linked = tempfile::Builder::new().make_in(inputs, |at| std::fs::hard_link(file, at)).and_then(|link| {
        let at = link.path().to_owned();
        let named = link.into_temp_path().persist(path).map_err(|error| error.error);
        // A rename onto a name of the same file does nothing, and leaves both.
        let _ = std::fs::remove_file(at);
        named
    });
    if linked.is_ok() { return Ok(()); }
    let length = std::fs::metadata(file).map_err(|error| error.to_string())?.len();
    crate::copy_checked(inputs, &crate::StagedInput { path: file.to_owned(), digest: *sha256, length }, path).map_err(|error| error.to_string())
}

/// The file at `path`, saved as `sha256`, is damaged, so `name` of a run can't be read: which file of its project it is, of what, and what helps.
pub(super) fn damaged(name: &str, path: &FsPath, sha256: &Digest) -> Error {
    let sha256 = sha256.to_string();
    let known = || {
        let root = vault::logical(&source_project(path).ok()??);
        let lock = Folder::at(&vault::resolve_path(&root).ok()?).lock().ok()?;
        Some((lock.files.get(&sha256)?.path.clone(), used_by(&lock, &sha256)))
    };
    let (file, of) = known().unwrap_or_else(|| (path.display().to_string(), vec![]));
    let (whose, again) = match of.first() {
        None => (String::new(), "Add it again".to_owned()),
        Some(first) if first.starts_with("run ") => (format!(" of {first}"), format!("Do {first} again")),
        Some(first) => (format!(" of {}", of.join(" and ")), format!("Render {first} again")),
    };
    Error::new(Kind::Validation, "input_damaged", format!("{name} can't be used: the file{whose} is damaged on this computer ({file}). Its bytes aren't the ones it was saved with."))
        .remedy(format!("{again}, or put a sound copy of the file in its place."))
        .next("cozy status --check-files")
}
