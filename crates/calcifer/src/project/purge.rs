//! A deleted box is gone (cl-919; Paul, 11-12: "when you delete a picture it should be _gone_ ... deleted permanently within a few hours").
//! Nothing resolves its name, and Undo brings it back for `UNDO_WINDOW`. Then its files leave the project for good: from `files/`, and
//! Calcifer's thumbnails and clips of them, unless a box still there holds the same file. Calcifer does it at the window's end whether or not
//! anything has the project open, and a Calcifer that was stopped then does it as it starts. An Undo after that brings the box back
//! without them, its fields, words and place, and says so (`history`).
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use api::error::Error;
use tokio::sync::Notify;
use tracing::warn;

use super::{
    Doc, copies::{self, Left}, cut_name,
    folder::{Folder, Lock, RunFile, TOMBSTONE},
    graph, history, media_refs, now_ms, vault,
};
use crate::api::Api;

/// How long Undo can bring a deleted box back.
pub(crate) const UNDO_WINDOW: Duration = Duration::from_secs(3 * 60 * 60);
/// How long a project that can't be read now (its vault locked, its drive away) waits for its next try.
const AGAIN: Duration = Duration::from_secs(10 * 60);

static WINDOW: OnceLock<Duration> = OnceLock::new();
static WAKE: Notify = Notify::const_new();
/// When each project's deleted boxes are next due, by id. A plaintext project's, from a deletion or a purge, is kept in state.db
/// (`purge_due`), and a start takes up only those: it opens no project with nothing due (cl-1010: a start opened every known project
/// and loaded its document, 5 s on Paul's laptop, each request for a project waiting on its load). An encrypted project's is held only
/// while it's unlocked: of a locked one Calcifer keeps only its folder (Paul's no-traces rule), a start finds every one locked, and
/// its unlock's open reads it again from its own project.db. An open looks again, in memory only.
pub(super) static DUE: Mutex<BTreeMap<String, i64>> = Mutex::new(BTreeMap::new());
/// Calcifer, whose store keeps the due times.
static KEPT: OnceLock<std::sync::Weak<crate::Calcifer>> = OnceLock::new();
/// What state.db holds of them: a keep of what's there already writes nothing (a purge of a project with nothing deleted keeps none).
static PERSISTED: Mutex<BTreeMap<String, i64>> = Mutex::new(BTreeMap::new());

/// `id`'s next due time as `DUE` now holds it, kept for the next start if it's a plaintext project's, and none kept of any other; a
/// store that can't keep it is said, and an open looks again.
fn keep(id: &str) {
    let due = DUE.lock().expect("purge due lock").get(id).copied();
    let mut persisted = PERSISTED.lock().expect("purge persisted lock");
    if persisted.get(id).copied() == due {
        return;
    }
    let Some(calcifer) = KEPT.get().and_then(std::sync::Weak::upgrade) else { return };
    let store = calcifer.store();
    let at = match store.known_project(id) {
        Ok(Some(project)) if !vault::encrypted(&project.path) => due,
        Ok(_) => None,
        Err(e) => return warn!("a project's next purge isn't kept: {e}"),
    };
    if persisted.get(id).copied() == at {
        return;
    }
    match store.keep_purge_due(id, at) {
        Ok(()) => {
            let _ = match at {
                Some(at) => persisted.insert(id.to_owned(), at),
                None => persisted.remove(id),
            };
        }
        Err(e) => warn!("a project's next purge isn't kept: {e}"),
    }
}

/// Project `id` let go (locked, its folder away, its storage converted): nothing of its deleted boxes is held for it here, and its next
/// open reads them again. Its kept due time stays, unless it's an encrypted project's now (an encrypt conversion): a plaintext one whose
/// folder is away (moved, its drive unmounted) is purged at the next start once it's back, opened or not.
pub(crate) fn forget(store: &crate::store::Store, id: &str) {
    DUE.lock().expect("purge due lock").remove(id);
    let mut persisted = PERSISTED.lock().expect("purge persisted lock");
    let encrypted = || matches!(store.known_project(id), Ok(Some(project)) if vault::encrypted(&project.path));
    if persisted.contains_key(id) && encrypted() {
        match store.keep_purge_due(id, None) {
            Ok(()) => {
                persisted.remove(id);
            }
            Err(e) => warn!("a project let go keeps its next purge: {e}"),
        }
    }
}

/// Project `id` opened, its document read: looked at now if a box of it is set aside, else not. An open of a project with nothing
/// deleted asks for no purge (cl-1010: each open asked for one, and a project a run list opens closes again after it, so each ask
/// loaded it again for a purge).
pub(crate) fn opened(id: &str, folder: &Folder) {
    if let Err(e) = super::upscales::follow(id, folder) {
        warn!(code = %e.code, "upscales whose take is gone stay for now");
    }
    let set_aside = folder.reading_lock(|lock| lock.assets.keys().any(|key| key.contains(TOMBSTONE)));
    if !matches!(set_aside, Ok(false)) || !matches!(folder.copies(), Ok(copies::Copies::Gone)) {
        due(id, now_ms());
    }
}

/// The window this Calcifer keeps: `calcifer.undo_seconds` (tests only), else `UNDO_WINDOW`.
pub(crate) fn set_window(seconds: Option<u32>) {
    let _ = WINDOW.set(seconds.filter(|seconds| *seconds > 0).map_or(UNDO_WINDOW, |seconds| Duration::from_secs(seconds.into())));
}

pub(crate) fn window_ms() -> i64 {
    WINDOW.get().copied().unwrap_or(UNDO_WINDOW).as_millis() as i64
}

/// The window as a person says it: `3 hours`, `40 seconds`.
pub(crate) fn window_said() -> String {
    let seconds = window_ms() / 1000;
    let (n, unit) = match seconds {
        s if s % 3600 == 0 => (s / 3600, "hour"),
        s if s % 60 == 0 => (s / 60, "minute"),
        s => (s, "second"),
    };
    format!("{n} {unit}{}", if n == 1 { "" } else { "s" })
}

/// Project `id` has a box deleted now, whose files may go at `at_ms`: Calcifer looks then, this Calcifer or the next.
pub(crate) fn deleted(id: &str, at_ms: i64) {
    due(id, at_ms);
    keep(id);
}

/// Project `id` has deleted boxes whose files may go at `at_ms`: Calcifer looks then.
pub(crate) fn due(id: &str, at_ms: i64) {
    let mut due = DUE.lock().expect("purge due lock");
    let at = due.entry(id.to_owned()).or_insert(at_ms);
    *at = (*at).min(at_ms);
    drop(due);
    WAKE.notify_one();
}

/// `id` is looked at now. What's deleted in it from here on is due anew.
pub(super) fn begun(id: &str) { DUE.lock().expect("purge due lock").remove(id); }

/// `id` was looked at, next due at `next` if any: a delete meanwhile, due sooner, stands.
pub(super) fn settled(id: &str, next: Option<i64>) {
    if let Some(next) = next {
        let mut due = DUE.lock().expect("purge due lock");
        let at = due.entry(id.to_owned()).or_insert(next);
        *at = (*at).min(next);
    }
    keep(id);
}

/// Calcifer's purger: each project whose deleted boxes' windows have ended, purged, in the background, then asleep until the next is due.
/// A Calcifer that was stopped catches up as it starts.
pub(crate) fn start(api: Arc<Api>) {
    started_ms();
    let _ = KEPT.set(Arc::downgrade(&api.calcifer));
    match api.calcifer.store().purge_due() {
        Ok(kept) => {
            PERSISTED.lock().expect("purge persisted lock").extend(kept.iter().cloned());
            kept.into_iter().for_each(|(id, at)| due(&id, at));
        }
        Err(e) => warn!("the projects' next purges: {e}"),
    }
    tokio::spawn(async move {
        loop {
            let now = now_ms();
            let ready: Vec<String> = DUE.lock().expect("purge due lock").iter().filter(|(_, at)| **at <= now).map(|(id, _)| id.clone()).collect();
            let took = crate::took::Took::new("purge");
            for id in ready {
                begun(&id);
                let again = Some(now + AGAIN.as_millis() as i64);
                let next = match api.calcifer.store().known_project(&id) {
                    // Its folder away (moved, its drive unmounted): not looked at again here until it opens, and its kept due time
                    // stays for the next start, so what it deleted is purged once it's back, opened or not.
                    Ok(Some(project)) if !vault::logical(&project.path).exists() => continue,
                    // Locked: nothing can read it, and nothing of it is held until its unlock's open looks again.
                    Ok(Some(project)) if vault::locked_now(&project.path) => None,
                    // Held as any reader's: a lock or a move of the project waits for it. Now or not at all: the one purge pass goes on
                    // to other projects rather than wait behind one project's transition.
                    Ok(Some(project)) => match vault::try_admit_root(&project.path) {
                        Ok(Some(access)) => {
                            let (held, id, path) = (api.clone(), id.clone(), project.path);
                            let (its, at) = (id.clone(), path.clone());
                            let (next, left) = tokio::task::spawn_blocking(move || purged(&held, &its, &at, access.here())).await.unwrap_or((again, Left::Nothing));
                            match left {
                                Left::Nothing => next,
                                Left::Machine { gone, waits } => match copies::clear_machine(&api, &id, &path, gone, waits).await {
                                    Ok(true) => next,
                                    owed => {
                                        if let Err(error) = owed { warn!(code = %error.code, "what the machine has of a project's deleted files stays for now"); }
                                        next.into_iter().chain(again).min()
                                    }
                                },
                            }
                        }
                        // Its storage changing now (an unlock's own open asks for this purge, cl-1010): looked at again once it's done.
                        Ok(None) => {
                            let (path, id) = (project.path, id.clone());
                            tokio::spawn(async move {
                                if vault::admit_root(&path).await.is_ok() {
                                    due(&id, now_ms());
                                }
                            });
                            again
                        }
                        Err(_) => again,
                    },
                    Ok(None) => None,
                    Err(_) => again,
                };
                settled(&id, next);
            }
            drop(took);
            let next = DUE.lock().expect("purge due lock").values().min().copied();
            let wait = next.map_or(Duration::from_secs(24 * 60 * 60), |at| Duration::from_millis((at - now_ms()).max(0) as u64));
            let _ = tokio::time::timeout(wait, WAKE.notified()).await;
        }
    });
}

/// When this Calcifer started.
pub(super) fn started_ms() -> i64 {
    static STARTED: std::sync::LazyLock<i64> = std::sync::LazyLock::new(now_ms);
    *STARTED
}

/// Project `id`, at `path`, admitted (`_access`), purged: when its next deleted box is due, if any is; unreadable now, a try later. And what's left of the
/// copies.
fn purged(api: &Api, id: &str, path: &Path, _access: vault::Read) -> (Option<i64>, Left) {
    let again = || Some(now_ms() + AGAIN.as_millis() as i64);
    let Ok(dir) = vault::resolve_path(path) else { return (again(), Left::Nothing) };
    let folder = Folder::at(&dir);
    let next = purge(&folder, now_ms());
    if let Some(project) = api.projects.open_now(id)
        && let Err(error) = super::kept::gone(&project)
    {
        warn!(code = %error.code, "what was found in a deleted film stays for now");
    }
    match next.and_then(|next| Ok((next, copies::clear(api, &folder)?))) {
        Ok(done) => done,
        Err(error) => {
            warn!(code = %error.code, "a project's deleted boxes' files stay for now");
            (again(), Left::Nothing)
        }
    }
}

/// Whether something in the project at `dir` is still being made.
#[cfg(test)]
pub(crate) fn renders(dir: &Path) -> bool {
    !Folder::at(dir).walk_now().unwrap().is_empty()
}

/// Every box deleted in the project at `dir` is gone for good, as if its window had ended. Its renders have to be over: while one goes, a purge
/// puts itself off.
#[cfg(test)]
pub(crate) async fn past_undo(dir: &Path) {
    let over = async { while renders(dir) { tokio::time::sleep(Duration::from_millis(20)).await } };
    assert!(tokio::time::timeout(Duration::from_secs(60), over).await.is_ok(), "its renders aren't over");
    purge(&Folder::at(dir), now_ms() + window_ms() + 1).unwrap();
}

/// `folder`'s deleted boxes whose undo window ended by `now`, gone for good: each file of theirs that no box still there, nothing on its
/// way, no run's output and no box Undo can still bring back holds, from `files/`, its record and the thumbnails named by its hash, and a
/// cut's film at the root. Its copies follow (`copies`). A box keeps its name, its id and when, so an Undo of it says its files were removed, until the history no
/// longer reaches it. When the next is due, if any is.
pub(super) fn purge(folder: &Folder, now: i64) -> Result<Option<i64>, Error> {
    let window = window_ms();
    // Held throughout: a file kept meanwhile isn't deleted.
    let _collecting = folder.collecting();
    let set_aside = |key: &str| key.contains(TOMBSTONE);
    let ended = |held: &super::folder::Asset| held.holds() && held.lapsed(now);
    let emptied = |held: &super::folder::Asset| !held.holds() && held.deleted_ms.is_some();

    // Mostly nothing is over yet, as at each opening: then it's a look alone, and no act, which may have to read the whole document (cl-1915).
    let lock = folder.lock()?;
    if !lock.assets.iter().any(|(key, held)| set_aside(key) && (ended(held) || emptied(held))) {
        return Ok(next_due(&lock, window, now));
    }

    // Compute live set and commit lock mutations atomically inside `folder.act()`.
    // All disk unlinks happen strictly *after* SQLite commits.
    let (next, freed, paths, films) = folder.act(|| {
        let lock = folder.lock()?;
        // A render asked for may still read what's set aside, as it was asked (a pickup from a take deleted since, a mention of a box deleted
        // since): that waits for the render, and the walk's end looks again (`opened`), so no purge fails a render.
        // So does one whose take's file is on its way: come after its take was gone, it would be named by nothing, and stay.
        let due: Vec<(&String, &super::folder::Asset)> = lock.assets.iter().filter(|(key, held)| set_aside(key) && ended(held)).collect();
        let used = if due.is_empty() { Used::default() } else { Used::of(folder, &lock) };
        let gone: Vec<String> = due.into_iter().filter(|(_, held)| !used.uses(held)).map(|(key, _)| key.clone()).collect();
        // What's due and waits for a render is looked at a try later at the latest: never due now, which would look again at once.
        let next_due = |lock: &Lock, window: i64| next_due(lock, window, now);
        // Its history read only for a box emptied, already or now: a start looks at every project. One emptied now is forgotten only once the
        // history no longer reaches it, so its Undo still says it can't come back.
        let oldest = match !gone.is_empty() || lock.assets.iter().any(|(key, held)| set_aside(key) && emptied(held)) {
            true => history::oldest_ms(folder).unwrap_or(i64::MAX),
            false => i64::MAX,
        };
        let forgotten = |held: &super::folder::Asset| emptied(held) && held.deleted_ms.is_some_and(|at| at < oldest);
        let stubs = lock.assets.iter().any(|(key, held)| set_aside(key) && forgotten(held));
        // Run rows that keep nothing: a file of a take's run landed after its run arrived was listed as a loose row,
        // which goes when its purged version's run goes. And a search's, of a picture that a take which goes has or had kept.
        let gone_versions: Vec<&super::folder::Version> = gone.iter().flat_map(|key| lock.assets[key].on_record()).collect();
        let late = |row: &RunFile| gone_versions.iter().any(|version| row.of(version) && version.files.values().any(|file| *file == row.sha256));
        let made: BTreeSet<&String> = gone_versions.iter().flat_map(|version| version.made()).collect();
        // A chat's answer had only what it saw.
        let takes: BTreeSet<&str> = gone_versions.iter().filter(|version| version.turn.is_none()).map(|version| version.id.as_str()).collect();
        let mut before: BTreeSet<String> = if takes.is_empty() { BTreeSet::new() } else { folder.document()?.map(|document| document.ever_had(&takes)).unwrap_or_default() };
        let shown = |row: &RunFile| row.function.starts_with(api::calcifer::goes::FRAME_FINDER) && (made.contains(&row.sha256) || before.contains(&row.sha256));
        let on_its_way = |row: &RunFile| lock.walk.runs.contains_key(&row.run) || lock.pending.values().any(|pending| pending.run == row.run);
        let mut stray: BTreeSet<RowKey> = lock.runs.iter().filter(|row| !on_its_way(row) && (late(row) || shown(row))).map(row_key).collect();
        if gone.is_empty() && !stubs && stray.is_empty() {
            return Ok((next_due(&lock, window), BTreeSet::new(), vec![], vec![]));
        }
        let doc = Doc::load(folder)?;
        let (kept, seen) = kept_and_seen(&doc, &lock, &gone, &stray);
        let strays = lock.runs.iter().filter(|row| stray.contains(&row_key(row))).map(|row| row.sha256.clone());
        let went = || gone.iter().map(|key| &lock.assets[key]);
        // What a chat that's gone saw is still another chat's, if it was given to both.
        let its = went().flat_map(super::folder::Asset::seen).filter(|sha256| !seen.contains(*sha256));
        // What a box had only named itself, now or earlier, or a take had earlier, another's edit or draft can name too: its Undo puts it back.
        before.retain(|sha256| lock.files.contains_key(sha256));
        before.extend(went().flat_map(|held| held.held_media.iter().cloned()));
        before.retain(|sha256| !made.contains(sha256));
        let files = went().flat_map(super::folder::Asset::made).chain(its).chain(&before).cloned();
        let mut freed: BTreeSet<String> = files.chain(strays).filter(|sha256| !kept.contains(sha256)).collect();
        if !before.is_empty() {
            let (over, stay): (Vec<_>, Vec<_>) = lock.assets.iter().partition(|(key, held)| set_aside(key) && held.lapsed(now));
            // Undo can have brought one back since, without its files and beside this row: what it names counts again.
            let back = |held: &super::folder::Asset| if held.id.is_empty() { doc.find(&held.name).is_some() } else { doc.assets.iter().any(|asset| asset.id == held.id) };
            let boxes: Vec<_> = over.into_iter().filter(|(_, held)| !back(held)).map(|(_, held)| history::Its::with(&held.id, &held.name, held.on_record())).collect();
            let takes = stay.into_iter().flat_map(|(_, held)| held.on_record()).chain(lock.pending.values().map(|pending| &pending.version));
            let named = history::named_beside(folder, &boxes, takes)?;
            freed.retain(|sha256| !before.contains(sha256) || named.as_ref().is_some_and(|named| !named.has(sha256)));
        }
        // What a chat was shown of a film that goes, if nothing else has it: also where the search it's from is the last one and still lists it.
        let of_film: BTreeSet<&String> = moments(&lock).filter(|(_, film)| freed.contains(*film)).map(|(moment, _)| moment).collect();
        if !of_film.is_empty() {
            stray.extend(lock.runs.iter().filter(|row| !on_its_way(row) && row.function.starts_with(api::calcifer::goes::FRAME_FINDER) && of_film.contains(&row.sha256)).map(row_key));
            let (kept, _) = kept_and_seen(&doc, &lock, &gone, &stray);
            freed.extend(of_film.into_iter().filter(|moment| !kept.contains(*moment)).cloned());
        }
        let paths: Vec<PathBuf> = freed
            .iter()
            .filter_map(|sha256| lock.files.get(sha256))
            .filter_map(|file| folder.path(&file.path))
            .collect();
        let films: Vec<String> = gone
            .iter()
            .map(|key| &lock.assets[key])
            .filter(|held| held.versions.iter().any(|version| !version.clips.is_empty()))
            .map(|held| cut_name(&held.name))
            .collect();
        let next = std::cell::Cell::new(None);
        if !gone.is_empty() || !stray.is_empty() { folder.owe_copies()?; }
        folder.update_lock(|lock| {
            for (key, held) in lock.assets.iter_mut().filter(|(key, _)| set_aside(key)) {
                if gone.contains(key) {
                    held.versions.clear();
                    held.discarded.clear();
                    held.films.clear();
                    held.unread.clear();
                    held.held = None;
                    held.held_media.clear();
                    held.deleted_ms.get_or_insert(now);
                }
            }
            lock.assets.retain(|key, held| !(set_aside(key) && forgotten(held)));
            lock.runs.retain(|row| !stray.contains(&row_key(row)));
            lock.files.retain(|sha256, _| !freed.contains(sha256));
            next.set(next_due(lock, window));
        })?;
        Ok((next.get(), freed, paths, films))
    })?;
    if freed.is_empty() && paths.is_empty() && films.is_empty() {
        return Ok(next);
    }
    forget_files(&folder.dir, &freed, &paths);
    for name in &films {
        let mut comps = Path::new(name).components();
        if !matches!(comps.next(), Some(std::path::Component::Normal(_))) || comps.next().is_some() {
            continue;
        }
        for film in [folder.dir.join(name), folder.dir.join(Path::new(name).with_extension("otio"))] {
            if std::fs::symlink_metadata(&film).is_ok_and(|meta| meta.file_type().is_file()) {
                let _ = std::fs::remove_file(film);
            }
        }
    }
    Ok(next)
}

/// The file at `path` goes; one that can't is said.
pub(super) fn remove(path: &Path) {
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_file())
        && let Err(error) = std::fs::remove_file(path)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        warn!(kind = %error.kind(), "a file that was deleted for good stays");
    }
}

/// Every file something still in the project holds: its boxes' versions, discarded too, their pins and a cut's clips, what's on its way,
/// a run's outputs, and what a box Undo can still bring back holds.
/// A run row, by its run (id and number) and its file.
pub(super) type RowKey = (Option<String>, u64, String);

fn row_key(row: &RunFile) -> RowKey {
    (row.run_id.as_ref().map(|id| id.as_str().to_owned()), row.run, row.sha256.clone())
}

pub(super) fn kept(doc: &Doc, lock: &Lock, gone: &[String], stray: &BTreeSet<RowKey>) -> BTreeSet<String> {
    let (mut kept, seen) = kept_and_seen(doc, lock, gone, stray);
    kept.extend(seen);
    kept
}

/// The same, and apart from them what only a chat saw, which holds no file whose own box or take is gone for good.
fn kept_and_seen(doc: &Doc, lock: &Lock, gone: &[String], stray: &BTreeSet<RowKey>) -> (BTreeSet<String>, BTreeSet<String>) {
    let live = |key: &str| doc.find(key).is_some();
    // A question on its way is still sent what it names.
    let mut kept: BTreeSet<String> = lock.pending.values().flat_map(|pending| pending.version.kept()).cloned().collect();
    let mut seen = BTreeSet::new();
    kept.extend(doc.assets.iter().filter_map(|asset| asset.pin.clone()));
    media_refs::retain(doc, lock, &mut kept);
    for (key, held) in &lock.assets {
        // One that Undo can bring back, or that a render still uses.
        let stays = key.contains(TOMBSTONE) && !gone.contains(key);
        if live(key) || stays {
            kept.extend(held.made().chain(held.unread.iter().flat_map(|unread| &unread.hashes)).cloned());
            seen.extend(held.seen().cloned());
            kept.extend(held.on_record().flat_map(|version| &version.clips).filter_map(|clip| clip.sha256.clone()));
        }
    }
    kept.extend(lock.runs.iter().filter(|row| !stray.contains(&row_key(row))).map(|row| row.sha256.clone()));
    // What a run on its way landed already.
    kept.extend(lock.walk.landing.iter().map(|row| row.sha256.clone()));
    (kept, seen)
}

/// The moments that chats were shown, each with its film.
fn moments(lock: &Lock) -> impl Iterator<Item = (&String, &String)> {
    lock.assets.values().flat_map(super::folder::Asset::on_record).filter_map(|version| version.turn.as_ref()).flat_map(super::chat::Turn::moments)
}

/// When the next box set aside in `lock` is due to go. One that's due by `now` and still there waits for a render.
fn next_due(lock: &Lock, window: i64, now: i64) -> Option<i64> {
    let due = (lock.assets.iter()).filter(|(key, held)| key.contains(TOMBSTONE) && held.holds()).filter_map(|(_, held)| held.deleted_ms).map(|at| at + window);
    due.map(|at| if at <= now { now + AGAIN.as_millis() as i64 } else { at }).min()
}

/// What the renders on record of a project still use: each reads the project as it was asked.
#[derive(Default)]
pub(super) struct Used {
    /// Something of them can't be told, so it may be any box.
    pub any: bool,
    /// The boxes they read, by id and by name key: a row whose box came back without it isn't that box's any more (`crdt::part_rows`).
    boxes: BTreeSet<String>,
    /// The runs whose files are on their way: a box that has the take of one waits for them.
    pub runs: BTreeSet<u64>,
    /// The files that what they read names itself: a box that has one waits, or nothing would take that file later.
    pub files: BTreeSet<String>,
}

impl Used {
    pub(super) fn of(folder: &Folder, lock: &Lock) -> Self {
        let mut used = Self { runs: lock.walk.runs.keys().copied().collect(), ..Self::default() };
        // What a run on its way makes is its box's, and what it reads is its render's.
        used.boxes.extend(lock.pending.values().flat_map(|pending| [pending.box_id.clone(), graph::name_key(&pending.asset)]).filter(|key| !key.is_empty()));
        used.any = lock.pending.values().any(|pending| pending.box_id.is_empty() || !lock.walk.asks.iter().any(|ask| ask.id == pending.ask));
        // A moment that a question on its way holds keeps its film, or nothing would take it once that has gone.
        let sent: BTreeSet<&String> = lock.pending.values().flat_map(|pending| pending.version.kept()).collect();
        if !sent.is_empty() { used.files.extend(moments(lock).filter(|(moment, _)| sent.contains(moment)).map(|(_, film)| film.clone())); }
        // Asks of the same words share them: a project may have thousands of boxes.
        let mut docs: BTreeMap<&str, Doc> = BTreeMap::new();
        for ask in &lock.walk.asks {
            if used.any {
                break;
            }
            if !docs.contains_key(ask.digest.as_str()) && let Ok(doc) = folder.asked(ask).and_then(|written| Doc::of(folder, &written, lock)) {
                docs.insert(&ask.digest, doc);
            }
            used.any = !docs.get(ask.digest.as_str()).is_some_and(|doc| used.reads(ask, doc, lock));
        }
        used
    }

    /// What `ask` reads, by `doc`, the project as it was asked. False: it can't be told.
    fn reads(&mut self, ask: &super::folder::Ask, doc: &Doc, lock: &Lock) -> bool {
        let mut names: Vec<&str> = ask.takes.iter().map(|take| take.asset.as_str()).collect();
        names.extend(lock.pending.values().filter(|pending| pending.ask == ask.id).map(|pending| pending.asset.as_str()));
        if names.is_empty() {
            return false;
        }
        for pickup in ask.takes.iter().filter_map(|take| take.pickup.as_ref()) {
            let Some(from) = graph::mentions(&pickup.take).first().and_then(|said| graph::mention(said)) else { return false };
            names.push(from.name);
        }
        let Some(mut next) = names.into_iter().map(|name| doc.find(name)).collect::<Option<Vec<usize>>>() else { return false };
        let mut seen = BTreeSet::new();
        while let Some(i) = next.pop() {
            if !seen.insert(i) {
                continue;
            }
            let asset = &doc.assets[i];
            // A mention of one certain take is only in `reads`, a text box's only in `inlined`.
            next.extend(doc.upstream[i].iter().chain(&asset.inlined).copied().chain(asset.reads.iter().map(|read| read.asset)));
            self.boxes.extend([asset.id.clone(), graph::name_key(&asset.name)].into_iter().filter(|key| !key.is_empty()));
            self.files.extend(asset.pin.iter().cloned().chain(media_refs::of_asset(asset).map(str::to_owned)));
        }
        true
    }

    pub(super) fn uses(&self, held: &super::folder::Asset) -> bool {
        self.any || self.boxes.contains(&held.id) || self.boxes.contains(&graph::name_key(&held.name)) || held.files().any(|file| self.files.contains(file)) || held.on_record().any(|version| version.run.is_some_and(|run| self.runs.contains(&run)))
    }
}

/// The files at `paths` go, those of `freed`, with what's made of them: that first, so once a file is gone, all of it is, and again after them,
/// for what was still being made.
pub(super) fn forget_files(dir: &Path, freed: &BTreeSet<String>, paths: &[std::path::PathBuf]) {
    super::thumbs::end_copies_of(freed);
    forget_derived(dir, freed);
    paths.iter().for_each(|path| remove(path));
    forget_derived(dir, freed);
}

/// What Calcifer made of each of `freed` and keeps by its hash in the project's own store, gone: thumbnails, posters and previews (`<hex>-…`).
pub(super) fn forget_derived(dir: &Path, freed: &BTreeSet<String>) {
    if freed.is_empty() { return; }
    let hexes: Vec<&str> = freed.iter().map(|sha256| sha256.trim_start_matches("sha256:")).collect();
    for entry in std::fs::read_dir(dir.join(super::thumbs::STORE)).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if hexes.iter().any(|hex| name.strip_prefix(hex).is_some_and(|rest| rest.starts_with(['-', '.']))) { remove(&entry.path()); }
    }
}
