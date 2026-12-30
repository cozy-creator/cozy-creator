//! Single-writer retention regime (`tfs-315`, `tfs-316`). What roots an object:
//!
//! - an in-process [`Hold`] (open checkpoint, writer, active operation) or durable worker lease
//!   owned by [`super::StoreWriter`] (`leases/<id>.json`);
//! - a header file that `open(path)` opened (`files/<sha256 of the path>`), till that file is seen to
//!   hold another or to be gone. One that can't be read, or whose disk is away, still roots it all;
//! - a `local/` model ref.
//!
//! Everything else is cache. A use (`uses/<name>`: the digests it keeps, its mtime the last use)
//! keeps them and `snapshots/<name>/` while the disk has room; a use a live hold or lease names is
//! in use now. On a low disk the least recently used go first. Nothing is deleted for its age.

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, RwLock, RwLockReadGuard};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use super::gc::{Collected, For};
use super::writer::LeaseGate;
use super::{fail, invalid, is_digest, platform, Result, Store};
use crate::format::{Header, Model, ObjectRef};

/// Under `uses/`: the headers of the checkpoints only a guess brought (`Store::guess`).
pub(super) const GUESSED: &str = ".guessed";

/// In-process RAII pin keeping digests rooted against GC and LRU eviction until dropped.
/// Replaces legacy cross-process `holds/<pid>-<n>` flock files (`tfs-315`).
#[derive(Debug)]
pub struct Hold {
    id: u64,
    leases: Arc<Mutex<LeaseGate>>,
    gc_lock: Arc<RwLock<u64>>,
}

impl Hold {
    #[doc(hidden)]
    pub fn new(store: &Store, digests: impl IntoIterator<Item = String>) -> Result<Arc<Hold>> {
        let _gc = store.gc_read();
        Ok(Self::new_locked(store, digests))
    }

    pub(super) fn new_locked(store: &Store, digests: impl IntoIterator<Item = String>) -> Arc<Hold> {
        let id = store
            .leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert_hold(digests.into_iter().collect());
        Arc::new(Hold { id, leases: Arc::clone(&store.leases), gc_lock: Arc::clone(&store.gc_lock) })
    }

    /// Brief in-process shared guard keeping single-writer GC out between finishing an admission
    /// and extending this hold with the newly installed digest (zero disk locks).
    #[doc(hidden)]
    pub fn gc_read(&self) -> RwLockReadGuard<'_, u64> {
        self.gc_lock.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Pin additional digests under this same in-process hold.
    pub fn extend(&self, digests: impl IntoIterator<Item = String>) -> Result<()> {
        self.leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_hold(self.id, digests);
        Ok(())
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.leases.lock().unwrap_or_else(PoisonError::into_inner).remove_hold(self.id);
    }
}

/// `files/<id>`: a header file outside the store's own data.
#[derive(Serialize, Deserialize)]
struct FileRoot {
    path: PathBuf,
    header: ObjectRef,
    /// The disk the file was on (`platform::durable::device`).
    #[serde(default)]
    disk: Option<u64>,
}

/// What's seen of a `FileRoot`'s file.
enum Seen {
    Holds(Header),
    /// It holds another header, or its disk is there and it isn't.
    Gone,
    /// It can't be read, or its disk is away.
    CantTell,
}

impl FileRoot {
    fn seen(&self) -> Seen {
        match fs::metadata(&self.path) {
            Ok(meta) if !meta.is_file() || meta.len() != self.header.length => Seen::Gone,
            Ok(_) => match fs::read(&self.path) {
                Ok(bytes) if ObjectRef::of(&bytes) == self.header => Header::from_cbor(&bytes).map_or(Seen::CantTell, Seen::Holds),
                Ok(_) => Seen::Gone,
                Err(_) => Seen::CantTell,
            },
            Err(e) if absent(&e) && self.disk_is_there() => Seen::Gone,
            Err(_) => Seen::CantTell,
        }
    }

    /// Whether what's left of the file's path is on the disk it was on. Of a drive that's away, that's the folder it was mounted on, or
    /// one above it.
    fn disk_is_there(&self) -> bool {
        for folder in self.path.ancestors().skip(1) {
            match platform::durable::device(folder).map_err(io::Error::from) {
                Ok(disk) => return self.disk == Some(disk),
                Err(e) if absent(&e) => {}
                Err(_) => return false,
            }
        }
        false
    }
}

fn absent(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory)
}

/// What the use at `path` keeps (None when absent). Uses aren't flushed, so a power loss may leave one empty, which in an encrypted
/// project can't even be opened (cl-1527). Like an empty one, one that can't be read keeps only what it's named after, till its next use.
fn lines(path: &Path) -> Option<BTreeSet<String>> {
    match fs::read_to_string(path) {
        Ok(text) => Some(text.lines().map(str::to_owned).collect()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => {
            tracing::warn!("tensorfs: a record of use can't be read, {}: {e}", path.display());
            Some(BTreeSet::new())
        }
    }
}

pub(super) fn list(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(fail("list", dir)(e)),
    };
    entries.map(|e| e.map(|e| e.path()).map_err(fail("list", dir))).collect()
}

/// A recorded use: its name and when it was last used, and what it keeps.
pub(super) struct Use {
    pub name: String,
    pub used: SystemTime,
    pub digests: BTreeSet<String>,
}

impl Store {
    pub fn hold(&self, objects: &[ObjectRef]) -> Result<Arc<Hold>> {
        Hold::new(self, objects.iter().map(|o| o.sha256.clone()))
    }

    /// Records a use of `objects` under `name` (a digest): they and `snapshots/<name>/` stay
    /// until disk pressure evicts them LRU. A use only ever adds what it keeps.
    pub fn used<'a>(&self, name: &str, objects: impl IntoIterator<Item = &'a ObjectRef>) -> Result<()> {
        let _gc = self.gc_read();
        self.used_locked(name, objects)
    }

    pub(super) fn used_locked<'a>(&self, name: &str, objects: impl IntoIterator<Item = &'a ObjectRef>) -> Result<()> {
        let path = self.root.join("uses").join(name);
        if !is_digest(name) {
            return Err(invalid(&path, "a use is named by a digest"));
        }
        let _uses = self.uses_lock.lock().unwrap_or_else(PoisonError::into_inner);
        let old = lines(&path);
        let mut keep = old.clone().unwrap_or_default();
        keep.extend(objects.into_iter().map(|o| o.sha256.clone()));
        if old.as_ref() == Some(&keep) {
            return touch(&path);
        }
        let text: String = keep.iter().map(|d| format!("{d}\n")).collect();
        self.commit(&path, text.as_bytes(), false)
    }

    /// Says the checkpoint whose header is `header` (a digest) came for a guess (`guessed`), or that
    /// a call read it: on a short disk what only a guess brought goes first, before a derived page
    /// or any checkpoint a call read (`collect_guessed`, cl-1104).
    pub fn guess(&self, header: &str, guessed: bool) -> Result<()> {
        let dir = self.root.join("uses").join(GUESSED);
        let path = dir.join(header);
        if !is_digest(header) {
            return Err(invalid(&path, "a guess is named by its header's digest"));
        }
        match guessed {
            true => {
                ::platform::durable::create_dir_below(&self.root, &dir).map_err(fail("create", &dir))?;
                File::create(&path).map(drop).map_err(fail("create", &path))
            }
            false => match fs::remove_file(&path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => Err(fail("remove", &path)(e)),
                _ => Ok(()),
            },
        }
    }

    /// The headers of the checkpoints only a guess brought (`guess`).
    pub(super) fn guesses(&self) -> BTreeSet<String> {
        let marked = list(&self.root.join("uses").join(GUESSED)).unwrap_or_default();
        marked.iter().filter_map(|path| path.file_name()?.to_str().map(str::to_owned)).collect()
    }

    /// Roots `header`, and all it names, till the file at `path` is seen not to hold it any more: one record per path, so opening
    /// another header there replaces it. The header is put here too: it says what to keep while the file can't be read.
    pub fn root_file(&self, path: &Path, header: &ObjectRef) -> Result<()> {
        let path = platform::durable::canonical(path).map_err(|e| fail("resolve", path)(e.into()))?;
        let id = ObjectRef::of(path.as_os_str().as_encoded_bytes()).sha256;
        let record = self.root.join("files").join(id);
        let _kept = self.put_file_pinned(&path, Some(header))?;
        let disk = platform::durable::device(&path).map_err(|e| fail("stat", &path)(e.into()))?;
        let root = FileRoot { path, header: header.clone(), disk: Some(disk) };
        let bytes = serde_json::to_vec(&root).map_err(|e| invalid(&record, e))?;
        let _gc = self.gc_read();
        self.commit(&record, &bytes, true)
    }

    /// What the roots keep, each digest once; reaps vanished file roots.
    pub(super) fn roots(&self) -> Result<BTreeSet<String>> {
        Ok(self.holders()?.into_keys().collect())
    }

    /// What the roots keep, with the processes whose live holds/leases keep each: 0 for a header
    /// file, `local/` ref, or non-PID lease. Reaps vanished file roots; callers hold `gc_write`.
    pub(super) fn holders(&self) -> Result<HashMap<String, BTreeSet<u32>>> {
        self.holders_except(None, true)
    }

    /// A targeted removal releases its own local ref, but no other retention source.
    /// `reap` MUST only be `true` under exclusive GC; read-only callers (`Store::room`) pass
    /// `reap = false` so they never unlink file roots.
    pub(crate) fn holders_except(&self, removed_ref: Option<&str>, reap: bool) -> Result<HashMap<String, BTreeSet<u32>>> {
        let mut roots = self.leases.lock().unwrap_or_else(PoisonError::into_inner).holders();
        let mut root = |digest: String, pid: u32| {
            roots.entry(digest).or_default().insert(pid);
        };
        for record in list(&self.root.join("files"))? {
            let bytes = fs::read(&record).map_err(fail("read", &record))?;
            let file: FileRoot = serde_json::from_slice(&bytes).map_err(|e| invalid(&record, e))?;
            match file.seen() {
                Seen::Holds(header) => header.objects().chain([&file.header]).for_each(|o| root(o.sha256.clone(), 0)),
                Seen::CantTell => self.closure(&file.header)?.into_iter().for_each(|o| root(o.sha256, 0)),
                Seen::Gone => {
                    if reap {
                        self.remove_record(&record)?;
                    }
                    continue;
                }
            }
            // A header file inside a snapshot keeps its folder.
            if let Ok(inside) = file.path.strip_prefix(self.root.join("snapshots")) {
                inside.iter().next().and_then(|n| n.to_str()).into_iter().for_each(|n| root(n.to_owned(), 0));
            }
        }
        for model in self.refs()?.iter().filter(|r| local(r) && removed_ref.is_none_or(|name| !r.name.eq_ignore_ascii_case(name))) {
            for tree in model.roots() {
                self.closure(tree)?.into_iter().for_each(|o| root(o.sha256, 0));
            }
        }
        Ok(roots)
    }

    /// Every recorded use; one a root names is used now (touched on disk when `touch_rooted` is true).
    pub(super) fn uses(&self, roots: &BTreeSet<String>, touch_rooted: bool) -> Result<Vec<Use>> {
        let mut uses = Vec::new();
        for path in list(&self.root.join("uses"))? {
            let Some(name) = path.file_name().and_then(|n| n.to_str()).filter(|n| is_digest(n)) else {
                continue;
            };
            let Some(digests) = lines(&path) else { continue };
            let used = if roots.contains(name) {
                // On a full disk an encrypted one that a power loss emptied can't be opened, and making room mustn't stop at it.
                if touch_rooted {
                    touch(&path).unwrap_or_else(|e| tracing::warn!("tensorfs: {e}"));
                }
                SystemTime::now()
            } else {
                fs::metadata(&path).and_then(|m| m.modified()).map_err(fail("stat", &path))?
            };
            uses.push(Use { name: name.to_owned(), used, digests });
        }
        Ok(uses)
    }

    /// Cache upkeep on incoming bytes and checkpoint opens: while the disk is short of `incoming`
    /// bytes and a reserve, drop the least recently used (nothing is ever evicted for age alone,
    /// tfs-311). False when `incoming` still does not fit.
    ///
    /// On a disk that models share (`share_disk`) no model goes here: a person hears of each that does, and here nobody would say it. Files
    /// go there only once it's really full (`lacks`), or an upload would push out what came just before it.
    ///
    /// Order (cl-1081): machine garbage (`on_short`, ending idle executors whose open models alone
    /// keep room), cut fetches' partials, speculative guesses (`collect_guessed`, cl-1104), derived
    /// pages (`crate::derived::give_back`), then LRU models no active hold or lease pins.
    pub fn maintain(&self, incoming: u64) -> Result<bool> {
        self.keeps_free(incoming, false)
    }

    /// What the disk lacks for `incoming` bytes of a `model`'s, or of anything else: that keeps free what models do elsewhere, but on a disk
    /// they share, where they leave far more, only what no write may take (`room_for_files`).
    fn lacks(&self, incoming: u64, model: bool) -> Result<u64> {
        if model || self.models_leave() == 0 {
            return shortfall(&self.root, incoming, 0);
        }
        let (free, leaves) = super::room_for_files(&self.root)?;
        Ok(leaves.saturating_add(incoming.max(1)).saturating_sub(free))
    }

    /// `maintain` for bytes that are a `model`'s, or not.
    pub(super) fn keeps_free(&self, incoming: u64, model: bool) -> Result<bool> {
        if !self.cache {
            return Ok(true);
        }
        let short = || self.lacks(incoming, model);
        if short()? == 0 {
            return Ok(true);
        }
        // Machine garbage goes first, strictly outside `gc_lock` because `on_short` calls
        // `Store::room()` (which acquires `gc_lock.read()`).
        let reclaim = || -> Result<bool> {
            Ok(match (self.reclaim.get(), short()?) {
                (Some(reclaim), 1..) => (reclaim.0)(incoming),
                _ => false,
            })
        };
        let ended = reclaim()?;
        let run_upkeep = || -> Result<bool> {
            let mut collections = self.gc_write();
            if short()? > 0 {
                if let Err(e) = self.upkeep(&short) {
                    tracing::warn!("tensorfs: cache upkeep skipped: {e}");
                }
                *collections += 1;
            }
            Ok(short()? == 0)
        };

        let mut fits = short()? == 0;
        if !fits {
            fits = run_upkeep()?;
        }
        if !fits && incoming > 0 && !ended {
            reclaim()?;
            fits = short()? == 0;
        }
        if !fits && incoming > 0 {
            fits = run_upkeep()?;
        }
        if !fits && incoming > 0 {
            tracing::warn!(
                "tensorfs: {} doesn't fit in {} ({} short): what's left is in use, or goes only when a person says so",
                super::gc::size(incoming),
                self.root.display(),
                super::gc::size(short()?)
            );
        }
        Ok(fits)
    }

    /// Frees room for `incoming` bytes now: cut fetches' partials, guesses, derived pages, then LRU
    /// unheld lanes until it fits, but no model on a disk they share. Never call from inside `on_short`.
    pub fn make_room(&self, incoming: u64) -> Result<Collected> {
        self.room_made(incoming, 0, For::Files)
    }

    /// `make_room` for a model's bytes. On a disk this store shares (`share_disk`) what nobody chose goes for them (cut fetches'
    /// partials, guesses, derived pages, what nothing refers to), and then the models that go unasked, if they make the room.
    pub fn make_room_for_model(&self, incoming: u64) -> Result<Collected> {
        self.room_made(incoming, self.models_leave(), For::Model)
    }

    fn room_made(&self, incoming: u64, leaves: u64, room_for: For) -> Result<Collected> {
        if !self.cache {
            return Ok(Collected::default());
        }
        self.ensure_not_reconciling()?;
        let short = || match room_for {
            For::Files => self.lacks(incoming, false),
            _ => shortfall(&self.root, incoming, leaves),
        };
        let mut collections = self.gc_write();
        let mut all = Collected::default();
        if short()? > 0 {
            self.drop_partials()?;
        }
        if short()? > 0 {
            all.add(self.collect_guessed(short()?, room_for)?);
        }
        if short()? > 0 {
            crate::derived::give_back(&self.root, short()?);
        }
        loop {
            let need = short()?;
            if need == 0 {
                break;
            }
            let collected = self.collect(need, Duration::ZERO, false, room_for)?;
            let done = collected.uses.is_empty();
            all.add(collected);
            if done {
                break;
            }
        }
        *collections += 1;
        Ok(all)
    }

    /// What the cache could give up now (`Room`): each lane, what it keeps and who holds it, and
    /// what nothing keeps (unreferenced objects, derived pages, inactive cut partials).
    pub fn room(&self) -> Result<Room> {
        let _gc = self.gc_read();
        let holders = self.holders_except(None, false)?;
        let roots: BTreeSet<String> = holders.keys().cloned().collect();
        let uses = self.uses(&roots, false)?;
        let objects = self.objects()?;
        let names = self.names();
        let lanes = super::gc::lanes(&uses);
        let count = super::gc::keepers(&lanes);
        let kept: BTreeSet<&str> = count.keys().copied().collect();
        let spare: u64 = objects
            .iter()
            .filter(|(sha, _)| !kept.contains(sha.as_str()) && !roots.contains(*sha))
            .map(|(_, (length, _))| length)
            .sum::<u64>()
            + crate::derived::spare(&self.root)
            + self.cut()?;
        let lanes = lanes
            .iter()
            .map(|lane| RoomLane {
                name: lane.name(&names),
                names: lane.names(&names),
                used: lane.used,
                holders: holders
                    .iter()
                    .filter(|(digest, _)| lane.held_by(digest, &count))
                    .flat_map(|(_, pids)| pids.iter().copied())
                    .collect(),
                digests: lane.digests.iter().map(|d| d.to_string()).collect(),
            })
            .collect();
        let lengths = objects.into_iter().map(|(sha, (length, _))| (sha, length)).collect();
        Ok(Room { lanes, spare, lengths, holders })
    }

    /// What fetches that were cut have of the disk.
    pub fn cut(&self) -> Result<u64> {
        let active = self.active.lock().unwrap_or_else(PoisonError::into_inner).partials.clone();
        let cut = |entry: &PathBuf| {
            let rest = entry.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("partial-"));
            rest.is_some_and(|rest| !active.contains_key(rest.strip_suffix(".held").unwrap_or(rest)))
        };
        Ok(list(&self.root.join("tmp"))?.iter().filter(|entry| cut(entry)).filter_map(|entry| fs::metadata(entry).ok()).map(|m| platform::durable::allocated(&m)).sum())
    }

    /// When a collection last removed an object (`stamp_eviction`).
    pub fn evicted_at(&self) -> Option<SystemTime> {
        fs::metadata(self.root.join("uses").join(".evicted")).and_then(|m| m.modified()).ok()
    }

    pub(super) fn stamp_eviction(&self) -> Result<()> {
        let path = self.root.join("uses").join(".evicted");
        let file = OpenOptions::new().create(true).truncate(false).write(true).open(&path).map_err(fail("create", &path))?;
        file.set_modified(SystemTime::now()).map_err(fail("touch", &path))
    }

    fn upkeep(&self, short: &dyn Fn() -> Result<u64>) -> Result<()> {
        if short()? > 0 {
            self.drop_partials()?;
        }
        if short()? > 0 {
            self.collect_guessed(short()?, For::Files)?;
        }
        if short()? > 0 {
            crate::derived::give_back(&self.root, short()?);
        }
        loop {
            let need = short()?;
            if need == 0 || self.collect(need, Duration::ZERO, false, For::Files)?.uses.is_empty() {
                return Ok(());
            }
        }
    }
}

/// What a store could give up for bytes coming in (`Store::room`).
pub struct Room {
    /// Each lane, least recently used first.
    pub lanes: Vec<RoomLane>,
    /// What nothing keeps, freed by any collection.
    pub spare: u64,
    lengths: HashMap<String, u64>,
    /// The processes that hold each object.
    holders: HashMap<String, BTreeSet<u32>>,
}

/// One lane of a `Room`: its model as people name it, its last use, and the processes whose live
/// holds/leases keep it (0: a root no process ending lets go).
pub struct RoomLane {
    pub name: String,
    /// All that it's called; none: a run's files.
    pub names: BTreeSet<String>,
    pub used: SystemTime,
    pub holders: BTreeSet<u32>,
    digests: BTreeSet<String>,
}

impl RoomLane {
    /// Whether it keeps object `sha256`: a checkpoint's lane keeps its header.
    pub fn keeps(&self, sha256: &str) -> bool {
        self.digests.contains(sha256)
    }
}

impl Room {
    /// The bytes dropping every lane `may` takes would free, with what nothing keeps: an object
    /// goes only once no other lane keeps it, and each process that holds it holds one of those lanes that keep it, and lets it go.
    pub fn freed(&self, may: impl Fn(&RoomLane) -> bool) -> u64 {
        self.spare + self.gone(may).values().sum::<u64>()
    }

    /// The objects that would go so, and the bytes of each.
    pub fn gone(&self, may: impl Fn(&RoomLane) -> bool) -> HashMap<&str, u64> {
        let kept: BTreeSet<&str> = self.lanes.iter().filter(|l| !may(l)).flat_map(|l| l.digests.iter().map(String::as_str)).collect();
        let mut gone: HashMap<&str, BTreeSet<u32>> = HashMap::new();
        for lane in self.lanes.iter().filter(|l| may(l)) {
            for digest in lane.digests.iter().map(String::as_str).filter(|d| !kept.contains(d)) {
                gone.entry(digest).or_default().extend(&lane.holders);
            }
        }
        gone.retain(|digest, lets| self.holders.get(*digest).is_none_or(|holders| holders.is_subset(lets)));
        gone.into_keys().map(|digest| (digest, self.lengths.get(digest).copied().unwrap_or(0))).collect()
    }

    /// What each lane `may` takes keeps, and the bytes of it that would go (`gone`).
    pub fn going(&self, may: impl Fn(&RoomLane) -> bool) -> Vec<(BTreeSet<String>, u64)> {
        let gone = self.gone(&may);
        let each = self.lanes.iter().filter(|lane| may(lane));
        each.map(|lane| (lane.digests.clone(), lane.digests.iter().filter_map(|digest| gone.get(digest.as_str())).sum())).collect()
    }

    /// Bytes exclusively kept by `lane` (not kept by any other lane in this `Room`), ignoring
    /// active holds so diagnostics ("Still in use: ...") attribute held models accurately.
    pub fn lane_exclusive_bytes(&self, lane: &RoomLane) -> u64 {
        let kept: BTreeSet<&str> = self
            .lanes
            .iter()
            .filter(|l| !std::ptr::eq(*l, lane))
            .flat_map(|l| l.digests.iter().map(String::as_str))
            .collect();
        lane.digests
            .iter()
            .map(String::as_str)
            .filter(|d| !kept.contains(d))
            .map(|d| self.lengths.get(d).copied().unwrap_or(0))
            .sum()
    }
}

/// `local/` repos are never evicted.
fn local(model: &Model) -> bool {
    model.name.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("local/"))
}

/// Bytes missing for `incoming` and a reserve of 2% of the disk, within 1 to 10 GiB, or `leaves` where that's more.
fn shortfall(root: &Path, incoming: u64, leaves: u64) -> Result<u64> {
    let (free, reserve) = room_on(root)?;
    Ok(reserve.max(leaves).saturating_add(incoming.max(1)).saturating_sub(free))
}

/// The disk's free bytes under `root`, and the reserve no write takes: 2% of the disk, within 1 to 10 GiB.
pub(super) fn room_on(root: &Path) -> Result<(u64, u64)> {
    let space = platform::durable::space(root).map_err(platform("measure space", root))?;
    Ok((space.free, kept_from_models(space.total)))
}

fn kept_from_models(total: u64) -> u64 {
    (total / 50).clamp(1 << 30, 10 << 30)
}

fn touch(path: &Path) -> Result<()> {
    let file = OpenOptions::new().append(true).open(path).map_err(fail("open", path))?;
    file.set_modified(SystemTime::now()).map_err(fail("touch", path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    /// What says how much its disk has free, and what sets much of it aside: one at a time.
    static DISK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    fn disk() -> std::sync::MutexGuard<'static, ()> {
        DISK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn room_is_read_only_and_never_unlinks_file_roots() {
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());
        let obj = store.put_bytes(b"pinned-payload").unwrap();

        let missing_header = dir.path().join("vanished.cozytensors");
        fs::write(&missing_header, b"pinned-payload").unwrap();
        store.root_file(&missing_header, &obj).unwrap();
        fs::remove_file(&missing_header).unwrap();
        assert_eq!(list(&store.root().join("files")).unwrap().len(), 1);

        // `Store::room()` MUST be strictly read-only: never unlink file roots.
        let _room = store.room().unwrap();
        assert_eq!(
            list(&store.root().join("files")).unwrap().len(),
            1,
            "Store::room() must never unlink file root records"
        );

        // Under exclusive GC (`holders()` with `reap: true`), vanished file roots ARE reaped.
        let _gc = store.gc_write();
        let _ = store.holders().unwrap();
        assert!(
            list(&store.root().join("files")).unwrap().is_empty(),
            "exclusive GC should reap vanished file roots"
        );
    }

    #[test]
    fn in_memory_hold_creates_zero_hold_files_and_concurrent_room_keeps_live_holds() {
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());
        let store = store.origin();
        let obj = store.put_bytes(b"origin-payload").unwrap();

        let hold = store.hold(std::slice::from_ref(&obj)).unwrap();
        assert!(!store.root().join("holds").exists(), "in-memory Hold must never create holds/ directory");
        assert!(store.holders_except(None, false).unwrap().contains_key(&obj.sha256));
        drop(hold);
        assert!(!store.holders_except(None, false).unwrap().contains_key(&obj.sha256));

        // Concurrent `Hold::new` vs `Store::room()` stress test: every live hold stays visible.
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader_store = store.clone();
        let reader_stop = Arc::clone(&stop);
        let reader = thread::spawn(move || {
            while !reader_stop.load(std::sync::atomic::Ordering::Acquire) {
                let _ = reader_store.room().unwrap();
            }
        });
        for _ in 0..64 {
            let live = store.hold(std::slice::from_ref(&obj)).unwrap();
            let holders = store.holders_except(None, false).unwrap();
            assert!(
                holders.contains_key(&obj.sha256),
                "live Hold must stay visible during concurrent Store::room()"
            );
            drop(live);
        }
        stop.store(true, std::sync::atomic::Ordering::Release);
        reader.join().unwrap();
        assert!(!store.root().join("holds").exists());
    }

    /// What a disk keeps free is there for a run's files, and keeps models from taking it: of a small disk models get nothing and files nearly
    /// all, and of a large one files get 9 GiB more (cl-1522).
    #[test]
    fn a_runs_file_goes_where_a_model_is_refused() {
        const MB: u64 = 1_000_000;
        for (total, free, takes) in [(96 * MB, 88 * MB, true), (900 * MB, 893 * MB, true), (900 * MB, 6 * MB, false), (500_000 * MB, 5_000 * MB, true), (500_000 * MB, 900 * MB, false)] {
            assert!(free < kept_from_models(total), "{total} {free}");
            assert_eq!(free >= super::super::kept_from_files(total), takes, "{total} {free}");
        }
    }

    /// A model that's only here is kept by its name and its list. One of them that can't be read says nothing of its weights: nothing is
    /// deleted then.
    #[cfg(unix)]
    #[test]
    fn a_local_models_weights_stay_when_its_name_or_its_list_cannot_be_read() {
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());
        let weights = store.put_bytes(b"weights").unwrap();
        let header = crate::format::Header::new(vec![weights.clone()], None, vec![], Default::default()).unwrap();
        let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let tree = store.put_tree(&crate::format::Tree::of("bf16", header, &Default::default()).unwrap()).unwrap();
        store.update_ref("local/mine", |_| {
            let mut model = Model::new("local/mine");
            model.set_lane("1.0.0", "bf16", tree.clone());
            Some(model)
        }).unwrap();
        let clean = || store.collect_garbage(u64::MAX, Duration::ZERO);
        clean().unwrap();
        assert!(store.holds(&weights));

        let (names, aside) = (store.root().join("refs").join("local"), dir.path().join("aside"));
        fs::rename(&names, &aside).unwrap();
        std::os::unix::fs::symlink(&names, &names).unwrap();
        assert!(clean().is_err());
        assert!(store.holds(&weights), "its name can't be read");
        fs::rename(&names, dir.path().join("loop")).unwrap();
        fs::rename(&aside, &names).unwrap();

        // A folder opens like a file and fails at its first byte.
        let list = store.path(&tree).unwrap();
        fs::rename(&list, &aside).unwrap();
        fs::create_dir(&list).unwrap();
        assert!(clean().is_err());
        assert!(store.holds(&weights), "its list can't be read");
        fs::remove_dir(&list).unwrap();
        fs::rename(&aside, &list).unwrap();
        clean().unwrap();
        assert!(store.holds(&weights));
    }

    #[test]
    fn a_record_of_use_that_cannot_be_read_stops_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());
        let object = store.put_bytes(b"kept").unwrap();
        let record = store.root().join("uses").join(&object.sha256);
        store.used(&object.sha256, [&object]).unwrap();
        fs::write(&record, [0xff]).unwrap();
        assert_eq!(store.collect(0, Duration::MAX, false, For::Person).unwrap().objects, 0, "what it's named after stays");
        store.used(&object.sha256, [&object]).unwrap();
        assert_eq!(fs::read_to_string(&record).unwrap(), format!("{}\n", object.sha256));
    }

    /// On a disk its models share none goes for a file or a checkpoint that's opened, however long nobody used it, and for another model only
    /// what a guess brought, but for one that stays by any of its names (cl-1762). A person's word is enough for all.
    #[test]
    fn on_a_shared_disk_no_model_goes_by_itself() {
        let _disk = disk();
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());
        let long_ago = fs::FileTimes::new().set_modified(SystemTime::now() - Duration::from_secs(90 * 86_400));
        let used = |object: &ObjectRef, of: &[&ObjectRef]| {
            store.used(&object.sha256, of.iter().copied()).unwrap();
            platform::durable::set_times(&store.root().join("uses").join(&object.sha256), long_ago).unwrap();
        };
        let model = |names: &[&str]| {
            let weights = store.put_bytes(names[0].as_bytes()).unwrap();
            let header = crate::format::Header::new(vec![weights.clone()], None, vec![], Default::default()).unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree = store.put_tree(&crate::format::Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap();
            for name in names {
                store.update_ref(name, |_| {
                    let mut model = Model::new(name);
                    model.set_lane("1.0.0", "bf16", tree.clone());
                    Some(model)
                }).unwrap();
            }
            used(&header, &[&header, &weights, &tree]);
            (weights, header)
        };
        let (chosen, _) = model(&["org/chosen"]);
        let [(guessed, one), (stays, another)] = [model(&["org/guessed"]), model(&["org/stays", "zzz/its-other-name"])];
        [one, another].iter().for_each(|header| store.guess(&header.sha256, true).unwrap());
        let file = store.put_bytes(b"a run's file").unwrap();
        used(&file, &[&file]);
        let left = store.put_bytes(b"what nothing refers to").unwrap();
        store.share_disk(room_on(dir.path()).unwrap().0 + (1 << 30), Duration::MAX, |model| model == "org/stays");
        let held = || [&chosen, &stays, &guessed, &file, &left].map(|object| store.holds(object));

        let coming = ObjectRef::of(b"another model");
        assert!(matches!(store.partial_of_model(&coming), Err(super::super::Error::Low { incoming: 13, .. })));
        let went = |made: Collected| made.evicted.into_iter().map(|model| model.name).collect::<Vec<_>>();
        drop(store.partial(&coming).unwrap());
        store.upkeep(&|| Ok(1)).unwrap();
        assert_eq!(held(), [true, true, true, false, false]);
        assert_eq!(went(store.make_room_for_model(coming.length).unwrap()), ["org/guessed@1.0.0 bf16"]);
        assert_eq!(held(), [true, true, false, false, false]);
        assert_eq!(went(store.collect(u64::MAX, Duration::ZERO, false, For::Person).unwrap()).len(), 2);
    }

    /// On a disk its models share, none goes for another that wouldn't fit all the same, only what nobody chose, and other writes don't mind
    /// what models leave free. For one that fits then, the model unused longest goes, never one used lately, one that stays by any of its
    /// names, one that frees next to nothing, or a run's file (cl-1762).
    #[test]
    fn on_a_shared_disk_only_old_models_go_for_another() {
        let _disk = disk();
        const DAY: Duration = Duration::from_secs(86_400);
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());
        let used = |digests: &[&ObjectRef], days: u32| {
            let at = fs::FileTimes::new().set_modified(SystemTime::now() - days * DAY);
            let records = digests.iter().map(|digest| store.root().join("uses").join(&digest.sha256)).filter(|record| record.exists());
            records.for_each(|record| platform::durable::set_times(&record, at).unwrap());
        };
        let names = |name: &str, tree: &ObjectRef| {
            store.update_ref(name, |_| {
                let mut model = Model::new(name);
                model.set_lane("1.0.0", "bf16", tree.clone());
                Some(model)
            }).unwrap();
        };
        let model = |name: &str, bytes: &str, days: u32| {
            let weights = store.put_bytes(&bytes.repeat(1 << 13).into_bytes()).unwrap();
            let label = store.put_bytes(name.as_bytes()).unwrap();
            let header = crate::format::Header::new(vec![weights.clone(), label.clone()], None, vec![], Default::default()).unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree = store.put_tree(&crate::format::Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap();
            names(name, &tree);
            store.used(&header.sha256, [&header, &weights, &label, &tree]).unwrap();
            used(&[&header, &tree], days);
            (weights, label, header, tree)
        };
        let [stays, lately, older, old] = [("org/stays", 90), ("org/lately", 3), ("org/older", 40), ("org/old", 20)].map(|(name, days)| model(name, name, days));
        names("zzz/its-other-name", &stays.3);
        used(&[&stays.2, &stays.3], 90);
        let release_before = model("org/lately-before", "org/lately", 60);
        let file = store.put_bytes(&vec![7; 1 << 16]).unwrap();
        store.used(&file.sha256, [&file]).unwrap();
        used(&[&file], 90);
        let left = store.put_bytes(b"what nothing refers to").unwrap();
        store.share_disk(room_on(dir.path()).unwrap().0 + (1 << 30), 14 * DAY, |model| model == "org/stays");
        let held = || [&stays.0, &lately.0, &release_before.1, &older.0, &old.0, &file, &left].map(|object| store.holds(object));

        let coming = ObjectRef::of(b"another model");
        assert!(matches!(store.partial_of_model(&coming), Err(super::super::Error::Low { incoming: 13, .. })));
        assert!(store.make_room_for_model(coming.length).unwrap().evicted.is_empty());
        assert_eq!(held(), [true, true, true, true, true, true, false]);
        drop(store.partial(&coming).unwrap());

        let went = |need, room_for| store.collect(need, Duration::ZERO, false, room_for).unwrap().evicted.into_iter().map(|model| model.name).collect::<Vec<_>>();
        assert_eq!(went(older.0.length, For::Model), ["org/older@1.0.0 bf16"]);
        assert_eq!(held(), [true, true, true, false, true, true, false]);
        store.upkeep(&|| Ok(1)).unwrap();
        assert_eq!(held(), [true, true, true, false, true, false, false], "for a file or a checkpoint that's opened only files go");
        assert_eq!(went(old.0.length, For::Model), ["org/old@1.0.0 bf16"]);
        assert!(went(old.0.length, For::Model).is_empty());
        assert_eq!(held(), [true, true, true, false, false, false, false]);
        assert_eq!(went(stays.0.length, For::Person), ["zzz/its-other-name@1.0.0 bf16"]);
    }

    /// A budget moves only what models leave free: one that doesn't fit in it is refused, and for it goes the model unused longest, however
    /// lately that was, and never one that stays. What is raised lets it come (cl-1762).
    #[test]
    fn models_stay_within_their_budget() {
        let _disk = disk();
        const SIZE: u64 = 3 << 30;
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());
        if room_on(dir.path()).unwrap().0 < 20 << 30 {
            return; // Too small a disk for it.
        }
        store.share_disk(1, Duration::MAX, |model| model == "org/stays");
        assert!(store.models_leave() <= 1, "without a budget nothing changes");
        let of = |n: u8| ObjectRef { length: SIZE, ..ObjectRef::of(&[n]) };
        let model = |name: &str, n: u8, minutes: u64| {
            // As large as it says, though nothing is written.
            let (weights, path) = (of(n), store.path(&of(n)).unwrap());
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let file = File::create(&path).unwrap();
            super::super::allocate(&file, SIZE).unwrap();
            file.set_len(SIZE).unwrap();
            let header = crate::format::Header::new(vec![weights.clone()], None, vec![], Default::default()).unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree = store.put_tree(&crate::format::Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap();
            store.update_ref(name, |_| {
                let mut model = Model::new(name);
                model.set_lane("1.0.0", "bf16", tree.clone());
                Some(model)
            }).unwrap();
            store.used(&header.sha256, [&header, &weights, &tree]).unwrap();
            let at = fs::FileTimes::new().set_modified(SystemTime::now() - Duration::from_secs(60 * minutes));
            [&header, &tree].iter().map(|digest| store.root().join("uses").join(&digest.sha256)).filter(|record| record.exists())
                .for_each(|record| platform::durable::set_times(&record, at).unwrap());
            weights
        };
        let [stays, older, lately] = [("org/stays", 1, 90), ("org/older", 2, 20), ("org/lately", 3, 5)].map(|(name, n, minutes)| model(name, n, minutes));
        let held = || [&stays, &older, &lately].map(|weights| store.path(weights).unwrap().exists());
        let coming = of(4);

        store.set_budget(Some(21 << 29));
        assert!(matches!(store.partial_of_model(&coming), Err(super::super::Error::Low { incoming: SIZE, .. })));
        let went: Vec<String> = store.make_room_for_model(SIZE).unwrap().evicted.into_iter().map(|model| model.name).collect();
        assert_eq!((went, held()), (vec!["org/older@1.0.0 bf16".to_owned()], [true, false, true]));
        let open = store.partial_of_model(&coming).unwrap();
        // What comes counts, and one that can't fit even so takes nothing with it.
        let next = of(5);
        assert!(store.partial_of_model(&next).is_err());
        assert!(store.make_room_for_model(2 * SIZE).unwrap().evicted.is_empty());
        assert_eq!(held(), [true, false, true]);
        store.set_budget(Some(20 << 30));
        assert!(store.partial_of_model(&next).is_ok());
        // As much as the disk allows is a budget too.
        store.set_budget(Some(u64::MAX >> 1));
        assert!(store.goes_unasked(&BTreeSet::from(["org/lately@1.0.0 bf16".into()]), SystemTime::now()));
        drop(open);
    }

    /// Two that would fit alone and not together: one comes, however close they ask. One that was cut has its room still.
    #[test]
    fn models_asked_for_at_once_leave_free_together_what_one_does() {
        let _disk = disk();
        const SIZE: u64 = 1 << 30;
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());
        let object = |n: u8| ObjectRef { length: SIZE, ..ObjectRef::of(&[n]) };
        let cut = object(9);
        let open = store.partial(&cut).unwrap();
        if store.set_aside(&cut) != (SIZE, 0) {
            return; // A disk that sets nothing aside.
        }
        assert_eq!(store.cut().unwrap(), 0);
        drop(open);
        assert_eq!(store.set_aside(&cut), (0, SIZE));
        assert!(store.cut().unwrap() >= SIZE);
        store.share_disk(room_on(dir.path()).unwrap().0 - SIZE - SIZE / 2, Duration::MAX, |_| true);

        let together = std::sync::Barrier::new(8);
        let come = std::thread::scope(|scope| {
            let (store, together) = (&store, &together);
            let ask = |n| scope.spawn(move || { together.wait(); store.partial_of_model(&object(n)).ok() });
            let asked: Vec<_> = (0..8).map(ask).collect();
            asked.into_iter().filter_map(|asked| asked.join().unwrap()).collect::<Vec<_>>()
        });
        assert_eq!(come.len(), 1);
        // A whole one gets its name before it's let go: it takes no more room then.
        let whole = (0..8).map(object).find(|object| store.active.lock().unwrap().partials.contains_key(&object.sha256)).unwrap();
        fs::rename(dir.path().join("tmp").join(format!("partial-{}", whole.sha256)), dir.path().join("named")).unwrap();
        assert_eq!(store.owed(), 0);
        assert!(store.partial_of_model(&cut).is_ok());
        assert!(matches!(store.partial_of_model(&object(8)), Err(super::super::Error::Low { .. })));
        drop(come);
    }

    #[test]
    fn old_models_and_partials_survive_when_disk_has_room_and_evict_lru_under_pressure() {
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());

        let old_blob = store.put_bytes(&vec![0x11u8; 64 << 10]).unwrap();
        let new_blob = store.put_bytes(&vec![0x22u8; 64 << 10]).unwrap();
        store.used(&old_blob.sha256, [&old_blob]).unwrap();
        store.used(&new_blob.sha256, [&new_blob]).unwrap();

        let fourteen_days = SystemTime::now() - Duration::from_secs(14 * 24 * 60 * 60);
        let ten_days = SystemTime::now() - Duration::from_secs(10 * 24 * 60 * 60);
        for (obj, at) in [(&old_blob, fourteen_days), (&new_blob, ten_days)] {
            platform::durable::set_times(
                &store.path(obj).unwrap(),
                fs::FileTimes::new().set_modified(at),
            )
            .unwrap();
            platform::durable::set_times(
                &store.root().join("uses").join(&obj.sha256),
                fs::FileTimes::new().set_modified(at),
            )
            .unwrap();
        }

        let partial_obj = ObjectRef::of(b"cut-download-partial-payload");
        {
            let partial = store.partial(&partial_obj).unwrap();
            partial.writer().write_at(0, b"cut-download").unwrap();
        }
        let partial_data = store.root().join("tmp").join(format!("partial-{}", partial_obj.sha256));
        let partial_journal = store.root().join("tmp").join(format!("partial-{}.held", partial_obj.sha256));

        // With plenty of free disk, maintain() must NOT evict models older than 7 days or cut partials.
        assert!(store.maintain(0).unwrap());
        assert!(store.maintain(1024).unwrap());
        assert!(store.holds(&old_blob), "14-day-old model must stay installed when disk has room (tfs-311)");
        assert!(store.holds(&new_blob), "10-day-old model must stay installed when disk has room (tfs-311)");
        assert!(partial_data.exists(), "cut partial must survive when disk has room (tfs-311)");
        assert!(partial_journal.exists(), "cut partial journal must survive when disk has room (tfs-311)");

        // Explicit GC keeps cut partials until drop_partials() runs under pressure, and LRU-evicts
        // ONLY the oldest model when asked for old_blob's bytes.
        let collected = store.collect_garbage(old_blob.length, Duration::ZERO).unwrap();
        assert_eq!(collected.objects, 1);
        assert!(!store.holds(&old_blob), "oldest (LRU) model must be evicted first under pressure");
        assert!(store.holds(&new_blob), "more recently used model must remain when oldest satisfied need");
        assert!(partial_data.exists(), "sweep_tmp must never delete cut partials by age");

        // Under disk pressure, drop_partials() reclaims inactive partials cleanly.
        store.drop_partials().unwrap();
        assert!(!partial_data.exists());
        assert!(!partial_journal.exists());
    }
}
