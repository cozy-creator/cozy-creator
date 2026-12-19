//! One retention regime for every store. What roots an object:
//!
//! - a live hold: an open checkpoint, a writer, an operation in progress (`holds/<id>`, the
//!   digests it holds, under its holder's `flock`; a dead holder's file is reaped);
//! - a header file a Writer wrote or `open(path)` opened, while that file still holds that header
//!   (`files/<sha256 of the path>`);
//! - a `local/` model ref.
//!
//! Everything else is cache. A use (`uses/<name>`: the digests it keeps, its mtime the last use)
//! keeps them and `snapshots/<name>/` while the disk has room; a use a live hold names is in use now.
//! On a low disk the least recently used go first. Nothing is deleted for its age or pinned forever.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use platform::durable::FileId;
use serde::{Deserialize, Serialize};

use super::gc::Collected;
use super::{fail, invalid, is_digest, platform, Result, Store};
use crate::format::{Header, ObjectRef, Model};

/// Under `uses/`: the headers of the checkpoints only a guess brought (`Store::guess`).
pub(super) const GUESSED: &str = ".guessed";
/// Upper bound for waiting on concurrent readers holding the shared GC fence (`tfs-313` / TV-1).
const FENCE_DEADLINE: Duration = Duration::from_secs(30);

/// Digests kept while a holder is alive (`holds/<pid>-<n>` under an exclusive lock).
/// Dropping the `Hold` unlinks its hold file cleanly so non-GC stores (`origin`) never leak
/// dead hold files; a crashed process's stale hold file is reaped by the next exclusive GC.
#[derive(Debug)]
pub struct Hold {
    store: Store,
    path: PathBuf,
    file: Option<File>,
    held: Mutex<BTreeSet<String>>,
}

impl Hold {
    #[doc(hidden)]
    pub fn new(store: &Store, digests: impl IntoIterator<Item = String>) -> Result<Arc<Hold>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let _fence = acquire(store)?;
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = store.root.join("holds").join(format!("{}-{n}", std::process::id()));
            // Windows locks need read or write access, which append alone does not grant.
            let file = match OpenOptions::new().read(true).append(true).create_new(true).open(&path) {
                Ok(file) => file,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(fail("create", &path)(e)),
            };
            file.lock().map_err(fail("lock", &path))?;
            // Verify the locked file still names `path` (retry if unlinked or replaced before lock).
            match (FileId::of(&file), FileId::at(&path)) {
                (Ok(held), Ok(named)) if held == named => {}
                (Ok(_), Ok(_)) | (_, Err(_)) => continue,
                (Err(e), _) => return Err(platform("stat", &path)(e)),
            }
            let hold = Hold { store: store.clone(), path, file: Some(file), held: Mutex::default() };
            hold.extend(digests)?;
            return Ok(Arc::new(hold));
        }
    }

    /// The short fence over reading metadata and holding what it names.
    #[doc(hidden)]
    pub fn acquire(&self) -> Result<Fence> {
        acquire(&self.store)
    }

    /// Pin additional digests under this same hold file (cross-process safe).
    pub fn extend(&self, digests: impl IntoIterator<Item = String>) -> Result<()> {
        let _fence = acquire(&self.store)?;
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let mut lines = String::new();
        for digest in digests {
            if !held.contains(&digest) {
                lines.push_str(&digest);
                lines.push('\n');
                held.insert(digest);
            }
        }
        let mut file = self.file.as_ref().expect("hold file open until drop");
        file.write_all(lines.as_bytes())
            .map_err(fail("write", self.store.root.join("holds")))
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            let id = self.file.as_ref().and_then(|f| FileId::of(f).ok());
            self.file.take();
            if id.is_some_and(|held| FileId::at(&self.path).ok() == Some(held)) {
                let _ = fs::remove_file(&self.path);
            }
        }
        #[cfg(not(windows))]
        {
            if let Some(file) = self.file.take() {
                if FileId::of(&file).ok().zip(FileId::at(&self.path).ok()).is_some_and(|(a, b)| a == b) {
                    let _ = fs::remove_file(&self.path);
                }
                drop(file);
            }
        }
    }
}

/// Held shared by whoever reads metadata and then holds or uses what it names; exclusive by a
/// collection: upkeep skips while any is held; one that bytes wait on waits for them (`collect_fence`).
#[derive(Debug)]
#[doc(hidden)]
pub struct Fence {
    _file: File,
    held: Arc<AtomicUsize>,
}

thread_local! {
    /// The fences this thread created per canonical store root and still live: a collection it
    /// runs on a store never waits on its own fence for that store, without disabling GC on
    /// other stores. Each counter is shared via `Arc<AtomicUsize>` so dropping a `Fence` on
    /// another thread still decrements cleanly.
    static HELD: RefCell<HashMap<PathBuf, Arc<AtomicUsize>>> = RefCell::new(HashMap::new());
}

fn held_counter(root: &Path) -> Arc<AtomicUsize> {
    HELD.with(|map| {
        let mut map = map.borrow_mut();
        if let Some(counter) = map.get(root) {
            return Arc::clone(counter);
        }
        if map.len() >= 16 {
            map.retain(|_, counter| {
                Arc::strong_count(counter) > 1 || counter.load(Ordering::Acquire) > 0
            });
        }
        let counter = Arc::new(AtomicUsize::new(0));
        map.insert(root.to_path_buf(), Arc::clone(&counter));
        counter
    })
}

fn held_count(root: &Path) -> usize {
    HELD.with(|map| {
        map.borrow()
            .get(root)
            .map_or(0, |counter| counter.load(Ordering::Acquire))
    })
}

impl Fence {
    fn new(root: &Path, file: File) -> Fence {
        let held = held_counter(root);
        held.fetch_add(1, Ordering::AcqRel);
        Fence { _file: file, held }
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        self.held.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(super) fn fence_file(store: &Store) -> Result<File> {
    let path = store.root.join("holds").join("gc.lock");
    let opened = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path);
    opened.map_err(fail("open", &path))
}

#[doc(hidden)]
pub fn acquire(store: &Store) -> Result<Fence> {
    let file = fence_file(store)?;
    file.lock_shared().map_err(fail("lock", &store.root))?;
    Ok(Fence::new(&store.root, file))
}

#[doc(hidden)]
pub fn try_collect(store: &Store) -> Result<Option<Fence>> {
    let file = fence_file(store)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(Fence::new(&store.root, file))),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(fail("lock", &store.root)(e)),
    }
}

/// The fence for a collection that bytes wait on: waits up to [`FENCE_DEADLINE`] until readers
/// let go (released by the kernel when a holder exits); never waits on a fence this thread holds
/// itself. Returns `Ok(None)` if this thread holds a fence or the deadline expires.
pub(crate) fn collect_fence(store: &Store) -> Result<Option<Fence>> {
    lock_fence(store)
}

fn lock_fence(store: &Store) -> Result<Option<Fence>> {
    if held_count(&store.root) > 0 {
        return Ok(None);
    }
    let file = fence_file(store)?;
    let began = Instant::now();
    let mut backoff = Duration::from_millis(2);
    loop {
        match file.try_lock() {
            Ok(()) => {
                if began.elapsed() >= Duration::from_millis(100) {
                    tracing::info!(
                        "tensorfs: making room in {} waited {} ms for its readers",
                        store.root.display(),
                        began.elapsed().as_millis()
                    );
                }
                return Ok(Some(Fence::new(&store.root, file)));
            }
            Err(TryLockError::WouldBlock) => {
                let elapsed = began.elapsed();
                if elapsed >= FENCE_DEADLINE {
                    tracing::warn!(
                        "tensorfs: exclusive GC fence in {} timed out after {} ms",
                        store.root.display(),
                        elapsed.as_millis()
                    );
                    return Ok(None);
                }
                let remaining = FENCE_DEADLINE - elapsed;
                std::thread::sleep(backoff.min(remaining));
                backoff = (backoff * 2).min(Duration::from_millis(50));
            }
            Err(TryLockError::Error(e)) => return Err(fail("lock", store.root())(e)),
        }
    }
}

/// Exclusive collection/removal fence: blocks on concurrent readers until they finish, while a
/// fence held by this thread itself yields STORE_BUSY before any metadata is changed.
pub(super) fn exclusive(store: &Store) -> Result<Fence> {
    lock_fence(store)?.ok_or_else(|| {
        fail("modify", store.root())(io::Error::new(
            io::ErrorKind::WouldBlock, "model data is in use; retry after current work finishes",
        ))
    })
}

/// `files/<id>`: a header file outside the store's own data.
#[derive(Serialize, Deserialize)]
struct FileRoot {
    path: PathBuf,
    header: ObjectRef,
}

/// The header `root`'s file holds, when it still holds it; an unreadable file still holds it.
fn file_header(root: &FileRoot) -> Option<Option<Header>> {
    let kept = |e: io::Error| !matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory);
    match fs::metadata(&root.path) {
        Ok(meta) if !meta.is_file() || meta.len() != root.header.length => None,
        Ok(_) => match fs::read(&root.path) {
            Ok(bytes) if ObjectRef::of(&bytes) == root.header => Some(Header::from_cbor(&bytes).ok()),
            Ok(_) => None,
            Err(e) => kept(e).then_some(None),
        },
        Err(e) => kept(e).then_some(None),
    }
}

/// The lines of `path` (none when absent).
fn lines(path: &Path) -> Result<Option<BTreeSet<String>>> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text.lines().map(str::to_owned).collect())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(fail("read", path)(e)),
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

    /// Records a use of `objects` under `name` (a digest): they and `snapshots/<name>/` stay for
    /// the TTL after the last use. A use only ever adds what it keeps.
    pub fn used<'a>(&self, name: &str, objects: impl IntoIterator<Item = &'a ObjectRef>) -> Result<()> {
        let path = self.root.join("uses").join(name);
        if !is_digest(name) {
            return Err(invalid(&path, "a use is named by a digest"));
        }
        let _fence = acquire(self)?;
        let _lock = self.lock("uses")?;
        let old = lines(&path)?;
        let mut keep = old.clone().unwrap_or_default();
        keep.extend(objects.into_iter().map(|o| o.sha256.clone()));
        if old.as_ref() == Some(&keep) {
            return touch(&path);
        }
        let text: String = keep.iter().map(|d| format!("{d}\n")).collect();
        self.commit(&path, text.as_bytes(), false)
    }

    /// Says the checkpoint whose header is `header` (a digest) came for a guess (`guessed`), or that a call read it: on a short
    /// disk what only a guess brought goes first, before a derived page or any checkpoint a call read (`collect_guessed`, cl-1104).
    pub fn guess(&self, header: &str, guessed: bool) -> Result<()> {
        let dir = self.root.join("uses").join(GUESSED);
        let path = dir.join(header);
        if !is_digest(header) {
            return Err(invalid(&path, "a guess is named by its header's digest"));
        }
        match guessed {
            true => {
                fs::create_dir_all(&dir).map_err(fail("create", &dir))?;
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

    /// Roots `header` while the file at `path` (absolute) holds it: one record per path, so saving
    /// another header there replaces it.
    pub fn root_file(&self, path: &Path, header: &ObjectRef) -> Result<()> {
        let path = platform::durable::canonical(path).map_err(|e| fail("resolve", path)(e.into()))?;
        let id = ObjectRef::of(path.as_os_str().as_encoded_bytes()).sha256;
        let record = self.root.join("files").join(id);
        let root = FileRoot { path, header: header.clone() };
        let bytes = serde_json::to_vec(&root).map_err(|e| invalid(&record, e))?;
        let _fence = acquire(self)?;
        self.commit(&record, &bytes, true)
    }

    /// What the roots keep, each digest once; reaps dead holds and files that let go.
    pub(super) fn roots(&self) -> Result<BTreeSet<String>> {
        Ok(self.holders()?.into_keys().collect())
    }

    /// What the roots keep, with the processes whose live holds keep each: 0 for a header file
    /// or a `local/` ref, which no process ending lets go. Reaps dead holds and files that let go;
    /// callers MUST hold the exclusive GC fence.
    pub(super) fn holders(&self) -> Result<HashMap<String, BTreeSet<u32>>> {
        self.holders_except(None, true)
    }

    /// A targeted removal releases its own local ref, but no other retention source.
    /// `reap` MUST only be `true` under the exclusive GC fence; read-only callers (such as
    /// `Store::room`) pass `reap = false` so they never unlink live holds racing `Hold::new`.
    pub(crate) fn holders_except(&self, removed_ref: Option<&str>, reap: bool) -> Result<HashMap<String, BTreeSet<u32>>> {
        let mut roots: HashMap<String, BTreeSet<u32>> = HashMap::new();
        let mut root = |digest: String, pid: u32| {
            roots.entry(digest).or_default().insert(pid);
        };
        for path in list(&self.root.join("holds"))? {
            let Some(name) = path.file_name().and_then(|n| n.to_str()).filter(|n| *n != "gc.lock") else {
                continue;
            };
            // `<pid>-<n>` (`Hold::new`).
            let pid = name.split('-').next().and_then(|p| p.parse().ok()).unwrap_or(0);
            let file = match File::open(&path) {
                Ok(file) => file,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(fail("open", &path)(e)),
            };
            match file.try_lock() {
                Ok(()) => {
                    if reap {
                        #[cfg(windows)]
                        {
                            let id = FileId::of(&file).ok();
                            drop(file);
                            if id.is_some_and(|held| FileId::at(&path).ok() == Some(held)) {
                                let _ = fs::remove_file(&path);
                            }
                        }
                        #[cfg(not(windows))]
                        {
                            if FileId::of(&file).ok().zip(FileId::at(&path).ok()).is_some_and(|(a, b)| a == b) {
                                let _ = fs::remove_file(&path);
                            }
                            drop(file);
                        }
                    }
                }
                Err(TryLockError::WouldBlock) => lines(&path)?.unwrap_or_default().into_iter().for_each(|d| root(d, pid)),
                Err(TryLockError::Error(e)) => return Err(fail("lock", &path)(e)),
            }
        }
        for record in list(&self.root.join("files"))? {
            let bytes = fs::read(&record).map_err(fail("read", &record))?;
            let file: FileRoot = serde_json::from_slice(&bytes).map_err(|e| invalid(&record, e))?;
            match file_header(&file) {
                Some(header) => {
                    header.iter().flat_map(Header::objects).for_each(|o| root(o.sha256.clone(), 0));
                    root(file.header.sha256.clone(), 0);
                    // A header file inside a snapshot keeps its folder.
                    if let Ok(inside) = file.path.strip_prefix(self.root.join("snapshots")) {
                        inside.iter().next().and_then(|n| n.to_str()).into_iter().for_each(|n| root(n.to_owned(), 0));
                    }
                }
                None if reap => drop(self.remove_record(&record)?),
                None => {}
            }
        }
        for model in self.refs()?.iter().filter(|r| local(r) && removed_ref.is_none_or(|name| !r.name.eq_ignore_ascii_case(name))) {
            for tree in model.roots() {
                self.closure(tree)?.into_iter().for_each(|o| root(o.sha256, 0));
            }
        }
        // Durable worker/attempt leases persisted by `StoreWriter` (`<root>/leases/*.json`)
        // remain active GC roots even across daemon restarts (`tfs-316`).
        for lease in super::writer_daemon::load_durable_leases(&self.root)?.into_values() {
            for sha in lease.content_shas {
                root(sha, 0);
            }
            for model_sha in lease.model_ids {
                root(model_sha.clone(), 0);
                if let Ok(meta) = fs::metadata(self.object_path(&model_sha)) {
                    let obj = ObjectRef {
                        sha256: model_sha,
                        length: meta.len(),
                    };
                    if let Ok(closure) = self.closure(&obj) {
                        closure.into_iter().for_each(|o| root(o.sha256, 0));
                    }
                }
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
            let Some(digests) = lines(&path)? else { continue };
            let used = if roots.contains(name) {
                if touch_rooted {
                    touch(&path)?;
                }
                SystemTime::now()
            } else {
                fs::metadata(&path).and_then(|m| m.modified()).map_err(fail("stat", &path))?
            };
            uses.push(Use { name: name.to_owned(), used, digests });
        }
        Ok(uses)
    }

    /// The cache's upkeep, run as bytes come in and checkpoints open: while the disk is short of
    /// `incoming` bytes and a reserve, drop the least recently used (nothing is ever evicted for
    /// age alone, tfs-311). False when `incoming` still does not fit: skip the write.
    /// An origin's handle runs none. A handle collects once at a time: an admit that finds one
    /// collecting waits for it, judges the disk again and, still short, collects for its own bytes.
    /// Short, in this order (cl-1081): the machine's garbage (`on_short`, which also ends idle executors
    /// whose open models alone keep the room), then what cut fetches kept, then what only a guess brought
    /// (`collect_guessed`, cl-1104), then derived pages on this disk least recently used first (`crate::derived::give_back`), then the
    /// least recently used models no queued or running call holds (`collect_locked`); only then is the write refused.
    pub fn maintain(&self, incoming: u64) -> Result<bool> {
        if !self.cache {
            return Ok(true);
        }
        let short = || shortfall(&self.root, incoming);
        if short()? == 0 {
            return Ok(true);
        }
        // The machine's garbage goes before any model (`on_short`). Runs strictly outside both
        // `gc.lock` and `self.collections` because `on_short` calls `Store::room()` (shared
        // `gc.lock`), keeping the lock hierarchy strictly one-way (`gc.lock` -> `self.collections`).
        let reclaim = || -> Result<bool> {
            Ok(match (self.reclaim.get(), short()?) {
                (Some(reclaim), 1..) => (reclaim.0)(incoming),
                _ => false,
            })
        };
        let ended = reclaim()?;
        // Acquire the exclusive GC fence BEFORE `self.collections` (never wait on `gc.lock` while
        // holding `self.collections`, preventing AB-BA deadlocks with concurrent shared-fence
        // holders; TV-1).
        let run_upkeep = |wait: bool| -> Result<(bool, bool)> {
            let fence = if wait { collect_fence(self)? } else { try_collect(self)? };
            let Some(_gc) = fence else {
                return Ok((true, short()? == 0));
            };
            let mut collections = self.collections.lock().unwrap_or_else(PoisonError::into_inner);
            // Judged again once another's collection ends: what it freed was for its own bytes.
            if short()? > 0 {
                // A store GC cannot walk (a ref or header of another format) keeps all it holds.
                if let Err(e) = self.upkeep(&short) {
                    tracing::warn!("tensorfs: cache upkeep skipped: {e}");
                }
                *collections += 1;
            }
            // Judged under both the fence and `collections` lock, as the collection was: read
            // after it, another admit's bytes taken meanwhile made a fit that needed nothing
            // collected look short, and it was refused with an idle model left to go (e2e disk
            // 43982726077). The next admit collects for what this one takes.
            let fits = short()? == 0;
            drop(collections);
            Ok((false, fits))
        };

        let mut held_off = false;
        let mut fits = short()? == 0;
        if !fits {
            // Bytes coming in wait for the fence; a checkpoint's open (none coming) never does.
            let (was_held_off, now_fits) = run_upkeep(incoming > 0)?;
            held_off = was_held_off;
            fits = now_fits;
        }
        // Still short, the last lever: idle executors holding what's left end (`on_short`). It returns once what they
        // held has left the store's holds (their processes exited), so one collection after it takes all of it.
        if !fits && incoming > 0 && !ended {
            reclaim()?;
            fits = short()? == 0;
        }
        // What let go since that collection (that reclaim's, or an executor's model another's reclaim let go, tfs-303) is
        // taken once more before bytes coming in are judged (e2e 44076270523: refused 0.3 MiB short beside 1.2 GB nothing held).
        if !fits && incoming > 0 {
            let (was_held_off, now_fits) = run_upkeep(true)?;
            held_off = was_held_off;
            fits = now_fits;
        }
        if !fits && incoming > 0 {
            let why = if held_off { "its readers held off the collection" } else { "what's left is in use" };
            tracing::warn!("tensorfs: {} doesn't fit in {} ({} short): {why}", super::gc::size(incoming), self.root.display(), super::gc::size(short()?));
        }
        Ok(fits)
    }

    /// Frees room for `incoming` bytes now, as an admit that finds the disk short would: what cut
    /// fetches kept, then the least recently used lanes nothing holds, until it fits. What it
    /// dropped, for people. Never from inside `on_short`'s reclaim, which a collection runs.
    pub fn make_room(&self, incoming: u64) -> Result<Collected> {
        if !self.cache {
            return Ok(Collected::default());
        }
        let short = || shortfall(&self.root, incoming);
        // Strict lock order: exclusive GC fence BEFORE `self.collections` (TV-1).
        // Waits on readers taking holds so what they hold is judged; fails if this thread holds a fence.
        let Some(_fence) = collect_fence(self)? else {
            return Err(fail("make room in", self.root())(io::Error::new(
                io::ErrorKind::WouldBlock,
                "model data is in use on this thread; retry after current work finishes",
            )));
        };
        let mut collections = self.collections.lock().unwrap_or_else(PoisonError::into_inner);
        let mut all = Collected::default();
        if short()? > 0 {
            self.drop_partials()?;
        }
        // What only a guess brought, which no call has read, goes before anything a call made or read.
        if short()? > 0 {
            all.add(self.collect_guessed(short()?)?);
        }
        // A bake is made again from what is on this disk: derived pages go before any model.
        if short()? > 0 {
            crate::derived::give_back(&self.root, short()?);
        }
        loop {
            let need = short()?;
            if need == 0 {
                break;
            }
            let collected = self.collect_locked(need, Duration::ZERO)?;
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
    /// what nothing keeps (unreferenced objects past the grace, cut fetches no fetch holds).
    pub fn room(&self) -> Result<Room> {
        let _fence = acquire(self)?;
        let holders = self.holders_except(None, false)?;
        let roots: BTreeSet<String> = holders.keys().cloned().collect();
        let uses = self.uses(&roots, false)?;
        let objects = self.objects()?;
        let names = self.names();
        let cutoff = SystemTime::now().checked_sub(self.grace).unwrap_or(SystemTime::UNIX_EPOCH);
        let lanes = super::gc::lanes(&uses);
        let count = super::gc::keepers(&lanes);
        let kept: BTreeSet<&str> = count.keys().copied().collect();
        // Derived pages on this disk go first (`crate::derived::give_back`): all of them are spare.
        let mut spare: u64 = objects.iter()
            .filter(|(sha, (_, modified))| *modified < cutoff && !kept.contains(sha.as_str()) && !roots.contains(*sha))
            .map(|(_, (length, _))| length).sum::<u64>() + crate::derived::spare(&self.root);
        for entry in list(&self.root.join("tmp"))? {
            if entry.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("partial-")) {
                let unheld = File::open(&entry).is_ok_and(|f| f.try_lock().is_ok());
                spare += if unheld {
                    fs::metadata(&entry).map(|m| platform::durable::allocated(&m)).unwrap_or(0)
                } else {
                    0
                };
            }
        }
        let lanes = lanes.iter().map(|lane| RoomLane {
            name: lane.uses.iter().find_map(|u| names.get(&u.name)).cloned()
                .unwrap_or_else(|| format!("cache entry {}", &lane.uses[0].name[..12])),
            used: lane.used,
            holders: holders.iter().filter(|(digest, _)| lane.held_by(digest, &count)).flat_map(|(_, pids)| pids.iter().copied()).collect(),
            digests: lane.digests.iter().map(|d| d.to_string()).collect(),
        }).collect();
        let lengths = objects.into_iter().map(|(sha, (length, _))| (sha, length)).collect();
        Ok(Room { lanes, spare, lengths, roots })
    }

    /// When a collection last removed an object (`stamp_eviction`), in any process: what was
    /// known to be here may not be since.
    pub fn evicted_at(&self) -> Option<SystemTime> {
        fs::metadata(self.root.join("uses").join(".evicted")).and_then(|m| m.modified()).ok()
    }

    pub(super) fn stamp_eviction(&self) -> Result<()> {
        let path = self.root.join("uses").join(".evicted");
        let file = OpenOptions::new().create(true).truncate(false).write(true).open(&path).map_err(fail("create", &path))?;
        file.set_modified(SystemTime::now()).map_err(fail("touch", &path))
    }

    fn upkeep(&self, short: &dyn Fn() -> Result<u64>) -> Result<()> {
        // What a cut fetch kept can be asked for again, what only a guess brought no call has read, and a bake is made again
        // from what is on this disk: each goes before any model a call read.
        if short()? > 0 {
            self.drop_partials()?;
        }
        if short()? > 0 {
            self.collect_guessed(short()?)?;
        }
        if short()? > 0 {
            crate::derived::give_back(&self.root, short()?);
        }
        loop {
            let need = short()?;
            if need == 0 || self.collect_locked(need, Duration::ZERO)?.uses.is_empty() {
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
    roots: BTreeSet<String>,
}

/// One lane of a `Room`: its model as people name it, its last use, and the processes whose live
/// holds keep it (0: a root no process ending lets go).
pub struct RoomLane {
    pub name: String,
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
    /// goes only once no other lane keeps it and no active hold or root pins it.
    pub fn freed(&self, may: impl Fn(&RoomLane) -> bool) -> u64 {
        let kept: BTreeSet<&str> = self.lanes.iter().filter(|l| !may(l)).flat_map(|l| l.digests.iter().map(String::as_str)).collect();
        let gone: BTreeSet<&str> = self
            .lanes
            .iter()
            .filter(|l| may(l))
            .flat_map(|l| l.digests.iter().map(String::as_str))
            .filter(|d| !kept.contains(d) && !self.roots.contains(*d))
            .collect();
        self.spare + gone.iter().map(|d| self.lengths.get(*d).copied().unwrap_or(0)).sum::<u64>()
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

/// Bytes missing for `incoming` and a reserve of 2% of the disk, within 1 to 10 GiB.
fn shortfall(root: &Path, incoming: u64) -> Result<u64> {
    let (free, reserve) = room_on(root)?;
    Ok(reserve.saturating_add(incoming.max(1)).saturating_sub(free))
}

/// The disk's free bytes under `root`, and the reserve no write takes: 2% of the disk, within 1 to 10 GiB.
pub(super) fn room_on(root: &Path) -> Result<(u64, u64)> {
    let space = platform::durable::space(root).map_err(platform("measure space", root))?;
    Ok((space.free, (space.total / 50).clamp(1 << 30, 10 << 30)))
}

fn touch(path: &Path) -> Result<()> {
    let file = OpenOptions::new().append(true).open(path).map_err(fail("open", path))?;
    file.set_modified(SystemTime::now()).map_err(fail("touch", path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn fence_dropped_on_another_thread_cleanly_decrements() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let before = held_count(store.root());
        let fence = acquire(&store).unwrap();
        assert_eq!(held_count(store.root()), before + 1);

        // Dropping the `Send` Fence on another thread (e.g. a different Tokio worker) must
        // decrement the originating thread's counter so GC is never permanently disabled.
        thread::spawn(move || drop(fence)).join().unwrap();
        assert_eq!(held_count(store.root()), before);

        // Hold a shared fence on another thread briefly, and confirm this thread's
        // `collect_fence` waits for it instead of bailing out early due to a leaked `HELD`.
        let other = acquire(&store).unwrap();
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            drop(other);
        });
        // `other` was created on THIS thread, so send a fence created on a worker thread instead.
        releaser.join().unwrap();

        let (tx, rx) = std::sync::mpsc::channel();
        let store_clone = store.clone();
        let worker = thread::spawn(move || {
            let worker_fence = acquire(&store_clone).unwrap();
            tx.send(()).unwrap();
            thread::sleep(Duration::from_millis(30));
            drop(worker_fence);
        });
        rx.recv().unwrap();
        let gc = collect_fence(&store).unwrap();
        assert!(gc.is_some(), "collect_fence must acquire exclusive GC fence once worker releases");
        drop(gc);
        worker.join().unwrap();
    }

    #[test]
    fn removal_waits_for_a_brief_reader_but_never_for_its_own_fence() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let reader = acquire(&store).unwrap();
        assert!(matches!(store.remove_cached_model("org/absent"),
            Err(super::super::Error::Io { source, .. }) if source.kind() == io::ErrorKind::WouldBlock));
        drop(reader);

        let (tx, rx) = std::sync::mpsc::channel();
        let other = store.clone();
        let worker = thread::spawn(move || {
            let _reader = acquire(&other).unwrap();
            tx.send(()).unwrap();
            thread::sleep(Duration::from_millis(30));
        });
        rx.recv().unwrap();
        assert!(!store.remove_cached_model("org/absent").unwrap().removed);
        worker.join().unwrap();
    }

    #[test]
    fn room_is_read_only_and_never_unlinks_holds_or_file_roots() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let obj = store.put_bytes(b"pinned-payload").unwrap();

        // Simulate a brand-new hold file between `create_new` and `file.lock()` (unlocked on disk).
        let racing_hold = store.root().join("holds").join("999999-0");
        fs::write(&racing_hold, format!("{}\n", obj.sha256)).unwrap();

        // Also create a stale file root pointing at a missing path.
        let missing_header = dir.path().join("vanished.cozytensors");
        fs::write(&missing_header, b"placeholder").unwrap();
        store.root_file(&missing_header, &obj).unwrap();
        fs::remove_file(&missing_header).unwrap();
        let file_records_before = list(&store.root().join("files")).unwrap();
        assert_eq!(file_records_before.len(), 1);

        // `Store::room()` MUST be strictly read-only: never unlink holds or file roots.
        let _room = store.room().unwrap();
        assert!(racing_hold.exists(), "Store::room() must never unlink hold files");
        assert_eq!(
            list(&store.root().join("files")).unwrap().len(),
            1,
            "Store::room() must never unlink file root records"
        );

        // Under exclusive GC (`holders()` with `reap: true`), stale hold & file root ARE reaped.
        let _gc = exclusive(&store).unwrap();
        let _ = store.holders().unwrap();
        assert!(!racing_hold.exists(), "exclusive GC should reap unlocked dead holds");
        assert!(
            list(&store.root().join("files")).unwrap().is_empty(),
            "exclusive GC should reap vanished file roots"
        );
    }

    #[test]
    fn hold_drop_unlinks_file_on_origin_and_concurrent_room_never_drops_live_hold() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap().origin();
        let obj = store.put_bytes(b"origin-payload").unwrap();

        let hold = store.hold(std::slice::from_ref(&obj)).unwrap();
        let hold_files = || -> Vec<PathBuf> {
            list(&store.root().join("holds"))
                .unwrap()
                .into_iter()
                .filter(|p| p.file_name().and_then(|n| n.to_str()) != Some("gc.lock"))
                .collect()
        };
        assert_eq!(hold_files().len(), 1);
        assert!(store.holders_except(None, false).unwrap().contains_key(&obj.sha256));
        drop(hold);
        assert!(hold_files().is_empty(), "Hold::drop must clean up hold file so origin stores never leak");

        // Concurrent `Hold::new` vs `Store::room()` stress test: every live hold stays visible.
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader_store = store.clone();
        let reader_stop = Arc::clone(&stop);
        let reader = thread::spawn(move || {
            while !reader_stop.load(Ordering::Acquire) {
                let _ = reader_store.room().unwrap();
            }
        });
        for _ in 0..64 {
            let live = store.hold(std::slice::from_ref(&obj)).unwrap();
            let holders = store.holders_except(None, false).unwrap();
            assert!(
                holders.contains_key(&obj.sha256),
                "live Hold must never be unlinked by concurrent Store::room()"
            );
            drop(live);
        }
        stop.store(true, Ordering::Release);
        reader.join().unwrap();
        assert!(hold_files().is_empty());
    }

    #[test]
    fn held_fence_is_scoped_per_store_root() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let store_a = Store::open(dir_a.path()).unwrap();
        let store_b = Store::open(dir_b.path()).unwrap();

        // Hold a shared fence on Store A on the current thread.
        let _fence_a = acquire(&store_a).unwrap();
        assert_eq!(held_count(store_a.root()), 1);
        assert_eq!(held_count(store_b.root()), 0);

        // Another thread briefly holds a shared fence on Store B.
        // Holding Store A's fence on this thread must NOT cause `collect_fence(&store_b)`
        // to bail out early with `Ok(None)`.
        let (tx, rx) = std::sync::mpsc::channel();
        let store_b_clone = store_b.clone();
        let worker = thread::spawn(move || {
            let worker_fence = acquire(&store_b_clone).unwrap();
            tx.send(()).unwrap();
            thread::sleep(Duration::from_millis(25));
            drop(worker_fence);
        });
        rx.recv().unwrap();
        let gc_b = collect_fence(&store_b).unwrap();
        assert!(
            gc_b.is_some(),
            "holding a fence on Store A must never disable GC on Store B"
        );
        drop(gc_b);
        worker.join().unwrap();
    }

    #[test]
    fn old_models_and_partials_survive_when_disk_has_room_and_evict_lru_under_pressure() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let old_blob = store.put_bytes(&vec![0x11u8; 64 << 10]).unwrap();
        let new_blob = store.put_bytes(&vec![0x22u8; 64 << 10]).unwrap();
        store.used(&old_blob.sha256, [&old_blob]).unwrap();
        store.used(&new_blob.sha256, [&new_blob]).unwrap();

        // Backdate both blobs & uses past the old 7-day TTL (14 days vs 10 days ago).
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

        // Plant a cut download's partial + journal aged 3 hours (past GRACE).
        let partial_obj = ObjectRef::of(b"cut-download-partial-payload");
        {
            let partial = store.partial(&partial_obj).unwrap();
            partial.writer().unwrap().write_at(0, b"cut-download").unwrap();
        }
        let partial_data = store.root().join("tmp").join(format!("partial-{}", partial_obj.sha256));
        let partial_journal = store.root().join("tmp").join(format!("partial-{}.held", partial_obj.sha256));
        let three_hours = SystemTime::now() - Duration::from_secs(3 * 60 * 60);
        for path in [&partial_data, &partial_journal] {
            platform::durable::set_times(path, fs::FileTimes::new().set_modified(three_hours)).unwrap();
        }

        // With plenty of free disk, maintain() must NOT evict models older than 7 days or cut partials.
        assert!(store.maintain(0).unwrap());
        assert!(store.maintain(1024).unwrap());
        assert!(store.holds(&old_blob), "14-day-old model must stay installed when disk has room (tfs-311)");
        assert!(store.holds(&new_blob), "10-day-old model must stay installed when disk has room (tfs-311)");
        assert!(partial_data.exists(), "cut partial must survive when disk has room (tfs-311)");
        assert!(partial_journal.exists(), "cut partial journal must survive when disk has room (tfs-311)");

        // Even an explicit GC pass (sweep_tmp) keeps cut partials until drop_partials() runs under pressure,
        // and LRU-evicts ONLY the oldest model when asked for old_blob's bytes.
        let collected = store.collect_garbage(old_blob.length, Duration::ZERO).unwrap();
        assert_eq!(collected.objects, 1);
        assert!(!store.holds(&old_blob), "oldest (LRU) model must be evicted first under pressure");
        assert!(store.holds(&new_blob), "more recently used model must remain when oldest satisfied need");
        assert!(partial_data.exists(), "sweep_tmp must never delete cut partials by age");

        // Under disk pressure, drop_partials() reclaims unheld partials cleanly.
        store.drop_partials().unwrap();
        assert!(!partial_data.exists());
        assert!(!partial_journal.exists());
    }
}
