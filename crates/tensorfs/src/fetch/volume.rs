//! A directory in the static-origin layout (`refs/`, `blobs/aa/bb/<sha256>`, `tmp/`): an origin
//! of its own, and the datacenter volume tier every machine there reads before its origin and
//! fills from what it fetched (xs-041).
//!
//! - **Trust.** None: every byte read enters the store's admission, which hashes it.
//! - **Writes.** Public objects only, copied from the verified local object: temp, fsync,
//!   rename, so writers of one object converge and no reader sees part of one.
//! - **Room.** A write that finds the volume short, or that it refuses for space (a quota
//!   `statvfs` does not show), removes temps and blobs unused for the TTL, then the least
//!   recently used, and is skipped when still short.
//! - **Shared.** A folder of models that others keep ([`VolumeOrigin::shared`]) is only read. Its large files aren't copied: each is
//!   hashed once and linked ([`Store::link`]).
//! - **Liveness.** A read the Fetcher abandoned as stalled (a hung mount cannot be cancelled)
//!   keeps the volume out of every fetch until it returns.

use std::fs::{self, OpenOptions};
use std::future::Future;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use platform::durable::Mode;

use super::origin::{Boxed, Location, Origin};
use crate::store::Store;
use crate::err::Result;
use crate::format::{Model, ObjectRef};

/// Bytes per read or write call into the volume: each call is progress.
pub(crate) const STEP: usize = 8 << 20;

/// Objects looked at in one step of `VolumeOrigin::holds`, how long a step may take, and the most `VolumeOrigin::document` reads.
const LOOK: usize = 256;
const STALL: Duration = Duration::from_secs(30);
const DOCUMENT: u64 = 64 << 20;
/// A shared folder's files from this length on are linked. Shorter ones are copied: what says what a model is made of (a commit, a header,
/// a table's index) is always the store's own.
pub const LINKED: u64 = 16 << 20;

/// A directory in the static-origin layout, read before the origin and filled from fetches.
#[derive(Clone)]
pub struct VolumeOrigin(Arc<Inner>);

struct Inner {
    root: PathBuf,
    ttl: Duration,
    /// Others keep it (`shared`): nothing here is ever written, or removed.
    shared: bool,
    /// The store's disk has links: a shared folder's large files are linked, not copied.
    links: AtomicBool,
    /// Operations given up on that have not returned.
    abandoned: AtomicUsize,
}

/// How one write-back ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wrote {
    Written,
    Present,
    /// The volume stayed short after making room.
    Skipped,
    Failed,
}

const RUNNING: u8 = 0;
const DONE: u8 = 1;
const ABANDONED: u8 = 2;

impl VolumeOrigin {
    /// The directory at `root`; an unused blob stays at least `ttl`.
    pub(crate) fn new(root: impl Into<PathBuf>, ttl: Duration) -> VolumeOrigin {
        Self::at(root.into(), ttl, false)
    }

    /// The TensorFS store at `root`, which others fill: only read, whether it's there now or not.
    pub fn shared(root: impl Into<PathBuf>) -> VolumeOrigin {
        Self::at(root.into(), Duration::ZERO, true)
    }

    fn at(root: PathBuf, ttl: Duration, shared: bool) -> VolumeOrigin {
        VolumeOrigin(Arc::new(Inner { root, ttl, shared, links: AtomicBool::new(shared && cfg!(unix)), abandoned: AtomicUsize::new(0) }))
    }

    pub fn is_shared(&self) -> bool {
        self.0.shared
    }

    /// Whether `object` is linked here, taking no room of the store's disk, and not copied.
    pub fn links(&self, object: &ObjectRef) -> bool {
        self.lends() && object.length >= LINKED
    }

    /// Whether what it has is as good as here: a shared folder's large files are linked, and the short ones are soon copied.
    pub fn lends(&self) -> bool {
        self.0.links.load(Ordering::Relaxed)
    }

    /// The store's disk has no links: from now on all is copied.
    pub(crate) fn copies(&self) {
        self.0.links.store(false, Ordering::Relaxed);
    }

    /// Why a shared folder can't be read now: it isn't there, or doesn't answer. A fetch says so then, and doesn't bring from the origin
    /// what the folder has. None for any other volume, which a fetch goes on without.
    pub async fn gone(&self) -> Option<String> {
        if !self.0.shared {
            return None;
        }
        let root = self.0.root.clone();
        let look = move || crate::store::ReadOnlyStore::open(root).err().map(|error| error.to_string());
        let why = match self.answering() {
            true => blocking(Some(self), look, tokio::time::sleep(STALL)).await,
            false => None,
        };
        let why = why.unwrap_or_else(|| Some(format!("{} doesn't answer", self.0.root.display())))?;
        Some(format!("The folder of shared models (machine.base_store) can't be read: {why}"))
    }

    /// The models it names (`refs/`), each record that can be read. None: given up on.
    pub async fn models(&self) -> Option<Vec<Model>> {
        let root = self.0.root.clone();
        let read = move || crate::store::ReadOnlyStore::open(root).and_then(|store| store.refs_best_effort()).unwrap_or_default();
        blocking(Some(self), read, tokio::time::sleep(STALL)).await
    }

    /// The volume at `root` when it is a mount point (its device is not its parent's): a
    /// missing mount leaves a plain directory that must not fill the machine's disk. Read
    /// from cached attributes, so a hung mount cannot hold the caller.
    pub fn mounted(root: impl Into<PathBuf>, ttl: Duration) -> Option<VolumeOrigin> {
        let root = root.into();
        let device = |path: &Path| platform::durable::device(path).ok();
        (device(&root)? != device(root.parent()?)?).then(|| VolumeOrigin::new(root, ttl))
    }

    pub(crate) fn blob(&self, object: &ObjectRef) -> PathBuf {
        self.0.root.join(object.key())
    }

    /// No abandoned operation is still out.
    pub fn answering(&self) -> bool {
        self.0.abandoned.load(Ordering::Acquire) == 0
    }

    /// Which of `objects` it holds, by each one's file and its length: a look for an estimate, which trusts no byte of it. A
    /// batch at a time, each given up on as a read is; None once one was.
    pub async fn holds(&self, objects: &[ObjectRef]) -> Option<Vec<bool>> {
        let mut held = Vec::with_capacity(objects.len());
        for batch in objects.chunks(LOOK) {
            if !self.answering() {
                return None;
            }
            let (volume, batch) = (self.clone(), batch.to_vec());
            let look = move || -> Vec<bool> {
                batch.iter().map(|object| fs::symlink_metadata(volume.blob(object)).is_ok_and(|m| m.is_file() && m.len() == object.length)).collect()
            };
            held.extend(blocking(Some(self), look, tokio::time::sleep(STALL)).await?);
        }
        Some(held)
    }

    /// The object `sha256` names, a tree or a header, when it holds it whole and it hashes to its name: read for an estimate
    /// (cl-1282). None once the read was given up on.
    pub async fn document(&self, sha256: &str) -> Option<Option<Vec<u8>>> {
        if !self.answering() {
            return None;
        }
        let (path, sha256) = (self.blob(&ObjectRef { sha256: sha256.to_owned(), length: 0 }), sha256.to_owned());
        let read = move || {
            let mut bytes = vec![];
            fs::File::open(&path).ok()?.take(DOCUMENT + 1).read_to_end(&mut bytes).ok()?;
            (bytes.len() as u64 <= DOCUMENT && ObjectRef::of(&bytes).sha256 == sha256).then_some(bytes)
        };
        blocking(Some(self), read, tokio::time::sleep(STALL)).await
    }

    /// Its last use is now.
    pub(crate) fn touch(&self, object: &ObjectRef) {
        if self.0.shared {
            return;
        }
        let _ = platform::durable::set_times(&self.blob(object), fs::FileTimes::new().set_modified(SystemTime::now()));
    }

    /// Copy `object` from `store` onto the volume, unless an entry of its length is there and
    /// `replace` is not asked.
    pub(crate) fn write(
        &self,
        store: &Store,
        object: &ObjectRef,
        replace: bool,
    ) -> Wrote {
        if self.0.shared {
            return Wrote::Skipped;
        }
        let path = self.blob(object);
        let present =
            fs::symlink_metadata(&path).is_ok_and(|m| m.is_file() && m.len() == object.length);
        if present && !replace {
            self.touch(object);
            return Wrote::Present;
        }
        if !self.room(object.length) {
            return Wrote::Skipped;
        }
        let mut written = self.copy(store, object, &path);
        if written
            .as_ref()
            .is_err_and(platform::durable::quota_or_space)
            && self.make_room(object.length) >= object.length
        {
            written = self.copy(store, object, &path);
        }
        match written {
            Ok(()) => Wrote::Written,
            Err(error) if platform::durable::quota_or_space(&error) => Wrote::Skipped,
            Err(_) => Wrote::Failed,
        }
    }

    fn copy(
        &self,
        store: &Store,
        object: &ObjectRef,
        path: &Path,
    ) -> std::io::Result<()> {
        static UNIQUE: AtomicU64 = AtomicU64::new(0);
        let mut source = open(store, object)?;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let temp = self.0.root.join("tmp").join(format!(
            "{}.{}.{nanos}.{}",
            object.sha256,
            std::process::id(),
            UNIQUE.fetch_add(1, Ordering::Relaxed)
        ));
        let written = (|| -> std::io::Result<()> {
            fs::create_dir_all(temp.parent().unwrap())?;
            fs::create_dir_all(path.parent().unwrap())?;
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o444)
                .open(&temp)?;
            let (mut buffer, mut paced, mut at) = (vec![0; STEP], platform::durable::Paced::default(), 0);
            loop {
                let read = source.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                file.write_all(&buffer[..read])?;
                paced.wrote(&file, at, read as u64)?;
                at += read as u64;
            }
            file.sync_all()?;
            fs::rename(&temp, path)
        })();
        if written.is_err() {
            let _ = fs::remove_file(&temp);
        }
        written
    }

    /// Whether `bytes` more fit beside the volume's reserve (1/50, within 1–10 GiB), making
    /// room when they do not.
    fn room(&self, bytes: u64) -> bool {
        let Ok(space) = platform::durable::space(&self.0.root) else {
            return false;
        };
        let reserve = (space.total / 50).clamp(1 << 30, 10 << 30);
        let need = (reserve + bytes).saturating_sub(space.free);
        need == 0 || self.make_room(need) >= need
    }

    /// Remove temps and blobs unused for the TTL, then the least recently used blobs until
    /// `need` bytes are freed, unless no number of them would do: the bytes freed.
    fn make_room(&self, need: u64) -> u64 {
        let expired = SystemTime::now()
            .checked_sub(self.0.ttl)
            .unwrap_or(UNIX_EPOCH);
        let entries = |dir: &Path| -> Vec<PathBuf> {
            fs::read_dir(dir).map_or(vec![], |d| d.flatten().map(|e| e.path()).collect())
        };
        let mut freed = 0;
        let mut kept = vec![];
        let mut visit = |path: PathBuf, keep: bool, kept: &mut Vec<(SystemTime, u64, PathBuf)>| {
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                return;
            };
            let used = metadata.modified().unwrap_or(UNIX_EPOCH);
            if used < expired {
                if fs::remove_file(&path).is_ok() {
                    freed += metadata.len();
                }
            } else if keep {
                kept.push((used, metadata.len(), path));
            }
        };
        for temp in entries(&self.0.root.join("tmp")) {
            // A younger temp may be another machine's write in progress.
            visit(temp, false, &mut kept);
        }
        for first in entries(&self.0.root.join("blobs")) {
            for second in entries(&first) {
                for blob in entries(&second) {
                    visit(blob, true, &mut kept);
                }
            }
        }
        if freed + kept.iter().map(|(_, length, _)| length).sum::<u64>() < need {
            return freed;
        }
        kept.sort();
        for (_, length, path) in kept {
            if freed >= need {
                break;
            }
            if fs::remove_file(path).is_ok() {
                freed += length;
            }
        }
        freed
    }
}

/// `work` on a blocking thread, or `None` once `abandon` resolves first. An abandoned
/// operation keeps `volume` (when given) out of every fetch until it returns.
pub(crate) async fn blocking<T: Send + 'static>(
    volume: Option<&VolumeOrigin>,
    work: impl FnOnce() -> T + Send + 'static,
    abandon: impl Future<Output = ()>,
) -> Option<T> {
    let state = Arc::new(AtomicU8::new(RUNNING));
    let (owner, done) = (volume.cloned(), Arc::clone(&state));
    let handle = tokio::task::spawn_blocking(move || {
        let out = work();
        if done.swap(DONE, Ordering::AcqRel) == ABANDONED {
            if let Some(owner) = owner {
                owner.0.abandoned.fetch_sub(1, Ordering::AcqRel);
            }
        }
        out
    });
    tokio::select! {
        out = handle => out.ok(),
        () = abandon => {
            if let Some(volume) = volume {
                volume.0.abandoned.fetch_add(1, Ordering::AcqRel);
                if state.compare_exchange(RUNNING, ABANDONED, Ordering::AcqRel, Ordering::Acquire).is_err() {
                    volume.0.abandoned.fetch_sub(1, Ordering::AcqRel);
                }
            }
            None
        }
    }
}

impl Origin for VolumeOrigin {
    fn locate<'a>(&'a self, objects: &'a [ObjectRef]) -> Boxed<'a, Result<Vec<Location>>> {
        Box::pin(async move { Ok(objects.iter().map(|object| Location::File(self.blob(object))).collect()) })
    }
}

/// A held object's bytes, or why not as an I/O error.
pub(super) fn open(store: &Store, object: &ObjectRef) -> std::io::Result<std::fs::File> {
    store.file(object).map_err(|error| match error {
        crate::store::Error::Absent(_) => std::io::Error::new(std::io::ErrorKind::NotFound, error.to_string()),
        crate::store::Error::Io { source, .. } => source,
        other => std::io::Error::other(other.to_string()),
    })
}
