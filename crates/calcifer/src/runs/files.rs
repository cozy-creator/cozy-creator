//! `PUT`/`HEAD /v1/files/sha256:<hex>`: the one way a client's files reach Calcifer, by content, for a run to name (`sha256:<hex>` at
//! an input, or under a path in its `paths`), a project to import, a model to upload or a machine to update, as a machine takes
//! objects: byte ranges in any order, several side by side, resuming from the ranges held. Calcifer reads no client's disk. A file is
//! an object of this computer's TensorFS store, where its own machine holds its runs' objects too: its upload is the store's partial
//! (`Store::partial`), named only once every byte is held and they hash to the name, and kept as the store keeps what is used
//! (`Store::used`). A `HEAD` that finds one held counts as a use, as asking `POST /v1/files/held` does.
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, LazyLock, Mutex, Weak},
};

use axum::{
    Json,
    body::{Body, Bytes},
    extract::{Path as UrlPath, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse as _, Response},
};
use futures_util::StreamExt as _;
use platform::durable::FileId;
use tokio::sync::watch;
use api::{
    calcifer::File,
    error::{Error, Kind},
    ids::Digest,
    machine::{HELD, HeldAnswer, HeldObject, HeldRequest, spell_held},
};
use tensorfs::{
    err::Code,
    format::ObjectRef,
    store::{Partial, ReadOnlyStore, Store, StorePin, StoreWriter, WriterHandle},
};

use crate::api::{Api, Refusal};

struct StandaloneDropSignal(Arc<(Mutex<bool>, Condvar)>);
impl Drop for StandaloneDropSignal {
    fn drop(&mut self) {
        *self.0.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.0.1.notify_all();
    }
}
struct StandaloneWriter {
    /// Declared before `_signal` so `StoreWriter` drops before waking waiting `store()` callers.
    writer: cozy_runtime::in_process::SharedStoreWriter,
    _signal: StandaloneDropSignal,
}
type StandaloneSlot = (PathBuf, Weak<StandaloneWriter>, Arc<(Mutex<bool>, Condvar)>);

/// Who writes this computer's store: one at a time.
#[derive(Default)]
struct Writing {
    machine: Option<cozy_runtime::in_process::SharedStoreWriter>,
    /// The writer of a machine that is stopping: whoever still has it shares it.
    leaving: Weak<Mutex<StoreWriter>>,
    standalone: Option<StandaloneSlot>,
    /// A machine is starting or stopping ([`Handover`]).
    moving: watch::Sender<bool>,
}

impl Writing {
    fn moves(&self, moving: bool) {
        self.moving
            .send_if_modified(|was| std::mem::replace(was, moving) != moving);
        MOVED.notify_all();
    }
}

static WRITING: LazyLock<Mutex<Writing>> = LazyLock::new(Mutex::default);
static MOVED: Condvar = Condvar::new();

fn writing() -> std::sync::MutexGuard<'static, Writing> { WRITING.lock().unwrap_or_else(|e| e.into_inner()) }

pub(crate) fn attach_shared_writer(writer: cozy_runtime::in_process::SharedStoreWriter) {
    let mut now = writing();
    (now.machine, now.leaving, now.standalone) = (Some(writer), Weak::new(), None);
    now.moves(false);
}

/// The store between a machine and the rest of Calcifer: until this drops, or `attach_shared_writer`, [`store`] waits, and an upload
/// lets go of it, however slow its client.
pub(crate) struct Handover;

impl Handover {
    /// `leaving` is the writer of the machine that stops. Blocks until nothing here writes without a machine.
    pub(crate) fn begin(leaving: Option<cozy_runtime::in_process::SharedStoreWriter>) -> Self {
        let (detached, standalone) = {
            let mut now = writing();
            now.moves(true);
            let detached = match (&now.machine, &leaving) {
                (Some(attached), Some(leaving)) if Arc::ptr_eq(attached, leaving) => now.machine.take(),
                _ => None,
            };
            if let Some(writer) = &detached { now.leaving = Arc::downgrade(writer); }
            (detached, now.standalone.as_ref().map(|(_, _, closed)| Arc::clone(closed)))
        };
        drop((detached, leaving));
        if let Some(closed) = standalone { wait_closed(&closed); }
        Self
    }
}

impl Drop for Handover {
    fn drop(&mut self) {
        let mut now = writing();
        now.leaving = Weak::new();
        now.moves(false);
    }
}

fn wait_closed(closed: &(Mutex<bool>, Condvar)) {
    let mut done = closed.0.lock().unwrap_or_else(|e| e.into_inner());
    while !*done { done = closed.1.wait(done).unwrap_or_else(|e| e.into_inner()); }
}
#[cfg(test)]
pub(crate) fn is_shared_writer(writer: &cozy_runtime::in_process::SharedStoreWriter) -> bool {
    writing().machine.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, writer))
}
fn shared_writer() -> Option<cozy_runtime::in_process::SharedStoreWriter> { writing().machine.clone() }

#[derive(Clone)]
pub(crate) struct StoreHandle {
    /// Declared before `writer` so its cloned `Store`/`Arc<OwnerLock>` drops before the final
    /// `SharedStoreWriter` strong ref releases `<store>/owner.lock`.
    handle: WriterHandle,
    writer: cozy_runtime::in_process::SharedStoreWriter,
    _standalone: Option<Arc<StandaloneWriter>>,
}

impl StoreHandle {
    fn from_shared(writer: cozy_runtime::in_process::SharedStoreWriter) -> Self {
        let handle = writer.lock().unwrap_or_else(|e| e.into_inner()).handle();
        Self { handle, writer, _standalone: None }
    }
    fn from_standalone(standalone: Arc<StandaloneWriter>) -> Self {
        let mut h = Self::from_shared(Arc::clone(&standalone.writer));
        h._standalone = Some(standalone);
        h
    }

    pub(crate) fn root(&self) -> &Path {
        self.handle.root()
    }

    fn store(&self) -> &Store {
        self.handle.store()
    }
}

fn unusable(why: tensorfs::store::Error) -> Error {
    Error::new(Kind::Unavailable, "file_store_unusable", why.to_string())
}

fn open_active_writer(path: PathBuf) -> Result<StoreHandle, tensorfs::store::Error> {
    let mut writer = StoreWriter::open_exclusive(&path)?;
    writer.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new())?;
    let _ = platform::durable::set_mode(writer.root(), 0o700);
    let handle = writer.handle();
    Ok(StoreHandle { handle, writer: Arc::new(Mutex::new(writer)), _standalone: None })
}

/// `work` on the store at `root` while no machine runs, taken as a machine's start takes it: whoever else asks for it waits.
pub(crate) fn without_machine<T>(root: PathBuf, work: impl FnOnce(&Store) -> Result<T, tensorfs::store::Error>) -> Result<T, Error> {
    let _taking = Handover::begin(None);
    let held = open_active_writer(root).map_err(unusable)?;
    work(held.store()).map_err(unusable)
}

/// Where a project's runs have their inputs, each by its hash.
pub(crate) const STAGED: &str = ".vault-inputs";

#[derive(serde::Deserialize)]
pub(crate) struct UploadScope { project: Option<String> }

/// A project's own store, open from its first use on, and the folder it's in. `store` is held while it opens, which may never end.
struct Private { project: String, folder: FileId, store: Mutex<Option<StoreHandle>>, left: watch::Sender<bool> }
impl Private {
    fn store(&self) -> std::sync::MutexGuard<'_, Option<StoreHandle>> { self.store.lock().unwrap_or_else(|e| e.into_inner()) }
}
/// By the folder each was opened in. Not held while one is asked.
static PRIVATE_STORES: LazyLock<Mutex<HashMap<PathBuf, Arc<Private>>>> = LazyLock::new(Mutex::default);

/// `project` is in the folder `at` now, or nowhere: a store of its own that's open elsewhere is let go of, and one of another project that
/// was opened in this folder or by its path. What's being uploaded into it goes on where its project is now (`put_in`). By a thread of
/// its own: a drive that's away may never answer.
pub(crate) fn leave(project: &str, at: Option<&Path>) {
    let folder = at.and_then(|at| FileId::at(at).ok());
    let left: Vec<_> = PRIVATE_STORES.lock().expect("private upload stores").extract_if(|root, open| {
        let its = [open.project == project, at == Some(root), folder == Some(open.folder)];
        its.contains(&true) && its.contains(&false)
    }).map(|(_, open)| open).collect();
    if left.is_empty() { return; }
    std::thread::spawn(move || for open in left {
        let mut store = open.store();
        drop(store.take());
        open.left.send_replace(true);
    });
}

pub(crate) fn release_private(root: &Path) -> Result<(), Error> {
    let active = UPLOADS.lock().expect("uploads lock").iter().any(|((path, _), (_, upload))|
        crate::project::vault::logical(path).starts_with(root) && upload.strong_count() > 0);
    if active { return Err(Error::new(Kind::Conflict, "project_busy", "A file upload is still finishing. Try again in a moment.")); }
    let mut stores = PRIVATE_STORES.lock().expect("private upload stores");
    let keys: Vec<_> = stores.keys().filter(|path| crate::project::vault::logical(path) == root).cloned().collect();
    let gone: Vec<_> = keys.into_iter().filter_map(|path| stores.remove(&path)).collect();
    drop(stores);
    for open in gone { drop(open.store().take()); }
    Ok(())
}

fn scoped(api: &Arc<Api>, scope: &UploadScope) -> Result<StoreHandle, Refusal> {
    let Some(project) = &scope.project else { return store().map_err(Refusal) };
    private(api, &mut project.clone()).map(|(store, _)| store).map_err(Refusal)
}

/// The store of the project `named`, by its id from then on, as its name may go with its folder's; and whether it has left it (`leave`).
fn private(api: &Arc<Api>, named: &mut String) -> Result<(StoreHandle, watch::Receiver<bool>), Error> {
    let (project, root) = crate::project::private_upload_root(api, named)?;
    *named = project;
    crate::store::blocking(|| private_store(named, &root))
}

fn private_store(project: &str, root: &Path) -> Result<(StoreHandle, watch::Receiver<bool>), Error> {
    crate::project::vault::require_path(root)?;
    let folder = FileId::at(root).map_err(|why| Error::new(Kind::Unavailable, "file_store_unusable", why.to_string()))?;
    let new = || Arc::new(Private { project: project.to_owned(), folder, store: Mutex::default(), left: watch::Sender::new(false) });
    let open = PRIVATE_STORES.lock().expect("private upload stores").entry(root.to_owned()).or_insert_with(new).clone();
    let left = open.left.subscribe();
    let mut store = open.store();
    if let Some(store) = store.as_ref() { return Ok((store.clone(), left)); }
    // Both clients ask again a few times, then say this.
    let held = || Error::new(Kind::Unavailable, "file_held", "A file from before this project's folder was moved is still being saved, or another Cozy has the project open.");
    // Left while this waited for it: opened there, it would make the folder that went anew.
    if *left.borrow() { return Err(held()); }
    let opened = open_active_writer(root.join(".vault-uploads")).map_err(|why| match why {
        tensorfs::store::Error::StoreBusy { .. } => held(),
        why => unusable(why),
    })?;
    Ok((store.insert(opened).clone(), left))
}

fn read_only_held(root: &Path, digest: &Digest) -> Option<PathBuf> {
    let ro = ReadOnlyStore::open(root).ok()?;
    let path = ro.inner().blob_path(&hex::encode(digest.bytes())).ok()?;
    path.is_file().then_some(path)
}

/// Where `digest` is held for the project whose files are under `root`: its own store, else what's held for anyone (`PUT /v1/files`).
/// The one place a file is held, for an import, an apply, a run's binder and the held probe alike.
pub(crate) fn held_for(root: &Path, digest: &Digest) -> Option<PathBuf> {
    let open = PRIVATE_STORES.lock().expect("private upload stores").get(root).cloned();
    let in_private = match open.and_then(|open| open.store().clone()) {
        Some(handle) => held_in(handle.store(), digest),
        None => read_only_held(&root.join(".vault-uploads"), digest),
    };
    in_private.or_else(|| held(digest))
}

/// When the file at `path` was last written.
pub(crate) fn changed_ms(path: &Path) -> Option<i64> {
    let changed = std::fs::metadata(path).and_then(|file| file.modified()).ok()?;
    Some(changed.duration_since(std::time::UNIX_EPOCH).ok()?.as_millis() as i64)
}

/// The uploads of `gone` that the project in `root` has go: they were deleted for good. One that's being used at this moment stays, and so does one uploaded
/// after `since_ms`.
pub(crate) fn forget(root: &Path, gone: &BTreeSet<Digest>, since_ms: i64) -> Result<(), Error> {
    let uploads = root.join(".vault-uploads");
    let length = |digest: &Digest| std::fs::metadata(read_only_held(&uploads, digest)?).ok().map(|held| held.len());
    let since = |object: &ObjectRef| changed_ms(&uploads.join("uses").join(&object.sha256)) > Some(since_ms);
    let there: Vec<ObjectRef> = gone.iter().filter_map(|digest| Some(object(digest, length(digest)?))).filter(|object| !since(object)).collect();
    if there.is_empty() { return Ok(()); }
    let open = PRIVATE_STORES.lock().expect("private upload stores").get(root).cloned();
    let store = match open.and_then(|open| open.store().clone()) {
        Some(store) => store,
        None => open_active_writer(uploads).map_err(unusable)?,
    };
    let uses: Vec<String> = there.iter().map(|object| object.sha256.clone()).collect();
    store.store().retire_objects(&there, &uses, &[]).map(drop).map_err(unusable)
}

fn held_pinned(store: &Store, digest: &Digest) -> Option<(PathBuf, StorePin)> {
    let path = store.path(&object(digest, 0)).ok()?;
    let object = object(digest, std::fs::metadata(&path).ok()?.len());
    let pin = store.pin_if_present(&object).ok()??;
    store.used(&object.sha256, [&object]).ok()?;
    Some((path, pin))
}

fn held_in(store: &Store, digest: &Digest) -> Option<PathBuf> {
    held_pinned(store, digest).map(|(path, _pin)| path)
}

/// `bytes` uploaded for the project in `root`: where they are.
#[cfg(test)]
pub(crate) fn uploaded(root: &Path, bytes: &[u8]) -> PathBuf {
    let (store, _) = private_store("a-project", root).unwrap();
    let object = store.store().put_bytes(bytes).unwrap();
    store.store().used(&object.sha256, [&object]).unwrap();
    store.store().path(&object).unwrap()
}

#[cfg(test)]
#[path = "files_http_tests.rs"]
mod http_tests;

/// Byte ranges `[start, end)`, sorted and apart.
type Ranges = Vec<(u64, u64)>;

/// Each file's upload not yet named: its length, and the upload while writes carry it. One that was cut keeps its length, so what
/// the store kept of it can be said.
static UPLOADS: LazyLock<Mutex<HashMap<(PathBuf, Digest), Begun>>> = LazyLock::new(Mutex::default);
type Begun = (u64, Weak<Upload>);

/// This computer's TensorFS store.
#[cfg(not(test))]
fn store_root() -> tensorfs::err::Result<PathBuf> {
    tensorfs::home::resolve(None)
}
/// This computer's store is the user's, and one process has it at a time. So a test process uses the one in its own home if it was given
/// one, else an empty one beside its binary, kept from other test processes by a lock.
#[cfg(test)]
fn store_root() -> tensorfs::err::Result<PathBuf> {
    static OWN: LazyLock<(std::fs::File, PathBuf)> = LazyLock::new(|| {
        let binary = std::env::current_exe().unwrap();
        (0..).find_map(|n| {
            let dir = binary.with_extension(format!("store-{n}"));
            std::fs::create_dir_all(&dir).unwrap();
            let lock = std::fs::File::create(dir.join("lock")).unwrap();
            match lock.try_lock() {
                Ok(()) => {}
                Err(std::fs::TryLockError::WouldBlock) => return None,
                Err(std::fs::TryLockError::Error(error)) => panic!("{}: {error}", dir.display()),
            }
            let store = dir.join("store");
            if store.exists() {
                std::fs::remove_dir_all(&store).unwrap();
            }
            Some((lock, store))
        }).unwrap()
    });
    let root = tensorfs::home::resolve(None)?;
    Ok(if root.starts_with(std::env::temp_dir()) { root } else { OWN.1.clone() })
}

/// This computer's TensorFS store, routed through the shared Engine [`StoreWriter`] when active,
/// or a standalone active [`StoreWriter`] kept alive for the lifetime of the returned handle. Waits while a machine
/// that starts or stops takes the store or gives it back.
pub(crate) fn store() -> Result<StoreHandle, Error> {
    if let Some(w) = shared_writer() { return Ok(StoreHandle::from_shared(w)); }
    let root = store_root().map_err(|e| {
        Error::new(Kind::Unavailable, "file_store_unusable", format!("Cozy can't use this computer's file store: {e}."))
    })?;
    let threaded = tokio::runtime::Handle::try_current()
        .is_ok_and(|runtime| runtime.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
    match threaded {
        true => tokio::task::block_in_place(|| store_at(root)),
        false => store_at(root),
    }
}

fn store_at(root: PathBuf) -> Result<StoreHandle, Error> {
    let mut now = writing();
    loop {
        // Whoever still has the store may ask again before it lets go: it is given the same one, or neither would end.
        if let Some(shared) = now.machine.clone().or_else(|| now.leaving.upgrade()) {
            drop(now);
            return Ok(StoreHandle::from_shared(shared));
        }
        if let Some((at, open, closed)) = now.standalone.as_ref()
            && *at == root
        {
            if let Some(standalone) = open.upgrade() {
                drop(now);
                return Ok(StoreHandle::from_standalone(standalone));
            }
            if !*closed.0.lock().unwrap_or_else(|e| e.into_inner()) {
                let closed = Arc::clone(closed);
                drop(now);
                wait_closed(&closed);
                now = writing();
                continue;
            }
        }
        if !*now.moving.borrow() {
            break;
        }
        now = MOVED.wait(now).unwrap_or_else(|e| e.into_inner());
    }
    let handle = open_active_writer(root.clone()).map_err(unusable)?;
    cozy_runtime::in_process::share(handle.store(), None);
    let closed = Arc::new((Mutex::new(false), Condvar::new()));
    let standalone = Arc::new(StandaloneWriter { writer: Arc::clone(&handle.writer), _signal: StandaloneDropSignal(Arc::clone(&closed)) });
    now.standalone = Some((root, Arc::downgrade(&standalone), closed));
    Ok(StoreHandle { _standalone: Some(standalone), ..handle })
}

fn object(digest: &Digest, length: u64) -> ObjectRef {
    ObjectRef { sha256: hex::encode(digest.bytes()), length }
}

fn refused(refusal: tensorfs::err::Refusal) -> Refusal {
    let (kind, code) = match refusal.code {
        Code::OBJECT_ID_MISMATCH => (Kind::Validation, "file_digest_mismatch"),
        Code::CAPACITY_EXHAUSTED => (Kind::Capacity, "disk_full"),
        Code::STORE_BUSY => (Kind::Unavailable, "store_busy"),
        Code::DISK_FAILED => {
            let said = format!("This computer's disk failed ({})", refusal.detail);
            return Refusal(Error::new(Kind::Internal, "disk_failed", said));
        }
        _ => (Kind::Internal, "file_unwritable"),
    };
    Refusal(Error::new(kind, code, refusal.detail))
}

/// One file's upload, shared by the writes that carry its ranges.
struct Upload {
    storage: StoreHandle,
    digest: Digest,
    length: u64,
    /// The store's partial, until the settle that names or drops the file takes it: later writes land nowhere, and a new upload
    /// starts afresh.
    partial: Mutex<Option<Partial>>,
    /// One settle at a time.
    settling: Mutex<()>,
    /// A project's upload keeps its file and its store open in the view past the read it lets go of while a lock waits: a transition
    /// knows it's going until these close (`vault::uploading`). Last, so it goes after them.
    _uploading: Option<crate::project::vault::Uploading>,
}

/// How an upload stands.
enum Settled {
    Partly(Ranges),
    /// Named now; the RAII pin keeps the blob rooted until the caller finishes answering.
    Whole(StorePin),
    /// Another write named it first.
    Held,
}

impl Upload {
    fn held(&self) -> Ranges {
        self.partial.lock().expect("partial lock").as_ref().map_or_else(|| whole(self.length), Partial::held)
    }

    /// Whole, its bytes are verified and it is named.
    fn settle(&self) -> Result<Settled, Refusal> {
        self.settle_with_hook(|| {})
    }

    fn settle_with_hook(&self, after_commit: impl FnOnce()) -> Result<Settled, Refusal> {
        let _settling = self.settling.lock().expect("settling lock");
        if self.partial.lock().expect("partial lock").is_none() {
            return Ok(Settled::Held);
        }
        let held = self.held();
        if held != whole(self.length) {
            return Ok(Settled::Partly(held));
        }
        let partial = self.partial.lock().expect("partial lock").take().expect("only a settle takes it");
        let object = object(&self.digest, self.length);
        let named = partial.commit_pinned().and_then(|pin| {
            after_commit();
            self.storage.store().used(&object.sha256, [&object]).map_err(|e| e.refusal())?;
            Ok(pin)
        });
        // Until it is named, a write or a look at the same file finds this upload and waits for this settle; only then does one
        // start afresh. A second sender answered before the first had named it, and an update then found no file (cl-864).
        UPLOADS.lock().expect("uploads lock").remove(&(self.storage.root().to_owned(), self.digest));
        let pin = named.map_err(refused)?;
        Ok(Settled::Whole(pin))
    }
}

fn whole(length: u64) -> Ranges {
    match length {
        0 => vec![],
        length => vec![(0, length)],
    }
}

pub(crate) fn held(digest: &Digest) -> Option<PathBuf> {
    if let Some(w) = shared_writer() {
        let store = w.lock().unwrap_or_else(|e| e.into_inner()).store().clone();
        if let Some(path) = held_in(&store, digest) {
            return Some(path);
        }
        let default_root = store_root().ok()?;
        let same_root = platform::durable::canonical(&default_root)
            .map_or_else(|_| store.root() == default_root.as_path(), |canon| store.root() == canon.as_path());
        if !same_root {
            return read_only_held(&default_root, digest);
        }
        return None;
    }
    read_only_held(&store_root().ok()?, digest)
}

fn hold_with(handle: &StoreHandle, bytes: &[u8]) -> Result<Digest, Error> {
    hold_with_hook(handle, bytes, || {})
}

fn hold_with_hook(handle: &StoreHandle, bytes: &[u8], after_put: impl FnOnce()) -> Result<Digest, Error> {
    let unwritable = |e: tensorfs::store::Error| refused(e.refusal()).0;
    // Use the clonable `WriterHandle` strictly outside `Mutex<StoreWriter>` so `Store::maintain`
    // -> `on_short` -> `Service::reclaim_for` can never deadlock on the shared writer mutex, and
    // keep the RAII `StorePin` alive until `used()` records the blob against concurrent GC.
    let (obj, _pin) = handle.handle.put_bytes_pinned(bytes).map_err(unwritable)?;
    after_put();
    handle.handle.used(&obj.sha256, [&obj]).map_err(unwritable)?;
    Ok(Digest::of(bytes))
}

pub(crate) fn hold(bytes: &[u8]) -> Result<Digest, Error> {
    hold_with(&store()?, bytes)
}

/// `bytes` as a file the runs of `project` read, held where its uploads are (`project_put`): a Responses request's pictures and videos
/// sent as `data:` URLs (xs-209).
pub(crate) fn hold_in(api: &Arc<Api>, project: &str, bytes: &[u8]) -> Result<Digest, Error> {
    let mut project = project.to_owned();
    loop {
        let (store, left) = private(api, &mut project)?;
        let held = hold_with(&store, bytes);
        if held.is_ok() || !*left.borrow() { return held; }
    }
}

/// `bytes` held with the uploads of `project`, whose files are under `root`, where [`held_for`] looks first.
pub(crate) fn hold_for(project: &str, root: &Path, bytes: &[u8]) -> Result<Digest, Error> {
    hold_with(&private_store(project, root)?.0, bytes)
}

/// `digest`'s upload as `length` bytes: going, or begun from what the store kept of an earlier one.
fn open(storage: StoreHandle, digest: Digest, length: u64, project: Option<PathBuf>) -> Result<Arc<Upload>, Refusal> {
    let mut uploads = UPLOADS.lock().expect("uploads lock");
    uploads.retain(|_, (_, weak)| weak.strong_count() > 0);
    let key = (storage.root().to_owned(), digest);
    if let Some((was, upload)) = uploads.get(&key).and_then(|(was, upload)| Some((*was, upload.upgrade()?))) {
        if was != length {
            let said = format!("{digest} is already being uploaded as {was} bytes, not {length}.");
            return Err(Refusal(Error::new(Kind::Conflict, "file_length_conflict", said)));
        }
        return Ok(upload);
    }
    // Call `partial()` through `WriterHandle` strictly outside `Mutex<StoreWriter>` so short-disk
    // `maintain()` -> `on_short` -> `Service::reclaim_for` never deadlocks.
    let partial = storage.handle.partial(&object(&digest, length)).map_err(|e| refused(e.refusal()))?;
    let _uploading = project.as_deref().map(crate::project::vault::uploading);
    let upload = Arc::new(Upload { storage, digest, length, partial: Mutex::new(Some(partial)), settling: Mutex::default(), _uploading });
    uploads.insert(key, (length, Arc::downgrade(&upload)));
    Ok(upload)
}

/// `open` off the request's thread: the store may first make room.
async fn opened(storage: StoreHandle, digest: Digest, length: u64, project: Option<PathBuf>) -> Result<Arc<Upload>, Refusal> {
    tokio::task::spawn_blocking(move || open(storage, digest, length, project)).await.map_err(|e| Refusal(Error::new(Kind::Internal, "file_unwritable", e.to_string())))?
}

/// A PUT's `[start, end)` of a file of `length` bytes: its `Content-Range`, else the whole file its `Content-Length` measures.
fn span(headers: &HeaderMap) -> Result<(u64, u64, u64), Refusal> {
    let text = |name| headers.get(name).and_then(|value: &HeaderValue| value.to_str().ok());
    let invalid = || Refusal(Error::new(Kind::Usage, "invalid_range", "Each part needs a `Content-Range: bytes a-b/length` header."));
    let Some(range) = text(header::CONTENT_RANGE) else {
        let length = text(header::CONTENT_LENGTH).and_then(|length| length.parse().ok());
        let length = length.ok_or_else(|| Refusal(Error::new(Kind::Usage, "file_length_required", "Uploading a whole file needs its Content-Length.").remedy("Or send it in parts, each with `Content-Range: bytes a-b/length`.")))?;
        return Ok((0, length, length));
    };
    let (span, length) = range.trim().strip_prefix("bytes ").and_then(|range| range.split_once('/')).ok_or_else(invalid)?;
    let (first, last) = span.split_once('-').ok_or_else(invalid)?;
    let number = |n: &str| n.trim().parse::<u64>().map_err(|_| invalid());
    let (start, end, length) = (number(first)?, number(last)?.saturating_add(1), number(length)?);
    match start < end && end <= length {
        true => Ok((start, end, length)),
        false => Err(invalid()),
    }
}

fn held_header(ranges: &[(u64, u64)]) -> (axum::http::HeaderName, HeaderValue) {
    (axum::http::HeaderName::from_static(HELD), HeaderValue::from_str(&spell_held(ranges)).expect("ranges are ASCII"))
}

/// The file `name`: a whole body or one part (`Content-Range`). A part leaves it unnamed: `204`, with what is held in `Cozy-Held`.
/// The write that completes it answers `201` once its bytes hash to its name, and one that finds it held `200`.
pub(crate) async fn project_put(State(api): State<Arc<Api>>, Query(scope): Query<UploadScope>, UrlPath(name): UrlPath<String>, headers: HeaderMap, body: Body) -> Result<Response, Refusal> {
    let Some(project) = scope.project else { return Err(Refusal(Error::new(Kind::Usage, "project_upload_scope", "A project upload needs to name its project."))) };
    put_in(Some((api, project)), name, headers, body).await
}

pub(crate) async fn put(UrlPath(name): UrlPath<String>, headers: HeaderMap, body: Body) -> Result<Response, Refusal> {
    put_in(None, name, headers, body).await
}

/// A project upload's hold on its project's gate: let go while a lock waits for the project, and asked for again, so a long body never
/// holds the lock up (cl-1025). The lock has the project first; locked, the upload ends, and resumes from what's held once it's unlocked.
struct Gate {
    root: PathBuf,
    held: crate::project::vault::Read,
}

impl Gate {
    /// Still held, or held again after a lock that waited let go: Err, it locked.
    fn kept(self) -> Result<Self, Refusal> {
        if !crate::project::vault::lock_waiting(&self.root) {
            return Ok(self);
        }
        let Gate { root, held } = self;
        drop(held);
        let held = tokio::runtime::Handle::current().block_on(crate::project::vault::admit_root(&root)).map_err(Refusal)?;
        Ok(Gate { root, held })
    }
}

/// Into the store of `project`, by its name, let go of when its folder went (`leave`); else into this computer's, let go of whenever a
/// machine starts or stops. Either way it goes on in the store as it is then, or says why it can't.
async fn put_in(
    mut project: Option<(Arc<Api>, String)>,
    name: String,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, Refusal> {
    let digest = named(&name)?;
    let (start, end, length) = span(&headers)?;
    let answer = |status: StatusCode, path: &Path| -> Result<Response, Refusal> {
        let file = file(digest, path)?;
        Ok((status, [held_header(&whole(file.length))], Json(file)).into_response())
    };
    let mut moving = writing().moving.subscribe();
    let (mut stream, mut at) = (body.into_data_stream(), start);
    loop {
        let (storage, mut moves, gate, _uploading) = match &mut project {
            Some((api, project)) => {
                let (root, held) = crate::project::vault::admit_project_root(api, project).await.map_err(Refusal)?;
                // Going until its answer, beside its `Upload`'s own (which outlives a request that went before it).
                let uploading = crate::project::vault::uploading(&root);
                let (storage, left) = private(api, project).map_err(Refusal)?;
                (storage, left, Some(Gate { root, held }), Some(uploading))
            }
            None => {
                let _ = moving.wait_for(|moving| !moving).await;
                (store().map_err(Refusal)?, moving.clone(), None, None)
            }
        };
        if let Some((path, pin)) = held_pinned(storage.store(), &digest) {
            let held = file(digest, &path)?;
            if held.length != length {
                return Err(Refusal(Error::new(
                    Kind::Conflict,
                    "file_length_conflict",
                    format!(
                        "Cozy already has {digest} as {} bytes, not {length}.",
                        held.length
                    ),
                )));
            }
            let answered = answer(StatusCode::OK, &path);
            // Nothing is written: the rest of the body is read with no hold on the project or the store.
            drop((pin, gate, storage));
            // An already-held object needs no write, but the caller still sends this body. Leaving
            // it unread makes HTTP/1 close the connection when the remainder is not buffered yet.
            while let Some(data) = stream.next().await {
                let data = data.map_err(|error| {
                    Refusal(Error::new(
                        Kind::Validation,
                        "body_unreadable",
                        error.to_string(),
                    ))
                })?;
                if data.len() as u64 > end - at {
                    return Err(Refusal(Error::new(
                        Kind::Usage,
                        "invalid_range",
                        "the body is longer than its Content-Range",
                    )));
                }
                at += data.len() as u64;
            }
            if at != end {
                return Err(Refusal(Error::new(
                    Kind::Usage,
                    "invalid_range",
                    "the body is shorter than its Content-Range",
                )));
            }
            return answered;
        }
        let upload = opened(
            storage.clone(),
            digest,
            length,
            gate.as_ref().map(|gate| gate.root.clone()),
        )
        .await?;
        // Moved to another drive while it came, its folder may have a copy from before the last of it.
        if at > start && !upload.held().iter().any(|&(from, to)| from <= start && at <= to) {
            return Err(Refusal(Error::new(Kind::Unavailable, "file_held", "Part of this file was lost as the project's folder moved. Send it again.")));
        }
        let (sender, receiver) = tokio::sync::mpsc::channel::<Bytes>(8);
        let (told, root) = (moves.clone(), gate.as_ref().map(|gate| gate.root.clone()));
        let left = move || root.as_ref().is_some_and(|root| *told.borrow() || !root.is_dir());
        let landing = upload.clone();
        let began = at;
        let writer = tokio::task::spawn_blocking(move || {
            let landed = land(&landing, began, end, receiver, gate, &left);
            // In a folder that went, no file can be given its name, nor its hold be asked for again.
            if left() { Ok(None) } else { landed.map(Some) }
        });
        let (mut unread, mut let_go) = (None, false);
        loop {
            let frame = tokio::select! {
                biased;
                Ok(()) = moves.changed() => {
                    let_go = true;
                    break;
                }
                frame = stream.next() => frame,
            };
            match frame {
                Some(Ok(data)) => {
                    at += data.len() as u64;
                    // A refused writer drops its receiver; its refusal is the answer.
                    if sender.send(data).await.is_err() {
                        break;
                    }
                }
                Some(Err(e)) => {
                    unread = Some(Refusal(Error::new(
                        Kind::Validation,
                        "body_unreadable",
                        e.to_string(),
                    )));
                    break;
                }
                None => break,
            }
        }
        drop(sender);
        let landed = writer
            .await
            .map_err(|e| Refusal(Error::new(Kind::Internal, "file_unwritable", e.to_string())))??;
        if let Some(refusal) = unread {
            return Err(refusal);
        }
        // What came is on disk, and the next turn goes on from it.
        let Some(settled) = landed.filter(|_| !let_go) else { continue };
        return match settled {
            Settled::Partly(held) => {
                Ok((StatusCode::NO_CONTENT, [held_header(&held)]).into_response())
            }
            Settled::Whole(_pin) => {
                let path = held_in(storage.store(), &digest).ok_or_else(|| {
                    Refusal(Error::new(
                        Kind::Internal,
                        "file_unwritable",
                        format!("{digest} disappeared while Cozy was saving it."),
                    ))
                })?;
                answer(StatusCode::CREATED, &path)
            }
            Settled::Held => {
                let (path, _pin) = held_pinned(storage.store(), &digest).ok_or_else(|| {
                    Refusal(Error::new(
                        Kind::Internal,
                        "file_unwritable",
                        format!("{digest} disappeared while Cozy was saving it."),
                    ))
                })?;
                answer(StatusCode::OK, &path)
            }
        };
    }
}

/// Writes what `receiver` brings to `upload` from byte `at`, none past `end`, and settles it once no more comes, unless its project has
/// `left`.
fn land(
    upload: &Upload,
    mut at: u64,
    end: u64,
    mut receiver: tokio::sync::mpsc::Receiver<Bytes>,
    gate: Option<Gate>,
    left: &impl Fn() -> bool,
) -> Result<Settled, Refusal> {
    // Its read, held by this blocking task now: what it asks of the project here is granted beside it.
    let mut gate = gate.map(|Gate { root, held }| Gate {
        root,
        held: held.here(),
    });
    let mut wrote = Ok(());
    let open = || upload.partial.lock().expect("partial lock").as_ref().map(Partial::writer);
    let mut writer = open();
    while let Some(data) = receiver.blocking_recv() {
        if at + data.len() as u64 > end {
            wrote = Err(Refusal(Error::new(
                Kind::Usage,
                "invalid_range",
                "the body is longer than its Content-Range",
            )));
            break;
        }
        // A lock waits for the project: what this holds of it is let go, its file closed, until the lock has had its turn.
        if gate
            .as_ref()
            .is_some_and(|gate| crate::project::vault::lock_waiting(&gate.root))
        {
            drop(writer.take());
            // Locked meanwhile: what's written stays held, and the upload goes on from it once the project is unlocked.
            gate = Some(gate.take().expect("a gate").kept()?);
            writer = open();
        }
        if let Some(Err(e)) = writer.as_mut().map(|writer| writer.write_at(at, &data)) {
            wrote = Err(refused(e));
            break;
        }
        at += data.len() as u64;
    }
    drop(receiver);
    let _gate = match (gate, &wrote) {
        (Some(gate), Ok(())) if !left() => Some(gate.kept()?),
        (gate, _) => gate,
    };
    let settled = if left() { Settled::Partly(upload.held()) } else { upload.settle()? };
    wrote.map(|()| settled)
}

/// Whether Calcifer holds `name`: `200` with its length and media type, else `404`; `Cozy-Held` says which bytes either way. A page asks
/// `POST /v1/project-files/held`, which answers either way, as a browser logs each 404 as an error.
pub(crate) async fn project_head(State(api): State<Arc<Api>>, Query(scope): Query<UploadScope>, UrlPath(name): UrlPath<String>) -> Result<Response, Refusal> {
    if scope.project.is_none() { return Err(Refusal(Error::new(Kind::Usage, "project_upload_scope", "A project upload needs to name its project."))); }
    let _admission = crate::project::vault::admit_project(&api, scope.project.as_deref().expect("checked scope")).await.map_err(Refusal)?;
    match scoped(&api, &scope) {
        // The answer to a `HEAD` has no words: none of it is held, and the `PUT` that follows says why it can't be.
        Err(Refusal(why)) if why.code == "file_held" => Ok((StatusCode::NOT_FOUND, [held_header(&[])]).into_response()),
        storage => head_in(storage?, name).await,
    }
}

pub(crate) async fn head(UrlPath(name): UrlPath<String>) -> Result<Response, Refusal> {
    head_in(store().map_err(Refusal)?, name).await
}

async fn head_in(storage: StoreHandle, name: String) -> Result<Response, Refusal> {
    let digest = named(&name)?;
    let (path, ranges) = held_of(&storage, digest).await?;
    // A project's store holds a file sent to it, or one held for anyone, as `held_for` finds them.
    let path = path.or_else(|| held(&digest));
    let Some(path) = path else {
        return Ok((StatusCode::NOT_FOUND, [held_header(&ranges)]).into_response());
    };
    let held = file(digest, &path)?;
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(held.length));
    if let Ok(media_type) = HeaderValue::from_str(&held.media_type) {
        headers.insert(header::CONTENT_TYPE, media_type);
    }
    let (name, value) = held_header(&whole(held.length));
    headers.insert(name, value);
    Ok(headers.into_response())
}

/// What Calcifer holds of each file a [`HeldRequest`] names, in the order asked: its byte ranges, `[0, length)` once it's held whole.
/// An answer whatever is held, so a page asks before each file it sends with nothing in its console. Asking is a use, as a `HEAD` is.
pub(crate) async fn held_files(Json(ask): Json<HeldRequest>) -> Result<Json<HeldAnswer>, Refusal> {
    held_all(store().map_err(Refusal)?, ask).await
}

/// As [`held_files`], of a project's own content store.
pub(crate) async fn project_held_files(State(api): State<Arc<Api>>, Query(scope): Query<UploadScope>, Json(ask): Json<HeldRequest>) -> Result<Json<HeldAnswer>, Refusal> {
    if scope.project.is_none() { return Err(Refusal(Error::new(Kind::Usage, "project_upload_scope", "A project upload needs to name its project."))); }
    let _admission = crate::project::vault::admit_project(&api, scope.project.as_deref().expect("checked scope")).await.map_err(Refusal)?;
    held_all(scoped(&api, &scope)?, ask).await
}

async fn held_all(storage: StoreHandle, ask: HeldRequest) -> Result<Json<HeldAnswer>, Refusal> {
    let mut answer = Vec::with_capacity(ask.digests.len());
    for name in ask.digests {
        let digest = named(&name)?;
        let (path, ranges) = held_of(&storage, digest).await?;
        // As `held_for` finds a file for a project: its own store, else what's held for anyone.
        let path = path.or_else(|| held(&digest));
        let ranges = match path {
            Some(path) => whole(file(named(&name)?, &path)?.length),
            None => ranges,
        };
        answer.push(HeldObject { digest: name, ranges });
    }
    Ok(Json(HeldAnswer { held: answer }))
}

/// Where `digest` is held whole, else none and the ranges of it held: an upload that has every byte is first verified, and says how that went.
async fn held_of(storage: &StoreHandle, digest: Digest) -> Result<(Option<PathBuf>, Ranges), Refusal> {
    // One that was cut: what the store kept of it.
    let begun = UPLOADS.lock().expect("uploads lock").get(&(storage.root().to_owned(), digest)).map(|(length, upload)| (*length, upload.upgrade()));
    let upload = match begun {
        Some((_, Some(upload))) => Some(upload),
        // Looked at under its caller's read of the project: it lets go of nothing while it's open.
        Some((length, None)) if held_in(storage.store(), &digest).is_none() => Some(opened(storage.clone(), digest, length, None).await?),
        _ => None,
    };
    let (ranges, _pin) = match upload {
        Some(upload) if upload.held() == whole(upload.length) => {
            // All landed: this waits for it to be verified, and says how that went.
            let settling = upload.clone();
            match tokio::task::spawn_blocking(move || settling.settle()).await.map_err(|e| Refusal(Error::new(Kind::Internal, "file_unwritable", e.to_string())))? {
                Ok(Settled::Partly(ranges)) => (ranges, None),
                Ok(Settled::Whole(pin)) => (vec![], Some(pin)),
                _ => (vec![], None),
            }
        }
        Some(upload) => (upload.held(), None),
        None => (vec![], None),
    };
    Ok((held_in(storage.store(), &digest), ranges))
}

fn named(name: &str) -> Result<Digest, Refusal> {
    name.parse().map_err(|why: &str| {
        Refusal(Error::new(Kind::Usage, "file_name_invalid", format!("{name:?} isn't a file name Cozy knows: {why}.")).remedy("Name a file as sha256:<hex>."))
    })
}

fn file(digest: Digest, path: &Path) -> Result<File, Refusal> {
    let sniffed = super::bind::sniff(path).map_err(Refusal)?;
    Ok(File { digest, length: sniffed.length, media_type: sniffed.media_type })
}

#[cfg(test)]
mod writer_ownership_tests {
    use super::*;

    #[test]
    fn private_store_holds_owner_lock_until_release_and_read_only_held_never_locks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let uploads_root = root.join(".vault-uploads");

        // Opening private_store acquires owner.lock and transitions to Active.
        let (handle, _) = private_store("a-project", &root).unwrap();
        assert_eq!(
            handle.writer.lock().unwrap().state(),
            tensorfs::store::WriterState::Active
        );
        assert!(matches!(
            StoreWriter::open_exclusive(&uploads_root),
            Err(tensorfs::store::Error::StoreBusy { .. })
        ));

        let payload = b"calcifer-single-writer-upload";
        let digest = Digest::of(payload);
        {
            let (obj, _pin) = handle.handle.put_bytes_pinned(payload).unwrap();
            handle.handle.used(&obj.sha256, [&obj]).unwrap();
        }
        // ReadOnlyStore probe succeeds even while `handle` holds `owner.lock`.
        let found = read_only_held(&uploads_root, &digest).expect("read_only_held finds committed blob");
        assert_eq!(std::fs::read(&found).unwrap(), payload);

        // Releasing private_store drops StoreWriter and unlocks owner.lock.
        drop(handle);
        release_private(&root).unwrap();
        let exclusive = StoreWriter::open_exclusive(&uploads_root).unwrap();
        // Even while an external StoreWriter holds owner.lock, held_for() reads via ReadOnlyStore
        // without opening StoreWriter or failing with STORE_BUSY.
        let ro_path = held_for(&root, &digest).expect("held_for must read via ReadOnlyStore");
        assert_eq!(std::fs::read(&ro_path).unwrap(), payload);
        drop(exclusive);
    }

    /// A project's store doesn't open, as on a drive that doesn't answer: others go, and are looked into, meanwhile. It's let go of once
    /// it has opened.
    #[cfg(unix)]
    #[test]
    fn a_store_that_does_not_open_holds_up_no_other() {
        let dir = tempfile::tempdir().unwrap();
        let (silent, other) = (dir.path().join("silent"), dir.path().join("other"));
        let leases = silent.join(".vault-uploads/leases");
        std::fs::create_dir_all(&leases).unwrap();
        let lease = leases.join("one.json");
        assert!(std::process::Command::new("mkfifo").arg(&lease).status().unwrap().success());
        let at = silent.clone();
        let opens = std::thread::spawn(move || private_store("silent", &at));
        // Opened once the store reads it, which then waits for what it says.
        let lease = std::fs::File::options().write(true).open(&lease).unwrap();
        let (tells, told) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            leave("other", None);
            leave("silent", None);
            tells.send(held_for(&other, &Digest::of(b"never sent"))).unwrap();
        });
        assert_eq!(told.recv_timeout(std::time::Duration::from_secs(20)).unwrap(), None);
        assert!(!opens.is_finished());
        drop(lease);
        let (store, mut left) = opens.join().unwrap().unwrap();
        drop(store);
        tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(left.wait_for(|left| *left)).unwrap();
        StoreWriter::open_exclusive(silent.join(".vault-uploads")).unwrap();
    }

    #[tokio::test]
    async fn in_process_short_disk_upload_does_not_deadlock_store_writer() {
        use api::machine::capability::MlDsa65Keypair;
        use cozy_runtime::in_process::{InProcessMachine, LocalBootOptions};
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(&dir.path().join("home"));
        home.open().unwrap();
        let owner = MlDsa65Keypair::from_seed(&[77_u8; 32]).unwrap();
        std::fs::create_dir_all(home.owner_key().parent().unwrap()).unwrap();
        std::fs::write(home.owner_key(), owner.to_pkcs8_pem().unwrap().as_bytes()).unwrap();

        let mut cfg = api::config::Config::default();
        cfg.machine.root = Some(dir.path().join("machine-root"));
        cfg.machine.store = Some(dir.path().join("store"));
        cfg.machine.visible_devices = Some(String::new());
        cfg.machine.listen_host = None;

        let host = InProcessMachine::boot_local(LocalBootOptions {
            home,
            config: cfg,
            actor_public_key: owner.verifying_key().actor_bytes(),
            enable_webrtc: false,
            enable_remote_listener: false,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .expect("boot_local");

        let writer = host.store_writer().expect("in-process host must expose store_writer");
        let handle = StoreHandle::from_shared(writer.clone());
        let space = platform::durable::space(handle.root()).expect("measure store disk");
        let oversized_len = space.free.saturating_add(1 << 20);
        let oversized_digest = Digest::of(b"oversized-short-disk-trigger");

        // Trigger the exact desktop upload path: `open` -> `partial` -> `take_room` -> `maintain`
        // -> `on_short` -> `Service::reclaim_for` -> `Service::sweep` -> `reclaim::sweep`.
        // Bounded timeout converts a self-deadlock into an immediate test failure.
        let (tx, rx) = mpsc::channel();
        let handle_for_open = handle.clone();
        let worker = std::thread::spawn(move || {
            let res = open(handle_for_open, oversized_digest, oversized_len, None);
            let _ = tx.send(res.map(|_| ()));
        });
        let outcome = match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(outcome) => outcome,
            Err(_) => {
                // Avoid hanging in `InProcessHost::drop` waiting on `machine-reclaim` if a
                // regression ever deadlocks `SWEEPING` / `StoreWriter` again.
                std::mem::forget(host);
                panic!(
                    "DEADLOCK: in-process upload partial() -> on_short -> Service::reclaim_for -> \
                     reclaim::sweep hung for >5s holding StoreWriter mutex"
                );
            }
        };
        worker.join().unwrap();

        let refusal = outcome.expect_err("oversized upload on short disk must be refused with disk_full");
        assert_eq!(refusal.0.code, "disk_full", "unexpected refusal: {:?}", refusal.0);

        // Writer mutex must remain unblocked for subsequent worker lease acquisition & release.
        let (lease_tx, lease_rx) = mpsc::channel();
        let writer_for_lease = writer.clone();
        let digest_hex = hex::encode(Digest::of(b"post-reclaim-lease-check").bytes());
        let lease_worker = std::thread::spawn(move || {
            let mut w = writer_for_lease.lock().unwrap();
            let id = w.acquire_lease([digest_hex], "test-worker-pid-1").unwrap();
            let released = w.release_lease(&id).unwrap();
            let _ = lease_tx.send(released);
        });
        let released = lease_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("DEADLOCK: subsequent StoreWriter::acquire_lease/release_lease hung");
        lease_worker.join().unwrap();
        assert!(released, "acquired lease must release cleanly");

        // Normal upload/hold through the same shared StoreHandle succeeds cleanly afterwards.
        let payload = b"post-short-disk-hold-payload";
        let held_digest = hold_with(&handle, payload).expect("hold_with after short-disk refusal");
        let found = held_in(handle.store(), &held_digest).expect("held_in must locate stored file");
        assert_eq!(std::fs::read(&found).unwrap(), payload);

        drop(handle);
        drop(writer);
        host.shutdown();
    }

    #[test]
    fn reentrant_on_short_locking_store_writer_does_not_deadlock_open_or_hold() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, mpsc};
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let mut raw_writer = StoreWriter::open_exclusive(dir.path()).unwrap();
        raw_writer
            .complete_reconciliation(&BTreeSet::new(), &BTreeSet::new())
            .unwrap();
        let writer: cozy_runtime::in_process::SharedStoreWriter = Arc::new(Mutex::new(raw_writer));
        let handle = StoreHandle::from_shared(writer.clone());

        // Simulate `Service::reclaim_for` -> `free_executor_holds` -> `release_store_leases`,
        // which genuinely acquires `Mutex<StoreWriter>` inside `Store::on_short`.
        let on_short_calls = Arc::new(AtomicUsize::new(0));
        let on_short_calls_cb = Arc::clone(&on_short_calls);
        let writer_cb = Arc::clone(&writer);
        let pin = hex::encode(Digest::of(b"reentrant-lease-pin").bytes());
        handle.store().on_short(move |_incoming| {
            on_short_calls_cb.fetch_add(1, Ordering::AcqRel);
            let mut w = writer_cb.lock().unwrap();
            let id = w.acquire_lease([pin.clone()], "executor-pid-42").unwrap();
            assert!(w.release_lease(&id).unwrap());
            false
        });

        let space = platform::durable::space(handle.root()).unwrap();
        let oversized_len = space.free.saturating_add(1 << 20);
        let oversized_digest = Digest::of(b"reentrant-on-short-trigger");

        let (tx, rx) = mpsc::channel();
        let handle_bg = handle.clone();
        let thread = std::thread::spawn(move || {
            let res = open(handle_bg, oversized_digest, oversized_len, None);
            let _ = tx.send(res.map(|_| ()));
        });
        let refusal = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("DEADLOCK: open() held StoreWriter mutex across on_short lease release")
            .expect_err("oversized upload must fail with disk_full");
        thread.join().unwrap();
        assert_eq!(refusal.0.code, "disk_full");
        assert!(on_short_calls.load(Ordering::Acquire) >= 1, "on_short must have fired");

        // Normal `hold_with` also works while `Mutex<StoreWriter>` is held by another caller.
        let _held_writer = writer.lock().unwrap();
        let payload = b"hold-while-writer-mutex-locked";
        let d = hold_with(&handle, payload).unwrap();
        assert_eq!(std::fs::read(held_in(handle.store(), &d).unwrap()).unwrap(), payload);
    }

    #[test]
    fn upload_settle_and_hold_survive_aggressive_gc_before_used_and_reclaim() {
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let mut raw = StoreWriter::open_exclusive(dir.path()).unwrap();
        raw.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let writer: cozy_runtime::in_process::SharedStoreWriter = Arc::new(Mutex::new(raw));
        let handle = StoreHandle::from_shared(writer);

        // 1. `hold_with` pins the admitted blob atomically under `gc_read` until `used()` lands.
        let hold_payload = vec![0x61u8; 32 << 10];
        let handle_for_hold_gc = handle.clone();
        let held_digest = hold_with_hook(&handle, &hold_payload, || {
            let freed = handle_for_hold_gc
                .store()
                .collect_garbage(u64::MAX, Duration::ZERO)
                .unwrap();
            assert_eq!(freed.objects, 0, "pinned hold blob must survive GC before used()");
        })
        .expect("hold_with_hook must survive GC before used()");

        assert_eq!(handle.store().collect_garbage(0, Duration::ZERO).unwrap().objects, 0);
        let held_path = held_in(handle.store(), &held_digest).expect("held blob must remain present");
        assert_eq!(std::fs::read(&held_path).unwrap(), hold_payload);
        let freed = handle.store().collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(freed.objects, 1);
        assert_eq!(freed.bytes, hold_payload.len() as u64);
        assert!(held_in(handle.store(), &held_digest).is_none());

        // 2. `Upload::settle` pins via `Partial::commit_pinned()` across `used()` and returns the
        // RAII pin in `Settled::Whole(pin)` so post-settle `held_in`/`answer` is also protected.
        let upload_payload = vec![0x72u8; 48 << 10];
        let upload_digest = Digest::of(&upload_payload);
        let upload = open(handle.clone(), upload_digest, upload_payload.len() as u64, None).unwrap();
        {
            let partial = upload.partial.lock().unwrap();
            let mut stretch = partial.as_ref().unwrap().writer();
            stretch.write_at(0, &upload_payload).unwrap();
        }
        let handle_for_settle_gc = handle.clone();
        let Settled::Whole(pin) = upload
            .settle_with_hook(|| {
                let freed = handle_for_settle_gc
                    .store()
                    .collect_garbage(u64::MAX, Duration::ZERO)
                    .unwrap();
                assert_eq!(freed.objects, 0, "pinned upload blob must survive GC before used()");
            })
            .expect("settle_with_hook must succeed under aggressive GC")
        else {
            panic!("expected Settled::Whole");
        };

        assert_eq!(handle.store().collect_garbage(u64::MAX, Duration::ZERO).unwrap().objects, 0);
        let settled_path = held_in(handle.store(), &upload_digest).expect("settled blob must be held");
        assert_eq!(std::fs::read(&settled_path).unwrap(), upload_payload);

        drop(pin);
        assert_eq!(handle.store().collect_garbage(0, Duration::ZERO).unwrap().objects, 0);
        let freed = handle.store().collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(freed.objects, 1);
        assert_eq!(freed.bytes, upload_payload.len() as u64);
        assert!(held_in(handle.store(), &upload_digest).is_none());
    }

    #[test]
    fn handover_drop_and_reattach_clear_leaving_so_store_never_hands_out_stopped_writer() {
        let home = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "runs::files::writer_ownership_tests::handover_clears_leaving_fixture",
                "--nocapture",
            ])
            .env("COZY_HANDOVER_LEAVING_FIXTURE", home.path())
            .env("HOME", home.path())
            .env("USERPROFILE", home.path())
            .output()
            .unwrap();
        print!("{}", String::from_utf8_lossy(&output.stdout));
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        assert!(
            output.status.success(),
            "handover_clears_leaving_fixture failed: {}",
            output.status
        );
    }

    #[test]
    fn handover_clears_leaving_fixture() {
        if std::env::var_os("COZY_HANDOVER_LEAVING_FIXTURE").is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();

        // 1. Separate-root old writer still alive after Handover drops (e.g. a stop that
        //    panicked): store() must NOT hand out the stopped writer.
        let mut old_raw = StoreWriter::open_exclusive(dir.path().join("old-machine-store")).unwrap();
        old_raw.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let old_writer: cozy_runtime::in_process::SharedStoreWriter = Arc::new(Mutex::new(old_raw));
        attach_shared_writer(Arc::clone(&old_writer));

        let handover = Handover::begin(Some(Arc::clone(&old_writer)));
        // While handover is in flight, callers holding work for the stopping machine still share it.
        let during = store().expect("in-flight handover shares leaving writer");
        assert!(Arc::ptr_eq(&during.writer, &old_writer));
        drop(during);

        // Once Handover drops — even if a stray clone of `old_writer` is still alive — `leaving`
        // must be cleared so subsequent `store()` calls never receive the stopped writer.
        drop(handover);
        let after = store().expect("store() after Handover drop opens fresh standalone store");
        assert!(after.store().models_leave() > 0, "with no engine running, models go for a file");
        assert!(
            !Arc::ptr_eq(&after.writer, &old_writer),
            "store() must never hand out a stopped machine's leaving writer after Handover drops"
        );
        drop(after);
        drop(old_writer);

        // 2. Same-root old writer still alive after Handover drops: store() fails closed with
        //    STORE_BUSY instead of handing out the old writer, and succeeds once it drops.
        let default_root = store_root().unwrap();
        let mut same_raw = StoreWriter::open_exclusive(&default_root).unwrap();
        same_raw.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let same_writer: cozy_runtime::in_process::SharedStoreWriter = Arc::new(Mutex::new(same_raw));
        attach_shared_writer(Arc::clone(&same_writer));
        let handover = Handover::begin(Some(Arc::clone(&same_writer)));
        drop(handover);
        let busy = store().err().expect("same-root store() must not hand out cleared leaving writer");
        assert_eq!(busy.code, "file_store_unusable");
        assert!(busy.message.contains("STORE_BUSY"), "unexpected error: {busy:?}");
        drop(same_writer);
        let recovered = store().expect("store() must succeed once old writer drops");
        drop(recovered);

        // 3. attach_shared_writer() also clears `leaving` immediately.
        let mut w_a = StoreWriter::open_exclusive(dir.path().join("writer-a")).unwrap();
        w_a.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let w_a: cozy_runtime::in_process::SharedStoreWriter = Arc::new(Mutex::new(w_a));
        let mut w_b = StoreWriter::open_exclusive(dir.path().join("writer-b")).unwrap();
        w_b.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let w_b: cozy_runtime::in_process::SharedStoreWriter = Arc::new(Mutex::new(w_b));

        attach_shared_writer(Arc::clone(&w_a));
        let _handover = Handover::begin(Some(Arc::clone(&w_a)));
        attach_shared_writer(Arc::clone(&w_b));
        assert!(writing().leaving.upgrade().is_none(), "attach_shared_writer must clear leaving");
        let attached = store().expect("store() returns newly attached writer");
        assert!(Arc::ptr_eq(&attached.writer, &w_b));
        drop((attached, _handover, w_a, w_b));
    }
}
