//! Verified local encrypted-workspace selection. No peer can make an ordinary machine
//! endpoint silently write private bytes to global storage, and a missing/locked mount
//! never becomes a plaintext fallback directory.
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{self, Read},
    path::PathBuf,
    sync::{Arc, Condvar, LazyLock, Mutex, OnceLock, Weak, atomic::{AtomicBool, Ordering}},
};

use crate::{execution::Engine, project_objects::{Held, Records}, storage::Store};
use api::machine::{LOCAL_PRIVATE_MARKER, LocalPrivateMarker, LocalPrivateStorage};
use platform::durable::{FileId, create_dir_below};
use sha2::{Digest, Sha256};

pub(crate) const AREA: &str = ".vault-machine";

struct Verified {
    descriptor: LocalPrivateStorage,
    /// The engines `admit` has opened it for: one that stops and the next may be in one process. Locked while it does.
    open: Mutex<Vec<Weak<Engine>>>,
    actor: String,
    proof: Proof,
    /// Its folder or its path is another project's now (`leave`).
    left: AtomicBool,
    store: Mutex<Option<Arc<Store>>>,
    records: OnceLock<Arc<Records>>,
    /// Held while they're opened, which may never end.
    opening: Mutex<()>,
    roots: Mutex<crate::storage::Roots>,
    unfinished: Mutex<Unfinished>,
}

/// The records of a project's unfinished runs, which everybody asks for: read here, not in its folder, which may never answer. By
/// their context, each by its payload's name (`private_journal`): only the machine journal says which is the run's, and one it
/// doesn't name is never read. The one before is kept too, for as long as the journal may still name it.
type Unfinished = HashMap<String, Vec<(String, Payload)>>;
/// A payload, and whether it's the one its row names (`private_journal::newest`).
pub(crate) type Payload = (Arc<[u8]>, bool);

impl Verified {
    fn records(&self) -> io::Result<Arc<Records>> {
        if let Some(records) = self.records.get() {
            return Ok(records.clone());
        }
        let _opening = self.opening.lock().unwrap();
        if self.records.get().is_none() {
            let _ = self.records.set(Arc::new(Records::open(&area(&self.descriptor)?)?));
        }
        Ok(self.records.get().expect("opened just now").clone())
    }

    /// Its project isn't in this folder any more: what's open there closes, a store that a run still uses as that ends, and nothing opens
    /// there by this scope again. It still says which runs of the project go. Answers whether it was in it until now.
    fn leave(&self) -> bool {
        let left = !self.left.swap(true, Ordering::SeqCst);
        if let Some(Err(error)) = self.records.get().map(|records| records.close()) {
            tracing::warn!("a project's records in the folder it was in: {}", kind(&error));
        }
        *self.store.lock().unwrap() = None;
        left
    }

    /// Whether `proof`, of its path, says that its folder is still there and its own.
    fn is_in(&self, proof: Proof) -> bool {
        !self.left.load(Ordering::SeqCst) && proof == self.proof
    }
}

/// What shows, with its path, that a folder is still the one a project was verified in: its marker, and the folder itself (cr-628), as a
/// copy put in its path came with the marker. Not for an encrypted project's view, which gets a new marker each time it's mounted: on
/// Windows two of them may have the same id.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Proof {
    token_hash: [u8; 32],
    folder: Option<FileId>,
}

static VERIFIED: LazyLock<Mutex<HashMap<String, Arc<Verified>>>> = LazyLock::new(Mutex::default);

/// Where this machine keeps the births of the processes it starts with each vault view's interpreter (cl-1064): a lock that couldn't
/// reach this machine ends them by these, so a hung machine's processes hold no project's decrypted bytes past its lock. One file a
/// view, named by a digest of its project, generation and view path (a drive letter is used again on Windows), holding the digest of
/// its view path and the births: no project's id, name or folder. It goes at the view's close, at the clean-up a lock owed, and as its
/// scope ends; a machine starting again drops those whose processes have all ended.
static BIRTHS: Mutex<Option<PathBuf>> = Mutex::new(None);
static BIRTHS_WRITE: Mutex<()> = Mutex::new(());

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct Births {
    /// The digest of its view's path, so a view's clean-up finds it by the view alone.
    view: String,
    births: Vec<platform::process::Birth>,
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    Sha256::digest(bytes.as_ref()).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `descriptor` as the machine's journal keeps it: nothing there may say where an encrypted project is, so its path is a digest, as in a
/// births file. Who opens the project says where it is (`resolve`).
pub(crate) fn unplaced(descriptor: &LocalPrivateStorage) -> LocalPrivateStorage {
    let mut descriptor = descriptor.clone();
    if !descriptor.ordinary && descriptor.view_root.is_absolute() {
        descriptor.view_root = hex(descriptor.view_root.to_string_lossy().as_bytes()).into();
    }
    descriptor
}

/// The name a view's births file has: Calcifer names it the same way (`Machines::end_executors`).
fn births_key(project_id: &str, generation: u64, view: &std::path::Path) -> String {
    hex(format!("{project_id}\0{generation}\0{}", view.to_string_lossy()))
}

fn read_births(path: &std::path::Path) -> Births {
    fs::read(path).ok().and_then(|raw| serde_json::from_slice(&raw).ok()).unwrap_or_default()
}

/// Keeps births in `dir` (`BIRTHS`), dropping what an earlier machine kept of views whose processes have all ended.
pub(crate) fn keep_births_in(dir: PathBuf) -> io::Result<()> {
    fs::create_dir_all(&dir)?;
    platform::durable::set_mode(&dir, 0o700)?;
    for entry in fs::read_dir(&dir)? {
        let path = entry?.path();
        if read_births(&path).births.iter().all(|birth| !platform::process::Exact::open(birth).is_ok_and(|open| open.is_some())) {
            let _ = fs::remove_file(&path);
        }
    }
    *BIRTHS.lock().unwrap() = Some(dir);
    Ok(())
}

/// A process of the code whose interpreter is `python` started as `birth`: kept under its view, if an encrypted project's view
/// holds it (the longest such view).
pub(crate) fn record_birth(python: &std::path::Path, birth: &platform::process::Birth) -> io::Result<()> {
    // Held across the look-up: a view closing meanwhile forgets its births only after this write.
    let _writing = BIRTHS_WRITE.lock().unwrap();
    let Some(dir) = BIRTHS.lock().unwrap().clone() else { return Ok(()) };
    let scope = VERIFIED.lock().unwrap().values()
        .filter(|scope| !scope.descriptor.ordinary && python.starts_with(&scope.descriptor.view_root))
        .max_by_key(|scope| scope.descriptor.view_root.as_os_str().len())
        .map(|scope| scope.descriptor.clone());
    let Some(scope) = scope else { return Ok(()) };
    let path = dir.join(births_key(&scope.project_id, scope.generation, &scope.view_root));
    let mut kept = read_births(&path);
    kept.view = hex(scope.view_root.to_string_lossy().as_bytes());
    kept.births.retain(|held| platform::process::Exact::open(held).is_ok_and(|open| open.is_some()));
    kept.births.push(birth.clone());
    let staged = path.with_extension("next");
    fs::write(&staged, serde_json::to_vec(&kept).map_err(io::Error::other)?)?;
    platform::durable::set_mode(&staged, 0o600)?;
    fs::rename(&staged, &path)
}

/// A view's births go: it closed, its scope ended, or a lock's owed clean-up of it was done. Found by the view alone, so a machine
/// started again since forgets them too.
pub(crate) fn forget_births(view: &std::path::Path) {
    let Some(dir) = BIRTHS.lock().unwrap().clone() else { return };
    let digest = hex(view.to_string_lossy().as_bytes());
    let _writing = BIRTHS_WRITE.lock().unwrap();
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        if read_births(&entry.path()).view == digest {
            let _ = fs::remove_file(entry.path());
        }
    }
}
tokio::task_local! { static REQUEST: LocalPrivateStorage; }
thread_local! {
    static CURRENT: RefCell<Option<LocalPrivateStorage>> = const { RefCell::new(None) };
    static HTTP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What an error says, or one that wraps it, if a project's folder can't be reached or isn't open here; a run's reason, in a person's
/// words (`Failure::encode`).
pub(crate) const DENIED: &str = "the local private workspace is locked or not authorized";
pub(crate) fn denied() -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, DENIED)
}

/// How many have asked for each of a project's in its folder since that last answered anybody.
static UNANSWERED: Mutex<BTreeMap<(Asked, PathBuf), usize>> = Mutex::new(BTreeMap::new());
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Asked {
    Opening,
    Marker,
    Records,
}
/// Each that waits keeps a thread of those all requests share. After so many without one answer, the next requests are told; of those one
/// asks each time their count has doubled, as the folder may be there again for whoever asks anew.
pub(crate) const UNANSWERED_REQUESTS: usize = 64;

#[derive(Debug)]
struct Silent;
impl std::fmt::Display for Silent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("This project's folder isn't answering. Check the drive it's on; its runs go on once it answers.")
    }
}
impl std::error::Error for Silent {}
pub(crate) fn silent(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|inner| inner.is::<Silent>())
}
pub(crate) fn silent_again(error: &io::Error) -> Option<io::Error> {
    silent(error).then(|| io::Error::new(error.kind(), Silent))
}

/// `ask`, which waits for `what` in the project's folder for as long as that takes; a request isn't let in where many already do (`Silent`).
pub(crate) fn asking<T>(what: Asked, project: &LocalPrivateStorage, ask: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
    let _at_work = at_work(&project.project_id);
    let asked = (what, project.view_root.clone());
    {
        let mut unanswered = UNANSWERED.lock().unwrap();
        let unanswered = unanswered.entry(asked.clone()).or_default();
        *unanswered += 1;
        if *unanswered > UNANSWERED_REQUESTS && !unanswered.is_power_of_two() && (HTTP.get() || what == Asked::Opening) {
            return Err(io::Error::other(Silent));
        }
    }
    let answer = ask();
    UNANSWERED.lock().unwrap().remove(&asked);
    answer
}

fn proof(descriptor: &LocalPrivateStorage) -> io::Result<Proof> {
    asking(Asked::Marker, descriptor, || read_proof(descriptor))
}

fn read_proof(descriptor: &LocalPrivateStorage) -> io::Result<Proof> {
    if descriptor.project_id.is_empty()
        || descriptor.project_id.len() > 256
        || descriptor.project_id.chars().any(char::is_control)
        || descriptor.generation == 0
        || !descriptor.view_root.is_absolute()
    {
        return Err(denied());
    }
    let real = platform::durable::canonical(&descriptor.view_root).map_err(|_| denied())?;
    if real != descriptor.view_root {
        return Err(denied());
    }
    let path = real.join(LOCAL_PRIVATE_MARKER);
    if fs::symlink_metadata(&path)
        .map_err(|_| denied())?
        .file_type()
        .is_symlink()
    {
        return Err(denied());
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|_| denied())?
        .take(8193)
        .read_to_end(&mut bytes)
        .map_err(|_| denied())?;
    if bytes.len() > 8192 {
        return Err(denied());
    }
    let marker: LocalPrivateMarker = serde_json::from_slice(&bytes).map_err(|_| denied())?;
    if marker.format_version != 1
        || marker.storage != *descriptor
        || marker.token.len() != 64
        || !marker.token.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(denied());
    }
    let folder = descriptor.ordinary.then(|| FileId::at(&real)).transpose().map_err(|_| denied())?;
    Ok(Proof { token_hash: digest(&marker.token), folder })
}

fn digest(token: &str) -> [u8; 32] {
    Sha256::digest(token.as_bytes()).into()
}

/// The scope `descriptor`'s project is open in here. Its folder isn't asked: it may be locked since.
fn open_scope(descriptor: &LocalPrivateStorage) -> io::Result<Arc<Verified>> {
    let verified = VERIFIED
        .lock()
        .unwrap()
        .get(&descriptor.project_id)
        .cloned()
        .ok_or_else(denied)?;
    // Historical records retain their original generation/context. Full project rekey
    // copies their retained blobs into the new encrypted backing before cutover.
    if descriptor.generation == 0 || descriptor.generation > verified.descriptor.generation {
        return Err(denied());
    }
    Ok(verified)
}

/// What a run's `descriptor` names, as it's open here, for what asks nothing of its folder; what does looks there itself.
pub(crate) fn as_opened(descriptor: &LocalPrivateStorage) -> io::Result<LocalPrivateStorage> {
    Ok(open_scope(descriptor)?.descriptor.clone())
}

/// `payload`, under `context`, is what the name `name` reads as: an unfinished run's record.
pub(crate) fn keep_unfinished(descriptor: &LocalPrivateStorage, context: &str, name: &str, payload: Payload) {
    let Ok(scope) = open_scope(descriptor) else { return };
    let mut unfinished = scope.unfinished.lock().unwrap();
    let kept = unfinished.entry(context.to_owned()).or_default();
    kept.drain(..kept.len().saturating_sub(1));
    kept.push((name.to_owned(), payload));
}

/// The payload `name` under `context`, if it's kept here.
pub(crate) fn unfinished(descriptor: &LocalPrivateStorage, context: &str, name: &str) -> io::Result<Option<Payload>> {
    let scope = open_scope(descriptor)?;
    let unfinished = scope.unfinished.lock().unwrap();
    Ok(unfinished.get(context).and_then(|kept| kept.iter().find(|(kept, _)| kept == name)).map(|(_, payload)| payload.clone()))
}

/// No row names the payload `name`: its write failed.
pub(crate) fn not_written(descriptor: &LocalPrivateStorage, name: &str) {
    if let Ok(scope) = open_scope(descriptor) {
        scope.unfinished.lock().unwrap().values_mut().for_each(|kept| kept.retain(|(kept, _)| kept != name));
    }
}

/// The run whose record `context` is ended, and the journal says so.
pub(crate) fn finished(project_id: &str, context: &str) {
    let scope = VERIFIED.lock().unwrap().get(project_id).cloned();
    if let Some(scope) = scope {
        scope.unfinished.lock().unwrap().remove(context);
    }
}

fn verified_scope(descriptor: &LocalPrivateStorage) -> io::Result<Arc<Verified>> {
    let verified = open_scope(descriptor)?;
    crate::private_journal::may_ask()?;
    if !verified.is_in(proof(&verified.descriptor)?) {
        return Err(denied());
    }
    Ok(verified)
}

/// Called only after machine/controller authentication and the local-mode check. New
/// admissions must prove the EXACT currently mounted generation. The marker's token is
/// never retained in a global journal; only its process-local hash is kept here.
pub(crate) fn register(
    descriptor: &LocalPrivateStorage,
    token: &str,
    actor: &str,
) -> io::Result<bool> {
    let proof = proof(descriptor)?;
    if digest(token) != proof.token_hash {
        return Err(denied());
    }
    let project = &descriptor.project_id;
    let mut earlier: Option<Looked> = None;
    loop {
        let mut all = VERIFIED.lock().unwrap();
        if let Some(old) = all.get(project) {
            if old.actor != actor {
                return Err(denied());
            }
            if old.descriptor == *descriptor && old.is_in(proof) {
                return Ok(false);
            }
        }
        // Its earlier folder may never answer: looked at with the list free, and again if the project was opened or closed since.
        let Some(earlier) = earlier.take().filter(|earlier| earlier.current(&all, project)) else {
            drop(all);
            earlier = Some(look(project));
            continue;
        };
        if earlier.held {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "close the previous private execution scope before replacing it",
            ));
        }
        let now = Arc::new(Verified {
            descriptor: descriptor.clone(),
            open: Mutex::default(),
            actor: actor.to_owned(),
            proof,
            left: AtomicBool::new(false),
            store: Mutex::new(None),
            records: OnceLock::new(),
            opening: Mutex::default(),
            roots: Mutex::default(),
            unfinished: Mutex::default(),
        });
        let _opening = now.opening.lock().unwrap();
        let was = all.insert(project.clone(), now.clone());
        let same_path = |open: &Verified| open.descriptor.view_root == descriptor.view_root;
        let others: Vec<_> = all.iter().filter(|(id, open)| *id != project && same_path(open)).map(|(_, open)| open.clone()).collect();
        drop(all);
        // What is open in this path or this folder closes before this one's records open: they'd be flushed through its file.
        others.iter().for_each(|other| { other.leave(); });
        match was {
            Some(was) if proof.folder.is_some() && (same_path(&was) || was.proof.folder == proof.folder) => { was.leave(); }
            Some(was) => closes(was),
            None => {}
        }
        return Ok(true);
    }
}

/// Closes what a project had open in a folder it isn't in any more, on a thread of its own: that drive may never answer, not even as a lock
/// there is let go of.
fn closes(scope: Arc<Verified>) {
    let _ = std::thread::Builder::new().name("project-closes".into()).spawn(move || drop(scope));
}

/// Resolve a verified current mount for a current or retained historical descriptor.
/// Stored physical view paths are not authoritative across mount/recovery changes.
pub(crate) fn resolve(descriptor: &LocalPrivateStorage) -> io::Result<LocalPrivateStorage> {
    Ok(verified_scope(descriptor)?.descriptor.clone())
}

/// Why a link's workspace can't be read: not open here now, or no longer what the link was made for.
pub(crate) enum Unopened {
    Closed,
    Changed,
}

/// `project_id`'s workspace as `actor` opened it, unencrypted and still at `generation`: where a capability `actor` signed for that
/// project's run reads (cl-1066). An encrypted one, or one encrypted or rekeyed since, is never one.
pub(crate) fn opened(project_id: &str, generation: u64, actor: &str) -> Result<LocalPrivateStorage, Unopened> {
    let held = VERIFIED.lock().unwrap().get(project_id).cloned().filter(|held| held.actor == actor).ok_or(Unopened::Closed)?;
    if !held.descriptor.ordinary || held.descriptor.generation != generation {
        return Err(Unopened::Changed);
    }
    verified_scope(&held.descriptor).map(|scope| scope.descriptor.clone()).map_err(|_| Unopened::Closed)
}

/// Conservative metadata classification for generation/import/JIT probes. It grants
/// no access: actual I/O still resolves and revalidates the mounted proof each time.
pub(crate) fn is_private_path(path: &std::path::Path) -> bool {
    VERIFIED
        .lock()
        .unwrap()
        .values()
        .any(|scope| path.starts_with(&scope.descriptor.view_root))
}

pub(crate) fn root(descriptor: &LocalPrivateStorage) -> io::Result<PathBuf> {
    area(&resolve(descriptor)?)
}

/// Where the current scope's encrypted project keeps its own packages. None: outside one. An unencrypted project's are with all others.
pub(crate) fn packages() -> io::Result<Option<PathBuf>> {
    current().filter(|project| !project.ordinary).map(|project| Ok(root(&project)?.join("generations"))).transpose()
}

/// Whatever makes a folder in it uses `create_dir_below`: a view that has gone meanwhile stays gone.
fn area(verified: &LocalPrivateStorage) -> io::Result<PathBuf> {
    let area = verified.view_root.join(AREA);
    create_dir_below(&verified.view_root, &area)?;
    follows_none(&area)?;
    platform::durable::set_mode(&area, 0o700)?;
    Ok(area)
}

/// Refuses `folder` if it's a link or has one in it: what a project's runs write and remove is all in its own folders.
fn follows_none(folder: &std::path::Path) -> io::Result<()> {
    if fs::symlink_metadata(folder)?.is_symlink() || fs::read_dir(folder)?.flatten().any(|at| at.file_type().is_ok_and(|at| at.is_symlink())) {
        let why = format!("This project's {AREA} is a link or has one in it. Put a folder in the link's place.");
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, why));
    }
    Ok(())
}

/// Only private run media/trees/results use this store. Public model weights retain the
/// existing machine-wide store and are never copied here merely because a run is private.
pub(crate) fn store(descriptor: &LocalPrivateStorage) -> io::Result<Arc<Store>> {
    let scope = verified_scope(descriptor)?;
    let path = root(&scope.descriptor)?.join("objects");
    loop {
        let mut held = scope.store.lock().unwrap();
        if let Some(store) = held.as_ref() {
            return Ok(store.clone());
        }
        if path.is_dir() {
            follows_none(&path)?;
        }
        match Store::shared(&path) {
            Ok(store) => return Ok(held.insert(Arc::new(store)).clone()),
            Err(tensorfs::store::Error::StoreBusy { .. }) => {}
            Err(error) => return Err(io::Error::other(error)),
        }
        drop(held);
        if !others_leave(&scope) {
            return Err(Held::Objects.into());
        }
    }
}

/// Whether another project was open here in `scope`'s folder, and now leaves it: it was moved since, and a copy of it goes on in its place
/// as that project. Only if the folder is in use: two drives with the same number, as a cloned one has, may have a folder of the same id.
fn others_leave(scope: &Verified) -> bool {
    let its = |id: &str, open: &Verified| id != scope.descriptor.project_id && scope.proof.folder.is_some() && open.proof.folder == scope.proof.folder;
    let others: Vec<_> = VERIFIED.lock().unwrap().iter().filter(|(id, open)| its(id, open)).map(|(_, open)| open.clone()).collect();
    others.iter().fold(false, |left, other| other.leave() || left)
}

/// The project's own database, opened once a scope and closed with it.
pub(crate) fn records(descriptor: &LocalPrivateStorage) -> io::Result<Arc<Records>> {
    verified_scope(descriptor)?.records()
}

/// `register`, with the project's records open once it returns, here where no lock of the machine's journal is held: an earlier
/// build's files move into them now (`private_journal::adopt_files`). If they can't be opened, the run that needs them says why.
///
/// If it has unfinished runs here, no other program writes to its records before they go on (`Records::keep`). While one does the
/// project isn't open, and the next request opens it. Answers whether that is new to `engine`, which then takes up those runs.
pub(crate) fn admit(engine: &Arc<Engine>, descriptor: &LocalPrivateStorage, token: &str, actor: &str) -> io::Result<bool> {
    let unfinished = || engine.read_journal(|journal| journal.private_active(&descriptor.project_id));
    loop {
        register(descriptor, token, actor)?;
        let now = || VERIFIED.lock().unwrap().get(&descriptor.project_id).cloned();
        let Some(scope) = now() else { continue };
        // Whoever asks for the project as it opens waits here for what comes of that, and tries again if it didn't open.
        let mut open = scope.open.lock().unwrap();
        if !now().is_some_and(|now| Arc::ptr_eq(&now, &scope)) {
            continue;
        }
        let fresh = !open.iter().any(|by| by.as_ptr() == Arc::as_ptr(engine));
        let keep = |records: Arc<Records>| {
            if fresh {
                if unfinished()? { records.keep()?; }
                // Its last run may have ended, and let go, just before there was anything to let go.
                let turn = records.turn();
                if !unfinished()? {
                    // Nor has another Cozy a run in it, so what's left there of runs is nobody's.
                    if records.keep().is_ok() {
                        records.clear_plans();
                        engine.drop_left(&root(&scope.descriptor)?);
                    }
                    records.let_go(turn, 0);
                }
                let runs = engine.read_journal(|journal| journal.unfinished_records(&descriptor.project_id))?;
                for submission in crate::private_journal::keep_unfinished(runs).into_iter().filter(|run| !run.preparation_id.is_empty()) {
                    // Kept by the engine once read (`RunTable`); one that can't be is that run's own trouble.
                    let _ = within(Some(scope.descriptor.clone()), || engine.preparation(&submission.actor, &submission.preparation_id));
                }
            }
            Ok(())
        };
        if fresh {
            engine.opened(&descriptor.project_id);
        }
        if let Err(error) = scope.records().and_then(keep) {
            if fresh && crate::project_objects::held_open(&error) {
                VERIFIED.lock().unwrap().retain(|_, now| !Arc::ptr_eq(now, &scope));
                return Err(error);
            }
            tracing::warn!("a project's records couldn't be opened: {}", kind(&error));
        }
        if fresh {
            open.retain(|by| by.strong_count() > 0);
            open.push(Arc::downgrade(engine));
        }
        return Ok(fresh);
    }
}

/// `project_id` is new to `engine` for who next asks for something of it (`admit`).
pub(crate) fn opens_anew(engine: &Engine, project_id: &str) {
    let scope = VERIFIED.lock().unwrap().get(project_id).cloned();
    if let Some(scope) = scope {
        scope.open.lock().unwrap().retain(|by| !std::ptr::eq(by.as_ptr(), engine));
    }
}

/// `project_id`'s own database, if it's open here.
fn opened_records(project_id: &str) -> Option<Arc<Records>> {
    VERIFIED.lock().unwrap().get(project_id)?.records.get().cloned()
}
/// How many units had kept `project_id` until now (`Records::turn`).
pub(crate) fn turn(project_id: &str) -> Option<u64> {
    opened_records(project_id).map(|records| records.turn())
}
/// A unit has let go of its locks: the projects it `kept`, and those none of whose runs went on as of the turn it saw.
pub(crate) fn rest(rests: &BTreeMap<String, u64>, kept: &[LocalPrivateStorage]) {
    for (project, turn) in rests {
        if let Some(records) = opened_records(project) {
            records.let_go(*turn, kept.iter().filter(|storage| storage.project_id == *project).count());
        }
    }
    kept.iter().filter_map(|storage| opened_records(&storage.project_id)).for_each(|records| records.kept());
}

pub(crate) fn retain(
    descriptor: &LocalPrivateStorage,
    objects: &[tensorfs::format::ObjectRef],
) -> io::Result<()> {
    let scope = verified_scope(descriptor)?;
    let storage = store(&scope.descriptor)?;
    let retained = scope.roots.lock().unwrap().add(&storage, objects);
    retained
}

/// The scope a project is open in, not kept open by this.
#[derive(Clone)]
pub(crate) struct Open(String, Option<Weak<Verified>>);
impl Open {
    pub(crate) fn of(project_id: &str) -> Self {
        Self(project_id.to_owned(), VERIFIED.lock().unwrap().get(project_id).map(Arc::downgrade))
    }
    /// Whether it's still open in the same one.
    pub(crate) fn still(&self) -> bool {
        let now = Self::of(&self.0).1;
        now.zip(self.1.as_ref()).is_some_and(|(now, then)| now.ptr_eq(then))
    }
}

/// Which scope a project was open in as it was looked at, not kept open by this, and whether its folder held it then.
pub(crate) struct Looked {
    scope: Option<Weak<Verified>>,
    pub(crate) held: bool,
}

impl Looked {
    /// Whether the project is still open in the scope it was looked at in, or still in none.
    fn current(&self, all: &HashMap<String, Arc<Verified>>, project_id: &str) -> bool {
        all.get(project_id).map(Arc::as_ptr) == self.scope.as_ref().map(Weak::as_ptr)
    }
}

/// Whether `project_id` is open here. Its folder isn't asked.
pub(crate) fn is_open(project_id: &str) -> bool {
    VERIFIED.lock().unwrap().contains_key(project_id)
}

/// Whether `project_id` is open here, in a folder that still holds it. The folder may never answer: never asked with a lock held.
pub(crate) fn look(project_id: &str) -> Looked {
    let open = VERIFIED.lock().unwrap().get(project_id).map(|scope| (Arc::downgrade(scope), scope.descriptor.clone(), scope.proof, scope.left.load(Ordering::SeqCst)));
    let held = open.as_ref().is_some_and(|(_, descriptor, was, left)| !left && proof(descriptor).is_ok_and(|now| now == *was));
    Looked { scope: open.map(|(scope, ..)| scope), held }
}

/// Root first refuses active jobs and reaps only this scope's idle executors. Then the
/// cache can be dropped so no retained upload/store handle silently keeps FUSE busy.
/// A project whose folder is gone: its verified scope and store handle go (cl-1031). Not if a folder held it as it was `looked` at, or
/// it was opened since: answered false.
pub(crate) fn forget(project_id: &str, looked: &Looked) -> bool {
    let mut all = VERIFIED.lock().unwrap();
    if looked.held || !looked.current(&all, project_id) {
        return false;
    }
    let gone = all.remove(project_id);
    drop(all);
    if let Some(scope) = gone {
        forget_births(&scope.descriptor.view_root);
        closes(scope);
    }
    true
}

pub(crate) fn close(descriptor: &LocalPrivateStorage, actor: &str) -> io::Result<()> {
    let mut all = VERIFIED.lock().unwrap();
    let Some(scope) = all.get(&descriptor.project_id).cloned() else {
        return Ok(());
    };
    if scope.actor != actor || scope.descriptor.generation != descriptor.generation {
        return Err(denied());
    }
    let mut store = scope.store.lock().unwrap();
    if store.as_ref().is_some_and(|store| Arc::strong_count(store) > 1) {
        return Err(io::Error::new(
            io::ErrorKind::ResourceBusy,
            "private input/output handles are still in use",
        ));
    }
    *scope.roots.lock().unwrap() = crate::storage::Roots::default();
    *store = None;
    drop(store);
    all.remove(&descriptor.project_id);
    drop(all);
    forget_births(&descriptor.view_root);
    // Kept in its scope, closed, so that whoever still holds the scope opens no other.
    let _opening = scope.opening.lock().unwrap();
    scope.records.get().map_or(Ok(()), |records| records.close())
}

/// HTTP blocking work carries the verified scope. Background work reads its immutable
/// scope from Invocation; it must never inherit another request's thread-local scope.
pub(crate) fn current() -> Option<LocalPrivateStorage> {
    CURRENT
        .with(|value| value.borrow().clone())
        .or_else(|| REQUEST.try_with(Clone::clone).ok())
}

/// This thread's work for a project, until dropped.
pub(crate) struct AtWork(bool);
static AT_WORK: LazyLock<Mutex<HashMap<u32, String>>> = LazyLock::new(Mutex::default);
/// This thread works for `project_id`, whose folder it may ask: it may never come back (`wait_out`).
pub(crate) fn at_work(project_id: &str) -> AtWork {
    let (mut all, tid) = (AT_WORK.lock().unwrap_or_else(|e| e.into_inner()), platform::process::current_tid());
    let first = tid != 0 && !all.contains_key(&tid);
    if first {
        all.insert(tid, project_id.to_owned());
    }
    AtWork(first)
}
impl Drop for AtWork {
    fn drop(&mut self) {
        if self.0 {
            AT_WORK.lock().unwrap_or_else(|e| e.into_inner()).remove(&platform::process::current_tid());
        }
    }
}
/// Whether a thread, this one aside, works for one of `projects`.
pub(crate) fn working(projects: &BTreeSet<String>) -> bool {
    let own = platform::process::current_tid();
    AT_WORK.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(tid, project)| *tid != own && projects.contains(project))
}
/// How long all the threads left may show no progress before the machine's stop leaves them.
const STALL: std::time::Duration = if cfg!(test) { std::time::Duration::from_secs(2) } else { platform::contain::STALL };
/// As the machine stops: waits until it's `done`, or until threads that work for `projects` are left and none of them moves any more, as in
/// a folder that doesn't answer. Those projects. Only Linux says whether a thread moves; elsewhere this waits.
pub(crate) fn wait_out(projects: &BTreeSet<String>, done: impl Fn() -> bool) -> BTreeSet<String> {
    let (mut seen, mut since) = (vec![], std::time::Instant::now());
    while !done() {
        let own = platform::process::current_tid();
        let left: Vec<(u32, String)> = AT_WORK.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|(tid, project)| **tid != own && projects.contains(*project)).map(|(tid, project)| (*tid, project.clone())).collect();
        let now: Vec<_> = left.iter().map(|(tid, _)| (*tid, platform::process::thread_meter(std::process::id(), *tid))).collect();
        if now.is_empty() || now != seen || now.iter().any(|(_, meter)| meter.is_none()) {
            (seen, since) = (now, std::time::Instant::now());
        } else if since.elapsed() >= STALL {
            return left.into_iter().map(|(_, project)| project).collect();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    BTreeSet::new()
}

/// What a run `takes` from its project's folder before it starts, on a thread of its own. Some(None): the folder isn't there. None: that
/// thread doesn't move any more (as in `wait_out`). Then it's `left`, `later` hears whether the folder is there, and what it took is dropped.
pub(crate) fn taken<T: Send + 'static>(
    storage: &LocalPrivateStorage, takes: impl FnOnce() -> io::Result<T> + Send + 'static, left: impl FnOnce(), later: impl FnOnce(bool) + Send + 'static,
) -> Option<Option<io::Result<T>>> {
    struct Taking<T> {
        thread: Option<u32>,
        took: Option<Option<io::Result<T>>>,
        left: bool,
    }
    let taking = Arc::new((Mutex::new(Taking { thread: None, took: None, left: false }), Condvar::new()));
    let (its, folder) = (taking.clone(), storage.clone());
    let thread = std::thread::Builder::new().name("project-folder".into()).spawn(move || {
        let _at_work = at_work(&folder.project_id);
        its.0.lock().unwrap().thread = Some(platform::process::current_tid());
        let took = resolve(&folder).and_then(|_| takes());
        let took = (took.is_ok() || resolve(&folder).is_ok()).then_some(took);
        let mut taking = its.0.lock().unwrap();
        if taking.left {
            drop(taking);
            let there = took.is_some();
            drop(took);
            return later(there);
        }
        taking.took = Some(took);
        its.1.notify_all();
    });
    let thread = match thread {
        Ok(thread) => thread,
        Err(error) => return Some(Some(Err(error))),
    };
    let (mut seen, mut since) = (None, std::time::Instant::now());
    let mut now = taking.0.lock().unwrap();
    loop {
        if let Some(took) = now.took.take() { return Some(took); }
        if thread.is_finished() { return Some(Some(Err(io::Error::other("the thread that took this run's files broke off")))); }
        let meter = now.thread.and_then(|thread| platform::process::thread_meter(std::process::id(), thread));
        if meter.is_none() || meter != seen {
            (seen, since) = (meter, std::time::Instant::now());
        } else if since.elapsed() >= STALL {
            left();
            now.left = true;
            return None;
        }
        now = taking.1.wait_timeout(now, std::time::Duration::from_millis(20)).unwrap().0;
    }
}

pub(crate) fn within<T>(scope: Option<LocalPrivateStorage>, work: impl FnOnce() -> T) -> T {
    let _at_work = scope.as_ref().map(|scope| at_work(&scope.project_id));
    struct Restore(Option<LocalPrivateStorage>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|current| *current.borrow_mut() = self.0.take());
        }
    }
    let restore = Restore(CURRENT.with(|current| current.replace(scope)));
    let value = work();
    drop(restore);
    value
}

/// A private HTTP future keeps its scope across awaits without leaking thread-local state
/// into an unrelated request polled by the same Tokio worker.
pub(crate) async fn request<T>(
    scope: LocalPrivateStorage,
    work: impl std::future::Future<Output = T>,
) -> T {
    REQUEST.scope(scope, work).await
}

/// Distinguish an authenticated HTTP boundary (public or private) from trusted internal
/// engine work. Public HTTP must not discover private records through a global endpoint.
pub(crate) fn http_scope() -> Option<Option<LocalPrivateStorage>> {
    HTTP.with(|active| active.get().then(current))
}

pub(crate) fn within_http<T>(scope: Option<LocalPrivateStorage>, work: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            HTTP.with(|active| active.set(self.0));
        }
    }
    let reset = Reset(HTTP.with(|active| active.replace(true)));
    let result = within(scope, work);
    drop(reset);
    result
}

pub(crate) async fn request_optional<T>(
    scope: Option<LocalPrivateStorage>,
    work: impl std::future::Future<Output = T>,
) -> T {
    match scope {
        Some(scope) => request(scope, work).await,
        None => work.await,
    }
}

/// The project in whose name `resource_key` put `key`.
pub(crate) fn keyed_by(key: &str) -> Option<&str> {
    let (length, rest) = key.strip_prefix("local-private:")?.split_once(':')?;
    rest.get(..length.parse().ok()?)
}

/// Namespace a metadata/cache resource without changing its wire identity or signer.
/// Logical project identity stays stable across physical key-generation rotation.
pub(crate) fn resource_key(key: &str) -> String {
    match current() {
        Some(scope) => {
            let prefix = format!(
                "local-private:{}:{}:",
                scope.project_id.len(),
                scope.project_id
            );
            if key.starts_with(&prefix) {
                key.to_owned()
            } else {
                format!("{prefix}{key}")
            }
        }
        None => key.to_owned(),
    }
}

/// Return the actual signer/wire identifier from this request's resource namespace.
pub(crate) fn unscoped_key(key: &str) -> String {
    match current() {
        Some(scope) => key
            .strip_prefix(&format!(
                "local-private:{}:{}:",
                scope.project_id.len(),
                scope.project_id
            ))
            .unwrap_or(key)
            .to_owned(),
        None => key.to_owned(),
    }
}

/// All currently verified live private project scopes (for background lease expiry sweeps).
pub(crate) fn verified_scopes() -> Vec<LocalPrivateStorage> {
    VERIFIED
        .lock()
        .unwrap()
        .values()
        .map(|value| value.descriptor.clone())
        .collect()
}

/// What the machine's log says of `error` where a project may be concerned: its kind and its number, without its text.
pub(crate) fn kind(error: &io::Error) -> String {
    match (crate::journal::waits_for(error), crate::journal::openly(error)) {
        (Some(why), Some(number)) => format!("{why} ({number})"),
        (Some(why), None) => why.to_owned(),
        (None, Some(number)) => format!("{} ({number})", error.kind()),
        (None, None) => error.kind().to_string(),
    }
}

/// Whether the machine's log may hold what run `run`'s work says: a project's stays in that run's own history, and a list's item
/// doesn't say whose it is.
fn said_openly(engine: &crate::execution::Engine, run: &str) -> bool {
    !engine.is_zero_trace()
        && current().is_none()
        && !crate::ahead::hidden(engine.run_name(run).sent_as())
        && matches!(engine.private_storage(run), Ok(None))
}

/// What a line about run `run` adds where the machine's log may hold it, else nothing.
pub(crate) fn openly(engine: &crate::execution::Engine, run: &str, detail: std::fmt::Arguments) -> String {
    if said_openly(engine, run) { detail.to_string() } else { String::new() }
}

/// `what` of run `run` failed: the log has the error's text, or of a project's run its `kind`, and its root's own history the text.
pub(crate) fn failed(engine: &crate::execution::Engine, run: &str, what: &'static str, error: &io::Error) {
    if said_openly(engine, run) {
        tracing::warn!(run, "{what}: {error}");
    } else {
        tracing::warn!(run, "{what}: {}", kind(error));
        // While its records take no write, a line for them would only wait in memory.
        if crate::journal::waits_for(error).is_none() {
            let _ = engine.append_warning(run, &format!("{what}: {error}"));
        }
    }
}

/// Job `job` lacked memory. The log says it of every project's run alike: a `Shortage` holds fixed words and numbers alone.
pub(crate) fn out_of_memory(job: impl std::fmt::Display, gpu: Option<&executor_api::PhysicalGpuId>, short: &executor_api::Shortage) {
    tracing::warn!(%job, gpu = gpu.map(tracing::field::display), "{short}");
}

/// Global machine logs keep only opaque run identity for protected (or unresolved)
/// storage. The detail goes into the authenticated run's private journal.
pub(crate) fn warning(engine: &crate::execution::Engine, run: &str, detail: impl std::fmt::Display) {
    if said_openly(engine, run) {
        tracing::warn!(run, "{detail}");
    } else {
        tracing::warn!(run, "execution warning; open the authorized run history for details");
        let _ = engine.append_warning(run, &detail.to_string());
    }
}

/// What a run's work says, kept out of the global subscriber the same way.
pub(crate) fn info(engine: &crate::execution::Engine, run: &str, detail: impl std::fmt::Display) {
    if said_openly(engine, run) {
        tracing::info!(run, "{detail}");
    }
}

/// Public provider weights keep the shared model cache. A private local weight file
/// cannot be imported there until model imports have their own protected-store contract.
pub(crate) fn check_model_source(source: &str) -> io::Result<()> {
    let private = current().is_some() || crate::sealed_vault::in_project();
    if !private || source.trim().is_empty() { return Ok(()); }
    if source.starts_with("object://") || source.starts_with("input://")
        || matches!(tensorfs::hf_remote::parse(source), Ok(tensorfs::hf_remote::Spec::Local(_)))
    {
        return Err(io::Error::new(io::ErrorKind::Unsupported,
            "local model-weight imports are unavailable in encrypted project execution"));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn opened_in(dir: &std::path::Path) -> LocalPrivateStorage { opened_as(dir, false) }
    fn opened_as(dir: &std::path::Path, ordinary: bool) -> LocalPrivateStorage {
        let was = platform::durable::canonical(dir).unwrap().join("was");
        fs::create_dir(&was).unwrap();
        let storage = LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root: was.clone(), ordinary };
        let marker = LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: "1".repeat(64) };
        fs::write(was.join(LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        register(&storage, &marker.token, "actor").unwrap();
        storage
    }

    /// What takes a run's files breaks off: whoever waits for them hears of it.
    #[test]
    fn a_thread_that_breaks_off_is_not_waited_for() {
        let dir = tempfile::tempdir().unwrap();
        let took = taken(&opened_in(dir.path()), || -> io::Result<()> { panic!("it broke off") }, || (), |_| ());
        assert!(took.unwrap().unwrap().is_err());
    }

    /// An input comes a byte at a time, for longer than a thread may stand still: the run waits for all of it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_slow_copy_is_waited_for_while_it_moves() {
        let dir = tempfile::tempdir().unwrap();
        let (comes, mut sends) = io::pipe().unwrap();
        let every = STALL / 4;
        let sender = std::thread::spawn(move || for _ in 0..8 {
            std::thread::sleep(every);
            io::Write::write_all(&mut sends, b"x").unwrap();
        });
        let mut input = crate::ephemeral::Part::from(fs::File::from(std::os::fd::OwnedFd::from(comes)));
        let mut copy = fs::File::create(dir.path().join("copy")).unwrap();
        let took = taken(&opened_in(dir.path()), move || io::copy(&mut input, &mut copy), || panic!("it was left"), |_| ());
        assert_eq!(took.unwrap().unwrap().unwrap(), 8);
        sender.join().unwrap();
    }

    /// A project's last run ends just as another is accepted: no other program writes to its records between that one's record there and
    /// its row, nor because of an end that didn't know of it.
    #[test]
    fn a_project_stays_kept_while_its_next_run_is_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let storage = opened_in(dir.path());
        records(&storage).unwrap();
        let other = rusqlite::Connection::open(storage.view_root.join(AREA).join("objects.sqlite3")).unwrap();
        other.busy_timeout(std::time::Duration::ZERO).unwrap();
        let writes = || other.execute_batch("BEGIN IMMEDIATE; COMMIT").is_ok();
        let last_ended = |turn: u64| rest(&BTreeMap::from([(storage.project_id.clone(), turn)]), &[]);
        assert!(writes());
        let before = turn(&storage.project_id).unwrap();
        crate::project_objects::change(&storage, true, false, |_| Ok(())).unwrap();
        last_ended(before);
        assert!(!writes(), "its row is yet to come");
        rest(&BTreeMap::new(), std::slice::from_ref(&storage));
        last_ended(before);
        assert!(!writes(), "it goes on");
        last_ended(turn(&storage.project_id).unwrap());
        assert!(writes());
    }

    /// A project is moved with a run going, and what it had open where it was never closes: its records are kept where it is now.
    #[test]
    fn a_moved_projects_records_are_kept_where_it_is_now() {
        let dir = tempfile::tempdir().unwrap();
        let storage = opened_as(dir.path(), true);
        records(&storage).unwrap().keep().unwrap();
        let _open = VERIFIED.lock().unwrap().get(&storage.project_id).cloned();
        let now = storage.view_root.with_file_name("now");
        fs::rename(&storage.view_root, &now).unwrap();
        let moved = LocalPrivateStorage { view_root: now.clone(), ..storage };
        let marker = LocalPrivateMarker { format_version: 1, storage: moved.clone(), token: "2".repeat(64) };
        fs::write(now.join(LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        register(&moved, &marker.token, "actor").unwrap();
        records(&moved).unwrap().keep().unwrap();
    }

    /// A project's folder is renamed and a copy put in its place, marker and all. One of the two goes on as the project and another project
    /// opens in the other: what each writes is in its own folder, whichever comes first, and nothing is written before it's opened there.
    #[test]
    fn a_copy_in_a_projects_path_is_another_folder() {
        let marked = |id: &str, at: &std::path::Path, token: &str| {
            let storage = LocalPrivateStorage { project_id: id.to_owned(), generation: 1, view_root: at.to_owned(), ordinary: true };
            let marker = LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: token.repeat(64) };
            fs::write(at.join(LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
            (storage, marker.token)
        };
        let object = |text: &str| tensorfs::format::ObjectRef::of(text.as_bytes());
        let writes = |project: &LocalPrivateStorage, text: &str| crate::project_objects::on(project, |records| crate::project_objects::bind(records, "actor", &object(text)));
        for (copy_goes_on, renamed_first) in [(true, false), (true, true), (false, false), (false, true)] {
            let dir = tempfile::tempdir().unwrap();
            let film = platform::durable::canonical(dir.path()).unwrap().join("film");
            let renamed = film.with_file_name("renamed");
            fs::create_dir(&film).unwrap();
            let (id, new) = (crate::uuid::simple().to_string(), crate::uuid::simple().to_string());
            let (project, token) = marked(&id, &film, "1");
            register(&project, &token, "actor").unwrap();
            writes(&project, "before").unwrap();
            store(&project).unwrap().put_bytes(b"before").unwrap();
            if let Err(why) = fs::rename(&film, &renamed) {
                assert!(cfg!(windows), "{why}: only Windows keeps a folder with open files where it is");
                return;
            }
            copied(&renamed, &film);
            let early = writes(&project, "early");
            let in_film = if copy_goes_on { (project.clone(), token.clone()) } else { marked(&new, &film, "2") };
            let in_renamed = if copy_goes_on { marked(&new, &renamed, "2") } else { marked(&id, &renamed, "1") };
            let mut both = [(&film, &in_film, "in the copy"), (&renamed, &in_renamed, "in the renamed one")];
            if renamed_first { both.reverse(); }
            let stored = both.map(|(_, (storage, token), own)| {
                register(storage, token, "actor").unwrap();
                writes(storage, own).unwrap();
                store(storage).map(|store| store.put_bytes(own.as_bytes()).unwrap())
            });
            for (at, _, own) in both {
                let records = rusqlite::Connection::open(at.join(AREA).join("objects.sqlite3")).unwrap();
                let has = |text: &str| records.query_row("SELECT EXISTS (SELECT 1 FROM objects WHERE sha256=?1)", [object(text).sha256], |row| row.get::<_, bool>(0)).unwrap();
                let found: Vec<_> = ["before", "early", "in the copy", "in the renamed one"].into_iter().filter(|text| has(text)).collect();
                assert_eq!(found, ["before", own], "{}, the copy goes on: {copy_goes_on}, renamed first: {renamed_first}", at.display());
            }
            assert_eq!(early.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
            for ((at, _, own), stored) in both.into_iter().zip(stored) {
                stored.unwrap();
                assert!(Store::shared(at.join(AREA).join("objects")).unwrap().holds(&object(own)), "{}", at.display());
            }
        }
    }

    /// The same while a run from before still uses the project's store: the copy's opens beside it, and who opens the renamed folder's is told
    /// what it waits for.
    #[test]
    fn a_store_in_use_from_before_is_waited_for_and_named() {
        let dir = tempfile::tempdir().unwrap();
        let film = platform::durable::canonical(dir.path()).unwrap().join("film");
        let renamed = film.with_file_name("renamed");
        fs::create_dir(&film).unwrap();
        let opens = |id: &str, at: &std::path::Path, token: &str| {
            let storage = LocalPrivateStorage { project_id: id.to_owned(), generation: 1, view_root: at.to_owned(), ordinary: true };
            let marker = LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: token.repeat(64) };
            fs::write(at.join(LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
            register(&storage, &marker.token, "actor").unwrap();
            storage
        };
        let (id, new) = (crate::uuid::simple().to_string(), crate::uuid::simple().to_string());
        let used = store(&opens(&id, &film, "1")).unwrap();
        if let Err(why) = fs::rename(&film, &renamed) {
            assert!(cfg!(windows), "{why}: only Windows keeps a folder with open files where it is");
            return;
        }
        copied(&renamed, &film);
        store(&opens(&id, &film, "1")).unwrap().put_bytes(b"in the copy").unwrap();
        let other = opens(&new, &renamed, "2");
        let waits = store(&other).unwrap_err();
        assert!(crate::project_objects::held_open(&waits) && waits.to_string().contains("still in use"), "{waits}");
        drop(used);
        store(&other).unwrap();
    }

    pub(crate) fn copied(from: &std::path::Path, to: &std::path::Path) {
        fs::create_dir(to).unwrap();
        for entry in fs::read_dir(from).unwrap().map(Result::unwrap) {
            let to = to.join(entry.file_name());
            match entry.file_type().unwrap().is_dir() {
                true => copied(&entry.path(), &to),
                false => drop(fs::copy(entry.path(), to).unwrap()),
            }
        }
    }

    /// A project's folder goes right after it was found there: nothing a run makes in it brings it back.
    #[test]
    fn a_folder_gone_since_it_was_looked_at_stays_gone() {
        let dir = tempfile::tempdir().unwrap();
        let storage = opened_in(dir.path());
        let (was, now) = (storage.view_root.clone(), dir.path().join("now"));

        let found = resolve(&storage).unwrap();
        fs::rename(&was, &now).unwrap();
        assert_eq!(area(&found).unwrap_err().kind(), io::ErrorKind::NotFound);
        assert!(!was.exists());

        fs::rename(&now, &was).unwrap();
        let area = root(&storage).unwrap();
        fs::rename(&was, &now).unwrap();
        assert!(Store::shared(area.join("objects")).is_err() && crate::memo::Memo::open(area.join("stage-memo")).is_err());
        assert!(!was.exists());
    }
}
