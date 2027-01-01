//! A local execution's proof of access to the already-unlocked encrypted project.
//! Tokens live only in its encrypted view and outgoing authentication headers.
use api::{
    error::{Error, Kind},
    machine::{LOCAL_PRIVATE_MARKER, LocalPrivateMarker, LocalPrivateStorage},
};
use crate::project::Located;
use project_vault::{KEYBAG_FILE, Keybag};
use std::{
    collections::HashMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
};

static SCOPES: LazyLock<Mutex<HashMap<PathBuf, Scope>>> = LazyLock::new(Mutex::default);
/// Each project proof a local worker proved it protects, by project, proof token and worker (`execution_link`).
static PROVED: LazyLock<Mutex<std::collections::HashSet<(String, String, String)>>> = LazyLock::new(Mutex::default);

tokio::task_local! { static PROJECT: Option<Scope>; }

pub(crate) fn current() -> Option<Scope> {
    PROJECT.try_with(Clone::clone).ok().flatten()
}

pub(crate) fn of_path(path: &Path) -> Result<Option<Scope>, Error> {
    let logical = crate::project::vault::logical(path);
    let Some(root) = logical.ancestors().find(|root| crate::project::vault::encrypted(root) || root.join(LOCAL_PRIVATE_MARKER).is_file() || root.join("project.db").is_file()) else {
        return Ok(None);
    };
    of_output(&crate::project::landing(root))
}

pub(crate) async fn context<T>(scope: Option<Scope>, work: impl std::future::Future<Output = T>) -> T {
    PROJECT.scope(scope, work).await
}

/// What Calcifer keeps in a project beside its files.
pub(crate) const OWN: &str = ".vault-calcifer";

/// A local-code cache belongs to its project even when it is only being described.
/// Revalidate the live view before any cache hit; a locked project never falls back.
pub(crate) fn cache(scope: Option<&Scope>, ordinary: PathBuf, name: &str) -> Result<PathBuf, Error> {
    let Some(scope) = scope else { return Ok(ordinary) };
    in_project(scope, name).map(|place| place.to_path_buf())
}

/// Where the clips, frames and plates are that were cut from the films of `scope`'s project: in the project itself, encrypted or not, so they
/// are encrypted, moved and deleted with it. Nobody else has any.
pub(crate) fn clips(scope: Option<&Scope>) -> Result<Place, Error> {
    in_project(scope.ok_or_else(|| error("Only a project's own films are cut, and this is in none."))?, "clips")
}

fn in_project(scope: &Scope, name: &str) -> Result<Place, Error> {
    let root = &scope.storage.view_root;
    crate::project::vault::require_path(root)?;
    let dir = root.join(OWN).join(name);
    let dir = place(&dir)?;
    platform::durable::set_mode(&dir, 0o700).map_err(|_| error("cannot protect private code staging"))?;
    Ok(dir)
}

/// A folder that is in no project, or where its project is now: as long as this is held, the project's storage doesn't change.
#[must_use]
pub(crate) struct Place { dir: PathBuf, _read: Option<crate::project::vault::Read> }

impl std::ops::Deref for Place {
    type Target = Path;
    fn deref(&self) -> &Path { &self.dir }
}
impl AsRef<Path> for Place {
    fn as_ref(&self) -> &Path { &self.dir }
}

/// `dir`, made if it isn't there. Whoever writes a project's files asks here as it writes them, and holds the answer until they're written:
/// the folder it knew may be from before the project was encrypted, and then nothing is written there any more.
pub(crate) fn place(dir: &Path) -> Result<Place, Error> {
    use crate::project::vault;
    // The nearest project, one whose storage is changing too: one may lie in another's folder.
    let project = || dir.ancestors().find(|at| vault::keeps_index(at));
    let read = project().map(|at| vault::read_for_writer(&vault::logical(at))).transpose()?.flatten();
    if project().is_some_and(vault::encrypted) { return Err(moved_away("This project's storage has changed. Try again.")); }
    fs::create_dir_all(dir).map_err(|why| Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't make {}: {why}.", dir.display())))?;
    Ok(Place { dir: dir.to_owned(), _read: read })
}

/// Calcifer's log says `what` happened to a project, never which one. `detail`, which may name something of it, goes to its own log.
pub(crate) fn warn_of(storage: &Path, what: &str, detail: impl FnOnce() -> String) {
    tracing::warn!("a project: {what}");
    diagnose(storage, || format!("{what}: {}", detail()));
}

/// Tests only (`calcifer.diagnostics`): `line`, timed, at the end of its project's own log, `.vault-calcifer/diagnostics/walk.log` under
/// `storage`, its folder's `dir` (a plain project's folder, an encrypted one's readable view). Never Calcifer's log, where a locked
/// project leaves nothing of itself.
pub(crate) fn diagnose(storage: &Path, line: impl FnOnce() -> String) {
    use std::io::Write as _;
    if !crate::health::diagnostics() { return; }
    if let Some(mut log) = own_log(storage) {
        let _ = log.write_all(format!("{:.3} {}\n", jiff::Timestamp::now(), line()).as_bytes());
    }
}

/// The own log of the project at `storage`. A locked view has none, nor has an encrypted project's own folder, or one that's gone.
pub(crate) fn own_log(storage: &Path) -> Option<fs::File> {
    use crate::project::{Folder, vault};
    if vault::require_path(storage).is_err() || vault::encrypted(storage) || !Folder::is_project(storage) { return None; }
    let mut dir = storage.to_owned();
    for part in [".vault-calcifer", "diagnostics"] {
        dir.push(part);
        let _ = fs::create_dir(&dir);
    }
    fs::OpenOptions::new().create(true).append(true).open(dir.join("walk.log")).ok()
}

#[derive(Clone)]
pub(crate) struct Scope {
    pub storage: LocalPrivateStorage,
    token: String,
}

impl std::fmt::Debug for Scope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scope").field("project_id", &self.storage.project_id).finish_non_exhaustive()
    }
}

impl Scope {
    pub(crate) fn descriptor_header(&self) -> String {
        use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
        URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&self.storage).expect("private descriptor serializes"))
    }
    pub(crate) fn token(&self) -> &str {
        &self.token
    }
}

fn error(detail: &'static str) -> Error {
    Error::new(Kind::Conflict, "private_storage_unavailable", detail)
}

/// Its folder isn't where it's open, or wasn't for a moment: no run fails for that.
pub(crate) const MOVED_AWAY: &str = "project_moved";
pub(crate) fn moved_away(detail: &'static str) -> Error { Error::new(Kind::Conflict, MOVED_AWAY, detail) }
/// A look at a project's folder failed with `why`: the folder can go between two looks.
fn unread(why: impl Into<std::io::Error>, detail: &'static str) -> Error {
    match why.into().kind() {
        std::io::ErrorKind::NotFound => moved_away(detail),
        _ => error(detail),
    }
}

/// Native project identity is checked before creating or reusing its owner proof. Preparation,
/// source planning and uploads use this same scope, before any placement is accepted.
pub(crate) fn scope_for_project(project: &Located) -> Result<Scope, Error> {
    let project_id = &*project.id;
    let logical = crate::project::vault::logical(&project.root);
    let scope = if crate::project::vault::encrypted(&logical) {
        // "Unlock it" only to a locked project: one closing or converting its storage has a moment to wait (cl-1064).
        of_output(&crate::project::landing(&logical))?.ok_or_else(|| match crate::project::vault::is_locked(&logical) {
            true => error("This encrypted project's files aren't available. Unlock it, then try again."),
            false => error("This encrypted project's storage is changing (it's locking or converting). Try again when that finishes."),
        })?
    } else {
        let view = platform::durable::canonical(&project.root).map_err(|_| moved_away("This project's files aren't available right now. Try again in a moment."))?;
        // Looked for before the folder is known to be the project's, and written after: a copy on its way there takes nothing of it.
        let kept = retained_marker(&view, project_id);
        if !project.is_in(&view) {
            return Err(moved_away("The project changed while the run was being sent. Try again."));
        }
        match kept? {
            Some(marker) => granted(marker, view)?,
            None => descriptor_for_mounted(&view, project_id, 1)?,
        }
    };
    if scope.storage.project_id != project_id { return Err(error("This run's files belong to another project.")); }
    Ok(scope)
}

/// Called with the admitted project's identity/root and a [`crate::placement::Placed`] proof token
/// after its bounded DB operation has ended.
pub(crate) async fn execution_link(
    project: &Located,
    placed: &crate::placement::Placed,
    base: &crate::link::Link,
) -> Result<crate::link::Link, Error> {
    execution_link_inner(project, placed.machine(), base).await
}

/// For reading outputs of a run already dispatched (for example, work that started on a peer before
/// the project was encrypted): never used for placing or dispatching new work.
pub(crate) async fn existing_run_link(
    project: &Located,
    machine: &str,
    base: &crate::link::Link,
) -> Result<crate::link::Link, Error> {
    if project.id.is_empty() || !project.root.is_absolute() {
        return Err(error("This project isn't open right now. Open it, then try again."));
    }
    execution_link_inner(project, machine, base).await
}

async fn execution_link_inner(
    project: &Located,
    machine: &str,
    base: &crate::link::Link,
) -> Result<crate::link::Link, Error> {
    let scope = scope_for_project(project)?;
    // Never send this computer's mounted path or proof token to a remote worker.
    // Canonical inputs, history and downloaded results remain in this project.
    // Encrypted projects execute inside their isolated `Cozy-Project-Scope` remote vault derived
    // from the unlocked `ProjectSecret` in RAM (never falling back to a scratch scope).
    if machine != "local" {
        let logical = crate::project::vault::logical(&project.root);
        if crate::project::vault::encrypted(&logical) {
            let worker_scope = crate::project::vault::worker_scope_for_project(&logical)
                .ok_or_else(crate::project::vault::reauth_required_for_remote)?;
            return Ok(base.with_project_scope(Some(worker_scope)));
        }
        return Ok(base.with_store(project.store.clone().unwrap_or_else(|| Err("the project isn't open on this computer".into()))));
    }
    // Proved once for this worker and this proof, not before each call: every protected request is checked there anyway, and an export
    // that waited on two more round trips landed after its take was listed.
    let proved = (project.id.clone(), scope.token.clone(), base.worker());
    let selected = base.with_private(scope);
    if PROVED.lock().unwrap().contains(&proved) { return Ok(selected); }
    selected.probe_private().await.map_err(|failure| match failure {
        crate::link::LinkError::Refused { code, message, remedy, next } => Error::new(Kind::Conflict, code, message)
            .with_remedy(remedy)
            .with_next(next),
        crate::link::LinkError::NotFound => Error::new(Kind::Conflict, "project_worker_upgrade_required",
            "This machine is too old to run a project's work. Update it, then try again.").next("cozy doctor"),
        crate::link::LinkError::Held(message) => Error::new(Kind::Unavailable, "file_held", message),
        _ => Error::new(Kind::Unavailable, "project_worker_unavailable",
            "This computer's machine couldn't confirm it can keep the project's files private, so Cozy didn't send them.").next("cozy doctor"),
    })?;
    PROVED.lock().unwrap().insert(proved);
    Ok(selected)
}

/// Root calls this after a successful mount/unlock and after rekey cutover. Replacing
/// an old owned marker renews its proof without exposing the filesystem encryption key.
pub(crate) fn descriptor_for_mounted(
    view: &Path,
    project_id: &str,
    generation: u64,
) -> Result<Scope, Error> {
    let view = platform::durable::canonical(view)
        .map_err(|why| unread(why, "the private project view is unavailable"))?;
    let storage = LocalPrivateStorage {
        project_id: project_id.to_owned(),
        generation,
        ordinary: crate::project::vault::ordinary_storage(&view),
        view_root: view.clone(),
    };
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|_| error("operating-system randomness is unavailable"))?;
    let marker = LocalPrivateMarker {
        format_version: 1,
        storage: storage.clone(),
        token: hex::encode(bytes),
    };
    let path = view.join(LOCAL_PRIVATE_MARKER);
    // A copy that was just given an id of its own holds its original's marker.
    let copy = || storage.ordinary && crate::project::vault::plain_project_id(&view).as_deref() == Some(project_id);
    if path.exists() && !copy() {
        let old = read_marker(&view)?;
        if old.storage.project_id != project_id {
            return Err(error(
                "the reserved private execution marker belongs to another project",
            ));
        }
    }
    let encoded = serde_json::to_vec(&marker)
        .map_err(|_| error("cannot encode the private execution marker"))?;
    platform::durable::replace(&path, &encoded, 0o600)
        .map_err(|why| unread(why, "cannot retain the private execution marker"))?;
    let scope = Scope {
        storage,
        token: marker.token,
    };
    SCOPES
        .lock()
        .unwrap()
        .insert(crate::project::vault::logical(&view), scope.clone());
    Ok(scope)
}

/// A copy in `from`, where the plain project in `to` was open here, loses the marker it came with: by that this computer's machine would
/// take the project to be there still. Opened, the copy gets its own.
pub(crate) fn left_copy(from: &Path, to: &Path) {
    let token = |view: &Path| read_marker(view).ok().map(|marker| marker.token);
    if token(to).is_some_and(|own| token(from) == Some(own)) && let Err(error) = fs::remove_file(from.join(LOCAL_PRIVATE_MARKER)) {
        tracing::warn!("a project: a copy keeps the execution marker it came with: {error}");
    }
}

/// A plain project's folder is at `to` now: its marker says so, its token and namespace kept.
pub(crate) fn moved(from: &Path, to: &Path) -> Result<(), Error> {
    SCOPES.lock().unwrap().remove(from);
    if !to.join(LOCAL_PRIVATE_MARKER).exists() { return Ok(()); }
    let mut marker = read_marker(to)?;
    marker.storage.view_root = platform::durable::canonical(to).map_err(|why| unread(why, "the renamed project is unavailable"))?;
    let encoded = serde_json::to_vec(&marker).map_err(|_| error("cannot encode the private execution marker"))?;
    platform::durable::replace(&to.join(LOCAL_PRIVATE_MARKER), &encoded, 0o600).map_err(|why| unread(why, "cannot retain the private execution marker"))
}

fn read_marker(view: &Path) -> Result<LocalPrivateMarker, Error> {
    let path = view.join(LOCAL_PRIVATE_MARKER);
    if fs::symlink_metadata(&path)
        .map_err(|why| unread(why, "the private execution marker is unavailable"))?
        .file_type()
        .is_symlink()
    {
        return Err(error(
            "the private execution marker is not a regular owned file",
        ));
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(|why| unread(why, "the private execution marker is unavailable"))?
        .take(8193)
        .read_to_end(&mut bytes)
        .map_err(|_| error("the private execution marker is unreadable"))?;
    if bytes.len() > 8192 {
        return Err(error("the private execution marker is invalid"));
    }
    serde_json::from_slice(&bytes).map_err(|_| error("the private execution marker is invalid"))
}

/// An unencrypted project that has had a run keeps its execution namespace, wherever its folder is: moved, or a copy opened on
/// another computer, it takes the place it's in now. The caller first obtains `project_id` from its canonical document, never from
/// the marker itself, and refuses a project still working in its old place.
pub(crate) fn retained_scope(root: &Path, project_id: &str) -> Result<Option<Scope>, Error> {
    let Some(marker) = retained_marker(root, project_id)? else { return Ok(None) };
    let view = platform::durable::canonical(root).map_err(|why| unread(why, "the retained project is unavailable"))?;
    granted(marker, view).map(Some)
}

/// `project_id`'s own marker in `root`, only read.
fn retained_marker(root: &Path, project_id: &str) -> Result<Option<LocalPrivateMarker>, Error> {
    if !root.join(LOCAL_PRIVATE_MARKER).exists() { return Ok(None); }
    let marker = read_marker(root)?;
    if marker.storage.project_id != project_id { return Ok(None); }
    validate_retained(&marker, project_id)?;
    Ok(Some(marker))
}

/// What `marker`, read in `view`, grants there: it says that place from now on.
fn granted(mut marker: LocalPrivateMarker, view: PathBuf) -> Result<Scope, Error> {
    if marker.storage.view_root != view {
        moved(&marker.storage.view_root, &view)?;
        marker.storage.view_root.clone_from(&view);
    }
    let scope = Scope { storage: marker.storage, token: marker.token };
    SCOPES.lock().unwrap().insert(view, scope.clone());
    Ok(scope)
}

fn validate_retained(marker: &LocalPrivateMarker, project_id: &str) -> Result<(), Error> {
    if project_id.is_empty() || project_id.len() > 256 || project_id.chars().any(char::is_control)
        || marker.format_version != 1 || marker.storage.project_id != project_id || !marker.storage.view_root.is_absolute()
        || marker.storage.generation == 0 || marker.token.len() != 64
        || !marker.token.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(error("the retained execution marker does not match this project"));
    }
    Ok(())
}

/// Classification only: a copied framework marker may identify retained files
/// and disposable caches without granting its original execution namespace.
pub(crate) fn retained_copy_storage(root: &Path) -> Result<Option<LocalPrivateStorage>, Error> {
    match fs::symlink_metadata(root.join(LOCAL_PRIVATE_MARKER)) {
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(error("the retained execution marker is unavailable")),
        Ok(_) => {},
    }
    let marker = read_marker(root)?;
    validate_retained(&marker, &marker.storage.project_id)?;
    Ok(Some(marker.storage))
}

/// Journal reads use an existing native-ID-validated root binding; they do not
/// reload the entire Automerge document for each private journal column.
pub(crate) fn retained_view(root: &Path, project_id: &str) -> Result<PathBuf, Error> {
    let marker = read_marker(root)?;
    validate_retained(&marker, project_id)?;
    let view = platform::durable::canonical(root).map_err(|why| unread(why, "the retained project is unavailable"))?;
    if marker.storage.view_root != view { return Err(error("the retained execution marker names another project location")); }
    Ok(view)
}

pub(crate) fn of_output(out_dir: &Path) -> Result<Option<Scope>, Error> {
    let Some(project) = crate::project::of_landing(out_dir) else {
        return Ok(None);
    };
    let logical = crate::project::vault::logical(project);
    if !crate::project::vault::encrypted(&logical) {
        let id = crate::project::vault::plain_project_id(&logical).ok_or_else(|| moved_away("This project isn't open right now. Open it, then try again."))?;
        return scope_for_project(&Located::named(&id, &logical)).map(Some);
    }
    let view = crate::project::vault::resolve_path(&logical)?;
    let info = Keybag::load(&logical.join(KEYBAG_FILE))
        .map_err(|_| error("the private project keybag is unavailable"))?
        .info();
    let marker = match read_marker(&view) {
        Ok(marker) => marker,
        Err(_) if !view.join(LOCAL_PRIVATE_MARKER).exists() => {
            return descriptor_for_mounted(&view, &info.project_id, info.generation).map(Some);
        }
        Err(failure) => return Err(failure),
    };
    if marker.format_version != 1
        || marker.storage.project_id != info.project_id
        || marker.storage.generation != info.generation
        || marker.storage.view_root != view
        || marker.token.len() != 64
        || !marker.token.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(error(
            "the private execution marker does not match this mounted project",
        ));
    }
    let scope = Scope {
        storage: marker.storage,
        token: marker.token,
    };
    SCOPES.lock().unwrap().insert(logical, scope.clone());
    Ok(Some(scope))
}

/// Ordinary staging is unchanged. Private input copies/parts never reach the global CAS.
pub(crate) fn input_root(out_dir: &Path, ordinary: &Path) -> Result<PathBuf, Error> {
    let Some(scope) = of_output(out_dir)? else {
        return Ok(ordinary.to_owned());
    };
    let path = scope.storage.view_root.join(crate::runs::files::STAGED);
    drop(place(&path)?);
    platform::durable::set_mode(&path, 0o700)
        .map_err(|_| error("cannot protect private input staging"))?;
    Ok(path)
}

/// Root calls this before unmount, without holding the vault-session mutex; the server
/// finishes any custody it still owes this project, refuses live work and reaps only this
/// namespace's idle executors before releasing private store handles. A project with worker
/// storage starts the local worker for this seal alone when none runs.
pub(crate) async fn close_private_project(
    api: &Arc<crate::api::Api>,
    root: &Path,
) -> Result<Sealed, Error> {
    let view = crate::project::vault::resolve_path(root)?;
    if !view.join(".vault-machine").exists() { let mut scopes = SCOPES.lock().unwrap(); scopes.remove(root); scopes.remove(&view); return Ok(Sealed::Closed); }
    if unused_copy(root, &view) { return Ok(Sealed::Closed); }
    if !api.machines.local.running() {
        api.machines.local_up().await.map_err(|why| Error::new(Kind::Unavailable, "project_seal_pending",
            format!("This computer's machine couldn't start, so Cozy couldn't secure the project's work: {}", why.message)).next("cozy doctor"))?;
    }
    let scope = match SCOPES.lock().unwrap().get(root).cloned() {
        Some(scope) => scope,
        None => {
            let marker = read_marker(&view)?;
            let logical = crate::project::vault::logical(root);
            let id = if crate::project::vault::encrypted(&logical) {
                let info = Keybag::load(&logical.join(KEYBAG_FILE)).map_err(|_| error("This project isn't open right now. Open it, then try again."))?.info();
                if marker.storage.generation != info.generation { return Err(error("The project's encryption changed while Cozy was locking it. Try again.")); }
                info.project_id
            } else { crate::project::vault::plain_project_id(&view).ok_or_else(|| error("This project isn't open right now. Open it, then try again."))? };
            validate_retained(&marker, &id)?;
            if marker.storage.view_root != view { return Err(error("The project moved while Cozy was locking it. Try again.")); }
            Scope { storage: marker.storage, token: marker.token }
        }
    };
    // No link to it, and it doesn't answer (cl-1064): a machine stopped long enough loses its link, and still never holds the lock.
    let link = match api.calcifer.link("local") {
        Ok(Some(link)) => link,
        _ if !api.machines.answers("local").await => {
            let mut scopes = SCOPES.lock().unwrap();
            scopes.remove(root);
            scopes.remove(&scope.storage.view_root);
            return Ok(Sealed::Owed(scope.storage.view_root.clone()));
        }
        Ok(None) => return Err(error("This computer's machine isn't ready to lock the project yet. Try again in a moment.")),
        Err(_) => return Err(error("This computer's machine isn't running, so Cozy can't lock the project yet. Try again in a moment.")),
    };
    // Asked while it answers (cl-1064): a machine that stops answering never holds the lock; its clean-up is owed instead.
    let sealed = match api.machines.while_answering("local", link.with_private(scope.clone()).close_private()).await {
        Some(closed) => {
            closed.map_err(|failure| match failure {
                crate::link::LinkError::Refused { code, message, remedy, next } => Error::new(Kind::Conflict, code, message).with_remedy(remedy).with_next(next),
                _ => error("This computer's machine couldn't confirm the project's work has stopped, so the project isn't locked yet. Try again in a moment."),
            })?;
            descriptor_for_mounted(&scope.storage.view_root, &scope.storage.project_id, scope.storage.generation)?;
            Sealed::Closed
        }
        None => Sealed::Owed(scope.storage.view_root.clone()),
    };
    let mut scopes = SCOPES.lock().unwrap();
    scopes.remove(root);
    scopes.remove(&scope.storage.view_root);
    Ok(sealed)
}

/// An unencrypted copy that has had no run of its own: the marker in it is its original's, and the machine has nothing of the copy.
fn unused_copy(root: &Path, view: &Path) -> bool {
    crate::project::vault::plain_project_id(&crate::project::vault::logical(root))
        .is_some_and(|id| read_marker(view).is_ok_and(|marker| marker.storage.project_id != id))
}

/// How a project's private storage closed on `local`.
pub(crate) enum Sealed {
    /// The machine sealed it: nothing of the project's is open there.
    Closed,
    /// It didn't answer (cl-1064): what it ran in the view at this path is owed its clean-up, once it answers.
    Owed(PathBuf),
}

/// The lock goes on without `local` (cl-1064): the project's private scope is let go here, and what the machine ran in its view is
/// owed.
pub(crate) fn let_go(root: &Path) -> Sealed {
    let view = view_root(root);
    let mut scopes = SCOPES.lock().unwrap();
    scopes.remove(root);
    if let Ok(resolved) = crate::project::vault::resolve_path(root) { scopes.remove(&resolved); }
    match view {
        Some(view) => { scopes.remove(&view); Sealed::Owed(view) }
        None => Sealed::Closed,
    }
}

/// The vault view `root`'s private execution storage is mounted at, as the machine journals it, while it's open.
pub(crate) fn view_root(root: &Path) -> Option<PathBuf> {
    if let Some(scope) = SCOPES.lock().unwrap().get(root) {
        return Some(scope.storage.view_root.clone());
    }
    let view = crate::project::vault::resolve_path(root).ok()?;
    view.join(".vault-machine").exists().then(|| read_marker(&view).ok().map(|marker| marker.storage.view_root)).flatten()
}
