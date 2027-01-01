//! Optional local encrypted project sessions. A registered path never becomes a plaintext fallback mount.
use std::{collections::{BTreeMap, BTreeSet, HashMap}, fs, io::Read as _, marker::PhantomData, path::{Path as FsPath, PathBuf}, sync::{Arc, Condvar, LazyLock, Mutex, PoisonError, Weak, atomic::{AtomicBool, AtomicU64, Ordering}}, time::{Duration, Instant, SystemTime}};
use axum::{body::Bytes, extract::{Path, State, rejection::BytesRejection}, http::{HeaderValue, header}, response::{IntoResponse, Response}};
use api::{calcifer::project::{VaultAsk, VaultChanged, VaultStatus}, error::{Error, Kind}};
use project_mount::{AdoptedMount, MountOptions, Mounted, Provider, SessionControl, Zeroizing};
use project_vault::{Credential, Hold, Keybag, ProjectSecret, SecretString, SessionPolicy, SessionTimer, KEYBAG_FILE};
use sha2::{Digest as _, Sha256};
use crate::api::{Api, Refusal, parse};
use crate::store::RunJournal;
use super::vault_operation::{self, Progress};

#[cfg(test)]
#[path = "vault_decrypt_tests.rs"]
mod decrypt_tests;

#[cfg(test)]
#[path = "vault_locking_tests.rs"]
pub(crate) mod locking_tests;

#[cfg(test)]
#[path = "vault_start_tests.rs"]
pub(crate) mod start_tests;

#[cfg(test)]
#[path = "vault_index_tests.rs"]
mod index_tests;

/// An encrypted project's files as they are on the disk, in its folder.
pub(super) const BACKING: &str = "project.vault.data";
const RUNTIME_DIR: &str = ".vault-runtime";
const RUNTIME_MARKER: &[u8] = b"cozy-project-mount-runtime/1\n";
const TRANSITION_RECEIPT: &str = ".vault-transition.json";
const TRANSITION_VERIFY: &str = ".vault-transition.verify.json";
/// Where the project's [`KeptCopy`]s are, in its folder.
const KEPT_COPIES: &str = ".vault-kept.json";
const DEFAULT_IDLE: u64 = api::calcifer::project::DEFAULT_VAULT_IDLE_SECONDS;
type Held = Arc<Mutex<Session>>;

/// `session`, locked, also after a panic that held it: such a project is still locked at its limit, or when it's told to be.
fn entered(session: &Mutex<Session>) -> std::sync::MutexGuard<'_, Session> { session.lock().unwrap_or_else(PoisonError::into_inner) }

/// Identity of one physical mount, backed by its 128-bit `mount_nonce`. It survives
/// reauthorization and Calcifer restarts (adoption of the same live mount), while a new unlock
/// mints a fresh nonce so caches can never alias an older mount at the same OS path.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MountIdentity(Arc<str>);
impl MountIdentity {
    fn from_nonce(nonce: &str) -> Self { Self(Arc::from(nonce)) }
    fn fresh() -> Self { Self(Arc::from(fresh())) }
    fn nonce(&self) -> &str { &self.0 }
}

/// Whether this Calcifer runs under a user service manager (`systemd --user`) and should place
/// detached vault supervisors into transient user scopes so unit restarts never kill them.
static SYSTEMD_SCOPE: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_systemd_scope(enabled: bool) {
    SYSTEMD_SCOPE.store(enabled, Ordering::Relaxed);
}

/// Set once Calcifer begins shutting down so the background vault clock and any in-flight
/// `lock_lapsed` task yield cleanly instead of racing with `detach_all()`.
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

pub(crate) fn begin_shutdown() {
    SHUTTING_DOWN.store(true, Ordering::Release);
    wake_clock();
}
static SESSIONS: LazyLock<Mutex<BTreeMap<PathBuf, Held>>> = LazyLock::new(Mutex::default);
static ROOTS: LazyLock<Mutex<BTreeMap<PathBuf, PathBuf>>> = LazyLock::new(Mutex::default);
/// Each open project's runtime folder, by the path the project was unlocked at, and the folder [`outside`]: only the first moves with the
/// project's ([`in_place`]).
static RUNTIMES: LazyLock<Mutex<BTreeMap<PathBuf, (PathBuf, Option<PathBuf>)>>> = LazyLock::new(Mutex::default);
/// Each project's vault operation, one at a time: weakly held so deleted or renamed projects never leak memory.
static OPERATIONS: LazyLock<Mutex<HashMap<PathBuf, Weak<OperationLock>>>> = LazyLock::new(Mutex::default);
static CONVERTING: LazyLock<Mutex<BTreeSet<PathBuf>>> = LazyLock::new(Mutex::default);
/// Each folder an operation holds, and the path it holds it by ([`guarded`]).
static OPERATED: LazyLock<Mutex<HashMap<platform::durable::FileId, PathBuf>>> = LazyLock::new(Mutex::default);
/// What wakes each `Api`'s vault clock (`start`) before its next deadline: a session began or is closing, its mount ended, work on its
/// project began or ended (`stir`), an operation's reply is ready. A wall-clock alarm, which a suspend or a clock change doesn't put off.
static CLOCKS: Mutex<Vec<Weak<platform::alarm::Alarm>>> = Mutex::new(Vec::new());
/// The thread of a vault clock.
pub(crate) const CLOCK: &str = "vault-clock";
/// How soon the clock looks at a vault again while what holds it or puts off its lock says nothing when it ends: a cut or a file
/// move, a reader, an operation, a close a busy view or an unsaved page puts off.
const AGAIN: Duration = Duration::from_secs(1);
/// A session closed: a shutdown waiting on the views to close tries again.
pub(crate) static CLOSED: tokio::sync::Notify = tokio::sync::Notify::const_new();

/// Told on each stir: what waits on a project's holders off the clock's thread (a transition awaiting its walk, move, cut or tools,
/// the deadline lock awaiting its runs) looks again then, never on a timer.
static STIRS: LazyLock<tokio::sync::watch::Sender<u64>> = LazyLock::new(|| tokio::sync::watch::channel(0).0);

pub(crate) fn stir() {
    nudge();
    wake_clock();
}

/// The vault clock looks again; nothing waiting on a project's holders is told (a transition's or an operation's own end).
pub(super) fn wake_clock() {
    CLOCKS.lock().unwrap_or_else(PoisonError::into_inner).retain(|clock| clock.upgrade().map(|clock| clock.wake()).is_some());
}

/// What waits on a project's holders looks again (`STIRS`); the clock isn't woken.
pub(super) fn nudge() {
    STIRS.send_modify(|told| *told = told.wrapping_add(1));
}

/// Work on the project at `root` ended (a request answered, a tool's process gone, a move or a cut done): a transition waiting for it
/// looks again, and its vault's clocks go on.
pub(crate) fn work_ended(root: &FsPath) {
    nudge();
    if SESSIONS.lock().expect("vault sessions").contains_key(root) { stir(); }
}

/// Until `done`, looked at again on each stir, or until `until`: whether it's done.
pub(super) fn stirred_until(until: Instant, mut done: impl FnMut() -> bool) -> bool {
    let mut stirs = STIRS.subscribe();
    loop {
        stirs.borrow_and_update();
        if done() { return true; }
        if off_the_workers(|| block_on(Some(until), stirs.changed())).is_none() { return done(); }
    }
}

/// `wait` on this thread, parked between its wakes, with no runtime of its own: from a blocking thread, the vault clock's, or inside a
/// `block_on` that blocks on something else. None once `until` passes.
fn block_on<F: std::future::Future>(until: Option<Instant>, wait: F) -> Option<F::Output> {
    struct Unpark(std::thread::Thread);
    impl std::task::Wake for Unpark {
        fn wake(self: Arc<Self>) { self.0.unpark(); }
    }
    let waker = std::task::Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut context = std::task::Context::from_waker(&waker);
    let mut wait = std::pin::pin!(wait);
    loop {
        if let std::task::Poll::Ready(done) = wait.as_mut().poll(&mut context) { return Some(done); }
        match until {
            Some(at) => match at.checked_duration_since(Instant::now()) {
                Some(left) if !left.is_zero() => std::thread::park_timeout(left),
                _ => return None,
            },
            None => std::thread::park(),
        }
    }
}

/// `f`, which may wait, with this runtime worker's other tasks handed on first.
fn off_the_workers<T>(f: impl FnOnce() -> T) -> T {
    crate::store::blocking(f)
}

trait MountHandle: Send {
    fn view(&self) -> &FsPath;
    fn is_mounted(&self) -> project_mount::Result<bool>;
    fn reconcile(&mut self) -> project_mount::Result<()>;
    fn try_unmount(&mut self) -> project_mount::Result<()>;
    fn end(&mut self) -> project_mount::Result<()>;
    fn detach(self: Box<Self>) -> Box<dyn MountHandle>;
    fn touch(
        &self,
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
        held: u8,
    ) -> project_mount::Result<()>;
    fn reauth(
        &self,
        idle_timeout_s: u64,
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
    ) -> project_mount::Result<()>;
}

struct LiveMount(Mounted);

impl MountHandle for LiveMount {
    fn view(&self) -> &FsPath {
        self.0.view()
    }

    fn is_mounted(&self) -> project_mount::Result<bool> {
        self.0.is_mounted()
    }

    fn reconcile(&mut self) -> project_mount::Result<()> {
        self.0.reconcile()
    }

    fn try_unmount(&mut self) -> project_mount::Result<()> {
        self.0.try_unmount()
    }

    fn end(&mut self) -> project_mount::Result<()> {
        self.0.end()
    }

    fn detach(self: Box<Self>) -> Box<dyn MountHandle> {
        let view = self.0.view().to_path_buf();
        self.0.detach();
        Box::new(DetachedMount(view))
    }

    fn touch(
        &self,
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
        held: u8,
    ) -> project_mount::Result<()> {
        self.0.touch(idle_deadline_ms, hard_deadline_ms, held)
    }

    fn reauth(
        &self,
        idle_timeout_s: u64,
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
    ) -> project_mount::Result<()> {
        self.0.reauth(idle_timeout_s, idle_deadline_ms, hard_deadline_ms)
    }
}

struct DetachedMount(PathBuf);

impl MountHandle for DetachedMount {
    fn view(&self) -> &FsPath {
        &self.0
    }

    fn is_mounted(&self) -> project_mount::Result<bool> {
        Ok(false)
    }

    fn reconcile(&mut self) -> project_mount::Result<()> {
        Ok(())
    }

    fn try_unmount(&mut self) -> project_mount::Result<()> {
        Err(project_mount::Error::Invalid(
            "cannot unmount a detached vault handle",
        ))
    }

    fn end(&mut self) -> project_mount::Result<()> {
        Err(project_mount::Error::Invalid(
            "cannot end a detached vault handle",
        ))
    }

    fn detach(self: Box<Self>) -> Box<dyn MountHandle> {
        self
    }

    fn touch(
        &self,
        _idle_deadline_ms: Option<i64>,
        _hard_deadline_ms: Option<i64>,
        _held: u8,
    ) -> project_mount::Result<()> {
        Ok(())
    }

    fn reauth(
        &self,
        _idle_timeout_s: u64,
        _idle_deadline_ms: Option<i64>,
        _hard_deadline_ms: Option<i64>,
    ) -> project_mount::Result<()> {
        Ok(())
    }
}

/// On-disk record of a live detached vault mount (`<home>/calcifer/vault-mounts/<mount_nonce>.json`).
/// Deliberately contains ZERO plaintext key material, passphrases, or recovery secrets.
const MOUNT_RECORD_VERSION: u32 = 1;

mod zeroizing_string {
    use project_mount::Zeroizing;
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(val: &Zeroizing<String>, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(val.as_str())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Zeroizing<String>, D::Error> {
        String::deserialize(d).map(Zeroizing::new)
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct MountRecord {
    version: u32,
    mount_nonce: String,
    project_id: String,
    key_id: String,
    generation: u64,
    root: PathBuf,
    view: PathBuf,
    runtime: PathBuf,
    socket_path: PathBuf,
    #[serde(with = "zeroizing_string")]
    ctl_token: Zeroizing<String>,
    supervisor_birth: platform::process::Birth,
    idle_timeout_s: u64,
    max_duration_s: u64,
    began_ms: i64,
    active_ms: i64,
    idle_deadline_ms: Option<i64>,
    hard_deadline_ms: Option<i64>,
}

struct Session {
    identity: MountIdentity,
    mount: Box<dyn MountHandle>,
    /// Unlocked plaintext project secret, held in memory only (never persisted to disk).
    /// `None` after Calcifer restarts and adopts an already-mounted detached supervisor until
    /// the user reauthenticates in-place via `cozy vault unlock`.
    secret: Option<ProjectSecret>,
    /// One-way `HKDF-SHA256` derived remote worker root (`WorkerProjectRoot`), re-hydrated from
    /// `<view>/.vault-calcifer/remote-scope.json` (`0o600`) when adopting an already-mounted vault
    /// across Calcifer restarts so remote GPU renders, live previews, and remote lock revocation
    /// continue working while `ProjectSecret` stays strictly RAM-only.
    worker_scope: Option<ProjectWorkerScope>,
    /// One-way `HKDF-SHA256` derived zero-knowledge sync subkeys (`SyncKeys`), re-hydrated from
    /// `<view>/.vault-calcifer/remote-scope.json` (`0o600`) across Calcifer restarts.
    sync_keys: Option<project_vault::sync::SyncKeys>,
    /// Remote workers that actually unlocked/used this project's scope (`worker_tls_pin -> scope_id_W`),
    /// persisted in `<view>/.vault-calcifer/remote-scope.json` so lock targets only those machines
    /// (never leaking scope IDs to unrelated peers) and survives Calcifer restarts.
    unlocked_remote_scopes: BTreeMap<[u8; 32], String>,
    keybag: Keybag,
    idle: u64,
    maximum: u64,
    timer: SessionTimer,
    active_ms: i64,
    began_ms: i64,
    closing: bool,
    /// The runs its lock didn't wait for, by machine: another machine is told as its scope is locked there, and `local` ends them once
    /// the view is gone (`Machines::pay_owed`).
    let_go: BTreeMap<String, Vec<String>>,
    readable: Arc<AtomicBool>,
    runtime: PathBuf,
    record_path: Option<PathBuf>,
    socket_path: Option<PathBuf>,
    ctl_token: Option<Zeroizing<String>>,
    supervisor_birth: Option<platform::process::Birth>,
    last_touch: Option<(Instant, u8, Option<i64>, Option<i64>)>,
    /// Its folder watched while it's unlocked (cl-1124): its keybag leaving, or the folder moving, wakes the clock, which ends it.
    _folder: Option<platform::watch::Watcher>,
}

/// One-way remote worker vault binder derived deterministically from an unlocked encrypted
/// project's in-memory [`ProjectSecret`] (`HKDF-SHA256`, zero ECC).
///
/// Holds only a one-way intermediate root (`WorkerProjectRoot`); per-worker `scope_id_W` and
/// `K_proj_worker_W` are derived lazily in RAM once the target worker's verified TLS SPKI digest
/// is captured. `ProjectSecret` never leaves `project::vault` and is never written to disk; only
/// the one-way derived leaf keys are persisted inside `<view>/.vault-calcifer/remote-scope.json`
/// (`0o600`) of the already-mounted encrypted vault view so Calcifer restarts preserve remote
/// execution, live previews, sync, and remote lock revocation.
#[derive(Clone, Debug)]
pub(crate) struct ProjectWorkerScope {
    root: project_vault::wrap::WorkerProjectRoot,
    /// Logical project root for recording which remote workers actually unlocked/used this scope.
    project_root: Option<PathBuf>,
}

impl ProjectWorkerScope {
    /// Derives the one-way intermediate [`WorkerProjectRoot`] from an unlocked [`ProjectSecret`] in RAM.
    pub(crate) fn derive(secret: &ProjectSecret) -> Option<Self> {
        let root = project_vault::wrap::worker_project_root(secret).ok()?;
        Some(Self { root, project_root: None })
    }

    fn from_root(root: project_vault::wrap::WorkerProjectRoot) -> Self {
        Self { root, project_root: None }
    }

    fn with_project_root(mut self, project_root: PathBuf) -> Self {
        self.project_root = Some(project_root);
        self
    }

    fn root_bytes(&self) -> &[u8; 32] {
        self.root.as_bytes()
    }

    /// Derives `(scope_id_W, K_proj_worker_W)` bound to `worker_spki_id`.
    pub(crate) fn for_worker(
        &self,
        worker_spki_id: &[u8; 32],
    ) -> Option<(String, project_vault::blob::BlobKey)> {
        self.root.derive_scope(worker_spki_id).ok()
    }

    /// Derives the opaque SPKI-bound `scope_id_W` for `worker_spki_id`.
    pub(crate) fn scope_id_for_worker(&self, worker_spki_id: &[u8; 32]) -> Option<String> {
        self.root.scope_id(worker_spki_id).ok()
    }
}

const REMOTE_SCOPE_DIR: &str = ".vault-calcifer";
const REMOTE_SCOPE_FILE: &str = "remote-scope.json";
const REMOTE_SCOPE_VERSION: u32 = 1;
const MAX_REMOTE_SCOPE_BYTES: u64 = 8 * 1024;

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RemoteScopeRecord {
    version: u32,
    project_id: String,
    key_id: String,
    generation: u64,
    #[serde(with = "zeroizing_string")]
    worker_root: Zeroizing<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sync: Option<RemoteSyncKeysRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    unlocked_scopes: Vec<UnlockedRemoteScopeRecord>,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct UnlockedRemoteScopeRecord {
    pin: String,
    scope_id: String,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RemoteSyncKeysRecord {
    #[serde(with = "zeroizing_string")]
    k_doc: Zeroizing<String>,
    #[serde(with = "zeroizing_string")]
    k_blob: Zeroizing<String>,
    #[serde(with = "zeroizing_string")]
    k_id: Zeroizing<String>,
}

fn remote_scope_path(view: &FsPath) -> PathBuf {
    view.join(REMOTE_SCOPE_DIR).join(REMOTE_SCOPE_FILE)
}

fn decode_hex_32(encoded: &str) -> Option<Zeroizing<[u8; 32]>> {
    if encoded.len() != 64 || !encoded.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let decoded = Zeroizing::new(hex::decode(encoded).ok()?);
    if decoded.len() != 32 {
        return None;
    }
    let mut out = Zeroizing::new([0u8; 32]);
    out.copy_from_slice(&decoded);
    Some(out)
}

/// Persists ONLY one-way `HKDF-SHA256` derived leaf keys (`WorkerProjectRoot` and optional
/// `SyncKeys`) inside `<view>/.vault-calcifer/remote-scope.json` (`0o600`).
///
/// Master `ProjectSecret`, passphrases, and recovery secrets are NEVER written to disk.
fn persist_remote_scope(
    view: &FsPath,
    keybag: &Keybag,
    worker_scope: &ProjectWorkerScope,
    sync_keys: Option<&project_vault::sync::SyncKeys>,
) -> Result<(), Error> {
    persist_remote_scope_full(view, keybag, worker_scope, sync_keys, &BTreeMap::new())
}

fn persist_remote_scope_full(
    view: &FsPath,
    keybag: &Keybag,
    worker_scope: &ProjectWorkerScope,
    sync_keys: Option<&project_vault::sync::SyncKeys>,
    unlocked_remote_scopes: &BTreeMap<[u8; 32], String>,
) -> Result<(), Error> {
    let canonical_view = platform::durable::canonical(view).map_err(provider)?;
    let dir = canonical_view.join(REMOTE_SCOPE_DIR);
    match fs::symlink_metadata(&dir) {
        Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
        Ok(_) => {
            return Err(error(
                "vault_remote_scope",
                "the reserved .vault-calcifer directory is not an owned directory",
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            platform::durable::private_dir(&dir).map_err(provider)?;
        }
        Err(e) => return Err(io(e)),
    }
    if !platform::durable::canonical(&dir)
        .map_err(provider)?
        .starts_with(&canonical_view)
    {
        return Err(error(
            "vault_remote_scope",
            "remote scope directory escapes its mounted vault view",
        ));
    }
    let info = keybag.info();
    let sync = sync_keys.map(|keys| {
        let (k_doc, k_blob, k_id) = keys.subkeys();
        RemoteSyncKeysRecord {
            k_doc: Zeroizing::new(hex::encode(k_doc)),
            k_blob: Zeroizing::new(hex::encode(k_blob)),
            k_id: Zeroizing::new(hex::encode(k_id)),
        }
    });
    let unlocked_scopes = unlocked_remote_scopes
        .iter()
        .map(|(pin, scope_id)| UnlockedRemoteScopeRecord {
            pin: hex::encode(pin),
            scope_id: scope_id.clone(),
        })
        .collect();
    let record = RemoteScopeRecord {
        version: REMOTE_SCOPE_VERSION,
        project_id: info.project_id,
        key_id: info.key_id,
        generation: info.generation,
        worker_root: Zeroizing::new(hex::encode(worker_scope.root_bytes())),
        sync,
        unlocked_scopes,
    };
    let path = dir.join(REMOTE_SCOPE_FILE);
    if let Ok(meta) = fs::symlink_metadata(&path)
        && meta.file_type().is_symlink()
    {
        return Err(error(
            "vault_remote_scope",
            "remote scope record cannot be a symlink",
        ));
    }
    let bytes = Zeroizing::new(
        serde_json::to_vec(&record).map_err(|e| error("vault_remote_scope", e))?,
    );
    platform::durable::replace(&path, &bytes, 0o600).map_err(provider)
}

/// Reads and validates `<view>/.vault-calcifer/remote-scope.json` on Calcifer restart adoption.
/// Returns `None` if absent (e.g., an older mount) or invalid (fail-closed; never blocks adoption).
#[cfg_attr(not(test), allow(dead_code))]
fn load_remote_scope(
    view: &FsPath,
    keybag: &Keybag,
) -> Option<(ProjectWorkerScope, Option<project_vault::sync::SyncKeys>)> {
    load_remote_scope_full(view, keybag).map(|(scope, sync, _)| (scope, sync))
}

fn load_remote_scope_full(
    view: &FsPath,
    keybag: &Keybag,
) -> Option<(
    ProjectWorkerScope,
    Option<project_vault::sync::SyncKeys>,
    BTreeMap<[u8; 32], String>,
)> {
    let canonical_view = platform::durable::canonical(view).ok()?;
    let dir = canonical_view.join(REMOTE_SCOPE_DIR);
    let dir_meta = match fs::symlink_metadata(&dir) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            tracing::warn!("vault remote scope directory unreadable: {e}");
            return None;
        }
    };
    if !dir_meta.is_dir() || dir_meta.file_type().is_symlink() {
        tracing::warn!("vault remote scope directory is not a regular directory");
        return None;
    }
    let path = dir.join(REMOTE_SCOPE_FILE);
    let meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            tracing::warn!("vault remote scope file unreadable: {e}");
            return None;
        }
    };
    if !meta.is_file() || meta.file_type().is_symlink() || meta.len() > MAX_REMOTE_SCOPE_BYTES {
        tracing::warn!("vault remote scope file has invalid type or size");
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if meta.uid() != platform::process::effective_uid() || (meta.mode() & 0o077) != 0 {
            tracing::warn!("vault remote scope file is not owner-only (0600); ignoring");
            return None;
        }
    }
    if !platform::durable::canonical(&path)
        .ok()
        .is_some_and(|resolved| resolved.starts_with(&canonical_view))
    {
        tracing::warn!("vault remote scope file escapes its mounted vault view; ignoring");
        return None;
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    let file = match platform::durable::open_nofollow(&path, &opts) {
        Ok(file) => file,
        Err(e) => {
            tracing::warn!("vault remote scope file open failed: {e}");
            return None;
        }
    };
    let mut raw = Zeroizing::new(Vec::new());
    if let Err(e) = file.take(MAX_REMOTE_SCOPE_BYTES + 1).read_to_end(&mut *raw) {
        tracing::warn!("vault remote scope file read failed: {e}");
        return None;
    }
    if raw.len() as u64 > MAX_REMOTE_SCOPE_BYTES {
        tracing::warn!("vault remote scope file exceeded maximum size; ignoring");
        return None;
    }
    let record: RemoteScopeRecord = match serde_json::from_slice(&raw) {
        Ok(record) => record,
        Err(_) => {
            tracing::warn!("vault remote scope file is malformed JSON; ignoring");
            return None;
        }
    };
    drop(raw);
    let info = keybag.info();
    if record.version != REMOTE_SCOPE_VERSION
        || record.project_id != info.project_id
        || record.key_id != info.key_id
        || record.generation != info.generation
        || record.generation == 0
    {
        tracing::warn!("vault remote scope metadata does not match keybag; ignoring");
        return None;
    }
    let root_bytes = decode_hex_32(record.worker_root.as_str())?;
    let worker_scope = ProjectWorkerScope::from_root(
        project_vault::wrap::WorkerProjectRoot::from_bytes(*root_bytes),
    );
    let sync_keys = match record.sync {
        Some(sync) => {
            let k_doc = decode_hex_32(sync.k_doc.as_str())?;
            let k_blob = decode_hex_32(sync.k_blob.as_str())?;
            let k_id = decode_hex_32(sync.k_id.as_str())?;
            let keys = project_vault::sync::SyncKeys::from_subkeys(
                &info.project_id,
                info.generation,
                *k_doc,
                *k_blob,
                *k_id,
            )
            .ok()?;
            Some(keys)
        }
        None => None,
    };
    let mut unlocked = BTreeMap::new();
    for entry in record.unlocked_scopes {
        if let Some(pin) = decode_hex_32(&entry.pin)
            && entry.scope_id.starts_with("project:")
        {
            unlocked.insert(*pin, entry.scope_id);
        }
    }
    Some((worker_scope, sync_keys, unlocked))
}

/// Best-effort deletion of `<view>/.vault-calcifer/remote-scope.json` before unmounting on lock.
fn remove_remote_scope(view: &FsPath) {
    let path = remote_scope_path(view);
    match fs::remove_file(&path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => tracing::warn!("could not remove vault remote scope file before unmount: {e}"),
    }
}

/// Returns the remote worker vault binder for `project_root` from Calcifer's unlocked session map
/// (`SESSIONS`), either freshly derived from `ProjectSecret` or re-hydrated from
/// `<view>/.vault-calcifer/remote-scope.json` on Calcifer restart adoption.
///
/// Returns `None` when the project is unencrypted, locked, or an older adopted mount without
/// `remote-scope.json` or an unlocked `ProjectSecret` in RAM.
pub(crate) fn worker_scope_for_project(project_root: &FsPath) -> Option<ProjectWorkerScope> {
    let root = logical(project_root);
    if !encrypted(&root) {
        return None;
    }
    let session = held(&root)?;
    let session = entered(&session);
    if let Some(scope) = session.worker_scope.as_ref() {
        return Some(scope.clone().with_project_root(root));
    }
    let secret = session.secret.as_ref()?;
    ProjectWorkerScope::derive(secret).map(|scope| scope.with_project_root(root))
}

/// Records that the remote worker identified by TLS pin `pin` unlocked or served requests under
/// `scope_id` for `scope`'s project, persisting the record into `<view>/.vault-calcifer/remote-scope.json`
/// so lock targets only machines that actually held the scope (including across Calcifer restarts). Answers whether the project is open
/// here.
pub(crate) fn note_remote_scope_used(scope: &ProjectWorkerScope, pin: [u8; 32], scope_id: &str) -> bool {
    let Some(root) = scope.project_root.as_ref() else {
        return true;
    };
    let Some(session) = held(root) else {
        return false;
    };
    let mut session = entered(&session);
    if session.unlocked_remote_scopes.get(&pin).is_some_and(|existing| existing == scope_id) {
        return true;
    }
    session.unlocked_remote_scopes.insert(pin, scope_id.to_owned());
    if let Some(ref worker_scope) = session.worker_scope
        && let Ok(canonical_view) = platform::durable::canonical(session.mount.view())
    {
        let _ = persist_remote_scope_full(
            &canonical_view,
            &session.keybag,
            worker_scope,
            session.sync_keys.as_ref(),
            &session.unlocked_remote_scopes,
        );
    }
    true
}

/// Computes `(machine_name, scope_id_W)` pairs ONLY for live own remote machines (`Trust::Own`)
/// that actually unlocked/used this project's scope, right before session keys are dropped on lock.
/// Never sends scope IDs to unrelated peers or machines that never touched the project.
/// A project's scope on a machine that holds it.
#[derive(Clone, Debug)]
pub(crate) struct RemoteScope {
    pub machine: String,
    pub scope: String,
    /// The runs there that its lock didn't wait for, by the names they were sent under.
    pub cancel: Vec<String>,
}

fn worker_scope_targets_for_session(machines: &crate::machines::Machines, session: &Session) -> Vec<RemoteScope> {
    if session.unlocked_remote_scopes.is_empty() {
        return Vec::new();
    }
    machines
        .live_own_remote_machines()
        .into_iter()
        .filter_map(|(name, pin)| {
            let scope = session.unlocked_remote_scopes.get(&pin)?.clone();
            Some(RemoteScope { cancel: session.let_go.get(&name).cloned().unwrap_or_default(), machine: name, scope })
        })
        .collect()
}

/// Every open project's scope on each machine that holds it.
pub(crate) fn remote_scopes(machines: &crate::machines::Machines) -> Vec<RemoteScope> {
    let sessions: Vec<Held> = SESSIONS.lock().expect("vault sessions").values().cloned().collect();
    sessions.iter().flat_map(|session| worker_scope_targets_for_session(machines, &entered(&session))).collect()
}

/// Bounded best-effort timeout when locking a project's remote worker vault scopes.
pub(crate) const REMOTE_LOCK_TIMEOUT: Duration = Duration::from_secs(2);

fn lock_remote_project_scopes(api: &Api, targets: Vec<RemoteScope>) {
    if targets.is_empty() {
        return;
    }
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        off_the_workers(|| {
            handle.block_on(api.machines.lock_project_scopes(targets, REMOTE_LOCK_TIMEOUT));
        });
    }
}

pub(crate) fn reauth_required() -> Error {
    Error::new(
        Kind::Credential,
        "vault_reauth_required",
        "re-enter your passphrase or recovery secret to change vault keys or storage after a controller restart",
    )
    .next("cozy vault unlock")
}

pub(crate) fn reauth_required_for_remote() -> Error {
    Error::new(
        Kind::Credential,
        "vault_reauth_required",
        "re-enter your passphrase or recovery secret to restore remote encrypted execution after a controller restart",
    )
    .next("cozy vault unlock")
}

fn reauth_required_for_sync() -> Error {
    Error::new(
        Kind::Credential,
        "vault_reauth_required",
        "re-enter your passphrase or recovery secret to restore encrypted vault sync after a controller restart",
    )
    .next("cozy vault unlock")
}

fn hold_code(hold: Hold) -> u8 {
    match hold {
        Hold::Nothing => 0,
        Hold::Waiting => 1,
        Hold::Working => 2,
    }
}

fn session_deadlines(session: &Session) -> (Option<i64>, Option<i64>) {
    let idle_dl = (session.idle > 0).then(|| session.active_ms.saturating_add(milliseconds(session.idle)));
    let hard_dl = (session.maximum > 0).then(|| session.began_ms.saturating_add(milliseconds(session.maximum)));
    (idle_dl, hard_dl)
}

fn ms_to_system_time(ms: i64) -> SystemTime {
    if ms <= 0 {
        SystemTime::UNIX_EPOCH
    } else {
        SystemTime::UNIX_EPOCH + Duration::from_millis(ms as u64)
    }
}

fn mount_record_for(root: &FsPath, session: &Session) -> Option<MountRecord> {
    let socket_path = session.socket_path.clone()?;
    let ctl_token = session.ctl_token.clone()?;
    let supervisor_birth = session.supervisor_birth.clone()?;
    let (idle_deadline_ms, hard_deadline_ms) = session_deadlines(session);
    let info = session.keybag.info();
    Some(MountRecord {
        version: MOUNT_RECORD_VERSION,
        mount_nonce: session.identity.nonce().to_owned(),
        project_id: info.project_id,
        key_id: info.key_id,
        generation: info.generation,
        root: root.to_owned(),
        view: session.mount.view().to_owned(),
        runtime: session.runtime.clone(),
        socket_path,
        ctl_token,
        supervisor_birth,
        idle_timeout_s: session.idle,
        max_duration_s: session.maximum,
        began_ms: session.began_ms,
        active_ms: session.active_ms,
        idle_deadline_ms,
        hard_deadline_ms,
    })
}

fn persist_mount_record(root: &FsPath, session: &Session, durable: bool) -> Result<(), Error> {
    let (Some(path), Some(record)) = (&session.record_path, mount_record_for(root, session)) else {
        return Ok(());
    };
    let bytes = Zeroizing::new(serde_json::to_vec(&record).map_err(|e| error("vault_record", e))?);
    if durable {
        platform::durable::replace(path, &bytes, 0o600).map_err(provider)
    } else {
        platform::durable::swap(path, &bytes, 0o600).map_err(provider)
    }
}

fn sync_supervisor(root: &FsPath, session: &mut Session, force: bool) {
    if session.closing {
        return;
    }
    let held = hold_code(session.timer.held());
    let (idle_dl, hard_dl) = session_deadlines(session);
    if !force
        && let Some((at, prev_held, prev_idle, prev_hard)) = session.last_touch
        && prev_held == held
        && prev_hard == hard_dl
        && (prev_idle == idle_dl || at.elapsed() < Duration::from_secs(5))
    {
        return;
    }
    let _ = session.mount.touch(idle_dl, hard_dl, held);
    session.last_touch = Some((Instant::now(), held, idle_dl, hard_dl));
    let _ = persist_mount_record(root, session, false);
}

fn error(code: &'static str, why: impl std::fmt::Display) -> Error { Error::new(Kind::Unavailable, code, why.to_string()) }
fn io(e: std::io::Error) -> Error { error("vault_io", e) }
/// A lock's `code`, `why`, for a refusal it met: said in its diagnostics with that refusal's code only, since its words may name the
/// project (cl-984), and the operation's answer keeps only the code. One of the disk's keeps that it was: a lock doesn't wait for it.
fn refused(code: &'static str, why: &'static str) -> impl FnOnce(crate::Error) -> Error {
    use crate::store::StoreError;
    move |met| {
        let code = if matches!(&met, crate::Error::Store(error) if error.by_disk()) { super::folder::DISK_FAILED } else { code };
        let met = match &met {
            crate::Error::Store(StoreError::Locked(code)) => code.clone(),
            crate::Error::Store(StoreError::Protected(said)) => said.split(':').next().unwrap_or_default().to_owned(),
            crate::Error::Store(StoreError::Sqlite(sqlite)) => format!("sqlite: {}", sqlite.sqlite_error_code().map_or_else(|| "other".into(), |code| format!("{code:?}"))),
            crate::Error::Store(_) => "store".into(),
            crate::Error::Refused(refused) => refused.code.clone(),
            crate::Error::Invalid(_) | crate::Error::Input { .. } => "invalid".into(),
        };
        tracing::warn!("a project: {why}: {met}");
        error(code, why)
    }
}
fn provider(e: impl std::fmt::Display) -> Error { error("vault_provider", e) }
/// The provider found and checked: what it needs that this computer lacks is a refusal naming its install command, never a 503
/// (cl-1000).
fn unusable(e: project_mount::Error) -> Error {
    match e {
        project_mount::Error::DependencyMissing { ref install, .. } => {
            install.iter().cloned().fold(Error::new(Kind::Conflict, "vault_dependency_missing", e.to_string()), Error::next)
        }
        project_mount::Error::DriverMissing(_) | project_mount::Error::HelperMissing => Error::new(Kind::Conflict, "vault_dependency_missing", e.to_string()),
        other => provider(other),
    }
}

/// `unusable`, said to one creating a project: an unencrypted one still works here.
fn unusable_for_creation(e: project_mount::Error) -> Error {
    let refused = unusable(e);
    match refused.code == "vault_dependency_missing" {
        true => {
            let message = format!("{}; or create the project unencrypted", refused.message);
            refused.with_message(message).next("cozy new --unencrypted <directory>")
        }
        false => refused,
    }
}
/// A provider's create or mount failure: its cause on one line for the person (cl-1049). One whose
/// supervisor this cozy can't start, as an update replaced it, names the restart (cl-981).
fn mounting(e: project_mount::Error) -> Error {
    if let project_mount::Error::Provider { .. } = &e {
        tracing::warn!("encrypted filesystem provider: {}", e.cause());
    }
    match e {
        project_mount::Error::Platform(e @ platform::Error::Updated { .. }) => crate::cozy::updated(e),
        other => provider(other),
    }
}
fn key(e: project_vault::Error) -> Error {
    match e {
        rejected @ (project_vault::Error::Unlock | project_vault::Error::Recovery) => Error::new(Kind::Credential, "vault_unlock_failed", rejected.to_string()),
        other => error("vault_key", other),
    }
}
fn held(root: &FsPath) -> Option<Held> { SESSIONS.lock().unwrap_or_else(PoisonError::into_inner).get(root).cloned() }

/// Whether the encrypted project at `root` is locked: no session, and no conversion of its storage going (cl-1064).
pub(crate) fn is_locked(root: &FsPath) -> bool {
    status(root).state == "locked" && !converting(root)
}
pub(crate) fn mount_identity(root: &FsPath) -> Option<MountIdentity> { held(root).map(|session| entered(&session).identity.clone()) }
/// Whether `view` is an unencrypted project's own folder: no keybag behind it and no mounted view's place.
pub(crate) fn ordinary_storage(view: &FsPath) -> bool {
    !encrypted(&logical(view)) && !in_a_view(view)
}

/// Whether `path` is in the place of an encrypted project's view.
fn in_a_view(path: &FsPath) -> bool {
    path.components().any(|part| part.as_os_str() == platform::paths::VAULT_VIEWS || part.as_os_str() == RUNTIME_DIR)
}

/// Whether an encrypted project is at `root`. A path in a view that isn't open counts as one: a locked project's, which has no session.
pub(crate) fn encrypted(root: &FsPath) -> bool {
    root.join(KEYBAG_FILE).is_file() || SESSIONS.lock().expect("vault sessions").contains_key(root) || in_a_view(root) && in_a_view(&logical(root))
}
pub(crate) fn unlocked(root: &FsPath) -> bool { held(root).is_some() }

/// Whether an encrypted project's folder is at `root` now, whatever is still open of one that was.
pub(super) fn has_keybag(root: &FsPath) -> bool { root.join(KEYBAG_FILE).is_file() }

/// An encrypted project with no open view: Calcifer keeps only its folder.
pub(crate) fn locked_now(root: &FsPath) -> bool { encrypted(root) && held(root).is_none() }

/// The canonical id is available without opening the project's content database.
pub(crate) fn project_id(root: &FsPath) -> Option<String> {
    if let Some(session) = held(root) {
        return Some(entered(&session).keybag.project_id().to_owned());
    }
    Keybag::load(&root.join(KEYBAG_FILE)).ok().map(|keybag| keybag.info().project_id)
}

/// A locked project's id and public code, from its own keybag (cl-984): the index keeps neither. A keybag that holds no code (locked
/// before codes were kept there) gives the one derived from its id, which its first unlock keeps (cl-1171).
pub(crate) fn kept_in_keybag(root: &FsPath) -> Option<(String, String)> {
    Keybag::load(&root.join(KEYBAG_FILE)).ok().map(|keybag| {
        let info = keybag.info();
        let code = if info.code.is_empty() { super::code::derived(&info.project_id) } else { info.code };
        (info.project_id, code)
    })
}

/// Whether the unencrypted project `id` in `dir` was decrypted from the keys in the folder `locked`, or from later ones, so it's no backup
/// from before them. A decryption notes its keys' generation in the folder. A copy of an open view has that view's own note.
pub(super) fn decrypted_since(dir: &FsPath, id: &str, locked: &FsPath) -> bool {
    let from = crate::private_io::retained_copy_storage(dir).ok().flatten().filter(|from| from.ordinary && from.project_id == id);
    from.is_some_and(|from| Keybag::load(&locked.join(KEYBAG_FILE)).is_ok_and(|keybag| keybag.info().generation <= from.generation))
}

/// An unlocked project's public code, kept in its keybag beside its id so a compact link finds it once locked (cl-984).
pub(crate) fn keep_code(root: &FsPath, code: &str) -> Result<(), Error> {
    let Some(session) = held(root) else { return Ok(()) };
    let mut session = entered(&session);
    if session.keybag.info().code == code { return Ok(()); }
    let mut keybag = session.keybag.clone();
    keybag.set_code(code).map_err(key)?;
    keybag.save(&root.join(KEYBAG_FILE)).map_err(key)?;
    session.keybag = keybag;
    Ok(())
}

pub(crate) fn plain_project_id(root: &FsPath) -> Option<String> {
    super::db::identity(&plain_database(root)?).map(|(id, _)| id)
}

/// A plain project's id and code (`db::address`).
pub(super) fn plain_address(root: &FsPath) -> Option<(String, Option<String>)> { super::db::address(&plain_database(root)?) }

fn plain_database(root: &FsPath) -> Option<rusqlite::Connection> {
    if encrypted(root) { return None; }
    let path = root.join(super::db::DB);
    let metadata = fs::symlink_metadata(&path).ok()?;
    if !metadata.is_file() || metadata.file_type().is_symlink() { return None; }
    super::db::connect(&path, true).ok()
}

/// The index's folders, for [`known_root`].
pub(crate) fn index_roots(roots: Vec<(String, PathBuf)>) { INDEXED.lock().expect("indexed roots").extend(roots); }

/// Where project `id` is: where it was opened or unlocked last, else its folder in the index as Calcifer started, looked at only now
/// (cl-1549). Asked with a store's connection held: it waits for no other one, nor for an operation on the project, and one whose storage
/// change isn't finished isn't known until it is.
fn known_root(id: &str) -> Option<PathBuf> {
    if let Some(root) = KEY_ROOTS.lock().expect("vault project roots").get(id) { return Some(root.clone()); }
    let indexed = INDEXED.lock().expect("indexed roots").get(id).cloned()?;
    let root = real(&indexed);
    if exists(&receipt_path(&root)).unwrap_or(true) { return None; }
    let root = plain_root(&root, id).ok()??;
    Some(KEY_ROOTS.lock().expect("vault project roots").entry(id.to_owned()).or_insert(root).clone())
}

/// `root` as the plain project `id` in it keeps its private journal there: none when it's another project's, or keeps none.
fn plain_root(root: &FsPath, id: &str) -> Result<Option<PathBuf>, Error> {
    if !root.join(api::machine::LOCAL_PRIVATE_MARKER).exists() || plain_project_id(root).as_deref() != Some(id) { return Ok(None); }
    Ok(crate::private_io::retained_scope(root, id)?.map(|scope| scope.storage.view_root))
}

/// Identity is already committed before a retained plaintext namespace can be granted.
pub(crate) fn register_plain_root(root: &FsPath, id: &str) -> Result<(), Error> {
    if encrypted(root) { return Ok(()); }
    let its = plain_root(root, id);
    let mut roots = KEY_ROOTS.lock().expect("vault project roots");
    roots.retain(|_, known| known != root);
    if let Some(root) = its? { roots.insert(id.to_owned(), root); }
    Ok(())
}

/// Whether `path` is inside an encrypted project.
pub(crate) fn encrypted_within(path: &FsPath) -> bool {
    logical(path).ancestors().any(encrypted)
}

/// Whether a log outside a project may name what's in `dir`, an existing folder or a project's landing one: only what's known to be in
/// no encrypted project. A folder that's gone or can't be read doesn't tell.
pub(crate) fn nameable(dir: &FsPath) -> bool {
    let there = super::of_landing(dir).map_or_else(|| dir.is_dir(), super::Folder::is_project);
    let unsealed = |at: &FsPath| at.join(KEYBAG_FILE).try_exists().is_ok_and(|sealed| !sealed) && !encrypted(at);
    there && !in_a_view(dir) && logical(dir).ancestors().all(unsealed)
}

/// Logical registered path of an unlocked mount, including any relative subpath. The mount itself is its root to the letter: joined with
/// nothing, it would end in a slash, and be another one wherever a path is read as text.
pub(crate) fn logical(path: &FsPath) -> PathBuf {
    for (view, root) in ROOTS.lock().expect("vault roots").iter() {
        if path == view { return root.clone(); }
        if let Ok(rest) = path.strip_prefix(view) { return root.join(rest); }
    }
    path.to_owned()
}

/// The private view for a registered encrypted project. No keybag means an ordinary project.
pub(super) fn view(root: &FsPath) -> Result<PathBuf, Error> {
    // In a view that isn't open, nothing is looked at.
    if in_a_view(root) { return Err(Error::new(Kind::Conflict, "project_locked", "the project is locked").next("cozy vault unlock")); }
    recover_conversion(root)?;
    if converting(root) { return Err(error("vault_busy", "the project's storage is being converted")); }
    if !encrypted(root) {
        if exists(&receipt_path(root))? { return Err(error("vault_recovery", "the project's storage transition needs recovery; retry after active requests finish")); }
        return Ok(root.to_owned());
    }
    let Some(session) = held(root).filter(|_| !view_goes(root)) else { return Err(locked(root)); };
    let mut session = entered(&session);
    if session.mount.reconcile().is_err() || !in_place(root) { mark_closing(&mut session); }
    if session.closing || expired(&session) || !session.mount.is_mounted().map_err(provider)? { return Err(locked(root)); }
    platform::durable::canonical(session.mount.view()).map_err(provider)
}

/// The conversion flag and filesystem classification are one observation. In
/// particular listing cannot retire the index while its directory is renamed.
pub(crate) fn keeps_index(root: &FsPath) -> bool {
    let guarded = guarded(root);
    let converting = CONVERTING.lock().expect("vault conversions");
    converting.contains(&guarded) || receipt_path(root).is_file() || super::Folder::is_project(root) || encrypted(root)
}

/// Whether nothing of a project is at `root`, and that is sure: what can't be looked at may be there.
pub(super) fn holds_none(root: &FsPath) -> bool {
    [root.join(super::db::DB), root.join(KEYBAG_FILE), receipt_path(root)].iter().all(|path| path.try_exists().is_ok_and(|there| !there))
}

/// A key-holding work lease can drain already-authorized work while the viewing session is locking.
fn work_view(root: &FsPath) -> Result<PathBuf, Error> {
    let Some(session) = held(root).filter(|_| !view_goes(root)) else { return Err(locked(root)); };
    let mut session = entered(&session);
    session.mount.reconcile().map_err(provider)?;
    if !session.mount.is_mounted().map_err(provider)? { return Err(locked(root)); }
    // The provider guards its underlying path against plaintext fallback; lost mounts fail I/O.
    platform::durable::canonical(session.mount.view()).map_err(provider)
}

#[derive(Default)]
struct OperationLock {
    held: Mutex<bool>,
    free: Condvar,
}

impl OperationLock {
    fn lock(&self) {
        let mut held = self.held.lock().expect("vault operation");
        while *held {
            held = self.free.wait(held).expect("vault operation");
        }
        *held = true;
    }

    fn try_lock(&self) -> bool {
        let mut held = self.held.lock().expect("vault operation");
        if *held {
            return false;
        }
        *held = true;
        true
    }

    fn unlock(&self) {
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        *held = false;
        self.free.notify_one();
    }
}

/// The one path Calcifer keys a project's guards, index row and receipt by, however a request spells it: its folder's real one. With
/// its folder gone, its name in the real folder that held it.
pub(crate) fn real(root: &FsPath) -> PathBuf {
    resolving(root);
    let canonical = |path: &FsPath| platform::durable::canonical(path).ok();
    canonical(root).or_else(|| Some(canonical(root.parent()?)?.join(root.file_name()?))).unwrap_or_else(|| root.to_owned())
}

/// The path `root`'s guards are kept by: its real one, unless an operation holds the same folder by the path it had before it moved.
fn guarded(root: &FsPath) -> PathBuf {
    let real = real(root);
    if OPERATED.lock().expect("vault operations").is_empty() { return real; }
    let Ok(folder) = platform::durable::FileId::at(&real) else { return real };
    OPERATED.lock().expect("vault operations").get(&folder).cloned().unwrap_or(real)
}

/// Where a test stalls the disk a path is read from.
#[cfg(test)]
use decrypt_tests::resolving;
#[cfg(not(test))]
fn resolving(_: &FsPath) {}

fn operation(root: &FsPath) -> Arc<OperationLock> {
    let mut operations = OPERATIONS.lock().expect("vault operations");
    operations.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = operations.get(root).and_then(Weak::upgrade) {
        return existing;
    }
    let created = Arc::new(OperationLock::default());
    operations.insert(root.to_owned(), Arc::downgrade(&created));
    created
}

/// `root`'s vault operation, held until dropped. An operation's end wakes the vault clock, which looks at a vault one held then;
/// the clock's own look wakes nothing (`wakes`), or it would wake itself.
struct Operating {
    root: PathBuf,
    folder: Option<platform::durable::FileId>,
    lock: Option<Arc<OperationLock>>,
    wakes: bool,
}

impl Operating {
    /// The operation whose `lock` was just taken by `key`. None if the folder has moved since, or is held by another path.
    fn of(root: &FsPath, key: PathBuf, lock: Arc<OperationLock>, wakes: bool) -> Option<Self> {
        let mut operating = Self { root: key, folder: None, lock: Some(lock), wakes: false };
        if let Ok(folder) = platform::durable::FileId::at(&operating.root) {
            match OPERATED.lock().expect("vault operations").entry(folder) {
                std::collections::hash_map::Entry::Occupied(_) => return None,
                std::collections::hash_map::Entry::Vacant(free) => { free.insert(operating.root.clone()); }
            }
            operating.folder = Some(folder);
        }
        if real(root) != operating.root { return None; }
        operating.wakes = wakes;
        Some(operating)
    }
}

impl Drop for Operating {
    fn drop(&mut self) {
        // Before its lock goes: who takes that next finds the folder by the path it's at.
        if let Some(folder) = self.folder.take() { OPERATED.lock().unwrap_or_else(PoisonError::into_inner).remove(&folder); }
        if let Some(lock) = self.lock.take() {
            lock.unlock();
            let weak = Arc::downgrade(&lock);
            drop(lock);
            if weak.strong_count() == 0 {
                let mut operations = OPERATIONS.lock().unwrap_or_else(PoisonError::into_inner);
                if operations.get(&self.root).is_some_and(|entry| entry.strong_count() == 0) {
                    operations.remove(&self.root);
                }
            }
        }
        if self.wakes { wake_clock(); }
    }
}

fn operating(root: &FsPath) -> Operating {
    loop {
        let key = guarded(root);
        let lock = operation(&key);
        lock.lock();
        if let Some(operating) = Operating::of(root, key, lock, true) { return operating; }
    }
}

/// [`operating`] now or not at all: what goes on without the operation while one is going, as a recovery in a view.
fn operating_now(root: &FsPath) -> Option<Operating> { operating_if_free(root, true) }

fn operating_if_free(root: &FsPath, wakes: bool) -> Option<Operating> {
    let key = guarded(root);
    let lock = operation(&key);
    if !lock.try_lock() { return None; }
    Operating::of(root, key, lock, wakes)
}

/// Who holds a project's gate or asks for it: its tokio task (inside `block_in_place` and `spawn_blocking` too), else its thread (the
/// vault clock's).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Holder { Task(tokio::task::Id), Thread(std::thread::ThreadId) }

fn holder() -> Holder {
    tokio::task::try_id().map_or_else(|| Holder::Thread(std::thread::current().id()), Holder::Task)
}

/// One project's gate (xs-215). Reads share it, a transition has it alone, and a transition waiting for it holds back the reads asked
/// after it, so each waits its turn in order; nothing tries it and asks again on a timer. What deadlocks can't come from it:
/// - a transition waits only for (a) the reads held now, (b) the tools it ended itself, awaited by their exits (`forget_with`), and
///   (c) the database's uses in flight, each held across one database operation, never across a wait on a network or a worker
///   (`Folder::close_connections`), each up to its bound;
/// - a read held is held by its holder, which asks nothing more of the gate: its nested reads are granted at once beside it;
/// - a read queued behind a transition holds nothing of the gate. Behind a closing one it's refused once that has the project; behind
///   an encrypt or a rotate it ends at their `LOCK_DRAIN`. So a database use that asks for a read mid-operation never waits in a circle.
/// - a transition asked by a holder of the project's gate fails at once (`gate_self_wait`), never waits on itself.
/// - the gate before the writer, always: a use of the project's database writer takes its gate read first (`Folder::writer_turn`), and
///   a read asked by a thread holding that writer, which would make a transition's write wait on it, is refused at once, never waited
///   for. The transition's own writes take no read: it holds the project alone.
/// - the lock order is the gate, then a project's `walking`, then its writer: whatever writes under `walking` (a walk's end, a render
///   asked, a rename, Undo and Redo) takes its read first, so no one waits on the gate holding `walking`, and a read holder may wait on
///   `walking` (a store starting its owed walk). `moving` is waited on only by the project's one walker, which holds no read then;
///   `cutting` is taken under a read already held.
/// - no std lock that a read holder or a transition asks for is held across a wait on the gate or on a holder. `operation(root)` is held
///   across a transition and its waits: no read holder asks for it.
struct Gate {
    lock: Arc<tokio::sync::RwLock<()>>,
    /// Each holder's reads now, with the read of the lock they share: one per holder, shared with a holder its read moved to (`share`).
    reads: HashMap<Holder, (usize, Arc<tokio::sync::OwnedRwLockReadGuard<()>>)>,
    /// The transition's holder, once it has the project.
    transition: Option<Holder>,
    /// While a closing transition has the project: new reads of it are refused at once, and so are those queued behind it.
    closing: tokio::sync::watch::Sender<bool>,
}

impl Default for Gate {
    fn default() -> Self {
        Self { lock: Arc::default(), reads: HashMap::new(), transition: None, closing: tokio::sync::watch::channel(false).0 }
    }
}

static GATES: LazyLock<Mutex<BTreeMap<PathBuf, Gate>>> = LazyLock::new(Mutex::default);

fn gates() -> std::sync::MutexGuard<'static, BTreeMap<PathBuf, Gate>> { GATES.lock().unwrap_or_else(PoisonError::into_inner) }

/// A read of a project's gate: no transition has the project while one is held. Dropped, the project goes on to what waits for it.
pub(crate) struct Read { root: PathBuf, holder: Holder }

impl Read {
    /// Another read of the project for the task or thread this is on now, sharing this one's hold of the gate: what a read moved to a
    /// blocking task gives that task, so its own reads there (a tool it starts, its journal) are granted beside it, never queued behind
    /// a transition that waits for this read.
    pub(crate) fn share(&self) -> Read {
        let who = holder();
        let mut gates = gates();
        let gate = gates.entry(self.root.clone()).or_default();
        let guard = gate.reads.get(&self.holder).map(|(_, guard)| guard.clone()).expect("a read held is in its gate");
        gate.reads.entry(who).and_modify(|held| held.0 += 1).or_insert((1, guard));
        Read { root: self.root.clone(), holder: who }
    }

    /// This read, held by the task or thread it's on now (`share`): the first thing a blocking task it moved to does.
    pub(crate) fn here(self) -> Read {
        if self.holder == holder() { return self; }
        self.share()
    }
}

impl Drop for Read {
    fn drop(&mut self) {
        let mut gates = gates();
        let Some(gate) = gates.get_mut(&self.root) else { return };
        if let std::collections::hash_map::Entry::Occupied(mut held) = gate.reads.entry(self.holder) {
            held.get_mut().0 -= 1;
            if held.get().0 == 0 { held.remove(); }
        }
    }
}

/// Whether a transition closes its project: a lock, a decrypt, a move to the trash. While one has the project, a read of it is refused
/// at once (`project_locked`), so a walk, a move or a cut that asks ends.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Closing { Closes, Stays }

/// A project's gate held alone: what changes its storage. Not `Send`: taken and dropped on one blocking thread (`block_in_place`,
/// `spawn_blocking`), never held across an `.await`. Internal final journal writes borrow it (`Projects::transition_store`).
pub(crate) struct ProjectTransition {
    root: PathBuf,
    /// The bound it was asked with, for what it waits on once it has the project.
    until: Instant,
    /// Whether it closes the project (`Closing::Closes`).
    closes: bool,
    access: Option<tokio::sync::OwnedRwLockWriteGuard<()>>,
    _thread: PhantomData<*const ()>,
}

impl ProjectTransition {
    pub(super) fn root(&self) -> &FsPath { &self.root }

    pub(super) fn validate(&self, project: &super::Project) -> Result<(), Error> {
        validate_authority(&self.root, project)
    }
}

impl Drop for ProjectTransition {
    fn drop(&mut self) {
        if let Some(gate) = gates().get_mut(&self.root) {
            gate.transition = None;
            gate.closing.send_replace(false);
        }
        drop(self.access.take());
        // The clock looks again at a vault a storage change held. Reads it held back go on by the gate itself.
        wake_clock();
    }
}

/// Read authority over this exact project's journal, beside its other readers: what the vault clock looks at a project's work under
/// (`working`). It took the transition once, and a tool starting then was refused: its run failed `lock_failed` (cl-1066).
pub(super) struct ProjectInspection {
    root: PathBuf,
    _read: Read,
}

impl ProjectInspection {
    pub(super) fn validate(&self, project: &super::Project) -> Result<(), Error> {
        validate_authority(&self.root, project)
    }
}

/// `project` is `root`'s, on the mount and view it was opened on.
fn validate_authority(root: &FsPath, project: &super::Project) -> Result<(), Error> {
    if root != project.root || project.mount_id != mount_identity(root) {
        return Err(Error::new(Kind::Conflict, "project_view_changed", "the project's mounted view changed; reopen this project"));
    }
    let view = if encrypted(root) { work_view(root)? }
        else { platform::durable::canonical(root).map_err(provider)? };
    if view != project.folder.dir {
        return Err(Error::new(Kind::Conflict, "project_view_changed", "the project's mounted view changed; reopen this project"));
    }
    Ok(())
}

/// A wait on a project's gate by what holds that gate already: it would wait on itself, so it's refused, and said as the bug it is.
fn self_wait(what: &str) -> Error {
    tracing::error!("a project: {what} of its gate was asked by what holds that gate already, so it would wait on itself; refused (a bug)");
    Error::new(Kind::Internal, "gate_self_wait", format!("{what} of the project was asked by what holds it already"))
}

/// What a read finds: granted now, or its turn behind a transition, by the lock and what says it closes.
enum Turn { Now(Read), Queued(Arc<tokio::sync::RwLock<()>>, tokio::sync::watch::Receiver<bool>) }

fn ask(root: &FsPath, who: Holder) -> Result<Turn, Error> {
    let mut gates = gates();
    let gate = gates.entry(root.to_owned()).or_default();
    if gate.transition == Some(who) { return Err(self_wait("a read")); }
    let read = || Read { root: root.to_owned(), holder: who };
    // Its holder holds the project already: beside its own read, never behind a transition that waits for that read.
    if let Some(held) = gate.reads.get_mut(&who) {
        held.0 += 1;
        return Ok(Turn::Now(read()));
    }
    if *gate.closing.borrow() { return Err(locked(root)); }
    match gate.lock.clone().try_read_owned() {
        Ok(guard) => {
            gate.reads.insert(who, (1, Arc::new(guard)));
            Ok(Turn::Now(read()))
        }
        // Holding the project's writer, it would make the transition ahead wait on it while it waits on that transition.
        Err(_) if super::folder::writing_here(root) => Err(self_wait("a read asked holding the project's database writer")),
        Err(_) => Ok(Turn::Queued(gate.lock.clone(), gate.closing.subscribe())),
    }
}

/// Its turn behind the transition ahead: the read, else `project_locked` once a closing transition has the project.
async fn queued(root: &FsPath, lock: Arc<tokio::sync::RwLock<()>>, mut closing: tokio::sync::watch::Receiver<bool>) -> Result<tokio::sync::OwnedRwLockReadGuard<()>, Error> {
    tokio::select! {
        biased;
        guard = lock.read_owned() => Ok(guard),
        _ = closing.wait_for(|closing| *closing) => Err(locked(root)),
    }
}

fn granted(root: &FsPath, who: Holder, guard: tokio::sync::OwnedRwLockReadGuard<()>) -> Read {
    let mut gates = gates();
    let gate = gates.entry(root.to_owned()).or_default();
    match gate.reads.entry(who) {
        std::collections::hash_map::Entry::Occupied(mut held) => held.get_mut().0 += 1,
        std::collections::hash_map::Entry::Vacant(free) => { free.insert((1, Arc::new(guard))); }
    }
    Read { root: root.to_owned(), holder: who }
}

/// A read of `root`'s gate, waited for in order.
pub(crate) async fn read_gate(root: &FsPath) -> Result<Read, Error> {
    let (root, who) = (&*guarded(root), holder());
    match ask(root, who)? {
        Turn::Now(read) => Ok(read),
        Turn::Queued(lock, closing) => Ok(granted(root, who, queued(root, lock, closing).await?)),
    }
}

/// [`read_gate`], for code that can't await: it waits off the runtime's workers.
pub(crate) fn read_gate_blocking(root: &FsPath) -> Result<Read, Error> {
    let (root, who) = (&*guarded(root), holder());
    match ask(root, who)? {
        Turn::Now(read) => Ok(read),
        Turn::Queued(lock, closing) => {
            let guard = off_the_workers(|| block_on(None, queued(root, lock, closing))).expect("a wait with no bound ends")?;
            Ok(granted(root, who, guard))
        }
    }
}

/// A read of `root`'s gate for a use of its database writer, asked before the writer is taken (`Folder::writer_turn`), waited for in
/// order. None for the transition's own writes: it holds the project alone.
pub(crate) fn read_for_writer(root: &FsPath) -> Result<Option<Read>, Error> {
    let root = &*guarded(root);
    if gates().get(root).is_some_and(|gate| gate.transition == Some(holder())) { return Ok(None); }
    read_gate_blocking(root).map(Some)
}

/// [`read_gate`] now or not at all, only where waiting would be wrong; each caller says why.
pub(crate) fn try_read_gate(root: &FsPath) -> Option<Read> {
    let (root, who) = (&*guarded(root), holder());
    let mut gates = gates();
    let gate = gates.entry(root.to_owned()).or_default();
    if gate.transition == Some(who) { return None; }
    if let Some(held) = gate.reads.get_mut(&who) {
        held.0 += 1;
        return Some(Read { root: root.to_owned(), holder: who });
    }
    let guard = gate.lock.clone().try_read_owned().ok()?;
    gate.reads.insert(who, (1, Arc::new(guard)));
    Some(Read { root: root.to_owned(), holder: who })
}

/// What holds `root` up, as a refusal names it.
fn holding(api: &Api, root: &FsPath) -> &'static str {
    if api.projects.active_requests(root) { "a project request" }
    else { "a project read (an upload, a thumbnail or a measurement)" }
}

/// `root`'s gate alone, waited for in order behind the reads held now until `until`, else `project_busy` naming what holds it. Only
/// from a blocking thread (`block_in_place`, `spawn_blocking`); asked by a holder of the project's gate, it fails at once.
fn transition(api: &Api, root: &FsPath, closing: Closing, until: Instant) -> Result<ProjectTransition, Error> {
    let (root, who) = (&*guarded(root), holder());
    let lock = {
        let mut gates = gates();
        let gate = gates.entry(root.to_owned()).or_default();
        if gate.transition == Some(who) || gate.reads.contains_key(&who) { return Err(self_wait("a transition")); }
        gate.lock.clone()
    };
    let Some(guard) = off_the_workers(|| block_on(Some(until), lock.write_owned())) else {
        // It gave up: what it held back goes on, and the clock looks again.
        wake_clock();
        return Err(Error::new(Kind::Conflict, "project_busy", format!("Cozy is still finishing {}", holding(api, root))).remedy("Try again in a moment."));
    };
    let mut gates = gates();
    let gate = gates.entry(root.to_owned()).or_default();
    gate.transition = Some(who);
    if closing == Closing::Closes { gate.closing.send_replace(true); }
    Ok(ProjectTransition { root: root.to_owned(), until, closes: closing == Closing::Closes, access: Some(guard), _thread: PhantomData })
}

/// [`transition`] now or not at all: a recovery in `view`, asked under its caller's own read of the project, would wait on itself.
pub(crate) fn try_transition(root: &FsPath) -> Option<ProjectTransition> {
    let (root, who) = (&*guarded(root), holder());
    let mut gates = gates();
    let gate = gates.entry(root.to_owned()).or_default();
    if gate.transition.is_some() || gate.reads.contains_key(&who) { return None; }
    let guard = gate.lock.clone().try_write_owned().ok()?;
    gate.transition = Some(who);
    Some(ProjectTransition { root: root.to_owned(), until: Instant::now() + LOCK_DRAIN, closes: false, access: Some(guard), _thread: PhantomData })
}

/// Once the reads of `root` held now have ended. Only from a blocking thread that holds none.
pub(super) fn reads_ended(root: &FsPath) {
    let root = guarded(root);
    let lock = gates().entry(root).or_default().lock.clone();
    drop(off_the_workers(|| block_on(None, lock.write_owned())));
}

/// [`reads_ended`], given up after `bound`: whether they had.
#[cfg(test)]
pub(super) fn reads_end_within(root: &FsPath, bound: Duration) -> bool {
    let lock = gates().entry(guarded(root)).or_default().lock.clone();
    off_the_workers(|| block_on(Some(Instant::now() + bound), lock.write_owned())).is_some()
}

/// [`ProjectInspection`], waited for in order. Only from a blocking thread.
fn inspection(root: &FsPath) -> Result<ProjectInspection, Error> {
    Ok(ProjectInspection { root: root.to_owned(), _read: read_gate_blocking(root)? })
}

/// [`ProjectInspection`] now or not at all: the clock looks at every vault on its one thread, and one project's transition mustn't
/// hold up another's deadline. Its end stirs the clock, which looks again then.
fn inspection_now(root: &FsPath) -> Option<ProjectInspection> {
    Some(ProjectInspection { root: root.to_owned(), _read: try_read_gate(root)? })
}

/// Upload routes are outside the project router, but must hold the same storage transition
/// lease through their body and commit. A delayed upload cannot write into a reused drive.
pub(crate) async fn admit_project(api: &Api, named: &str) -> Result<Read, Error> {
    let root = location(api, named)?;
    admit_root(&root).await
}

/// [`admit_project`], with the project's root: an upload that lets go of the gate while a lock waits asks for it again by it.
pub(crate) async fn admit_project_root(api: &Api, named: &str) -> Result<(PathBuf, Read), Error> {
    let root = location(api, named)?;
    let held = admit_root(&root).await?;
    Ok((root, held))
}

pub(crate) async fn admit_root(root: &FsPath) -> Result<Read, Error> {
    let read = read_gate(root).await?;
    view(root)?;
    Ok(read)
}

/// [`admit_root`] now or not at all: none while a transition waits for the project or has it. Only where waiting would be wrong;
/// each caller says why.
pub(crate) fn try_admit_root(root: &FsPath) -> Result<Option<Read>, Error> {
    let Some(read) = try_read_gate(root) else { return Ok(None) };
    view(root)?;
    Ok(Some(read))
}

/// Whether a lock waits for this project, or holds it: what holds a read of it for long (an upload's body) lets go then, and asks again.
pub(crate) fn lock_waiting(root: &FsPath) -> bool {
    let root = guarded(root);
    let lock = gates().entry(root).or_default().lock.clone();
    lock.try_read().is_err()
}

/// An already accepted walker may finish while viewing is closing, but only on its own mount.
pub(super) async fn admit_work(project: &super::Project) -> Result<Read, Error> {
    let read = read_gate(&project.root).await?;
    validate_work(project)?;
    Ok(read)
}

/// Err once nothing goes on for `project` here any more: it's locking or closed. [`admit_work`] alone lets work through while it's locking,
/// and what fails then would count as the work's own failure (cl-1739).
pub(super) async fn still_open(project: &super::Project) -> Result<(), Error> {
    require_path(&project.root)?;
    admit_work(project).await.map(drop)
}

pub(super) async fn closes(project: &super::Project) -> bool { still_open(project).await.is_err() }

/// [`admit_work`] now or not at all, `project_busy` while a transition waits for the project or has it: what reads every project
/// (the machines view, the status counts, a driver's busy check, another project's edit) skips one, never waits on one project's lock.
pub(super) fn try_admit_work(project: &super::Project) -> Result<Read, Error> {
    let read = try_read_gate(&project.root).ok_or_else(|| Error::new(Kind::Conflict, "project_busy", "the project's storage is changing"))?;
    validate_work(project)?;
    Ok(read)
}

/// [`admit_work`] for code that can't await: an active run's journal (`RunOwner::store`), waited for in order off the workers.
pub(super) fn admit_work_blocking(project: &super::Project) -> Result<Read, Error> {
    let read = read_gate_blocking(&project.root)?;
    validate_work(project)?;
    Ok(read)
}

pub(super) fn validate_work(project: &super::Project) -> Result<(), Error> {
    if project.mount_id != mount_identity(&project.root) || resolve_path(&project.root)? != project.folder.dir {
        return Err(Error::new(Kind::Conflict, "project_view_changed", "the project's mounted view changed; reopen this project"));
    }
    Ok(())
}

/// Uploads into each project's view now, by root (`uploading`): each keeps its file and the view's upload store open for its life,
/// past the read it lets go of while a lock waits (cl-1025).
static UPLOADING: LazyLock<Mutex<BTreeMap<PathBuf, usize>>> = LazyLock::new(Mutex::default);

/// An upload into the project at `root`, from its first byte to its answer.
pub(crate) struct Uploading(PathBuf);

pub(crate) fn uploading(root: &FsPath) -> Uploading {
    *UPLOADING.lock().expect("vault uploads").entry(root.to_owned()).or_default() += 1;
    Uploading(root.to_owned())
}

impl Drop for Uploading {
    fn drop(&mut self) {
        let mut uploads = UPLOADING.lock().expect("vault uploads");
        if let Some(count) = uploads.get_mut(&self.0) {
            *count -= 1;
            if *count == 0 { uploads.remove(&self.0); }
        }
        drop(uploads);
        work_ended(&self.0);
    }
}

fn uploads_going(root: &FsPath) -> bool { UPLOADING.lock().expect("vault uploads").contains_key(root) }

/// Clients following a run of each project's (`following`), by root: the project is in use until they let go.
static FOLLOWING: LazyLock<Mutex<BTreeMap<PathBuf, usize>>> = LazyLock::new(Mutex::default);

/// A client follows a run whose outputs land under `path`: while it does, the run's encrypted project is in use, as its run is.
pub(crate) struct Following(PathBuf);

pub(crate) fn following(path: &FsPath) -> Option<Following> {
    let path = logical(path);
    let root = path.ancestors().find(|root| encrypted(root))?.to_owned();
    *FOLLOWING.lock().expect("vault followers").entry(root.clone()).or_default() += 1;
    stir();
    Some(Following(root))
}

impl Drop for Following {
    fn drop(&mut self) {
        let mut following = FOLLOWING.lock().expect("vault followers");
        if let Some(count) = following.get_mut(&self.0) {
            *count -= 1;
            if *count == 0 { following.remove(&self.0); }
        }
        drop(following);
        stir();
    }
}

pub(crate) fn readable_token(path: &FsPath) -> Option<Arc<AtomicBool>> {
    let path = logical(path);
    let root = path.ancestors().find(|root| encrypted(root))?;
    held(root).map(|session| entered(&session).readable.clone())
}

pub(crate) fn resolve_path(path: &FsPath) -> Result<PathBuf, Error> {
    let path = logical(path);
    if let Some(root) = path.ancestors().find(|root| encrypted(root)) {
        return Ok(work_view(root)?.join(path.strip_prefix(root).expect("ancestor")));
    }
    Ok(path)
}

pub(crate) fn require_path(path: &FsPath) -> Result<(), Error> {
    let path = logical(path);
    if let Some(root) = path.ancestors().find(|root| encrypted(root)) { view(root)?; }
    Ok(())
}

/// Whether what lands under `path` is a project's that is locked or locking (cl-1130): outside it, its run is "a locked project's
/// run", and nothing more of it is said.
pub(crate) fn hidden(path: &FsPath) -> bool { require_path(path).is_err() }

fn locked(root: &FsPath) -> Error {
    if held(root).is_some() { return Error::new(Kind::Conflict, "project_locked", "the project is locking: until that's done, its files can still be open").next("cozy vault status"); }
    if !left_open(root).is_empty() {
        return Error::new(Kind::Conflict, "project_locked", "the project isn't locked yet: its files are still open from before Cozy last started").remedy("Lock it, then unlock it again.").next("cozy vault lock");
    }
    let said = if all_encrypted(root) { "the project is locked" } else { "the project is closed, but not everything in its folder is encrypted" };
    Error::new(Kind::Conflict, "project_locked", said).next("cozy vault unlock")
}

/// `path` as its project keeps it ([`logical`]). In a view that isn't open there's no telling whose it is.
pub(super) fn of_a_project(path: &FsPath) -> Result<PathBuf, Error> {
    let path = logical(path);
    if in_a_view(&path) {
        return Err(Error::new(Kind::NotFound, "project_gone", "A project was readable here while it was unlocked.").remedy("Use its own folder, or its name."));
    }
    Ok(path)
}

/// Where the project a request names is. One whose folder moved while it was unlocked locks first.
pub(super) fn location(api: &Api, named: &str) -> Result<PathBuf, Error> {
    let ended = ENDED.load(Ordering::Acquire);
    let root = located(api, named)?;
    match end_moved(api, &root) {
        // One that ended since the index was asked may be elsewhere.
        Ok(false) if ENDED.load(Ordering::Acquire) == ended => Ok(root),
        Ok(_) => located(api, named),
        Err(from) => Ok(from),
    }
}

/// How many sessions ended because their folder moved or went.
static ENDED: AtomicU64 = AtomicU64::new(0);

/// Ends the open session of the project at `root` if its folder moved since it was unlocked, or sees the clock end it: whether it did.
/// Err: a change of it is still going, and where it was unlocked it reads as locking until that ends.
pub(super) fn end_moved(api: &Api, root: &FsPath) -> Result<bool, PathBuf> {
    let Some(from) = moved_from(root) else { return Ok(false) };
    let end = || operating_now(&from).is_some_and(|_operation| end_if_gone(api, &from)) || !unlocked(&from);
    match off_the_workers(|| stirred_until(Instant::now() + LOCK_DRAIN, end)) {
        true => Ok(true),
        false => Err(from),
    }
}

/// Where the project at `root` was unlocked, while that session is open and its folder has moved from there since.
fn moved_from(root: &FsPath) -> Option<PathBuf> {
    if SESSIONS.lock().expect("vault sessions").is_empty() { return None; }
    let from = if unlocked(root) { root.to_owned() } else {
        let id = Keybag::load(&root.join(KEYBAG_FILE)).ok()?.info().project_id;
        KEY_ROOTS.lock().expect("vault project roots").get(&id).cloned().filter(|from| unlocked(from))?
    };
    (!in_place(&from)).then_some(from)
}

fn located(api: &Api, named: &str) -> Result<PathBuf, Error> {
    if api::target::written_as_path(named) {
        let path = FsPath::new(named);
        of_a_project(path)?;
        if !path.is_absolute() { return Err(Error::new(Kind::Usage, "project_path", "a project path must be absolute")); }
        // Match the index's user-spelled canonical path (not Windows' verbatim prefix).
        // Resolve the parent first so an interrupted rename can recover even with root absent.
        let candidate = match (path.parent(), path.file_name()) {
            (Some(parent), Some(name)) => platform::durable::canonical(parent).map_err(provider)?.join(name),
            _ => path.to_owned(),
        };
        recover_conversion(&candidate)?;
        let path = match platform::durable::canonical(&candidate) {
            Ok(path) => of_a_project(&path)?,
            // Its folder gone (cl-1124): a session still held for it ends through its operation, which says so.
            Err(_) if !candidate.exists() => {
                let path = logical(&candidate);
                if held(&path).is_some() { return Ok(path); }
                return Err(Error::new(Kind::NotFound, "project_gone", format!("There's no project at {}: its folder is gone.", path.display())));
            }
            Err(e) => return Err(provider(e)),
        };
        if let Some(root) = path.ancestors().find(|root| encrypted(root)) { return Ok(root.to_owned()); }
        return super::named(api, named);
    }
    Ok(super::known(api, named)?.path)
}

/// What a deadline lock's last close that failed says to do next, shown by status until the vault locks.
static LOCK_NEXT: LazyLock<Mutex<BTreeMap<PathBuf, Vec<String>>>> = LazyLock::new(Mutex::default);

/// What a locking project last waited for (cl-1130): its runs ending (`RUNS`), an app with its files open (`FILES`), what Cozy itself still has
/// open (`OWN`, and what that is; outside it's said as `VIEW`, as it's closed without anybody's doing), or its view going (`VIEW`). Its status says
/// it, and which programs those are.
static HOLDING: LazyLock<Mutex<BTreeMap<PathBuf, (&'static str, String)>>> = LazyLock::new(Mutex::default);
const RUNS: &str = "runs";
const FILES: &str = "files";
const VIEW: &str = "view";
const OWN: &str = "own";
/// Its view is still open from before Calcifer started, and isn't Calcifer's ([`left_open`]).
const LEFT: &str = "left";

fn holds(root: &FsPath, what: &'static str) { holds_by(root, what, String::new()); }

fn holds_by(root: &FsPath, what: &'static str, by: String) {
    HOLDING.lock().expect("vault holders").insert(root.to_owned(), (what, by));
}

fn holding_now(root: &FsPath) -> (&'static str, String) { HOLDING.lock().expect("vault holders").get(root).cloned().unwrap_or_default() }

/// A lock waits for Cozy's own: the runs it `ended`, else what `busy` says still goes on, a request that waits for a Hub, say. That's no reason to
/// refuse, and nothing a person could close: its view is revoked, and the vault clock locks it once that's over, at the latest after `LOCK_FORCE`.
fn still_own(root: &FsPath, ended: bool, busy: &Error) {
    match ended || holding_now(root).0 == RUNS {
        true => holds(root, RUNS),
        false => holds_by(root, OWN, busy.message.trim_end_matches('.').to_owned()),
    }
}

/// That its files are in use, and by which programs, or by what of Cozy itself.
pub(super) fn used_by(root: &FsPath) -> Option<String> {
    match holding_now(root) {
        (FILES, by) if !by.is_empty() => Some(format!("{by} still has a file of the project open. Close it, then try again.")),
        (OWN, own) => Some(format!("{own}. It ends that, and then the project locks by itself.")),
        _ => None,
    }
}

/// Whether a lock waits for `root`'s view to go. It has the project's session until then.
fn view_goes(root: &FsPath) -> bool { holding_now(root).0 == VIEW }

/// That a project waits for its view to go, for as long as it's kept.
struct ViewGoes<'a>(&'a FsPath);

impl<'a> ViewGoes<'a> {
    fn of(root: &'a FsPath) -> Self { holds(root, VIEW); Self(root) }
}

impl Drop for ViewGoes<'_> {
    fn drop(&mut self) {
        let mut holding = HOLDING.lock().expect("vault holders");
        if holding.get(self.0).is_some_and(|(what, _)| *what == VIEW) { holding.remove(self.0); }
    }
}

/// A deadline lock's close that failed (cl-1060's code alone, with the folder: what refused it can name a run, which no log outside the
/// project carries): said once by its code, and its next commands shown by status until it locks. It tries again on the next stir.
fn lock_failed(root: &FsPath, failure: &Error) {
    once(root, "deadline lock", &failure.code, || format!("a project did not lock at its deadline yet: {}", failure.code));
    let next = failure.next.iter().cloned().chain(["cozy vault lock".to_owned()]).collect();
    LOCK_NEXT.lock().unwrap_or_else(PoisonError::into_inner).insert(root.to_owned(), next);
}

/// What's said of a vault once for each `code` until its session closes (`forget_said`): a mount another program holds, a deadline
/// lock's failure, a checkpoint an outside reader holds.
static SAID_ONCE: LazyLock<Mutex<BTreeSet<(PathBuf, &'static str, String)>>> = LazyLock::new(Mutex::default);

pub(super) fn once(root: &FsPath, what: &'static str, code: &str, said: impl FnOnce() -> String) {
    if SAID_ONCE.lock().unwrap_or_else(PoisonError::into_inner).insert((root.to_owned(), what, code.to_owned())) { tracing::warn!("{}", said()); }
}

fn forget_said(root: &FsPath) {
    say_anew(root);
    still_elsewhere(root, vec![]);
}

fn say_anew(root: &FsPath) {
    SAID_ONCE.lock().expect("vault said once").retain(|(said, _, _)| said != root);
}

fn status(root: &FsPath) -> VaultStatus {
    let mut state = if encrypted(root) { "locked" } else { "plain" };
    let (mut view, mut expires, mut idle) = (None, None, DEFAULT_IDLE);
    if view_goes(root) { state = "locking"; } else if let Some(held_session) = held(root) {
        let mut session = entered(&held_session);
        if session.mount.reconcile().is_err() || !in_place(root) { mark_closing(&mut session); }
        idle = session.idle;
        // Only removing the fully closed session acknowledges lock. A native volume can
        // lose its path while its exact image/key or an old handle still needs cleanup.
        state = "locking";
        if session.mount.is_mounted().unwrap_or(false) {
            state = if session.closing || expired(&session) { "locking" } else { "unlocked" };
            if state == "unlocked" { view = Some(session.mount.view().to_owned()); }
            let idle_at = (session.idle > 0).then(|| session.active_ms.saturating_add(milliseconds(session.idle)));
            // Work in progress defers the maximum until it ends.
            let max_at = (session.maximum > 0 && session.timer.held() != Hold::Working).then(|| session.began_ms.saturating_add(milliseconds(session.maximum)));
            expires = match (idle_at, max_at) { (Some(a), Some(b)) => Some(a.min(b)), (a,b) => a.or(b) };
        }
    }
    let left = state == "locked" && !left_open(root).is_empty();
    if left { state = "locking"; }
    // An open project is open, whatever its last storage change left (`kept`).
    let unfinished = receipt_path(root).exists() && (converting(root) || !matches!(state, "locking" | "locked" | "unlocked"));
    if unfinished || state == "locked" && !all_encrypted(root) {
        state = "storage_update_required";
        view = None;
        expires = None;
    }
    let (holding, held_by) = match state {
        "locking" if left => (LEFT, String::new()),
        "locking" if holding_now(root).0 == OWN => (OWN, String::new()),
        "locking" => holding_now(root),
        _ => Default::default(),
    };
    let next = match (state, holding) {
        ("locked" | "storage_update_required", _) => vec!["cozy vault unlock".into()],
        // Its runs, which the lock ended, are still finishing: nothing to do but wait (cl-1130).
        ("locking", RUNS) => vec!["wait: it locks once its runs have ended".into()],
        ("locking", VIEW) => vec!["wait: it locks once its files are closed".into()],
        ("locking", OWN) => vec!["wait: Cozy ends what it still does in the project, then it locks".into()],
        ("locking", LEFT) => vec!["cozy vault lock".into()],
        ("locking", FILES) if !held_by.is_empty() => vec![format!("close {held_by}, then lock again")],
        ("locking", _) => LOCK_NEXT.lock().expect("lock next").get(root).cloned()
            .unwrap_or_else(|| vec!["close applications using the project, then lock again".into()]),
        _ => vec![],
    };
    let elsewhere = view.as_ref().and_then(|_| ELSEWHERE.lock().expect("elsewhere").get(root).cloned()).unwrap_or_default();
    let kept = kept_copies(root).into_iter().chain(view.iter().flat_map(|view| damaged_logs(view))).chain(elsewhere).collect();
    VaultStatus { encrypted: encrypted(root), state: state.into(), path: root.to_owned(), view, expires_at_ms: expires, idle_timeout_s: idle, next, holding: if holding == OWN { VIEW } else { holding }.into(), held_by, kept, joined: vec![] }
}

fn milliseconds(seconds: u64) -> i64 { i64::try_from(seconds).unwrap_or(i64::MAX).saturating_mul(1000) }

fn expired(session: &Session) -> bool { session.timer.expired() }

/// Its view can no longer be opened: a lock revoked it, its clocks ran out, or its mount is gone. The sweeper locks it.
fn lapsed(session: &Session) -> bool { session.closing || expired(session) || !mounted(session) }

/// Whether its view is still mounted. A mount state it cannot read is mounted: a live session never lapses on a failed
/// read (a lock then ended its work and refused, e2e 43700377280). The health record says it happened, at most once a minute.
fn mounted(session: &Session) -> bool {
    session.mount.is_mounted().unwrap_or_else(|_| {
        static SAID: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let mut said = SAID.lock().expect("mount reads");
        if !said.is_some_and(|at| at.elapsed() < Duration::from_secs(60)) {
            *said = Some(std::time::Instant::now());
            crate::health::service_health(crate::health::HealthEvent::MountUnread);
        }
        true
    })
}

/// How long an encrypted project stays open. An open one's change only by somebody naming others: whatever opens it once more while it's
/// open (its passphrase entered again, a mount that died, another key) goes on with its own ([`Times::of`]).
#[derive(Clone, Copy)]
struct Times {
    idle: u64,
    maximum: u64,
    /// Since when `maximum` counts. None: from its opening now.
    began_ms: Option<i64>,
}

impl Times {
    /// Those `ask` names, else those of its `session`, else the usual ones. An unnamed maximum counts on while the session is open.
    fn of(session: Option<&Session>, ask: &VaultAsk) -> Self {
        Self {
            idle: ask.idle_timeout_s.or(session.map(|session| session.idle)).unwrap_or(DEFAULT_IDLE),
            maximum: ask.max_duration_s.or(session.map(|session| session.maximum)).unwrap_or(0),
            began_ms: session.filter(|session| ask.max_duration_s.is_none() && !session.closing && !expired(session)).map(|session| session.began_ms),
        }
    }

    /// Its maximum has passed.
    fn over(&self) -> bool {
        self.maximum > 0 && self.began_ms.is_some_and(|began| began.saturating_add(milliseconds(self.maximum)) <= super::now_ms())
    }

    fn timer(&self, now_ms: i64) -> SessionTimer {
        SessionTimer::restore(
            SessionPolicy { idle_seconds: (self.idle > 0).then_some(self.idle), maximum_seconds: (self.maximum > 0).then_some(self.maximum) },
            ms_to_system_time(self.began_ms.unwrap_or(now_ms)),
            ms_to_system_time(now_ms),
        )
    }
}

/// A new project's.
const NEW: Times = Times { idle: DEFAULT_IDLE, maximum: 0, began_ms: None };

#[cfg(test)]
fn timer(idle: u64, maximum: u64) -> SessionTimer {
    Times { idle, maximum, began_ms: None }.timer(super::now_ms())
}

/// Zeroizes any remaining `passphrase` or `recovery_secret` in a `VaultAsk` on drop by moving
/// them through `SecretString`, covering early errors and rejected/duplicate requests.
pub(super) struct ScrubAsk(pub(super) VaultAsk);

impl std::ops::Deref for ScrubAsk {
    type Target = VaultAsk;
    fn deref(&self) -> &Self::Target { &self.0 }
}

impl std::ops::DerefMut for ScrubAsk {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.0 }
}

impl Drop for ScrubAsk {
    fn drop(&mut self) {
        drop(self.0.passphrase.take().map(SecretString::from));
        drop(self.0.recovery_secret.take().map(SecretString::from));
    }
}

/// The first step of whatever opens, makes or fetches an encrypted project, before anything of it is in this process's memory: none of
/// cozy's goes to swap from now on, where the system lets that be set (`cozy doctor` says whether it does).
pub(super) fn stay_in_ram() {
    if let Err(why) = platform::contain::stay_in_ram() {
        tracing::debug!("memory may go to swap: {why}");
    }
}

/// What opens an encrypted project, as it was sent. The only way from a request's text to a key.
pub(super) fn secret(text: String) -> SecretString {
    stay_in_ram();
    SecretString::from(text)
}

fn credential(ask: &mut VaultAsk) -> Result<Credential, Error> {
    let pass = ask.passphrase.take().map(|s| (!s.is_empty(), secret(s)));
    let recovery = ask.recovery_secret.take().map(|s| (!s.is_empty(), secret(s)));
    match (pass, recovery) {
        (Some((true, pass)), None) => Ok(Credential::Passphrase(pass)),
        (None, Some((true, recovery))) => Ok(Credential::Recovery(recovery)),
        _ => Err(Error::new(Kind::Usage, "vault_credential", "supply exactly one passphrase or recovery secret")),
    }
}

fn new_passphrase(ask: &mut VaultAsk) -> Result<SecretString, Error> {
    match ask.passphrase.take().map(|s| (!s.is_empty(), secret(s))) {
        Some((true, pass)) => Ok(pass),
        _ => Err(Error::new(Kind::Usage, "vault_credential", "a new passphrase is required")),
    }
}

/// The folder in `root` for its views, if it's there. With no mark in it whose it is, it's Cozy's: a copying can miss that file.
fn runtime_base(root: &FsPath) -> Result<Option<PathBuf>, Error> {
    let base = root.join(RUNTIME_DIR);
    match fs::symlink_metadata(&base) {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => match fs::read(base.join("owner")) {
            Ok(mark) if mark == RUNTIME_MARKER => {}
            Ok(_) => return Err(error("vault_runtime", "the reserved project runtime directory belongs to another writer")),
            Err(why) if why.kind() == std::io::ErrorKind::NotFound => {
                platform::durable::protect_own_dir(&base).map_err(provider)?;
                platform::durable::replace(&base.join("owner"), RUNTIME_MARKER, 0o600).map_err(provider)?;
            }
            Err(why) => return Err(io(why)),
        },
        Ok(_) => return Err(error("vault_runtime", "the project runtime must be an owned directory")),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(why) => return Err(io(why)),
    }
    Ok(Some(base))
}

/// A new folder for a view of the project at `root`, in its own folder: the lock of what serves the view, and where that is ([`AT`]).
/// The view itself is outside, so the project's folder holds nothing readable however it's copied. The marker prevents adopting an
/// unrelated user directory.
fn project_runtime(api: &Api, root: &FsPath) -> Result<PathBuf, Error> {
    if runtime_base(root)?.is_none() { fs::create_dir(root.join(RUNTIME_DIR)).map_err(io)?; }
    let base = runtime_base(root)?.ok_or_else(|| error("vault_runtime", "the project's runtime directory went away"))?;
    let name = fresh();
    let runtime = base.join(&name);
    fs::create_dir(&runtime).map_err(io)?;
    platform::durable::set_mode(&runtime, 0o700).map_err(provider)?;
    // A drive letter is outside as it is.
    if cfg!(unix) {
        let outside = api.machines.hubs.home().vault_views().map_err(provider)?.join(format!("{}-{name}{}", this_boot(), mark(&runtime)?));
        fs::create_dir(&outside).map_err(io)?;
        platform::durable::set_mode(&outside, 0o700).map_err(provider)?;
        fs::write(runtime.join(AT), serde_json::to_vec(&outside).map_err(|why| error("vault_runtime", why))?).map_err(io)?;
    }
    Ok(runtime)
}

/// In a view's runtime folder: the folder outside the project that it's mounted in. It names nothing but that.
const AT: &str = "at";

/// What the folder outside is called after, so that a copy of the project's folder, which has the same runtime folder, doesn't take the
/// original's view for its own.
fn mark(runtime: &FsPath) -> Result<String, Error> { let [dev, ino] = directory_id(runtime)?; Ok(format!("-{dev:x}-{ino:x}")) }

fn this_boot() -> String { platform::process::boot_id().unwrap_or_default().chars().filter(char::is_ascii_alphanumeric).take(8).collect() }

/// Where the view of `runtime` is mounted outside the project. None if an earlier build has it in `runtime` itself, or it's a copy's.
fn outside(runtime: &FsPath) -> Option<PathBuf> {
    let at: PathBuf = serde_json::from_slice(&read_record(&runtime.join(AT))?).ok()?;
    (up(&at).ends_with(platform::paths::VAULT_VIEWS) && at.to_str()?.ends_with(&mark(runtime).ok()?)).then_some(at)
}

fn view_path(runtime: &FsPath) -> Result<PathBuf, Error> { project_mount::view_path(outside(runtime).as_deref().unwrap_or(runtime)).map_err(provider) }

/// Closes the folder `outside` once its view has ended. It stays there, so that a program that goes on saving can't make the view's path
/// again, until the computer has restarted ([`sweep_views`]).
fn close_outside(outside: &FsPath) -> Result<(), Error> {
    if project_mount::mounted(&outside.join("view")).unwrap_or(false) { return Err(io(std::io::ErrorKind::ResourceBusy.into())); }
    if exists(outside)? { platform::durable::set_mode(outside, 0).map_err(provider)?; }
    Ok(())
}

/// Before anything opens a project, closes the folders of views that ended with a stopped Calcifer. A closed one goes once the computer has
/// restarted: until then a program that saved there may still run. What is still mounted is left to [`adopt_live`].
pub(crate) fn sweep_views(home: &platform::paths::Home) {
    let (views, boot) = match home.vault_views() { Ok(views) => (views, this_boot()), Err(e) => return tracing::warn!("a stopped Calcifer's views can't be looked for: {e}") };
    for entry in fs::read_dir(views).into_iter().flatten().flatten() {
        let (outside, before) = (entry.path(), !boot.is_empty() && !entry.file_name().to_string_lossy().starts_with(&boot));
        let swept = if before { remove_outside(&outside).map_err(io) } else if on_table(&outside.join("view")) { Ok(()) } else { close_outside(&outside) };
        if let Err(e) = swept { tracing::warn!("the folder of a view that has ended stays: {}", e.code); }
    }
}

fn remove_outside(outside: &FsPath) -> std::io::Result<()> {
    platform::durable::set_mode(outside, 0o700).map_err(std::io::Error::other)?;
    match fs::remove_dir(outside.join("view")) { Err(why) if why.kind() != std::io::ErrorKind::NotFound => Err(why), _ => fs::remove_dir(outside) }
}

/// In an owed view's runtime folder (cl-1064): its sealed mount point stays until the machine that didn't answer has done the
/// clean-up a lock owes it, so nothing that machine still runs can write plaintext where the view was.
const OWED_MARK: &str = "owed";

/// An owed view's runtime folder once its machine did the clean-up (cl-1064): its mark and sealed mount point go.
pub(crate) fn retire_owed_view(folder: &FsPath, view: &FsPath) -> Result<(), Error> {
    let same = |left: &FsPath, right: &FsPath| left == right || platform::durable::canonical(left).ok().zip(platform::durable::canonical(right).ok()).is_some_and(|(left, right)| left == right);
    let runtimes = fs::read_dir(folder.join(RUNTIME_DIR)).into_iter().flatten().flatten().map(|entry| entry.path());
    let Some(runtime) = runtimes.into_iter().find(|runtime| view_path(runtime).is_ok_and(|at| same(&at, view))) else {
        return if view.exists() { Err(error("vault_runtime", "an owed view isn't its project's")) } else { Ok(()) };
    };
    match fs::remove_file(runtime.join(OWED_MARK)) {
        Ok(()) => {}
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {}
        Err(why) => return Err(io(why)),
    }
    retire_runtime(&runtime)
}

fn retire_runtime(runtime: &FsPath) -> Result<(), Error> {
    if let Some(outside) = outside(runtime) { close_outside(&outside)?; }
    for file in ["supervisor.lock", "supervisor.lock.holder", AT] {
        match fs::remove_file(runtime.join(file)) {
            Ok(()) => {}
            Err(why) if why.kind() == std::io::ErrorKind::NotFound => {}
            Err(why) => return Err(io(why)),
        }
    }
    #[cfg(not(windows))]
    match fs::remove_dir(runtime.join("view")) {
        Ok(()) => {},
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {},
        Err(why) => return Err(io(why)),
    }
    match fs::remove_dir(runtime) {
        Ok(()) => Ok(()),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(why) => Err(io(why)),
    }
}

/// A project with no session holds no key or live view unless a detached mount supervisor still
/// owns it exclusively (`supervisor.lock`). Skip live detached supervisors; detach and retire any
/// genuinely orphaned views left behind by dead providers.
fn retire_orphaned_views(root: &FsPath) -> Result<(), Error> {
    retire_views(root, |view| set_aside(root, view, KeptCopy::opened))
}

/// The same with nobody there to unlock it. The files of an open project that a copy brought stay then: only its keys take them in.
fn retire_empty_views(root: &FsPath) -> Result<(), Error> {
    if copied_open(root).is_empty() { retire_orphaned_views(root) } else { Ok(()) }
}

/// The files a copy of a project's folder has where the view was mounted, if it was made while the project was open.
fn copied_view(runtime: &FsPath) -> Option<PathBuf> {
    let view = project_mount::view_path(runtime).ok()?;
    if !fs::symlink_metadata(&view).is_ok_and(|meta| meta.is_dir()) { return None; }
    (!project_mount::mounted(&view).unwrap_or(true) && !emptied(&view).unwrap_or(true)).then_some(view)
}

fn retire_views(root: &FsPath, copied: impl Fn(&FsPath) -> Result<(), Error>) -> Result<(), Error> {
    let Some(base) = runtime_base(root)? else { return Ok(()) };
    for entry in fs::read_dir(&base).map_err(io)? {
        let entry = entry.map_err(io)?;
        if !entry.file_type().map_err(io)?.is_dir() { continue; }
        // An owed view stays sealed, and empty, until its machine's clean-up is paid (cl-1064), which retires it.
        let owed = entry.path().join(OWED_MARK);
        if owed.exists() {
            if copied_view(&entry.path()).is_none() { continue; }
            fs::remove_file(owed).map_err(io)?;
        }
        // A live detached supervisor holds `supervisor.lock` exclusively: never touch it!
        let lock_path = entry.path().join("supervisor.lock");
        if lock_path.exists() {
            let lock = platform::lock::LockFile::new(&lock_path);
            match lock.try_lock(platform::lock::Kind::Exclusive) {
                Ok(None) => continue,
                Ok(Some(held_lock)) => {
                    drop(held_lock);
                    let _ = fs::remove_file(&lock_path);
                }
                Err(_) => continue,
            }
        }
        let view = view_path(&entry.path())?;
        if fs::symlink_metadata(&view).is_ok_and(|meta| meta.file_type().is_symlink()) { fs::remove_file(&view).map_err(io)?; }
        project_mount::detach_stale(&view);
        // Dead, but a slow disk still keeps it there: another look removes it.
        if cfg!(unix) && project_mount::mounted(&view).unwrap_or(false) { continue; }
        if let Some(view) = copied_view(&entry.path()) { copied(&view)?; }
        retire_runtime(&entry.path())?;
    }
    Ok(())
}

/// The views of `root` that are still served without a session here: ones Calcifer couldn't take over as it started ([`adopt`]), or
/// that another home's has. What's in them can be read, so the project isn't locked. A supervisor has its lock before it mounts, so looking never takes it from one.
fn left_open(root: &FsPath) -> Vec<PathBuf> {
    if held(root).is_some() || MOUNTING.lock().expect("vault mounts").contains(root) { return vec![]; }
    fs::read_dir(root.join(RUNTIME_DIR)).into_iter().flatten().flatten().filter_map(|entry| {
        let (view, lock) = (view_path(&entry.path()).ok()?, entry.path().join("supervisor.lock"));
        (on_table(&view) && platform::lock::LockFile::new(lock).taken().unwrap_or(false)).then_some(view)
    }).collect()
}

fn on_table(view: &FsPath) -> bool {
    #[cfg(test)]
    if locking_tests::ON_TABLE.lock().unwrap().contains(view) { return true; }
    project_mount::mounted(view).unwrap_or(true)
}

/// Ends the views no session has, each once no program has a file open in it.
fn end_left_open(root: &FsPath) -> Result<(), Error> {
    let left = left_open(root);
    for view in &left {
        end_left(view).map_err(|why| match why {
            project_mount::Error::Busy(_) => {
                let open = open_in(view);
                match own_work(&open, view) {
                    Some(own) => Error::new(Kind::Conflict, "project_busy", format!("{own}.")).remedy("It ends that by itself. Lock the project again in a moment."),
                    None => Error::new(Kind::Conflict, "project_busy", format!("{} still has a file of the project open", held_by(&open, view))).remedy("Close it, then lock the project again."),
                }
            }.next("cozy vault lock"),
            other => provider(other),
        })?;
    }
    if !left.is_empty() && let Some(id) = project_id(root) { crate::events::project_vault(&id, &status(root).state); }
    Ok(())
}

fn end_left(view: &FsPath) -> project_mount::Result<()> {
    #[cfg(test)]
    if locking_tests::ENDS.lock().unwrap().contains(view) { locking_tests::ON_TABLE.lock().unwrap().remove(view); return Ok(()); }
    #[cfg(test)]
    if locking_tests::IN_USE.lock().unwrap().contains(view) { return Err(project_mount::Error::Busy(view.to_owned())); }
    project_mount::end_left(view)
}

/// The projects whose view is being opened, until their session has it.
static MOUNTING: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
struct Mounting<'a>(&'a FsPath);
impl<'a> Mounting<'a> {
    fn of(root: &'a FsPath) -> Self { MOUNTING.lock().expect("vault mounts").insert(root.to_owned()); Self(root) }
}
impl Drop for Mounting<'_> { fn drop(&mut self) { MOUNTING.lock().expect("vault mounts").remove(self.0); } }

/// An encrypted copy of a project has its id, so it isn't opened while the original is there too.
fn refuse_beside_original(api: &Api, root: &FsPath, id: &str) -> Result<(), Error> {
    if let Some(other) = super::original(api.calcifer.maintenance_store(), id, root) {
        return Err(match encrypted(&other.path) {
            true => Error::new(Kind::Conflict, "vault_project_copy", "this encrypted project's original location still exists; move it away before restoring a copy"),
            false => Error::new(Kind::Conflict, "vault_project_copy", format!("{} is known by this project's id, so the project can't be opened beside it.", other.path.display()))
                .remedy("Move that folder elsewhere, then unlock the project."),
        });
    }
    if KEY_ROOTS.lock().expect("vault project roots").get(id).is_some_and(|known| known != root && held(known).is_some()) {
        return Err(Error::new(Kind::Conflict, "vault_project_copy", "another location of this encrypted project is unlocked"));
    }
    Ok(())
}

/// The project an unlock opened. An unencrypted one, of the two its folder had, has an id of its own if its original is there too.
fn opened_as_itself(api: &Arc<Api>, root: &FsPath) -> Result<Arc<super::Project>, Error> {
    let opened = api.projects.open(api, root)?;
    if encrypted(root) && project_id(root).as_ref() != Some(&opened.id) { return Err(error("vault_identity", "the unlocked project does not match its keybag")); }
    Ok(opened)
}

fn mount(api: &Api, root: &FsPath, keybag: Keybag, secret: ProjectSecret, times: Times) -> Result<(), Error> {
    stay_in_ram();
    // With no session of it here, a view under it is a dead Calcifer's: one killed, whose service manager ended its supervisor with it
    // (systemd's KillMode), left mounted with no provider. Detached now, it outlives no later stop (e2e 44118022499). Open files that a
    // copy brought move out also where it can't open beside its original.
    if held(root).is_none() { retire_orphaned_views(root)?; }
    let _mounting = Mounting::of(root);
    super::thumbs::clear_outside(root);
    refuse_beside_original(api, root, &keybag.info().project_id)?;
    let runtime = project_runtime(api, root)?;
    let view = view_path(&runtime)?;
    let engine = Provider::discover_with(&api.machines.hubs.home().tools(), api.machines.securefs.as_deref()).map_err(unusable)?;
    let mounts_dir = api.machines.hubs.home().vault_mounts();
    platform::durable::private_dir(&mounts_dir).map_err(provider)?;
    let identity = MountIdentity::fresh();
    let mount_nonce = identity.nonce().to_owned();
    let ctl_token = Zeroizing::new(format!("{}{}", fresh(), fresh()));
    let socket_path = project_mount::control_socket_path(&mounts_dir, &mount_nonce).map_err(provider)?;
    let record_path = mounts_dir.join(format!("{mount_nonce}.json"));
    let active_ms = super::now_ms();
    let Times { idle, maximum, .. } = times;
    let began_ms = times.began_ms.unwrap_or(active_ms);
    let idle_deadline_ms = (idle > 0).then(|| active_ms.saturating_add(milliseconds(idle)));
    let hard_deadline_ms = (maximum > 0).then(|| began_ms.saturating_add(milliseconds(maximum)));
    let session_control = SessionControl {
        mount_nonce,
        runtime: runtime.clone(),
        socket_path: socket_path.clone(),
        record_path: record_path.clone(),
        ctl_token: ctl_token.clone(),
        idle_timeout_s: idle,
        idle_deadline_ms,
        hard_deadline_ms,
        systemd_scope: SYSTEMD_SCOPE.load(Ordering::Relaxed),
    };
    let took = crate::took::Took::new("vault mount");
    let mounted = secret.with_bytes(|bytes| engine.mount(&root.join(BACKING), &view, bytes, MountOptions { idle_timeout: None, read_only: false, session: Some(session_control) })).map_err(mounting)?;
    drop(took);
    let supervisor_birth = mounted.supervisor_birth().clone();
    let canonical_view = platform::durable::canonical(mounted.view()).map_err(provider)?;
    match mounted.ender() {
        Ok(ender) => { ENDERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(root.to_owned(), ender); }
        Err(e) => tracing::warn!("a project: a stop past its deadline can't end this view: {e}"),
    }
    ROOTS.lock().expect("vault roots").insert(mounted.view().to_owned(), root.to_owned());
    ROOTS.lock().expect("vault roots").insert(canonical_view.clone(), root.to_owned());
    RUNTIMES.lock().expect("vault runtimes").insert(root.to_owned(), (runtime.clone(), outside(&runtime)));
    crate::private_io::descriptor_for_mounted(&canonical_view, &keybag.info().project_id, keybag.info().generation)?;
    let worker_scope = ProjectWorkerScope::derive(&secret);
    let sync_keys = project_vault::sync::SyncKeys::derive(&secret).ok();
    if let Some(ref scope) = worker_scope {
        persist_remote_scope(&canonical_view, &keybag, scope, sync_keys.as_ref())?;
    }
    TRUSTED_KEYS.lock().expect("trusted vault recipients").insert(root.to_owned(), keybag.clone());
    KEY_ROOTS.lock().expect("vault project roots").insert(keybag.info().project_id.clone(), root.to_owned());
    // A removal or a move of its folder is a delete (cl-1124): seen at once, not at the clock's next deadline.
    // Windows needs none: a removal there ends the view with its backing, and a move is refused while it serves.
    let folder = (!cfg!(windows)).then(|| platform::watch::Watcher::new("vault-folder", &[(root, platform::watch::Writes::None)], stir)
        .inspect_err(|e| tracing::warn!("a project: its folder's removal is seen at its next deadline: {}", e.cause()))
        .ok()).flatten();
    let serving = mounted.serving();
    let session = Session {
        identity,
        mount: Box::new(LiveMount(mounted)),
        secret: Some(secret),
        worker_scope,
        sync_keys,
        unlocked_remote_scopes: BTreeMap::new(),
        keybag,
        idle,
        maximum,
        timer: times.timer(active_ms),
        active_ms,
        began_ms,
        closing: false,
        let_go: BTreeMap::new(),
        readable: Arc::new(AtomicBool::new(true)),
        runtime,
        record_path: Some(record_path),
        socket_path: Some(socket_path),
        ctl_token: Some(ctl_token),
        supervisor_birth: Some(supervisor_birth),
        last_touch: Some((Instant::now(), 0, idle_deadline_ms, hard_deadline_ms)),
        _folder: folder,
    };
    persist_mount_record(root, &session, true)?;
    SESSIONS.lock().expect("vault sessions").insert(root.to_owned(), Arc::new(Mutex::new(session)));
    forget_said(root);
    match serving {
        Ok(serving) => stir_as_they_end(serving),
        Err(e) => tracing::warn!("a project: its mount's end is seen at its next deadline: {e}"),
    }
    stir();
    Ok(())
}

/// A view ends with what serves it, and a lock waits for the last of that.
fn stir_as_they_end(serving: Vec<platform::process::Exact>) {
    let _ = std::thread::Builder::new().name("vault-mount".into()).spawn(move || for process in serving {
        let _ = process.wait();
        stir();
    });
}

/// Whether `socket_path` is a safe `.sock` path under either this home's `mounts_dir` or the
/// user's private `/tmp/cozy-vault-<euid>` fallback directory (so a tampered record can never
/// unlink an arbitrary file).
fn safe_socket_path(mounts_dir: &FsPath, socket_path: &FsPath) -> bool {
    if socket_path.extension().and_then(|e| e.to_str()) != Some("sock") {
        return false;
    }
    let Some(name) = socket_path.file_name() else {
        return false;
    };
    if FsPath::new(name).components().count() != 1 {
        return false;
    }
    let Some(parent) = socket_path.parent() else {
        return false;
    };
    let matches_mounts = parent == mounts_dir
        || platform::durable::canonical(parent)
            .ok()
            .zip(platform::durable::canonical(mounts_dir).ok())
            .is_some_and(|(a, b)| a == b);
    if matches_mounts {
        return true;
    }
    #[cfg(unix)]
    {
        let fallback = PathBuf::from(format!("/tmp/cozy-vault-{}", platform::process::effective_uid()));
        if parent == fallback {
            return true;
        }
    }
    false
}

/// Validates that `record.runtime` is a clean direct child of `<record.root>/.vault-runtime` and
/// that `record.view` is where that says.
fn valid_record_paths(record: &MountRecord) -> bool {
    let expected_base = record.root.join(RUNTIME_DIR);
    let clean_runtime = record.runtime.parent().is_some_and(|p| p == expected_base)
        && record
            .runtime
            .file_name()
            .is_some_and(|name| {
                let mut comps = FsPath::new(name).components();
                matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none()
            });
    if !clean_runtime {
        return false;
    }
    #[cfg(not(windows))]
    {
        view_path(&record.runtime).is_ok_and(|view| view == record.view)
    }
    #[cfg(windows)]
    {
        let text = record.view.as_os_str().to_string_lossy();
        let bytes = text.as_bytes();
        bytes.len() == 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && matches!(bytes[2], b'\\' | b'/')
    }
}

/// Adopts live detached vault supervisors from `<runtime_dir>/vault-mounts/*.json` at startup
/// (before Calcifer publishes readiness) and reaps dead records/sockets.
pub(crate) fn adopt_live(api: &Arc<Api>) { adopt(api, None); }

/// [`adopt_live`], or that for the project at `only`.
fn adopt(api: &Arc<Api>, only: Option<&FsPath>) {
    static ADOPTING: Mutex<()> = Mutex::new(());
    let _one = ADOPTING.lock().unwrap_or_else(PoisonError::into_inner);
    let dirs = [api.machines.hubs.home().vault_mounts()];
    let mut adopted_roots = BTreeSet::new();
    for mounts_dir in dirs {
        let mut live_nonces = BTreeSet::new();
        if let Ok(entries) = fs::read_dir(&mounts_dir) {
        let mut record_paths: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
            .collect();
        record_paths.sort();
        if !record_paths.is_empty() {
            stay_in_ram();
        }
        for record_path in record_paths {
            let raw = match fs::read(&record_path) {
                Ok(bytes) => Zeroizing::new(bytes),
                Err(_) if only.is_some() => continue,
                Err(_) => {
                    let _ = fs::remove_file(&record_path);
                    continue;
                }
            };
            if let Some(only) = only && !serde_json::from_slice::<MountRecord>(&raw).is_ok_and(|record| record.root == only) { continue; }
            let Some(record) = serde_json::from_slice::<MountRecord>(&raw).ok() else {
                drop(raw);
                let _ = fs::remove_file(&record_path);
                continue;
            };
            drop(raw);
            if record.version != MOUNT_RECORD_VERSION
                || record.mount_nonce.is_empty()
                || record.mount_nonce.len() > 64
                || !record.mount_nonce.bytes().all(|b| b.is_ascii_hexdigit())
            {
                let _ = fs::remove_file(&record_path);
                continue;
            }
            let reap_if_dead = |record: &MountRecord, record_path: &FsPath, live_nonces: &mut BTreeSet<String>| {
                // NEVER reap a record or socket while its supervisor process is still alive!
                if matches!(platform::process::Exact::open(&record.supervisor_birth), Ok(Some(_))) {
                    live_nonces.insert(record.mount_nonce.clone());
                    return;
                }
                let _ = fs::remove_file(record_path);
                if safe_socket_path(&mounts_dir, &record.socket_path) {
                    let _ = fs::remove_file(&record.socket_path);
                }
                if valid_record_paths(record) && held(&record.root).is_none() {
                    let _ = retire_empty_views(&record.root);
                }
            };
            // Its folder moved while no Calcifer ran, or an earlier build mounted it in that folder: its view ends, so it's locked.
            let is_outside = cfg!(windows) || up(up(&record.view)).ends_with(platform::paths::VAULT_VIEWS);
            if !(is_outside && in_its_place(&record.runtime)) {
                if let Ok(Some(supervisor)) = platform::process::Exact::open(&record.supervisor_birth) {
                    project_mount::detach_stale(&record.view);
                    if supervisor.wait_for(LOCK_DRAIN).unwrap_or(false) { tracing::warn!("a project: its folder moved or Cozy was updated, so its encrypted view ended"); }
                }
                if cfg!(unix) && is_outside { let _ = close_outside(up(&record.view)); }
                reap_if_dead(&record, &record_path, &mut live_nonces);
                continue;
            }
            if !valid_record_paths(&record) || !safe_socket_path(&mounts_dir, &record.socket_path) {
                reap_if_dead(&record, &record_path, &mut live_nonces);
                continue;
            }
            let Ok(keybag) = Keybag::load(&record.root.join(KEYBAG_FILE)) else {
                reap_if_dead(&record, &record_path, &mut live_nonces);
                continue;
            };
            let info = keybag.info();
            if info.project_id != record.project_id
                || info.key_id != record.key_id
                || info.generation != record.generation
            {
                reap_if_dead(&record, &record_path, &mut live_nonces);
                continue;
            }
            if adopted_roots.contains(&record.root) || held(&record.root).is_some() {
                reap_if_dead(&record, &record_path, &mut live_nonces);
                continue;
            }
            // Check process liveness BEFORE discovering the mount provider so dead mount records
            // are always reaped promptly even if the provider binary is missing or uninstalled.
            if matches!(platform::process::Exact::open(&record.supervisor_birth), Ok(None)) {
                reap_if_dead(&record, &record_path, &mut live_nonces);
                continue;
            }
            let Ok(engine) = Provider::discover_with(&api.machines.hubs.home().tools(), api.machines.securefs.as_deref()) else {
                tracing::warn!("a project: cannot discover mount provider to adopt live vault");
                live_nonces.insert(record.mount_nonce.clone());
                continue;
            };
            let mut adopt_result = None;
            let mut last_error = None;
            // Retry re-attach while the detached supervisor is live so a single transient 2 s RPC
            // miss during Calcifer startup never orphans an active vault (cl-1377).
            for attempt in 0..5 {
                let adopted = AdoptedMount {
                    backing: record.root.join(BACKING),
                    view: record.view.clone(),
                    runtime: record.runtime.clone(),
                    socket_path: record.socket_path.clone(),
                    record_path: record_path.clone(),
                    ctl_token: record.ctl_token.clone(),
                    supervisor_birth: record.supervisor_birth.clone(),
                };
                match engine.adopt(adopted) {
                    Ok(pair) => {
                        adopt_result = Some(pair);
                        break;
                    }
                    Err(error) => {
                        last_error = Some(error);
                        if !matches!(
                            platform::process::Exact::open(&record.supervisor_birth),
                            Ok(Some(_))
                        ) {
                            break;
                        }
                        if attempt < 4 {
                            std::thread::sleep(Duration::from_millis(500));
                        }
                    }
                }
            }
            let (mounted, sup_status) = match adopt_result {
                Some(pair) => pair,
                None => {
                    let error = last_error.expect("adoption error");
                    if matches!(platform::process::Exact::open(&record.supervisor_birth), Ok(Some(_))) {
                        tracing::warn!("a project: detached vault supervisor is alive but adoption failed; preserving mount record: {}", error.cause());
                        live_nonces.insert(record.mount_nonce.clone());
                    } else {
                        reap_if_dead(&record, &record_path, &mut live_nonces);
                    }
                    continue;
                }
            };
            let Ok(canonical_view) = platform::durable::canonical(mounted.view()) else {
                mounted.detach();
                live_nonces.insert(record.mount_nonce.clone());
                continue;
            };
            let (worker_scope, sync_keys, unlocked_remote_scopes) = match load_remote_scope_full(&canonical_view, &keybag) {
                Some((scope, sync, unlocked)) => (Some(scope), sync, unlocked),
                None => (None, None, BTreeMap::new()),
            };
            let effective_active_ms = if record.idle_timeout_s > 0
                && let Some(idle_dl) = sup_status.idle_deadline_ms
            {
                idle_dl
                    .saturating_sub(milliseconds(record.idle_timeout_s))
                    .max(record.active_ms)
            } else {
                record.active_ms
            };
            let restored_timer = SessionTimer::restore(
                SessionPolicy {
                    idle_seconds: (record.idle_timeout_s > 0).then_some(record.idle_timeout_s),
                    maximum_seconds: (record.max_duration_s > 0).then_some(record.max_duration_s),
                },
                ms_to_system_time(record.began_ms),
                ms_to_system_time(effective_active_ms),
            );
            if let Ok(ender) = mounted.ender() {
                ENDERS
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(record.root.clone(), ender);
            }
            ROOTS
                .lock()
                .expect("vault roots")
                .insert(mounted.view().to_owned(), record.root.clone());
            ROOTS
                .lock()
                .expect("vault roots")
                .insert(canonical_view, record.root.clone());
            RUNTIMES.lock().expect("vault runtimes").insert(record.root.clone(), (record.runtime.clone(), outside(&record.runtime)));
            TRUSTED_KEYS
                .lock()
                .expect("trusted vault recipients")
                .insert(record.root.clone(), keybag.clone());
            KEY_ROOTS
                .lock()
                .expect("vault project roots")
                .insert(record.project_id.clone(), record.root.clone());
            let folder = (!cfg!(windows))
                .then(|| {
                    platform::watch::Watcher::new(
                        "vault-folder",
                        &[(record.root.as_path(), platform::watch::Writes::None)],
                        stir,
                    )
                    .ok()
                })
                .flatten();
            let serving = mounted.serving();
            let session = Session {
                identity: MountIdentity::from_nonce(&record.mount_nonce),
                mount: Box::new(LiveMount(mounted)),
                secret: None,
                worker_scope,
                sync_keys,
                unlocked_remote_scopes,
                keybag,
                idle: record.idle_timeout_s,
                maximum: record.max_duration_s,
                timer: restored_timer,
                active_ms: effective_active_ms,
                began_ms: record.began_ms,
                closing: false,
                let_go: BTreeMap::new(),
                readable: Arc::new(AtomicBool::new(true)),
                runtime: record.runtime.clone(),
                record_path: Some(record_path),
                socket_path: Some(record.socket_path.clone()),
                ctl_token: Some(record.ctl_token.clone()),
                supervisor_birth: Some(record.supervisor_birth.clone()),
                last_touch: Some((
                    Instant::now(),
                    sup_status.held,
                    sup_status.idle_deadline_ms,
                    sup_status.hard_deadline_ms,
                )),
                _folder: folder,
            };
            SESSIONS
                .lock()
                .expect("vault sessions")
                .insert(record.root.clone(), Arc::new(Mutex::new(session)));
            forget_said(&record.root);
            // Before anything opens it: a verified storage change that a stopped Calcifer left finishes here.
            if let Err(e) = recover_conversion(&record.root) {
                tracing::warn!("a project: its last storage change isn't finished: {}", e.code);
            }
            index_encrypted(api, &record.root);
            // Rehydrate private_io::SCOPES after SESSIONS is populated so work_view resolves.
            if let Err(e) = crate::private_io::of_output(&super::landing(&record.root)) {
                tracing::warn!("a project: adopted vault execution scope not rehydrated: {}", e.code);
            }
            if let Ok(serving) = serving { stir_as_they_end(serving); }
            adopted_roots.insert(record.root);
            live_nonces.insert(record.mount_nonce);
        }
        // Reap orphan `.sock` files inside this home's vault-mounts directory.
        if only.is_none() && let Ok(entries) = fs::read_dir(&mounts_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_some_and(|ext| ext == "sock") {
                    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
                    if !live_nonces.contains(stem) {
                        let _ = fs::remove_file(&path);
                    }
                }
            }
        }
    }
    }
    if !adopted_roots.is_empty() {
        stir();
    }
}

/// The index has only the folder of the encrypted project at `root`, however far a change of it went: open, Calcifer knows it as after an
/// unlock, else by its folder alone, as after a lock.
fn index_encrypted(api: &Api, root: &FsPath) {
    let store = api.calcifer.store();
    let open = held(root).map(|session| entered(&session).keybag.info());
    let kept = match open {
        Some(info) => store.project_opened(&info.project_id, "", root, None, Some(&*info.code).filter(|code| !code.is_empty())).map(drop),
        None => store.known_in(root).and_then(|known| known.map_or(Ok(()), |id| store.project_locked(&id, root))),
    };
    if let Err(e) = kept { tracing::warn!("a project: what the index has of it isn't kept: {e}"); }
}

/// A project of the index that's encrypted and wasn't adopted at the start (its detached supervisor timed out while Calcifer was down, or
/// the machine rebooted) keeps only its folder there, as a lock leaves it (cl-984). A storage change cut off is finished or undone first:
/// only then is it known whether the project is encrypted. False when something else has the project: with `wait`, once that has ended.
pub(super) fn scrub_index(api: &Api, project: &crate::state::KnownProject, wait: bool) -> bool {
    let root = &*project.path;
    let changing = || exists(&receipt_path(root)).unwrap_or(false);
    let locked = || locked_now(root) && !project.id.starts_with(super::LOCKED);
    if held(root).is_some() || !changing() && !locked() { return true; }
    let Some(operation) = (if wait { Some(operating(root)) } else { operating_now(root) }) else { return false };
    // A stop lets go of open views without locking them: those are the next Calcifer's.
    if SHUTTING_DOWN.load(Ordering::Acquire) || held(root).is_some() { return true; }
    if changing() {
        let Some(_access) = try_transition(root) else {
            drop(operation);
            if wait { reads_ended(root); }
            return false;
        };
        let _ = recover_under_guards(&real(root), false);
    }
    if locked() {
        if let Err(e) = api.calcifer.store().project_locked(&project.id, root) { tracing::warn!("a locked project may still be listed as open: {e}"); }
        let _ = retire_empty_views(root);
    }
    true
}

/// Detaches this Calcifer process from every live vault supervisor during shutdown/restart without
/// locking, unmounting, canceling runs, or killing any detached supervisor. Serializes per session
/// under `operating(&root)`, skips any session already closing under an explicit lock, syncs
/// latest deadlines, and persists updated `MountRecord`s so the next Calcifer adopts them cleanly.
pub(crate) fn detach_all() {
    let roots: Vec<PathBuf> = SESSIONS.lock().expect("vault sessions").keys().cloned().collect();
    for root in roots {
        let _operation = operating(&root);
        let closing = held(&root).is_some_and(|session| entered(&session).closing);
        if closing {
            continue;
        }
        let Some(session) = SESSIONS.lock().expect("vault sessions").remove(&root) else {
            continue;
        };
        ENDERS.lock().unwrap_or_else(PoisonError::into_inner).remove(&root);
        forget_views(&root);
        HOLDING.lock().expect("vault holders").remove(&root);
        LOCK_NEXT.lock().expect("lock next").remove(&root);
        TRUSTED_KEYS.lock().expect("trusted vault recipients").remove(&root);
        ASKED.lock().expect("vault asks").remove(&root);
        OWED_SAID.lock().expect("owed said").remove(&root);
        let mut session = entered(&session);
        let id = session.keybag.project_id().to_owned();
        KEY_ROOTS.lock().expect("vault project roots").remove(&id);
        sync_supervisor(&root, &mut session, true);
        let placeholder: Box<dyn MountHandle> =
            Box::new(DetachedMount(session.mount.view().to_path_buf()));
        let previous = std::mem::replace(&mut session.mount, placeholder);
        session.mount = previous.detach();
        forget_said(&root);
    }
}

fn forget(api: &Arc<Api>, root: &FsPath, transition: &ProjectTransition) -> Result<(), Error> {
    forget_with(api, root, transition, true)
}

/// Whether `project` renders, cuts or moves files. Each tried, never waited on: a render's end holds `walking` while it waits for the writer.
fn going(project: &super::Project) -> bool {
    project.walking.try_lock().map_or(true, |walking| *walking) || project.moving.try_lock().is_err() || project.cutting.try_lock().is_err()
}

fn rendering() -> Error {
    Error::new(Kind::Conflict, "project_busy", "The project is rendering, cutting or transferring files.").remedy("Wait for project work to finish, then retry.").next("cozy open")
}

/// Waits for the end of a render in `root`'s project, before a transition that leaves the project open asks for it: a render ends under a read
/// of its own (`Walk::over`), which behind that transition would wait for it while it waits for the render (xs-316). One that closes it refuses
/// that read. While a run of the project is out, that takes longer than anyone waits here: it's refused at once (`forget_with`).
fn renders_end(api: &Arc<Api>, root: &FsPath) -> Result<(), Error> {
    let over = || !api.projects.now_open().iter().any(|project| project.root == root && going(project));
    if stirred_until(Instant::now() + LOCK_DRAIN, || over() || runs_out(api, root)) { Ok(()) } else { Err(rendering()) }
}

/// [`forget`], `snapshot` when what's next reads its files as they are (a conversion, a lock): project.db's WAL checkpointed into it.
/// A folder moved whole (cl-1097) takes its WAL with it, and waits on no reader for that. What it waits for, under the transition and
/// up to its bound, is what the gate's invariant names: the project's tools, which it ends and awaits by their exits; a render walking,
/// a move or a cut, each ending once it next asks for the project (a closing transition refuses it) and saying so (`work_ended`); and
/// the database's uses in flight (`Folder::close_connections`). A request is never waited for: one holds the project only while it
/// holds a read, which the transition waited for already. Unsettled runs are a hold of their own (`RUNS`): refused, and the sweeper
/// finishes once they settle.
fn forget_with(api: &Arc<Api>, root: &FsPath, transition: &ProjectTransition, snapshot: bool) -> Result<(), Error> {
    let available = !encrypted(root) || held(root).is_some_and(|session| entered(&session).mount.is_mounted().unwrap_or(false));
    let closing = held(root).is_some_and(|session| entered(&session).closing);
    for project in api.projects.now_open().iter().filter(|project| project.root == root) {
        let store = api.projects.transition_store(api, &project.id, transition)?;
        if !store.unsettled().map_err(|_| error("project_journal", "the project journal could not be checked"))?.is_empty()
            || !store.unsettled_here().map_err(|_| error("project_journal", "the project journal could not be checked"))?.is_empty()
            || api.calcifer.settling_into(&project.id).is_some()
            // A finished call's outputs still being saved into it (cl-1060). Not one that begins as its view closes: `close` stopped those
            // before, and this one has nothing open there and gets no turn. Often it owes nothing (cl-1765).
            || !closing && api.calcifer.exporting_into(&project.id).is_some()
        {
            holds(root, RUNS);
            return Err(Error::new(Kind::Conflict, "project_busy", "the project's work is still stopping; retry after it settles"));
        }
    }
    // An upload keeps its file open in the view past the read it let go of. A closing transition refuses that upload's next read, which
    // ends it: it awaits that end. One that leaves the project open would let it go on into a view it replaced: it refuses.
    if transition.closes {
        if !stirred_until(transition.until, || !uploads_going(root)) {
            return Err(Error::new(Kind::Conflict, "project_busy", "an upload into the project is still ending; retry after it stops"));
        }
    } else if uploads_going(root) {
        return Err(Error::new(Kind::Conflict, "project_busy", "an upload into the project is going; retry after it finishes"));
    }
    let projects: Vec<_> = api.projects.now_open().into_iter().filter(|project| project.root == root).collect();
    if !stirred_until(transition.until, || !projects.iter().any(|project| going(project))) {
        return Err(rendering());
    }
    // A project its last reader let go of a moment ago closes its connections on a thread of its own: those uses end first.
    if !stirred_until(transition.until, || !super::folder::closing(root)) {
        return Err(Error::new(Kind::Conflict, "project_busy", "Cozy is still closing the project's database; retry in a moment"));
    }
    for project in projects {
        if let Ok(mut model) = project.model.try_lock() { *model = None; }
        // What streams were told of it, let go of if no one is telling them now; a closed project is read anew either way.
        if let Ok(mut told) = project.told.try_lock() { *told = None; }
        crate::events::release_project_readers(&project.id);
        project.folder.close_connections(available && snapshot, transition.until)?;
        api.projects.open.lock().expect("projects lock").remove(&project.id);
        crate::events::project_closed(&project.id);
    }
    if available && snapshot {
        // A vault may have no retained Project/Folder reader at all. Still checkpoint it before
        // a read-only source mount: immutable SQLite must never ignore committed WAL frames.
        let source = if encrypted(root) { work_view(root)? } else { root.to_owned() };
        let conn = super::db::connect(&source.join(super::db::DB), false)?;
        let busy: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0))
            .map_err(|e| error("vault_database", format!("checkpoint project before storage transition: {e}")))?;
        // Every reader of Calcifer's has closed: one outside it holds the WAL, and can't be waited for.
        if busy != 0 {
            once(root, "checkpoint", "busy", || "a database reader outside Cozy keeps a project.db from being checkpointed".into());
            return Err(Error::new(Kind::Conflict, "project_busy", "a database reader is preventing its verified storage snapshot").cause(READ_ELSEWHERE));
        }
    }
    Ok(())
}

fn mark_closing(session: &mut Session) {
    let changed = !session.closing;
    session.closing = true;
    revoke(&session.readable);
    if changed {
        crate::events::project_vault(session.keybag.project_id(), "locking");
        stir();
    }
}

/// The pages showing the project at `root` send what they typed of it, before it closes: how many didn't answer `within`.
fn save_first(root: &FsPath, within: Duration) -> usize {
    let Some(id) = project_id(root).or_else(|| plain_project_id(root)) else { return 0 };
    tokio::runtime::Handle::current().block_on(crate::events::save_first(&[id], within))
}

/// A run's driver still writing into the project, as a deadline's or an explicit lock waits on it (cl-1060): what saves its outputs was
/// stopped (`close`). It names no run and no project: this refusal is logged, outside the project.
fn saving(api: &Arc<Api>, root: &FsPath) -> Option<Error> {
    let id = project_id(root).or_else(|| {
        let projects = api.projects.now_open();
        projects.iter().find(|project| project.root == root).map(|project| project.id.clone())
    })?;
    api.calcifer.settling_into(&id)?;
    holds(root, RUNS);
    Some(Error::new(Kind::Conflict, "project_busy", "a run is still writing into the project; it locks once that's done"))
}

/// Stops active exporters for the project before a lock or storage change closes its view
/// (`cl-1374` §6): no silence timer (`EXPORT_SILENCE`/`LOCAL_STILL`), no `drop_partials`, and no
/// `output_not_saved` failure. Any write batch in flight drains when the lock takes its exclusive
/// project transition gate; both local and remote outputs remain owed and resume from their
/// `.part`/`.held` files (and `.vault-machine/objects` on local) at the next unlock.
fn stop_saves(api: &Arc<Api>, root: &FsPath) -> Result<(Vec<String>, Vec<String>), Error> {
    stop_saves_while(api, root, || true, false)
}

fn stop_saves_while(
    api: &Arc<Api>,
    root: &FsPath,
    keep_going: impl Fn() -> bool,
    acquire_lock: bool,
) -> Result<(Vec<String>, Vec<String>), Error> {
    let journal = |_: crate::store::StoreError| error("project_journal", "the project journal could not be checked");
    let projects = api.projects.now_open();
    let Some(project) = projects.iter().find(|project| project.root == root).cloned() else {
        return Ok((vec![], vec![]));
    };
    let owner = super::RunOwner::of(&project, &api.calcifer);
    if !keep_going() {
        return Ok((vec![], vec![]));
    }
    let _operation = acquire_lock.then(|| operating(root));
    if !keep_going() {
        return Ok((vec![], vec![]));
    }
    let owed = {
        let store = owner.store().map_err(journal)?;
        store.exports_owed().map_err(journal)?
    };
    if owed.is_empty() {
        return Ok((vec![], vec![]));
    }
    let ids: Vec<crate::RunId> = owed.iter().map(|(id, _)| id.clone()).collect();
    api.calcifer.end_exports_of(&ids);
    let store = owner.store().map_err(journal)?;
    let mut deferred = vec![];
    for (id, number) in owed {
        let Ok(Some(_row)) = store.run(id.as_str()) else { continue };
        let items = store.outputs_to_export(id.as_str()).unwrap_or_default();
        if items.is_empty() {
            continue;
        }
        // Both local and remote outputs remain owed across the lock (cl-1374 §6) without deleting
        // `.part`/`.held` or failing runs `output_not_saved`.
        deferred.push(format!("{}-{number}", project.key()));
    }
    Ok((vec![], deferred))
}

/// Every unlocked vault's pages send what they typed, before a stop closes them all.
pub(crate) async fn save_open() {
    // `project_id` takes SESSIONS itself: the roots are read first.
    let roots: Vec<PathBuf> = SESSIONS.lock().expect("vault sessions").keys().cloned().collect();
    let ids: Vec<String> = roots.iter().filter_map(|root| project_id(root)).collect();
    let unanswered = crate::events::save_first(&ids, LOCK_DRAIN).await;
    if unanswered > 0 { tracing::warn!("stopping: {unanswered} page(s) didn't say they sent what was typed in {} s", LOCK_DRAIN.as_secs()); }
}

/// What a lock says when `local` didn't answer it (cl-1064).
const OWED_LINE: &str = "locked; local didn't answer, so its clean-up for this project runs when it next answers";
/// What it says when a run on this computer hadn't stopped yet.
const LEFT_LINE: &str = "locked; a run on this computer was in the middle of a step, so it was canceled and ends there by itself";
/// What each project's last lock said of it, for the lock's answer.
static OWED_SAID: LazyLock<Mutex<BTreeMap<PathBuf, String>>> = LazyLock::new(Mutex::default);

fn unanswered_seal() -> Error {
    Error::new(Kind::Unavailable, "private_storage_unavailable", "local didn't answer to close the project's execution storage; retry once it answers")
        .next("cozy machine show local")
}

/// A lock's runs of the project on a `local` that doesn't answer (cl-1064): settled here as canceled. Whether it didn't answer.
/// Its journal is read only for a project with runs going. Under the lock's own transition (`close`) the journal is read and written
/// through it, as any other read of it by the transition's holder would wait on itself (cl-1259); outside it, its reads wait their turn
/// on the project.
fn settle_unanswered(api: &Arc<Api>, root: &FsPath, transition: Option<&ProjectTransition>) -> Result<bool, Error> {
    let Some(id) = project_id(root).filter(|_| encrypted(root)) else { return Ok(false) };
    if !api.calcifer.has_runs(&id) {
        return Ok(false);
    }
    // Asked only for a run there: one that's stopped takes seconds to be sure of.
    let answers = || tokio::runtime::Handle::current().block_on(api.machines.answers("local"));
    if let Some(transition) = transition {
        let store = api.projects.transition_store(api, &id, transition)?;
        if !api.calcifer.unsettled_on_sealing(&store, "local").map_err(refused("run_cancel", "the project's work could not be read"))? || answers() {
            return Ok(false);
        }
        let settled = api.calcifer.cancel_unanswered_sealing(&store, "local").map_err(refused("run_cancel", "the project's work could not be cancelled"))?;
        return Ok(!settled.is_empty());
    }
    if !api.calcifer.unsettled_on(&id, "local").map_err(refused("run_cancel", "the project's work could not be read"))? || answers() {
        return Ok(false);
    }
    api.calcifer.cancel_unanswered_for_lock(&id, "local", |_| true).map_err(refused("run_cancel", "the project's work could not be cancelled"))?;
    Ok(true)
}

/// A lock's runs that haven't settled yet settle here as canceled: the view waits for no machine. Another machine hears of it as its
/// scope is locked there, or closes the project by itself (`Machines::lock_project_scopes`); `local` is owed it, as one that doesn't
/// answer. `ahead`: only its rewrites made ahead that stand in line.
fn settle_here(api: &Arc<Api>, root: &FsPath, ahead: bool) -> Result<(), Error> {
    let which = |row: &crate::store::RunRow| !ahead || api.calcifer.rewrite_in_line(row);
    let Some(id) = project_id(root).filter(|_| encrypted(root)) else { return Ok(()) };
    let mut going = api.calcifer.unsettled_by_machine(&id, which).map_err(refused("run_cancel", "the project's work could not be read"))?;
    // Only Linux says whose file is open in the view, so elsewhere it isn't taken from under a run here.
    if !cfg!(target_os = "linux") { going.remove("local"); }
    for (machine, runs) in going {
        if let Some(session) = held(root) { entered(&session).let_go.entry(api.calcifer.machine_name_now(&machine)).or_default().extend(runs); }
        api.calcifer.cancel_unanswered_for_lock(&id, &machine, which).map_err(refused("run_cancel", "the project's work could not be cancelled"))?;
    }
    Ok(())
}

/// `work` of a lock, and once more after a moment if the disk refuses what it saves: one that does so only just then costs no result.
fn tried_again<T>(work: impl Fn() -> Result<T, Error>) -> Result<T, Error> {
    match work() {
        Err(why) if why.code == super::folder::DISK_FAILED => {
            std::thread::sleep(DISK_AGAIN);
            work()
        }
        done => done,
    }
}

/// `root`'s work ends though its database can't take that down (cl-1733): its machines are told now, and it ends there as the project opens
/// next. The runs, and what's to be said if only this Calcifer knows.
fn end_unrecorded(api: &Arc<Api>, root: &FsPath) -> (Vec<u64>, Option<String>) {
    let Some(id) = project_id(root).or_else(|| plain_project_id(root)) else { return (vec![], None) };
    // One that doesn't answer now hears of it as its scope is locked there.
    if let (Ok(going), Some(session)) = (api.calcifer.unsettled_by_machine(&id, |_| true), held(root)) {
        let going = going.into_iter().map(|(machine, runs)| (api.calcifer.machine_name_now(&machine), runs));
        entered(&session).let_go.extend(going);
    }
    let told = async { tokio::time::timeout(FORCE_ASK, api.calcifer.end_unrecorded(&id)).await };
    match tokio::runtime::Handle::current().block_on(told) {
        Ok(Ok((ended, true))) => (ended, None),
        Ok(Ok((ended, false))) => (ended, Some(UNKEPT.into())),
        Ok(Err(_)) => { tracing::warn!("a project: its lock couldn't read all its work"); (vec![], None) }
        // A machine that doesn't answer now: noted already.
        Err(_) => (vec![], None),
    }
}

/// What a lock says if neither the project nor Calcifer could write down that it ended the project's work.
const UNKEPT: &str = "The disk refuses to save that this lock ended the project's renders. If Cozy is closed before you unlock the project again, they may go on then.";

/// `root` locks though its disk refuses that its work ended (cl-1733). As at any lock, another program with a file open in it is no reason
/// to cut that off: it's named, and the lock is forced after `LOCK_FORCE`.
fn lock_unrecorded(api: &Arc<Api>, root: &FsPath) -> Result<VaultChanged, Error> {
    let (ended, owed) = end_unrecorded(api, root);
    free_of_others(api, root, false)?;
    force_close(api, root, "it locks though its disk refuses to take down that its work ended");
    Ok(VaultChanged { vault: status(root), recovery_secret: None, ended, skipped_files: vec![], unsaved: vec![], deferred: vec![], owed, unfinished: None, stale_copies: vec![] })
}

/// What `root`'s last lock says of a machine that didn't answer it, once.
fn owed_said(root: &FsPath) -> Option<String> {
    OWED_SAID.lock().expect("owed said").remove(root)
}

/// What a close said for an answer that no one asked for (a deadline's lock, Calcifer's stop) goes: a later answer of the
/// project's never says it.
fn unsaid(root: &FsPath) {
    owed_said(root);
}

fn close(api: &Arc<Api>, root: &FsPath, transition: &ProjectTransition) -> Result<(), Error> {
    // Under the project's exclusive transition (every in-flight write batch already drained):
    // stop any newly-started exporter for this project, leaving its outputs owed (`cl-1374` §6).
    if let Some(id) = project_id(root).or_else(|| {
        let projects = api.projects.now_open();
        projects.iter().find(|project| project.root == root).map(|project| project.id.clone())
    }) {
        api.calcifer.stop_project_exports(&id);
    }
    if let Some(error) = saving(api, root) { return Err(error); }
    if let Some(held_session) = held(root) {
        let mut session = entered(&held_session);
        mark_closing(&mut session);
    }
    vault_operation::revoke(root);
    close_marked(api, root, transition)
}

/// Its view unmounted. One that's in use while no program has a file open in it any more was let go of since (cl-1888): tried again as long as that's so,
/// at most `until`. In use still, who had it open is said with it: seen in one look, as in a second one it may be let go of.
fn unmounted(session: &mut Session, until: Instant) -> Result<(), (project_mount::Error, Vec<InUse>)> {
    loop {
        match session.mount.try_unmount() {
            Err(project_mount::Error::Busy(view)) => {
                let open = open_in(&view);
                if !cfg!(target_os = "linux") || Instant::now() >= until || !open.is_empty() { return Err((project_mount::Error::Busy(view), open)); }
                std::thread::sleep(Duration::from_millis(20));
            }
            ended => return ended.map_err(|why| (why, vec![])),
        }
    }
}

/// Another program with a file open in the project's view keeps it from locking, however the view would end: what that hasn't saved is never
/// lost for a lock. Whether this computer's machine is `silent` too is said with it.
fn free_of_others(api: &Api, root: &FsPath, silent: bool) -> Result<(), Error> {
    let Some(view) = held(root).filter(|_| encrypted(root)).map(|session| entered(&session).mount.view().to_owned()) else { return Ok(()) };
    let others = others_using(&view);
    if others.is_empty() { return Ok(()); }
    let silent = silent || (api.machines.local.running() && !tokio::runtime::Handle::current().block_on(api.machines.answers("local")));
    let by = others.join(", ");
    holds_by(root, FILES, by.clone());
    let silent = if silent { ", and this computer's machine doesn't answer" } else { "" };
    Err(Error::new(Kind::Conflict, "project_busy", format!("{by} still has a file of the project open{silent}.")).remedy("Close it, then try again."))
}

/// Why a project's database couldn't be closed: something other than this Calcifer reads it.
pub(super) const READ_ELSEWHERE: &str = "database_read_elsewhere";

/// That lock's refusal, in place of `error`: it names the program, or says that Cozy can't see it, as over any other file. Only another `cozy` ends its
/// read by itself.
fn read_elsewhere(api: &Api, root: &FsPath, silent: bool, error: Error) -> Error {
    let Some(view) = held(root).filter(|_| encrypted(root)).map(|session| entered(&session).mount.view().to_owned()) else { return error };
    if let Err(named) = free_of_others(api, root, silent) { return named.cause(READ_ELSEWHERE); }
    let database = view.join(super::db::DB).to_string_lossy().into_owned();
    let open: Vec<InUse> = open_in(&view).into_iter()
        .filter(|(pid, _, open)| *pid != std::process::id() && open.iter().any(|to| to.to_string_lossy().starts_with(&database))).collect();
    if let Some(own) = own_work(&open, &view) {
        holds_by(root, OWN, own.clone());
        return Error::new(Kind::Conflict, "project_busy", format!("{own}.")).remedy("It ends that by itself. Try again in a moment.");
    }
    let by = held_by(&open, &view);
    holds_by(root, FILES, by.clone());
    Error::new(Kind::Conflict, "project_busy", format!("{by} still has a file of the project open")).cause(READ_ELSEWHERE).remedy("Close it, then try again.")
}

fn close_marked(api: &Arc<Api>, root: &FsPath, transition: &ProjectTransition) -> Result<(), Error> {
    // A lock never waits on a machine that doesn't answer (cl-1064): the project's runs on local settle here as the lock ends them,
    // and what local ran in its view is owed a clean-up for when it answers.
    let unanswered = settle_unanswered(api, root, Some(transition))?;
    // Existing accepted work may drain while the key is retained, but no new viewing stream can read it.
    // It also locks while the disk refuses what it saved last: whoever opens it next takes from its log what is there.
    forget(api, root, transition).or_else(|error| match error.code == super::folder::DISK_FAILED || stays_shut(api, root, &error) {
        true => forget_with(api, root, transition, false),
        false if error.cause.as_deref() == Some(READ_ELSEWHERE) => Err(read_elsewhere(api, root, unanswered, error)),
        // Another program with a file open there is named at once, whatever of Cozy's own goes on as well.
        false if error.code == "project_busy" && holding_now(root).0 != RUNS => Err(free_of_others(api, root, unanswered).err().unwrap_or(error)),
        false => Err(error),
    })?;
    // Its view gone already, there's nothing to ask its machine: what that has of it is cleaned up as for one that doesn't answer.
    let gone = held(root).is_some_and(|session| entered(&session).mount.is_mounted().is_ok_and(|mounted| !mounted));
    if !gone && let Err(used) = free_of_others(api, root, unanswered) {
        // What it ended is over, so the next try asks nothing more of the project.
        if let Some(id) = project_id(root) { api.calcifer.retire_project(&id); }
        return Err(used);
    }
    let left_running = held(root).is_some_and(|session| entered(&session).let_go.contains_key("local"));
    let sealed = match unanswered || gone || left_running {
        true => match (crate::private_io::let_go(root), held(root)) {
            // Nothing in a view that's gone says where it was.
            (crate::private_io::Sealed::Closed, Some(session)) if gone => crate::private_io::Sealed::Owed(entered(&session).mount.view().to_owned()),
            (sealed, _) => sealed,
        },
        false => tokio::runtime::Handle::current().block_on(crate::private_io::close_private_project(api, root))?,
    };
    // Only an encrypted project's view ends without its machine: a plain project's folder stays, and its machine is asked again.
    if !encrypted(root) && matches!(sealed, crate::private_io::Sealed::Owed(_)) {
        return Err(unanswered_seal());
    }
    crate::runs::files::release_private(root)?;
    // The engine closed its records, if a run had needed them. If none has since a power loss, a block of their log may be unreadable,
    // and what copies the project next needs every file: opening them puts that right (cl-1535).
    if matches!(sealed, crate::private_io::Sealed::Closed) && encrypted(root) && let Ok(view) = work_view(root) {
        let records = records(&view);
        if records.with_extension("sqlite3-wal").exists() && let Err(why) = super::db::connect(&records, false) {
            tracing::warn!("a project's records couldn't be opened as it closed: {}", why.code);
        }
    }
    if let Some(id) = project_id(root).or_else(|| plain_project_id(root)) { api.calcifer.retire_project(&id); }
    if let Some(held_session) = held(root) {
        let mut session = entered(&held_session);
        // Remove derived remote/sync leaf keys from inside the encrypted view before unmounting.
        remove_remote_scope(session.mount.view());
        let _goes = ViewGoes::of(root);
        // Pages ask again what it waits for.
        crate::events::project_vault(session.keybag.project_id(), "locking");
        match &sealed {
            crate::private_io::Sealed::Closed => unmounted(&mut session, transition.until).map_err(|(why, open)| match why {
                // Another program's open file can't be waited for: said once, with who holds it.
                project_mount::Error::Busy(view) => {
                    let by = held_by(&open, &view);
                    once(root, "mount busy", "busy", || format!("a project's view can't be unmounted while {by} has a file open in it"));
                    if let Some(own) = own_work(&open, &view) {
                        holds_by(root, OWN, own.clone());
                        return Error::new(Kind::Conflict, "project_busy", format!("{own}.")).remedy("It ends that by itself. Try again in a moment.");
                    }
                    holds_by(root, FILES, by.clone());
                    Error::new(Kind::Conflict, "project_busy", format!("{by} still has a file of the project open")).remedy("Close it, then try again.")
                }
                other => provider(other),
            })?,
            // Owed before the view ends, so a Calcifer stopped between them still tells the machine; let go if it doesn't end.
            crate::private_io::Sealed::Owed(view) => {
                // Its processes on local end first (cl-1064): a hung machine's executors hold its decrypted bytes in memory.
                let (ended, said) = api.machines.end_executors(session.keybag.info().project_id.as_str(), session.keybag.info().generation, view);
                api.machines.owe(session.keybag.project_id(), view, root, ended).map_err(|e| error("vault_index", e.to_string()))?;
                // Its sealed mount point stays, marked before the view ends, until the machine's clean-up is paid (`retire_owed_view`).
                fs::write(session.runtime.join(OWED_MARK), b"").map_err(io)?;
                if let Err(why) = session.mount.end() {
                    let _ = fs::remove_file(session.runtime.join(OWED_MARK));
                    let _ = api.calcifer.store().paid("local", view);
                    return Err(provider(why));
                }
                // Its machine wasn't asked if the view was gone before.
                let line = if left_running && !unanswered { LEFT_LINE } else if unanswered || !gone { OWED_LINE } else { "locked" };
                let line = if said.is_empty() { line.to_owned() } else { format!("{line}; {said}") };
                if line != "locked" { OWED_SAID.lock().expect("owed said").insert(root.to_owned(), line.clone()); }
                say(root, "owed", || line);
            }
        }
        if matches!(sealed, crate::private_io::Sealed::Closed) {
            // A slow disk may keep a dead view on the mount table, and its folder with it: the next unlock removes them.
            retire_runtime(&session.runtime).or_else(|why| if project_mount::mounted(session.mount.view()).unwrap_or(false) { Ok(()) } else { Err(why) })?;
        }
        if let Some(record_path) = &session.record_path {
            let _ = fs::remove_file(record_path);
        }
        if let Some(socket_path) = &session.socket_path {
            let _ = fs::remove_file(socket_path);
        }
        let remote_lock_targets = worker_scope_targets_for_session(&api.machines, &session);
        drop(session);
        ENDERS.lock().unwrap_or_else(PoisonError::into_inner).remove(root);
        SESSIONS.lock().expect("vault sessions").remove(root);
        drop(held_session);
        LOCK_NEXT.lock().expect("lock next").remove(root);
        HOLDING.lock().expect("vault holders").remove(root);
        forget_said(root);
        CLOSED.notify_waiters();
        api.calcifer.store().end_trial();
        nudge();
        forget_views(root);
        lock_remote_project_scopes(api, remote_lock_targets);
        if left_running || gone && !unanswered {
            let machines = api.machines.clone();
            tokio::runtime::Handle::current().spawn(async move { machines.pay_owed().await });
        }
        if let Ok(keybag) = Keybag::load(&root.join(KEYBAG_FILE)) {
            let state = status(root);
            crate::events::project_vault(&keybag.info().project_id, &state.state);
            if !converting(root) {
                // Its session gone, nothing of it stays here but its folder (cl-984), locked or not yet (cl-1595): not its id, code or
                // keys, so its KEY-N is unknown here (cl-987).
                api.calcifer.store().project_locked(&keybag.info().project_id, root).map_err(|e| error("vault_index", e.to_string()))?;
                if state.state == "storage_update_required" { return Err(storage_pending(root)); }
            }
        }
    }
    Ok(())
}

/// The programs with a file open in `view` (or working in it), by name and pid: what a mount still in use is said held by. When none
/// is found, that it can't be seen (elsewhere than on Linux: "another program").
fn using(view: &FsPath) -> String { held_by(&open_in(view), view) }

/// The same of those that `open` saw.
fn held_by(open: &[InUse], view: &FsPath) -> String {
    // Beside another program Cozy itself isn't named: nobody need close it.
    let others = open.iter().any(|(pid, ..)| !is_cozy(*pid));
    let held: BTreeSet<String> = open.iter().filter(|(pid, ..)| !others || !is_cozy(*pid)).map(|(pid, name, open)| {
        // Cozy's own: what of the project it has open, by kind only (Calcifer's own files, else "a project file"). Another program's
        // files are never named: this is said outside the project.
        let what = if *pid == std::process::id() {
            let kinds: BTreeSet<&str> = open.iter().map(|to| match to.strip_prefix(view).ok().map(|rest| rest.components().next().and_then(|part| part.as_os_str().to_str())) {
                Some(Some(own @ (".vault-calcifer" | ".vault-uploads" | ".vault-journal" | ".vault-inputs" | ".vault-machine" | ".thumbs" | "files" | "project.db" | "project.db-wal" | "project.db-shm" | api::machine::LOCAL_PRIVATE_MARKER))) => own,
                _ => "a project file",
            }).collect();
            format!(": {}", kinds.into_iter().collect::<Vec<_>>().join(", "))
        } else { String::new() };
        format!("{name} ({pid}){what}")
    }).collect();
    if held.is_empty() { if cfg!(target_os = "linux") { "a program that Cozy can't see" } else { "another program" }.into() } else { held.into_iter().collect::<Vec<_>>().join(", ") }
}

/// That only Cozy itself has files open in `view`, and which: it's never the program to close. None: another program has one open, or none is
/// known to (elsewhere than on Linux).
fn own_work(open: &[InUse], view: &FsPath) -> Option<String> {
    // What Cozy only started, a person may close.
    // One that has ended since holds nothing.
    let there = |pid: u32| fs::exists(format!("/proc/{pid}")).unwrap_or(true);
    if open.is_empty() || open.iter().any(|(pid, ..)| !is_cozy(*pid) && there(*pid)) { return None; }
    let what = |to: &PathBuf| match to.strip_prefix(view).ok()?.components().next()?.as_os_str().to_str()? {
        ".vault-uploads" => Some("a file that's being uploaded"),
        ".vault-inputs" => Some("a file that a run reads"),
        "files" | super::folder::RUNS => Some("a take's file"),
        ".thumbs" => Some("a small picture"),
        "project.db" | "project.db-wal" | "project.db-shm" => Some("its database"),
        _ => None,
    };
    let what: BTreeSet<&str> = open.iter().flat_map(|(_, _, open)| open).filter_map(what).collect();
    let what = if what.is_empty() { String::new() } else { format!(": {}", what.into_iter().collect::<Vec<_>>().join(", ")) };
    Some(format!("Cozy itself still works on the project{what}"))
}

/// Whether process `pid` is this same program: this computer's machine, or a `cozy` command in a terminal, which ends as the project locks.
fn is_cozy(pid: u32) -> bool {
    let program = |of: &str| fs::read_link(format!("/proc/{of}/exe")).ok();
    program(&pid.to_string()).is_some_and(|it| Some(it) == program("self"))
}

/// The programs `using` names but for Cozy's own processes: none that it knows of, elsewhere than on Linux.
fn others_using(view: &FsPath) -> Vec<String> {
    let open = open_in(view);
    if open.is_empty() { return vec![]; }
    let own: BTreeSet<u32> = platform::process::tree(std::process::id()).iter().map(|process| process.birth().pid).collect();
    open.into_iter().filter(|(pid, ..)| !own.contains(pid) && !is_cozy(*pid)).map(|(pid, name, _)| format!("{name} ({pid})")).collect()
}

/// A process with files open in a view, or working in it: its pid, its name and those files.
type InUse = (u32, String, Vec<PathBuf>);

/// The processes with a file open in `view`, or working in it, as Linux's `/proc` says (elsewhere none).
fn open_in(view: &FsPath) -> Vec<InUse> {
    // A file inside the view, not the view itself: a mount holds a handle on the directory beneath its own mount point (project-mount's
    // `ViewGuard`, the underlay), which `/proc` names by the view's path and which keeps nothing of the view busy. Who works in it does.
    let within = |to: &FsPath| to.starts_with(view) && to != view;
    fs::read_dir("/proc").into_iter().flatten().flatten().filter_map(|process| {
        let pid = process.file_name().to_str()?.parse::<u32>().ok()?;
        let open: Vec<PathBuf> = fs::read_dir(process.path().join("fd")).into_iter().flatten().flatten()
            .filter_map(|fd| fs::read_link(fd.path()).ok()).filter(|to| within(to)).collect();
        if open.is_empty() && !fs::read_link(process.path().join("cwd")).is_ok_and(|to| to.starts_with(view)) { return None; }
        Some((pid, fs::read_to_string(process.path().join("comm")).unwrap_or_default().trim().to_owned(), open))
    }).collect()
}

/// Whether this process has a file open in `view` (Linux's `/proc/self/fd`; elsewhere, not that it knows). Its mount's own handle on the
/// directory beneath the view (`ViewGuard`) isn't one: `/proc` names it by the view's path, and it keeps nothing of the view busy.
fn own_files(view: &FsPath) -> bool {
    fs::read_dir("/proc/self/fd").into_iter().flatten().flatten().any(|fd| fs::read_link(fd.path()).is_ok_and(|to| to.starts_with(view) && to != view))
}

/// Gone only when both its keys and its encrypted data are reported missing: a keybag alone missing leaves its open session holding the
/// only copy of the keys, and an unreadable folder is not a gone one.
fn folder_gone(root: &FsPath) -> bool {
    let missing = |name: &str| fs::symlink_metadata(root.join(name)).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound);
    missing(KEYBAG_FILE) && missing(BACKING)
}

/// Whether the folder `root` was unlocked in is still there: not once it moved, whatever is at its path now.
fn in_place(root: &FsPath) -> bool { RUNTIMES.lock().expect("vault runtimes").get(root).is_none_or(|(runtime, _)| in_its_place(runtime)) }

fn in_its_place(runtime: &FsPath) -> bool {
    match fs::symlink_metadata(runtime) {
        Err(why) => why.kind() != std::io::ErrorKind::NotFound,
        Ok(_) => platform::durable::canonical(runtime).map_or(true, |now| now == runtime),
    }
}

/// The project at `root` isn't readable here anymore: a path in its view is a locked project's.
fn forget_views(root: &FsPath) {
    ROOTS.lock().expect("vault roots").retain(|_, logical| logical != root);
    RUNTIMES.lock().expect("vault runtimes").remove(root);
}

/// A session whose folder is gone or moved, by something outside (cl-1124: on Windows its view dies with its backing): it ends at once, said
/// once, nothing of it left open here, and its view let go on a thread of its own (a provider under a removed backing never ends on
/// its own; `Mounted`'s drop is bounded). Whether it ended one. Under the project's vault operation.
fn end_if_gone(api: &Api, root: &FsPath) -> bool {
    if !folder_gone(root) && in_place(root) { return false; }
    let Some(session) = held(root) else { return false };
    let id = entered(&session).keybag.project_id().to_owned();
    // One that a link still finds is locked where it is. The index has that before the session goes, so whoever asks finds one of them.
    let now = real(root);
    if now != root && project_id(&now).as_ref() == Some(&id) && let Err(e) = api.calcifer.store().project_locked(&id, &now) {
        tracing::warn!("a locked project may still be listed as open: {e}");
    }
    // Before its session goes: from then on it's said to be locked.
    if let Some(ender) = ENDERS.lock().unwrap_or_else(PoisonError::into_inner).remove(root) { ender.end(); }
    ENDED.fetch_add(1, Ordering::Release);
    if SESSIONS.lock().expect("vault sessions").remove(root).is_none() { return false; }
    tracing::warn!("a project: its folder moved or is gone, so its encrypted view ended");
    let remote_lock_targets = {
        let mut session = entered(&session);
        if let Some(record_path) = &session.record_path { let _ = fs::remove_file(record_path); }
        if let Some(socket_path) = &session.socket_path { let _ = fs::remove_file(socket_path); }
        let targets = worker_scope_targets_for_session(&api.machines, &session);
        session.secret.take();
        session.worker_scope.take();
        session.sync_keys.take();
        session.unlocked_remote_scopes.clear();
        targets
    };
    for project in api.projects.now_open().iter().filter(|project| project.root == root) {
        // What goes on for it ends with it (cl-1833).
        project.stops();
        api.projects.open.lock().expect("projects lock").remove(&project.id);
        crate::events::project_closed(&project.id);
    }
    // What is known of it as an open one goes at once. Its folder stays in the index, unless it's gone for good (`seen`).
    let store = api.calcifer.store();
    match store.known_project(&id) {
        Ok(Some(entry)) if entry.path == root && entry.seen.look(root) != super::seen::Look::Gone => {
            if let Err(e) = store.project_locked(&id, root) { tracing::warn!("a locked project may still be listed as open: {e}"); }
            super::went(api, std::slice::from_ref(&id));
        }
        _ => if let Err(e) = super::let_go(api, &[(id.clone(), root.to_owned())]) {
            tracing::warn!("a project whose folder is gone stays in the index until the next start: {e}");
        }
    }
    LOCK_NEXT.lock().expect("lock next").remove(root);
    forget_said(root);
    let outside = RUNTIMES.lock().expect("vault runtimes").get(root).and_then(|(_, outside)| outside.clone());
    forget_views(root);
    crate::events::project_vault(&id, "locked");
    CLOSED.notify_waiters();
    api.calcifer.store().end_trial();
    nudge();
    lock_remote_project_scopes(api, remote_lock_targets);
    // Its view let go, what Calcifer kept in the folder goes too (`.vault-runtime`), so the delete under way finishes on its next pass.
    // A folder that moved away took it along, and the next unlock there removes it.
    let runtime = entered(&session).runtime.clone();
    let _ = std::thread::Builder::new().name("vault-let-go".into()).spawn(move || {
        drop(session);
        let began = Instant::now();
        let let_go = || outside.as_deref().map_or(Ok(()), close_outside).and_then(|()| retire_runtime(&runtime));
        while let_go().is_err() && began.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(200));
        }
        // Only Calcifer's own: a `.vault-runtime` holding nothing but its owner mark.
        if let Some(base) = runtime.parent()
            && base.file_name().is_some_and(|name| name == RUNTIME_DIR)
            && fs::read(base.join("owner")).is_ok_and(|mark| mark == RUNTIME_MARKER)
            && fs::read_dir(base).is_ok_and(|mut left| left.all(|entry| entry.is_ok_and(|entry| entry.file_name() == "owner")))
        {
            let _ = fs::remove_file(base.join("owner"));
            let _ = fs::remove_dir(base);
        }
    });
    true
}

/// Each view mounted here, by its project, to be ended by a forced deadline close whoever holds
/// its session. One whose mount ended is left as it is.
static ENDERS: LazyLock<Mutex<BTreeMap<PathBuf, project_mount::Ender>>> = LazyLock::new(Mutex::default);

/// `root`'s view ended now, for this project alone: what a deadline lock does past `LOCK_FORCE`,
/// so a security lock never stays open past its bound. Its tools and runs end, its provider is
/// killed by its handle and its view unmounted, its session closes, and it's said once, at
/// `error!`, with `why`: what still held it. So does a lock whose disk refuses it (`lock_unrecorded`).
fn force_close(api: &Arc<Api>, root: &FsPath, why: &str) {
    tracing::error!("a project: {why}");
    if let Some(session) = held(root) { mark_closing(&mut entered(&session)); }
    vault_operation::revoke(root);
    if let Err(failure) = end_work(api, root) {
        tracing::warn!("a project: a forced close couldn't take down that all its work ended: {}", failure.code);
        // A lock that found that itself has noted it (`lock_unrecorded`).
        if project_id(root).is_none_or(|id| !api.calcifer.ends_by_lock(&id)) { end_unrecorded(api, root); }
    }
    for project in api.projects.now_open().iter().filter(|project| project.root == root) {
        // What goes on for it ends with it (cl-1833).
        project.stops();
        api.projects.open.lock().expect("projects lock").remove(&project.id);
        crate::events::project_closed(&project.id);
    }
    // Its machine seals it if it answers at once; else what it ran in the view is owed, as a lock past a machine that doesn't answer.
    let asked = tokio::runtime::Handle::current().block_on(tokio::time::timeout(FORCE_ASK, crate::private_io::close_private_project(api, root)));
    let sealed = match asked { Ok(Ok(sealed)) => sealed, _ => crate::private_io::let_go(root) };
    // Before its session goes: from then on only this says that it isn't locked yet.
    let _goes = ViewGoes::of(root);
    let session = SESSIONS.lock().expect("vault sessions").remove(root);
    if let (crate::private_io::Sealed::Owed(view), Some(session)) = (&sealed, &session) {
        let session = entered(&session);
        let (ended, _) = api.machines.end_executors(session.keybag.info().project_id.as_str(), session.keybag.info().generation, view);
        if let Err(e) = api.machines.owe(session.keybag.project_id(), view, root, ended) { tracing::warn!("a project: a forced close's clean-up isn't owed to its machine: {e}"); }
        let _ = fs::write(session.runtime.join(OWED_MARK), b"");
    }
    if let Some(ender) = ENDERS.lock().unwrap_or_else(PoisonError::into_inner).remove(root) { ender.end(); }
    let _ = crate::runs::files::release_private(root);
    if let Some(id) = project_id(root).or_else(|| session.as_ref().map(|session| entered(&session).keybag.project_id().to_owned())) {
        api.calcifer.retire_project(&id);
    }
    // Its provider gone, the session lets go of its mount at once; its runtime folder goes once nothing of it is owed.
    let (runtime, remote_lock_targets) = match session.as_ref() {
        Some(session) => {
            let session = entered(&session);
            if let Some(record_path) = &session.record_path { let _ = fs::remove_file(record_path); }
            if let Some(socket_path) = &session.socket_path { let _ = fs::remove_file(socket_path); }
            (Some(session.runtime.clone()), worker_scope_targets_for_session(&api.machines, &session))
        }
        None => (None, Vec::new()),
    };
    drop(session);
    if let Some(runtime) = runtime.filter(|_| matches!(sealed, crate::private_io::Sealed::Closed)) { let _ = retire_runtime(&runtime); }
    LOCK_NEXT.lock().expect("lock next").remove(root);
    HOLDING.lock().expect("vault holders").remove(root);
    forget_said(root);
    forget_views(root);
    CLOSED.notify_waiters();
    api.calcifer.store().end_trial();
    nudge();
    lock_remote_project_scopes(api, remote_lock_targets);
    if let Ok(keybag) = Keybag::load(&root.join(KEYBAG_FILE)) {
        crate::events::project_vault(&keybag.info().project_id, &status(root).state);
        if let Err(e) = api.calcifer.store().project_locked(&keybag.info().project_id, root) { tracing::warn!("a locked project may still be listed as open: {e}"); }
    }
}

/// How long a forced close asks the machine to seal the project before it lets go of it, owed.
const FORCE_ASK: Duration = Duration::from_secs(5);

/// The vault clock: each open vault's idle and maximum clocks and its mount, and how long each operation's reply is kept, looked at on
/// the next deadline or a stir, never each second. With none it waits for one.
pub(crate) fn start(api: &Arc<Api>) {
    // A run created or settling holds or frees its project's vault.
    let mut runs = api.calcifer.subscribe();
    tokio::spawn(async move {
        loop {
            match runs.recv().await {
                Ok((_, api::calcifer::Event::Created { .. } | api::calcifer::Event::InProgress { .. } | api::calcifer::Event::Completed { .. } | api::calcifer::Event::Failed { .. } | api::calcifer::Event::Canceled { .. }))
                | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => stir(),
                Ok(_) => {}
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return,
            }
        }
    });
    let runtime = tokio::runtime::Handle::current();
    let api = Arc::downgrade(api);
    let alarm = platform::alarm::Alarm::new().inspect_err(|e| tracing::warn!("vaults have no alarm, so the vault clock looks each second: {e}")).ok().map(Arc::new);
    CLOCKS.lock().unwrap_or_else(PoisonError::into_inner).extend(alarm.as_ref().map(Arc::downgrade));
    let clock = std::thread::Builder::new().name(CLOCK.into()).spawn(move || {
        let _runtime = runtime.enter();
        loop {
            // Another `Api`'s clock may have left a deadline to this one.
            let Some(api) = api.upgrade() else { return wake_clock() };
            let roots: Vec<PathBuf> = SESSIONS.lock().unwrap_or_else(PoisonError::into_inner).keys().cloned().collect();
            let looks = roots.into_iter().filter_map(|root| unbroken(&api, &runtime, root));
            // One that panics is made up for as the clock looks next.
            let next = looks.chain(std::panic::catch_unwind(vault_operation::expire).ok().flatten()).min();
            drop(api);
            wait(alarm.as_deref(), next);
        }
    });
    if let Err(e) = clock { tracing::warn!("no vault clock, so no vault locks itself: {e}"); }
}

/// `look`, whose panic ends neither the clock nor the look at another vault, and is said once. That vault is looked at again on a stir or
/// at its limit. Past it, that's a deadline lock that failed, tried as often as any that can't lock yet.
fn unbroken(api: &Arc<Api>, runtime: &tokio::runtime::Handle, root: PathBuf) -> Option<SystemTime> {
    let looked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| look(api, runtime, root.clone())));
    looked.unwrap_or_else(|_| {
        let session = held(&root)?;
        let session = entered(&session);
        // Its mount isn't asked: that may be what panicked.
        if !session.closing && !expired(&session) {
            once(&root, "look", "panicked", || "a project: a look at its clocks broke off".into());
            return session.timer.deadline();
        }
        lock_failed(&root, &error("vault_clock", "a look at its clocks broke off"));
        Some(SystemTime::now() + ASKED_AGAIN)
    })
}

/// Until `at` passes or a stir. With no alarm, each second at most, so a vault still locks at its deadline.
fn wait(alarm: Option<&platform::alarm::Alarm>, at: Option<SystemTime>) {
    let Some(clock) = alarm else {
        return std::thread::sleep(at.map_or(AGAIN, |at| at.duration_since(SystemTime::now()).unwrap_or_default().min(AGAIN)));
    };
    if let Err(e) = clock.wait(at) {
        tracing::warn!("the vault clock's alarm failed, so it looks again in a second: {e}");
        std::thread::sleep(AGAIN);
    }
}

/// How long an explicit lock, decrypt, encrypt, rotate or move waits its turn on the project, and for what it ends, before it refuses.
pub(crate) const LOCK_DRAIN: Duration = Duration::from_secs(10);
/// How long an explicit lock gives the project's runs to settle on their machines.
const LOCK_SETTLE: Duration = Duration::from_millis(1500);
/// How long after a disk refused what a lock saves that is tried once more.
const DISK_AGAIN: Duration = Duration::from_millis(1500);
/// How long a deadline lock waits for what holds its project, from when it asks for it, before it forces the close (`force_close`):
/// a security lock never stays open past it.
const LOCK_FORCE: Duration = Duration::from_secs(60);

/// When the clock last asked whether the machine of runs holding a vault past its deadline answers (cl-1064), and how often it asks.
static ASKED: LazyLock<Mutex<BTreeMap<PathBuf, Instant>>> = LazyLock::new(Mutex::default);
const ASKED_AGAIN: Duration = Duration::from_secs(10);

/// Whether `root`'s runs on `local`, or their saves, hold it while local doesn't answer (cl-1064): local asked first, the journal
/// read only then. A run whose call ended is no longer routed while its save goes on, so the journal is read, not the routes.
fn unanswered(api: &Arc<Api>, root: &FsPath) -> bool {
    let Some(id) = project_id(root).or_else(|| plain_project_id(root)) else { return false };
    encrypted(root)
        && !tokio::runtime::Handle::current().block_on(api.machines.answers("local"))
        && held_on_local(api, root, &id).map_err(|failure| say(root, "ask", || format!("its ask read nothing: {}", failure.code))).unwrap_or(false)
}

/// Whether the project at `root` has a run on `local` not yet settled, or a save from it still owed (cl-1064). Read as the clock
/// reads its work, beside its readers (`inspection`): a project whose last run handed its outputs to an exporter has no run owner
/// left to read it through.
fn held_on_local(api: &Arc<Api>, root: &FsPath, id: &str) -> Result<bool, Error> {
    let journal = |_: crate::store::StoreError| error("project_journal", "the project journal could not be checked");
    let inspection = inspection(root)?;
    let store = api.projects.inspection_store(api, id, &inspection)?;
    if store.has_exports_owed_on("local").map_err(journal)? {
        return Ok(true);
    }
    let mut seen = vec![];
    for run in store.unsettled().map_err(journal)? {
        let Some(row) = store.run(run.as_str()).map_err(journal)? else { continue };
        if row.machine.as_deref() == Some("local") {
            return Ok(true);
        }
        seen.push(format!("{:?} on {}", row.state, row.machine.as_deref().unwrap_or("none")));
    }
    // What held it instead, by state and machine only (no run is named outside its project, cl-984).
    let here = store.unsettled_here().map_err(journal)?.len();
    let owed = store.exports_owed().map_err(journal)?.len();
    say(root, "ask held", || format!("its ask found nothing on local: unsettled [{}], {here} of Calcifer's own, {owed} save(s) owed", seen.join(", ")));
    Ok(false)
}

/// Vaults whose lock is going on a thread of its own.
static LOCKING: LazyLock<Mutex<BTreeSet<PathBuf>>> = LazyLock::new(Mutex::default);

/// `lock` for the project at `root`, on a task of its own. The clock leaves the project alone until it ends, and looks again then, also if
/// it broke off.
fn lock_aside(runtime: &tokio::runtime::Handle, root: PathBuf, lock: impl FnOnce(&FsPath) + Send + 'static) {
    struct Going(PathBuf);
    impl Drop for Going {
        fn drop(&mut self) {
            // One that broke off could do so again at once.
            if std::thread::panicking() { std::thread::sleep(AGAIN); }
            LOCKING.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.0);
            wake_clock();
        }
    }
    LOCKING.lock().expect("vault locks").insert(root.clone());
    let going = Going(root);
    runtime.spawn_blocking(move || { let going = going; lock(&going.0); });
}

/// One open vault's clocks and mount: when to look at it again (none: on a stir alone). Past its deadline, its lock begins as a task of
/// its own (`lock_lapsed`), as one slow close must not delay another vault's deadline; the clock never waits on it.
fn look(api: &Arc<Api>, runtime: &tokio::runtime::Handle, root: PathBuf) -> Option<SystemTime> {
    if SHUTTING_DOWN.load(Ordering::Acquire) { return None; }
    let again = || Some(SystemTime::now() + AGAIN);
    // Its lock is going on a task of its own, which wakes the clock as it ends.
    if LOCKING.lock().expect("vault locks").contains(&root) { return None; }
    // An operation is going: its end wakes the clock (`Operating`).
    let Some(operation) = operating_if_free(&root, false) else { say(&root, "operation", || "its clocks wait for a vault operation".into()); return None; };
    // Its folder gone: it ends now, not at its deadline (cl-1124).
    if end_if_gone(api, &root) { return None; }
    let work = working(api, &root);
    let (needs, deadline, past, until) = held(&root).map_or((false, None, false, None), |session| {
        let mut session = entered(&session);
        if session.mount.reconcile().is_err() { mark_closing(&mut session); }
        // Work going holds it open, its maximum included: the clocks go on when the last of it ends. Only an explicit lock ends
        // it (owner 11-11: "runs count as activity"). A run its machine hasn't begun holds the idle clock alone (cl-1082).
        let prev_held = session.timer.held();
        let next_held = work.map_or(Hold::Nothing, |work| work.held);
        session.timer.hold(next_held);
        // Its idle time begins again as the last of it ends, for what serves its view too.
        if prev_held == Hold::Working { session.active_ms = super::now_ms(); }
        if let Some(work) = work.filter(|_| !session.closing) {
            session.active_ms = super::now_ms();
            if session.idle > 0 { say(&root, "held", || format!("its idle clock is held by {}", work.why)); }
        }
        if !session.closing {
            sync_supervisor(&root, &mut session, prev_held != next_held);
        }
        (lapsed(&session), session.timer.deadline(), session.timer.held_past_limit(), session.timer.held_until())
    });
    drop(operation);
    // Past its idle limit or maximum, held only by its runs: its lock waits on their machine, and one that doesn't answer never keeps
    // the vault open (cl-1064). Asked at most every `ASKED_AGAIN` meanwhile, never otherwise.
    if !needs && past && let Some(work) = work { say(&root, "past", || format!("past its limit, held by {}", work.why)); }
    if !needs && past && work.is_some_and(|work| work.runs) {
        let asked = ASKED.lock().expect("vault asks").get(&root).is_some_and(|at| at.elapsed() < ASKED_AGAIN);
        if !asked {
            ASKED.lock().expect("vault asks").insert(root.clone(), Instant::now());
            let api = api.clone();
            lock_aside(runtime, root, move |root| {
                // It answers: asked again after `ASKED_AGAIN`.
                if !unanswered(&api, root) { return; }
                if let Some(session) = held(root) { mark_closing(&mut entered(&session)); }
                lock_lapsed(&api, root, true);
                ASKED.lock().expect("vault asks").remove(root);
                nudge();
            });
        }
        return Some(SystemTime::now() + ASKED_AGAIN);
    }
    if !needs {
        // Held by its runs short of a limit: looked at again as it passes one, so the ask above comes then, though they never end.
        let asks = until.filter(|_| work.is_some_and(|work| work.runs));
        return match work { Some(Work { told: false, .. }) => again(), _ => deadline.into_iter().chain(asks).min() };
    }
    let api = api.clone();
    lock_aside(runtime, root, move |root| lock_lapsed(&api, root, false));
    None
}

/// A vault past its deadline locks on a task of its own: what holds it is awaited in order, its close tried again on each stir (a
/// holder's end), never on a timer, and past `LOCK_FORCE` from when it asked for the project its close is forced (`force_close`).
/// Its pages aren't asked to send what they typed: a lapsed view takes no write. `unanswered`: its runs on a local that doesn't answer
/// held it past its limit (cl-1064), a deadline lock too.
fn lock_lapsed(api: &Arc<Api>, root: &FsPath, unanswered: bool) {
    let still_needs = || {
        !SHUTTING_DOWN.load(Ordering::Acquire)
            && held(root).is_some_and(|session| lapsed(&entered(&session)))
    };
    // An explicit operation going finishes first: a lock ends the session itself.
    {
        let _operation = operating(root);
        if !still_needs() { return; }
        // A run its machine hasn't begun doesn't keep it open past its deadline (cl-1082): it ends before anything else, before a queued
        // run can begin. An explicit lock (closing) has ended the project's runs its own way.
        let clocked = unanswered || held(root).is_some_and(|session| { let session = entered(&session); !session.closing && expired(&session) });
        let id = project_id(root).filter(|_| clocked);
        // So do its rewrites made ahead that stand in line, as an explicit lock ends a render: their machine is asked first, and hears of
        // those it didn't answer for as its scope is locked there (cl-1855).
        if let Some(id) = id {
            let ended = api.calcifer.end_unstarted(&id).map_err(refused("run_cancel", "the project's runs not begun could not be ended"));
            api.enhancer.cancel_project(&id);
            let none_waits = || api.calcifer.unsettled_by_machine(&id, |row| api.calcifer.rewrite_in_line(row)).is_ok_and(|waits| waits.is_empty());
            let settled = ended.and_then(|_| if stirred_until(Instant::now() + LOCK_SETTLE, none_waits) { Ok(()) } else { settle_here(api, root, true) });
            if let Err(failure) = settled { lock_failed(root, &failure); }
        }
        // Its runs on a local that doesn't answer settle here, before its gate, as an explicit lock's do (cl-1064): a client following one
        // holds the gate until it settles, and it settles only when the lock gives up on local.
        if clocked && let Err(failure) = settle_unanswered(api, root, None) { lock_failed(root, &failure); }
    }
    // Stop active exporters without failing runs or dropping partials (`cl-1374` §6); any write
    // batch in flight finishes before `transition` acquires the exclusive close gate.
    if let Err(failure) = stop_saves_while(api, root, still_needs, true) {
        if !still_needs() { return; }
        lock_failed(root, &failure);
    }
    const LOCK_LAPSED_SLICE: Duration = Duration::from_millis(250);
    let until = Instant::now() + LOCK_FORCE;
    let mut stirs = STIRS.subscribe();
    loop {
        // What ends from here, the attempt's own doing included, is seen: no holder's end goes unheard.
        stirs.borrow_and_update();
        let operation = operating(root);
        if !still_needs() { return; }
        // Cap each single attempt under `operating(root)` to a short slice so an explicit unlock never blocks
        // behind `LOCK_FORCE` even when a `Gate` reader or `forget_with()` wait is active.
        let slice = until.min(Instant::now() + LOCK_LAPSED_SLICE);
        let failure = match transition(api, root, Closing::Closes, slice) {
            Ok(transition) => {
                let closed = close(api, root, &transition);
                // No answer carries what a deadline's lock says (logged as it was said): never the project's next one. Cleared after
                // every close, a failed one too: one that removed the session and then failed leaves the loop below, and its lines
                // would go with the project's next explicit lock.
                unsaid(root);
                match closed {
                    Ok(()) => return,
                    Err(failure) => failure,
                }
            }
            Err(failure) => failure,
        };
        if !still_needs() { return; }
        let timed_out_slice = Instant::now() >= slice && Instant::now() < until;
        lock_failed(root, &failure);
        // Another program with a file open in its view says nothing as it lets go, so no stir can tell; its close is forced at the bound.
        // Cozy's own file there ends with its use, which stirs: tried again then.
        let view = held(root).map(|session| entered(&session).mount.view().to_owned());
        // One that reads its database is looked at again as well: its read ends without a sound.
        let reads = failure.cause.as_deref() == Some(READ_ELSEWHERE) && Instant::now() < until;
        let files = holding_now(root).0 == FILES && !reads && !view.is_some_and(|view| own_files(&view));
        // Another `cozy` ends its own without a stir.
        let own = holding_now(root).0 == OWN && Instant::now() < until;
        if own || reads || timed_out_slice && !files {
            // Discard stirs from inside the timed-out slice before dropping `operating(root)`, so we genuinely
            // yield for `pause` instead of waking immediately and stealing `operating(root)` back from a waiting unlock.
            stirs.borrow_and_update();
            drop(operation);
            let pause = until.min(Instant::now() + Duration::from_millis(if own || reads { 250 } else { 50 }));
            let _ = block_on(Some(pause), stirs.changed());
            if !still_needs() { return; }
            continue;
        }
        // Release `operating(root)` before waiting so an explicit unlock never blocks behind `LOCK_FORCE`.
        drop(operation);
        if files {
            while Instant::now() < until {
                if !still_needs() { return; }
                if block_on(Some(until), stirs.changed()).is_none() { break; }
            }
            let _operation = operating(root);
            if !still_needs() { return; }
            force_close(api, root, &still_holding(api, root, &failure));
            return unsaid(root);
        }
        let stirred = Instant::now() < until && block_on(Some(until), stirs.changed()).is_some();
        if !still_needs() { return; }
        if !stirred {
            let _operation = operating(root);
            if !still_needs() { return; }
            force_close(api, root, &still_holding(api, root, &failure));
            return unsaid(root);
        }
    }
}

/// What a deadline's forced close of `root` says: what holds it now, by kind, naming no run (cl-984).
fn still_holding(api: &Arc<Api>, root: &FsPath, failure: &Error) -> String {
    let mut held = vec![];
    match holding_now(root).0 {
        RUNS => held.push("its runs, still settling".to_owned()),
        FILES => {
            let view = self::held(root).map(|session| entered(&session).mount.view().to_owned());
            held.push(format!("{} with a file open in its view", view.map_or_else(|| "another program".into(), |view| using(&view))));
        }
        OWN => held.push("what Cozy itself still has open in its view".into()),
        _ => {}
    }
    let guarded = guarded(root);
    let reads = gates().get(&guarded).map_or(0, |gate| gate.reads.values().map(|(count, _)| count).sum::<usize>());
    if reads > 0 { held.push(format!("{reads} read(s) of it")); }
    for project in api.projects.now_open().iter().filter(|project| project.root == root) {
        if project.walking.try_lock().map_or(true, |walking| *walking) { held.push("a render".into()); }
        if project.moving.try_lock().is_err() || project.cutting.try_lock().is_err() { held.push("a move or cut".into()); }
    }
    if held.is_empty() { held.push("nothing it can name".into()); }
    format!("its deadline lock had to force it closed after {} s; still holding it: {}; its last close said {}", LOCK_FORCE.as_secs(), held.join(", "), failure.code)
}

pub(super) async fn read(State(api): State<Arc<Api>>, Path(named): Path<String>) -> Result<Response, Refusal> {
    let root = location(&api, &named).map_err(Refusal)?;
    // Its status once a storage change going has finished; at once while a closing one has the project, as it says locking then.
    let _turn = match read_gate(&root).await {
        Ok(read) => Some(read),
        Err(error) if error.code == "project_locked" => None,
        Err(error) => return Err(Refusal(error)),
    };
    let mut status = status(&root);
    if status.state == "plain" { status.joined = joined(&api, &named).await.unwrap_or_default(); }
    Ok(private(axum::Json(status).into_response()))
}

/// `VaultStatus::joined`, of an ordinary project.
async fn joined(api: &Arc<Api>, named: &str) -> Option<Vec<String>> {
    let id = super::known(api, named).ok()?.id;
    let store = api.projects.store(api, &id).await.ok()?;
    let computers = crate::elsewhere::computers(&store, |name| api.calcifer.machine_now(name).ok().flatten());
    computers.inspect_err(|_| tracing::warn!("a project's runs on joined computers can't be told")).ok().map(|names| names.into_iter().collect())
}

pub(super) async fn write(State(api): State<Arc<Api>>, Path(named): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<Response, Refusal> {
    stay_in_ram();
    let mut ask = ScrubAsk(parse(&body?)?);
    let root = location(&api, &named).map_err(Refusal)?;
    let changed = tokio::task::block_in_place(|| operate(&api, &root, &mut ask, &mut Progress::quiet())).map_err(Refusal)?;
    Ok(private(axum::Json(changed).into_response()))
}

pub(super) fn operate(api: &Arc<Api>, root: &FsPath, ask: &mut VaultAsk, progress: &mut Progress) -> Result<VaultChanged, Error> {
    // A page's activity only restarts the idle clock, under the session's own lock: it never waits for or refuses on the project's
    // gate, which any request in flight holds (that request restarted the clock itself).
    if ask.action == "activity" {
        if let Some(session) = held(root) {
            let mut session = entered(&session);
            if !session.closing && !expired(&session) && session.timer.activity() {
                session.active_ms = super::now_ms();
                sync_supervisor(root, &mut session, false);
                say(root, "activity op", || "its idle clock restarts on a page's activity".into());
            }
        }
        return Ok(VaultChanged { vault: status(root), recovery_secret: None, ended: vec![], skipped_files: vec![], unsaved: vec![], deferred: vec![], owed: None, unfinished: None, stale_copies: vec![] });
    }
    if ask.action == "lock" && !encrypted(root) {
        return Err(Error::new(Kind::Usage, "project_plain", "unencrypted projects cannot be locked"));
    }
    progress.phase("waiting");
    // What its pages typed goes in first, while edits are still admitted.
    if matches!(ask.action.as_str(), "lock" | "encrypt" | "decrypt" | "rotate") { save_first(root, LOCK_DRAIN); }
    let operation = operating(root);
    // A view Calcifer couldn't take over as it started may be taken over now. It then locks as any other.
    if ask.action == "lock" && !left_open(&operation.root).is_empty() { adopt(api, Some(&operation.root)); }
    // Its folder gone (removed from outside, cl-1124): nothing is left to lock or change; its view ends now.
    if end_if_gone(api, root) || (ask.action == "lock" && held(root).is_none() && !root.exists()) {
        return Err(Error::new(Kind::NotFound, "project_gone", "Its folder moved or is gone, so its encrypted view ended: nothing of it stays unlocked."));
    }
    // Where its folder is now: it may have moved while this waited.
    let root = &*operation.root;
    let (mut ended, mut cut, mut deferred) = (vec![], vec![], vec![]);
    let mut unanswered = false;
    if ask.action == "lock" {
        HOLDING.lock().expect("vault holders").remove(root); // as this lock finds it
        // A lock that found the project busy already revoked its view: this one finishes it, and admits no receipt into
        // a view that can no longer be opened.
        let revoked = held(root).is_some_and(|session| lapsed(&entered(&session)));
        // A read that holds it a moment is no reason to refuse: the lock waits its turn, as it does below for what ends. This turn only
        // admits its receipt, so what queues behind it goes on after.
        let busy = match held(root).filter(|_| !revoked).map(|_| transition(api, root, Closing::Stays, Instant::now() + LOCK_DRAIN)) {
            Some(Ok(transition)) => {
                let id = project_id(root).ok_or_else(|| error("vault_identity", "the project has no verified identity"))?;
                match api.projects.transition_store(api, &id, &transition).and_then(|store| progress.admit_receipt(&store)) {
                    // This same lock has started already.
                    Err(why) if why.kind == Kind::Conflict && why.code.starts_with("vault_operation_") => return Err(why),
                    // It locks without its record too: whatever keeps that from being written, its files don't stay readable.
                    Err(why) => tracing::warn!("a project locks without a record of this lock: {}", why.code),
                    Ok(()) => {}
                }
                None
            }
            Some(Err(busy)) => Some(busy),
            None => None,
        };
        if let Some(session) = held(&root) { mark_closing(&mut entered(&session)); }
        // An explicit lock ends the project's work first, so nothing goes on billing behind a locked vault.
        let locks_all_the_same = |why: Error| match why.code == super::folder::DISK_FAILED {
            true => lock_unrecorded(api, root),
            false => Err(why),
        };
        ended = match tried_again(|| end_work(api, root)) {
            Ok(ended) => ended,
            Err(why) => return locks_all_the_same(why),
        };
        // Its runs on a local that doesn't answer settle here now (cl-1064), so the lock goes on rather than wait for them.
        unanswered = match tried_again(|| settle_unanswered(api, root, None)) {
            Ok(unanswered) => unanswered,
            Err(why) => return locks_all_the_same(why),
        };
        // Give cancelled runs a bounded window to settle cleanly before draining saves and closing,
        // so locking a project with in-process runs normally completes in `"locked"`.
        let until = Instant::now() + LOCK_DRAIN;
        if !ended.is_empty() {
            progress.phase("ending its runs");
            if !stirred_until(Instant::now() + LOCK_SETTLE, || runs_settled(api, root))
                && let Err(why) = tried_again(|| settle_here(api, root, false))
            {
                return locks_all_the_same(why);
            }
            if !unanswered { stirred_until(until, || runs_settled(api, root)); }
        }
        // A run that settled just before isn't among those it ended, and its driver may still be handing on: `close` refuses until then.
        if let Some(id) = project_id(root) { stirred_until(until, || api.calcifer.settling_into(&id).is_none()); }
        // Stop active exporters cleanly without dropping partials or failing runs (`cl-1374` §6);
        // any write batch in flight finishes when `transition` takes the exclusive project gate.
        (cut, deferred) = stop_saves(api, root)?;
        // A request still holds the project: its view is revoked, and the sweeper locks once it ends.
        if let Some(busy) = busy.filter(|_| !unanswered) {
            if ended.is_empty() && busy.code != "project_busy" { return Err(busy); }
            still_own(root, !ended.is_empty(), &busy);
            progress.readable = readable_token(root);
            return Ok(VaultChanged { vault: status(&root), recovery_secret: None, ended, skipped_files: vec![], unsaved: vec![], deferred: vec![], owed: None, unfinished: None, stale_copies: vec![] });
        }
    }
    // A lock or a decrypt waits its turn on the project, up to `LOCK_DRAIN`: for the reads held now, for the tools and the walk it
    // ends, and for the database's uses in flight. A request in flight is never waited for: its reads are refused once the transition
    // has the project. What it ended still settling (its runs), it answers locking with what it ended, and the sweeper locks once it
    // has settled.
    // A decrypt reads the view it converts after its own close revoked it (a retried close revokes it first): the view must be
    // open when it's asked.
    if ask.action == "decrypt" && held(root).is_some() { view(root)?; }
    let settling = !ended.is_empty() && !unanswered;
    // The vault clock takes up what goes on, if the project has a session. A view that none has ends only as it's asked for.
    let taken_up = settling || ask.action == "lock" && held(root).is_some();
    // Before its saves are stopped: one that a render's end still begins is stopped with them.
    if matches!(ask.action.as_str(), "encrypt" | "rotate") { renders_end(api, root)?; }
    // Stop active exporters cleanly before a storage change closes the machine's side (`cl-1374` §6).
    if matches!(ask.action.as_str(), "encrypt" | "decrypt" | "rotate") {
        let (more_cut, more_deferred) = stop_saves(api, root)?;
        cut.extend(more_cut);
        deferred.extend(more_deferred);
    }
    let closes = if matches!(ask.action.as_str(), "lock" | "decrypt") { Closing::Closes } else { Closing::Stays };
    let transition = match transition(api, root, closes, Instant::now() + LOCK_DRAIN) {
        Ok(transition) => transition,
        Err(busy) if taken_up && busy.code == "project_busy" && holding_now(root).0 != FILES => {
            still_own(root, settling, &busy);
            progress.readable = readable_token(root);
            return Ok(VaultChanged { vault: status(&root), recovery_secret: None, ended, skipped_files: vec![], unsaved: vec![], deferred: vec![], owed: None, unfinished: None, stale_copies: vec![] });
        }
        Err(error) => return Err(error),
    };
    progress.phase("preparing");
    let decrypting = ask.action == "decrypt";
    let failed = |error: Error| if decrypting { decrypt_failed(root, error) } else { error };
    // Weak: a session that this replaces ends as it's replaced.
    let open = held(root).filter(|session| !lapsed(&entered(&session))).map(|session| Arc::downgrade(&session));
    let made = change(api, root, ask, progress, &transition).map_err(|why| match held(root).map(|session| Arc::downgrade(&session)) {
        Some(now) if ask.action == "unlock" && !open.is_some_and(|open| open.ptr_eq(&now)) => shut_again(api, root, &transition, why),
        _ => why,
    });
    if encrypted(root) { index_encrypted(api, root); }
    let mut changed = match made {
        // What it ended is still settling: the session is closing, and the sweeper locks it once it has.
        // Another program's file is no work of its own: the lock says whose it is, as without a run. Cozy's own is closed in a moment.
        Err(busy) if busy.code == "project_busy" && taken_up && holding_now(root).0 != FILES => { if holding_now(root).0 != OWN { still_own(root, settling, &busy); } VaultChanged { vault: status(&root), recovery_secret: None, ended: vec![], skipped_files: vec![], unsaved: vec![], deferred: vec![], owed: None, unfinished: None, stale_copies: vec![] } },
        changed => changed.map_err(failed)?,
    };
    changed.ended = ended;
    // Capture this exact mount's revocation token while the operation still
    // holds the transition guard, so a later lock cannot revive its reply.
    progress.readable = readable_token(root);
    (changed.unsaved, changed.deferred) = (cut, deferred);
    Ok(changed)
}

/// A lock's answer once the project is locked: what it ended may still have been settling, and the vault clock locks it after that. Past
/// `LOCK_FORCE` that's forced, so it ends.
pub(super) fn once_locked(root: &FsPath, mut changed: VaultChanged) -> Result<VaultChanged, Error> {
    if changed.vault.state != "locked" {
        stirred_until(Instant::now() + LOCK_FORCE + LOCK_DRAIN, || status(root).state != "locking");
        changed.vault = status(root);
    }
    Err(match changed.vault.state.as_str() {
        "locked" => return readable_beside(root).map_or(Ok(changed), Err),
        "locking" => Error::new(Kind::Conflict, "project_busy", used_by(root).unwrap_or_else(|| "The project isn't locked yet: something still uses it.".into())),
        "storage_update_required" if held(root).is_none() && !converting(root) => return Err(storage_pending(root)),
        _ => Error::new(Kind::Conflict, "project_unlocked", "The project isn't locked: it was unlocked again while this lock waited."),
    }.next("cozy vault status"))
}

pub(super) fn private(mut response: Response) -> Response {
    response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("private, no-store"));
    response.headers_mut().insert(header::PRAGMA, HeaderValue::from_static("no-cache"));
    response
}

/// Refuse missing providers/drivers before creating a new project's directory or reserved storage.
pub(super) fn preflight_creation(api: &Api) -> Result<Provider, Error> {
    let engine = Provider::discover_with(&api.machines.hubs.home().tools(), api.machines.securefs.as_deref()).map_err(unusable_for_creation)?;
    engine.check_driver().map_err(unusable_for_creation)?;
    Ok(engine)
}

/// Derived client-side sync subkeys and ciphertext-only portable keybag for an unlocked encrypted project.
pub(super) struct SyncContext {
    pub(super) project_id: String,
    pub(super) view: PathBuf,
    pub(super) keybag_bytes: Vec<u8>,
    pub(super) keys: project_vault::sync::SyncKeys,
}

/// Derives client-side zero-knowledge [`project_vault::sync::SyncKeys`] from the unlocked in-memory
/// [`ProjectSecret`]. Plaintext master secrets never leave this module.
pub(super) fn sync_context(root: &FsPath) -> Result<SyncContext, Error> {
    if !encrypted(root) {
        return Err(Error::new(
            Kind::Usage,
            "project_plain",
            "Vault sync requires an encrypted project.",
        )
        .next("cozy vault encrypt"));
    }
    let Some(session) = held(root) else {
        return Err(locked(root));
    };
    let session = entered(&session);
    let keys = if let Some(keys) = session.sync_keys.as_ref() {
        keys.clone()
    } else if let Some(secret) = session.secret.as_ref() {
        project_vault::sync::SyncKeys::derive(secret).map_err(key)?
    } else {
        return Err(reauth_required_for_sync());
    };
    let keybag_bytes = session.keybag.to_bytes().map_err(key)?;
    Ok(SyncContext {
        project_id: keys.project_id().to_owned(),
        view: session.mount.view().to_owned(),
        keybag_bytes,
        keys,
    })
}

/// Public local vault status for `root` (works whether plain, locked, or unlocked).
pub(super) fn status_of(root: &FsPath) -> VaultStatus {
    status(root)
}

/// Short-lived writer for a private clone stage, like encrypted project creation.
/// A staged view must never be registered as the project's live location.
pub(super) struct StagedClone {
    backing: PathBuf,
    runtime: PathBuf,
    mount: Mounted,
}

impl StagedClone {
    pub(super) fn view(&self) -> &FsPath {
        self.mount.view()
    }

    pub(super) fn close(mut self) -> Result<(), Error> {
        finish_written(&mut self.mount, &self.backing)?;
        retire_runtime(&self.runtime)
    }
}

pub(super) fn stage_cloned_mount(
    api: &Api,
    root: &FsPath,
    keybag: &Keybag,
    secret: &ProjectSecret,
    engine: &Provider,
) -> Result<StagedClone, Error> {
    secret.with_bytes(|bytes| engine.create(&root.join(BACKING), bytes)).map_err(mounting)?;
    keybag.save(&root.join(KEYBAG_FILE)).map_err(key)?;
    let runtime = project_runtime(api, root)?;
    let view = view_path(&runtime)?;
    let mount = secret.with_bytes(|bytes| engine.mount(&root.join(BACKING), &view, bytes,
        MountOptions { idle_timeout: None, read_only: false, session: None })).map_err(mounting)?;
    Ok(StagedClone { backing: root.join(BACKING), runtime, mount })
}

pub(super) fn open_cloned_mount(
    api: &Api,
    root: &FsPath,
    keybag: Keybag,
    secret: ProjectSecret,
) -> Result<(), Error> {
    let _operation = operating(root);
    let _access = transition(api, root, Closing::Stays, Instant::now() + LOCK_DRAIN)?;
    mount(api, root, keybag, secret, NEW)
}

/// Initialize the first database through encrypted storage. There is no plaintext source to convert or preserve.
pub(super) fn create_new(api: &Api, root: &FsPath, id: &str, name: &str, written: super::written::Written, passphrase: SecretString, engine: &Provider) -> Result<String, Error> {
    let _operation = operating(root);
    let _access = transition(api, root, Closing::Stays, Instant::now() + LOCK_DRAIN)?;
    let took = crate::took::Took::new("vault keys");
    let created = Keybag::create(id, passphrase).map_err(key)?;
    drop(took);
    let recovery = created.recovery_secret.expose().to_owned();
    let outcome = (|| {
        let took = crate::took::Took::new("vault filesystem");
        created.secret.with_bytes(|bytes| engine.create(&root.join(BACKING), bytes)).map_err(mounting)?;
        drop(took);
        // Persist the wrapping slots before writing any project state: the user's known passphrase
        // can reopen this backing even if setup or delivery of the recovery response is interrupted.
        created.keybag.save(&root.join(KEYBAG_FILE)).map_err(key)?;
        let runtime = project_runtime(api, root)?;
        let view = view_path(&runtime)?;
        let took = crate::took::Took::new("vault mount");
        let mut target = created.secret.with_bytes(|bytes| engine.mount(&root.join(BACKING), &view, bytes,
            MountOptions { idle_timeout: None, read_only: false, session: None })).map_err(mounting)?;
        drop(took);
        let took = crate::took::Took::new("vault project database");
        let initialized = super::new_database(target.view(), id, name, written);
        drop(took);
        finish_written(&mut target, &root.join(BACKING))?;
        retire_runtime(&runtime)?;
        initialized?;
        platform::durable::sync_dir(root).map_err(provider)?;
        mount(api, root, created.keybag, created.secret, NEW)
    })();
    outcome.map_err(|why| {
        let next = if root.join(KEYBAG_FILE).is_file() { "Keep its backing, keybag and passphrase. Setup is unfinished; inspect the retained storage before retrying in a new empty directory." }
            else if root.join(BACKING).exists() { "No project state was written. The unfinished backing is preserved; inspect it before retrying in a new empty directory." }
            else { "Nothing of it was kept, so you can try again in the same folder." };
        error("vault_creation", format!("Encrypted project setup at {} could not finish: {}. {next}", root.display(), why.message))
    })?;
    Ok(recovery)
}

fn change(api: &Arc<Api>, root: &FsPath, ask: &mut VaultAsk, progress: &mut Progress, transition: &ProjectTransition) -> Result<VaultChanged, Error> {
    recover_under_guards(root, ask.action != "lock")?;
    require_transition_ready(root, &ask.action)?;
    if ask.action == "encrypt" && encrypted(root) {
        return Err(Error::new(Kind::Conflict, "project_encrypted", "the project is already encrypted"));
    }
    if matches!(ask.action.as_str(), "decrypt" | "rotate" | "passphrase" | "recovery") && !encrypted(root) {
        return Err(Error::new(Kind::Usage, "project_plain", "this project is not encrypted"));
    }
    // Each needs its unlocked view. Locked, the index holds nothing of it to look up (cl-984): it is refused as locked first.
    if matches!(ask.action.as_str(), "decrypt" | "rotate" | "passphrase" | "recovery") {
        let Some(session) = held(root) else {
            return Err(locked(root));
        };
        if entered(&session).secret.is_none() {
            return Err(reauth_required());
        }
    }
    // Two views of one storage would each write into it.
    if ask.action != "lock" && !left_open(root).is_empty() { return Err(locked(root)); }
    // Once an operation: a decrypt's retry finds its view revoked, which opens no project to admit a receipt into.
    if !progress.prepared && matches!(ask.action.as_str(), "encrypt" | "decrypt" | "rotate" | "passphrase" | "recovery") {
        let id = project_id(root).or_else(|| plain_project_id(root)).ok_or_else(|| error("vault_identity", "the project has no verified identity"))?;
        let store = api.projects.transition_store(api, &id, transition)?;
        progress.admit_receipt(&store)?;
        progress.prepared = true;
    }
    let mut recovery_secret = None;
    let mut unfinished = None;
    let mut stale_copies = vec![];
    match ask.action.as_str() {
        "encrypt" => {
            if encrypted(root) { return Err(Error::new(Kind::Conflict, "project_encrypted", "the project is already encrypted")); }
            // Keep the folder registered until convert closes its connections. Its
            // ordinary final drop closes SQLite asynchronously, which can retain
            // Windows file handles across the source-directory rename.
            let (project, created, copies) = first_keys(api, root, new_passphrase(ask)?)?;
            let id = project.id.clone();
            recovery_secret = Some(created.recovery_secret.expose().to_owned());
            // Before its copy is made, so that no stop in between loses it. Only an encrypted project goes by it.
            let store = api.projects.transition_store(api, &id, transition)?;
            api.machines.joined().and_then(|joined| crate::elsewhere::note(&store, &joined, |name| api.calcifer.machine_name_now(name)))
                .map_err(|_| error("project_journal", "the project journal could not be written"))?;
            drop(store);
            unfinished = convert(api, root, created.keybag, created.secret, Times::of(None, ask), progress, transition).inspect_err(|_| undo(root))?;
            stale_copies = copies;
            drop(project);
            // Pages that show it go on as an encrypted project's.
            crate::events::project_vault(&id, &status(root).state);
        }
        "unlock" => {
            progress.phase("opening");
            if !encrypted(root) { return Err(Error::new(Kind::Usage, "project_plain", "this project is not encrypted")); }
            let keybag = Keybag::load(&root.join(KEYBAG_FILE)).map_err(key)?;
            let took = crate::took::Took::new("vault keys");
            let secret = keybag.unlock(credential(ask)?).map_err(key)?;
            drop(took);
            if let Some(session) = held(root) {
                let mut session = entered(&session);
                let times = Times::of(Some(&session), ask);
                if session.mount.is_mounted().map_err(provider)? {
                    if session.keybag.info().key_id != keybag.info().key_id { return Err(error("vault_key", "the active keybag was replaced; close this mount before recovery")); }
                    let worker_scope = ProjectWorkerScope::derive(&secret);
                    let sync_keys = project_vault::sync::SyncKeys::derive(&secret).ok();
                    if let Some(ref scope) = worker_scope {
                        let canonical_view = platform::durable::canonical(session.mount.view()).map_err(provider)?;
                        persist_remote_scope_full(&canonical_view, &keybag, scope, sync_keys.as_ref(), &session.unlocked_remote_scopes)?;
                    }
                    session.secret = Some(secret);
                    session.worker_scope = worker_scope;
                    session.sync_keys = sync_keys;
                    session.keybag = keybag;
                    session.closing = false;
                    session.let_go.clear();
                    revoke(&session.readable);
                    session.readable = Arc::new(AtomicBool::new(true));
                    session.active_ms = super::now_ms();
                    if times.began_ms.is_some() && session.timer.activity() {
                        if times.idle != session.idle {
                            session.idle = times.idle;
                            session.timer.set_idle((times.idle > 0).then_some(times.idle));
                            let _ = session.mount.reauth(times.idle, None, None);
                        }
                        // `reauth` says that nothing works, so its limits come with what holds it: work may, past its maximum.
                        sync_supervisor(root, &mut session, true);
                    } else {
                        (session.idle, session.maximum, session.began_ms) = (times.idle, times.maximum, session.active_ms);
                        session.timer = Times { began_ms: None, ..times }.timer(session.active_ms);
                        let (idle_dl, hard_dl) = session_deadlines(&session);
                        let _ = session.mount.reauth(session.idle, idle_dl, hard_dl);
                        session.last_touch = Some((Instant::now(), 0, idle_dl, hard_dl));
                        let _ = persist_mount_record(root, &session, false);
                    }
                    drop(session);
                    LOCK_NEXT.lock().expect("lock next").remove(root);
                    HOLDING.lock().expect("vault holders").remove(root);
                    say_anew(root);
                    stir();
                } else {
                    session.mount.try_unmount().map_err(provider)?;
                    if let Some(record_path) = &session.record_path { let _ = fs::remove_file(record_path); }
                    if let Some(socket_path) = &session.socket_path { let _ = fs::remove_file(socket_path); }
                    drop(session);
                    ENDERS.lock().unwrap_or_else(PoisonError::into_inner).remove(root);
                    SESSIONS.lock().expect("vault sessions").remove(root);
                    LOCK_NEXT.lock().expect("lock next").remove(root);
                    HOLDING.lock().expect("vault holders").remove(root);
                    // Past its maximum only work held it, which its mount took along: it's opened anew.
                    mount(api, root, keybag, secret, if times.over() { Times { began_ms: None, ..times } } else { times })?;
                }
            } else {
                keep_newer(api, root, &keybag, &secret, progress)?;
                if encrypted(root) { mount(api, root, keybag, secret, Times::of(None, ask))?; }
            }
            // Verify the durable cutover before opening/migrating its SQLite
            // contents, whose legitimate writes would change the copied hash.
            if let Some(record) = conversion(root)?.filter(|record| record.internal) {
                progress.phase("finishing_storage_change");
                // One that was undone has only its folder left.
                let undone = record.plain.is_some() || record.switched.is_none() && !internal_target(&record)?;
                opens_all_the_same(if undone { recover_internal(&record) } else { finish_or_set_aside(root) }, &mut unfinished)?;
            }
            // Open it at this root first: a moved folder is gone from the index by its old path.
            let opened = opened_as_itself(api, root)?;
            let id = opened.id.clone();
            let store = api.projects.transition_store(api, &id, transition)?;
            drop(opened);
            let saves = opens_unsaved(progress.admit_receipt(&store), &mut unfinished)?;
            if unfinished.is_none() && receipt_path(root).is_file() { opens_all_the_same(finish_conversion(root), &mut unfinished)?; }
            let _ = fs::remove_file(root.join(JOURNAL_CLEANUP_FILE));
            crate::events::project_vault(&id, if held(root).is_some() { "unlocked" } else { "plain" });
            if saves { opens_unsaved(progress.finish_receipt(&store, "completed"), &mut unfinished)?; }
        }
        "lock" => {
            if !encrypted(root) { return Err(Error::new(Kind::Usage, "project_plain", "unencrypted projects cannot be locked")); }
            // Locking a locked project is a no-op, after retiring what a dead Calcifer's views left.
            if held(root).is_some() { take_in_before_lock(api, root, progress); close(api, root, transition)?; } else { end_left_open(root)?; if let Err(why) = mark_own_projects(api, root) { not_in_yet(root, &why); } retire_empty_views(root)?; }
        }
        "passphrase" | "recovery" => {
            let session = held(root).ok_or_else(|| locked(root))?;
            let mut session = entered(&session);
            if session.closing || expired(&session) { return Err(locked(root)); }
            let secret = session.secret.as_ref().ok_or_else(reauth_required)?;
            let mut keybag = session.keybag.clone();
            if ask.action == "passphrase" { keybag.change_passphrase(secret, new_passphrase(ask)?).map_err(key)?; }
            else { recovery_secret = Some(keybag.replace_recovery(secret).map_err(key)?.expose().to_owned()); }
            // First, so no crash leaves a new keybag that a sync can't tell from another device's.
            stale_copies = super::vault_sync::keybag_replaced(session.mount.view(), Some(&session.keybag), &keybag)?;
            keybag.save(&root.join(KEYBAG_FILE)).map_err(key)?;
            session.keybag = keybag;
            if session.timer.activity() {
                session.active_ms = super::now_ms();
                sync_supervisor(root, &mut session, false);
            }
        }
        "decrypt" => decrypt(api, root, progress, transition)?,
        "rotate" => {
            let session = held(root).ok_or_else(|| locked(root))?;
            let ((created, copies), times) = {
                let session = entered(&session);
                (super::vault_sync::new_generation(session.mount.view(), &session.keybag, new_passphrase(ask)?)?, Times::of(Some(&session), ask))
            };
            let id = created.keybag.info().project_id;
            recovery_secret = Some(created.recovery_secret.expose().to_owned());
            unfinished = convert(api, root, created.keybag, created.secret, times, progress, transition).inspect_err(|_| undo(root))?;
            if held(root).is_none() {
                unfinished.get_or_insert_with(|| "The project has its new key. It's locked now, as the time it was to stay open has passed meanwhile.".into());
                crate::events::project_vault(&id, &status(root).state);
            }
            stale_copies = copies;
        }
        _ => return Err(Error::new(Kind::Usage, "vault_action", "unknown local vault action")),
    }
    if matches!(ask.action.as_str(), "encrypt" | "unlock") && let Err(why) = take_in(api, root, progress) { not_in_yet(root, &why); }
    if matches!(ask.action.as_str(), "encrypt" | "decrypt" | "rotate" | "passphrase" | "recovery") {
        let recorded = project_id(root).or_else(|| plain_project_id(root)).ok_or_else(|| error("vault_identity", "the changed project has no verified identity")).and_then(|id| {
            // A conversion replaced the view its runs were owned under: the next open owns them again.
            if matches!(ask.action.as_str(), "encrypt" | "decrypt" | "rotate") { api.calcifer.retire_project(&id); }
            let store = api.projects.transition_store(api, &id, transition)?;
            if ask.action == "encrypt" { forget_elsewhere(api, root, &id, &store); }
            progress.finish_receipt(&store, "completed")
        });
        match recorded {
            Err(why) if recovery_secret.is_some() => { unfinished.get_or_insert_with(|| changed_but(&why)); }
            recorded => recorded?,
        }
    }
    Ok(VaultChanged { vault: status(root), recovery_secret, ended: vec![], skipped_files: progress.skipped(), unsaved: vec![], deferred: vec![], owed: owed_said(root), unfinished, stale_copies })
}

/// What joined computers still have of a project's runs from before it was encrypted, by its folder: said with its status while it's open.
static ELSEWHERE: LazyLock<Mutex<BTreeMap<PathBuf, Vec<String>>>> = LazyLock::new(Mutex::default);

pub(crate) fn still_elsewhere(root: &FsPath, said: Vec<String>) {
    let mut elsewhere = ELSEWHERE.lock().expect("elsewhere");
    // A lock takes the session first, then what was said.
    if said.is_empty() || held(root).is_none() { elsewhere.remove(root); } else { elsewhere.insert(root.to_owned(), said); }
}

/// Joined computers forget the runs they made of project `id`: the answer says what can't go now, and the rest begins once the project is
/// let go, by opening it (`journal::go_on`).
fn forget_elsewhere(api: &Arc<Api>, root: &FsPath, id: &str, store: &impl RunJournal) {
    let runs = crate::elsewhere::left(store).unwrap_or_default();
    if runs.is_empty() { return; }
    let runtime = tokio::runtime::Handle::current();
    still_elsewhere(root, runtime.block_on(api.machines.still_there(runs)));
    let (api, id) = (api.clone(), id.to_owned());
    runtime.spawn(async move { drop(api.projects.store(&api, &id).await) });
}

/// Cleaning up after the project's last storage change, as an unlock does: a folder that can't go doesn't keep the project shut. The
/// answer names it.
fn opens_all_the_same(cleaned_up: Result<(), Error>, unfinished: &mut Option<String>) -> Result<(), Error> {
    match cleaned_up {
        Err(why) if why.code == "vault_cleanup_pending" => {
            *unfinished = Some(format!("The project is unlocked, but Cozy couldn't clean up after its last storage change: {}", why.message));
            Ok(())
        }
        cleaned_up => cleaned_up,
    }
}

/// What a disk that refuses each save has of the project can still be read, so an unlock goes on without its record. Whether that's saved.
fn opens_unsaved(recorded: Result<(), Error>, unfinished: &mut Option<String>) -> Result<bool, Error> {
    match recorded {
        Err(why) if why.code == super::folder::DISK_FAILED => {
            let said = unfinished.take().map(|said| format!("{}. It also", said.trim_end_matches('.')));
            *unfinished = Some(format!("{} can't save anything now: {}", said.as_deref().unwrap_or("The project is unlocked, but it"), why.message));
            Ok(false)
        }
        recorded => recorded.map(|()| true),
    }
}

/// After an unlock that failed for `why`: what it opened closes, its view gone and its keys with it. One that can't go yet stays closing:
/// nothing more reads it, and it locks as what holds it ends.
fn shut_again(api: &Arc<Api>, root: &FsPath, transition: &ProjectTransition, mut why: Error) -> Error {
    if let Some(session) = held(root) { mark_closing(&mut entered(&session)); }
    if let Err(left) = close(api, root, transition) && held(root).is_some() {
        let said = why.message.trim_end_matches('.');
        why.message = format!("{said}. The project isn't locked again yet: {}", left.message);
    }
    why
}

/// What holds an unlocked vault open: why, whether its end stirs the vault clock (one that doesn't is looked at again shortly), and how
/// (cl-1082): work going holds both clocks; a run its machine hasn't begun, its driver or a client following it, only the idle one.
/// `runs`: only the project's runs hold it, so a lock past its limit waits on their machine (cl-1064).
#[derive(Clone, Copy)]
struct Work { why: &'static str, told: bool, held: Hold, runs: bool }

/// What holds an unlocked vault open now, if anything: a request, a private process, a run saving its outputs, a render, cut or file
/// move, a reader, a run not settled or its driver, a client following a run, a run's submission.
fn working(api: &Arc<Api>, root: &FsPath) -> Option<Work> {
    if api.projects.active_requests(root) { return Some(Work { why: "a project request being answered", told: true, held: Hold::Working, runs: false }); }
    at_work(api, root)
}

/// [`working`] but a request in flight, which no transition waits for: what a rename refuses on, as it ends none of it.
fn at_work(api: &Arc<Api>, root: &FsPath) -> Option<Work> {
    let going = |why, told| Some(Work { why, told, held: Hold::Working, runs: false });
    let running = |why, told| Some(Work { why, told, held: Hold::Working, runs: true });
    let waiting = Some(Work { why: "a run its machine hasn't begun", told: true, held: Hold::Waiting, runs: true });
    let following = FOLLOWING.lock().expect("vault followers").contains_key(root);
    let projects = api.projects.now_open();
    let submitting = api.projects.submitting(root);
    let Some(project) = projects.iter().find(|project| project.root == root) else {
        return if following { going("a client following a run", true) } else if submitting { waiting } else { None };
    };
    if api.calcifer.exporting_into(&project.id).is_some() { return running("a run saving its outputs", false); }
    // Tried, never waited on: the clock's one thread mustn't wait on a render's end, which holds it waiting for the writer.
    if project.walking.try_lock().map_or(true, |walking| *walking) { return going("a render", true); }
    if project.moving.try_lock().is_err() || project.cutting.try_lock().is_err() { return going("a move or cut", true); }
    // Now or not at all: the clock's one thread looks at every vault. A storage change's end wakes it.
    let Some(inspection) = inspection_now(root) else { return going("a storage change", true) };
    let Ok(store) = super::Projects::inspection_of(api, project.clone(), &inspection) else { return going("a journal it cannot read", false) };
    // The inspection authority can read already-accepted work even if an idle
    // deadline just expired. Public viewing admission is deliberately stricter.
    let (Ok(sent), Ok(here), Ok(unstarted)) = (store.unsettled(), store.unsettled_here(), store.unsettled_unstarted()) else {
        return going("a journal it cannot read", false);
    };
    // A run its machine began holds both clocks (owner 11-11: "runs count as activity"), and so does a driver whose run did: one
    // settling or handing on its outputs (cl-1060).
    // A rewrite made ahead that only stands in line holds neither: nobody asked for it, and the films before it may take hours (cl-1855).
    let counts = |id: &crate::RunId| !store.run(id.as_str()).ok().flatten().is_some_and(|row| api.calcifer.rewrite_in_line(&row));
    let sent: Vec<_> = sent.into_iter().filter(counts).collect();
    if !here.is_empty() || sent.iter().any(|id| !unstarted.contains(id)) { return running("runs not settled", true); }
    let driven: Vec<_> = api.calcifer.driven_into(&project.id).into_iter().filter(counts).collect();
    if driven.iter().any(|id| !unstarted.contains(id)) { return running("a run not yet settled", false); }
    if !sent.is_empty() || !driven.is_empty() || following || submitting { waiting } else { None }
}

/// A sweeper's reason, said at most every 10 seconds per project: a test's diagnostics name what kept a vault open.
fn say(root: &FsPath, what: &'static str, said: impl FnOnce() -> String) {
    static SAID: LazyLock<Mutex<BTreeMap<(PathBuf, &'static str), std::time::Instant>>> = LazyLock::new(Mutex::default);
    let now = std::time::Instant::now();
    let mut times = SAID.lock().expect("vault sayings");
    if times.get(&(root.to_owned(), what)).is_some_and(|at| now.duration_since(*at) < Duration::from_secs(10)) { return; }
    times.insert((root.to_owned(), what), now);
    tracing::warn!("a project: {}", said());
}

/// Whether every run of the project at `root` has finished driving and settled in its journal.
/// Exporters are paused cleanly by `stop_saves` rather than waited out here (`cl-1374` §6).
fn runs_settled(api: &Arc<Api>, root: &FsPath) -> bool {
    if let Some(id) = project_id(root) && api.calcifer.held_into(&id) {
        return false;
    }
    let mounted = !encrypted(root) || held(root).is_some_and(|session| entered(&session).mount.is_mounted().unwrap_or(false));
    if !mounted {
        return true;
    }
    !api.projects.now_open().iter().any(|project| project.root == root && api.calcifer.held_into(&project.id)) && !runs_out(api, root)
}

/// Whether the journal of `root`'s project has a run that hasn't settled, or can't say.
fn runs_out(api: &Arc<Api>, root: &FsPath) -> bool {
    api.projects.now_open().iter().filter(|project| project.root == root).any(|project| {
        let Ok(inspection) = inspection(root) else { return true };
        let Ok(store) = api.projects.inspection_store(api, &project.id, &inspection) else { return true };
        !store.unsettled().is_ok_and(|runs| runs.is_empty()) || !store.unsettled_here().is_ok_and(|runs| runs.is_empty())
    })
}

/// Request cancellation in the owning journal before the exclusive close gate,
/// so existing drivers can still settle their bounded work transactions.
fn end_work(api: &Arc<Api>, root: &FsPath) -> Result<Vec<u64>, Error> {
    let (id, locks) = (project_id(root).or_else(|| plain_project_id(root)), encrypted(root));
    let runs = || id.as_ref().map_or(Ok(vec![]), |id| api.calcifer.cancel_all(id, locks)).map_err(refused("run_cancel", "the project's work could not be cancelled"));
    let open = || api.projects.now_open().into_iter().filter(|project| project.root == root);
    // Before its runs end, which take their questions with them.
    for project in open().filter(|_| locks) {
        if let Err(error) = super::chat_line::locked(api, &project) {
            tracing::warn!("what was written to a chat isn't kept through a lock: {}", error.code);
        }
    }
    // First, so each says that it was the lock.
    let mut ended = BTreeSet::from_iter(runs()?);
    #[cfg(test)]
    while api.calcifer.unstopped.try_lock().is_err() { std::thread::sleep(Duration::from_millis(5)); }
    let all = [super::format::ALL.to_owned()];
    let why = if locks { super::BY_LOCK } else { "the project was moved to the trash" };
    for project in open() {
        let cancelled = super::cancelled(api, &project, &all, &[], &|name| format!("{name}: {why}")).map_err(|refused| refused.0)?;
        ended.extend(cancelled.canceled);
    }
    ended.extend(runs()?);
    Ok(ended.into_iter().collect())
}

/// Where a project's folder goes (cl-1097): renamed where it is, or to the OS trash.
pub(super) enum Relocation { Rename(PathBuf), Trash }

/// Project `root`'s folder moved as `to` says, once nothing of it is open (cl-1097), as a person would move it by hand: what the index
/// keeps of it follows (a rename) or goes (the trash, as a folder found gone does). An unlocked encrypted project locks first, which
/// needs no secret: its mounted view is bound to the folder. The trash ends its runs first; a rename ends none, and waits on no render:
/// its results land by the folder's path. Where the trash keeps it, when the OS says.
pub(super) fn relocate(api: &Arc<Api>, root: &FsPath, to: &Relocation) -> Result<Option<PathBuf>, Error> {
    let busy = |why: &str| Error::new(Kind::Conflict, "project_busy", format!("It's {why}. Try again once that's done."));
    if let Relocation::Rename(_) = to {
        let projects = api.projects.now_open();
        if let Some(project) = projects.iter().find(|project| project.root == root) {
            if project.walking.try_lock().map_or(true, |walking| *walking) { return Err(busy("rendering")); }
            if api.calcifer.exporting_into(&project.id).is_some() || api.calcifer.writing_into(&project.id).is_some() { return Err(busy("saving a run's results")); }
        }
    }
    if held(root).is_some() {
        // A request in flight is no reason to refuse: the lock below waits for none (xs-215).
        if let Relocation::Rename(_) = to { if let Some(work) = at_work(api, root).filter(|work| work.told) { return Err(busy(work.why)); } }
        let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        operate(api, root, &mut ask, &mut Progress::quiet())?;
        // Locking still, its runs settling: the sweeper closes it, and says so.
        if !stirred_until(Instant::now() + LOCK_DRAIN, || held(root).is_none()) { return Err(busy("still locking")); }
    }
    let _operation = operating(root);
    // From here no new request opens it (`view` answers `vault_busy`), and the index keeps it while it moves: a listing never takes the
    // old path for a folder gone.
    if matches!(to, Relocation::Trash) && !encrypted(root) { end_work(api, root)?; }
    let _converting = Converting::begin(root);
    // A move to the trash closes the project: reads of it are refused while it has it. A rename's queue behind it.
    let closes = if matches!(to, Relocation::Trash) { Closing::Closes } else { Closing::Stays };
    let transition = transition(api, root, closes, Instant::now() + LOCK_DRAIN)?;
    forget_with(api, root, &transition, false)?;
    let store = api.calcifer.store();
    let moved = match to {
        Relocation::Rename(next) => {
            // Its machine side closes as a lock closes it: nothing there holds the old place (an encrypted one's closed as it locked).
            if !encrypted(root) {
                tokio::runtime::Handle::current().block_on(crate::private_io::close_private_project(api, root))?;
                crate::runs::files::release_private(root)?;
                if let Some(id) = plain_project_id(root) { api.calcifer.retire_project(&id); }
            }
            fs::rename(root, next).map_err(|e| Error::new(Kind::Conflict, "project_rename", format!("Couldn't rename {}: {e}", root.display())))?;
            store.project_moved(root, next).map_err(|e| error("vault_index", e.to_string()))?;
            if !encrypted(next) { crate::private_io::moved(root, next)?; }
            if let Some(id) = plain_project_id(next).or_else(|| project_id(next)) {
                if let Err(e) = register_plain_root(next, &id) { tracing::warn!("a project: its new name isn't kept yet: {}", e.code); }
            }
            None
        }
        Relocation::Trash => {
            // What the machine holds open there keeps the folder in place on Windows; a run still ending is no reason to refuse.
            if !encrypted(root) && api.machines.local.running() {
                if let Err(e) = tokio::runtime::Handle::current().block_on(crate::private_io::close_private_project(api, root)) { tracing::warn!("a project: its machine still has it open as it goes: {}", e.code); }
            }
            platform::trash::put(root).map_err(|e| Error::new(Kind::Unavailable, "project_trash", format!("Couldn't move {} to the trash: {e}", root.display())))?
        }
    };
    drop(transition);
    Ok(moved)
}

fn require_transition_ready(root: &FsPath, action: &str) -> Result<(), Error> {
    if matches!(action, "encrypt" | "rotate" | "decrypt") && conversion(root)?.is_some() {
        return Err(Error::new(Kind::Conflict, "vault_cleanup_pending", "finish the previous storage conversion before starting another")
            .remedy("unlock the project again to complete its pending journal and source cleanup")
            .next("cozy vault unlock"));
    }
    Ok(())
}

pub(super) struct Converting(PathBuf);
impl Converting {
    /// None while another change of it is going.
    pub(super) fn begin(root: &FsPath) -> Option<Self> {
        let root = guarded(root);
        CONVERTING.lock().expect("vault conversions").insert(root.clone()).then(|| Self(root))
    }
}
fn converting(root: &FsPath) -> bool {
    let root = guarded(root);
    CONVERTING.lock().expect("vault conversions").contains(&root)
}
/// Whether a change of `root`'s storage is going, or isn't finished.
pub(super) fn changing(root: &FsPath) -> bool { converting(root) || exists(&receipt_path(root)).unwrap_or(true) }
impl Drop for Converting { fn drop(&mut self) { CONVERTING.lock().expect("vault conversions").remove(&self.0); } }

/// Only paths created by this conversion are ever recovered or retired. This receipt is durable
/// before either rename, so losing Calcifer between them cannot lose the registered project path.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Conversion {
    root: PathBuf, staged: PathBuf, saved: PathBuf, key_id: String,
    remove_source: bool,
    #[serde(default)]
    source_id: Option<[u64; 2]>,
    #[serde(default)]
    root_id: Option<[u64; 2]>,
    #[serde(default)]
    staged_id: Option<[u64; 2]>,
    #[serde(default)]
    ready: bool,
    #[serde(default)]
    internal: bool,
    #[serde(default)]
    source_key: Option<String>,
    #[serde(default)]
    backing_id: Option<[u64; 2]>,
    /// The replacement's files were read back and matched what was copied, before anything used them. Only then may the source
    /// go, and it may from then on: the project's use changes its files.
    #[serde(default)]
    verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    plain: Option<PlainConversion>,
    /// The source's files and what each holds, by their paths in the project: what shows if a copy of the folder has them all.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    source_files: Files,
    /// The encrypted replacement's, once it's written. A decrypted one's list is with it ([`TRANSITION_VERIFY`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    target_files: Files,
    /// Found in a copy of the project's folder, not the one it was written for ([`own_copy`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    copied: bool,
    /// Until [`settle_copy`] is done with a copy: whether the replacement was the project already.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    switched: Option<bool>,
    /// The side [`settle_copy`] decided on, of the source and its replacement: from then on the folder has only that one's files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    settled: Option<usize>,
    /// No change made it: the folder had the project in both forms ([`keep_newer`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    forms: bool,
}

/// Files by their paths in the project, and the SHA-256 of what each holds.
type Files = Vec<(PathBuf, [u8; 32])>;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct PlainConversion {
    project_id: String,
    generation: u64,
    #[serde(default)]
    ready: bool,
    #[serde(default)]
    source_id: [u64; 2],
    #[serde(default)]
    staged_id: [u64; 2],
    #[serde(default)]
    cleanup_started: bool,
}

fn directory_id(path: &FsPath) -> Result<[u64; 2], Error> {
    let metadata = fs::symlink_metadata(path).map_err(io)?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() { return Err(error("vault_recovery", "a conversion directory was replaced")); }
    let id = platform::durable::FileId::at(path).map_err(provider)?;
    Ok([id.dev, id.ino])
}

/// Where a test stops a storage change: before each step a crash can come between.
#[cfg(test)]
use decrypt_tests::step;
#[cfg(not(test))]
fn step() -> Result<(), Error> { Ok(()) }

/// Saves the first receipt of a storage change. If it can't, the change's two folders, still empty, go again.
fn begin_conversion(record: &Conversion) -> Result<(), Error> {
    save_conversion(record).inspect_err(|_| for made in [&record.staged, &record.saved] { let _ = fs::remove_dir(made); })
}

fn save_conversion(record: &Conversion) -> Result<(), Error> {
    step()?;
    let path = receipt_path(&record.root);
    platform::durable::replace(&path, &serde_json::to_vec(record).map_err(|e| error("vault_recovery", e))?, 0o600).map_err(provider)
}

/// One of Cozy's records in a project's folder. What a copy has there may not be a file.
fn read_record(path: &FsPath) -> Option<Vec<u8>> {
    fs::symlink_metadata(path).ok()?.is_file().then(|| fs::read(path).ok())?
}

fn receipt_path(root: &FsPath) -> PathBuf {
    root.join(TRANSITION_RECEIPT)
}

/// An opaque transition receipt is public control metadata; filenames and file
/// hashes used for verification stay in this manifest inside the target cipher.
#[derive(serde::Serialize, serde::Deserialize)]
struct VerifiedSnapshot { files: Files }

/// What a snapshot leaves out: itself, and what macOS keeps of its own on each volume.
fn unlisted(path: &FsPath) -> bool {
    matches!(path.components().next().and_then(|part| part.as_os_str().to_str()), Some(TRANSITION_VERIFY | ".fseventsd" | ".Spotlight-V100"))
}

fn snapshot_files(root: &FsPath, at: &FsPath, files: &mut Files) -> Result<(), Error> {
    for entry in fs::read_dir(at).map_err(io)? {
        let entry = entry.map_err(io)?;
        let path = entry.path();
        let relative = path.strip_prefix(root).map_err(|_| error("vault_verify", "a snapshot path escaped its project"))?;
        if unlisted(relative) { continue; }
        let kind = entry.file_type().map_err(io)?;
        if kind.is_dir() { snapshot_files(root, &path, files)?; }
        else if kind.is_file() { files.push((relative.to_owned(), hash(&path)?)); }
        else { return Err(error("vault_verify", "a storage snapshot contains an unsupported file")); }
    }
    Ok(())
}

/// An encrypted project's own files as they are on the disk, its view closed.
fn encrypted_files(root: &FsPath) -> Result<Files, Error> {
    let mut files = vec![(PathBuf::from(KEYBAG_FILE), hash(&root.join(KEYBAG_FILE))?)];
    snapshot_files(root, &root.join(BACKING), &mut files)?;
    files.sort();
    Ok(files)
}

/// Those of an unencrypted one at `source`, which `found` was the inventory of.
fn unencrypted_files(source: &FsPath, found: &Progress) -> Result<Files, Error> {
    let mut files = vec![];
    for path in found.planned.iter().filter(|path| ![KEPT_COPIES, TRANSITION_VERIFY].iter().any(|own| *path == FsPath::new(own))) {
        files.push((path.clone(), hash(&source.join(path))?));
    }
    files.sort();
    Ok(files)
}

/// Beside the copy at `view`, what it must hold for its original to go: what was `read` there. A list made of the copy would
/// have in it what the disk lost of it.
fn save_snapshot(view: &FsPath, read: &Files) -> Result<(), Error> {
    let mut files: Files = read.iter().filter(|(path, _)| !unlisted(path)).cloned().collect();
    files.sort();
    let bytes = serde_json::to_vec(&VerifiedSnapshot { files }).map_err(|why| error("vault_verify", why))?;
    platform::durable::replace(&view.join(TRANSITION_VERIFY), &bytes, 0o600).map_err(provider)
}

/// Whether `view` still holds each file its snapshot lists: with `contents` byte for byte, else by name. What can't be shown to is
/// a no; only storage that can't be read now, and may be on a retry, is an error.
fn snapshot_holds(view: &FsPath, contents: bool) -> Result<bool, Error> {
    let gone = |why: &std::io::Error| why.kind() == std::io::ErrorKind::NotFound;
    let bytes = match fs::read(view.join(TRANSITION_VERIFY)) {
        Err(why) if gone(&why) => return Ok(false),
        read => read.map_err(io)?,
    };
    let Ok(snapshot) = serde_json::from_slice::<VerifiedSnapshot>(&bytes) else { return Ok(false) };
    for (relative, expected) in snapshot.files {
        if relative.is_absolute() || relative.components().any(|part| !matches!(part, std::path::Component::Normal(_))) { return Ok(false); }
        let path = view.join(relative);
        let metadata = match fs::symlink_metadata(&path) {
            Err(why) if gone(&why) => return Ok(false),
            read => read.map_err(io)?,
        };
        if !metadata.is_file() || metadata.file_type().is_symlink() || (contents && hash(&path)? != expected) { return Ok(false); }
    }
    Ok(true)
}

fn unverified(source: &FsPath) -> Error {
    error("vault_verify", format!("the replacement project's files don't match what was copied; the original is kept at {}", source.display()))
}

fn move_children(source: &FsPath, target: &FsPath, skip: &[PathBuf]) -> Result<(), Error> {
    let mut entries = fs::read_dir(source).map_err(io)?.collect::<Result<Vec<_>, _>>().map_err(io)?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let from = entry.path();
        if skip.iter().any(|path| path == &from) { continue; }
        let to = target.join(entry.file_name());
        if exists(&to)? { return Err(error("vault_recovery", "a storage destination already exists; both copies were preserved")); }
        step()?;
        put(&from, &to).map_err(io)?;
        platform::durable::sync_dir(source).map_err(provider)?;
        platform::durable::sync_dir(target).map_err(provider)?;
    }
    Ok(())
}

/// Renames `from` to `to`, also a read-only folder, or out of or into one.
fn put(from: &FsPath, to: &FsPath) -> std::io::Result<()> { in_read_only(&[from, up(from), up(to)], || fs::rename(from, to)) }

fn up(at: &FsPath) -> &FsPath { at.parent().unwrap_or(at) }

/// Does `change`. If it's refused, it's done with those of `folders` writable that are read-only, which they then are again.
fn in_read_only(folders: &[&FsPath], change: impl Fn() -> std::io::Result<()>) -> std::io::Result<()> {
    match change() {
        Err(why) if why.kind() == std::io::ErrorKind::PermissionDenied => {
            #[cfg(unix)]
            let _writable: Vec<_> = folders.iter().filter_map(|folder| Writable::new(folder)).collect();
            #[cfg(not(unix))]
            let _ = folders;
            change()
        }
        done => done,
    }
}

/// A read-only folder that's writable while this is held, wherever it's moved.
#[cfg(unix)]
struct Writable(fs::File, fs::Permissions);

#[cfg(unix)]
impl Writable {
    fn new(folder: &FsPath) -> Option<Self> {
        use std::os::unix::fs::PermissionsExt as _;
        let folder = fs::File::from(own_folder(rustix::fs::CWD, folder).ok()??);
        let was = folder.metadata().ok()?.permissions();
        if was.mode() & 0o200 != 0 { return None; }
        folder.set_permissions(fs::Permissions::from_mode(0o700)).ok()?;
        Some(Self(folder, was))
    }
}

#[cfg(unix)]
impl Drop for Writable { fn drop(&mut self) { let _ = self.0.set_permissions(self.1.clone()); } }

/// The folder `name` in `at`, open. None if it's anything else, a link too.
#[cfg(unix)]
fn own_folder(at: impl std::os::fd::AsFd, name: impl rustix::path::Arg) -> std::io::Result<Option<std::os::fd::OwnedFd>> {
    use rustix::{fs::{Mode, OFlags}, io::Errno};
    match rustix::fs::openat(at, name, OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC, Mode::empty()) {
        Err(Errno::NOTDIR | Errno::LOOP | Errno::NOENT) => Ok(None),
        folder => Ok(Some(folder?)),
    }
}

fn root_control_paths(record: &Conversion) -> Vec<PathBuf> {
    vec![record.staged.clone(), record.saved.clone(), record.root.join(RUNTIME_DIR), record.root.join(TRANSITION_RECEIPT), record.root.join(KEPT_COPIES)]
}

/// Only exact recorded directories may be moved or retired, including recovery after restart.
fn verify_owned_directories(record: &Conversion) -> Result<(), Error> {
    for (path, expected) in [(&record.staged, record.staged_id.or_else(|| record.plain.as_ref().map(|plain| plain.staged_id))),
        (&record.saved, record.source_id.or_else(|| if record.internal { None } else { record.plain.as_ref().map(|plain| plain.source_id) }))] {
        if exists(path)? && expected != Some(directory_id(path)?) {
            return Err(error("vault_recovery", "a recorded storage directory changed or has no verified identity; all copies were preserved"));
        }
    }
    if record.internal && record.root_id != Some(directory_id(&record.root)?) {
        return Err(error("vault_recovery", "the project directory changed during storage conversion; all copies were preserved"));
    }
    Ok(())
}

fn internal_target(record: &Conversion) -> Result<bool, Error> {
    Ok(Keybag::load(&record.root.join(KEYBAG_FILE)).is_ok_and(|bag| bag.info().key_id == record.key_id)
        && record.backing_id.is_some_and(|expected| directory_id(&record.root.join(BACKING)).ok() == Some(expected)))
}

/// Whether the change can end with its project closed: its source is gone already, or nothing was written to the replacement since it was
/// read back, each of its files having last changed before its receipt did.
fn ends_closed(record: &Conversion) -> Result<bool, Error> {
    if record.copied { return Ok(false); }
    if emptied(&record.saved)? { return Ok(true); }
    if record.target_files.is_empty() { return Ok(false); }
    let since = platform::durable::changed(&receipt_path(&record.root)).map_err(provider)?;
    for (path, held) in &record.target_files {
        let at = record.root.join(path);
        if !exists(&at)? { return Ok(false); }
        // The keybag itself was moved there.
        let kept = if path == FsPath::new(KEYBAG_FILE) { hash(&at)? == *held } else { platform::durable::changed(&at).map_err(provider)? <= since };
        if !kept { return Ok(false); }
    }
    Ok(true)
}

/// Project-contained transitions never rename the project root. A crash can
/// leave members in either owned subdirectory; it cannot strand another project
/// beside the directory the user copies or deletes.
fn recover_internal(record: &Conversion) -> Result<(), Error> {
    verify_owned_directories(record)?;
    if record.plain.is_none() && !record.ready {
        if record.root_id != Some(directory_id(&record.root)?) || !emptied(&record.saved)? {
            return Err(error("vault_recovery", "the original project changed before storage cutover; all copies were preserved"));
        }
        return undo_stage(record);
    }
    if let Some(plain) = &record.plain {
        if !plain.ready {
            if !original_plain_source(record, &record.root)? {
                return Err(error("vault_recovery", "the original encrypted source could not be verified; all copies were preserved"));
            }
            return undo_stage(record);
        }
        forget_lacks(&record.root)?;
        if !plain.cleanup_started && !record.saved.exists() { fs::create_dir(&record.saved).map_err(io)?; }
        for name in [BACKING, KEYBAG_FILE] {
            let source = record.root.join(name);
            if !exists(&source)? { continue; }
            let target = record.saved.join(name);
            if exists(&target)? { return Err(error("vault_recovery", "both encrypted source copies exist; inspect them before retrying")); }
            step()?;
            fs::rename(source, target).map_err(io)?;
            platform::durable::sync_dir(&record.root).map_err(provider)?;
            platform::durable::sync_dir(&record.saved).map_err(provider)?;
        }
        if record.staged.exists() {
            move_children(&record.staged, &record.root, &[record.staged.join(RUNTIME_DIR)])?;
        }
        if plain_project_id(&record.root).as_deref() != Some(plain.project_id.as_str()) {
            return Err(error("vault_recovery", "the ordinary replacement project identity did not verify"));
        }
        if !plain.cleanup_started {
            // Verified before the switch, a file may have been edited since, but none may be missing. An earlier build's wasn't yet.
            if !snapshot_holds(&record.root, !record.verified)? { return Err(unverified(&record.saved)); }
            let mut cleaning = Conversion { verified: true, ..record.clone() };
            cleaning.plain.as_mut().expect("plaintext conversion").cleanup_started = true;
            save_conversion(&cleaning)?;
        }
        // A copy's place on this computer's machine is settled as it opens, with the id it has then: this one may still be its original's.
        if record.copied { crate::private_io::descriptor_for_mounted(&record.root, &plain.project_id, plain.generation)?; } else {
            match crate::private_io::retained_scope(&record.root, &plain.project_id)? {
                Some(scope) if scope.storage.generation == plain.generation => {},
                Some(_) => return Err(error("vault_recovery", "the plaintext execution generation changed")),
                None => { crate::private_io::descriptor_for_mounted(&record.root, &plain.project_id, plain.generation)?; },
            }
            register_plain_root(&record.root, &plain.project_id)?;
        }
        step()?;
        let gone = if record.saved.exists() { delete(&record.saved).map_err(|why| undeleted(&record.saved, why)) } else { Ok(()) };
        remove_stage(&record.staged).and(gone)?;
        return over(record);
    }

    if internal_target(record)? {
        // Open or unused, it no longer needs its source. Used and locked again, it keeps it until someone opens it. With its source gone,
        // the receipt goes at once: it names the source's files.
        if record.verified && (held(&record.root).is_some() || ends_closed(record)?) && let Err(why) = finish_conversion(&record.root) {
            once(&record.root, "conversion", &why.code, || format!("a project's last storage change isn't cleaned up yet: {}", why.code));
        }
        return Ok(());
    }
    let restored = |id: Option<&str>| match &record.source_key {
        Some(key_id) => Keybag::load(&record.root.join(KEYBAG_FILE)).is_ok_and(|bag| &bag.info().key_id == key_id),
        None => plain_project_id(&record.root).is_some_and(|at| id.is_none_or(|id| at == id)),
    };
    // Nothing moved yet, or all of it is back: the source is whole in its place, and the stage, which an earlier try may have
    // partly removed, is only a copy.
    if emptied(&record.saved)? && restored(None) { return undo_stage(record); }
    let target = Keybag::load(&record.staged.join(KEYBAG_FILE))
        .map_err(|_| error("vault_recovery", "the replacement keybag is unavailable; all project copies were preserved"))?;
    if target.info().key_id != record.key_id {
        return Err(error("vault_recovery", "the replacement keybag changed; all copies were preserved"));
    }
    // The backing is moved before its keybag is committed. Put that exact owned
    // backing back in the stage before rolling the untouched source members back.
    if !exists(&record.staged.join(BACKING))? && exists(&record.root.join(BACKING))? {
        if record.backing_id != Some(directory_id(&record.root.join(BACKING))?) {
            return Err(error("vault_recovery", "the replacement backing changed; all copies were preserved"));
        }
        fs::rename(record.root.join(BACKING), record.staged.join(BACKING)).map_err(io)?;
    }
    if record.saved.exists() { move_children(&record.saved, &record.root, &[])?; }
    if !restored(Some(&target.info().project_id)) { return Err(error("vault_recovery", "the original project identity could not be restored; all copies were preserved")); }
    undo_stage(record)
}

/// Whether `directory` holds nothing, or is gone.
fn emptied(directory: &FsPath) -> Result<bool, Error> {
    Ok(!exists(directory)? || fs::read_dir(directory).map_err(io)?.next().is_none())
}

/// After a storage change that failed, what it made goes at once, not at the next look.
fn undo(root: &FsPath) {
    if let Err(why) = recover_under_guards(root, false) { tracing::warn!("a project: a storage change that failed isn't cleaned up yet: {}", why.code); }
}

/// Ends a storage change whose source is in its place.
fn undo_stage(record: &Conversion) -> Result<(), Error> {
    if record.saved.exists() { fs::remove_dir(&record.saved).map_err(io)?; }
    remove_stage(&record.staged)?;
    clear_conversion(record)
}

/// Lets go of a change that's through or undone, and of a decryption's list.
fn over(record: &Conversion) -> Result<(), Error> {
    clear_conversion(record)?;
    if record.plain.as_ref().is_some_and(|plain| plain.ready) { let _ = fs::remove_file(record.root.join(TRANSITION_VERIFY)); }
    Ok(())
}

fn conversion(root: &FsPath) -> Result<Option<Conversion>, Error> {
    let path = receipt_path(root);
    if !exists(&path)? { return Ok(None); }
    if !fs::symlink_metadata(&path).map_err(io)?.is_file() { return Err(error("vault_recovery", "the conversion receipt isn't an ordinary file")); }
    let bytes = fs::read(path).map_err(io)?;
    let mut record: Conversion = serde_json::from_slice(&bytes).map_err(|_| error("vault_recovery", "invalid conversion receipt"))?;
    // Another directory than the change was made in: a copy of the project's folder, or the project put back from one.
    let elsewhere = record.internal && (record.switched.is_some() || record.root_id.is_some() && record.root_id != Some(directory_id(root)?));
    record.copied |= elsewhere;
    if record.internal && record.root != root {
        // The same folder, and still where the receipt says too: it is mounted at two paths, and a change going on is known by that one.
        if !elsewhere && real(&record.root) != real(root) && directory_id(&record.root).ok() == record.root_id {
            return Err(error("vault_recovery", format!("the project's storage was last changed at {}, which is this same folder; open it there", record.root.display())));
        }
        // Renamed or copied, what the receipt names in the folder went with it.
        for path in [&mut record.staged, &mut record.saved] {
            if let Ok(inside) = path.strip_prefix(&record.root) { *path = root.join(inside); }
        }
        record.root = root.to_owned();
    }
    // RC 0.25's earlier transition receipt put these identities on the outer record.
    if let Some(plain) = &mut record.plain {
        plain.ready |= record.ready;
        if plain.source_id == [0, 0] { plain.source_id = record.source_id.unwrap_or([0, 0]); }
        if plain.staged_id == [0, 0] { plain.staged_id = record.staged_id.unwrap_or([0, 0]); }
    }
    let parent = if record.internal { Some(root) } else { root.parent() };
    if record.root != root || record.staged.parent() != parent || record.saved.parent() != parent
        || !record.staged.file_name().is_some_and(|name| name.to_string_lossy().starts_with(".cozy-vault-stage-"))
        || !record.saved.file_name().is_some_and(|name| name.to_string_lossy().starts_with(".cozy-project-source-")) {
        return Err(error("vault_recovery", "conversion receipt does not describe this project"));
    }
    if elsewhere {
        // Settled halfway, it may have been copied again.
        if record.root_id != Some(directory_id(root)?) { record.settled = None; }
        own_copy(&mut record)?;
        if record.switched.is_none() {
            // The receipt may have been copied before the replacement was in place.
            record.switched = Some(record.plain.as_ref().map_or_else(|| has_keys(root, &record.key_id), |plain| plain.ready || root.join(super::db::DB).is_file()));
        }
    }
    Ok(Some(record))
}

fn has_keys(at: &FsPath, key_id: &str) -> bool {
    Keybag::load(&at.join(KEYBAG_FILE)).is_ok_and(|bag| bag.info().key_id == key_id)
}

/// A copy has the original's receipt, whose directory ids say nothing of the copy's own folders. The change is finished or undone
/// with those, as they are now, and none of it counts as verified: the copying may have missed a file.
fn own_copy(record: &mut Conversion) -> Result<(), Error> {
    let id = |path: &FsPath| exists(path)?.then(|| directory_id(path)).transpose();
    (record.root_id, record.staged_id, record.source_id) = (id(&record.root)?, id(&record.staged)?, id(&record.saved)?);
    if record.backing_id.is_some() {
        let staged = record.staged.join(BACKING);
        record.backing_id = id(&if exists(&staged)? { staged } else { record.root.join(BACKING) })?;
    }
    if let Some(plain) = &mut record.plain {
        plain.source_id = record.root_id.unwrap_or_default();
        plain.staged_id = record.staged_id.unwrap_or_default();
        // With no source left to keep, there is nothing to check first.
        plain.cleanup_started &= record.source_id.is_none();
    }
    record.verified = false;
    Ok(())
}

/// A look at the project: a change its folder was copied in the middle of waits for someone to open it ([`recover_opening`]), as a
/// program that keeps the folder the same on two computers may still be copying it.
pub(super) fn recover_conversion(root: &FsPath) -> Result<(), Error> {
    if !exists(&receipt_path(root))? { return Ok(()); }
    recover(root, false)
}

pub(super) fn recover_opening(root: &FsPath) -> Result<(), Error> {
    if !exists(&receipt_path(root))? && !stray_parts(root).iter().any(|part| holds_files(part).unwrap_or(true)) { return Ok(()); }
    recover(root, true)
}

fn recover(root: &FsPath, opening: bool) -> Result<(), Error> {
    let root = &*real(root);
    // Now or not at all: it runs inside `view`, under its caller's own read of the project, and an operation going recovers it itself.
    let Some(_operation) = operating_now(root) else { return Ok(()) };
    let Some(_access) = try_transition(root) else { return Ok(()) };
    // In one that's open already, what a copying left waits for its lock, which takes it in.
    recover_under_guards(root, opening && held(root).is_none())
}

/// Called only while this root's operation mutex and exclusive ACCESS are owned.
/// Reloading under those guards prevents a delayed recovery from retiring a newer receipt.
fn recover_under_guards(root: &FsPath, opening: bool) -> Result<(), Error> {
    let Some(record) = conversion(root)? else { return if opening { parts_out(root) } else { Ok(()) } };
    if record.switched.is_some() && (!opening || held(root).is_some()) { return Ok(()); }
    let _converting = Converting::begin(root).ok_or_else(|| error("vault_busy", "the project's storage transition is already active"))?;
    if record.internal {
        // No session, here or where the folder was: any view of this root is a dead Calcifer's.
        if held(root).is_none() && moved_from(root).is_none() { retire_orphaned_views(root)?; }
        let Some(record) = (if record.switched.is_some() { settle_copy(record)? } else { Some(record) }) else { return Ok(()) };
        return match recover_internal(&record) {
            // The project is whole in its place, and a folder that can't go keeps nobody out. Each look tries again. As an unencrypted
            // project is opened, the folder, which is encrypted, moves out. An encrypted one's stays: it may be unencrypted.
            Err(why) if why.code == "vault_cleanup_pending" => {
                once(root, "conversion", &why.code, || format!("a project's last storage change isn't cleaned up yet: {}", why.code));
                if opening && !encrypted(root) { over(&record).and_then(|()| parts_out(root)) } else { Ok(()) }
            }
            done => done,
        };
    }
    verify_owned_directories(&record)?;
    if record.plain.is_some() { return recover_plain(&record); }
    let target = |path: &FsPath| Keybag::load(&path.join(KEYBAG_FILE)).is_ok_and(|bag| bag.info().key_id == record.key_id);
    if target(root) { return Ok(()); } // Unlock completes the private journal transaction and cleanup.
    if root.exists() && !record.saved.exists() && target(&record.staged) {
        // The first rename never happened: the original remains authoritative.
        delete(&record.staged).map_err(io)?;
        fs::remove_file(receipt_path(root)).map_err(io)?;
    } else if !root.exists() && record.saved.is_dir() && target(&record.staged) {
        fs::rename(&record.staged, root).map_err(io)?;
    } else { return Err(error("vault_recovery", format!("conversion needs recovery; preserved source: {}", record.saved.display()))); }
    platform::durable::sync_dir(root.parent().ok_or_else(|| error("vault_root", "project has no parent"))?).map_err(provider)
}

/// Moves the [`stray_parts`] out beside the project. One that can't be moved stays, and the project's status names it.
fn parts_out(root: &FsPath) -> Result<(), Error> {
    for part in stray_parts(root) {
        if holds_files(&part).unwrap_or(true) { part_out(root, &part, &[])?; }
    }
    Ok(())
}

/// [`put_aside`] of a part that the project is whole without: it stays if it can't be moved, and keeps nobody out.
fn part_out(root: &FsPath, part: &FsPath, files: &[(PathBuf, [u8; 32])]) -> Result<(), Error> {
    match put_aside(root, part, files, true) {
        Err(why) if ["vault_runtime", "vault_cleanup_pending", "vault_io", "vault_provider"].contains(&&*why.code) => { once(root, "part", &why.code, || format!("a project: a part of it stays in its folder: {}", why.code)); Ok(()) }
        moved => moved,
    }
}

fn finish_conversion(root: &FsPath) -> Result<(), Error> {
    let Some(mut record) = conversion(root)? else { return Ok(()); };
    if record.plain.is_some() { return Err(error("vault_recovery", "a plaintext conversion must finish its own recorded cleanup; retry decrypt")); }
    let keybag = Keybag::load(&root.join(KEYBAG_FILE)).map_err(key)?.info();
    if keybag.key_id != record.key_id { return Err(error("vault_recovery", "replacement keybag does not match the verified conversion")); }
    verify_owned_directories(&record)?;
    if record.internal {
        // Locked, nothing can be read in it. Its files are still those that were.
        let closed = held(root).is_none() && record.verified && ends_closed(&record)?;
        let view = if closed { None } else { Some(work_view(root)?) };
        if let Some(view) = view.as_ref().filter(|_| !record.verified || record.copied) {
            // An earlier build's or a copy's: verified only now, if nothing has used the project yet.
            let holds = record.verified || match snapshot_holds(view, true) { Err(_) if record.copied => false, held => held? };
            if !holds || record.copied && !only_its_source(&record) { return Err(unverified(&record.saved)); }
            (record.verified, record.copied) = (true, false);
            save_conversion(&record)?;
        }
        if view.is_some_and(|view| super::kept_identity(&view).is_none_or(|(id, _)| id != keybag.project_id)) {
            return Err(error("vault_identity", format!("the project's database can't be read; the original is kept at {}", record.saved.display())));
        }
    }
    if !record.remove_source && record.saved.exists() {
        return Err(error("vault_cleanup_pending", format!("it kept a copy of the project from before it, at {}. Once you've seen that the project has everything it holds, delete it", record.saved.display())));
    }
    if record.remove_source && record.saved.exists() {
        // The names of unencrypted files don't outlive them here.
        if record.source_key.is_none() && !record.source_files.is_empty() {
            record.source_files.clear();
            save_conversion(&record)?;
        }
        step()?;
        delete(&record.saved).map_err(|why| undeleted(&record.saved, why))?;
    }
    if record.internal { remove_stage(&record.staged)?; }
    clear_conversion(&record)?;
    if record.internal {
        // This private, already-verified manifest is harmless if a crash leaves
        // it behind. Retire the public intent first so recovery cannot require
        // a manifest that was removed just before its receipt.
        if let Ok(view) = work_view(root) { let _ = fs::remove_file(view.join(TRANSITION_VERIFY)); }
    }
    platform::durable::sync_dir(root.parent().ok_or_else(|| error("vault_root", "project has no parent"))?).map_err(provider)
}

/// [`finish_conversion`], for a project used before an earlier build's change of it was verified, or a copy that isn't whole: nothing
/// can show that it holds everything its source did. The source moves out beside the project for the person to look at ([`kept_copies`]).
fn finish_or_set_aside(root: &FsPath) -> Result<(), Error> {
    match finish_conversion(root) {
        Err(why) if why.code == "vault_verify" => {}
        finished => return finished,
    }
    let record = conversion(root)?.filter(|record| internal_target(record).unwrap_or(false))
        .ok_or_else(|| error("vault_recovery", "the project's last storage change can't be read; all copies were preserved"))?;
    put_aside(root, &record.saved, &record.source_files, false)?;
    remove_stage(&record.staged)?;
    clear_conversion(&record)?;
    if record.forms { return Ok(()); }
    step()?;
    let view = work_view(root)?;
    if record.copied { return keep_lacks(&view, Lacks::of(&view, &listed(&view), vec![])); }
    let _ = fs::remove_file(view.join(TRANSITION_VERIFY));
    Ok(())
}

/// A storage change that was going as the project's folder was copied. The copying may have missed files of either side, or caught some
/// of them twice as the change moved them. Each side's go back together, and the one with all its files is the project, first the one
/// that was. The other goes only once every file of this one was read and is as it was; else it moves out beside the project
/// ([`kept_copies`]). None if nothing is left to do, else what [`recover_internal`] goes on with.
fn settle_copy(mut record: Conversion) -> Result<Option<Conversion>, Error> {
    let root = record.root.clone();
    for at in [&root, &record.saved, &record.staged] { for name in [BACKING, KEYBAG_FILE, TRANSITION_VERIFY] { storage_files(&at.join(name), &mut vec![])?; } }
    let (decrypts, switched) = (record.plain.is_some(), record.switched == Some(true));
    if decrypts { forget_lacks(&root)?; }
    // Of the source and its replacement: the folder of its own, the keys of an encrypted one, and its files.
    let homes = [record.saved.clone(), record.staged.clone()];
    let keys = if decrypts { [Some(record.key_id.clone()), None] } else { [record.source_key.clone(), Some(record.key_id.clone())] };
    let target_files = if !decrypts || record.forms { record.target_files.clone() } else if exists(&homes[1].join(TRANSITION_VERIFY))? { listed(&homes[1]) } else { listed(&root) };
    let lists = [record.source_files.clone(), target_files];
    let known = [0, 1].map(|side| lists[side].iter().map(|(path, held)| (&**path, held)).collect::<BTreeMap<_, _>>());
    let opens = |side: usize, places: &[&FsPath]| match &keys[side] {
        Some(id) => places.iter().any(|at| has_keys(at, id)) && places.iter().any(|at| at.join(BACKING).is_dir()),
        None => places.iter().any(|at| at.join(super::db::DB).is_file()),
    };
    let unopenable = || {
        let missed = missed(&absent(&[&root, &homes[0]], &lists[0])).map(|names| format!(" Of the project from before, it lacks {names}.")).unwrap_or_default();
        Error::new(Kind::Conflict, "vault_copy_incomplete", format!(
            "This folder was copied while the project's storage was being changed, and the copying missed what the project needs to open.{missed} Nothing in it was deleted: what there is, is in {}, {} and {}.",
            root.display(), homes[0].display(), homes[1].display())).remedy("copy the project's folder again, while its storage isn't being changed")
    };
    if ![0, 1].iter().any(|&side| opens(side, &[&root, &homes[side]])) { return Err(unopenable()); }
    save_conversion(&record)?;
    for home in &homes { if !exists(home)? { fs::create_dir(home).map_err(io)?; } }
    // With no list of the source's files, those in the project's folder are the replacement's if the source's were moved out of it.
    let moved = switched || exists(&homes[0].join(BACKING))?;
    for entry in fs::read_dir(&root).map_err(io)?.collect::<Result<Vec<_>, _>>().map_err(io)? {
        let (at, name) = (entry.path(), PathBuf::from(entry.file_name()));
        if root_control_paths(&record).contains(&at) { continue; }
        let encrypted = [BACKING, KEYBAG_FILE].iter().any(|kept| name == FsPath::new(kept));
        let side = if let Some(side) = record.settled { side } else { match &keys {
            [Some(id), Some(_)] => usize::from(encrypted && if name == FsPath::new(KEYBAG_FILE) { !has_keys(&root, id) } else if known[0].is_empty() { moved } else {
                // Under the same name, one side's took the other's place. A copy may have files of both, and one it caught another
                // version of is still the side's that lists it. One that neither does, the replacement's use made.
                let mut files = vec![];
                snapshot_files(&root, &at, &mut files)?;
                let sides = files.into_iter().map(|(path, held)| (usize::from(match [0, 1].map(|side| known[side].get(&*path)) {
                    [Some(as_was), _] if *as_was == &held => false,
                    [Some(_), None] => false,
                    _ => true,
                }), path)).collect::<Vec<_>>();
                if sides.iter().any(|(side, _)| *side != sides[0].0) {
                    for (side, path) in &sides { gather(&homes[*side], &root, path, &known[*side], *side == 0)?; }
                    remove_folders(&at)?;
                    continue;
                }
                sides.first().map_or(moved, |(side, _)| *side == 1)
            }),
            [_, target] => usize::from(encrypted == target.is_some()),
        } };
        gather(&homes[side], &root, &name, &known[side], side == 0)?;
    }
    // Once the replacement is used, its files are no longer as listed: what's gone from it, its use took. But no use changes all of
    // its encrypted files: if none is as listed, they're of an older copy this one was made over.
    let as_listed = |same: bool| lists[1].iter().filter(|(path, _)| path.starts_with(BACKING)).any(|file| unchanged(&homes[1], file).is_ok_and(|now| now == Some(same)));
    let used = |side: usize| side == 1 && switched && !decrypts && (lists[1].is_empty() || as_listed(false));
    let older = |side: usize| side == 1 && !decrypts && !lists[1].is_empty() && !as_listed(true);
    let whole = |side: &usize| opens(*side, &[&homes[*side]]) && !older(*side)
        && (!lists[*side].is_empty() && absent(&[&homes[*side]], &lists[*side]).is_empty() || used(*side));
    let order = if switched { [1, 0] } else { [0, 1] };
    let side = record.settled.or_else(|| order.into_iter().find(whole)).or_else(|| order.into_iter().find(|side| opens(*side, &[&homes[*side]]))).ok_or_else(unopenable)?;
    if side == 0 {
        for (path, empty) in outdated(&homes[0], &lists[0], keys[0].is_some())? {
            let at = homes[0].join(&path);
            let Some(empty) = empty else { set_apart(&at, &homes[0], &path)?; continue };
            // Never missing from where it was, wherever this stops.
            let copy = apart(&homes[0], &path)?;
            step()?;
            fs::copy(&at, &copy).map_err(io)?;
            sync_tree(&homes[0].join(TWICE))?;
            step()?;
            platform::durable::replace(&at, &empty, 0o600).map_err(provider)?;
        }
    }
    let (mut checked, mut other) = (!lists[side].is_empty(), vec![]);
    for file in &lists[side] {
        let same = unchanged(&homes[side], file)?;
        checked &= same == Some(true);
        // The replacement's own use changes its files.
        if side == 0 && same == Some(false) { other.push(file.0.clone()); }
    }
    record.settled = Some(side);
    save_conversion(&record)?;
    move_children(&homes[side], &root, &[vec![homes[side].join(RUNTIME_DIR), homes[side].join(TWICE)], leaving(&homes[side])?].concat())?;
    platform::durable::sync_dir(&root).map_err(provider)?;
    put_aside(&root, &homes[side], &[], true)?;
    if side == 1 && (checked || !decrypts) {
        own_copy(&mut record)?;
        (record.verified, record.ready, record.switched, record.settled) = (checked && (decrypts || record.ready), true, None, None);
        if let Some(plain) = &mut record.plain { (plain.ready, plain.cleanup_started) = (true, false); }
        else { record.backing_id = Some(directory_id(&root.join(BACKING))?); }
        save_conversion(&record)?;
        return Ok(Some(record));
    }
    if !record.forms { keep_lacks(&root, Lacks::of(&root, &lists[side], other))?; }
    // Nothing had used a replacement that wasn't the project yet, and it holds only what the source does.
    if record.forms {
        // Empty if this was stopped once that was out.
        if holds_files(&homes[0])? { set_aside(&root, &homes[0], |path, id| KeptCopy { older: true, ..KeptCopy::new(path, id, false, false) })?; }
        else { remove_folders(&homes[0])?; }
    } else if side == 0 && checked && !switched { remove_stage(&homes[1])?; } else { part_out(&root, &homes[1 - side], &lists[1 - side])?; }
    if let Some(plain) = record.plain.as_ref().filter(|_| side == 1) { crate::private_io::descriptor_for_mounted(&root, &plain.project_id, plain.generation)?; }
    clear_conversion(&record)?;
    Ok(None)
}

/// Whether the folder has the project both encrypted and not, as a backup copied over an earlier one does if its storage was changed in
/// between. While a change goes on, its receipt says so instead.
fn both_forms(root: &FsPath) -> bool {
    root.join(KEYBAG_FILE).is_file() && root.join(BACKING).is_dir() && there(root, FsPath::new(super::db::DB)).is_some_and(|meta| meta.is_file())
        && held(root).is_none() && !exists(&receipt_path(root)).unwrap_or(true)
}

/// Of a project in both forms, keeps the newer version as the project. The other is set aside.
fn keep_newer(api: &Api, root: &FsPath, keybag: &Keybag, secret: &ProjectSecret, progress: &mut Progress) -> Result<(), Error> {
    if !both_forms(root) { return Ok(()); }
    progress.phase("validating");
    storage_files(&root.join(BACKING), &mut vec![])?;
    let engine = Provider::discover_with(&api.machines.hubs.home().tools(), api.machines.securefs.as_deref()).map_err(unusable)?;
    let runtime = project_runtime(api, root)?;
    let view = view_path(&runtime)?;
    let mut mounted = secret.with_bytes(|bytes| engine.mount(&root.join(BACKING), &view, bytes, MountOptions { idle_timeout: None, read_only: false, session: None })).map_err(mounting)?;
    let plain = plain_is_newer(root, mounted.view());
    mounted.finish().map_err(provider)?;
    retire_runtime(&runtime)?;
    let plain = plain?;
    if !plain { refuse_beside_original(api, root, &keybag.info().project_id)?; }
    keep_form(root, &keybag.info(), plain)
}

/// Whether the unencrypted version is the newer one of the two. If neither is, or it can't be read, it's the encrypted one that opens.
/// An error if that one can't be read.
fn plain_is_newer(root: &FsPath, view: &FsPath) -> Result<bool, Error> {
    let encrypted = super::db::ProjectVersion::of(&view.join(super::db::DB)).map_err(|why| Error::new(Kind::Unavailable, "project_db", format!(
        "The project's encrypted version can't be read, so nothing was changed: {} Its unencrypted version is in {} too.", why.message, root.display())))?;
    Ok(super::db::ProjectVersion::of(&root.join(super::db::DB)).is_ok_and(|plain| plain.newer(encrypted)))
}

/// Leaves the project in one form, as after a storage change that a copy caught both sides of: stopped, it goes on at the next opening.
fn keep_form(root: &FsPath, info: &project_vault::KeybagInfo, plain: bool) -> Result<(), Error> {
    let [staged, saved] = [".cozy-vault-stage-", ".cozy-project-source-"].map(|name| root.join(format!("{name}{}", fresh())));
    save_conversion(&Conversion {
        root: root.to_owned(), staged, saved, key_id: info.key_id.clone(), remove_source: true, source_id: None, root_id: Some(directory_id(root)?), staged_id: None,
        ready: true, internal: true, source_key: None, backing_id: None, verified: false,
        plain: plain.then(|| PlainConversion { project_id: info.project_id.clone(), generation: info.generation, ready: true, source_id: [0, 0], staged_id: [0, 0], cleanup_started: false }),
        source_files: vec![], target_files: vec![], copied: true, switched: Some(true), settled: None, forms: true,
    })?;
    recover_under_guards(root, true)
}

/// In a side's own folder, by their paths in the project: files the copying caught twice that differ, and older ones ([`outdated`]).
const TWICE: &str = "copied-twice";

/// Moves `path` of the project from its folder `root` to `home`. A folder in both is one again. Of a file in both that differs, the one
/// that's as `known` stays, and the other goes to [`TWICE`]. If neither is, the `source`'s stays in its own folder, where nothing used it,
/// and the replacement's comes from the project's, where it was used.
fn gather(home: &FsPath, root: &FsPath, path: &FsPath, known: &BTreeMap<&FsPath, &[u8; 32]>, source: bool) -> Result<(), Error> {
    let (from, to) = (root.join(path), home.join(path));
    if !exists(&to)? { return place(&from, home, path); }
    let kind = |at: &FsPath| fs::symlink_metadata(at).map(|meta| meta.file_type()).map_err(io);
    let (here, there) = (kind(&from)?, kind(&to)?);
    if here.is_dir() && there.is_dir() {
        for entry in fs::read_dir(&from).map_err(io)?.collect::<Result<Vec<_>, _>>().map_err(io)? { gather(home, root, &path.join(entry.file_name()), known, source)?; }
        return in_read_only(&[up(&from)], || fs::remove_dir(&from)).map_err(io);
    }
    let held = if here.is_file() && there.is_file() { Some([hash(&from)?, hash(&to)?]) } else { None };
    // Not renamed over it: of two names of one file, that leaves both.
    if held.is_some_and(|[from, to]| from == to) { return in_read_only(&[up(&from)], || fs::remove_file(&from)).map_err(io); }
    let listed = |at: usize| held.is_some_and(|held| known.get(path) == Some(&&held[at]));
    if listed(1) || source && !listed(0) { return set_apart(&from, home, path); }
    set_apart(&to, home, path)?;
    place(&from, home, path)
}

/// Moves `from` to [`TWICE`] in its side's folder `home`, as `path` of the project.
fn set_apart(from: &FsPath, home: &FsPath, path: &FsPath) -> Result<(), Error> {
    let to = apart(home, path)?;
    step()?;
    put(from, &to).map_err(io)
}

/// Where [`set_apart`] puts it, its folder made.
fn apart(home: &FsPath, path: &FsPath) -> Result<PathBuf, Error> {
    let mut to = FsPath::new(TWICE).join(path);
    while exists(&home.join(&to))? { to.as_mut_os_string().push("-2"); }
    way(home, &to)
}

fn place(from: &FsPath, home: &FsPath, path: &FsPath) -> Result<(), Error> {
    let to = way(home, path)?;
    step()?;
    put(from, &to).map_err(io)
}

/// `path` in `home`, with the folders on the way to it made. None of those may be a link.
fn way(home: &FsPath, path: &FsPath) -> Result<PathBuf, Error> {
    let mut on = home.to_owned();
    for part in path.parent().into_iter().flat_map(FsPath::components) {
        on.push(part);
        if !exists(&on)? { fs::create_dir(&on).map_err(io)?; }
        else if !fs::symlink_metadata(&on).map_err(io)?.is_dir() { return Err(no_storage(&on)); }
    }
    Ok(home.join(path))
}

/// Adds the files at or below `at`, a place of the project's storage. There, a copy may have only files and folders.
fn storage_files(at: &FsPath, files: &mut Vec<PathBuf>) -> Result<(), Error> {
    if !exists(at)? { return Ok(()); }
    let kind = fs::symlink_metadata(at).map_err(io)?.file_type();
    if kind.is_file() { files.push(at.to_owned()); return Ok(()); }
    if !kind.is_dir() { return Err(no_storage(at)); }
    for entry in fs::read_dir(at).map_err(io)? { storage_files(&entry.map_err(io)?.path(), files)?; }
    Ok(())
}

fn no_storage(at: &FsPath) -> Error {
    Error::new(Kind::Conflict, "vault_copy_link", format!("This copy of a project can't be opened: {} is a link or a special file, and a project's storage has only files and folders.", at.display()))
        .remedy("copy the project's folder again")
}

/// The source's files in `home` that are older than its list: logs of a database that is as listed. It was closed as that was made, so its
/// log was gone or empty, and another one would undo its last edits. With each, what it's empty as, if it's listed so. Encrypted, a log
/// can't be told by its name. There it's every file that isn't listed, or listed as empty, if all the others are as listed: if one isn't,
/// nothing shows what belongs together.
fn outdated(home: &FsPath, files: &[(PathBuf, [u8; 32])], encrypted: bool) -> Result<Vec<(PathBuf, Option<Vec<u8>>)>, Error> {
    let listed: BTreeMap<&FsPath, &(PathBuf, [u8; 32])> = files.iter().map(|file| (&*file.0, file)).collect();
    let mut found = vec![];
    if encrypted && !files.is_empty() {
        let mut stored = vec![];
        storage_files(&home.join(BACKING), &mut stored)?;
        for path in stored.iter().filter_map(|at| at.strip_prefix(home).ok()) {
            let empty = match listed.get(path) { Some(file) => was_empty(home, file, SEALED_EMPTY)?, None => None };
            if empty.is_some() || !listed.contains_key(path) { found.push((path.to_owned(), empty)); }
        }
        let others: Vec<_> = files.iter().filter(|(path, _)| path.starts_with(BACKING) && !found.iter().any(|(log, _)| log == path)).collect();
        if !found.is_empty() { for file in others { if unchanged(home, file)? == Some(false) { return Ok(vec![]); } } }
        return Ok(found);
    }
    for file in files {
        let mut logs = vec![];
        // Not a log's index (`-shm`), which a look at the database leaves too: whoever opens it first makes that anew.
        for end in ["-wal", "-journal"] {
            let mut log = file.0.clone();
            log.as_mut_os_string().push(end);
            let empty = match listed.get(&*log) { Some(file) => was_empty(home, file, 0)?, None => None };
            if empty.is_some() || !listed.contains_key(&*log) && there(home, &log).is_some_and(|meta| meta.len() > 0) { logs.push((log, empty)); }
        }
        if !logs.is_empty() && unchanged(home, file)? == Some(true) { found.extend(logs); }
    }
    Ok(found)
}

/// How long an empty file is in an encrypted project's storage: its header is all of it.
const SEALED_EMPTY: u64 = 16;

/// What that file in `home` was, if it was `empty` bytes long as it was listed and has more behind them now.
fn was_empty(home: &FsPath, (path, held): &(PathBuf, [u8; 32]), empty: u64) -> Result<Option<Vec<u8>>, Error> {
    if !there(home, path).is_some_and(|meta| meta.is_file() && meta.len() > empty) { return Ok(None); }
    let mut start = vec![];
    readable(&home.join(path))?.take(empty).read_to_end(&mut start).map_err(io)?;
    Ok((Sha256::digest(&start)[..] == held[..]).then_some(start))
}

/// Removes the folder `at`, in which there are only folders: one with a file in it stays, and is an error.
fn remove_folders(at: &FsPath) -> Result<(), Error> {
    for entry in fs::read_dir(at).map_err(io)?.collect::<Result<Vec<_>, _>>().map_err(io)? { remove_folders(&entry.path())?; }
    in_read_only(&[up(at)], || fs::remove_dir(at)).map_err(io)
}

/// The `files` that aren't in any of `places`. A path that leads out of them is no file of the project's.
fn absent(places: &[&FsPath], files: &[(PathBuf, [u8; 32])]) -> Vec<PathBuf> {
    files.iter().map(|(path, _)| path).filter(|path| inside(path) && !places.iter().any(|at| there(at, path).is_some())).cloned().collect()
}

/// What is at `path` in `at`, if only folders lead to it: what's behind a link isn't in the project.
fn there(at: &FsPath, path: &FsPath) -> Option<fs::Metadata> {
    let mut way = path.ancestors().skip(1).filter(|way| !way.as_os_str().is_empty());
    if !inside(path) || !way.all(|way| fs::symlink_metadata(at.join(way)).is_ok_and(|meta| meta.is_dir())) { return None; }
    fs::symlink_metadata(at.join(path)).ok()
}

fn inside(path: &FsPath) -> bool { path.components().all(|part| matches!(part, std::path::Component::Normal(_))) }

/// Whether that file in `at` holds what it did. None without it.
fn unchanged(at: &FsPath, (path, held): &(PathBuf, [u8; 32])) -> Result<Option<bool>, Error> {
    if !there(at, path).is_some_and(|meta| meta.is_file()) { return Ok(None); }
    Ok(Some(hash(&at.join(path))? == *held))
}

/// Whether what's left of a copy's source is only that: nothing in it was added or changed since the change began.
fn only_its_source(record: &Conversion) -> bool {
    let saved = &record.saved;
    // This list goes as its removal begins, once it was looked through.
    if record.source_files.is_empty() && !record.target_files.is_empty() { return true; }
    let left = || {
        let (mut files, mut progress) = (vec![], Progress::quiet());
        if !exists(saved)? { return Ok(files); }
        if record.source_key.is_some() { snapshot_files(saved, saved, &mut files)?; return Ok(files); }
        walk_tree(saved, None, FsPath::new(""), managed_tree(saved)?, false, &mut progress)?;
        unencrypted_files(saved, &progress)
    };
    let known: BTreeMap<_, _> = record.source_files.iter().map(|(path, held)| (path, held)).collect();
    left().is_ok_and(|files| files.iter().all(|(path, held)| known.get(path) == Some(&held)))
}

/// The list that came with the files in `at`, if one did.
fn listed(at: &FsPath) -> Files {
    read_record(&at.join(TRANSITION_VERIFY)).and_then(|bytes| serde_json::from_slice::<VerifiedSnapshot>(&bytes).ok()).map(|list| list.files).unwrap_or_default()
}

/// In place of that list, with a copy that isn't whole: the files its copying missed, and those it caught another version of. With
/// neither, it may have missed some: the list of what it should have was gone too.
#[derive(serde::Serialize, serde::Deserialize)]
struct Lacks { missed: Vec<PathBuf>, other: Vec<PathBuf> }

impl Lacks {
    /// The `files` that aren't in `at`, and the `other` versions. None if neither, unless there's no list of files.
    fn of(at: &FsPath, files: &[(PathBuf, [u8; 32])], other: Vec<PathBuf>) -> Option<Self> {
        let missed = absent(&[at], files);
        (files.is_empty() || !missed.is_empty() || !other.is_empty()).then_some(Self { missed, other })
    }
}

/// What the files in `at` still lack, if any.
fn lacks(at: &FsPath) -> Option<Lacks> {
    let mut lacks: Lacks = serde_json::from_slice(&read_record(&at.join(TRANSITION_VERIFY))?).ok()?;
    let unknown = lacks.missed.is_empty() && lacks.other.is_empty();
    let there = |path: &PathBuf| !inside(path) || fs::symlink_metadata(at.join(path)).is_ok();
    lacks.missed.retain(|path| !there(path));
    lacks.other.retain(there);
    (unknown || !lacks.missed.is_empty() || !lacks.other.is_empty()).then_some(lacks)
}

/// Lets go of it, before a list takes its place.
fn forget_lacks(at: &FsPath) -> Result<(), Error> {
    let path = at.join(TRANSITION_VERIFY);
    if read_record(&path).is_some_and(|bytes| serde_json::from_slice::<Lacks>(&bytes).is_ok()) { fs::remove_file(path).map_err(io)?; }
    Ok(())
}

/// Leaves that with the files in `at` for [`kept_copies`] to tell, or nothing if they're whole.
fn keep_lacks(at: &FsPath, lacks: Option<Lacks>) -> Result<(), Error> {
    let path = at.join(TRANSITION_VERIFY);
    let Some(lacks) = lacks else { return if exists(&path)? { fs::remove_file(path).map_err(io) } else { Ok(()) } };
    platform::durable::replace(&path, &serde_json::to_vec(&lacks).map_err(|why| error("vault_verify", why))?, 0o600).map_err(provider)
}

/// `names`, as a person reads them. Those of encrypted files say nothing.
fn missed(names: &[PathBuf]) -> Option<String> {
    let first = names.first()?;
    if first.starts_with(BACKING) || first == FsPath::new(KEYBAG_FILE) { return Some(format!("{} of its encrypted files", names.len())); }
    let said = names.iter().take(5).map(|path| path.display().to_string()).collect::<Vec<_>>().join(", ");
    Some(if names.len() > 5 { format!("{said} and {} more", names.len() - 5) } else { said })
}

/// Folders of a storage change with no receipt: copied with the project's folder as that change ended, or they couldn't be deleted. An
/// empty one stays, as it's all that shows a copying.
fn stray_parts(root: &FsPath) -> Vec<PathBuf> {
    if exists(&receipt_path(root)).unwrap_or(true) { return vec![]; }
    fs::read_dir(root).into_iter().flatten().flatten().filter(|entry| {
        let name = entry.file_name().to_string_lossy().into_owned();
        (name.starts_with(".cozy-vault-stage-") || name.starts_with(".cozy-project-source-")) && entry.file_type().is_ok_and(|kind| kind.is_dir())
    }).map(|entry| entry.path()).collect()
}

fn holds_files(at: &FsPath) -> Result<bool, Error> {
    for entry in fs::read_dir(at).map_err(io)? {
        let entry = entry.map_err(io)?;
        if !entry.file_type().map_err(io)?.is_dir() || holds_files(&entry.path())? { return Ok(true); }
    }
    Ok(false)
}

/// [`set_aside`] for one side of a storage change, that had `files`, or a `part` of one: none of it if it has no file. The open files it
/// was copied with go on their own.
fn put_aside(root: &FsPath, from: &FsPath, files: &[(PathBuf, [u8; 32])], part: bool) -> Result<(), Error> {
    if !exists(from)? { return Ok(()); }
    // Unseen it isn't called encrypted: it stays, and the status names it.
    let views = leaving(from).or_else(|_| { directory_id(from)?; platform::durable::set_mode(from, 0o700).map_err(provider)?; leaving(from) }).map_err(|why| error("vault_cleanup_pending", format!("Cozy can't look into {}: {}", from.display(), why.message)))?;
    retire_views(from, |view| set_aside(root, view, KeptCopy::opened))?;
    for view in views { set_aside(root, &view, KeptCopy::opened)?; }
    if let Some(base) = runtime_base(from)? {
        fs::remove_file(base.join("owner")).map_err(io)?;
        // A view still served, or one that's owed, keeps it.
        let _ = fs::remove_dir(base);
    }
    if !holds_files(from).unwrap_or(true) { return remove_folders(from); }
    if !files.is_empty() { keep_lacks(from, Lacks::of(from, files, vec![]))?; }
    let unencrypted = ![from.to_owned(), from.join(TWICE)].iter().any(|at| at.join(KEYBAG_FILE).exists() || at.join(BACKING).exists());
    set_aside(root, from, |path, id| KeptCopy::new(path, id, unencrypted, part))
}

/// Moves `from`, a copy of the project inside its folder, out beside it, only this user's to read, and records it as the `copy` it is.
fn set_aside(root: &FsPath, from: &FsPath, copy: impl Fn(PathBuf, [u64; 2]) -> KeptCopy) -> Result<(), Error> {
    let (Some(parent), Some(name)) = (root.parent(), root.file_name()) else { return Err(error("vault_root", "project has no parent")) };
    let mut copy = copy(PathBuf::new(), directory_id(from)?);
    // One of a view goes out all the same: inside, nobody would be told of it.
    platform::durable::protect_own_dir(from).map_err(provider).or_else(|why| if copy.opened { Ok(()) } else { Err(why) })?;
    // As a lock leaves it.
    if copy.opened && fs::symlink_metadata(from.join(REMOTE_SCOPE_DIR)).is_ok_and(|meta| meta.is_dir()) { remove_remote_scope(from); }
    let kind = if copy.unencrypted { "unencrypted" } else if copy.part || copy.older { "encrypted" } else { "old-keys" };
    copy.path = parent.join(format!("{}-{kind}-copy", name.to_string_lossy()));
    let mut number = 1;
    while exists(&copy.path)? {
        number += 1;
        copy.path = parent.join(format!("{}-{kind}-copy-{number}", name.to_string_lossy()));
    }
    copy.of = Some(directory_id(root)?);
    let aside = copy.path.clone();
    // First, so that no stop and no lost reply leaves a copy the person isn't told of.
    let mut copies = recorded(root)?;
    copies.retain(|copy| !copy.gone(root));
    copies.push(copy);
    keep(root, &copies)?;
    step()?;
    fs::rename(from, &aside).map_err(|why| error("vault_cleanup_pending", format!("the project's earlier copy couldn't be moved out of {}: {why}. It may hold what the project lacks, so look in it before you delete it", from.display())))?;
    step()?;
    platform::durable::sync_dir(parent).map_err(provider)?;
    platform::durable::sync_dir(root).map_err(provider)
}

/// A copy of the project that was inside its folder, moved out beside it by [`set_aside`]. A readable one goes into the encrypted
/// project from there ([`take_in`]).
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct KeptCopy {
    /// Taken in, its path in the project.
    path: PathBuf,
    unencrypted: bool,
    /// Of its open files, made with a copy of its folder; else from before a storage change.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    opened: bool,
    /// Of what a storage change was making, or had caught twice, as its folder was copied.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    part: bool,
    /// Still encrypted, from a folder that had a newer version unencrypted ([`keep_newer`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    older: bool,
    id: [u64; 2],
    /// The folder of the project it's of. A copy of that has this record too, but this isn't the copy's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    of: Option<[u64; 2]>,
    /// Being taken in: its path in the project, and whether all of it is there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    into: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    whole: bool,
    /// Why it couldn't be taken in as the project was last opened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stays: Option<String>,
    /// Somebody has opened it as a project of its own since ([`mark_own_projects`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    own: bool,
}

impl KeptCopy {
    fn new(path: PathBuf, id: [u64; 2], unencrypted: bool, part: bool) -> Self {
        Self { path, unencrypted, opened: false, part, older: false, id, of: None, into: None, whole: false, stays: None, own: false }
    }

    fn opened(path: PathBuf, id: [u64; 2]) -> Self { Self { opened: true, ..Self::new(path, id, true, false) } }

    fn is_in(&self) -> bool { self.path.is_relative() }

    /// Whether its places in the project are folders of their own in [`TAKEN_IN`]: the record may have come with the project's folder.
    fn sound(&self) -> bool {
        let inside = |path: &PathBuf| path.parent() == Some(FsPath::new(TAKEN_IN)) && path.file_name().is_some();
        self.into.as_ref().is_none_or(inside) && (self.path.is_absolute() || inside(&self.path))
    }

    /// Where it is if it's readable and the encrypted project's to take in.
    fn to_take_in(&self, root: &FsPath) -> Option<PathBuf> { if self.own { None } else { self.readable_at(root) } }

    fn readable_at(&self, root: &FsPath) -> Option<PathBuf> {
        if !self.unencrypted || !encrypted(root) { return None; }
        let found = self.found(root).filter(|at| at.file_name().is_some_and(|name| name.to_string_lossy().contains("-unencrypted-copy")))?;
        let own = self.of.map_or(found.parent() == root.parent(), |[_, of]| directory_id(root).is_ok_and(|[_, id]| id == of));
        // One found elsewhere than it was put was moved or copied with the project.
        (own || found != self.path).then_some(found)
    }

    /// What it is.
    fn what(&self) -> &'static str { if self.opened { COPIED_OPEN } else if self.part { COPIED_PART } else if self.older { "an earlier version of the project, still encrypted" } else { earlier(self.unencrypted) } }

    /// Where it is now: where it was put, or still beside the project if the folder they share has moved. It's the folder moved
    /// there, or, both of them copied to another disk, one that holds this project; any other of its name isn't it.
    fn found(&self, root: &FsPath) -> Option<PathBuf> {
        if self.is_in() { return None; }
        let project = |at: &FsPath| project_id(at).or_else(|| plain_project_id(at));
        let beside = self.path.file_name().map(|name| root.with_file_name(name));
        [beside, Some(self.path.clone())].into_iter().flatten().find(|path| match exists(path) {
            // Encrypted, it's no longer an unencrypted copy, or never was this one.
            Ok(there) => there && !(self.unencrypted && encrypted(path))
                && (directory_id(path).is_ok_and(|[_, id]| id == self.id[1]) || project(path).is_some_and(|id| project(root) == Some(id))),
            // One that can't be looked at may be there.
            Err(_) => true,
        })
    }

    /// Not where it was put, in a folder that can be looked in: a disk that isn't there now may still hold it.
    fn gone(&self, root: &FsPath) -> bool {
        if self.is_in() { return work_view(root).is_ok_and(|view| !exists(&view.join(&self.path)).unwrap_or(true)); }
        // The next opening says that it's in.
        if self.whole { return false; }
        self.found(root).is_none() && self.path.parent().is_some_and(FsPath::is_dir)
    }
}

/// To be shown: none if the record can't be read.
fn kept(root: &FsPath) -> Vec<KeptCopy> { recorded(root).unwrap_or_default() }

/// To be written again: a record that can't be read is an error, or it would be replaced by one that lacks what it says.
fn recorded(root: &FsPath) -> Result<Vec<KeptCopy>, Error> {
    let path = root.join(KEPT_COPIES);
    let bytes = match fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_file() => fs::read(&path).map_err(io)?,
        Ok(_) => return Ok(vec![]),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        Err(why) => return Err(io(why)),
    };
    let records: Vec<serde_json::Value> = serde_json::from_slice(&bytes).unwrap_or_default();
    Ok(records.into_iter().filter_map(|record| serde_json::from_value(record).ok()).filter(KeptCopy::sound).collect())
}

fn keep(root: &FsPath, copies: &[KeptCopy]) -> Result<(), Error> {
    step()?;
    let path = root.join(KEPT_COPIES);
    if copies.is_empty() { return fs::remove_file(path).map_err(io); }
    let bytes = serde_json::to_vec(copies).map_err(|why| error("vault_recovery", why))?;
    platform::durable::replace(&path, &bytes, 0o600).map_err(provider)
}

/// Where what was readable beside an encrypted project goes in it.
const TAKEN_IN: &str = "kept-copies";
const COPIED_OPEN: &str = "an unencrypted copy of the project's files, copied with its folder while it was open";
const COPIED_PART: &str = "part of an earlier storage change";

/// Marks the copies somebody has opened as projects of their own since: they're in use, unencrypted, and nothing Cozy left there.
fn mark_own_projects(api: &Api, root: &FsPath) -> Result<(), Error> {
    let (mut copies, mut changed) = (recorded(root)?, false);
    for copy in &mut copies {
        let own = is_own(api, root, copy)?;
        changed |= std::mem::replace(&mut copy.own, own) != own;
    }
    if changed { keep(root, &copies)?; }
    Ok(())
}

fn is_own(api: &Api, root: &FsPath, copy: &KeptCopy) -> Result<bool, Error> {
    let Some(at) = copy.readable_at(root) else { return Ok(false) };
    let projects = api.calcifer.store().known_projects().map_err(|why| error("vault_index", why))?;
    let this = project_id(root);
    Ok(projects.iter().any(|project| project.path == at && this.as_ref() != Some(&project.id)) || this.zip(plain_project_id(&at)).is_some_and(|(this, other)| this != other))
}

/// Takes what's readable beside the project into it, now that it's open. All of a copy goes in and onto the disk before any of it goes
/// outside, each file once the one in the project reads the same. One that was stopped goes on here, and one that can't go in stays and
/// says why ([`kept_copies`]).
fn take_in(api: &Api, root: &FsPath, progress: &mut Progress) -> Result<(), Error> {
    mark_own_projects(api, root)?;
    let view = work_view(root)?;
    let (mut copies, mut at) = (recorded(root)?, 0);
    while at < copies.len() {
        if let Some(from) = copies[at].to_take_in(root) {
            progress.phase("copying");
            stay_open(root);
            if let Err(why) = move_in(api, root, &view, &from, &mut copies, at, progress) {
                copies[at].stays = Some(why.message.clone());
                keep(root, &copies)?;
            }
        } else if copies[at].whole && (copies[at].own || copies[at].found(root).is_none()) {
            let left = copies[at].readable_at(root);
            all_in(root, &mut copies, at, left.as_deref())?;
        }
        at += 1;
    }
    Ok(())
}

/// Holds the project at `root` open for a copying in it, past its limits: that's work going. The clock looks again when it's done ([`look`]).
fn stay_open(root: &FsPath) {
    let Some(session) = held(root) else { return };
    let mut session = entered(&session);
    session.timer.hold(Hold::Working);
    sync_supervisor(root, &mut session, true);
}

/// The same before a lock takes the keys away, for what a copying left in the folder while the project was open. The project is locked
/// without what can't go in, and the lock's answer names that ([`readable_beside`]).
fn take_in_before_lock(api: &Api, root: &FsPath, progress: &mut Progress) {
    let took = copied_open(root).iter().try_for_each(|view| set_aside(root, view, KeptCopy::opened))
        .and_then(|()| stray_parts(root).iter().filter(|part| readable_part(part)).try_for_each(|part| part_out(root, part, &[])))
        .and_then(|()| take_in(api, root, progress));
    if let Err(why) = took { not_in_yet(root, &why); }
}

fn not_in_yet(root: &FsPath, why: &Error) {
    once(root, "taking in", &why.code, || format!("a project: what is readable beside it isn't in it yet: {}", why.code));
}

fn move_in(api: &Api, root: &FsPath, view: &FsPath, from: &FsPath, copies: &mut Vec<KeptCopy>, at: usize, progress: &mut Progress) -> Result<(), Error> {
    let mut files = vec![];
    files_to_keep(from, FsPath::new(""), &mut files)?;
    // What shows whose it is goes last.
    files.sort_by_key(|(path, _)| path == FsPath::new(super::db::DB));
    let into = match &copies[at].into {
        Some(into) => into.clone(),
        None => {
            let name = from.file_name().ok_or_else(|| error("vault_root", "a copy has no name"))?.to_string_lossy();
            let mut into = FsPath::new(TAKEN_IN).join(&*name);
            let mut number = 1;
            while exists(&view.join(&into))? {
                number += 1;
                into = FsPath::new(TAKEN_IN).join(format!("{name}-{number}"));
            }
            copies[at].into = Some(into.clone());
            keep(root, copies)?;
            into
        }
    };
    let to = view.join(&into);
    // Cozy makes only folders and files there.
    if exists(&view.join(TAKEN_IN))? && !fs::symlink_metadata(view.join(TAKEN_IN)).map_err(io)?.is_dir() || storage_files(&to, &mut vec![]).is_err() {
        return Err(error("vault_copy_link", format!("{TAKEN_IN} in the project has a link in it")));
    }
    let take_back = || {
        let _ = delete(&to);
        let _ = fs::remove_dir(view.join(TAKEN_IN));
    };
    let copying = !copies[at].whole;
    if copying {
        if let Err(why) = copy_in(from, &to, &files, progress).and_then(|()| platform::durable::sync_dir(view).map_err(provider)) {
            // Outside it's all there still.
            take_back();
            return Err(why);
        }
        copies[at].whole = true;
        keep(root, copies)?;
    }
    // Held, nobody opens it as a project any more, which waits for this or is known by now. Without it, somebody reads it.
    let alone = try_transition(from);
    copies[at].own = is_own(api, root, &copies[at])?;
    let goes = alone.is_some() && !copies[at].own;
    let mut removed = goes && files.is_empty();
    for (path, _) in files.iter().filter(|_| goes) {
        if !same(&from.join(path), &to.join(path))? { continue; }
        step()?;
        let outside = from.join(path);
        in_read_only(&[up(&outside)], || fs::remove_file(&outside)).map_err(io)?;
        removed = true;
    }
    if copying && !removed {
        // Outside it's all there still, and may be another by now. Of one that was whole before, a part can be in the project alone.
        copies[at].whole = false;
        keep(root, copies)?;
        take_back();
        if copies[at].own { return Ok(()); }
    }
    if alone.is_none() && !copies[at].own || copying && !removed { return Err(error("vault_copy_changing", "its files are in use")); }
    if goes { remove_emptied(from, FsPath::new(""))?; }
    step()?;
    all_in(root, copies, at, Some(from).filter(|_| exists(from).unwrap_or(true)))
}

/// All of a copy is in the project. What was changed outside since, or is in use there, is a copy of its own: what's `left`.
fn all_in(root: &FsPath, copies: &mut Vec<KeptCopy>, at: usize, left: Option<&FsPath>) -> Result<(), Error> {
    let left = left.map(directory_id).transpose()?;
    let Some(path) = copies[at].into.take() else { return Ok(()) };
    let rest = KeptCopy { whole: false, stays: None, ..copies[at].clone() };
    copies[at] = KeptCopy { path, own: false, ..rest.clone() };
    if let Some(id) = left { copies.push(KeptCopy { id, ..rest }); }
    keep(root, copies)
}

/// Removes the folder `within` of a copy, with what Cozy makes again. One that has anything else in it stays.
fn remove_emptied(copy: &FsPath, within: &FsPath) -> Result<(), Error> {
    for entry in fs::read_dir(copy.join(within)).map_err(io)? {
        let entry = entry.map_err(io)?;
        let (path, kind) = (within.join(entry.file_name()), entry.file_type().map_err(io)?);
        if made_again(&path) && kind.is_dir() { delete(&entry.path()).map_err(io)?; }
        else if kind.is_dir() { remove_emptied(copy, &path)?; }
        else if made_again(&path) { in_read_only(&[&copy.join(within)], || fs::remove_file(entry.path())).map_err(io)?; }
    }
    let emptied = copy.join(within);
    // Not the folder the copy is in: that isn't Cozy's.
    let around = [up(&emptied)];
    match in_read_only(if within.as_os_str().is_empty() { &[] } else { &around }, || fs::remove_dir(&emptied)) {
        Err(why) if why.kind() != std::io::ErrorKind::DirectoryNotEmpty => Err(io(why)),
        _ => Ok(()),
    }
}

/// Puts the `files` of `from` that aren't in `to` yet there, onto the disk, if they fit on it.
fn copy_in(from: &FsPath, to: &FsPath, files: &[(PathBuf, u64)], progress: &mut Progress) -> Result<(), Error> {
    let mut missing = vec![];
    for (path, bytes) in files { if !same(&from.join(path), &to.join(path))? { missing.push((path, *bytes)); } }
    progress.begin_inventory();
    for (path, bytes) in &missing { progress.plan_file((*path).clone(), *bytes); }
    progress.inventory_done();
    fs::create_dir_all(to).map_err(io)?;
    let (needs, free) = (missing.iter().map(|(_, bytes)| bytes).sum::<u64>(), platform::durable::space(to).map_err(provider)?.free);
    // Encrypted, they're a little larger, and the disk isn't filled up.
    if needs > free / 10 * 9 {
        return Err(error("vault_copy_space", format!("the disk hasn't enough space: it takes {} MB, and {} MB are free", needs.div_ceil(1_000_000), free / 1_000_000)));
    }
    for (path, _) in missing {
        step()?;
        let target = to.join(path);
        fs::create_dir_all(target.parent().unwrap_or(to)).map_err(io)?;
        // By the handle that wrote it: that one is told if the disk refused a part.
        copy_file(&from.join(path), &target, progress)?.sync_all().map_err(io)?;
        progress.file_done();
    }
    sync_tree(to)?;
    platform::durable::sync_dir(to.parent().unwrap_or(to)).map_err(provider)
}

/// The files of a copy beside the project, by their paths in it, with their sizes: all but what Cozy makes again.
fn files_to_keep(copy: &FsPath, within: &FsPath, files: &mut Vec<(PathBuf, u64)>) -> Result<(), Error> {
    for entry in fs::read_dir(copy.join(within)).map_err(io)? {
        let entry = entry.map_err(io)?;
        let (path, kind) = (within.join(entry.file_name()), entry.file_type().map_err(io)?);
        if made_again(&path) { continue; }
        if kind.is_dir() { files_to_keep(copy, &path, files)?; }
        else if kind.is_file() { files.push((path, entry.metadata().map_err(io)?.len())); }
        // Without its name: the reason is kept beside the project.
        else { return Err(error("vault_file_type", "there's a link or another special file in it")); }
    }
    Ok(())
}

/// Whether both are files that hold the same.
fn same(one: &FsPath, other: &FsPath) -> Result<bool, Error> {
    Ok(exists(other)? && fs::symlink_metadata(other).map_err(io)?.is_file() && hash(one)? == hash(other)?)
}

/// What a write of the project's database or its log left at `path` as it was cut short (`durable::replace`): the old file is still there.
fn cut_short(path: &FsPath) -> bool {
    path.components().count() == 1 && path.to_str().and_then(|name| name.strip_prefix('.')).is_some_and(|name| name.starts_with(super::db::DB) && name.ends_with(".tmp"))
}

/// Whether Cozy makes the file at `path` in a project again: its caches, what this computer keeps in an open one, and a write cut short.
fn made_again(path: &FsPath) -> bool {
    use api::machine::project_area;
    let mut parts = path.components().map(|part| part.as_os_str().to_str());
    let (first, second) = (parts.next().flatten(), parts.next().flatten());
    first == Some(api::machine::LOCAL_PRIVATE_MARKER) || first == Some(".vault-calcifer") || cut_short(path)
        || (first == Some(project_area::DIR) && second.is_some_and(project_area::rebuildable))
}

/// The files that came with a copy of the project's folder made while it was open, still in it. Its own view, open, is mounted.
fn copied_open(root: &FsPath) -> Vec<PathBuf> {
    fs::read_dir(root.join(RUNTIME_DIR)).into_iter().flatten().flatten().filter_map(|runtime| copied_view(&runtime.path())).collect()
}

/// Whether `part` says that what's in it needs its keys.
fn sealed(part: &FsPath) -> bool { part.join(BACKING).exists() || part.join(KEYBAG_FILE).exists() }

/// What was copied of a view, on its way out with its stage ([`take_down`]).
const LEAVING: &str = ".vault-view-";

/// The folders of that in `part`, but for empty ones.
fn leaving(part: &FsPath) -> Result<Vec<PathBuf>, Error> {
    let entries = fs::read_dir(part).and_then(Iterator::collect::<std::io::Result<Vec<_>>>).map_err(io)?;
    Ok(entries.into_iter().filter(|entry| entry.file_name().to_string_lossy().starts_with(LEAVING) && entry.file_type().is_ok_and(|kind| kind.is_dir()) && !emptied(&entry.path()).unwrap_or(false)).map(|entry| entry.path()).collect())
}

fn readable_part(part: &FsPath) -> bool {
    (!sealed(part) || !copied_open(part).is_empty() || leaving(part).map_or(true, |views| !views.is_empty())) && holds_files(part).unwrap_or(true)
}

/// What in the project's folder came with a copy of it and needs no keys, and what it is.
fn copied_readable(root: &FsPath) -> Vec<(PathBuf, &'static str)> {
    let parts = stray_parts(root).into_iter().filter(|part| readable_part(part)).map(|at| (at, COPIED_PART));
    copied_open(root).into_iter().map(|at| (at, COPIED_OPEN)).chain(parts).collect()
}

/// What a copy from before a storage change is.
fn earlier(unencrypted: bool) -> &'static str {
    if unencrypted { "an unencrypted copy of the project from before it was encrypted" }
    else { "a copy of the project from before its keys changed, which the old passphrase and recovery secret still open" }
}

/// The original a finished storage change hasn't removed from the project's folder yet, with its receipt.
fn leftover(root: &FsPath) -> Option<Conversion> {
    let record = conversion(root).ok().flatten().filter(|record| record.plain.is_none())?;
    let switched = Keybag::load(&root.join(KEYBAG_FILE)).is_ok_and(|bag| bag.info().key_id == record.key_id);
    (switched && !emptied(&record.saved).unwrap_or(false)).then_some(record)
}

/// The folder of an encrypted project's decryption that was undone, if it couldn't be deleted yet.
fn undone_decryption(root: &FsPath) -> Option<PathBuf> {
    if converting(root) || !encrypted(root) { return None; }
    let record = conversion(root).ok().flatten().filter(|record| record.switched.is_none() && record.plain.as_ref().is_some_and(|plain| !plain.ready))?;
    readable_part(&record.staged).then_some(record.staged)
}

/// Whether all in a closed encrypted project's folder needs its keys: nothing readable came with a copy of it, and a storage change that
/// didn't end was one of the keys, or its unencrypted original is gone and the names of its files too.
fn all_encrypted(root: &FsPath) -> bool {
    !both_forms(root) && copied_readable(root).is_empty() && conversion(root).is_ok_and(|record| record.is_none_or(|record| record.plain.is_none() && (record.source_key.is_some() || record.source_files.is_empty() && emptied(&record.saved).unwrap_or(false))))
}

/// Why a project that nothing has open isn't locked, and what to do.
fn storage_pending(root: &FsPath) -> Error {
    let copied = copied_readable(root).into_iter().map(|(at, what)| format!("{what}, at {}", at.display())).collect::<Vec<_>>().join("; ");
    let left = match leftover(root) {
        _ if both_forms(root) => "its folder has the project twice, encrypted and not. Unlock it: Cozy opens the newer version and keeps the other".into(),
        _ if !copied.is_empty() => format!("in its folder are files that can be read without its passphrase: {copied}. Unlock the project once and Cozy takes them in, encrypted"),
        Some(record) => format!("{} is still in its folder, at {}. Unlock the project and Cozy removes that, or moves it out if it can't be checked", earlier(record.source_key.is_none()), record.saved.display()),
        None => undone_decryption(root).map_or_else(|| "its last storage change isn't finished. Unlock the project and Cozy finishes it".into(),
            |part| format!("in its folder are files that can be read without its passphrase: {COPIED_PART}, at {}. The project holds everything in it, so delete it", part.display())),
    };
    Error::new(Kind::Conflict, "project_storage_pending", format!("The project isn't locked: it's closed, but {left}.")).next("cozy vault unlock")
}

/// Why a lock isn't a success though the project is locked: files of it beside it can be read, as they aren't in it yet or can't go in.
fn readable_beside(root: &FsPath) -> Option<Error> {
    let left: Vec<_> = kept(root).iter().filter_map(|copy| {
        let why = copy.stays.as_ref().map(|why| format!(" (it couldn't go in: {why})")).unwrap_or_default();
        Some(format!("{}, at {}{why}", copy.what(), copy.to_take_in(root)?.display()))
    }).collect();
    (!left.is_empty()).then(|| Error::new(Kind::Conflict, "project_storage_pending", format!("The project is locked, but beside it are files of it that can be read without its passphrase: {}. When you next unlock the project, Cozy takes in what it can.", left.join("; "))).next("cozy vault unlock"))
}

/// What to tell the person of each copy from an earlier storage change, for as long as it's there: one still in the project's folder,
/// and each one Cozy moved out beside it.
pub(super) fn kept_copies(root: &FsPath) -> Vec<String> {
    let copies = kept(root);
    // Its record goes once it has. While a storage change is going, a copy is recorded before it's there.
    if copies.iter().any(|copy| copy.gone(root)) && let Some(_operation) = operating_now(root) && !receipt_path(root).exists() {
        let written = recorded(root).and_then(|mut copies| {
            copies.retain(|copy| !copy.gone(root));
            keep(root, &copies)
        });
        if let Err(why) = written { once(root, "kept", &why.code, || format!("a project: copies of its files stay in its place: {}", why.code)); }
    }
    let inside = leftover(root).map(|record| {
        let unreadable = || work_view(root).is_ok_and(|view| super::kept_identity(&view).map(|(id, _)| id) != project_id(root));
        let then = if unreadable() {
            "The project's database can't be read, so keep this copy: it may be the only good one."
        } else if record.verified && !record.copied && work_view(root).is_ok() {
            "The project holds everything it does, so you can delete it."
        } else if record.verified {
            "Unlock the project and Cozy removes it. If it then says the project's database can't be read, keep the copy."
        } else if record.source_key.is_none() {
            "Unlock the project and Cozy removes it, or takes it into the project if it can't be checked."
        } else {
            "Unlock the project and Cozy removes it, or moves it out beside the project if it can't be checked."
        };
        format!("Cozy hasn't yet removed {}: {}. {then}", earlier(record.source_key.is_none()), record.saved.display())
    });
    let takes_in = if held(root).is_some() { "Lock the project and Cozy takes it in, encrypted." } else { "Unlock the project and Cozy takes it in, encrypted." };
    let copied = copied_open(root).into_iter().map(|view| format!("In the project's folder is {COPIED_OPEN}: {}. {takes_in}", view.display()));
    let undone = undone_decryption(root).map(|part| format!("In the project's folder is {COPIED_PART}, unencrypted, that Cozy couldn't delete: {}. The project holds everything in it, so delete it yourself.", part.display()));
    let strays = if converting(root) { vec![] } else { stray_parts(root) }.into_iter().map(|part| match holds_files(&part).unwrap_or(true) {
        true if encrypted(root) && readable_part(&part) => format!("In the project's folder is {COPIED_PART}, unencrypted: {}. {takes_in}", part.display()),
        true => format!("In the project's folder is {COPIED_PART}: {}. Open the project and Cozy moves it out beside the project.", part.display()),
        false => format!("This folder was copied while the project's storage was being changed, and the copying may have missed files. If you still have the original, copy its folder again. To stop being told, delete {}.", part.display()),
    });
    let here = std::iter::once(root.to_owned()).chain(work_view(root)).find_map(|at| lacks(&at).map(|lacks| (at, lacks))).map(|(at, lacks)| {
        let said = [("missed", &lacks.missed), ("caught another version of", &lacks.other)].iter().filter_map(|(did, files)| missed(files).map(|names| format!("{did} {names}"))).collect::<Vec<_>>().join(" and ");
        let said = if said.is_empty() { "may have missed files" } else { said.as_str() };
        // Its log can be older than it is.
        let damaged = if lacks.other.iter().any(|path| path.starts_with(BACKING) || path == FsPath::new(super::db::DB)) { " The project's database may be damaged." } else { "" };
        format!("This folder was copied while the project's storage was being changed, and the copying {said}.{damaged} If you still have the original, copy its folder again. To stop being told, delete {}.", at.join(TRANSITION_VERIFY).display())
    });
    // What the project lacks may be in what was moved out of it. In an encrypted one, only its view says.
    let (partial, locked) = (here.is_some(), encrypted(root) && work_view(root).is_err());
    let there = |copy: &KeptCopy| copy.found(root).or_else(|| {
        let into = if copy.whole { copy.into.as_ref()? } else { Some(&copy.path).filter(|_| copy.is_in())? };
        let Ok(view) = work_view(root) else { return Some(into.clone()) };
        Some(view.join(into)).filter(|at| exists(at).unwrap_or(true))
    });
    let both = both_forms(root).then(|| "This folder has the project twice, encrypted and not, as a backup copied over an earlier one can. Unlock it: Cozy opens the newer version and keeps the other.".to_owned());
    inside.into_iter().chain(undone).chain(both).chain(here).chain(copied).chain(strays).chain(copies.iter().filter_map(|copy| there(copy).map(|path| {
        let lacks = lacks(&path).and_then(|lacks| missed(&lacks.missed)).map(|names| format!(" It lacks {names}.")).unwrap_or_default();
        let then = if partial || copy.part { "It may hold what the project lacks, so look in it before you delete it." }
            else if copy.older { "The project has all its edits. Check the project, then delete the copy." }
            else if locked { "Before you delete it, unlock the project: Cozy then says whether the project lacks files." }
            else { "Cozy can't tell whether the project holds everything it does. Check the project, then delete the copy." };
        if copy.own { return format!("{} is an unencrypted project with files of this one.", path.display()); }
        if copy.to_take_in(root).is_some() {
            let then = match &copy.stays {
                Some(why) => format!("Cozy couldn't take it into the project: {why}. It tries again when you next unlock the project."),
                None => takes_in.to_owned(),
            };
            return format!("Beside the project are readable files: {}, {}.{lacks} {then}", path.display(), copy.what());
        }
        let kept = if copy.is_in() || copy.whole { "took into the project, so that nobody else can read it," } else { "kept" };
        format!("Cozy {kept} {}: {}.{lacks} {then}", copy.what(), path.display())
    }))).collect()
}

/// What to tell the person of those copies as the project goes to the trash, and the record of them with it.
pub(super) fn copies_left_by_deleting(root: &FsPath) -> Vec<String> {
    let inside = leftover(root).map(|record| format!("Also in the trash, in the project's folder: {}. Empty the trash to remove it.", earlier(record.source_key.is_none())));
    let copied = copied_open(root).into_iter().map(|_| format!("Also in the trash, in the project's folder: {COPIED_OPEN}. Empty the trash to remove it."));
    inside.into_iter().chain(copied).chain(kept(root).iter().filter(|copy| !copy.own).filter_map(|copy| copy.found(root).map(|path| {
        format!("Not in the trash: {}. Cozy had kept it, {}. Delete it too if you don't want it.", path.display(), copy.what())
    }))).collect()
}

/// The engine's records of a project's runs, in its area.
fn records(view: &FsPath) -> PathBuf { view.join(api::machine::project_area::DIR).join("objects.sqlite3") }

/// Whether `error` is that nothing can open this project, as its database can't be read or put right (cl-1535). Then
/// nothing has it to save first, and it locks as it is.
fn stays_shut(api: &Arc<Api>, root: &FsPath, error: &Error) -> bool {
    matches!(error.code.as_str(), "project_db" | super::db::SHUT | super::folder::DISK_FAILED | "project_unknown" | "vault_database") && !api.projects.now_open().iter().any(|project| project.root == root)
}

/// What to tell the person of each log in the open project at `view` whose last save was torn (`platform::durable::torn`), for as long as
/// what was kept of it is there.
pub(super) fn damaged_logs(view: &FsPath) -> Vec<String> {
    let of = |database: PathBuf, what: &str| platform::durable::torn::kept(&database).into_iter().map(|kept| {
        let missing = match kept.saves {
            // Its last save was whole all the same.
            Some(0) => "Nothing is missing".to_owned(),
            Some(1) => "At most one save is missing".to_owned(),
            Some(saves) => format!("At most {saves} saves are missing"),
            None => "The last saves may be missing, and it can't be told how many".to_owned(),
        };
        format!(
            "A power loss or a full disk damaged the end of {what}. {missing}. The database and its log as they were are in {} and {}. Cozy doesn't delete them: check the project, then delete both.",
            kept.database.display(), kept.log.display(),
        )
    }).collect::<Vec<_>>();
    [of(view.join(super::db::DB), "what this project saved last"), of(records(view), "this project's records of its runs")].concat()
}

/// A killed conversion's target view can outlive its provider as a dead mount inside the
/// stage: detach it first, or removing the stage fails on it. What the stage was for is in place by then: one that can't go is only named.
fn remove_stage(staged: &FsPath) -> Result<(), Error> {
    step()?;
    if !exists(staged)? { return Ok(()); }
    take_down(staged).map_err(|why| undeleted(staged, &why.message))
}

/// That `folder`, which a storage change is through with, is still there.
fn undeleted(folder: &FsPath, why: impl std::fmt::Display) -> Error {
    let why = why.to_string();
    let readable = if folder.parent().is_some_and(encrypted) && readable_part(folder) { ", and its files can be read without the passphrase" } else { "" };
    error("vault_cleanup_pending", format!("the folder {} couldn't be deleted{readable}: {}. The project holds everything in it, so delete it yourself", folder.display(), why.trim_end_matches('.')))
}

/// Deletes `folder` of Cozy's own, also with a read-only one in it: a project's keep their modes. If a part stays of one that was encrypted,
/// it still says so: [`readable_part`] would take that part for files that need no keys (cl-1930).
fn delete(folder: &FsPath) -> std::io::Result<()> {
    let was_sealed = sealed(folder);
    let deleted = match fs::remove_dir_all(folder) {
        #[cfg(unix)]
        Err(why) if why.kind() == std::io::ErrorKind::PermissionDenied => open_up(folder).and_then(|()| fs::remove_dir_all(folder)),
        deleted => deleted,
    };
    if was_sealed && deleted.is_err() && !sealed(folder) && !emptied(folder).unwrap_or(true) { let _ = fs::create_dir(folder.join(BACKING)); }
    deleted
}

/// Lets this user write in each folder of `folder`, which goes. It follows no link.
#[cfg(unix)]
fn open_up(folder: &FsPath) -> std::io::Result<()> {
    use rustix::fs::{Dir, FileType, Mode};
    fn each(folder: Option<std::os::fd::OwnedFd>) -> std::io::Result<()> {
        let Some(folder) = folder else { return Ok(()) };
        rustix::fs::fchmod(&folder, Mode::RWXU)?;
        for entry in Dir::read_from(&folder)? {
            let entry = entry?;
            let name = entry.file_name();
            if ![c".", c".."].contains(&name) && matches!(entry.file_type(), FileType::Directory | FileType::Unknown) { each(own_folder(&folder, name)?)?; }
        }
        Ok(())
    }
    each(own_folder(rustix::fs::CWD, folder)?)
}

fn take_down(staged: &FsPath) -> Result<(), Error> {
    // What was copied of a stage's view goes with the stage: never by its own path, which a view still mounted would refuse.
    retire_views(staged, |view| fs::rename(view, staged.join(format!("{LEAVING}{}", fresh()))).map_err(io))?;
    delete(staged).map_err(io)
}

fn exists(path: &FsPath) -> Result<bool, Error> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(why) => Err(io(why)),
    }
}

fn original_plain_source(record: &Conversion, path: &FsPath) -> Result<bool, Error> {
    let plain = record.plain.as_ref().expect("plaintext conversion");
    if !exists(path)? { return Ok(false); }
    if directory_id(path)? != plain.source_id { return Ok(false); }
    let bag = Keybag::load(&path.join(KEYBAG_FILE)).map_err(key)?.info();
    Ok(bag.key_id == record.key_id && bag.project_id == plain.project_id && bag.generation == plain.generation)
}

fn plain_target(record: &Conversion, path: &FsPath) -> Result<bool, Error> {
    let plain = record.plain.as_ref().expect("plaintext conversion");
    if !exists(path)? { return Ok(false); }
    Ok(directory_id(path)? == plain.staged_id && !exists(&path.join(KEYBAG_FILE))?
        && plain_project_id(path).as_deref() == Some(&plain.project_id))
}

fn clear_conversion(record: &Conversion) -> Result<(), Error> {
    step()?;
    let receipt = receipt_path(&record.root);
    fs::remove_file(&receipt).map_err(io)?;
    platform::durable::sync_dir(receipt.parent().ok_or_else(|| error("vault_root", "the transition receipt has no parent"))?).map_err(provider)
}

/// The original encrypted directory remains authoritative until both renames commit.
/// A durable copying intent also owns an incomplete stage, so ordinary failures can
/// immediately remove partial plaintext rather than leaving it until the next launch.
fn recover_plain(record: &Conversion) -> Result<(), Error> {
    let plain = record.plain.as_ref().expect("plaintext conversion");
    if plain.generation == 0 || plain.project_id.is_empty() { return Err(error("vault_recovery", "invalid plaintext conversion identity")); }
    if original_plain_source(record, &record.root)? && !exists(&record.saved)? {
        if exists(&record.staged)? {
            if directory_id(&record.staged)? != plain.staged_id { return Err(error("vault_recovery", "the plaintext stage was replaced; preserve it before retrying")); }
            delete(&record.staged).map_err(|why| error("vault_cleanup_pending", format!("partial plaintext cleanup is pending at {}: {why}; retry decrypt", record.staged.display())))?;
        }
        return clear_conversion(record);
    }
    if plain.ready && !exists(&record.root)? && original_plain_source(record, &record.saved)? && plain_target(record, &record.staged)? {
        fs::rename(&record.staged, &record.root).map_err(io)?;
        platform::durable::sync_dir(record.root.parent().expect("validated conversion parent")).map_err(provider)?;
    }
    if !plain.ready || !plain_target(record, &record.root)? {
        return Err(error("vault_recovery", format!("plaintext conversion needs recovery; preserved source: {}; stage: {}", record.saved.display(), record.staged.display())));
    }
    finish_plain(record)
}

fn recover_pending_plain(root: &FsPath) -> Result<(), Error> {
    let record = conversion(root)?.filter(|record| record.plain.is_some())
        .ok_or_else(|| error("vault_recovery", "the durable plaintext conversion receipt is unavailable"))?;
    if record.internal { recover_internal(&record) } else { recover_plain(&record) }
}

fn finish_plain(record: &Conversion) -> Result<(), Error> {
    let plain = record.plain.as_ref().expect("plaintext conversion");
    if !plain.ready || !plain_target(record, &record.root)? { return Err(error("vault_recovery", "the plaintext replacement did not verify")); }
    if exists(&record.saved)? {
        if directory_id(&record.saved)? != plain.source_id
            || (!plain.cleanup_started && !original_plain_source(record, &record.saved)?) {
            return Err(error("vault_recovery", "the preserved encrypted source was replaced; cleanup refused"));
        }
    }
    let scope = crate::private_io::retained_scope(&record.root, &plain.project_id)?;
    match scope {
        Some(scope) if scope.storage.generation == plain.generation => {},
        Some(_) => return Err(error("vault_recovery", "the plaintext execution generation changed")),
        None => { crate::private_io::descriptor_for_mounted(&record.root, &plain.project_id, plain.generation)?; },
    }
    register_plain_root(&record.root, &plain.project_id)?;
    if exists(&record.saved)? {
        if !plain.cleanup_started {
            let mut cleaning = record.clone();
            cleaning.plain.as_mut().expect("plaintext conversion").cleanup_started = true;
            save_conversion(&cleaning)?;
        }
        if directory_id(&record.saved)? != plain.source_id { return Err(error("vault_recovery", "the preserved source changed before cleanup")); }
        delete(&record.saved).map_err(|why| error("vault_cleanup_pending", format!("plaintext replacement verified, but old encrypted source cleanup is pending at {}: {why}; retry decrypt", record.saved.display())))?;
        platform::durable::sync_dir(record.root.parent().expect("validated conversion parent")).map_err(provider)?;
    }
    clear_conversion(record)
}

/// Unmounts a new project's view with all of it on the disk. Through the view only its files' bytes get there: securefs flushes no
/// folder, nor the configuration it wrote as it made the backing, and without that one a power loss leaves nothing that opens (cl-1531).
fn finish_written(mount: &mut Mounted, backing: &FsPath) -> Result<(), Error> {
    let flushed = sync_tree(mount.view());
    mount.finish().map_err(provider)?;
    flushed?;
    sync_tree(backing)
}

fn sync_tree(path: &FsPath) -> Result<(), Error> {
    for entry in fs::read_dir(path).map_err(io)? {
        let entry = entry.map_err(io)?;
        let kind = entry.file_type().map_err(io)?;
        if kind.is_dir() { sync_tree(&entry.path())?; }
        else if kind.is_file() { sync_plain_file(&entry.path())?; }
        else { return Err(error("vault_file_type", "plaintext staging accepts ordinary files and directories only")); }
    }
    platform::durable::sync_dir(path).map_err(provider)
}

fn sync_plain_file(path: &FsPath) -> Result<(), Error> {
    #[cfg(not(windows))]
    { fs::File::open(path).and_then(|file| file.sync_all()).map_err(io) }
    #[cfg(windows)]
    {
        // FlushFileBuffers needs a writable handle. Only the owned stage is changed;
        // restore its original attribute even if opening that handle fails.
        let permissions = fs::metadata(path).map_err(io)?.permissions();
        let readonly = permissions.readonly();
        if readonly {
            let mut writable = permissions.clone();
            writable.set_readonly(false);
            fs::set_permissions(path, writable).map_err(io)?;
        }
        let opened = fs::OpenOptions::new().read(true).write(true).open(path);
        let restored = if readonly { fs::set_permissions(path, permissions) } else { Ok(()) };
        let file = opened.map_err(io)?;
        restored.map_err(io)?;
        file.sync_all().map_err(io)
    }
}

fn decrypt(api: &Arc<Api>, root: &FsPath, progress: &mut Progress, transition: &ProjectTransition) -> Result<(), Error> {
    // This makes a retry after a completed or recovered switch harmless.
    if !encrypted(root) { return Ok(()); }
    // `operate` found its view open. A close this decrypt retries has revoked it since, so it reads the mount as work does.
    let published = work_view(root)?;
    let session = held(root).ok_or_else(|| locked(root))?;
    let (secret, info) = {
        let session = entered(&session);
        (session.secret.as_ref().ok_or_else(reauth_required)?.duplicate(), session.keybag.info())
    };
    if super::kept_identity(&published).as_ref().is_none_or(|(id, _)| id != &info.project_id) {
        return Err(error("vault_identity", "the unlocked project does not match its keybag"));
    }
    no_nested(api, root)?;
    let engine = Provider::discover_with(&api.machines.hubs.home().tools(), api.machines.securefs.as_deref()).map_err(unusable)?;
    let converting = Converting::begin(root).ok_or_else(|| error("vault_busy", "the project is already being converted"))?;
    close(api, root, transition)?;
    root.parent().ok_or_else(|| error("vault_root", "cannot decrypt a filesystem root"))?;
    progress.phase("validating");
    let source_files = encrypted_files(root)?;
    let suffix = fresh();
    let staged = root.join(format!(".cozy-vault-stage-{suffix}"));
    fs::create_dir(&staged).map_err(io)?;
    platform::durable::set_mode(&staged, 0o700).map_err(provider)?;
    let saved = root.join(format!(".cozy-project-source-{suffix}"));
    fs::create_dir(&saved).map_err(io)?;
    platform::durable::set_mode(&saved, 0o700).map_err(provider)?;
    let mut record = Conversion {
        root: root.to_owned(), staged: staged.clone(), saved: saved.clone(),
        key_id: info.key_id, remove_source: true, source_id: Some(directory_id(&saved)?), root_id: Some(directory_id(root)?), staged_id: Some(directory_id(&staged)?), ready: false, internal: true, source_key: None, backing_id: None, verified: false,
        plain: Some(PlainConversion { project_id: info.project_id.clone(), generation: info.generation, ready: false,
            source_id: directory_id(root)?, staged_id: directory_id(&staged)?, cleanup_started: false }),
        source_files, target_files: vec![], copied: false, switched: None, settled: None, forms: false,
    };
    begin_conversion(&record)?;
    let outcome = (|| {
        let runtime = project_runtime(api, root)?;
        let source_view = view_path(&runtime)?;
        progress.phase("mounting");
        let mut source = secret.with_bytes(|bytes| engine.mount(&root.join(BACKING), &source_view, bytes,
            MountOptions { idle_timeout: None, read_only: !cfg!(windows), session: None })).map_err(mounting)?;
        progress.phase("validating");
        progress.begin_inventory();
        walk_tree(source.view(), None, FsPath::new(""), true, !cfg!(windows), progress)?;
        progress.inventory_done();
        progress.phase("copying");
        walk_tree(source.view(), Some(&staged), FsPath::new(""), true, !cfg!(windows), progress)?;
        progress.phase("verifying");
        save_snapshot(&staged, &progress.read)?;
        sync_tree(&staged)?;
        if !plain_target(&record, &staged)? { return Err(error("vault_identity", "the plaintext snapshot did not retain the project identity")); }
        if !snapshot_holds(&staged, true)? { return Err(unverified(root)); }
        record.verified = true;
        source.finish().map_err(provider)?;
        retire_runtime(&runtime)?;
        record.plain.as_mut().expect("plaintext conversion").ready = true;
        save_conversion(&record)?;
        if !original_plain_source(&record, root)? || fs::read_dir(&record.saved).map_err(io)?.next().is_some() { return Err(error("vault_recovery", "the encrypted source changed before cutover")); }
        progress.phase("committing");
        recover_internal(&record)
    })();
    if let Err(why) = outcome {
        // Keep the directory handoff active and reload its durable state: cleanup
        // may have advanced beyond our original in-memory record before failing.
        if let Err(recovery) = recover_pending_plain(root) && recovery.code != "vault_cleanup_pending" {
            return Err(error("vault_recovery", format!("{why}; {recovery}; retry decrypt after resolving the preserved source/stage")));
        }
        if encrypted(root) { return Err(why); }
    }
    drop(converting);
    // What couldn't be deleted moves out, and the project's status names it.
    if exists(&receipt_path(root))? { recover_under_guards(root, true)?; }
    crate::events::release_project_readers(&info.project_id);
    crate::events::project_vault(&info.project_id, "plain");
    Ok(())
}

/// A decrypt that failed after its close revoked the view leaves the project locking (its custody was being sealed, so the
/// view isn't given back): it says so, and how to go on.
fn decrypt_failed(root: &FsPath, failed: Error) -> Error {
    let open = held(root).is_some_and(|session| !lapsed(&entered(&session)));
    if !encrypted(root) || open { return failed; }
    Error::new(failed.kind, failed.code.clone(), format!("{}; the project locked as decrypting closed it", failed.message))
        .remedy("unlock the project, then decrypt it again").next("cozy vault unlock")
}

fn no_nested(api: &Api, root: &FsPath) -> Result<(), Error> {
    let nested = api.calcifer.maintenance_store().known_projects().map_err(|e| error("vault_journal", e))?
        .into_iter().any(|project| project.path != root && project.path.starts_with(root) && project.path.exists());
    if nested || api.projects.now_open().iter().any(|project| project.root != root && project.root.starts_with(root)) {
        return Err(Error::new(Kind::Conflict, "vault_nested_project", "move nested projects outside this project before converting its storage"));
    }
    Ok(())
}

/// What the answer to a change that is made says of `why` it couldn't be finished.
fn changed_but(why: &Error) -> String {
    format!("The change is made, but Cozy couldn't finish what comes after it: {}", why.message)
}

/// The project's storage replaced by a copy under `keybag`'s keys, answering as [`switched`] does.
fn convert(api: &Arc<Api>, root: &FsPath, keybag: Keybag, secret: ProjectSecret, times: Times, progress: &mut Progress, transition: &ProjectTransition) -> Result<Option<String>, Error> {
    let source = view(root)?;
    // A child project has its own activity, connections and transition gate. Never move/delete
    // its live storage as an incidental part of converting its parent.
    no_nested(api, root)?;
    progress.phase("validating");
    let managed = managed_tree(&source)?;
    let old_secret = match held(root) {
        Some(session) => Some(entered(&session).secret.as_ref().ok_or_else(reauth_required)?.duplicate()),
        None => None,
    };
    if old_secret.is_none() && plain_generation_for_encrypt(root, &keybag.info().project_id)? != keybag.info().generation {
        return Err(error("vault_key", "the plaintext execution generation changed before encryption"));
    }
    let target_keybag = keybag.clone();
    let _converting = Converting::begin(root).ok_or_else(|| error("vault_busy", "the project is already being converted"))?;
    forget(api, root, transition)?;
    if old_secret.is_none() {
        if let crate::private_io::Sealed::Owed(_) = tokio::runtime::Handle::current().block_on(crate::private_io::close_private_project(api, root))? {
            return Err(unanswered_seal());
        }
        crate::runs::files::release_private(root)?;
    }
    // Checkpoint before measuring: the source DB's file length must include
    // committed WAL pages, and the inventory must match what the copy retains.
    progress.begin_inventory();
    walk_tree(&source, None, FsPath::new(""), managed, false, progress)?;
    progress.inventory_done();
    root.parent().ok_or_else(|| Error::new(Kind::Usage, "vault_root", "cannot convert a filesystem root"))?;
    let engine = Provider::discover_with(&api.machines.hubs.home().tools(), api.machines.securefs.as_deref()).map_err(unusable)?;
    // Retire the published old view BEFORE snapshotting an encrypted project. A native editor
    // must release its stale handles (Busy refuses). The replacement source mount is never
    // published to apps. Windows lacks a qualified read-only provider: do not browse conversion
    // drives while this runs; Linux/macOS enforce a read-only source volume.
    let source_files = if old_secret.is_some() {
        close(api, root, transition)?;
        encrypted_files(root)?
    } else { unencrypted_files(&source, progress)? };
    let suffix = fresh();
    let staged = root.join(format!(".cozy-vault-stage-{suffix}"));
    let saved = root.join(format!(".cozy-project-source-{suffix}"));
    fs::create_dir(&staged).map_err(io)?;
    platform::durable::set_mode(&staged, 0o700).map_err(provider)?;
    fs::create_dir(&saved).map_err(io)?;
    platform::durable::set_mode(&saved, 0o700).map_err(provider)?;
    let mut receipt = Conversion { root: root.to_owned(), staged: staged.clone(), saved: saved.clone(),
        key_id: target_keybag.info().key_id, remove_source: true, source_id: Some(directory_id(&saved)?), root_id: Some(directory_id(root)?),
        staged_id: Some(directory_id(&staged)?), ready: false, internal: true,
        source_key: Keybag::load(&root.join(KEYBAG_FILE)).ok().map(|bag| bag.info().key_id),
        backing_id: None, verified: false, plain: None, source_files, target_files: vec![], copied: false, switched: None, settled: None, forms: false };
    begin_conversion(&receipt)?;
    secret.with_bytes(|bytes| engine.create(&staged.join(BACKING), bytes)).map_err(mounting)?;
    keybag.save(&staged.join(KEYBAG_FILE)).map_err(key)?;
    receipt.backing_id = Some(directory_id(&staged.join(BACKING))?);
    save_conversion(&receipt)?;
    let mut source_mount = None;
    let mut source_runtime = None;
    let source = if let Some(old) = &old_secret {
        let runtime = project_runtime(api, root)?;
        let view = view_path(&runtime)?;
        let mounted = old.with_bytes(|bytes| engine.mount(&root.join(BACKING), &view, bytes, MountOptions { idle_timeout: None, read_only: !cfg!(windows), session: None })).map_err(mounting)?;
        let path = mounted.view().to_owned();
        source_mount = Some(mounted);
        source_runtime = Some(runtime);
        path
    } else { source };
    let runtime = project_runtime(api, &staged)?;
    let view = view_path(&runtime)?;
    progress.phase("mounting");
    let mut target = secret.with_bytes(|bytes| engine.mount(&staged.join(BACKING), &view, bytes, MountOptions { idle_timeout: None, read_only: false, session: None })).map_err(mounting)?;
    progress.phase("copying");
    walk_tree(&source, Some(target.view()), FsPath::new(""), managed, source_mount.is_some() && !cfg!(windows), progress)?;
    progress.phase("verifying");
    save_snapshot(target.view(), &progress.read)?;
    finish_written(&mut target, &staged.join(BACKING))?;
    retire_runtime(&runtime)?;
    receipt.target_files = encrypted_files(&staged)?;
    save_conversion(&receipt)?;
    if let Some(mut source) = source_mount.take() { source.finish().map_err(provider)?; }
    if let Some(runtime) = source_runtime { retire_runtime(&runtime)?; }
    // Read back through a mount opened anew while the original is still the project: from the switch on, any use changes these files.
    let runtime = project_runtime(api, &staged)?;
    let view = view_path(&runtime)?;
    let mut replacement = secret.with_bytes(|bytes| engine.mount(&staged.join(BACKING), &view, bytes, MountOptions { idle_timeout: None, read_only: !cfg!(windows), session: None })).map_err(mounting)?;
    receipt.verified = snapshot_holds(replacement.view(), true)?;
    replacement.finish().map_err(provider)?;
    retire_runtime(&runtime)?;
    if !receipt.verified { return Err(unverified(root)); }
    receipt.ready = true;
    save_conversion(&receipt)?;
    progress.phase("committing");
    switched(&receipt, || {
        // The source is still intact if reopening fails. It is never deleted before the verified switch.
        // Its maximum passed meanwhile: it ends locked, as it would have without the change.
        if !times.over() {
            progress.phase("opening");
            mount(api, root, keybag, secret, times)?;
        }
        drop(_converting);
        progress.phase("cleaning_up");
        Ok(())
    })
}

/// The project given its replacement, `reopen`ed and cleaned up. An error leaves it the keys it had. Once it has its new ones, only the
/// change's answer has their recovery secret, so what fails from there on is said in that answer.
fn switched(record: &Conversion, reopen: impl FnOnce() -> Result<(), Error>) -> Result<Option<String>, Error> {
    switch_storage(record)?;
    let finished = platform::durable::sync_dir(&record.root).map_err(provider).and_then(|()| reopen()).and_then(|()| finish_conversion(&record.root));
    Ok(finished.err().map(|why| changed_but(&why)))
}

/// Moves the source aside and the verified replacement into its place. The replacement's keybag goes in last, as the one rename that
/// makes the change: an error means it isn't in, and recovery puts the source back.
fn switch_storage(record: &Conversion) -> Result<(), Error> {
    verify_owned_directories(record)?;
    move_children(&record.root, &record.saved, &root_control_paths(record))?;
    let (keybag, placed) = (record.staged.join(KEYBAG_FILE), record.root.join(KEYBAG_FILE));
    move_children(&record.staged, &record.root, &[record.staged.join(RUNTIME_DIR), keybag.clone()])?;
    if exists(&placed)? { return Err(error("vault_recovery", "a storage destination already exists; both copies were preserved")); }
    step()?;
    fs::rename(keybag, placed).map_err(io)
}

/// The plain project in `root`, open, and its first keys. The keybag holds the id and code it was opened with: a copy's are its own.
fn first_keys(api: &Arc<Api>, root: &FsPath, passphrase: SecretString) -> Result<(Arc<super::Project>, project_vault::CreatedKeybag, Vec<String>), Error> {
    let project = api.projects.open(api, root)?;
    let generation = plain_generation_for_encrypt(root, &project.id)?;
    let (created, copies) = super::vault_sync::first_generation(root, &project.id, &project.code, generation, passphrase)?;
    Ok((project, created, copies))
}

fn plain_generation_for_encrypt(root: &FsPath, id: &str) -> Result<u64, Error> {
    match crate::private_io::retained_copy_storage(root)? {
        Some(storage) if storage.project_id == id => storage.generation.checked_add(1)
            .ok_or_else(|| error("vault_key", "project key generations are exhausted")),
        // A copied native document already has a new identity. Its old retained
        // records stay inert; the replacement mount creates a fresh namespace.
        _ => Ok(1),
    }
}

fn managed_tree(source: &FsPath) -> Result<bool, Error> {
    // Executable environments contain interpreter symlinks. They are reproducible caches,
    // not retained content. Only omit them for a verified managed view, never a plain user folder.
    let logical = logical(source);
    let identity = Keybag::load(&logical.join(KEYBAG_FILE)).ok().map(|bag| (bag.info().project_id, Some(bag.info().generation)))
        .or_else(|| plain_project_id(source).map(|id| (id, None)));
    let managed = identity.is_some_and(|(id, generation)| {
        fs::read(source.join(api::machine::LOCAL_PRIVATE_MARKER)).ok()
            .and_then(|bytes| serde_json::from_slice::<api::machine::LocalPrivateMarker>(&bytes).ok())
            .is_some_and(|marker| marker.format_version == 1 && marker.storage.project_id == id
                && marker.storage.generation > 0 && generation.is_none_or(|generation| marker.storage.generation == generation)
                && platform::durable::canonical(source).is_ok_and(|path| path == marker.storage.view_root))
    }) || (plain_project_id(source).is_some() && crate::private_io::retained_copy_storage(source)?.is_some());
    Ok(managed)
}

#[cfg(test)]
fn copy_tree(source: &FsPath, target: &FsPath) -> Result<(), Error> {
    walk_tree(source, Some(target), FsPath::new(""), managed_tree(source)?, false, &mut Progress::quiet())
}

#[cfg(test)]
fn copy_tree_at(source: &FsPath, target: &FsPath, relative: &FsPath, managed: bool, frozen: bool) -> Result<(), Error> {
    walk_tree(source, Some(target), relative, managed, frozen, &mut Progress::quiet())
}

fn walk_tree(source: &FsPath, target: Option<&FsPath>, relative: &FsPath, managed: bool, frozen: bool, progress: &mut Progress) -> Result<(), Error> {
    let transition = if relative.as_os_str().is_empty() { conversion(&logical(source))?.filter(|record| record.internal) } else { None };
    for entry in fs::read_dir(source).map_err(io)? {
        let entry = entry.map_err(io)?;
        let kind = entry.file_type().map_err(io)?;
        let from = entry.path();
        if transition.as_ref().is_some_and(|record| root_control_paths(record).iter().any(|path| path == &from)) { continue; }
        let relative = relative.join(entry.file_name());
        let top = relative.components().next().and_then(|part| part.as_os_str().to_str());
        if relative.components().count() == 1 && top == Some(RUNTIME_DIR)
            && kind.is_dir() && fs::read(from.join("owner")).is_ok_and(|bytes| bytes == RUNTIME_MARKER)
        {
            continue;
        }
        let apple_volume = managed && cfg!(target_os = "macos");
        // These are regenerated volume indexes, not project history. Fresh APFS volumes
        // already contain them. Other user data, including readable Trash/revision data,
        // is retained; only known OS auxiliary directories may merge with fresh OS dirs.
        if apple_volume && relative.components().count() == 1 && matches!(top, Some(".fseventsd" | ".Spotlight-V100")) { continue; }
        let merge_os_directory = apple_volume && matches!(top, Some(".Trashes" | ".TemporaryItems" | ".DocumentRevisions-V100"));
        // A copy taken in is only files.
        let kept = top == Some(TAKEN_IN);
        if !kept && (entry.file_name() == KEYBAG_FILE || (entry.file_name() == "project.db" && relative.parent().is_some_and(|parent| !parent.as_os_str().is_empty()))) {
            return Err(Error::new(Kind::Conflict, "vault_nested_project", "storage conversion refuses a nested project's storage"));
        }
        if cut_short(&relative) || managed && made_again(&relative) { continue; }
        if kind.is_symlink() {
            // Legacy media links with no bytes already represent missing media. Keep
            // that project record missing; following a live external link is never implied.
            if relative.strip_prefix(super::folder::FILES).is_ok_and(|tail| !tail.as_os_str().is_empty())
                && fs::metadata(&from).is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound) {
                progress.skip(&relative);
                continue;
            }
            return Err(Error::new(Kind::Usage, "vault_symlink", format!("storage conversion cannot copy symbolic link {}; import its contents into the project first", relative.display())));
        }
        if !kind.is_dir() && !kind.is_file() { return Err(Error::new(Kind::Usage, "vault_file_type", format!("storage conversion accepts ordinary files and directories only: {}", relative.display()))); }
        if !kept && kind.is_file() && (entry.file_name() == "project.db-wal" || entry.file_name() == "project.db-shm") { continue; }
        let Some(target) = target else {
            if kind.is_dir() { walk_tree(&from, None, &relative, managed, frozen, progress)?; }
            else { progress.plan_file(relative, entry.metadata().map_err(io)?.len()); }
            continue;
        };
        let to = target.join(entry.file_name());
        if kind.is_dir() {
            match fs::create_dir(&to) {
                Ok(()) => {},
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && merge_os_directory
                    && fs::symlink_metadata(&to).is_ok_and(|meta| meta.is_dir() && !meta.file_type().is_symlink()) => {},
                Err(e) => return Err(error("vault_copy", format!("create directory {}: {e}", relative.display()))),
            }
            walk_tree(&from, Some(&to), &relative, managed, frozen, progress)?;
            // Not before it's filled: it may be read-only.
            if !merge_os_directory { fs::set_permissions(&to, entry.metadata().map_err(io)?.permissions()).map_err(io)?; }
        }
        else if kind.is_file() {
            if !kept && entry.file_name() == "project.db" {
                if frozen {
                    if fs::metadata(from.with_file_name("project.db-wal")).is_ok_and(|meta| meta.len() > 0) { return Err(error("vault_database", "read-only project snapshot was not fully checkpointed")); }
                    // SQLite changes the copy next, so its line in the snapshot is made of the copy: of what the disk has taken.
                    copy_file(&from, &to, progress)?.sync_all().map_err(io)?;
                    if hash(&from)? != hash(&to)? { return Err(error("vault_database", "frozen project database copy did not verify")); }
                } else {
                    let conn = rusqlite::Connection::open_with_flags(&from, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(|e| error("vault_database", format!("open source snapshot: {e}")))?;
                    conn.backup(rusqlite::MAIN_DB, &to, rusqlite::backup::NO_PROGRESS).map_err(|e| {
                        let (os, code) = (std::io::Error::last_os_error(), e.sqlite_error().map_or(0, |e| e.extended_code));
                        error("vault_database", format!("copy {}: {e} (SQLite {code}, last system error: {os})", relative.display()))
                    })?;
                    progress.copied(fs::metadata(&to).map_err(io)?.len());
                }
                // Leave a self-contained database, not a WAL header that needs a writable SHM
                // beside it. Immutable verification is safe only after this explicit checkpoint.
                {
                    let copied = rusqlite::Connection::open_with_flags(&to, rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE).map_err(|e| error("vault_database", format!("open replacement checkpoint: {e}")))?;
                    let busy: i64 = copied.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0)).map_err(|e| error("vault_database", format!("checkpoint replacement: {e}")))?;
                    let mode: String = copied.query_row("PRAGMA journal_mode=DELETE", [], |row| row.get(0)).map_err(|e| error("vault_database", format!("finalize replacement journal: {e}")))?;
                    if busy != 0 || mode != "delete" { return Err(error("vault_database", "replacement database is still in use")); }
                }
                if fs::metadata(to.with_file_name("project.db-wal")).is_ok_and(|meta| meta.len() > 0) { return Err(error("vault_database", "replacement database still has uncheckpointed data")); }
                let mut uri = url::Url::from_file_path(&to).map_err(|_| error("vault_database", "database snapshot path is not an absolute file path"))?;
                uri.query_pairs_mut().append_pair("immutable", "1");
                let copied = rusqlite::Connection::open_with_flags(uri.as_str(), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_URI).map_err(|e| error("vault_database", format!("open copied snapshot for verification: {e}")))?;
                let okay: String = copied.query_row("PRAGMA quick_check", [], |row| row.get(0)).map_err(|e| error("vault_database", e))?;
                if okay != "ok" { return Err(error("vault_database", "the copied project database did not verify")); }
                progress.read.push((relative, hash(&to)?));
            } else {
                copy_file(&from, &to, progress)?;
                let read = hash(&from)?;
                if read != hash(&to)? { return Err(error("vault_copy_mismatch", "a copied project file changed or did not verify")); }
                progress.read.push((relative, read));
            }
            progress.file_done();
        } else { return Err(Error::new(Kind::Usage, "vault_file_type", "storage conversion accepts ordinary files and directories only")); }
    }
    Ok(())
}

/// The file at `path`, to read. An empty one isn't opened: in an encrypted folder, one that a power loss emptied can't be (cl-1527).
fn readable(path: &FsPath) -> Result<Box<dyn std::io::Read>, Error> {
    if fs::metadata(path).map_err(io)?.len() == 0 { return Ok(Box::new(std::io::empty())); }
    Ok(Box::new(fs::File::open(path).map_err(io)?))
}

fn copy_file(from: &FsPath, to: &FsPath, progress: &mut Progress) -> Result<fs::File, Error> {
    use std::io::Write as _;
    let mut source = readable(from)?;
    let mut destination = fs::File::create(to).map_err(io)?;
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let count = source.read(&mut buffer).map_err(io)?;
        if count == 0 { break; }
        destination.write_all(&buffer[..count]).map_err(io)?;
        progress.copied(count as u64);
    }
    fs::set_permissions(to, fs::metadata(from).map_err(io)?.permissions()).map_err(io)?;
    Ok(destination)
}

fn hash(path: &FsPath) -> Result<[u8;32], Error> {
    let mut file = readable(path)?;
    let mut sha = Sha256::new();
    let mut bytes = [0u8; 64 * 1024];
    loop { let n = file.read(&mut bytes).map_err(io)?; if n == 0 { break; } sha.update(&bytes[..n]); }
    Ok(sha.finalize().into())
}

fn fresh() -> String { let mut bytes = [0u8;16]; getrandom::fill(&mut bytes).expect("OS randomness"); hex::encode(bytes) }

pub(crate) const PAYLOAD_PREFIX: &[u8] = b"cozy:vault:journal:2:";
const JOURNAL_DIR: &str = ".vault-journal";
const MAX_JOURNAL_BYTES: u64 = 32 << 20;
/// The marker a 0.26 RC left beside an encrypted project while Calcifer's store still had to be compacted for it (cl-1003: none is now).
const JOURNAL_CLEANUP_FILE: &str = "project.vault.journal-pending";
static KEY_ROOTS: LazyLock<Mutex<BTreeMap<String, PathBuf>>> = LazyLock::new(Mutex::default);
static INDEXED: LazyLock<Mutex<BTreeMap<String, PathBuf>>> = LazyLock::new(Mutex::default);
static TRUSTED_KEYS: LazyLock<Mutex<BTreeMap<PathBuf, Keybag>>> = LazyLock::new(Mutex::default);

#[derive(serde::Serialize, serde::Deserialize)]
struct ProtectedPayload {
    project_id: String,
    root: PathBuf,
    context: String,
    object: String,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct PrivateRecord { project_id: String, context: String, data: String }

pub(crate) fn is_payload(value: &[u8]) -> bool { value.starts_with(PAYLOAD_PREFIX) }

fn payload(value: &[u8]) -> Result<Option<ProtectedPayload>, Error> {
    let Some(encoded) = value.strip_prefix(PAYLOAD_PREFIX) else { return Ok(None) };
    let record: ProtectedPayload = serde_json::from_slice(encoded).map_err(|_| error("vault_journal", "invalid private journal pointer"))?;
    if record.object.len() != 32 || !record.object.bytes().all(|byte| byte.is_ascii_hexdigit()) { return Err(error("vault_journal", "invalid private journal object")); }
    Ok(Some(record))
}

fn current_root(record: &ProtectedPayload) -> PathBuf { known_root(&record.project_id).unwrap_or_else(|| record.root.clone()) }

/// Global SQL stores only public pointer metadata. Private bytes live under the SAME project filesystem cipher.
pub(crate) fn seal_payload(path: &FsPath, context: &str, value: &[u8]) -> Result<Vec<u8>, Error> {
    use base64::Engine as _;
    let path = logical(path);
    let Some(root) = path.ancestors().find(|root| encrypted(root)) else { return Ok(value.to_vec()) };
    let view = work_view(root)?;
    let keybag = TRUSTED_KEYS.lock().expect("trusted vault recipients").get(root).cloned().ok_or_else(|| locked(root))?;
    let project_id = keybag.info().project_id;
    let dir = view.join(JOURNAL_DIR);
    match fs::symlink_metadata(&dir) {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {},
        Ok(_) => return Err(error("vault_journal", "the private journal is not a project-owned directory")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => fs::create_dir(&dir).map_err(io)?,
        Err(e) => return Err(io(e)),
    }
    if !platform::durable::canonical(&dir).map_err(provider)?.starts_with(platform::durable::canonical(&view).map_err(provider)?) { return Err(error("vault_journal", "private journal escapes its mounted project")); }
    let object = fresh();
    let private = PrivateRecord { project_id: project_id.clone(), context: context.into(), data: base64::engine::general_purpose::STANDARD.encode(value) };
    let bytes = serde_json::to_vec(&private).map_err(|e| error("vault_journal", e))?;
    if bytes.len() as u64 > MAX_JOURNAL_BYTES { return Err(error("vault_journal", "private journal record is too large")); }
    // A fresh immutable revision is durable BEFORE the SQL pointer transaction commits.
    platform::durable::replace(&dir.join(&object), &bytes, 0o600).map_err(provider)?;
    let reference = ProtectedPayload { project_id, root: root.to_owned(), context: context.into(), object };
    let mut out = PAYLOAD_PREFIX.to_vec();
    out.extend(serde_json::to_vec(&reference).map_err(|e| error("vault_journal", e))?);
    Ok(out)
}

pub(crate) fn payload_root(value: &[u8]) -> Result<Option<PathBuf>, Error> { Ok(payload(value)?.map(|record| current_root(&record))) }



pub(crate) fn payload_path(value: &[u8], decoded: &FsPath) -> Result<PathBuf, Error> {
    let Some(reference) = payload(value)? else { return Ok(decoded.to_owned()) };
    Ok(match decoded.strip_prefix(&reference.root) { Ok(relative) => current_root(&reference).join(relative), Err(_) => decoded.to_owned() })
}


pub(crate) fn open_payload(context: &str, value: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    use base64::Engine as _;
    let Some(reference) = payload(value)? else { return Ok(Some(value.to_vec())) };
    if reference.context != context { return Err(error("vault_journal", "private journal context mismatch")); }
    let known = known_root(&reference.project_id);
    let root = known.as_ref().unwrap_or(&reference.root);
    let view = if let Some(session) = held(root) {
        let mut session = entered(&session);
        if session.keybag.project_id() != reference.project_id { return Err(error("vault_journal", "private journal project mismatch")); }
        session.mount.reconcile().map_err(provider)?;
        if !session.mount.is_mounted().map_err(provider)? { return Err(locked(root)); }
        session.mount.view().to_owned()
    } else {
        if encrypted(root) || known.is_none() { return Ok(None); }
        crate::private_io::retained_view(root, &reference.project_id)?
    };
    let at = view.join(JOURNAL_DIR).join(&reference.object);
    if fs::symlink_metadata(&at).map_err(io)?.file_type().is_symlink() { return Err(error("vault_journal", "private journal objects cannot be symlinks")); }
    if !platform::durable::canonical(&at).map_err(provider)?.starts_with(platform::durable::canonical(&view).map_err(provider)?) { return Err(error("vault_journal", "private journal object escapes its mounted project")); }
    let mut bytes = Vec::new();
    fs::File::open(&at).map_err(io)?.take(MAX_JOURNAL_BYTES + 1).read_to_end(&mut bytes).map_err(io)?;
    if bytes.len() as u64 > MAX_JOURNAL_BYTES { return Err(error("vault_journal", "private journal record is too large")); }
    let private: PrivateRecord = serde_json::from_slice(&bytes).map_err(|_| error("vault_journal", "invalid private journal record"))?;
    if private.project_id != reference.project_id || private.context != context { return Err(error("vault_journal", "private journal ownership mismatch")); }
    let plain = base64::engine::general_purpose::STANDARD.decode(private.data).map_err(|_| error("vault_journal", "invalid private journal value"))?;
    Ok(Some(plain))
}


/// Private responses never enter browser caches; an existing stream stops yielding new chunks once lock begins.
/// Plain-project content-addressed media (`/files/{file}` and `/thumbs/{sha256}`) sets `crate::files::IMMUTABLE`
/// and passes through to `api::no_store` (Owner decision 2026-12-17, cl-1399 WL-3).
pub(super) async fn privacy(
    State(api): State<Arc<Api>>,
    Path(params): Path<std::collections::HashMap<String, String>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let Some(id) = params.get("id") else { return private(next.run(request).await) };
    let root = match location(&api, id) {
        Ok(root) => root,
        Err(error) => return private(Refusal(error).into_response()),
    };
    let (token, was_encrypted) = {
        // Handler-owned filesystem/database operations take their own bounded
        // admission. A worker/network wait must never hold the transition gate.
        let _access = match admit_root(&root).await {
            Ok(read) => read,
            Err(error) => return private(Refusal(error).into_response()),
        };
        let token = readable_token(&root);
        let was_encrypted = token.is_some() || encrypted(&root);
        (token, was_encrypted)
    };
    if request.method() != axum::http::Method::GET && request.method() != axum::http::Method::HEAD {
        if let Some(session) = held(&root) {
            let mut session = entered(&session);
            if !session.closing && !expired(&session) && session.timer.activity() {
                session.active_ms = super::now_ms();
                sync_supervisor(&root, &mut session, false);
                // The method alone: a request's path names its project, which a locked project leaves nowhere (cl-1031).
                say(&root, "activity", || format!("its idle clock restarts on a {} request", request.method()));
            }
        }
    }
    let response = next.run(request).await;
    let is_encrypted = was_encrypted || encrypted(&root);
    protect_reply(response, token, is_encrypted)
}

/// Project-scoped APIs outside the project router use the same response boundary.
pub(crate) async fn project_reply<T: IntoResponse>(
    api: &Api,
    named: Option<&str>,
    answer: impl std::future::Future<Output = Result<T, Refusal>>,
) -> Result<Response, Refusal> {
    let Some(named) = named else { return answer.await.map(IntoResponse::into_response).map(private) };
    let root = location(api, named).map_err(Refusal)?;
    let (token, was_encrypted) = {
        let _access = admit_root(&root).await.map_err(Refusal)?;
        let token = readable_token(&root);
        let was_encrypted = token.is_some() || encrypted(&root);
        (token, was_encrypted)
    };
    let response = answer.await.into_response();
    let is_encrypted = was_encrypted || encrypted(&root);
    Ok(protect_reply(response, token, is_encrypted))
}

fn protect_reply(response: Response, token: Option<Arc<AtomicBool>>, is_encrypted: bool) -> Response {
    if !is_encrypted
        && token.is_none()
        && response
            .headers()
            .get(header::CACHE_CONTROL)
            .is_some_and(|value| value.as_bytes() == crate::files::IMMUTABLE.as_bytes())
    {
        return response;
    }
    let response = private(response);
    let Some(token) = token else { return response };
    let (parts, body) = response.into_parts();
    Response::from_parts(parts, revocable(body, token))
}

/// Told each time a view's readable token is revoked.
static REVOKED: LazyLock<tokio::sync::watch::Sender<u64>> = LazyLock::new(|| tokio::sync::watch::channel(0).0);

/// Subscribes to vault lock/revocation notifications so idle SSE streams wake immediately when a vault locks.
pub(crate) fn subscribe_revoked() -> tokio::sync::watch::Receiver<u64> {
    REVOKED.subscribe()
}

fn revoke(token: &AtomicBool) {
    token.store(false, Ordering::Release);
    REVOKED.send_modify(|told| *told = told.wrapping_add(1));
}

/// A private body that ends once its view's lease is revoked, even while its client reads nothing: what it reads from
/// (an open file in the view) is dropped at once, so the view can unmount.
pub(crate) fn revocable(body: axum::body::Body, token: Arc<AtomicBool>) -> axum::body::Body {
    use futures_util::StreamExt as _;
    struct Source { body: Mutex<Option<axum::body::BodyDataStream>>, reader: futures_util::task::AtomicWaker }
    let source = Arc::new(Source { body: Mutex::new(Some(body.into_data_stream())), reader: Default::default() });
    let (reading, ended) = tokio::sync::oneshot::channel::<()>();
    let (held, open, mut told) = (Arc::downgrade(&source), token.clone(), REVOKED.subscribe());
    tokio::spawn(async move {
        let revoked = async { while open.load(Ordering::Acquire) { if told.changed().await.is_err() { std::future::pending::<()>().await; } } };
        tokio::select! {
            _ = ended => {}
            () = revoked => if let Some(source) = held.upgrade() {
                source.body.lock().expect("private body").take();
                // Its reader waits on the dropped source: told now, it reads the end.
                source.reader.wake();
            },
        }
    });
    axum::body::Body::from_stream(futures_util::stream::poll_fn(move |cx| {
        let _reading = &reading;
        source.reader.register(cx.waker());
        let mut body = source.body.lock().expect("private body");
        if !token.load(Ordering::Acquire) { body.take(); }
        match body.as_mut() { Some(body) => body.poll_next_unpin(cx), None => std::task::Poll::Ready(None) }
    }))
}

#[cfg(test)]
mod operation_lock_tests {
    use super::*;

    #[test]
    fn operations_map_prunes_dead_weak_entries_and_serializes_same_path() {
        let prefix = format!("vault-op-weak-test-{}", std::process::id());
        let paths: Vec<PathBuf> = (0..64)
            .map(|i| PathBuf::from(format!("/tmp/{prefix}-{i}")))
            .collect();

        for path in &paths {
            let guard = operating_now(path).expect("first lock succeeds");
            assert!(operating_now(path).is_none(), "second concurrent try_lock must fail");
            drop(guard);
        }

        let remaining = OPERATIONS
            .lock()
            .unwrap()
            .keys()
            .filter(|k| k.to_string_lossy().contains(&prefix))
            .count();
        assert_eq!(remaining, 0, "dropped operations must not leak entries in OPERATIONS");
    }
}
