//! Per-scope encrypted-at-rest worker vaults (`project:<opaque_id>` and `scratch:<opaque_id>`).
//!
//! Uniform client-key-only RAM-only model:
//! - The engine boots with zero keys in RAM; every scope on disk starts locked.
//! - Each scope lives in an isolated `0o700` directory under `<engine_root>/vault-scopes/<sha256(scope)>`:
//!   - `keybag.json` (`0o600`): `WorkerKeybag` v2 (`{ version: 2, scope_id, key_check_mac }`) —
//!     ZERO key bytes and ZERO wrapped slots ever touch worker disk.
//!   - `journal.sealed` (`0o600`): the serialized in-memory SQLite journal, `CZVB1`-encrypted behind 16
//!     random bytes: each writing of the journal is sealed under a name of its own. Zero plaintext
//!     `.sqlite3`, `-wal`, or `-shm` files ever touch disk.
//!   - `sealed/` (`0o700`): `CZVB1`-encrypted objects with HMAC-SHA256 filenames (`hmac_blob_name`).
//!   - `results/` (`0o700`): `CZVB1`-encrypted run result files with HMAC-SHA256 filenames.
//!   - `partials/` (`0o700`): `CZVB1`-encrypted ranged upload segments with random directory names.
//!
//! Locking a scope flushes `journal.sealed`, drops the in-memory SQLite `Connection`, clears
//! `authorized_actors`, and drops `UnlockedScope` (zeroizing `K_scope` in RAM). On engine restart,
//! every scope with an existing `keybag.json` starts locked until unlocked via
//! `POST /v1/vault-scopes/{scope}/unlock` by an authorized client supplying `K_scope_worker_W`.
//!
//! A machine locks a project once the last computer following it there has disconnected and none of its runs is going (`unused`).
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    fmt,
    fs::{self, File, OpenOptions},
    future::Future,
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex, OnceLock, RwLock, Weak,
    },
    time::Duration,
};

use api::machine::{VaultScopeResponse, VaultScopeStatus};
use aws_lc_rs::hkdf;
use project_vault::{
    blob::{
        BLOB_CHUNK_BYTES, BLOB_MAGIC, BlobAadContext, BlobKey, ChunkedEncryptingWriter,
        DecryptingFileReader, MIN_SEALED_BYTES, open_stream, seal_stream,
    },
    wrap::{WorkerKeybag, hmac_blob_name},
};
use sha2::{Digest as _, Sha256};
use tensorfs::{format::ObjectRef, sha256};
use zeroize::Zeroizing;

use crate::{ephemeral::Part, journal::Journal};

const SUBKEY_SALT: &[u8] = b"cozy-worker-vault-subkey/1\0";
const JOURNAL_AAD_DOMAIN: &[u8] = b"cozy-engine-journal/1\0";
const OBJECT_AAD_DOMAIN: &[u8] = b"cozy-engine-obj/1\0";
const RESULT_AAD_DOMAIN: &[u8] = b"cozy-engine-res/1\0";
const PARTIAL_AAD_DOMAIN: &[u8] = b"cozy-engine-part/1\0";
const PACKAGE_AAD_DOMAIN: &[u8] = b"cozy-engine-pkg/1\0";

const SUB_JOURNAL: &str = "journal";
const SUB_OBJECTS: &str = "objects";
const SUB_RESULTS: &str = "results";
const SUB_PARTIALS: &str = "partials";
const SUB_PACKAGES: &str = "packages";

const KEYBAG_FILE: &str = "keybag.json";
const JOURNAL_FILE: &str = "journal.sealed";
/// Coalescing window for routine non-terminal sealed journal writes (progress/logs/products)
/// before the background flusher seals and fsyncs `journal.sealed`.
const JOURNAL_COALESCE_INTERVAL: Duration = Duration::from_secs(2);
/// What stands in front of a journal file, and is part of the name it's sealed under.
const JOURNAL_NAME_BYTES: usize = 16;

/// Global registry of the active standalone engine's sealed vault manager so `supervise::leave`
/// flushes and zeroizes RAM keys without wiping persistent ciphertext on normal restart.
static ACTIVE_VAULT: Mutex<Option<Arc<SealedVaultManager>>> = Mutex::new(None);

tokio::task_local! {
    static TASK_VAULT_SCOPE: String;
    /// What the request being served uses.
    static USES: RefCell<Option<ScopeUse>>;
}

/// `fut`, and the scope its request uses (`hold`).
pub(crate) async fn using<F: Future>(fut: F) -> (F::Output, Option<ScopeUse>) {
    USES.scope(RefCell::new(None), async {
        let out = fut.await;
        (out, USES.with(RefCell::take))
    })
    .await
}

/// `used` lasts as long as the answer to the request being served.
pub(crate) fn hold(used: ScopeUse) {
    let _ = USES.try_with(|held| held.replace(Some(used)));
}

/// What the request being served uses, for a thread that may go on without it.
pub(crate) fn used() -> Option<ScopeUse> {
    USES.try_with(|held| held.borrow().as_ref().map(ScopeUse::again)).ok().flatten()
}

thread_local! {
    /// Explicit synchronous vault-scope override (`Some(None)` explicitly clears an enclosing
    /// `TASK_VAULT_SCOPE`; `None` means no thread-local override is active).
    static THREAD_VAULT_SCOPE: RefCell<Option<Option<String>>> = const { RefCell::new(None) };
}

/// Machine-wide identity of a run across unlocked sealed-vault scopes.
///
/// Each sealed-vault scope owns its own SQLite `AUTOINCREMENT` sequence starting at 1, so two
/// scopes can both produce external run ID `"1"`. External APIs keep per-scope IDs unchanged,
/// while machine-wide scheduler and supervision state keys by `(scope, id)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RunKey {
    pub(crate) scope: Option<String>,
    pub(crate) id: String,
}

impl RunKey {
    pub(crate) fn new(scope: Option<String>, id: impl Into<String>) -> Self {
        Self {
            scope,
            id: id.into(),
        }
    }

    #[cfg(test)]
    pub(crate) fn unscoped(id: impl Into<String>) -> Self {
        Self {
            scope: None,
            id: id.into(),
        }
    }
}

impl fmt::Display for RunKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.scope {
            Some(scope) => write!(f, "{scope}/{}", self.id),
            None => write!(f, "{}", self.id),
        }
    }
}

/// Machine-wide identity of a root sequence across unlocked sealed-vault scopes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RootKey {
    pub(crate) scope: Option<String>,
    pub(crate) seq: u64,
}

impl RootKey {
    pub(crate) fn new(scope: Option<String>, seq: u64) -> Self {
        Self { scope, seq }
    }

    #[cfg(test)]
    pub(crate) fn unscoped(seq: u64) -> Self {
        Self { scope: None, seq }
    }

    pub(crate) fn id_string(&self) -> String {
        self.seq.to_string()
    }
}

impl fmt::Display for RootKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.scope {
            Some(scope) => write!(f, "{scope}/{}", self.seq),
            None => write!(f, "{}", self.seq),
        }
    }
}

/// Validates a vault scope identifier (`project:<1..=96 safe ASCII>` or `scratch:<1..=96 safe ASCII>`).
pub(crate) fn validate_scope_id(scope: &str) -> Result<(), &'static str> {
    let rest = scope
        .strip_prefix("project:")
        .or_else(|| scope.strip_prefix("scratch:"))
        .ok_or("vault scope must be 'project:<opaque_id>' or 'scratch:<opaque_id>'")?;
    if rest.is_empty()
        || rest.len() > 96
        || !rest
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("invalid vault scope identifier");
    }
    Ok(())
}

/// Whether `scope` is an encrypted project's, or kept like one (`project_vault::wrap::NO_PROJECT`); `scratch:` holds what belongs to none.
pub(crate) fn is_project(scope: &str) -> bool {
    scope.starts_with("project:")
}

/// Whether the current scope is an encrypted project's, on a machine that isn't its own.
pub(crate) fn in_project() -> bool {
    current_scope().is_some_and(|scope| is_project(&scope))
}

/// Where this machine's memory can go beside RAM now.
pub(crate) fn swap() -> api::machine::Swap {
    use platform::contain::host_memory::Swap;
    match platform::contain::host_memory::swaps_to() {
        Swap::Off => api::machine::Swap::Off,
        Swap::Zram => api::machine::Swap::Zram,
        Swap::Disk => api::machine::Swap::Disk,
        Swap::Unknown => api::machine::Swap::Unknown,
    }
}

/// The same for an engine that only a test starts, whatever its computer does.
pub(crate) fn no_swap() -> api::machine::Swap {
    api::machine::Swap::Off
}

/// An empty folder in memory for the engine at `engine_root`, open to its user only. None: this machine has no memory to keep files in, or
/// not one they `stay` in.
fn memory_root(engine_root: &Path, stay: bool) -> io::Result<Option<PathBuf>> {
    let shm = Path::new("/dev/shm");
    if !matches!(platform::durable::filesystem(shm).kind, "tmpfs" | "ramfs") {
        return Ok(None);
    }
    let engine = platform::durable::canonical(engine_root)?;
    let name = sha256::hex_digest(engine.as_os_str().as_encoded_bytes());
    let root = shm.join(format!("cozy-runs-{}", &name[..32]));
    remove_memory(&root)?; // what an engine that was killed left
    if !stay {
        return Ok(None);
    }
    fs::create_dir(&root)?;
    platform::durable::make_private_dir(&root)?;
    for sub in ["runs", "executors"] {
        create_private_dir(&root.join(sub))?;
    }
    Ok(Some(root))
}

fn remove_memory(root: &Path) -> io::Result<()> {
    loop {
        match fs::remove_dir_all(root) {
            Err(error) if error.kind() == io::ErrorKind::DirectoryNotEmpty => (), // an ending executor just wrote there
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => return Ok(()),
        }
    }
}

/// Returns the explicitly selected vault scope on the current task or thread, if any.
pub(crate) fn current_scope() -> Option<String> {
    if let Some(explicit) = THREAD_VAULT_SCOPE.with(|cell| cell.borrow().clone()) {
        return explicit;
    }
    TASK_VAULT_SCOPE.try_with(|s| s.clone()).ok()
}

/// Runs an async future with `scope` bound as the active task-local vault scope.
pub(crate) async fn in_scope<F: Future>(scope: String, fut: F) -> F::Output {
    TASK_VAULT_SCOPE.scope(scope, fut).await
}

/// Runs an async future with an explicit optional vault scope (leaving `None` as unset).
pub(crate) async fn in_optional_scope<F: Future>(scope: Option<String>, fut: F) -> F::Output {
    match scope {
        Some(scope) => in_scope(scope, fut).await,
        None => fut.await,
    }
}

/// Runs synchronous closure `f` with `scope` bound as the thread-local vault scope.
pub(crate) fn within_scope<R>(scope: String, f: impl FnOnce() -> R) -> R {
    within_optional_scope(Some(scope), f)
}

/// Runs synchronous closure `f` with an explicit optional vault scope slice.
pub(crate) fn within_scope_opt<R>(scope: Option<&str>, f: impl FnOnce() -> R) -> R {
    within_optional_scope(scope.map(str::to_owned), f)
}

/// Runs synchronous closure `f` with an explicit optional scope (leaving `None` as unset).
pub(crate) fn within_optional_scope<R>(scope: Option<String>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Option<String>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            THREAD_VAULT_SCOPE.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
    let prev = THREAD_VAULT_SCOPE.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), Some(scope)));
    let _guard = Restore(prev);
    f()
}

/// Structured I/O error payload indicating that a requested vault scope is currently locked.
#[derive(Clone, Debug)]
pub(crate) struct VaultLockedError {
    pub scope: String,
}

impl fmt::Display for VaultLockedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "encrypted worker vault scope {} is locked", self.scope)
    }
}

impl std::error::Error for VaultLockedError {}

pub(crate) fn locked_io_error(scope: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        VaultLockedError {
            scope: scope.to_owned(),
        },
    )
}

pub(crate) fn missing_scope_io_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "this worker has an encrypted vault enabled; supply Cozy-Project-Scope",
    )
}

pub(crate) fn downcast_locked(err: &io::Error) -> Option<&VaultLockedError> {
    err.get_ref()
        .and_then(|inner| inner.downcast_ref::<VaultLockedError>())
}

#[derive(Debug)]
pub(crate) enum UnlockError {
    InvalidScope(&'static str),
    InvalidKey,
    Io(io::Error),
}

#[derive(Debug)]
pub(crate) enum LockError {
    InvalidScope(&'static str),
    NotFound,
    Io(io::Error),
}

fn scope_dir_hash(scope_id: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"cozy-worker-scope-dir/1\0");
    h.update(scope_id.as_bytes());
    let digest: [u8; 32] = h.finalize().into();
    tensorfs::sha256::hex(&digest)
}

fn derive_subkey(master: &[u8; 32], scope_id: &str, subscope: &str) -> io::Result<BlobKey> {
    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, SUBKEY_SALT).extract(master);
    let info = [b"scope:".as_slice(), scope_id.as_bytes(), b"\0sub:", subscope.as_bytes()];
    let okm = prk
        .expand(&info, hkdf::HKDF_SHA256)
        .map_err(|_| io::Error::other("HKDF subkey derivation failed"))?;
    let mut out = Zeroizing::new([0u8; 32]);
    okm.fill(&mut *out)
        .map_err(|_| io::Error::other("HKDF subkey expansion failed"))?;
    Ok(BlobKey::from_bytes(*out))
}

/// The name a writing of the journal is sealed under.
fn journal_name(own: &[u8; JOURNAL_NAME_BYTES]) -> String {
    format!("{SUB_JOURNAL}:{}", tensorfs::sha256::hex(own))
}

fn vault_io_error(err: project_vault::Error) -> io::Error {
    match err {
        project_vault::Error::Io(io_err) => io_err,
        other => io::Error::new(io::ErrorKind::InvalidData, other.to_string()),
    }
}

fn create_private_dir(path: &Path) -> io::Result<()> {
    fs::create_dir_all(path)?;
    platform::durable::set_mode(path, 0o700)?;
    Ok(())
}

fn create_private_file(path: &Path) -> io::Result<File> {
    platform::durable::Mode::mode(OpenOptions::new().write(true).create_new(true), 0o600).open(path)
}

struct FlushWakeState {
    dirty: bool,
    shutdown: bool,
}

struct FlushWake {
    pending: AtomicBool,
    state: Mutex<FlushWakeState>,
    cvar: Condvar,
}

impl FlushWake {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            pending: AtomicBool::new(false),
            state: Mutex::new(FlushWakeState {
                dirty: false,
                shutdown: false,
            }),
            cvar: Condvar::new(),
        })
    }

    fn notify_dirty(&self) {
        if !self.pending.swap(true, Ordering::AcqRel) {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.dirty = true;
            self.cvar.notify_one();
        }
    }

    fn shutdown(&self) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.shutdown = true;
        self.cvar.notify_all();
    }
}

struct JournalState {
    journal: Journal,
    dirty: bool,
    closed: bool,
    flush_gen: u64,
    flushed_gen: u64,
}

/// Active unlocked state of a single vault scope.
///
/// Dropping `UnlockedScope` immediately drops the in-memory SQLite `Journal` AND zeroizes `key`
/// (`BlobKey` wraps `Zeroizing<[u8; 32]>`).
pub(crate) struct UnlockedScope {
    pub scope_id: String,
    pub dir: PathBuf,
    pub sealed_dir: PathBuf,
    pub results_dir: PathBuf,
    pub partials_dir: PathBuf,
    key: BlobKey,
    closing: AtomicBool,
    /// Serializes disk writes of `journal.sealed` without holding `journal` across encryption/fsync.
    flush_lock: Mutex<()>,
    /// Held while something is written to `packages/`, or cleared from it.
    packages_lock: Mutex<()>,
    journal: Mutex<JournalState>,
    /// `journal`'s id, which no other has.
    workspace: String,
    /// `journal`'s own.
    pub(crate) records: Arc<crate::run_table::Records>,
    flush_wake: Option<Arc<FlushWake>>,
}

impl UnlockedScope {
    fn open_or_create(
        dir: PathBuf,
        scope_id: String,
        key: BlobKey,
        flush_wake: Option<Arc<FlushWake>>,
    ) -> io::Result<Arc<Self>> {
        let sealed_dir = dir.join("sealed");
        let results_dir = dir.join("results");
        let partials_dir = dir.join("partials");
        for sub in [&dir, &sealed_dir, &results_dir, &partials_dir] {
            create_private_dir(sub)?;
        }
        let journal_path = dir.join(JOURNAL_FILE);
        // One that can't be read is an error: only where there's none is a new one written.
        let existed = journal_path.try_exists()?;
        let mut journal = if existed {
            let jkey = derive_subkey(key.as_bytes(), &scope_id, SUB_JOURNAL)?;
            let mut file = File::open(&journal_path)?;
            let mut own = [0u8; JOURNAL_NAME_BYTES];
            file.read_exact(&mut own)?;
            let mut plaintext = Zeroizing::new(Vec::new());
            open_stream(
                &jkey,
                BlobAadContext {
                    domain: JOURNAL_AAD_DOMAIN,
                    scope: &scope_id,
                    generation: 1,
                    blob_id: &journal_name(&own),
                },
                file,
                &mut *plaintext,
            )
            .map_err(vault_io_error)?;
            Journal::open_from_serialized(&plaintext)?
        } else {
            Journal::open_sealed_memory()?
        };
        journal.forget_lists(|_| true)?;
        journal.interrupt_preparations(None, |_| false)?;
        let scope = Arc::new(Self {
            scope_id,
            dir,
            sealed_dir,
            results_dir,
            partials_dir,
            key,
            closing: AtomicBool::new(false),
            flush_lock: Mutex::new(()),
            packages_lock: Mutex::new(()),
            records: journal.records(),
            workspace: journal.workspace_id().to_owned(),
            journal: Mutex::new(JournalState {
                journal,
                dirty: !existed,
                closed: false,
                flush_gen: u64::from(!existed),
                flushed_gen: 0,
            }),
            flush_wake,
        });
        if !existed {
            scope.flush_at_least(1)?;
        }
        Ok(scope)
    }

    pub(crate) fn is_closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    fn ensure_open(&self) -> io::Result<()> {
        if self.is_closing() {
            return Err(locked_io_error(&self.scope_id));
        }
        Ok(())
    }

    /// Read-only journal query on this unlocked scope; fails closed with `VaultLockedError` once
    /// locking has begun.
    pub(crate) fn read_journal<T>(&self, f: impl FnOnce(&Journal) -> io::Result<T>) -> io::Result<T> {
        let state = self.journal.lock().unwrap();
        if state.closed {
            return Err(locked_io_error(&self.scope_id));
        }
        f(&state.journal)
    }

    /// Mutates the in-memory SQLite journal, marked dirty if that wrote anything (a step that failed too), returning
    /// `(result, flush_gen)` without performing disk I/O while holding the journal lock.
    pub(crate) fn with_journal_unflushed<T>(
        &self,
        f: impl FnOnce(&mut Journal) -> io::Result<T>,
    ) -> io::Result<(T, u64)> {
        let mut state = self.journal.lock().unwrap();
        if state.closed {
            return Err(locked_io_error(&self.scope_id));
        }
        let before = state.journal.changes();
        let out = f(&mut state.journal);
        if state.journal.changes() != before {
            state.dirty = true;
            state.flush_gen = state.flush_gen.saturating_add(1);
        }
        Ok((out?, state.flush_gen))
    }

    /// Coalesced journal mutation for routine non-terminal progress/log/product writes: updates
    /// SQLite in RAM immediately and wakes the background flusher so hot paths never stall on
    /// full-DB serialization, encryption, and `sync_all`.
    pub(crate) fn with_journal_coalesced<T>(
        &self,
        f: impl FnOnce(&mut Journal) -> io::Result<T>,
    ) -> io::Result<T> {
        let (out, _) = self.with_journal_unflushed(f)?;
        if let Some(wake) = &self.flush_wake {
            wake.notify_dirty();
        }
        Ok(out)
    }

    pub(crate) fn subkey(&self, subscope: &str) -> io::Result<BlobKey> {
        derive_subkey(self.key.as_bytes(), &self.scope_id, subscope)
    }

    /// HMAC-SHA256 filename on disk for object `sha256` (zero plaintext hashes in `ls`).
    pub(crate) fn object_path(&self, sha256: &str) -> PathBuf {
        let name = hmac_blob_name(self.key.as_bytes(), &format!("obj:{sha256}"));
        self.sealed_dir.join(name)
    }

    /// The name result `(run_id, index)` is sealed under. A run's id counts within its journal alone, so the journal's own is in it.
    fn result_name(&self, run_id: &str, index: usize) -> String {
        format!("{}:{run_id}:{index}", self.workspace)
    }

    /// HMAC-SHA256 filename on disk for result artifact `(run_id, index)`.
    pub(crate) fn result_filename(&self, run_id: &str, index: usize) -> String {
        hmac_blob_name(self.key.as_bytes(), &format!("res:{}", self.result_name(run_id, index)))
    }

    pub(crate) fn result_path(&self, rel_path: &str) -> PathBuf {
        if let Some(name) = rel_path.strip_prefix("results/") {
            self.results_dir.join(name)
        } else {
            self.dir.join(rel_path)
        }
    }

    pub(crate) fn has_sealed(&self, sha256: &str) -> bool {
        self.object_path(sha256).is_file()
    }

    pub(crate) fn remove_sealed(&self, sha256: &str) {
        let _ = fs::remove_file(self.object_path(sha256));
    }

    /// Atomically seals `serialized` SQLite bytes to `<scope_dir>/journal.sealed` (`0o600`) with
    /// `sync_all()` + atomic rename. Caller must hold `self.flush_lock`.
    fn write_serialized_journal(&self, serialized: Zeroizing<Vec<u8>>) -> io::Result<()> {
        let jkey = self.subkey(SUB_JOURNAL)?;
        let tmp = self
            .dir
            .join(format!(".journal.tmp-{}", &crate::uuid::simple()[..16]));
        let write_res = (|| -> io::Result<()> {
            let mut file = create_private_file(&tmp)?;
            let mut own = [0u8; JOURNAL_NAME_BYTES];
            getrandom::fill(&mut own).map_err(io::Error::other)?;
            file.write_all(&own)?;
            seal_stream(
                &jkey,
                BlobAadContext {
                    domain: JOURNAL_AAD_DOMAIN,
                    scope: &self.scope_id,
                    generation: 1,
                    blob_id: &journal_name(&own),
                },
                Cursor::new(&*serialized),
                &mut file,
            )
            .map_err(vault_io_error)?;
            file.sync_all()?;
            Ok(())
        })();
        drop(serialized);
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        if let Err(err) = fs::rename(&tmp, self.dir.join(JOURNAL_FILE)) {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        Ok(())
    }

    /// Ensures every journal mutation up to `target_gen` is sealed and fsynced to `journal.sealed`.
    /// Snapshots SQLite briefly under `self.journal`, then performs AEAD encryption, `sync_all`,
    /// and atomic rename under `self.flush_lock` without blocking concurrent readers/writers.
    pub(crate) fn flush_at_least(&self, target_gen: u64) -> io::Result<()> {
        let _flush = self.flush_lock.lock().unwrap();
        let (serialized, snapshot_gen) = {
            let mut state = self.journal.lock().unwrap();
            if target_gen > 0 && state.flushed_gen >= target_gen {
                return Ok(());
            }
            if target_gen == 0 && !state.dirty {
                return Ok(());
            }
            if state.closed {
                return Err(locked_io_error(&self.scope_id));
            }
            let data = state.journal.serialize_db()?;
            (Zeroizing::new(data.to_vec()), state.flush_gen)
        };
        self.write_serialized_journal(serialized).map_err(|error| crate::journal::not_written(&error))?;
        let mut state = self.journal.lock().unwrap();
        if snapshot_gen > state.flushed_gen {
            state.flushed_gen = snapshot_gen;
        }
        if state.flushed_gen >= state.flush_gen {
            state.dirty = false;
        }
        Ok(())
    }

    /// Flushes `journal.sealed` if any coalesced writes are pending; no-op when clean or closing.
    pub(crate) fn flush_if_dirty(&self) -> io::Result<()> {
        let _flush = self.flush_lock.lock().unwrap();
        let (serialized, snapshot_gen) = {
            let mut state = self.journal.lock().unwrap();
            if state.closed || !state.dirty {
                return Ok(());
            }
            let data = state.journal.serialize_db()?;
            (Zeroizing::new(data.to_vec()), state.flush_gen)
        };
        self.write_serialized_journal(serialized).map_err(|error| crate::journal::not_written(&error))?;
        let mut state = self.journal.lock().unwrap();
        if snapshot_gen > state.flushed_gen {
            state.flushed_gen = snapshot_gen;
        }
        if state.flushed_gen >= state.flush_gen {
            state.dirty = false;
        }
        Ok(())
    }

    /// Coordinates scope shutdown/locking with in-flight writers: waits for any active disk flush
    /// under `flush_lock`, optionally answers false if non-terminal runs exist, marks the scope closed
    /// so in-flight holders fail with `VaultLockedError`, and flushes any dirty journal state.
    fn close_and_flush(&self, check_nonterminal: bool) -> Result<bool, LockError> {
        self.close_where(check_nonterminal, |journal| journal.has_nonterminal_runs())
    }

    /// Closes the scope unless `check_nonterminal` and something `goes` on in it. What is in line stays there, for the next opening.
    fn close_where(&self, check_nonterminal: bool, goes: impl FnOnce(&Journal) -> io::Result<bool>) -> Result<bool, LockError> {
        let _flush = self
            .flush_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let serialized = {
            let mut state = self
                .journal
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.closed {
                return Ok(true);
            }
            if check_nonterminal && goes(&state.journal).map_err(LockError::Io)? {
                return Ok(false);
            }
            self.closing.store(true, Ordering::Release);
            state.closed = true;
            let need_flush = state.dirty || !self.dir.join(JOURNAL_FILE).is_file();
            if need_flush {
                let data = state.journal.serialize_db().map_err(LockError::Io)?;
                Some((Zeroizing::new(data.to_vec()), state.flush_gen))
            } else {
                None
            }
        };
        if let Some((bytes, snapshot_gen)) = serialized {
            if let Err(err) = self.write_serialized_journal(bytes) {
                if check_nonterminal {
                    let mut state = self
                        .journal
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    state.closed = false;
                    self.closing.store(false, Ordering::Release);
                }
                return Err(LockError::Io(err));
            }
            let mut state = self
                .journal
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if snapshot_gen > state.flushed_gen {
                state.flushed_gen = snapshot_gen;
            }
            state.dirty = false;
        }
        Ok(true)
    }

    /// Marks the scope closed immediately without flushing (used by `wipe_all` teardown).
    fn mark_closed_for_wipe(&self) {
        self.closing.store(true, Ordering::Release);
        let mut state = self
            .journal
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
    }

    /// Starts a streaming single-pass `CZVB1` write into `sealed/.tmp-*` (`0o600`).
    pub(crate) fn begin_object_seal(
        self: &Arc<Self>,
        sha256: &str,
    ) -> io::Result<PendingScopeObject> {
        self.ensure_open()?;
        let key = self.subkey(SUB_OBJECTS)?;
        let tmp_path = self
            .sealed_dir
            .join(format!(".tmp-{}", &crate::uuid::simple()[..16]));
        let file = create_private_file(&tmp_path)?;
        let writer = ChunkedEncryptingWriter::new(
            &key,
            BlobAadContext {
                domain: OBJECT_AAD_DOMAIN,
                scope: &self.scope_id,
                generation: 1,
                blob_id: sha256,
            },
            file,
        )
        .map_err(vault_io_error)?;
        Ok(PendingScopeObject {
            scope: Arc::clone(self),
            sha256: sha256.to_owned(),
            tmp_path,
            writer: Some(writer),
        })
    }

    /// Starts a streaming write of an opaque client-sealed `CZVB1` blob (`Cozy-Sealed: czvb1`)
    /// into `sealed/.tmp-cs-*` (`0o600`), renamed to its HMAC'd filename on finish.
    pub(crate) fn begin_client_sealed(
        self: &Arc<Self>,
        sha256: &str,
        expected_len: u64,
    ) -> io::Result<PendingScopeClientSealed> {
        self.ensure_open()?;
        let tmp_path = self
            .sealed_dir
            .join(format!(".tmp-cs-{}", &crate::uuid::simple()[..16]));
        let file = create_private_file(&tmp_path)?;
        Ok(PendingScopeClientSealed {
            scope: Arc::clone(self),
            sha256: sha256.to_owned(),
            expected_len,
            tmp_path,
            file: Some(file),
            hasher: Sha256::new(),
            written: 0,
            magic_buf: Vec::with_capacity(BLOB_MAGIC.len()),
        })
    }

    pub(crate) fn seal_object_stream(
        self: &Arc<Self>,
        mut src: impl Read,
        expect: Option<&ObjectRef>,
    ) -> io::Result<ObjectRef> {
        if let Some(expected) = expect {
            let mut pending = self.begin_object_seal(&expected.sha256)?;
            let mut buf = Zeroizing::new(vec![0u8; BLOB_CHUNK_BYTES]);
            loop {
                let n = src.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                pending.write_plaintext(&buf[..n])?;
            }
            return pending.finish(Some(expected));
        }
        let mut plaintext = Zeroizing::new(Vec::new());
        src.read_to_end(&mut plaintext)?;
        let actual = ObjectRef {
            sha256: sha256::hex(&sha256::digest(&plaintext)),
            length: plaintext.len() as u64,
        };
        self.seal_object(&actual, &plaintext)?;
        Ok(actual)
    }

    pub(crate) fn seal_object(self: &Arc<Self>, object: &ObjectRef, plaintext: &[u8]) -> io::Result<()> {
        if plaintext.len() as u64 != object.length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "sealed object length mismatch",
            ));
        }
        let mut pending = self.begin_object_seal(&object.sha256)?;
        pending.write_plaintext(plaintext)?;
        pending.finish(Some(object))?;
        Ok(())
    }

    pub(crate) fn open_object_part(&self, object: &ObjectRef) -> io::Result<Part> {
        let key = self.subkey(SUB_OBJECTS)?;
        let path = self.object_path(&object.sha256);
        let reader = DecryptingFileReader::open_path(
            &path,
            &key,
            BlobAadContext {
                domain: OBJECT_AAD_DOMAIN,
                scope: &self.scope_id,
                generation: 1,
                blob_id: &object.sha256,
            },
        )
        .map_err(vault_io_error)?;
        if reader.plaintext_len() != object.length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "decrypted object length differs from expected length",
            ));
        }
        Ok(Part::Encrypted(Mutex::new(reader)))
    }

    pub(crate) fn open_client_sealed_part(&self, object: &ObjectRef) -> io::Result<Part> {
        let path = self.object_path(&object.sha256);
        let file = File::open(&path)?;
        if file.metadata()?.len() != object.length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "client-sealed object length differs from expected length",
            ));
        }
        Ok(Part::File(file))
    }

    pub(crate) fn open_object(&self, object: &ObjectRef) -> io::Result<Vec<u8>> {
        let mut part = self.open_object_part(object)?;
        let mut plaintext = Vec::with_capacity(usize::try_from(object.length).unwrap_or(0));
        part.read_to_end(&mut plaintext)?;
        if plaintext.len() as u64 != object.length
            || sha256::hex(&sha256::digest(&plaintext)) != object.sha256
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "decrypted object differs from expected digest",
            ));
        }
        Ok(plaintext)
    }

    /// Streams a run result artifact directly through `ChunkedEncryptingWriter` to
    /// `<scope_dir>/results/<hmac(run_id, index)>` (`0o400`) in one pass with 64 KiB bounded RAM.
    /// When `durable` is true (non-`zero_trace` mode), fsyncs `results_dir` after the atomic rename.
    pub(crate) fn seal_result_stream(&self, run_id: &str, index: usize, src: impl Read, durable: bool) -> io::Result<(String, u64, String)> {
        self.seal_result_stream_with_sync(run_id, index, src, durable, |d| { platform::durable::sync_dir(d)?; Ok(()) })
    }

    fn seal_result_stream_with_sync(
        &self,
        run_id: &str,
        index: usize,
        mut src: impl Read,
        durable: bool,
        sync_dir: impl FnOnce(&Path) -> io::Result<()>,
    ) -> io::Result<(String, u64, String)> {
        let key = self.subkey(SUB_RESULTS)?;
        create_private_dir(&self.results_dir)?;
        let tmp = self
            .results_dir
            .join(format!(".pending-{}", &crate::uuid::simple()[..16]));
        let file = create_private_file(&tmp)?;
        let blob_id = self.result_name(run_id, index);
        let mut enc = ChunkedEncryptingWriter::new(
            &key,
            BlobAadContext {
                domain: RESULT_AAD_DOMAIN,
                scope: &self.scope_id,
                generation: 1,
                blob_id: &blob_id,
            },
            file,
        )
        .map_err(vault_io_error)?;
        let mut buf = Zeroizing::new(vec![0u8; BLOB_CHUNK_BYTES]);
        loop {
            let n = match src.read(&mut buf) {
                Ok(n) => n,
                Err(err) => {
                    drop(enc);
                    let _ = fs::remove_file(&tmp);
                    return Err(err);
                }
            };
            if n == 0 {
                break;
            }
            if let Err(err) = enc.write_plaintext(&buf[..n]) {
                drop(enc);
                let _ = fs::remove_file(&tmp);
                return Err(vault_io_error(err));
            }
        }
        let sealed = match enc.finish() {
            Ok(sealed) => sealed,
            Err(err) => {
                let _ = fs::remove_file(&tmp);
                return Err(vault_io_error(err));
            }
        };
        sealed.writer.sync_all()?;
        platform::durable::set_file_mode(&sealed.writer, 0o400)?;
        let digest = sealed.sha256_hex();
        let plaintext_len = sealed.plaintext_len;
        drop(sealed.writer);

        let filename = self.result_filename(run_id, index);
        let final_path = self.results_dir.join(&filename);
        fs::rename(&tmp, &final_path)?;
        if durable {
            sync_dir(&self.results_dir)?;
        }
        Ok((digest, plaintext_len, format!("results/{filename}")))
    }

    /// Where the installation `identity` is kept, and its name there.
    fn package_path(&self, identity: &str) -> (PathBuf, String) {
        let name = hmac_blob_name(self.key.as_bytes(), &format!("pkg:{identity}"));
        (self.dir.join(SUB_PACKAGES).join(&name), name)
    }

    fn package_context<'a>(&'a self, name: &'a str) -> BlobAadContext<'a> {
        BlobAadContext { domain: PACKAGE_AAD_DOMAIN, scope: &self.scope_id, generation: 1, blob_id: name }
    }

    /// Keeps the installation `identity`, its `files` by name, for the next start of a machine whose installations lie in memory.
    pub(crate) fn keep_package(&self, identity: &str, files: &[(String, Vec<u8>)]) -> io::Result<()> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let (path, name) = self.package_path(identity);
        let _writing = self.packages_lock.lock().unwrap();
        // One that doesn't open is written again.
        if self.kept_package(identity).is_ok_and(|kept| kept.is_some()) {
            return Ok(());
        }
        let folder = self.dir.join(SUB_PACKAGES);
        create_private_dir(&folder)?;
        let files: Vec<(&str, String)> = files.iter().map(|(name, bytes)| (name.as_str(), STANDARD.encode(bytes))).collect();
        let plain = Zeroizing::new(serde_json::to_vec(&(identity, files))?);
        let part = folder.join(format!(".pending-{}", &crate::uuid::simple()[..16]));
        let written = (|| {
            let mut file = create_private_file(&part)?;
            seal_stream(&self.subkey(SUB_PACKAGES)?, self.package_context(&name), Cursor::new(&*plain), &mut file).map_err(vault_io_error)?;
            file.sync_all()?;
            fs::rename(&part, &path)
        })();
        if written.is_err() {
            let _ = fs::remove_file(&part);
        }
        written.and_then(|()| Ok(platform::durable::sync_dir(&folder)?))
    }

    /// The files of the installation `identity` as `keep_package` was given them. None: it isn't kept.
    pub(crate) fn kept_package(&self, identity: &str) -> io::Result<Option<Vec<(String, Vec<u8>)>>> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let (path, name) = self.package_path(identity);
        let file = match File::open(&path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            file => file?,
        };
        let mut plain = Zeroizing::new(Vec::new());
        open_stream(&self.subkey(SUB_PACKAGES)?, self.package_context(&name), file, &mut *plain).map_err(vault_io_error)?;
        let (_, files): (String, Vec<(String, String)>) = serde_json::from_slice(&plain)?;
        files.into_iter().map(|(name, bytes)| Ok((name, STANDARD.decode(bytes).map_err(io::Error::other)?))).collect::<io::Result<_>>().map(Some)
    }

    /// Deletes what's kept of installations that `named` doesn't name, and what a write that broke off left. `named` is asked after the look
    /// at what's here, so one that's installed meanwhile stays.
    pub(crate) fn keep_only_packages(&self, named: impl FnOnce() -> io::Result<std::collections::HashSet<String>>) -> io::Result<std::collections::HashSet<String>> {
        let _writing = self.packages_lock.lock().unwrap();
        let there: Vec<PathBuf> = match fs::read_dir(self.dir.join(SUB_PACKAGES)) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => vec![],
            entries => entries?.map(|entry| Ok(entry?.path())).collect::<io::Result<_>>()?,
        };
        let named = named()?;
        let kept: std::collections::HashSet<PathBuf> = named.iter().map(|identity| self.package_path(identity).0).collect();
        for path in there.iter().filter(|path| !kept.contains(*path)) {
            let _ = fs::remove_file(path);
        }
        Ok(named)
    }

    /// Opens an encrypted result artifact file as an O(1)-seekable `Part::Encrypted`.
    pub(crate) fn open_result_part(
        &self,
        file: File,
        run_id: &str,
        index: usize,
        expected_len: u64,
    ) -> io::Result<Part> {
        let key = self.subkey(SUB_RESULTS)?;
        let blob_id = self.result_name(run_id, index);
        let reader = DecryptingFileReader::open(
            file,
            &key,
            BlobAadContext {
                domain: RESULT_AAD_DOMAIN,
                scope: &self.scope_id,
                generation: 1,
                blob_id: &blob_id,
            },
        )
        .map_err(vault_io_error)?;
        if reader.plaintext_len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "durable result content changed",
            ));
        }
        Ok(Part::Encrypted(Mutex::new(reader)))
    }
}

/// Streaming single-pass encrypted object writer into an `UnlockedScope`.
pub(crate) struct PendingScopeObject {
    scope: Arc<UnlockedScope>,
    sha256: String,
    tmp_path: PathBuf,
    writer: Option<ChunkedEncryptingWriter<File>>,
}

impl PendingScopeObject {
    pub(crate) fn write_plaintext(&mut self, data: &[u8]) -> io::Result<()> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| io::Error::other("sealed object writer already finished"))?;
        writer.write_plaintext(data).map_err(vault_io_error)
    }

    pub(crate) fn finish(mut self, expect: Option<&ObjectRef>) -> io::Result<ObjectRef> {
        let writer = self
            .writer
            .take()
            .ok_or_else(|| io::Error::other("sealed object writer already finished"))?;
        let sealed = writer.finish().map_err(vault_io_error)?;
        let sha256_hex = sealed.sha256_hex();
        let plaintext_len = sealed.plaintext_len;
        sealed.writer.sync_all()?;
        drop(sealed.writer);

        let actual = ObjectRef {
            sha256: sha256_hex,
            length: plaintext_len,
        };
        if actual.sha256 != self.sha256 {
            let _ = fs::remove_file(&self.tmp_path);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "sealed object digest mismatch",
            ));
        }
        if let Some(expected) = expect {
            if *expected != actual {
                let _ = fs::remove_file(&self.tmp_path);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "sealed object digest or length mismatch",
                ));
            }
        }
        if self.scope.is_closing() {
            let _ = fs::remove_file(&self.tmp_path);
            return Err(locked_io_error(&self.scope.scope_id));
        }
        let dest = self.scope.object_path(&actual.sha256);
        if dest.is_file() {
            let _ = fs::remove_file(&self.tmp_path);
        } else {
            fs::rename(&self.tmp_path, &dest)?;
        }
        Ok(actual)
    }
}

impl Drop for PendingScopeObject {
    fn drop(&mut self) {
        if self.writer.take().is_some() {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

/// Streaming single-pass writer for opaque client-sealed `CZVB1` blobs into an `UnlockedScope`.
pub(crate) struct PendingScopeClientSealed {
    scope: Arc<UnlockedScope>,
    sha256: String,
    expected_len: u64,
    tmp_path: PathBuf,
    file: Option<File>,
    hasher: Sha256,
    written: u64,
    magic_buf: Vec<u8>,
}

impl PendingScopeClientSealed {
    pub(crate) fn write_ciphertext(&mut self, data: &[u8]) -> io::Result<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| io::Error::other("client-sealed writer already finished"))?;
        if self.written.saturating_add(data.len() as u64) > self.expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "more bytes than the object's declared length",
            ));
        }
        if self.magic_buf.len() < BLOB_MAGIC.len() {
            let need = (BLOB_MAGIC.len() - self.magic_buf.len()).min(data.len());
            self.magic_buf.extend_from_slice(&data[..need]);
            if self.magic_buf.len() == BLOB_MAGIC.len() && self.magic_buf.as_slice() != BLOB_MAGIC {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Cozy-Sealed: czvb1 payload does not start with CZVB1 magic",
                ));
            }
        }
        file.write_all(data)?;
        self.hasher.update(data);
        self.written += data.len() as u64;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> io::Result<ObjectRef> {
        let mut file = self
            .file
            .take()
            .ok_or_else(|| io::Error::other("client-sealed writer already finished"))?;
        file.flush()?;
        file.sync_all()?;
        drop(file);

        if self.written < MIN_SEALED_BYTES || self.magic_buf.as_slice() != BLOB_MAGIC {
            let _ = fs::remove_file(&self.tmp_path);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Cozy-Sealed: czvb1 payload is not a valid CZVB1 blob",
            ));
        }
        if self.written != self.expected_len {
            let _ = fs::remove_file(&self.tmp_path);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "client-sealed object length mismatch",
            ));
        }
        let digest = self.hasher.clone().finalize();
        let mut raw = [0u8; 32];
        raw.copy_from_slice(&digest);
        let actual_hex = sha256::hex(&raw);
        if actual_hex != self.sha256 {
            let _ = fs::remove_file(&self.tmp_path);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "client-sealed object digest mismatch",
            ));
        }
        if self.scope.is_closing() {
            let _ = fs::remove_file(&self.tmp_path);
            return Err(locked_io_error(&self.scope.scope_id));
        }
        let dest = self.scope.object_path(&self.sha256);
        if dest.is_file() {
            let _ = fs::remove_file(&self.tmp_path);
        } else {
            fs::rename(&self.tmp_path, &dest)?;
        }
        Ok(ObjectRef {
            sha256: self.sha256.clone(),
            length: self.written,
        })
    }
}

impl Drop for PendingScopeClientSealed {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

struct ScopeSegment {
    offset: u64,
    length: u64,
    path: PathBuf,
    blob_id: String,
}

struct ScopePartialState {
    next_seq: u64,
    ranges: Vec<(u64, u64)>,
    segments: Vec<ScopeSegment>,
}

/// Encrypted ranged partial upload inside an `UnlockedScope` (random dir name, zero plaintext/digest spill).
pub(crate) struct ScopeEncryptedPartial {
    scope: Arc<UnlockedScope>,
    object: ObjectRef,
    dir: PathBuf,
    state: Mutex<ScopePartialState>,
}

impl ScopeEncryptedPartial {
    pub(crate) fn new(scope: Arc<UnlockedScope>, object: ObjectRef) -> io::Result<Self> {
        scope.ensure_open()?;
        let dir = scope
            .partials_dir
            .join(format!(".partial-{}", &crate::uuid::simple()[..16]));
        create_private_dir(&dir)?;
        Ok(Self {
            scope,
            object,
            dir,
            state: Mutex::new(ScopePartialState {
                next_seq: 0,
                ranges: Vec::new(),
                segments: Vec::new(),
            }),
        })
    }

    pub(crate) fn length(&self) -> u64 {
        self.object.length
    }

    /// Whether what it was written into has been locked since: it takes no more.
    pub(crate) fn is_over(&self) -> bool {
        self.scope.is_closing()
    }

    pub(crate) fn held(&self) -> Vec<(u64, u64)> {
        self.state.lock().unwrap().ranges.clone()
    }

    pub(crate) fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<u64> {
        self.scope.ensure_open()?;
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;
        if end > self.object.length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "more bytes than the object's declared length",
            ));
        }
        if data.is_empty() {
            return Ok(self.held_bytes());
        }
        let key = self.scope.subkey(SUB_PARTIALS)?;
        let seq = {
            let mut st = self.state.lock().unwrap();
            let seq = st.next_seq;
            st.next_seq += 1;
            seq
        };
        let blob_id = format!("{}:{seq}", self.object.sha256);
        let seg_path = self.dir.join(format!("seg-{seq:08}.czvb1"));
        let file = create_private_file(&seg_path)?;
        let mut enc = ChunkedEncryptingWriter::new(
            &key,
            BlobAadContext {
                domain: PARTIAL_AAD_DOMAIN,
                scope: &self.scope.scope_id,
                generation: 1,
                blob_id: &blob_id,
            },
            file,
        )
        .map_err(vault_io_error)?;
        enc.write_plaintext(data).map_err(vault_io_error)?;
        enc.finish().map_err(vault_io_error)?;

        let mut st = self.state.lock().unwrap();
        st.segments.push(ScopeSegment {
            offset,
            length: data.len() as u64,
            path: seg_path,
            blob_id,
        });
        insert_range(&mut st.ranges, offset, end);
        Ok(st.ranges.iter().map(|(s, e)| e - s).sum())
    }

    fn held_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap()
            .ranges
            .iter()
            .map(|(s, e)| e - s)
            .sum()
    }

    pub(crate) fn settle(&self) -> io::Result<ObjectRef> {
        self.scope.ensure_open()?;
        let key = self.scope.subkey(SUB_PARTIALS)?;
        let mut pending = self.scope.begin_object_seal(&self.object.sha256)?;

        let mut st = self.state.lock().unwrap();
        st.segments
            .sort_by(|a, b| a.offset.cmp(&b.offset).then_with(|| b.length.cmp(&a.length)));

        let mut cursor = 0u64;
        let mut buf = Zeroizing::new(vec![0u8; BLOB_CHUNK_BYTES]);
        for seg in &st.segments {
            let seg_end = seg.offset + seg.length;
            if seg_end <= cursor {
                continue;
            }
            if seg.offset > cursor {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incomplete encrypted partial upload",
                ));
            }
            let skip = cursor - seg.offset;
            let mut reader = DecryptingFileReader::open_path(
                &seg.path,
                &key,
                BlobAadContext {
                    domain: PARTIAL_AAD_DOMAIN,
                    scope: &self.scope.scope_id,
                    generation: 1,
                    blob_id: &seg.blob_id,
                },
            )
            .map_err(vault_io_error)?;
            if skip > 0 {
                reader.seek(SeekFrom::Start(skip))?;
            }
            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                pending.write_plaintext(&buf[..n])?;
                cursor += n as u64;
            }
        }
        drop(st);
        let committed = pending.finish(Some(&self.object))?;
        let _ = fs::remove_dir_all(&self.dir);
        Ok(committed)
    }
}

impl Drop for ScopeEncryptedPartial {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn insert_range(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    ranges.push((start, end));
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges.drain(..) {
        if let Some((_, last_end)) = merged.last_mut() {
            if s <= *last_end {
                *last_end = (*last_end).max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    *ranges = merged;
}

struct ScopeEntryState {
    keybag: WorkerKeybag,
    unlocked: Option<Arc<UnlockedScope>>,
    /// Actors that have cryptographically proven possession of `K_scope` via `unlock_scope`.
    /// Enforced uniformly for EVERY scope so another device authenticated to the same worker
    /// CANNOT piggyback on an already-unlocked scope without proving `K_scope` itself (cleared
    /// immediately on `lock_scope` / restart).
    authorized_actors: HashSet<String>,
    /// Requests under way in it, to the last byte of their answers.
    requests: usize,
    /// Nobody has it open: it's locked once nothing goes on in it.
    unused: bool,
    /// This machine took up the warm set it left here, and no lock has dropped it since.
    warm_set_taken: bool,
}

/// A key that `keys` names no more has nothing open here any more.
pub(crate) fn let_go_with_keys(vault: Arc<SealedVaultManager>, keys: crate::api::auth::Keys) -> impl Future<Output = ()> + Send + 'static {
    let mut changes = keys.subscribe();
    async move {
        while changes.changed().await.is_ok() {
            let named: HashSet<String> = (keys.admitted().iter())
                .map(|key| crate::runs::actor_id(crate::api::auth::VerifiedActor { public_key: key.actor_bytes(), owner: false, owns_machine: false }))
                .collect();
            vault.let_go(|_, actor| !named.contains(actor));
        }
    }
}

/// One request under way in a scope, or a thread that works for one.
pub(crate) struct ScopeUse {
    vault: Arc<SealedVaultManager>,
    entry: Arc<ScopeEntry>,
}

impl ScopeUse {
    fn again(&self) -> Self {
        self.entry.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).requests += 1;
        Self { vault: Arc::clone(&self.vault), entry: Arc::clone(&self.entry) }
    }
}

impl Drop for ScopeUse {
    fn drop(&mut self) {
        let mut state = self.entry.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.requests -= 1;
        if state.requests == 0 && is_project(&state.keybag.scope_id) && !self.vault.connected(&state) {
            state.unused = true;
            self.vault.unused.notify_one();
        }
    }
}

/// One Status stream of a key, or one connection it opened something over (`Openers`): while it has any, what it opened stays open.
pub(crate) struct Connected {
    vault: Arc<SealedVaultManager>,
    actor: String,
}

impl Drop for Connected {
    fn drop(&mut self) {
        let last = {
            let mut streams = self.vault.streams.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let left = streams.get_mut(&self.actor).map_or(0, |n| { *n -= 1; *n });
            if left == 0 { streams.remove(&self.actor); }
            left == 0
        };
        if last {
            self.vault.leave_projects(&self.actor);
            // What was made ready for it goes too (`ahead::unfollowed`).
            self.vault.unused.notify_one();
        }
    }
}

/// The keys that opened something over one connection: each is connected for as long as it lasts.
#[derive(Default)]
pub(crate) struct Openers(Mutex<HashMap<String, Connected>>);

impl Openers {
    pub(crate) fn add(&self, vault: &Arc<SealedVaultManager>, actor: &str) {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entry(actor.to_owned()).or_insert_with(|| vault.count(actor));
    }
}

struct ScopeEntry {
    dir: PathBuf,
    state: Mutex<ScopeEntryState>,
}

/// Engine lifecycle callbacks wired onto [`SealedVaultManager`] so vault lock/unlock coordinates
/// atomically with `AsyncJournalWriter`, `RunTable`, and `BlobStore` (`cl-1495`).
pub(crate) struct VaultLockHooks {
    pub before_lock_flush: Box<dyn Fn() + Send + Sync>,
    pub has_active_in_memory: Box<dyn Fn(&str) -> bool + Send + Sync>,
    pub after_lock_purge: Box<dyn Fn(&str) + Send + Sync>,
    pub after_unlock: Box<dyn Fn() + Send + Sync>,
}

/// Manages all encrypted worker vault scopes under `<engine_root>/vault-scopes/`, and the folders of the runs' working files.
pub(crate) struct SealedVaultManager {
    vault_root: PathBuf,
    scratch_root: PathBuf,
    /// Where an encrypted project's working files are: none of them is ever on the disk. None: this machine can't keep any.
    memory_root: Option<PathBuf>,
    /// Where this machine's memory can go now ([`swap`]).
    pub(crate) swap: fn() -> api::machine::Swap,
    store: Arc<crate::storage::Store>,
    scopes: RwLock<HashMap<String, Arc<ScopeEntry>>>,
    /// Maps stored public `request_id` -> `(run_actor_id, scope_id)` for currently unlocked
    /// scopes, populated at run acceptance and on `unlock_scope`, and pruned on lock/purge.
    run_scopes: RwLock<HashMap<String, Vec<(String, String)>>>,
    flush_wake: Arc<FlushWake>,
    register_global: bool,
    /// See [`Self::keep`].
    kept: AtomicBool,
    lock_hooks: OnceLock<VaultLockHooks>,
    /// The Status streams of each key, and the connections it opened something over.
    streams: Mutex<HashMap<String, usize>>,
    /// Told when a scope may have nobody left who uses it.
    pub(crate) unused: Arc<tokio::sync::Notify>,
}

impl SealedVaultManager {
    /// Opens or initializes the sealed worker vault manager under `engine_root`.
    ///
    /// Boots with **zero keys in RAM**: every existing scope on disk (with a valid v2
    /// `keybag.json`) is loaded in **locked** state until an authorized client proves `K_scope`
    /// via `POST /v1/vault-scopes/{scope}/unlock`.
    pub(crate) fn open(engine_root: &Path, register_global: bool, swap: fn() -> api::machine::Swap) -> io::Result<Arc<Self>> {
        fs::create_dir_all(engine_root)?;
        platform::durable::set_mode(engine_root, 0o700)?;
        Journal::remove_stale_disk_files(engine_root);

        let vault_root = engine_root.join("vault-scopes");
        let scratch_root = engine_root.join("scratch-ephemeral");
        create_private_dir(&vault_root)?;
        // Clean transient scratch dirs from any prior process (never touches `vault-scopes/`!).
        let _ = fs::remove_dir_all(&scratch_root);
        for sub in ["runs", "tmp", "executors", "objects"] {
            create_private_dir(&scratch_root.join(sub))?;
        }
        let store = crate::storage::open(&scratch_root.join("objects"))?;
        let memory_root = memory_root(engine_root, swap().stays_in_ram()).unwrap_or_else(|error| {
            tracing::warn!("this machine can't keep an encrypted project's files in memory, and refuses its runs: {error}");
            None
        });

        let mut loaded_scopes: HashMap<String, Arc<ScopeEntry>> = HashMap::new();
        if let Ok(entries) = fs::read_dir(&vault_root) {
            for entry in entries.flatten() {
                let dir = entry.path();
                if !dir.is_dir() {
                    continue;
                }
                cleanup_stale_tmp_fragments(&dir);
                let bag_path = dir.join(KEYBAG_FILE);
                if !bag_path.is_file() {
                    continue;
                }
                match WorkerKeybag::load(&bag_path) {
                    Ok(keybag) => {
                        if validate_scope_id(&keybag.scope_id).is_err() {
                            tracing::warn!(
                                path = %bag_path.display(),
                                scope = %keybag.scope_id,
                                "ignoring unsupported worker vault scope on startup"
                            );
                            continue;
                        }
                        let scope_id = keybag.scope_id.clone();
                        loaded_scopes.insert(
                            scope_id,
                            Arc::new(ScopeEntry {
                                dir,
                                state: Mutex::new(ScopeEntryState {
                                    keybag,
                                    unlocked: None,
                                    authorized_actors: HashSet::new(),
                                    requests: 0,
                                    unused: false,
                                    warm_set_taken: false,
                                }),
                            }),
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            path = %bag_path.display(),
                            "ignoring unreadable worker vault keybag on startup: {err}"
                        );
                    }
                }
            }
        }

        let flush_wake = FlushWake::new();
        let manager = Arc::new(Self {
            vault_root,
            scratch_root,
            memory_root,
            swap,
            store,
            scopes: RwLock::new(loaded_scopes),
            run_scopes: RwLock::new(HashMap::new()),
            flush_wake: Arc::clone(&flush_wake),
            register_global,
            kept: AtomicBool::new(false),
            lock_hooks: OnceLock::new(),
            streams: Mutex::default(),
            unused: Arc::default(),
        });
        let weak_mgr: Weak<Self> = Arc::downgrade(&manager);
        let _ = std::thread::Builder::new()
            .name("vault-journal-flush".into())
            .spawn(move || loop {
                let shutdown = {
                    let mut st = flush_wake
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    while !st.dirty && !st.shutdown {
                        st = flush_wake
                            .cvar
                            .wait(st)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    if st.shutdown {
                        break;
                    }
                    let (next, _) = flush_wake
                        .cvar
                        .wait_timeout_while(st, JOURNAL_COALESCE_INTERVAL, |s| !s.shutdown)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st = next;
                    st.dirty = false;
                    flush_wake.pending.store(false, Ordering::Release);
                    st.shutdown
                };
                if shutdown {
                    break;
                }
                let Some(mgr) = weak_mgr.upgrade() else {
                    break;
                };
                mgr.flush_dirty_scopes();
            });
        if register_global {
            *ACTIVE_VAULT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&manager));
        }
        Ok(manager)
    }

    fn flush_dirty_scopes(&self) {
        let unlocked: Vec<Arc<UnlockedScope>> = {
            let entries: Vec<Arc<ScopeEntry>> = self
                .scopes
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .values()
                .cloned()
                .collect();
            entries
                .into_iter()
                .filter_map(|entry| {
                    entry
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .unlocked
                        .clone()
                })
                .collect()
        };
        for scope in unlocked {
            if let Err(err) = scope.flush_if_dirty() {
                if downcast_locked(&err).is_none() {
                    tracing::warn!(
                        scope = %scope.scope_id,
                        "background sealed journal flush failed: {err}"
                    );
                }
            }
        }
    }

    pub(crate) fn vault_root(&self) -> &Path {
        &self.vault_root
    }

    pub(crate) fn scratch_root(&self) -> &Path {
        &self.scratch_root
    }

    pub(crate) fn memory_root(&self) -> Option<&Path> {
        self.memory_root.as_deref()
    }

    fn clear_memory(&self) {
        if let Some(Err(err)) = self.memory_root().map(remove_memory) {
            tracing::warn!("the files in memory stay until this machine ends: {err}");
        }
    }

    /// Where `scope`'s runs keep their files. A folder for each scope: each counts its runs from 1.
    pub(crate) fn run_root(&self, scope: &str) -> io::Result<PathBuf> {
        let root = if is_project(scope) { self.need_memory()? } else { &self.scratch_root };
        Ok(root.join("runs").join(&scope_dir_hash(scope)[..16]))
    }

    pub(crate) fn need_memory(&self) -> io::Result<&Path> {
        self.memory_root().ok_or_else(|| {
            io::Error::new(io::ErrorKind::Unsupported, "this machine has no memory to keep an encrypted project's files in")
        })
    }

    pub(crate) fn store(&self) -> &Arc<crate::storage::Store> {
        &self.store
    }

    /// Returns whether `scope_id` is locked (or not yet initialized/unlocked).
    pub(crate) fn is_scope_locked(&self, scope_id: &str) -> bool {
        let scopes = self.scopes.read().unwrap();
        let Some(entry) = scopes.get(scope_id) else {
            return true;
        };
        let locked = entry.state.lock().unwrap().unlocked.is_none();
        locked
    }

    /// The machine has `scope_id`'s warm set no more: its next opening takes it up again.
    pub(crate) fn lost_warm_set(&self, scope_id: &str) {
        let entry = self.scopes.read().unwrap().get(scope_id).cloned();
        if let Some(entry) = entry {
            entry.state.lock().unwrap().warm_set_taken = false;
        }
    }

    /// Whether the warm set `scope_id` left here is still to be taken up; it counts as taken from now on.
    pub(crate) fn take_warm_set(&self, scope_id: &str) -> bool {
        let entry = self.scopes.read().unwrap().get(scope_id).cloned();
        entry.is_some_and(|entry| !std::mem::replace(&mut entry.state.lock().unwrap().warm_set_taken, true))
    }

    /// Returns whether `actor_id` is allowed to access `scope_id` right now:
    /// - The scope MUST be unlocked in RAM.
    /// - `actor_id` MUST have proven possession of `K_scope` via `unlock_scope` since the last
    ///   lock or restart.
    pub(crate) fn is_scope_accessible(&self, scope_id: &str, actor_id: &str) -> bool {
        let scopes = self.scopes.read().unwrap();
        let Some(entry) = scopes.get(scope_id) else {
            return false;
        };
        let state = entry.state.lock().unwrap();
        state.unlocked.is_some()
            && !actor_id.is_empty()
            && state.authorized_actors.contains(actor_id)
    }

    /// Registers `(actor_id, stored_request_id)` as belonging to unlocked `scope_id`.
    pub(crate) fn register_run(&self, scope_id: &str, actor_id: &str, stored_request_id: &str) {
        if scope_id.is_empty() || actor_id.is_empty() || stored_request_id.is_empty() {
            return;
        }
        let mut runs = self.run_scopes.write().unwrap();
        let entries = runs.entry(stored_request_id.to_owned()).or_default();
        if !entries
            .iter()
            .any(|(actor, scope)| actor == actor_id && scope == scope_id)
        {
            entries.push((actor_id.to_owned(), scope_id.to_owned()));
        }
    }

    /// Registers a batch of `(actor_id, stored_request_id)` entries for `scope_id`.
    fn register_runs(&self, scope_id: &str, pairs: Vec<(String, String)>) {
        if scope_id.is_empty() || pairs.is_empty() {
            return;
        }
        let mut runs = self.run_scopes.write().unwrap();
        for (actor_id, stored_request_id) in pairs {
            if actor_id.is_empty() || stored_request_id.is_empty() {
                continue;
            }
            let entries = runs.entry(stored_request_id).or_default();
            if !entries
                .iter()
                .any(|(actor, scope)| actor == &actor_id && scope == scope_id)
            {
                entries.push((actor_id, scope_id.to_owned()));
            }
        }
    }

    /// Removes a purged run mapping for `scope_id`.
    pub(crate) fn unregister_run(
        &self,
        scope_id: &str,
        actor_id: Option<&str>,
        stored_request_id: &str,
    ) {
        let mut runs = self.run_scopes.write().unwrap();
        let Some(entries) = runs.get_mut(stored_request_id) else {
            return;
        };
        entries.retain(|(actor, scope)| {
            !(scope == scope_id && actor_id.is_none_or(|a| actor == a))
        });
        if entries.is_empty() {
            runs.remove(stored_request_id);
        }
    }

    /// Removes all run mappings associated with `scope_id` (called when locking a scope).
    fn unregister_scope_runs(&self, scope_id: &str) {
        let mut runs = self.run_scopes.write().unwrap();
        runs.retain(|_, entries| {
            entries.retain(|(_, scope)| scope != scope_id);
            !entries.is_empty()
        });
    }

    /// Resolves the unlocked vault scope owning public run `stored_request_id` for `signer_actor`,
    /// returning `Some(scope_id)` only if that scope is currently unlocked AND `signer_actor` is
    /// in its `authorized_actors` set.
    ///
    /// Matches the caller's own runs first; if `is_owner` (rental owner), also matches another
    /// actor's run in any scope that `signer_actor` has unlocked/proven `K_scope` for.
    pub(crate) fn scope_for_run(
        &self,
        stored_request_id: &str,
        signer_actor: &str,
        is_owner: bool,
    ) -> Option<String> {
        if signer_actor.is_empty() {
            return None;
        }
        let candidates = {
            let runs = self.run_scopes.read().unwrap();
            runs.get(stored_request_id)?.clone()
        };
        for (run_actor, scope_id) in &candidates {
            if run_actor == signer_actor && self.is_scope_accessible(scope_id, signer_actor) {
                return Some(scope_id.clone());
            }
        }
        if is_owner {
            for (_, scope_id) in &candidates {
                if self.is_scope_accessible(scope_id, signer_actor) {
                    return Some(scope_id.clone());
                }
            }
        }
        None
    }

    /// Returns whether any known vault scope on this worker is currently locked or not accessible
    /// to `actor_id`. Used when a run lookup misses unlocked accessible scopes to distinguish
    /// `423 vault_locked` from `404 run_not_found` without leaking locked scope IDs.
    pub(crate) fn has_inaccessible_scope(&self, actor_id: &str) -> bool {
        let entries: Vec<Arc<ScopeEntry>> = {
            self.scopes
                .read()
                .unwrap()
                .values()
                .cloned()
                .collect()
        };
        entries.into_iter().any(|entry| {
            let state = entry.state.lock().unwrap();
            state.unlocked.is_none()
                || actor_id.is_empty()
                || !state.authorized_actors.contains(actor_id)
        })
    }

    /// Returns the `UnlockedScope` handle for `scope_id`, or a typed `VaultLockedError` io::Error.
    pub(crate) fn unlocked_scope(&self, scope_id: &str) -> io::Result<Arc<UnlockedScope>> {
        let scopes = self.scopes.read().unwrap();
        let Some(entry) = scopes.get(scope_id) else {
            return Err(locked_io_error(scope_id));
        };
        let state = entry.state.lock().unwrap();
        match &state.unlocked {
            Some(unlocked) => Ok(Arc::clone(unlocked)),
            None => Err(locked_io_error(scope_id)),
        }
    }

    /// Returns the `UnlockedScope` handle for the currently active task/thread scope.
    pub(crate) fn active_unlocked(&self) -> io::Result<Arc<UnlockedScope>> {
        let Some(scope) = current_scope() else {
            return Err(missing_scope_io_error());
        };
        self.unlocked_scope(&scope)
    }

    /// Lists all currently unlocked scope IDs (used by `dispatch_loop` / `reclaim`).
    pub(crate) fn unlocked_scopes(&self) -> Vec<String> {
        let scopes = self.scopes.read().unwrap();
        scopes
            .iter()
            .filter_map(|(id, entry)| {
                entry
                    .state
                    .lock()
                    .unwrap()
                    .unlocked
                    .is_some()
                    .then(|| id.clone())
            })
            .collect()
    }

    /// Returns lock/unlock status for every known scope (`{ scope, locked }`).
    pub(crate) fn scope_statuses(&self) -> Vec<VaultScopeStatus> {
        let scopes = self.scopes.read().unwrap();
        let mut out: Vec<VaultScopeStatus> = scopes
            .values()
            .map(|entry| {
                let state = entry.state.lock().unwrap();
                VaultScopeStatus {
                    scope: state.keybag.scope_id.clone(),
                    locked: state.unlocked.is_none(),
                }
            })
            .collect();
        out.sort_by(|a, b| a.scope.cmp(&b.scope));
        out
    }

    /// The keys `gone` names in a scope have it open no more. A project left with nobody who uses it is locked, at once or when
    /// what goes on in it is over.
    pub(crate) fn let_go(&self, gone: impl Fn(&str, &str) -> bool) {
        let entries: Vec<_> = self.scopes.read().unwrap_or_else(std::sync::PoisonError::into_inner).values().cloned().collect();
        let mut left = false;
        for entry in entries {
            let mut state = entry.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let openers = state.authorized_actors.len();
            let ScopeEntryState { keybag, authorized_actors, .. } = &mut *state;
            authorized_actors.retain(|actor| !gone(&keybag.scope_id, actor));
            if state.authorized_actors.len() < openers && is_project(&state.keybag.scope_id) {
                (state.unused, left) = (true, true);
            }
        }
        if left {
            self.unused.notify_one();
        }
    }

    /// `actor` has no project open any more. Where its ordinary runs are is never locked, and stays open to it.
    fn leave_projects(&self, actor: &str) {
        self.let_go(|scope, opener| is_project(scope) && opener == actor);
    }

    /// A Status stream of `actor` begins. The projects the key opened before count no more: its next request opens what it still has open.
    pub(crate) fn connect(self: &Arc<Self>, actor: &str) -> Connected {
        let connected = self.count(actor);
        self.leave_projects(actor);
        connected
    }

    fn count(self: &Arc<Self>, actor: &str) -> Connected {
        *self.streams.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entry(actor.to_owned()).or_default() += 1;
        Connected { vault: Arc::clone(self), actor: actor.to_owned() }
    }

    /// Whether `actor` is connected: a Status stream of it runs, or a connection it opened something over.
    pub(crate) fn follows(&self, actor: &str) -> bool {
        self.streams.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains_key(actor)
    }

    fn connected(&self, state: &ScopeEntryState) -> bool {
        let streams = self.streams.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.authorized_actors.iter().any(|actor| streams.contains_key(actor))
    }

    /// A request of `actor` in `scope_id`, which stays open until it's over. None where `is_scope_accessible` says no.
    pub(crate) fn enter(self: &Arc<Self>, scope_id: &str, actor: &str) -> Option<ScopeUse> {
        let entry = self.scopes.read().unwrap().get(scope_id).cloned()?;
        let mut state = entry.state.lock().unwrap();
        if state.unlocked.is_none() || !state.authorized_actors.contains(actor) {
            return None;
        }
        state.requests += 1;
        let returns = state.unused && state.requests == 1 && self.keeps();
        drop(state);
        // What's in line may go again (`left_alone`).
        if let Some(hooks) = self.lock_hooks.get().filter(|_| returns) {
            (hooks.after_unlock)();
        }
        Some(ScopeUse { vault: Arc::clone(self), entry })
    }

    fn going(&self, scope_id: &str) -> bool {
        self.lock_hooks.get().is_some_and(|hooks| (hooks.has_active_in_memory)(scope_id))
    }

    /// The open scopes nobody uses, and whether any waits for something that still goes on in it.
    pub(crate) fn unused_scopes(&self) -> (Vec<String>, bool) {
        let entries: Vec<_> = self.scopes.read().unwrap_or_else(std::sync::PoisonError::into_inner).values().cloned().collect();
        let (mut over, mut waits) = (vec![], false);
        for entry in entries {
            let state = entry.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.unused && state.unlocked.is_some() {
                match state.requests > 0 || self.going(&state.keybag.scope_id) {
                    true => waits = true,
                    false => over.push(state.keybag.scope_id.clone()),
                }
            }
        }
        (over, waits)
    }

    /// Attach Engine callbacks for async journal flush, in-memory `RunTable` active checks,
    /// and post-lock `RunTable` + `BlobStore` purge (`cl-1495`).
    pub(crate) fn set_lock_hooks(&self, hooks: VaultLockHooks) {
        let _ = self.lock_hooks.set(hooks);
    }

    /// Unlocks an existing scope (verifying `key_bytes` against `keybag.key_check_mac` in constant
    /// time) or initializes a new client-key-only scope (`project:<opaque_id>` or
    /// `scratch:<opaque_id>`).
    pub(crate) fn unlock_scope(
        &self,
        scope_id: &str,
        key_bytes: [u8; 32],
        actor_id: &str,
    ) -> Result<VaultScopeResponse, UnlockError> {
        if let Err(msg) = validate_scope_id(scope_id) {
            return Err(UnlockError::InvalidScope(msg));
        }
        let entry = {
            let scopes = self.scopes.read().unwrap();
            scopes.get(scope_id).cloned()
        };
        let entry = match entry {
            Some(entry) => entry,
            None => {
                // Serialize first-time scope creation under `scopes.write()` so concurrent
                // first unlocks cannot double-create separate journals and drop rows.
                let mut scopes = self.scopes.write().unwrap();
                if let Some(existing) = scopes.get(scope_id).cloned() {
                    existing
                } else {
                    let dir = self.vault_root.join(scope_dir_hash(scope_id));
                    create_private_dir(&dir).map_err(UnlockError::Io)?;
                    let bag_path = dir.join(KEYBAG_FILE);
                    let keybag = if bag_path.try_exists().map_err(UnlockError::Io)? {
                        WorkerKeybag::load(&bag_path)
                            .map_err(|e| UnlockError::Io(vault_io_error(e)))?
                    } else {
                        let bag = WorkerKeybag::new(scope_id, &key_bytes);
                        bag.save(&bag_path)
                            .map_err(|e| UnlockError::Io(vault_io_error(e)))?;
                        bag
                    };
                    let entry = Arc::new(ScopeEntry {
                        dir,
                        state: Mutex::new(ScopeEntryState {
                            keybag,
                            unlocked: None,
                            authorized_actors: HashSet::new(),
                            requests: 0,
                            unused: false,
                            warm_set_taken: false,
                        }),
                    });
                    scopes.insert(scope_id.to_owned(), Arc::clone(&entry));
                    entry
                }
            }
        };

        let mut state = entry.state.lock().unwrap();
        if !state.keybag.verify_key(&key_bytes) {
            return Err(UnlockError::InvalidKey);
        }
        if state.unlocked.is_none() {
            // Without memory to keep them in, a project still opens for what it has here: its runs are refused.
            if let Ok(root) = self.run_root(scope_id) {
                create_private_dir(&root).map_err(UnlockError::Io)?;
            }
            let unlocked = UnlockedScope::open_or_create(
                entry.dir.clone(),
                scope_id.to_owned(),
                BlobKey::from_bytes(key_bytes),
                Some(Arc::clone(&self.flush_wake)),
            )
            .map_err(UnlockError::Io)?;
            let existing_runs = unlocked
                .read_journal(|j| j.public_run_ids())
                .map_err(UnlockError::Io)?;
            self.register_runs(scope_id, existing_runs);
            state.unlocked = Some(unlocked);
        }
        if !actor_id.is_empty() {
            state.authorized_actors.insert(actor_id.to_owned());
        }
        state.unused = false;
        drop(state);
        if let Some(hooks) = self.lock_hooks.get() {
            (hooks.after_unlock)();
        }
        Ok(VaultScopeResponse {
            scope: scope_id.to_owned(),
            locked: false,
        })
    }

    /// `actor` closes `scope_id`. It stays open for another key that has it open.
    pub(crate) fn leave(&self, scope_id: &str, actor: &str) -> Result<(), LockError> {
        let entry = self.entry(scope_id)?;
        let left = {
            let mut state = entry.state.lock().unwrap();
            let left = state.authorized_actors.remove(actor);
            state.unused |= left;
            left
        };
        // What still goes on in it, the caller doesn't wait for.
        if left {
            self.unused.notify_one();
        }
        Ok(())
    }

    fn entry(&self, scope_id: &str) -> Result<Arc<ScopeEntry>, LockError> {
        validate_scope_id(scope_id).map_err(LockError::InvalidScope)?;
        self.scopes.read().unwrap().get(scope_id).cloned().ok_or(LockError::NotFound)
    }

    /// Locks `scope_id` whoever has it open; false while something goes on in it.
    #[cfg(test)]
    pub(crate) fn lock_scope(&self, scope_id: &str) -> Result<bool, LockError> {
        let entry = self.entry(scope_id)?;
        let mut state = entry.state.lock().unwrap();
        state.authorized_actors.clear();
        state.unused = true;
        drop(state);
        self.lock_if_unused(scope_id)
    }

    /// Locks `scope_id` if nobody uses it any more: marks the scope closing so holders fail closed, flushes `journal.sealed`,
    /// drops the in-memory SQLite `Connection` and zeroizes `K_scope`. Answers whether it's locked.
    pub(crate) fn lock_if_unused(&self, scope_id: &str) -> Result<bool, LockError> {
        let entry = self.entry(scope_id)?;
        // Flush any queued async journal writes BEFORE locking `entry.state` so trailing logs/calls
        // are not dropped by vault close and flush never deadlocks on `entry.state`.
        if let Some(hooks) = self.lock_hooks.get() {
            (hooks.before_lock_flush)();
        }
        let mut state = entry.state.lock().unwrap();
        if self.connected(&state) {
            state.unused = false;
        }
        if let Some(unlocked) = state.unlocked.as_ref() {
            let closed = |unlocked: &UnlockedScope| match self.keeps() {
                true => unlocked.close_where(true, |journal| journal.has_started_runs()),
                false => unlocked.close_and_flush(true),
            };
            if !state.unused || state.requests > 0 || self.going(scope_id) || !closed(unlocked)? {
                return Ok(false);
            }
            state.unlocked = None;
            state.authorized_actors.clear();
            self.unregister_scope_runs(scope_id);
            if let Ok(root) = self.run_root(scope_id) {
                let _ = fs::remove_dir_all(root); // none of its runs is going, and the next unlock makes it
            }
            if let Some(hooks) = self.lock_hooks.get() {
                (hooks.after_lock_purge)(scope_id);
            }
        }
        state.unused = false;
        Ok(true)
    }

    /// Gracefully flushes all unlocked scopes to `journal.sealed` and drops/zeroizes every RAM
    /// key and SQLite connection while PRESERVING encrypted ciphertext + `keybag.json` on disk
    /// for restart recovery.
    pub(crate) fn flush_and_lock_all(&self) {
        self.flush_wake.shutdown();
        let entries: Vec<Arc<ScopeEntry>> = {
            self.scopes
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .values()
                .cloned()
                .collect()
        };
        for entry in entries {
            let mut state = entry
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(unlocked) = state.unlocked.take() {
                state.authorized_actors.clear();
                if let Err(err) = unlocked.close_and_flush(false) {
                    tracing::warn!(
                        scope = %unlocked.scope_id,
                        "failed flushing sealed journal on shutdown: {err:?}"
                    );
                }
            }
        }
        self.run_scopes
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        let _ = fs::remove_dir_all(&self.scratch_root);
        if self.register_global {
            let mut active = ACTIVE_VAULT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if active
                .as_ref()
                .is_some_and(|v| v.vault_root.as_path() == self.vault_root.as_path())
            {
                *active = None;
            }
        }
    }

    /// What's here outlives this machine's runs, so a project closes once its person has left and the run that goes is finished.
    pub(crate) fn keep(&self) {
        self.kept.store(true, Ordering::Release);
    }

    pub(crate) fn keeps(&self) -> bool {
        self.kept.load(Ordering::Acquire)
    }

    /// Nobody has `scope` open any more, on a machine that keeps what's here: nothing in line begins until it's opened again.
    pub(crate) fn left_alone(&self, scope: &str) -> bool {
        self.keeps()
            && self.scopes.read().unwrap_or_else(std::sync::PoisonError::into_inner).get(scope).is_some_and(|entry| {
                let state = entry.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                state.unused && state.requests == 0 && !self.connected(&state)
            })
    }

    /// True rental teardown: immediately drops and zeroizes every key in RAM, THEN deletes
    /// `<engine_root>/vault-scopes/` and `<engine_root>/scratch-ephemeral/` from disk. On a machine that keeps projects they're only closed:
    /// whatever ends it, what they have here is theirs.
    pub(crate) fn wipe_all(&self) {
        if self.keeps() {
            self.flush_and_lock_all();
            return self.clear_memory();
        }
        self.flush_wake.shutdown();
        let entries: Vec<Arc<ScopeEntry>> = {
            let mut scopes = self
                .scopes
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            scopes.drain().map(|(_, entry)| entry).collect()
        };
        for entry in entries {
            let mut state = entry
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Mark closed and drop unlocked scope BEFORE unlinking files (instant crypto-shredding).
            if let Some(unlocked) = state.unlocked.take() {
                unlocked.mark_closed_for_wipe();
            }
        }
        self.run_scopes
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        if let Err(err) = fs::remove_dir_all(&self.vault_root) {
            if err.kind() != io::ErrorKind::NotFound {
                tracing::warn!("sealed vault cleanup failed: {err}");
            }
        }
        if let Err(err) = fs::remove_dir_all(&self.scratch_root) {
            if err.kind() != io::ErrorKind::NotFound {
                tracing::warn!("ephemeral scratch cleanup failed: {err}");
            }
        }
        self.clear_memory();
        if self.register_global {
            let mut active = ACTIVE_VAULT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if active
                .as_ref()
                .is_some_and(|v| v.vault_root.as_path() == self.vault_root.as_path())
            {
                *active = None;
            }
        }
    }
}

impl Drop for SealedVaultManager {
    fn drop(&mut self) {
        // Normal drop (e.g. simulated restart or graceful shutdown) flushes & zeroizes RAM
        // while preserving ciphertext on disk. True rental teardown calls `wipe_all()` explicitly.
        self.flush_and_lock_all();
        self.clear_memory();
        self.unused.notify_one();
    }
}

/// Flushes & locks the globally registered active sealed vault on `supervise::leave` (normal
/// restart / update exit) without deleting encrypted ciphertext from disk.
pub(crate) fn flush_and_lock_active() {
    let entry = ACTIVE_VAULT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some(vault) = entry {
        vault.flush_and_lock_all();
        vault.clear_memory();
    }
}

/// Removes only stale temporary upload/journal fragments (`.tmp-*`, `.journal.tmp-*`, `.pending-*`,
/// `.partial-*`) inside a persisted scope directory without touching `keybag.json`,
/// `journal.sealed`, `sealed/` objects, or `results/` artifacts.
fn cleanup_stale_tmp_fragments(scope_dir: &Path) {
    if let Ok(entries) = fs::read_dir(scope_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.starts_with(".journal.tmp-") || s.starts_with(".keybag.json.tmp-") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    for sub in ["sealed", "results", "partials"] {
        let dir = scope_dir.join(sub);
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if s.starts_with(".tmp-") || s.starts_with(".pending-") || s.starts_with(".partial-") {
                    let path = entry.path();
                    if path.is_dir() {
                        let _ = fs::remove_dir_all(path);
                    } else {
                        let _ = fs::remove_file(path);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use project_vault::wrap::{
        scratch_scope_id, scratch_vault_key, worker_project_root_from_raw,
    };

    fn scan_dir_for_bytes(root: &Path, needle: &[u8]) -> Vec<PathBuf> {
        let mut hits = Vec::new();
        let Ok(entries) = fs::read_dir(root) else {
            return hits;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                hits.extend(scan_dir_for_bytes(&p, needle));
            } else if p.is_file() {
                if let Ok(bytes) = fs::read(&p) {
                    if bytes.windows(needle.len()).any(|w| w == needle) {
                        hits.push(p);
                    }
                }
            }
        }
        hits
    }

    fn scan_dir_filenames(root: &Path, substr: &str) -> Vec<PathBuf> {
        let mut hits = Vec::new();
        let Ok(entries) = fs::read_dir(root) else {
            return hits;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if name.contains(substr) {
                hits.push(p.clone());
            }
            if p.is_dir() {
                hits.extend(scan_dir_filenames(&p, substr));
            }
        }
        hits
    }

    #[test]
    fn sealed_journal_and_hmac_objects_survive_restart_and_boot_with_zero_ram_keys() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("engine");

        let scratch_secret = [0x77u8; 32];
        let worker_spki = [0x33u8; 32];
        let scope_id = scratch_scope_id(&scratch_secret, &worker_spki).unwrap();
        let scope_key = scratch_vault_key(&scratch_secret, &scope_id, &worker_spki).unwrap();

        let prompt_canary = b"CANARY_SECRET_PROMPT_NEBULA_CASTLE_998877";
        let input_canary = b"CANARY_SECRET_INPUT_IMAGE_BYTES_1122334455";
        let result_canary = b"CANARY_SECRET_OUTPUT_PIXELS_6677889900";
        let input_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(input_canary));
        let input_obj = ObjectRef {
            sha256: input_hex.clone(),
            length: input_canary.len() as u64,
        };

        let result_rel;
        {
            let mgr = SealedVaultManager::open(&root, false, no_swap).unwrap();
            // Fresh boot MUST start with zero scopes unlocked in RAM!
            assert!(mgr.unlocked_scopes().is_empty());
            assert!(mgr.is_scope_locked(&scope_id));

            mgr.unlock_scope(&scope_id, *scope_key.as_bytes(), "actor-a")
                .unwrap();
            assert!(!mgr.is_scope_locked(&scope_id));
            assert!(mgr.is_scope_accessible(&scope_id, "actor-a"));
            // Actor B cannot piggyback on Actor A's unlocked scratch scope without proving K_scope!
            assert!(!mgr.is_scope_accessible(&scope_id, "actor-b"));

            let scope = mgr.unlocked_scope(&scope_id).unwrap();
            scope.seal_object(&input_obj, input_canary).unwrap();
            let (_, len, rel) = scope
                .seal_result_stream("exec-1", 0, Cursor::new(result_canary), true)
                .unwrap();
            assert_eq!(len, result_canary.len() as u64);
            result_rel = rel;
            let ((), due) = scope
                .with_journal_unflushed(|j| {
                    j.bind_object("actor-a", &input_obj)?;
                    let spec = format!(
                        r#"{{"prompt":"{}"}}"#,
                        std::str::from_utf8(prompt_canary).unwrap()
                    );
                    let accepted = j.accept_runs(
                        "actor-a",
                        vec![crate::journal::Accepting {
                            id: "run-persist-1",
                            digest: "sha256:run-persist-1",
                            invocation: crate::journal::Invocation::default(),
                            objects: std::slice::from_ref(&input_obj),
                            spec: spec.as_bytes(),
                        }],
                    )?;
                    assert_eq!(accepted.len(), 1);
                    j.mark_outputs_saved(
                        "actor-a",
                        &[(input_hex.clone(), "run-persist-1".into(), "image".into())],
                        1_700_000_000_000,
                    )?;
                    Ok(())
                })
                .unwrap();
            scope.flush_at_least(due).unwrap();
        } // Drop flushes journal.sealed and zeroizes RAM keys while preserving ciphertext on disk!

        // Full disk audit: zero plaintext prompt/input/output bytes, zero raw sha256 filenames,
        // zero plaintext SQLite/WAL/SHM files, zero key bytes!
        assert!(scan_dir_for_bytes(&root, prompt_canary).is_empty());
        assert!(scan_dir_for_bytes(&root, input_canary).is_empty());
        assert!(scan_dir_for_bytes(&root, result_canary).is_empty());
        assert!(scan_dir_for_bytes(&root, scope_key.as_bytes()).is_empty());
        assert!(scan_dir_filenames(&root, &input_hex).is_empty());
        assert!(scan_dir_filenames(&root, ".sqlite3").is_empty());
        assert!(scan_dir_filenames(&root, "-wal").is_empty());
        assert!(scan_dir_filenames(&root, "-shm").is_empty());

        // Simulated engine restart: boots LOCKED with zero keys in RAM!
        let mgr2 = SealedVaultManager::open(&root, false, no_swap).unwrap();
        assert!(mgr2.unlocked_scopes().is_empty());
        assert!(mgr2.is_scope_locked(&scope_id));
        assert!(mgr2.unlocked_scope(&scope_id).is_err());

        let statuses = mgr2.scope_statuses();
        let status = statuses
            .iter()
            .find(|s| s.scope == scope_id)
            .expect("persisted scratch scope status");
        assert!(status.locked);

        // Wrong key rejected!
        assert!(matches!(
            mgr2.unlock_scope(&scope_id, [0x99u8; 32], "actor-a"),
            Err(UnlockError::InvalidKey)
        ));

        // Re-deriving K_scratch_worker_W unlocks cleanly and restores everything verbatim!
        let recovered = scratch_vault_key(&scratch_secret, &scope_id, &worker_spki).unwrap();
        mgr2.unlock_scope(&scope_id, *recovered.as_bytes(), "actor-a")
            .expect("unlock with re-derived K_scratch_worker_W");
        assert!(!mgr2.is_scope_locked(&scope_id));

        let scope2 = mgr2.unlocked_scope(&scope_id).unwrap();
        assert_eq!(scope2.open_object(&input_obj).unwrap(), input_canary);
        let mut result_buf = Vec::new();
        let res_file = File::open(scope2.result_path(&result_rel)).unwrap();
        scope2
            .open_result_part(res_file, "exec-1", 0, result_canary.len() as u64)
            .unwrap()
            .read_to_end(&mut result_buf)
            .unwrap();
        assert_eq!(result_buf, result_canary);
        let (has_run, is_saved) = scope2
            .read_journal(|j| {
                let run = j.get_public(Some("actor-a"), "run-persist-1").is_ok();
                let saved = j.is_output_saved(&input_hex)?;
                Ok((run, saved))
            })
            .unwrap();
        assert!(has_run, "persisted run record must survive restart in journal.sealed");
        assert!(is_saved, "saved output mark must survive restart in journal.sealed");
    }

    /// Each writing of the journal is sealed under a name of its own and opens only whole. What's refused stays as it is.
    #[test]
    fn each_writing_of_the_journal_opens_only_whole() {
        let dir = tempfile::tempdir().unwrap();
        let (scope_id, key) = ("scratch:0123456789abcdef", [0x55u8; 32]);
        let open = || SealedVaultManager::open(dir.path(), false, no_swap).unwrap();
        let manager = open();
        manager.unlock_scope(scope_id, key, "actor").unwrap();
        let scope = manager.unlocked_scope(scope_id).unwrap();
        let path = scope.dir.join(JOURNAL_FILE);
        let written = |change: &dyn Fn(&mut Journal) -> io::Result<()>| {
            let ((), due) = scope.with_journal_unflushed(|journal| change(journal)).unwrap();
            scope.flush_at_least(due).unwrap();
            fs::read(&path).unwrap()
        };
        let spec = "x".repeat(3 * BLOB_CHUNK_BYTES);
        let first = written(&|journal| {
            let accepting = crate::journal::Accepting { id: "run-1", digest: "sha256:run-1", invocation: Default::default(), objects: &[], spec: spec.as_bytes() };
            journal.accept_runs("actor", vec![accepting]).map(drop)
        });
        let second = written(&|journal| journal.mark_outputs_saved("actor", &[("ab".repeat(32), "run-1".into(), "image".into())], 1).map(drop));
        let (same, _) = scope.with_journal_unflushed(|journal| Ok(Zeroizing::new(journal.serialize_db()?.to_vec()))).unwrap();
        scope.write_serialized_journal(same).unwrap();
        let again = fs::read(&path).unwrap();
        assert!(again.len() == second.len() && again[..JOURNAL_NAME_BYTES] != second[..JOURNAL_NAME_BYTES]);
        drop(scope);
        drop(manager);

        let front = first.windows(BLOB_MAGIC.len()).position(|at| at == BLOB_MAGIC).unwrap();
        let frame = front + project_vault::blob::HEADER_BYTES as usize + project_vault::blob::FULL_FRAME_BYTES as usize;
        assert!(first.len() == second.len() && first[..frame] != second[..frame] && first.len() > 2 * frame);
        let opens = |bytes: &[u8]| {
            fs::write(&path, bytes).unwrap();
            let opened = open().unlock_scope(scope_id, key, "actor").map(drop);
            assert!(opened.is_ok() || fs::read(&path).unwrap() == bytes);
            opened
        };
        let not_whole = [
            [&first[..frame], &second[frame..]].concat(),
            [&second[..frame], &first[frame..]].concat(),
            [&second[..frame], &again[frame..]].concat(),
            first[..frame].to_vec(),
            first[..first.len() - 9].to_vec(),
            first[..7].to_vec(),
            vec![],
        ];
        for (n, bytes) in not_whole.iter().enumerate() {
            assert!(matches!(opens(bytes), Err(UnlockError::Io(_))), "{n}");
        }
        for whole in [&first, &second, &again] { opens(whole).unwrap(); }
    }

    /// Runs are counted anew in each journal, and no result takes the place of one of another journal.
    #[test]
    fn results_of_two_journals_lie_side_by_side() {
        let dir = tempfile::tempdir().unwrap();
        let (scope_id, key) = ("scratch:0123456789abcdef", [0x55u8; 32]);
        let made = |bytes: &[u8]| {
            let manager = SealedVaultManager::open(dir.path(), false, no_swap).unwrap();
            manager.unlock_scope(scope_id, key, "actor").unwrap();
            let scope = manager.unlocked_scope(scope_id).unwrap();
            let (_, _, at) = scope.seal_result_stream("1", 0, Cursor::new(bytes), true).unwrap();
            let file = || File::open(scope.result_path(&at)).unwrap();
            let mut read = vec![];
            scope.open_result_part(file(), "1", 0, bytes.len() as u64).unwrap().read_to_end(&mut read).unwrap();
            assert_eq!(read, bytes);
            (scope.result_path(&at), scope.dir.join(JOURNAL_FILE))
        };
        let (first, journal) = made(b"the first film");
        assert_eq!(made(b"the first film").0, first, "the same journal, the same place");
        let kept = fs::read(&first).unwrap();
        fs::remove_file(journal).unwrap();
        let (second, _) = made(b"another's film");
        assert!(second != first && fs::read(&first).unwrap() == kept);
    }

    /// A key file or a journal that can't be read is no reason for a new one in its place.
    #[cfg(unix)]
    #[test]
    fn a_scope_whose_files_cannot_be_read_stays_as_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("engine");
        let (secret, worker_spki) = ([0x51u8; 32], [0x34u8; 32]);
        let scope_id = scratch_scope_id(&secret, &worker_spki).unwrap();
        let key = scratch_vault_key(&secret, &scope_id, &worker_spki).unwrap();
        let unlock = || {
            let manager = SealedVaultManager::open(&root, false, no_swap).unwrap();
            manager.unlock_scope(&scope_id, *key.as_bytes(), "actor").map(drop)
        };
        assert!(unlock().is_ok());
        let scope = root.join("vault-scopes").join(scope_dir_hash(&scope_id));
        for name in [KEYBAG_FILE, JOURNAL_FILE] {
            let (file, kept) = (scope.join(name), dir.path().join(name));
            fs::rename(&file, &kept).unwrap();
            std::os::unix::fs::symlink(&file, &file).unwrap();
            assert!(unlock().is_err(), "{name}");
            assert!(fs::symlink_metadata(&file).unwrap().is_symlink(), "{name} was replaced");
            fs::rename(&kept, &file).unwrap();
            assert!(unlock().is_ok(), "{name}");
        }
    }

    #[test]
    fn project_secret_scope_enforces_strict_cryptographic_firewall() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("engine");
        let mgr = SealedVaultManager::open(&root, false, no_swap).unwrap();

        let worker_spki = [0x44u8; 32];
        let secret_1 = [0x11u8; 32];
        let secret_2 = [0x22u8; 32];
        let (scope_1, key_1) = worker_project_root_from_raw(&secret_1, "project-alpha", 1)
            .unwrap()
            .derive_scope(&worker_spki)
            .unwrap();
        let (scope_2, key_2) = worker_project_root_from_raw(&secret_2, "project-beta", 1)
            .unwrap()
            .derive_scope(&worker_spki)
            .unwrap();

        // Legacy `__rental__` scope is strictly rejected!
        assert!(matches!(
            mgr.unlock_scope("__rental__", [0x55u8; 32], "actor-a"),
            Err(UnlockError::InvalidScope(_))
        ));

        mgr.unlock_scope(&scope_1, *key_1.as_bytes(), "actor-a").unwrap();
        mgr.unlock_scope(&scope_2, *key_2.as_bytes(), "actor-a").unwrap();

        // Another actor (actor-c) CANNOT access scope_2 even while actor-a has it unlocked!
        assert!(mgr.is_scope_accessible(&scope_2, "actor-a"));
        assert!(!mgr.is_scope_accessible(&scope_2, "actor-c"));

        // Write secret payload into scope_2, then lock scope_2.
        let p2_canary = b"CANARY_PROJECT_2_TOP_SECRET_DATA";
        let p2_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(p2_canary));
        let p2_obj = ObjectRef {
            sha256: p2_hex.clone(),
            length: p2_canary.len() as u64,
        };
        mgr.unlocked_scope(&scope_2)
            .unwrap()
            .seal_object(&p2_obj, p2_canary)
            .unwrap();

        assert!(mgr.lock_scope(&scope_2).unwrap());
        assert!(mgr.is_scope_locked(&scope_2));
        assert!(!mgr.is_scope_accessible(&scope_2, "actor-a"));
        // Scope 1 keeps working unaffected!
        assert!(mgr.is_scope_accessible(&scope_1, "actor-a"));

        // Wrong key (Project 1's key) is rejected with InvalidKey!
        assert!(matches!(
            mgr.unlock_scope(&scope_2, *key_1.as_bytes(), "actor-a"),
            Err(UnlockError::InvalidKey)
        ));

        // Zero plaintext bytes or raw sha256 filenames anywhere on disk.
        assert!(scan_dir_for_bytes(&root, p2_canary).is_empty());
        assert!(scan_dir_filenames(&root, &p2_hex).is_empty());

        // Client B (different actor) with Project 2's secret unlocks scope_2 and reads exact data!
        let key_2_client_b = worker_project_root_from_raw(&secret_2, "project-beta", 1)
            .unwrap()
            .vault_key(&scope_2, &worker_spki)
            .unwrap();
        mgr.unlock_scope(&scope_2, *key_2_client_b.as_bytes(), "actor-b")
            .unwrap();
        assert!(mgr.is_scope_accessible(&scope_2, "actor-b"));
        assert!(!mgr.is_scope_accessible(&scope_2, "actor-a"));
        assert_eq!(
            mgr.unlocked_scope(&scope_2).unwrap().open_object(&p2_obj).unwrap(),
            p2_canary
        );
    }

    /// However a machine that keeps projects ends, a result nobody has fetched is there afterwards. One that doesn't leaves nothing.
    #[test]
    fn a_machine_that_keeps_projects_deletes_none_as_it_ends() {
        type End = fn(&SealedVaultManager);
        let ends: [(&str, End); 3] = [("released", SealedVaultManager::wipe_all), ("restarted", SealedVaultManager::flush_and_lock_all), ("dropped", |_| {})];
        for keeps in [true, false] {
            for (how, end) in ends {
                let dir = tempfile::tempdir().unwrap();
                let open = || {
                    let vault = SealedVaultManager::open(dir.path(), false, no_swap).unwrap();
                    if keeps { vault.keep(); }
                    vault
                };
                let opens = |vault: &Arc<SealedVaultManager>| {
                    vault.unlock_scope("project:kept", [7; 32], "actor").unwrap();
                    vault.unlocked_scope("project:kept").unwrap()
                };
                let vault = open();
                let (.., path) = opens(&vault).seal_result_stream("a-run", 0, &b"a picture"[..], true).unwrap();
                end(&vault);
                drop(vault);
                let there = dir.path().join("vault-scopes").exists() && opens(&open()).result_path(&path).is_file();
                assert_eq!(there, keeps || how != "released", "{how}, keeps projects: {keeps}");
            }
        }
    }

    #[test]
    fn seal_result_stream_syncs_results_dir_after_rename_only_when_durable() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = SealedVaultManager::open(&dir.path().join("engine"), false, no_swap).unwrap();
        let (scope_id, key) = worker_project_root_from_raw(&[0x2Au8; 32], "proj-sync", 1).unwrap().derive_scope(&[0x5Bu8; 32]).unwrap();
        mgr.unlock_scope(&scope_id, *key.as_bytes(), "actor-a").unwrap();
        let scope = mgr.unlocked_scope(&scope_id).unwrap();

        let (mut synced_dirs, expected_name) = (Vec::new(), scope.result_filename("run-durable", 0));
        let (_, len, rel) = scope.seal_result_stream_with_sync("run-durable", 0, Cursor::new(b"durable-bytes"), true, |d| {
            assert!(d.join(&expected_name).is_file(), "sync_dir must run after rename");
            synced_dirs.push(d.to_path_buf());
            platform::durable::sync_dir(d)?;
            Ok(())
        }).unwrap();
        assert_eq!((len, rel, synced_dirs), (13, format!("results/{expected_name}"), vec![scope.results_dir.clone()]));

        let mut zt_syncs = 0usize;
        let (_, zlen, zrel) = scope.seal_result_stream_with_sync("run-ephemeral", 1, Cursor::new(b"zt-bytes"), false, |_| {
            zt_syncs += 1;
            Ok(())
        }).unwrap();
        assert_eq!((zlen, zt_syncs), (8, 0));
        assert!(scope.result_path(&zrel).is_file());
    }
}
