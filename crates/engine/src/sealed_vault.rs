//! Per-scope encrypted-at-rest worker vaults (`__rental__` and `project:<opaque_id>`).
//!
//! Each scope lives in an isolated `0o700` directory under `<engine_root>/vault-scopes/<sha256(scope)>`:
//! - `keybag.json` (`0o600`): `WorkerKeybag` (ML-KEM-1024 wrapped slots for `__rental__`, or empty
//!   `slots: {}` with `client_key_only: true` for encrypted project-secret-bound scopes).
//! - `journal.czvb1` (`0o600`): `CZVB1`-encrypted serialized in-memory SQLite journal. Zero
//!   plaintext `.sqlite3`, `-wal`, or `-shm` files ever touch disk.
//! - `sealed/` (`0o700`): `CZVB1`-encrypted objects with HMAC-SHA256 filenames (`hmac_blob_name`).
//! - `results/` (`0o700`): `CZVB1`-encrypted run result files with HMAC-SHA256 filenames.
//! - `partials/` (`0o700`): `CZVB1`-encrypted ranged upload segments with random directory names.
//!
//! Locking a scope flushes `journal.czvb1`, drops the in-memory SQLite `Connection`, and drops
//! `UnlockedScope` (zeroizing `K_scope` in RAM). On engine restart, any scope with an existing
//! `keybag.json` starts locked until unlocked via `POST /v1/unlock` or
//! `POST /v1/vault-scopes/{scope}/unlock`.
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    fmt,
    fs::{self, File, OpenOptions},
    future::Future,
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, RwLock},
};

use api::machine::{RENTAL_VAULT_SCOPE, VaultScopeResponse, VaultScopeStatus, VaultWrappedSlot};
use aws_lc_rs::hkdf;
use project_vault::{
    blob::{
        BLOB_CHUNK_BYTES, BLOB_MAGIC, BlobAadContext, BlobKey, ChunkedEncryptingWriter,
        DecryptingFileReader, MIN_SEALED_BYTES, open_stream, seal_stream,
    },
    wrap::{WorkerKeybag, WrappedSlot, hmac_blob_name, mlkem1024_key_id},
};
use sha2::{Digest as _, Sha256};
use tensorfs::{format::ObjectRef, sha256};
use zeroize::Zeroizing;

use crate::{ephemeral::Part, journal::Journal};

/// Default rental vault scope identifier (`__rental__`).
pub(crate) const RENTAL_SCOPE: &str = RENTAL_VAULT_SCOPE;

const SUBKEY_SALT: &[u8] = b"cozy-worker-vault-subkey/1\0";
const JOURNAL_AAD_DOMAIN: &[u8] = b"cozy-engine-journal/1\0";
const OBJECT_AAD_DOMAIN: &[u8] = b"cozy-engine-obj/1\0";
const RESULT_AAD_DOMAIN: &[u8] = b"cozy-engine-res/1\0";
const PARTIAL_AAD_DOMAIN: &[u8] = b"cozy-engine-part/1\0";

const SUB_JOURNAL: &str = "journal";
const SUB_OBJECTS: &str = "objects";
const SUB_RESULTS: &str = "results";
const SUB_PARTIALS: &str = "partials";

const KEYBAG_FILE: &str = "keybag.json";
const JOURNAL_FILE: &str = "journal.czvb1";

/// Global registry of the active standalone engine's sealed vault manager so `supervise::leave`
/// flushes and zeroizes RAM keys without wiping persistent ciphertext on normal restart.
static ACTIVE_VAULT: Mutex<Option<Arc<SealedVaultManager>>> = Mutex::new(None);

tokio::task_local! {
    static TASK_VAULT_SCOPE: String;
}

thread_local! {
    static THREAD_VAULT_SCOPE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Validates a vault scope identifier (`__rental__` or `project:<1..=96 safe ASCII chars>`).
pub(crate) fn validate_scope_id(scope: &str) -> Result<(), &'static str> {
    if scope == RENTAL_SCOPE {
        return Ok(());
    }
    let Some(rest) = scope.strip_prefix("project:") else {
        return Err("vault scope must be '__rental__' or 'project:<opaque_id>'");
    };
    if rest.is_empty()
        || rest.len() > 96
        || !rest
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("invalid project vault scope identifier");
    }
    Ok(())
}

/// Returns the explicitly selected vault scope on the current task or thread, if any.
pub(crate) fn current_scope() -> Option<String> {
    if let Ok(scope) = TASK_VAULT_SCOPE.try_with(|s| s.clone()) {
        return Some(scope);
    }
    THREAD_VAULT_SCOPE.with(|cell| cell.borrow().clone())
}

/// Returns the active vault scope (`current_scope()` or `__rental__`).
pub(crate) fn active_scope() -> String {
    current_scope().unwrap_or_else(|| RENTAL_SCOPE.to_owned())
}

/// Runs an async future with `scope` bound as the active task-local vault scope.
pub(crate) async fn in_scope<F: Future>(scope: String, fut: F) -> F::Output {
    TASK_VAULT_SCOPE.scope(scope, fut).await
}

/// Runs synchronous closure `f` with `scope` bound as the thread-local vault scope.
pub(crate) fn within_scope<R>(scope: Option<String>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            THREAD_VAULT_SCOPE.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
    let prev = THREAD_VAULT_SCOPE.with(|cell| cell.borrow_mut().replace(scope.unwrap_or_else(|| RENTAL_SCOPE.to_owned())));
    let _guard = Restore(prev);
    f()
}

/// Runs synchronous closure `f` with an explicit optional scope (leaving `None` as unset/default).
pub(crate) fn within_optional_scope<R>(scope: Option<String>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            THREAD_VAULT_SCOPE.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
    let prev = THREAD_VAULT_SCOPE.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), scope));
    let _guard = Restore(prev);
    f()
}

/// Structured I/O error payload indicating that a requested vault scope is currently locked.
#[derive(Clone, Debug)]
pub(crate) struct VaultLockedError {
    pub scope: String,
    pub client_key_only: bool,
}

impl fmt::Display for VaultLockedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.scope == RENTAL_SCOPE {
            write!(f, "machine encrypted vault is locked")
        } else {
            write!(f, "project encrypted vault scope {} is locked", self.scope)
        }
    }
}

impl std::error::Error for VaultLockedError {}

pub(crate) fn locked_io_error(scope: &str, client_key_only: bool) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        VaultLockedError {
            scope: scope.to_owned(),
            client_key_only,
        },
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
    Busy,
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

fn slot_to_wire(slot: &WrappedSlot) -> VaultWrappedSlot {
    VaultWrappedSlot {
        algorithm: slot.algorithm.clone(),
        key_id: slot.key_id.clone(),
        kem_ct_b64: slot.kem_ct_b64.clone(),
        nonce_b64: slot.nonce_b64.clone(),
        wrapped_b64: slot.wrapped_b64.clone(),
    }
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
    pub journal: Mutex<Journal>,
}

impl UnlockedScope {
    fn open_or_create(dir: PathBuf, scope_id: String, key: BlobKey) -> io::Result<Arc<Self>> {
        let sealed_dir = dir.join("sealed");
        let results_dir = dir.join("results");
        let partials_dir = dir.join("partials");
        for sub in [&dir, &sealed_dir, &results_dir, &partials_dir] {
            create_private_dir(sub)?;
        }
        let journal_path = dir.join(JOURNAL_FILE);
        let mut journal = if journal_path.is_file() {
            let jkey = derive_subkey(key.as_bytes(), &scope_id, SUB_JOURNAL)?;
            let file = File::open(&journal_path)?;
            let mut plaintext = Zeroizing::new(Vec::new());
            open_stream(
                &jkey,
                BlobAadContext {
                    domain: JOURNAL_AAD_DOMAIN,
                    scope: &scope_id,
                    generation: 1,
                    blob_id: SUB_JOURNAL,
                },
                file,
                &mut *plaintext,
            )
            .map_err(vault_io_error)?;
            Journal::open_from_serialized(&plaintext)?
        } else {
            Journal::open_sealed_memory()?
        };
        journal.forget_lists()?;
        journal.interrupt_preparations()?;
        let scope = Arc::new(Self {
            scope_id,
            dir,
            sealed_dir,
            results_dir,
            partials_dir,
            key,
            journal: Mutex::new(journal),
        });
        if !journal_path.is_file() {
            let mut j = scope.journal.lock().unwrap();
            scope.flush_journal(&mut j)?;
        }
        Ok(scope)
    }

    pub(crate) fn master_key(&self) -> &[u8; 32] {
        self.key.as_bytes()
    }

    pub(crate) fn subkey(&self, subscope: &str) -> io::Result<BlobKey> {
        derive_subkey(self.key.as_bytes(), &self.scope_id, subscope)
    }

    /// HMAC-SHA256 filename on disk for object `sha256` (zero plaintext hashes in `ls`).
    pub(crate) fn object_path(&self, sha256: &str) -> PathBuf {
        let name = hmac_blob_name(self.key.as_bytes(), &format!("obj:{sha256}"));
        self.sealed_dir.join(name)
    }

    /// HMAC-SHA256 filename on disk for result artifact `(run_id, index)`.
    pub(crate) fn result_filename(&self, run_id: &str, index: usize) -> String {
        hmac_blob_name(self.key.as_bytes(), &format!("res:{run_id}:{index}"))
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

    /// Atomically serializes the in-memory SQLite database via `rusqlite::serialize` and seals it
    /// to `<scope_dir>/journal.czvb1` (`0o600`) with `sync_all()` + atomic rename.
    pub(crate) fn flush_journal(&self, journal: &mut Journal) -> io::Result<()> {
        let serialized = journal.serialize_db()?;
        let jkey = self.subkey(SUB_JOURNAL)?;
        let tmp = self
            .dir
            .join(format!(".journal.tmp-{}", &crate::uuid::simple()[..16]));
        let write_res = (|| -> io::Result<()> {
            let mut file = create_private_file(&tmp)?;
            seal_stream(
                &jkey,
                BlobAadContext {
                    domain: JOURNAL_AAD_DOMAIN,
                    scope: &self.scope_id,
                    generation: 1,
                    blob_id: SUB_JOURNAL,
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

    /// Starts a streaming single-pass `CZVB1` write into `sealed/.tmp-*` (`0o600`).
    pub(crate) fn begin_object_seal(
        self: &Arc<Self>,
        sha256: &str,
    ) -> io::Result<PendingScopeObject> {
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
    pub(crate) fn seal_result_stream(
        &self,
        run_id: &str,
        index: usize,
        mut src: impl Read,
    ) -> io::Result<(String, u64, String)> {
        let key = self.subkey(SUB_RESULTS)?;
        create_private_dir(&self.results_dir)?;
        let tmp = self
            .results_dir
            .join(format!(".pending-{}", &crate::uuid::simple()[..16]));
        let file = create_private_file(&tmp)?;
        let blob_id = format!("{run_id}:{index}");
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
        Ok((digest, plaintext_len, format!("results/{filename}")))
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
        let blob_id = format!("{run_id}:{index}");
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

    pub(crate) fn held(&self) -> Vec<(u64, u64)> {
        self.state.lock().unwrap().ranges.clone()
    }

    pub(crate) fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<u64> {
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
    /// Maps Ed25519 actor ID -> ML-KEM-1024 key_id registered by that actor for revocation pruning.
    actor_kem_ids: HashMap<String, String>,
    /// Actors that have cryptographically proven possession of `K_scope` via `unlock_scope`.
    /// Enforced for `client_key_only` project scopes so another device authenticated to the same
    /// worker CANNOT piggyback on an already-unlocked project scope without its own proof of
    /// `ProjectSecret` (cleared immediately on `lock_scope` / restart).
    authorized_actors: HashSet<String>,
}

struct ScopeEntry {
    dir: PathBuf,
    state: Mutex<ScopeEntryState>,
}

/// Manages all encrypted worker vault scopes under `<engine_root>/vault-scopes/` plus a private
/// ephemeral scratch directory for transient per-run working files.
pub(crate) struct SealedVaultManager {
    vault_root: PathBuf,
    scratch_root: PathBuf,
    store: Arc<crate::storage::Store>,
    scopes: RwLock<HashMap<String, Arc<ScopeEntry>>>,
    register_global: bool,
}

impl SealedVaultManager {
    /// Opens or initializes the sealed worker vault manager under `engine_root`.
    ///
    /// - Existing scopes on disk (with `keybag.json`) are loaded in **locked** state (zero key
    ///   bytes or SQLite connections in RAM) so restarts require authorized client unlock.
    /// - On a brand-new boot (no `__rental__` `keybag.json` on disk yet), generates a fresh
    ///   `K_rental`, saves `keybag.json` (`client_key_only: false`), and starts `__rental__`
    ///   unlocked.
    pub(crate) fn open(engine_root: &Path, register_global: bool) -> io::Result<Arc<Self>> {
        fs::create_dir_all(engine_root)?;
        platform::durable::set_mode(engine_root, 0o700)?;
        Journal::remove_stale_disk_files(engine_root);

        let vault_root = engine_root.join("vault-scopes");
        let scratch_root = engine_root.join("scratch-ephemeral");
        create_private_dir(&vault_root)?;
        // Clean transient scratch dirs from any prior process (never touches `vault-scopes/`!).
        let _ = fs::remove_dir_all(&scratch_root);
        for sub in ["staging", "results", "scratch", "tmp", "executors", "objects"] {
            create_private_dir(&scratch_root.join(sub))?;
        }
        let store = crate::storage::open(&scratch_root.join("objects"))?;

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
                        let scope_id = keybag.scope_id.clone();
                        loaded_scopes.insert(
                            scope_id,
                            Arc::new(ScopeEntry {
                                dir,
                                state: Mutex::new(ScopeEntryState {
                                    keybag,
                                    unlocked: None,
                                    actor_kem_ids: HashMap::new(),
                                    authorized_actors: HashSet::new(),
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

        // Fresh boot (no prior `__rental__/keybag.json` on disk): generate fresh `K_rental` and
        // start unlocked so first-boot requests work seamlessly and register device KEM keys.
        if !loaded_scopes.contains_key(RENTAL_SCOPE) {
            let dir = vault_root.join(scope_dir_hash(RENTAL_SCOPE));
            create_private_dir(&dir)?;
            let key = BlobKey::generate().map_err(vault_io_error)?;
            let keybag = WorkerKeybag::new(RENTAL_SCOPE, key.as_bytes(), false);
            keybag.save(&dir.join(KEYBAG_FILE)).map_err(vault_io_error)?;
            let unlocked = UnlockedScope::open_or_create(dir.clone(), RENTAL_SCOPE.to_owned(), key)?;
            loaded_scopes.insert(
                RENTAL_SCOPE.to_owned(),
                Arc::new(ScopeEntry {
                    dir,
                    state: Mutex::new(ScopeEntryState {
                        keybag,
                        unlocked: Some(unlocked),
                        actor_kem_ids: HashMap::new(),
                        authorized_actors: HashSet::new(),
                    }),
                }),
            );
        }

        let manager = Arc::new(Self {
            vault_root,
            scratch_root,
            store,
            scopes: RwLock::new(loaded_scopes),
            register_global,
        });
        if register_global {
            *ACTIVE_VAULT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&manager));
        }
        Ok(manager)
    }

    pub(crate) fn vault_root(&self) -> &Path {
        &self.vault_root
    }

    pub(crate) fn scratch_root(&self) -> &Path {
        &self.scratch_root
    }

    pub(crate) fn store(&self) -> &Arc<crate::storage::Store> {
        &self.store
    }

    /// Returns whether the default `__rental__` scope is currently locked.
    pub(crate) fn is_rental_locked(&self) -> bool {
        self.is_scope_locked(RENTAL_SCOPE)
    }

    /// Returns whether `scope_id` is locked (or not yet unlocked).
    pub(crate) fn is_scope_locked(&self, scope_id: &str) -> bool {
        let scopes = self.scopes.read().unwrap();
        let Some(entry) = scopes.get(scope_id) else {
            return true;
        };
        let locked = entry.state.lock().unwrap().unlocked.is_none();
        locked
    }

    /// Returns whether `actor_id` is allowed to access `scope_id` right now:
    /// - The scope MUST be unlocked.
    /// - If `client_key_only == true` (a `ProjectSecret`-bound project vault), `actor_id` MUST
    ///   have proven possession of `K_proj_remote` via `unlock_scope` since the last lock/restart.
    pub(crate) fn is_scope_accessible(&self, scope_id: &str, actor_id: &str) -> bool {
        let scopes = self.scopes.read().unwrap();
        let Some(entry) = scopes.get(scope_id) else {
            return false;
        };
        let state = entry.state.lock().unwrap();
        if state.unlocked.is_none() {
            return false;
        }
        if state.keybag.client_key_only {
            return !actor_id.is_empty() && state.authorized_actors.contains(actor_id);
        }
        true
    }

    /// Returns whether the currently active scope is a `client_key_only` project vault.
    pub(crate) fn is_active_scope_client_key_only(&self) -> bool {
        let scope_id = active_scope();
        let scopes = self.scopes.read().unwrap();
        let Some(entry) = scopes.get(&scope_id) else {
            return false;
        };
        let is_client_only = entry.state.lock().unwrap().keybag.client_key_only;
        is_client_only
    }

    /// Returns the `UnlockedScope` handle for `scope_id`, or a typed `VaultLockedError` io::Error.
    pub(crate) fn unlocked_scope(&self, scope_id: &str) -> io::Result<Arc<UnlockedScope>> {
        let scopes = self.scopes.read().unwrap();
        let Some(entry) = scopes.get(scope_id) else {
            return Err(locked_io_error(scope_id, scope_id != RENTAL_SCOPE));
        };
        let state = entry.state.lock().unwrap();
        match &state.unlocked {
            Some(unlocked) => Ok(Arc::clone(unlocked)),
            None => Err(locked_io_error(scope_id, state.keybag.client_key_only)),
        }
    }

    /// Returns the `UnlockedScope` handle for the currently active task/thread scope.
    pub(crate) fn active_unlocked(&self) -> io::Result<Arc<UnlockedScope>> {
        self.unlocked_scope(&active_scope())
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

    /// Returns lock/unlock status for every known scope, attaching the caller's ML-KEM-1024
    /// wrapped slot ONLY for non-`client_key_only` scopes where the caller is registered.
    pub(crate) fn scope_statuses(&self, caller_kem_key_id: Option<&str>) -> Vec<VaultScopeStatus> {
        let scopes = self.scopes.read().unwrap();
        let mut out: Vec<VaultScopeStatus> = scopes
            .values()
            .map(|entry| {
                let state = entry.state.lock().unwrap();
                let slot = caller_kem_key_id
                    .and_then(|kid| state.keybag.slot_for_key_id(kid))
                    .map(slot_to_wire);
                VaultScopeStatus {
                    scope: state.keybag.scope_id.clone(),
                    locked: state.unlocked.is_none(),
                    client_key_only: state.keybag.client_key_only,
                    slot,
                }
            })
            .collect();
        out.sort_by(|a, b| a.scope.cmp(&b.scope));
        out
    }

    /// Returns `(client_key_only, caller_slot)` for `scope_id` (used when building `423 Locked`).
    pub(crate) fn locked_slot_info(
        &self,
        scope_id: &str,
        caller_kem_key_id: Option<&str>,
    ) -> (bool, Option<VaultWrappedSlot>) {
        let scopes = self.scopes.read().unwrap();
        let Some(entry) = scopes.get(scope_id) else {
            return (scope_id != RENTAL_SCOPE, None);
        };
        let state = entry.state.lock().unwrap();
        let slot = caller_kem_key_id
            .and_then(|kid| state.keybag.slot_for_key_id(kid))
            .map(slot_to_wire);
        (state.keybag.client_key_only, slot)
    }

    /// Registers an authorized client's ML-KEM-1024 public key in `scope_id`'s keybag.
    ///
    /// Strictly a no-op (returns `Ok(false)`) when `client_key_only == true` or when the scope is
    /// currently locked.
    pub(crate) fn register_recipient(
        &self,
        scope_id: &str,
        actor_id: &str,
        kem_pk: &[u8],
    ) -> io::Result<bool> {
        let entry = {
            let scopes = self.scopes.read().unwrap();
            scopes.get(scope_id).cloned()
        };
        let Some(entry) = entry else {
            return Ok(false);
        };
        let mut state = entry.state.lock().unwrap();
        if state.keybag.client_key_only {
            return Ok(false);
        }
        let Some(unlocked) = state.unlocked.as_ref() else {
            return Ok(false);
        };
        let key_bytes = *unlocked.master_key();
        let added = state
            .keybag
            .add_recipient(&key_bytes, kem_pk)
            .map_err(vault_io_error)?;
        let key_id = mlkem1024_key_id(kem_pk);
        if !actor_id.is_empty() {
            state.actor_kem_ids.insert(actor_id.to_owned(), key_id);
        }
        if added {
            state
                .keybag
                .save(&entry.dir.join(KEYBAG_FILE))
                .map_err(vault_io_error)?;
        }
        Ok(added)
    }

    /// Prunes ML-KEM-1024 slots belonging to Ed25519 actors no longer in `allowed_actor_ids`.
    pub(crate) fn prune_revoked_actors(&self, allowed_actor_ids: &HashSet<String>) {
        let entry = {
            let scopes = self.scopes.read().unwrap();
            scopes.get(RENTAL_SCOPE).cloned()
        };
        let Some(entry) = entry else {
            return;
        };
        let mut state = entry.state.lock().unwrap();
        if state.keybag.client_key_only || state.actor_kem_ids.is_empty() {
            return;
        }
        let revoked_kids: Vec<String> = state
            .actor_kem_ids
            .iter()
            .filter(|(actor, _)| !allowed_actor_ids.contains(*actor))
            .map(|(_, kid)| kid.clone())
            .collect();
        state
            .actor_kem_ids
            .retain(|actor, _| allowed_actor_ids.contains(actor));
        let mut changed = false;
        for kid in revoked_kids {
            // Only remove if no other still-authorized actor shares the same KEM key_id.
            if !state.actor_kem_ids.values().any(|other| other == &kid) {
                changed |= state.keybag.remove_recipient(&kid);
            }
        }
        if changed {
            if let Err(err) = state.keybag.save(&entry.dir.join(KEYBAG_FILE)) {
                tracing::warn!("failed updating worker keybag after actor revocation: {err}");
            }
        }
    }

    /// Unlocks an existing scope (verifying `key_bytes` against `keybag.key_check_mac` in constant
    /// time) or initializes a new scope (e.g., first unlock of `project:<opaque_id>`).
    pub(crate) fn unlock_scope(
        &self,
        scope_id: &str,
        key_bytes: [u8; 32],
        client_key_only: bool,
        actor_id: &str,
        caller_kem_pk: Option<&[u8]>,
    ) -> Result<VaultScopeResponse, UnlockError> {
        if let Err(msg) = validate_scope_id(scope_id) {
            return Err(UnlockError::InvalidScope(msg));
        }
        let existing = {
            let scopes = self.scopes.read().unwrap();
            scopes.get(scope_id).cloned()
        };
        if let Some(entry) = existing {
            let mut state = entry.state.lock().unwrap();
            if !state.keybag.verify_key(&key_bytes) {
                return Err(UnlockError::InvalidKey);
            }
            if state.unlocked.is_none() {
                let unlocked = UnlockedScope::open_or_create(
                    entry.dir.clone(),
                    scope_id.to_owned(),
                    BlobKey::from_bytes(key_bytes),
                )
                .map_err(UnlockError::Io)?;
                state.unlocked = Some(unlocked);
            }
            if !actor_id.is_empty() {
                state.authorized_actors.insert(actor_id.to_owned());
            }
            if !state.keybag.client_key_only {
                if let Some(pk) = caller_kem_pk {
                    if let Ok(added) = state.keybag.add_recipient(&key_bytes, pk) {
                        if !actor_id.is_empty() {
                            state
                                .actor_kem_ids
                                .insert(actor_id.to_owned(), mlkem1024_key_id(pk));
                        }
                        if added {
                            let _ = state.keybag.save(&entry.dir.join(KEYBAG_FILE));
                        }
                    }
                }
            }
            return Ok(VaultScopeResponse {
                scope: scope_id.to_owned(),
                locked: false,
                client_key_only: state.keybag.client_key_only,
            });
        }

        // First-time creation of a new scope (e.g. `project:<opaque_id>`).
        let effective_client_key_only = if scope_id == RENTAL_SCOPE {
            client_key_only
        } else {
            // Per-project scopes are ALWAYS client-key-only unless explicitly created otherwise,
            // and never wrap to device keys when `client_key_only` is requested.
            client_key_only || scope_id.starts_with("project:")
        };
        let dir = self.vault_root.join(scope_dir_hash(scope_id));
        create_private_dir(&dir).map_err(UnlockError::Io)?;
        let mut keybag = WorkerKeybag::new(scope_id, &key_bytes, effective_client_key_only);
        let mut actor_kem_ids = HashMap::new();
        if !effective_client_key_only {
            if let Some(pk) = caller_kem_pk {
                if keybag.add_recipient(&key_bytes, pk).is_ok() && !actor_id.is_empty() {
                    actor_kem_ids.insert(actor_id.to_owned(), mlkem1024_key_id(pk));
                }
            }
        }
        keybag
            .save(&dir.join(KEYBAG_FILE))
            .map_err(|e| UnlockError::Io(vault_io_error(e)))?;
        let unlocked = UnlockedScope::open_or_create(
            dir.clone(),
            scope_id.to_owned(),
            BlobKey::from_bytes(key_bytes),
        )
        .map_err(UnlockError::Io)?;
        let mut authorized_actors = HashSet::new();
        if !actor_id.is_empty() {
            authorized_actors.insert(actor_id.to_owned());
        }
        let entry = Arc::new(ScopeEntry {
            dir,
            state: Mutex::new(ScopeEntryState {
                keybag,
                unlocked: Some(unlocked),
                actor_kem_ids,
                authorized_actors,
            }),
        });
        self.scopes
            .write()
            .unwrap()
            .insert(scope_id.to_owned(), entry);
        Ok(VaultScopeResponse {
            scope: scope_id.to_owned(),
            locked: false,
            client_key_only: effective_client_key_only,
        })
    }

    /// Locks `scope_id`: refuses with `LockError::Busy` if any run in that scope is still
    /// non-terminal; otherwise flushes `journal.czvb1`, drops the in-memory SQLite `Connection`,
    /// and zeroizes `K_scope` from worker RAM while preserving ciphertext + `keybag.json` on disk.
    pub(crate) fn lock_scope(&self, scope_id: &str) -> Result<VaultScopeResponse, LockError> {
        if let Err(msg) = validate_scope_id(scope_id) {
            return Err(LockError::InvalidScope(msg));
        }
        let entry = {
            let scopes = self.scopes.read().unwrap();
            scopes.get(scope_id).cloned()
        };
        let Some(entry) = entry else {
            return Err(LockError::NotFound);
        };
        let mut state = entry.state.lock().unwrap();
        let client_key_only = state.keybag.client_key_only;
        if let Some(unlocked) = state.unlocked.as_ref() {
            let mut journal = unlocked.journal.lock().unwrap();
            if journal.has_nonterminal_runs().map_err(LockError::Io)? {
                return Err(LockError::Busy);
            }
            unlocked.flush_journal(&mut journal).map_err(LockError::Io)?;
            drop(journal);
            state.unlocked = None;
            state.authorized_actors.clear();
        }
        Ok(VaultScopeResponse {
            scope: scope_id.to_owned(),
            locked: true,
            client_key_only,
        })
    }

    /// Gracefully flushes all unlocked scopes to `journal.czvb1` and drops/zeroizes every RAM
    /// key and SQLite connection while PRESERVING encrypted ciphertext + `keybag.json` on disk
    /// for restart recovery.
    pub(crate) fn flush_and_lock_all(&self) {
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
                if let Ok(mut journal) = unlocked.journal.lock() {
                    if let Err(err) = unlocked.flush_journal(&mut journal) {
                        tracing::warn!(
                            scope = %unlocked.scope_id,
                            "failed flushing sealed journal on shutdown: {err}"
                        );
                    }
                }
            }
        }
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

    /// True rental teardown: immediately drops and zeroizes every key in RAM, THEN deletes
    /// `<engine_root>/vault-scopes/` and `<engine_root>/scratch-ephemeral/` from disk.
    pub(crate) fn wipe_all(&self) {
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
            // Drop unlocked scope BEFORE unlinking files (instant crypto-shredding).
            state.unlocked = None;
        }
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
    }
}

/// Removes only stale temporary upload/journal fragments (`.tmp-*`, `.journal.tmp-*`, `.pending-*`,
/// `.partial-*`) inside a persisted scope directory without touching `keybag.json`,
/// `journal.czvb1`, `sealed/` objects, or `results/` artifacts.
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
        MlKem1024Keypair, unwrap_key_mlkem1024, worker_scope_id_from_raw, worker_vault_key_from_raw,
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
    fn sealed_journal_and_hmac_objects_survive_restart_and_lock_zeroizes_ram() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("engine");

        let kem_a = MlKem1024Keypair::generate().unwrap();
        let kem_b = MlKem1024Keypair::generate().unwrap();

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
            let mgr = SealedVaultManager::open(&root, false).unwrap();
            assert!(!mgr.is_rental_locked());
            assert!(mgr.register_recipient(RENTAL_SCOPE, "actor-a", kem_a.public_key()).unwrap());
            assert!(mgr.register_recipient(RENTAL_SCOPE, "actor-b", kem_b.public_key()).unwrap());

            let scope = mgr.unlocked_scope(RENTAL_SCOPE).unwrap();
            scope.seal_object(&input_obj, input_canary).unwrap();
            let (_, len, rel) = scope
                .seal_result_stream("exec-1", 0, Cursor::new(result_canary))
                .unwrap();
            assert_eq!(len, result_canary.len() as u64);
            result_rel = rel;
            {
                let mut j = scope.journal.lock().unwrap();
                j.bind_object("actor-a", &input_obj).unwrap();
                let spec = format!(r#"{{"prompt":"{}"}}"#, std::str::from_utf8(prompt_canary).unwrap());
                let accepted = j
                    .accept_runs(
                        "actor-a",
                        vec![crate::journal::Accepting {
                            id: "run-persist-1",
                            digest: "sha256:run-persist-1",
                            invocation: crate::journal::Invocation::default(),
                            objects: std::slice::from_ref(&input_obj),
                            spec: spec.as_bytes(),
                        }],
                        false,
                    )
                    .unwrap();
                assert_eq!(accepted.len(), 1);
                j.mark_outputs_saved(
                    "actor-a",
                    &[(input_hex.clone(), "run-persist-1".into(), "image".into())],
                    1_700_000_000_000,
                )
                .unwrap();
                scope.flush_journal(&mut j).unwrap();
            }
        } // Drop flushes journal.czvb1 and zeroizes RAM keys while preserving ciphertext on disk!

        // Full disk audit: zero plaintext prompt/input/output bytes, zero raw sha256 filenames,
        // zero plaintext SQLite/WAL/SHM files!
        assert!(scan_dir_for_bytes(&root, prompt_canary).is_empty());
        assert!(scan_dir_for_bytes(&root, input_canary).is_empty());
        assert!(scan_dir_for_bytes(&root, result_canary).is_empty());
        assert!(scan_dir_filenames(&root, &input_hex).is_empty());
        assert!(scan_dir_filenames(&root, ".sqlite3").is_empty());
        assert!(scan_dir_filenames(&root, "-wal").is_empty());
        assert!(scan_dir_filenames(&root, "-shm").is_empty());

        // Simulated engine restart: boots LOCKED because keybag.json exists on disk!
        let mgr2 = SealedVaultManager::open(&root, false).unwrap();
        assert!(mgr2.is_rental_locked());
        assert!(mgr2.unlocked_scope(RENTAL_SCOPE).is_err());

        // Client B fetches its ML-KEM-1024 wrapped slot, decapsulates K_rental, and unlocks!
        let statuses = mgr2.scope_statuses(Some(&kem_b.key_id()));
        let rental_status = statuses
            .iter()
            .find(|s| s.scope == RENTAL_SCOPE)
            .expect("rental scope status");
        assert!(rental_status.locked);
        assert!(!rental_status.client_key_only);
        let wire_slot = rental_status.slot.as_ref().expect("slot for device B");
        let wrapped = WrappedSlot {
            algorithm: wire_slot.algorithm.clone(),
            key_id: wire_slot.key_id.clone(),
            kem_ct_b64: wire_slot.kem_ct_b64.clone(),
            nonce_b64: wire_slot.nonce_b64.clone(),
            wrapped_b64: wire_slot.wrapped_b64.clone(),
        };
        let aad = WorkerKeybag::wrap_aad(RENTAL_SCOPE);
        let recovered = unwrap_key_mlkem1024(&wrapped, kem_b.secret_key(), kem_b.public_key(), &aad)
            .expect("ML-KEM-1024 unwrap by device B");

        mgr2.unlock_scope(RENTAL_SCOPE, *recovered, false, "actor-b", Some(kem_b.public_key()))
            .expect("unlock with recovered K_rental");
        assert!(!mgr2.is_rental_locked());

        let scope2 = mgr2.unlocked_scope(RENTAL_SCOPE).unwrap();
        assert_eq!(scope2.open_object(&input_obj).unwrap(), input_canary);
        let mut result_buf = Vec::new();
        let res_file = File::open(scope2.result_path(&result_rel)).unwrap();
        scope2
            .open_result_part(res_file, "exec-1", 0, result_canary.len() as u64)
            .unwrap()
            .read_to_end(&mut result_buf)
            .unwrap();
        assert_eq!(result_buf, result_canary);
        let (has_run, is_saved) = {
            let j = scope2.journal.lock().unwrap();
            let run = j.get_public(Some("actor-a"), "run-persist-1").is_ok();
            let saved = j.is_output_saved(&input_hex).unwrap();
            (run, saved)
        };
        assert!(has_run, "persisted run record must survive restart in journal.czvb1");
        assert!(is_saved, "saved output mark must survive restart in journal.czvb1");
    }

    #[test]
    fn project_secret_scope_enforces_strict_cryptographic_firewall() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("engine");
        let mgr = SealedVaultManager::open(&root, false).unwrap();

        let kem_a = MlKem1024Keypair::generate().unwrap();
        let secret_1 = [0x11u8; 32];
        let secret_2 = [0x22u8; 32];
        let scope_1 = worker_scope_id_from_raw(&secret_1, "project-alpha", 1).unwrap();
        let key_1 = worker_vault_key_from_raw(&secret_1, &scope_1).unwrap();
        let scope_2 = worker_scope_id_from_raw(&secret_2, "project-beta", 1).unwrap();
        let key_2 = worker_vault_key_from_raw(&secret_2, &scope_2).unwrap();

        mgr.unlock_scope(&scope_1, *key_1.as_bytes(), true, "actor-a", Some(kem_a.public_key()))
            .unwrap();
        mgr.unlock_scope(&scope_2, *key_2.as_bytes(), true, "actor-a", Some(kem_a.public_key()))
            .unwrap();

        // Even if someone calls register_recipient on a client_key_only scope, slots MUST stay empty!
        assert!(!mgr.register_recipient(&scope_2, "actor-a", kem_a.public_key()).unwrap());
        let statuses = mgr.scope_statuses(Some(&kem_a.key_id()));
        let s2 = statuses.iter().find(|s| s.scope == scope_2).unwrap();
        assert!(s2.client_key_only);
        assert!(s2.slot.is_none(), "client_key_only scope must NEVER wrap key to device KEM");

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

        mgr.lock_scope(&scope_2).unwrap();
        assert!(mgr.is_scope_locked(&scope_2));
        assert!(!mgr.is_scope_accessible(&scope_2, "actor-a"));
        // Scope 1 keeps working unaffected!
        assert!(mgr.is_scope_accessible(&scope_1, "actor-a"));

        // Wrong key (Project 1's key) is rejected with InvalidKey!
        assert!(matches!(
            mgr.unlock_scope(&scope_2, *key_1.as_bytes(), true, "actor-a", None),
            Err(UnlockError::InvalidKey)
        ));

        // Zero plaintext bytes or raw sha256 filenames anywhere on disk.
        assert!(scan_dir_for_bytes(&root, p2_canary).is_empty());
        assert!(scan_dir_filenames(&root, &p2_hex).is_empty());

        // Client B (different actor) with Project 2's secret unlocks scope_2 and reads exact data!
        let key_2_client_b = worker_vault_key_from_raw(&secret_2, &scope_2).unwrap();
        mgr.unlock_scope(&scope_2, *key_2_client_b.as_bytes(), true, "actor-b", None)
            .unwrap();
        assert!(mgr.is_scope_accessible(&scope_2, "actor-b"));
        assert!(!mgr.is_scope_accessible(&scope_2, "actor-a"));
        assert_eq!(
            mgr.unlocked_scope(&scope_2).unwrap().open_object(&p2_obj).unwrap(),
            p2_canary
        );
    }
}
