//! Ephemeral run-data custody and encrypted-at-rest worker object storage (`CZVB1`).
//!
//! Public model weights stay in the persistent TensorFS cache store, while per-run data
//! (staging spools, results, scratch directories, executor logs, child `TMPDIR`/`TEMP`/`TMP`, and
//! the run-objects store) are routed into a private `0o700` per-process ephemeral root:
//!
//! - On Linux in `--rental` zero-trace mode, prefers `/dev/shm/cozy-run-<pid>-<rand>` when
//!   `/dev/shm` is a writable `tmpfs` or `ramfs` mount, keeping all run data strictly in RAM.
//! - Otherwise (non-tmpfs fallback or opt-in `machine.encrypt_objects = "ephemeral"`), stores
//!   run objects and results under `<engine_root>/ephemeral-<pid>-<rand>/sealed` encrypted in
//!   streaming 64 KiB `CZVB1` AEAD frames (`project_vault::blob`) keyed by an in-memory
//!   [`EphemeralKeyRing`] with HKDF per-(epoch, scope) subkeys.
//! - On shutdown, rental release, wipe, or drop, [`EphemeralKeyRing::shred_all`] drops and
//!   zeroizes all key slots BEFORE unlinking files, providing instant cryptographic erasure.
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, RwLock},
};

use aws_lc_rs::hkdf;
use platform::durable::FileAt;
use project_vault::blob::{
    BLOB_CHUNK_BYTES, BLOB_MAGIC, BlobAadContext, BlobKey, ChunkedEncryptingWriter,
    DecryptingFileReader, MIN_SEALED_BYTES,
};
use sha2::Digest as _;
use tensorfs::{format::ObjectRef, sha256};
use zeroize::Zeroizing;

#[cfg(target_os = "linux")]
const SHM_PREFIX: &str = "cozy-run-";
const FALLBACK_PREFIX: &str = "ephemeral-";

const EPHEMERAL_HKDF_INFO: &[u8] = b"cozy-engine-ephemeral-v1\0";
const OBJECT_AAD_DOMAIN: &[u8] = b"cozy-engine-obj/1\0";
const RESULT_AAD_DOMAIN: &[u8] = b"cozy-engine-res/1\0";
const PARTIAL_AAD_DOMAIN: &[u8] = b"cozy-engine-part/1\0";
const SCOPE_OBJECTS: &str = "objects";
const SCOPE_RESULTS: &str = "results";
const SCOPE_PARTIALS: &str = "partials";

/// Global record of the active standalone engine's ephemeral root and key ring so
/// `supervise::leave` (which calls `std::process::exit` without running `Drop`) can shred keys
/// and wipe the root before exiting.
static ACTIVE_ROOT: Mutex<Option<(PathBuf, Option<Arc<EphemeralKeyRing>>)>> = Mutex::new(None);

/// An output or object byte part: either an open file (local plaintext, `/dev/shm` tmpfs, or
/// opaque client-sealed `CZVB1`) or an O(1)-seekable 64 KiB streaming decrypting reader.
pub(crate) enum Part {
    File(File),
    Encrypted(Mutex<DecryptingFileReader>),
}

impl From<File> for Part {
    fn from(file: File) -> Self {
        Self::File(file)
    }
}

impl Part {
    pub(crate) fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        match self {
            Self::File(file) => file.read_exact_at(buf, offset),
            Self::Encrypted(reader) => reader.lock().unwrap().read_exact_at(buf, offset),
        }
    }
}

impl Read for Part {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Encrypted(reader) => reader.lock().unwrap().read(buf),
        }
    }
}

impl Seek for Part {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            Self::File(file) => file.seek(pos),
            Self::Encrypted(reader) => reader.lock().unwrap().seek(pos),
        }
    }
}

struct KeySlot {
    epoch: u64,
    master: Zeroizing<[u8; 32]>,
}

struct KeyRingState {
    next_epoch: u64,
    slots: Vec<KeySlot>,
}

/// In-memory ephemeral key ring with epoch rotation and instant zeroizing crypto-shredding.
pub(crate) struct EphemeralKeyRing {
    state: RwLock<KeyRingState>,
}

impl EphemeralKeyRing {
    /// Generates a new key ring starting at epoch 1 from OS randomness.
    pub(crate) fn generate() -> io::Result<Self> {
        let master = random_master()?;
        Ok(Self {
            state: RwLock::new(KeyRingState {
                next_epoch: 2,
                slots: vec![KeySlot { epoch: 1, master }],
            }),
        })
    }

    /// Returns the active key epoch, or `PermissionDenied` once shredded.
    pub(crate) fn current_epoch(&self) -> io::Result<u64> {
        let state = self.state.read().unwrap();
        state
            .slots
            .last()
            .map(|slot| slot.epoch)
            .ok_or_else(shredded_error)
    }

    /// Derives a scoped 256-bit `BlobKey` for `(epoch, scope)` via HKDF-SHA256.
    pub(crate) fn derive_key(&self, epoch: u64, scope: &str) -> io::Result<BlobKey> {
        let state = self.state.read().unwrap();
        let slot = state
            .slots
            .iter()
            .find(|slot| slot.epoch == epoch)
            .ok_or_else(shredded_error)?;
        derive_scoped_key(&slot.master, epoch, scope)
    }

    /// Returns `(current_epoch, derived_key)` for `scope`.
    pub(crate) fn current_key(&self, scope: &str) -> io::Result<(u64, BlobKey)> {
        let state = self.state.read().unwrap();
        let slot = state.slots.last().ok_or_else(shredded_error)?;
        let key = derive_scoped_key(&slot.master, slot.epoch, scope)?;
        Ok((slot.epoch, key))
    }

    /// Rotates to a fresh epoch master key, dropping and zeroizing all prior epoch slots.
    pub(crate) fn rotate_epoch(&self) -> io::Result<u64> {
        let mut state = self.state.write().unwrap();
        if state.slots.is_empty() {
            return Err(shredded_error());
        }
        let master = random_master()?;
        let epoch = state.next_epoch;
        state.next_epoch = state
            .next_epoch
            .checked_add(1)
            .ok_or_else(|| io::Error::other("ephemeral key epoch exhausted"))?;
        state.slots.clear();
        state.slots.push(KeySlot { epoch, master });
        Ok(epoch)
    }

    /// Immediately drops and zeroizes every key slot in RAM. Any subsequent decryption or sealing
    /// fails with `PermissionDenied` even before sealed files are unlinked from disk.
    pub(crate) fn shred_all(&self) {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.slots.clear();
    }

    /// Whether all key slots have been shredded.
    #[cfg(test)]
    pub(crate) fn is_shredded(&self) -> bool {
        self.state.read().unwrap().slots.is_empty()
    }
}

impl Drop for EphemeralKeyRing {
    fn drop(&mut self) {
        self.shred_all();
    }
}

fn random_master() -> io::Result<Zeroizing<[u8; 32]>> {
    let mut raw = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut *raw)
        .map_err(|err| io::Error::other(format!("OS randomness unavailable: {err}")))?;
    Ok(raw)
}

fn derive_scoped_key(master: &[u8; 32], epoch: u64, scope: &str) -> io::Result<BlobKey> {
    let salt = epoch.to_be_bytes();
    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, &salt).extract(master);
    let info = [EPHEMERAL_HKDF_INFO, scope.as_bytes()];
    let okm = prk
        .expand(&info, hkdf::HKDF_SHA256)
        .map_err(|_| io::Error::other("HKDF key derivation failed"))?;
    let mut out = Zeroizing::new([0u8; 32]);
    okm.fill(&mut *out)
        .map_err(|_| io::Error::other("HKDF key expansion failed"))?;
    Ok(BlobKey::from_bytes(*out))
}

fn shredded_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "ephemeral key ring has been shredded",
    )
}

fn vault_io_error(err: project_vault::Error) -> io::Error {
    match err {
        project_vault::Error::Io(io_err) => io_err,
        other => io::Error::new(io::ErrorKind::InvalidData, other.to_string()),
    }
}

fn create_private_file(path: &Path) -> io::Result<File> {
    platform::durable::Mode::mode(OpenOptions::new().write(true).create_new(true), 0o600).open(path)
}

/// Streaming single-pass encrypted object writer (`sealed/.tmp-*` -> atomic rename to
/// `sealed/<sha256>`). Zero plaintext bytes ever touch disk.
pub(crate) struct PendingSealedObject {
    ephemeral: Arc<EphemeralRoot>,
    sha256: String,
    epoch: u64,
    tmp_path: PathBuf,
    writer: Option<ChunkedEncryptingWriter<File>>,
}

impl PendingSealedObject {
    /// Encrypts and hashes a chunk of plaintext bytes into the pending `CZVB1` temp file.
    pub(crate) fn write_plaintext(&mut self, data: &[u8]) -> io::Result<()> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| io::Error::other("sealed object writer already finished"))?;
        writer.write_plaintext(data).map_err(vault_io_error)
    }

    /// Finalizes the `CZVB1` stream, verifies SHA-256 and length against `expect`, atomically
    /// renames the temp file to `sealed/<sha256>`, and records the sealing epoch.
    pub(crate) fn finish(mut self, expect: Option<&ObjectRef>) -> io::Result<ObjectRef> {
        let writer = self
            .writer
            .take()
            .ok_or_else(|| io::Error::other("sealed object writer already finished"))?;
        let sealed = writer.finish().map_err(vault_io_error)?;
        let sha256_hex = sealed.sha256_hex();
        let plaintext_len = sealed.plaintext_len;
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
        let dest = self.ephemeral.sealed_path(&actual.sha256);
        if dest.is_file() {
            let _ = fs::remove_file(&self.tmp_path);
        } else {
            fs::rename(&self.tmp_path, &dest)?;
            self.ephemeral.record_object_epoch(&actual.sha256, self.epoch);
        }
        // Remove any stray plaintext blob in the fallback TensorFS objects store.
        if let Ok(plain) = self.ephemeral.store.path(&actual) {
            let _ = fs::remove_file(plain);
        }
        Ok(actual)
    }
}

impl Drop for PendingSealedObject {
    fn drop(&mut self) {
        if self.writer.take().is_some() {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

/// Streaming single-pass writer for opaque client-sealed `CZVB1` blobs (`Cozy-Sealed: czvb1`).
/// Verifies `CZVB1` header magic, minimum frame size, and wire SHA-256 without double-encrypting.
pub(crate) struct PendingClientSealed {
    ephemeral: Arc<EphemeralRoot>,
    sha256: String,
    expected_len: u64,
    tmp_path: PathBuf,
    file: Option<File>,
    hasher: sha2::Sha256,
    written: u64,
    magic_buf: Vec<u8>,
}

impl PendingClientSealed {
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
        use sha2::Digest as _;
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
        let dest = self.ephemeral.sealed_path(&self.sha256);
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

impl Drop for PendingClientSealed {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

struct EncryptedSegment {
    offset: u64,
    length: u64,
    path: PathBuf,
    epoch: u64,
    blob_id: String,
}

/// Encrypted ranged partial upload: every written byte range is encrypted directly into a
/// `0o600` `CZVB1` segment file on disk with zero plaintext spill, and [`Self::settle`]
/// stream-decrypts segments directly into a canonical `sealed/<sha256>` file.
pub(crate) struct EncryptedPartial {
    ephemeral: Arc<EphemeralRoot>,
    object: ObjectRef,
    dir: PathBuf,
    state: Mutex<EncryptedPartialState>,
}

struct EncryptedPartialState {
    next_seq: u64,
    ranges: Vec<(u64, u64)>,
    segments: Vec<EncryptedSegment>,
}

impl EncryptedPartial {
    pub(crate) fn new(ephemeral: Arc<EphemeralRoot>, object: ObjectRef) -> io::Result<Self> {
        let dir = ephemeral.sealed_dir.join(format!(
            ".partial-{}-{}",
            &object.sha256[..16],
            &crate::uuid::simple()[..12]
        ));
        create_private_dir(&dir)?;
        Ok(Self {
            ephemeral,
            object,
            dir,
            state: Mutex::new(EncryptedPartialState {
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

    /// Writes `data` at `offset` into an encrypted `CZVB1` segment on disk.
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
        let keyring = self.ephemeral.keyring().ok_or_else(shredded_error)?;
        let (epoch, key) = keyring.current_key(SCOPE_PARTIALS)?;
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
                scope: SCOPE_PARTIALS,
                generation: epoch,
                blob_id: &blob_id,
            },
            file,
        )
        .map_err(vault_io_error)?;
        enc.write_plaintext(data).map_err(vault_io_error)?;
        enc.finish().map_err(vault_io_error)?;

        let mut st = self.state.lock().unwrap();
        st.segments.push(EncryptedSegment {
            offset,
            length: data.len() as u64,
            path: seg_path,
            epoch,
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

    /// Reassembles all encrypted segments in offset order, streaming directly into a canonical
    /// `sealed/<sha256>` file (`64 KiB` bounded RAM, zero plaintext on disk) and verifying SHA-256.
    pub(crate) fn settle(&self) -> io::Result<ObjectRef> {
        let keyring = self.ephemeral.keyring().ok_or_else(shredded_error)?;
        let mut pending = self.ephemeral.begin_object_seal(&self.object.sha256)?;

        let mut st = self.state.lock().unwrap();
        // Sort by offset ascending, then longer segment first for deterministic overlap skipping.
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
            let key = keyring.derive_key(seg.epoch, SCOPE_PARTIALS)?;
            let mut reader = DecryptingFileReader::open_path(
                &seg.path,
                &key,
                BlobAadContext {
                    domain: PARTIAL_AAD_DOMAIN,
                    scope: SCOPE_PARTIALS,
                    generation: seg.epoch,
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

impl Drop for EncryptedPartial {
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

/// Private per-process ephemeral run-data root (`0o700`) for zero-trace or encrypted object storage.
pub(crate) struct EphemeralRoot {
    root: PathBuf,
    keyring: Option<Arc<EphemeralKeyRing>>,
    sealed_epochs: Mutex<HashMap<String, u64>>,
    store: Arc<crate::storage::Store>,
    sealed_dir: PathBuf,
    register_global: bool,
}

impl EphemeralRoot {
    /// Creates the per-process ephemeral root, preferring `/dev/shm/cozy-run-<pid>-<rand>` on
    /// Linux when `/dev/shm` is writable `tmpfs`/`ramfs`, otherwise falling back to
    /// `<engine_root>/ephemeral-<pid>-<rand>` with `CZVB1` streaming encryption via
    /// [`EphemeralKeyRing`].
    pub(crate) fn open(engine_root: &Path, register_global: bool) -> io::Result<Self> {
        sweep_stale(engine_root);
        let tag = format!("{}-{}", std::process::id(), &crate::uuid::simple()[..12]);
        if let Some(shm_root) = try_create_shm_root(&tag) {
            return Self::init(shm_root, true, register_global);
        }
        fs::create_dir_all(engine_root)?;
        let fallback_root = engine_root.join(format!("{FALLBACK_PREFIX}{tag}"));
        create_private_dir(&fallback_root)?;
        Self::init(fallback_root, false, register_global)
    }

    /// Creates an ephemeral root forcing the non-tmpfs `CZVB1` encrypted backing under
    /// `engine_root` (used by opt-in `machine.encrypt_objects = "ephemeral"` and tests).
    pub(crate) fn open_encrypted(engine_root: &Path, register_global: bool) -> io::Result<Self> {
        sweep_stale(engine_root);
        fs::create_dir_all(engine_root)?;
        let tag = format!("{}-{}", std::process::id(), &crate::uuid::simple()[..12]);
        let fallback_root = engine_root.join(format!("{FALLBACK_PREFIX}{tag}"));
        create_private_dir(&fallback_root)?;
        Self::init(fallback_root, false, register_global)
    }

    /// Opens an ephemeral root forcing the non-tmpfs `CZVB1` encrypted fallback path.
    #[cfg(test)]
    pub(crate) fn open_encrypted_fallback(engine_root: &Path) -> io::Result<Self> {
        Self::open_encrypted(engine_root, false)
    }

    fn init(root: PathBuf, in_ram: bool, register_global: bool) -> io::Result<Self> {
        for sub in [
            "staging",
            "results",
            "scratch",
            "tmp",
            "executors",
            "objects",
            "sealed",
        ] {
            let dir = root.join(sub);
            fs::create_dir_all(&dir)?;
            platform::durable::set_mode(&dir, 0o700)?;
        }
        let store = crate::storage::open(&root.join("objects"))?;
        let keyring = if in_ram {
            None
        } else {
            Some(Arc::new(EphemeralKeyRing::generate()?))
        };
        if register_global {
            *ACTIVE_ROOT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some((root.clone(), keyring.clone()));
        }
        let sealed_dir = root.join("sealed");
        Ok(Self {
            root,
            keyring,
            sealed_epochs: Mutex::new(HashMap::new()),
            store,
            sealed_dir,
            register_global,
        })
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn keyring(&self) -> Option<&Arc<EphemeralKeyRing>> {
        self.keyring.as_ref()
    }

    pub(crate) fn store(&self) -> &Arc<crate::storage::Store> {
        &self.store
    }

    pub(crate) fn sealed_path(&self, sha256: &str) -> PathBuf {
        self.sealed_dir.join(sha256)
    }

    pub(crate) fn has_sealed(&self, sha256: &str) -> bool {
        self.sealed_path(sha256).is_file()
    }

    fn record_object_epoch(&self, sha256: &str, epoch: u64) {
        self.sealed_epochs
            .lock()
            .unwrap()
            .insert(format!("obj:{sha256}"), epoch);
    }

    fn object_epoch(&self, sha256: &str) -> io::Result<u64> {
        if let Some(&epoch) = self
            .sealed_epochs
            .lock()
            .unwrap()
            .get(&format!("obj:{sha256}"))
        {
            return Ok(epoch);
        }
        self.keyring
            .as_ref()
            .ok_or_else(shredded_error)?
            .current_epoch()
    }

    fn record_result_epoch(&self, run_id: &str, index: usize, epoch: u64) {
        self.sealed_epochs
            .lock()
            .unwrap()
            .insert(format!("res:{run_id}:{index}"), epoch);
    }

    fn result_epoch(&self, run_id: &str, index: usize) -> io::Result<u64> {
        if let Some(&epoch) = self
            .sealed_epochs
            .lock()
            .unwrap()
            .get(&format!("res:{run_id}:{index}"))
        {
            return Ok(epoch);
        }
        self.keyring
            .as_ref()
            .ok_or_else(shredded_error)?
            .current_epoch()
    }

    /// Starts a streaming single-pass `CZVB1` write into `sealed/.tmp-*` (`0o600`).
    pub(crate) fn begin_object_seal(
        self: &Arc<Self>,
        sha256: &str,
    ) -> io::Result<PendingSealedObject> {
        let keyring = self.keyring.as_ref().ok_or_else(|| {
            io::Error::other("begin_object_seal called without ephemeral key ring")
        })?;
        let (epoch, key) = keyring.current_key(SCOPE_OBJECTS)?;
        let tmp_path = self
            .sealed_dir
            .join(format!(".tmp-{}", &crate::uuid::simple()[..16]));
        let file = create_private_file(&tmp_path)?;
        let writer = ChunkedEncryptingWriter::new(
            &key,
            BlobAadContext {
                domain: OBJECT_AAD_DOMAIN,
                scope: SCOPE_OBJECTS,
                generation: epoch,
                blob_id: sha256,
            },
            file,
        )
        .map_err(vault_io_error)?;
        Ok(PendingSealedObject {
            ephemeral: Arc::clone(self),
            sha256: sha256.to_owned(),
            epoch,
            tmp_path,
            writer: Some(writer),
        })
    }

    /// Starts a streaming write of an opaque client-sealed `CZVB1` blob (`Cozy-Sealed: czvb1`)
    /// into `sealed/.tmp-*` (`0o600`) without double-encrypting.
    pub(crate) fn begin_client_sealed(
        self: &Arc<Self>,
        sha256: &str,
        expected_len: u64,
    ) -> io::Result<PendingClientSealed> {
        let tmp_path = self
            .sealed_dir
            .join(format!(".tmp-cs-{}", &crate::uuid::simple()[..16]));
        let file = create_private_file(&tmp_path)?;
        Ok(PendingClientSealed {
            ephemeral: Arc::clone(self),
            sha256: sha256.to_owned(),
            expected_len,
            tmp_path,
            file: Some(file),
            hasher: sha2::Sha256::new(),
            written: 0,
            magic_buf: Vec::with_capacity(BLOB_MAGIC.len()),
        })
    }

    /// Streams `src` directly through `ChunkedEncryptingWriter` into `sealed/<sha256>` with
    /// 64 KiB bounded RAM when `expect` is known; for small unhashed manifests (`expect: None`),
    /// computes the digest first then seals.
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

    /// Encrypts `plaintext` for `object` into `sealed/<sha256>` via streaming `CZVB1` frames and
    /// unlinks any plaintext copy in the fallback `objects/` store.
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

    /// Opens `sealed/<sha256>` as an O(1)-seekable `Part::Encrypted(DecryptingFileReader)` with
    /// 64 KiB bounded RAM.
    pub(crate) fn open_object_part(&self, object: &ObjectRef) -> io::Result<Part> {
        let keyring = self.keyring.as_ref().ok_or_else(|| {
            io::Error::other("open_object_part called without ephemeral key ring")
        })?;
        let epoch = self.object_epoch(&object.sha256)?;
        let key = keyring.derive_key(epoch, SCOPE_OBJECTS)?;
        let path = self.sealed_path(&object.sha256);
        let reader = DecryptingFileReader::open_path(
            &path,
            &key,
            BlobAadContext {
                domain: OBJECT_AAD_DOMAIN,
                scope: SCOPE_OBJECTS,
                generation: epoch,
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

    /// Opens an opaque client-sealed `CZVB1` blob (`Cozy-Sealed: czvb1`) directly as raw bytes.
    pub(crate) fn open_client_sealed_part(&self, object: &ObjectRef) -> io::Result<Part> {
        let path = self.sealed_path(&object.sha256);
        let file = File::open(&path)?;
        if file.metadata()?.len() != object.length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "client-sealed object length differs from expected length",
            ));
        }
        Ok(Part::File(file))
    }

    /// Decrypts `object` from `sealed/<sha256>` into memory via `DecryptingFileReader` and
    /// verifies its plaintext digest.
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
    /// `dest_dir/{index}-{sha256}` (`0o400`) in one pass with 64 KiB bounded RAM.
    pub(crate) fn seal_result_stream(
        &self,
        dest_dir: &Path,
        run_id: &str,
        index: usize,
        mut src: impl Read,
    ) -> io::Result<(String, u64, String)> {
        let keyring = self.keyring.as_ref().ok_or_else(|| {
            io::Error::other("seal_result_stream called without ephemeral key ring")
        })?;
        let (epoch, key) = keyring.current_key(SCOPE_RESULTS)?;
        fs::create_dir_all(dest_dir)?;
        let tmp = dest_dir.join(format!("{index}.pending-{}", &crate::uuid::simple()[..12]));
        let file = create_private_file(&tmp)?;
        let blob_id = format!("{run_id}:{index}");
        let mut enc = ChunkedEncryptingWriter::new(
            &key,
            BlobAadContext {
                domain: RESULT_AAD_DOMAIN,
                scope: SCOPE_RESULTS,
                generation: epoch,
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
        platform::durable::set_file_mode(&sealed.writer, 0o400)?;
        let digest = sealed.sha256_hex();
        let plaintext_len = sealed.plaintext_len;
        drop(sealed.writer);

        let filename = format!("{index}-{digest}");
        let final_path = dest_dir.join(&filename);
        fs::rename(&tmp, &final_path)?;
        self.record_result_epoch(run_id, index, epoch);
        Ok((digest, plaintext_len, format!("results/{run_id}/{filename}")))
    }

    /// Opens an encrypted result artifact file as an O(1)-seekable `Part::Encrypted`.
    pub(crate) fn open_result_part(
        &self,
        file: File,
        run_id: &str,
        index: usize,
        expected_len: u64,
    ) -> io::Result<Part> {
        let keyring = self.keyring.as_ref().ok_or_else(|| {
            io::Error::other("open_result_part called without ephemeral key ring")
        })?;
        let epoch = self.result_epoch(run_id, index)?;
        let key = keyring.derive_key(epoch, SCOPE_RESULTS)?;
        let blob_id = format!("{run_id}:{index}");
        let reader = DecryptingFileReader::open(
            file,
            &key,
            BlobAadContext {
                domain: RESULT_AAD_DOMAIN,
                scope: SCOPE_RESULTS,
                generation: epoch,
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

    pub(crate) fn remove_sealed(&self, sha256: &str) {
        let path = self.sealed_path(sha256);
        let _ = fs::remove_file(path);
        self.sealed_epochs
            .lock()
            .unwrap()
            .remove(&format!("obj:{sha256}"));
    }

    /// Rotates the key ring epoch when the worker is completely idle (zero active runs, leases,
    /// or retained objects), dropping and zeroizing all previous epoch keys.
    pub(crate) fn rotate_epoch(&self) -> io::Result<Option<u64>> {
        let Some(keyring) = &self.keyring else {
            return Ok(None);
        };
        let new_epoch = keyring.rotate_epoch()?;
        self.sealed_epochs.lock().unwrap().clear();
        Ok(Some(new_epoch))
    }

    /// Shreds all in-RAM encryption keys immediately, THEN removes the entire ephemeral root.
    pub(crate) fn wipe(&self) {
        if let Some(keyring) = &self.keyring {
            keyring.shred_all();
        }
        self.sealed_epochs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        if let Err(err) = fs::remove_dir_all(&self.root) {
            if err.kind() != io::ErrorKind::NotFound {
                tracing::warn!("ephemeral root cleanup failed: {err}");
            }
        }
        if self.register_global {
            let mut active = ACTIVE_ROOT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if active
                .as_ref()
                .is_some_and(|(path, _)| path.as_path() == self.root.as_path())
            {
                *active = None;
            }
        }
    }
}

impl Drop for EphemeralRoot {
    fn drop(&mut self) {
        self.wipe();
    }
}

/// Shreds the globally registered active ephemeral key ring and wipes the active ephemeral root,
/// if any. Called right before `std::process::exit` in `supervise::leave` and on shutdown/release.
pub(crate) fn wipe_active() {
    let entry = ACTIVE_ROOT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some((root, keyring)) = entry {
        if let Some(keyring) = keyring {
            keyring.shred_all();
        }
        let _ = fs::remove_dir_all(&root);
    }
}

/// Removes stale `cozy-run-<dead_pid>-*` directories in `/dev/shm` (Linux, owned by current UID)
/// and stale `ephemeral-<dead_pid>-*` directories under `engine_root`.
pub(crate) fn sweep_stale(engine_root: &Path) {
    #[cfg(target_os = "linux")]
    sweep_dir(Path::new("/dev/shm"), SHM_PREFIX, true);
    sweep_dir(engine_root, FALLBACK_PREFIX, false);
}

fn sweep_dir(parent: &Path, prefix: &str, check_uid: bool) {
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    let my_pid = std::process::id();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let Some(rest) = name_str.strip_prefix(prefix) else {
            continue;
        };
        let Some((pid_str, _)) = rest.split_once('-') else {
            continue;
        };
        let Ok(pid) = pid_str.parse::<u32>() else {
            continue;
        };
        if pid == my_pid || pid_is_alive(pid) {
            continue;
        }
        if check_uid && !owned_by_current_user(&entry.path()) {
            continue;
        }
        let _ = fs::remove_dir_all(entry.path());
    }
}

#[cfg(target_os = "linux")]
fn pid_is_alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

#[cfg(not(target_os = "linux"))]
fn pid_is_alive(_pid: u32) -> bool {
    // Without `/proc`, rely on process-exit cleanup; never delete another live process's dir.
    true
}

#[cfg(unix)]
fn owned_by_current_user(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match fs::symlink_metadata(path) {
        Ok(meta) => meta.is_dir() && meta.uid() == rustix::process::geteuid().as_raw(),
        Err(_) => false,
    }
}

#[cfg(not(unix))]
fn owned_by_current_user(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| meta.is_dir())
}

fn create_private_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(path)?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(path)?;
        platform::durable::set_mode(path, 0o700)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn try_create_shm_root(tag: &str) -> Option<PathBuf> {
    let shm = Path::new("/dev/shm");
    if !matches!(platform::durable::filesystem(shm).kind, "tmpfs" | "ramfs") {
        return None;
    }
    let candidate = shm.join(format!("{SHM_PREFIX}{tag}"));
    match create_private_dir(&candidate) {
        Ok(()) => Some(candidate),
        Err(err) => {
            tracing::warn!(
                "zero-trace: /dev/shm is unavailable ({err}); falling back to encrypted ephemeral storage"
            );
            None
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn try_create_shm_root(_tag: &str) -> Option<PathBuf> {
    None
}
