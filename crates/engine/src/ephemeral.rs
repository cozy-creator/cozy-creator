//! Ephemeral run-data custody for remote/rental zero-trace mode.
//!
//! Public model weights stay in the persistent TensorFS cache store, while all per-run data
//! (staging spools, results, scratch directories, executor logs, child `TMPDIR`/`TEMP`/`TMP`, and
//! the run-objects store) are routed into a private `0o700` per-process ephemeral root:
//!
//! - On Linux, prefers `/dev/shm/cozy-run-<pid>-<rand>` when `/dev/shm` is a writable `tmpfs` or
//!   `ramfs` mount, keeping all run data strictly in RAM.
//! - Otherwise falls back to `<engine_root>/ephemeral-<pid>-<rand>` and encrypts run-object and
//!   result blobs at rest with an ephemeral per-process 256-bit `AES-256-GCM` key generated from
//!   OS randomness (`getrandom`). The key exists only in process memory and is never persisted.
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use aws_lc_rs::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use platform::durable::FileAt;
use tensorfs::{format::ObjectRef, sha256};

#[cfg(target_os = "linux")]
const SHM_PREFIX: &str = "cozy-run-";
const FALLBACK_PREFIX: &str = "ephemeral-";
const SEALED_MAGIC: &[u8; 5] = b"CZEF1";
const CHUNK_BYTES: usize = 1 << 20;
const NONCE_BYTES: usize = 12;

/// Global record of the active standalone engine's ephemeral root so `supervise::leave`
/// (which calls `std::process::exit` without running `Drop`) can wipe it before exiting.
static ACTIVE_ROOT: Mutex<Option<PathBuf>> = Mutex::new(None);

/// An output or result byte part: either an open file (local mode or `/dev/shm` tmpfs) or
/// decrypted bytes held strictly in RAM (encrypted non-tmpfs fallback).
pub(crate) enum Part {
    File(File),
    Bytes(Cursor<Vec<u8>>),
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
            Self::Bytes(cursor) => {
                let bytes = cursor.get_ref();
                let start = usize::try_from(offset).map_err(|_| {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "offset out of range")
                })?;
                let end = start.checked_add(buf.len()).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "length overflow")
                })?;
                if end > bytes.len() {
                    return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
                }
                buf.copy_from_slice(&bytes[start..end]);
                Ok(())
            }
        }
    }
}

impl Read for Part {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Bytes(cursor) => cursor.read(buf),
        }
    }
}

impl Seek for Part {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            Self::File(file) => file.seek(pos),
            Self::Bytes(cursor) => cursor.seek(pos),
        }
    }
}

/// Ephemeral per-process `AES-256-GCM` cipher used when zero-trace falls back off `/dev/shm`.
pub(crate) struct EphemeralCipher {
    key: LessSafeKey,
}

impl EphemeralCipher {
    pub(crate) fn generate() -> io::Result<Self> {
        let mut raw = [0u8; 32];
        getrandom::fill(&mut raw)
            .map_err(|err| io::Error::other(format!("OS randomness unavailable: {err}")))?;
        let unbound = UnboundKey::new(&AES_256_GCM, &raw)
            .map_err(|_| io::Error::other("failed to initialize ephemeral AES-256-GCM key"))?;
        raw.fill(0);
        Ok(Self {
            key: LessSafeKey::new(unbound),
        })
    }

    /// Encrypts `plaintext` into chunked `AES-256-GCM` frames bound to `aad`.
    pub(crate) fn seal_bytes(&self, aad: &str, plaintext: &[u8]) -> io::Result<Vec<u8>> {
        let mut out = Vec::with_capacity(SEALED_MAGIC.len() + plaintext.len() + 64);
        out.extend_from_slice(SEALED_MAGIC);
        if plaintext.is_empty() {
            self.seal_chunk(&mut out, aad, 0, true, &[])?;
            return Ok(out);
        }
        let last_index = (plaintext.len() - 1) / CHUNK_BYTES;
        for (index, chunk) in plaintext.chunks(CHUNK_BYTES).enumerate() {
            self.seal_chunk(&mut out, aad, index as u64, index == last_index, chunk)?;
        }
        Ok(out)
    }

    fn seal_chunk(
        &self,
        out: &mut Vec<u8>,
        aad: &str,
        index: u64,
        is_final: bool,
        chunk: &[u8],
    ) -> io::Result<()> {
        let mut nonce = [0u8; NONCE_BYTES];
        getrandom::fill(&mut nonce)
            .map_err(|err| io::Error::other(format!("OS randomness unavailable: {err}")))?;
        let mut buf = chunk.to_vec();
        let frame_aad = format!("{aad}:{index}:{}", u8::from(is_final));
        self.key
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(frame_aad.as_bytes()),
                &mut buf,
            )
            .map_err(|_| io::Error::other("ephemeral encryption failed"))?;
        let len = u32::try_from(buf.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "encrypted chunk too large"))?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&buf);
        Ok(())
    }

    /// Decrypts and authenticates chunked `AES-256-GCM` frames bound to `aad`.
    pub(crate) fn open_bytes(&self, aad: &str, ciphertext: &[u8]) -> io::Result<Vec<u8>> {
        if ciphertext.len() < SEALED_MAGIC.len()
            || &ciphertext[..SEALED_MAGIC.len()] != SEALED_MAGIC
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid ephemeral encrypted blob header",
            ));
        }
        let mut rest = &ciphertext[SEALED_MAGIC.len()..];
        if rest.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "empty ephemeral encrypted blob",
            ));
        }
        let mut out = Vec::new();
        let mut index = 0u64;
        while !rest.is_empty() {
            if rest.len() < 4 + NONCE_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated ephemeral encrypted frame",
                ));
            }
            let len = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
            let nonce: [u8; NONCE_BYTES] = rest[4..4 + NONCE_BYTES]
                .try_into()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid nonce"))?;
            rest = &rest[4 + NONCE_BYTES..];
            if rest.len() < len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated ephemeral encrypted payload",
                ));
            }
            let mut buf = rest[..len].to_vec();
            rest = &rest[len..];
            let is_final = rest.is_empty();
            let frame_aad = format!("{aad}:{index}:{}", u8::from(is_final));
            let opened = self
                .key
                .open_in_place(
                    Nonce::assume_unique_for_key(nonce),
                    Aad::from(frame_aad.as_bytes()),
                    &mut buf,
                )
                .map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "ephemeral decryption failed authentication",
                    )
                })?;
            out.extend_from_slice(opened);
            index += 1;
        }
        Ok(out)
    }

    /// Writes `plaintext` encrypted at rest to `path` with mode `0o600`.
    pub(crate) fn seal_file(&self, path: &Path, aad: &str, plaintext: &[u8]) -> io::Result<()> {
        let sealed = self.seal_bytes(aad, plaintext)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("tmp-{}", &crate::uuid::simple()[..12]));
        let mut file =
            platform::durable::Mode::mode(OpenOptions::new().write(true).create_new(true), 0o600)
                .open(&tmp)?;
        file.write_all(&sealed)?;
        drop(file);
        fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Reads and decrypts a file written by [`Self::seal_file`].
    pub(crate) fn open_file(&self, path: &Path, aad: &str) -> io::Result<Vec<u8>> {
        let ciphertext = fs::read(path)?;
        self.open_bytes(aad, &ciphertext)
    }
}

/// Private per-process ephemeral run-data root (`0o700`) for zero-trace remote compute.
pub(crate) struct EphemeralRoot {
    root: PathBuf,
    cipher: Option<EphemeralCipher>,
    store: Arc<crate::storage::Store>,
    sealed_dir: PathBuf,
    register_global: bool,
}

impl EphemeralRoot {
    /// Creates the per-process ephemeral root, preferring `/dev/shm/cozy-run-<pid>-<rand>` on
    /// Linux when `/dev/shm` is writable `tmpfs`/`ramfs`, otherwise falling back to
    /// `<engine_root>/ephemeral-<pid>-<rand>` with per-process `AES-256-GCM` encryption.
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

    /// Opens an ephemeral root forcing the non-tmpfs `AES-256-GCM` encrypted fallback path.
    #[cfg(test)]
    pub(crate) fn open_encrypted_fallback(engine_root: &Path) -> io::Result<Self> {
        fs::create_dir_all(engine_root)?;
        let tag = format!("{}-{}", std::process::id(), &crate::uuid::simple()[..12]);
        let fallback_root = engine_root.join(format!("{FALLBACK_PREFIX}{tag}"));
        create_private_dir(&fallback_root)?;
        Self::init(fallback_root, false, false)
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
        let cipher = if in_ram {
            None
        } else {
            Some(EphemeralCipher::generate()?)
        };
        if register_global {
            *ACTIVE_ROOT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(root.clone());
        }
        let sealed_dir = root.join("sealed");
        Ok(Self {
            root,
            cipher,
            store,
            sealed_dir,
            register_global,
        })
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn cipher(&self) -> Option<&EphemeralCipher> {
        self.cipher.as_ref()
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

    /// Encrypts `plaintext` for `object` into `sealed/<sha256>` and unlinks any plaintext copy
    /// in the fallback `objects/` store.
    pub(crate) fn seal_object(&self, object: &ObjectRef, plaintext: &[u8]) -> io::Result<()> {
        let Some(cipher) = &self.cipher else {
            return Err(io::Error::other(
                "seal_object called without ephemeral cipher",
            ));
        };
        if plaintext.len() as u64 != object.length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "sealed object length mismatch",
            ));
        }
        let actual = sha256::hex(&sha256::digest(plaintext));
        if actual != object.sha256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "sealed object digest mismatch",
            ));
        }
        let dest = self.sealed_path(&object.sha256);
        if !dest.is_file() {
            cipher.seal_file(&dest, &object.sha256, plaintext)?;
        }
        // Remove any plaintext blob left in the fallback TensorFS objects store.
        if let Ok(plain) = self.store.path(object) {
            let _ = fs::remove_file(plain);
        }
        Ok(())
    }

    /// Decrypts `object` from `sealed/<sha256>` strictly in memory and verifies its digest.
    pub(crate) fn open_object(&self, object: &ObjectRef) -> io::Result<Vec<u8>> {
        let Some(cipher) = &self.cipher else {
            return Err(io::Error::other(
                "open_object called without ephemeral cipher",
            ));
        };
        let path = self.sealed_path(&object.sha256);
        let plaintext = cipher.open_file(&path, &object.sha256)?;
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

    pub(crate) fn remove_sealed(&self, sha256: &str) {
        let path = self.sealed_path(sha256);
        let _ = fs::remove_file(path);
    }

    /// Removes the entire ephemeral run-data root.
    pub(crate) fn wipe(&self) {
        if let Err(err) = fs::remove_dir_all(&self.root) {
            if err.kind() != io::ErrorKind::NotFound {
                tracing::warn!("ephemeral root cleanup failed: {err}");
            }
        }
        if self.register_global {
            let mut active = ACTIVE_ROOT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if active.as_deref() == Some(self.root.as_path()) {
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

/// Wipes the globally registered active ephemeral root, if any. Called right before
/// `std::process::exit` in `supervise::leave` and on service shutdown / rental release.
pub(crate) fn wipe_active() {
    let path = ACTIVE_ROOT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some(root) = path {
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
