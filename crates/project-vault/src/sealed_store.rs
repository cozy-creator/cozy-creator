//! FUSE-less userspace `CZVB1` encrypted project & workspace store.
//!
//! Designed for hardened rootless cloud workspace containers (`--cap-drop=ALL --read-only`)
//! where `/dev/fuse` is unavailable. Every media blob and SQLite database snapshot is encrypted
//! strictly in userspace using the shared 64 KiB random-seek `CZVB1` AEAD codec ([`crate::blob`])
//! so zero plaintext filenames, zero plaintext SQLite/WAL files, and zero plaintext media bytes
//! ever touch persistent disk.
//!
//! ## On-Disk Opaque Layout
//!
//! ```text
//! <root>/
//!   store.mac                         (0o600: 64-hex HMAC-SHA256 key-check tag; zero key or ID plaintext)
//!   blobs/<2-hex>/<hmac_name>.czvb1   (0o600: CZVB1-encrypted media/asset blobs)
//!   state/<hmac_db_name>.czvb1        (0o600: CZVB1-encrypted SQLite DB snapshots)
//! ```
//!
//! All subkeys (`K_name`, `K_blob`, `K_db`, `K_check`) are derived via domain-separated
//! `HKDF-SHA256` bound to `(StoreKey, store_id)`, held strictly in RAM while unlocked, and
//! zeroized immediately on [`SealedProjectStore::lock`] or [`Drop`]. Every `CZVB1` chunk binds
//! `(domain, store_id, logical_path_or_db_name, chunk_index, is_final)` in its AES-256-GCM AAD,
//! preventing cross-path blob swaps, cross-domain confusion, cross-store replay, chunk reordering,
//! and truncation.
#![forbid(unsafe_code)]

use std::{
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use aws_lc_rs::{
    constant_time::verify_slices_are_equal,
    hkdf, hmac,
    rand::{SecureRandom, SystemRandom},
};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::{
    Error, Result,
    blob::{
        BLOB_CHUNK_BYTES, BlobAadContext, BlobKey, ChunkedEncryptingWriter, DecryptingFileReader,
        open_stream, seal_stream,
    },
    hmac_blob_name_impl,
};

const STORE_GENERATION: u64 = 1;
const STORE_SUBKEY_SALT: &[u8] = b"cozy-sealed-project-store-subkey/1\0";
const SUBKEY_NAME_INFO: &[u8] = b"cozy-sealed-store-name/1";
const SUBKEY_BLOB_INFO: &[u8] = b"cozy-sealed-store-blob/1";
const SUBKEY_DB_INFO: &[u8] = b"cozy-sealed-store-db/1";
const SUBKEY_CHECK_INFO: &[u8] = b"cozy-sealed-store-check/1";

const BLOB_AAD_DOMAIN: &[u8] = b"cozy-sealed-store-blob/1\0";
const DB_AAD_DOMAIN: &[u8] = b"cozy-sealed-store-db/1\0";
const KEYCHECK_DOMAIN: &[u8] = b"cozy-sealed-store-keycheck/1\0";

const BLOBS_DIR: &str = "blobs";
const STATE_DIR: &str = "state";
const KEYCHECK_FILE: &str = "store.mac";
const BLOB_EXT: &str = ".czvb1";

const MAX_STORE_ID_BYTES: usize = 256;
const MAX_LOGICAL_PATH_BYTES: usize = 1024;
const MAX_DB_NAME_BYTES: usize = 128;

/// 256-bit master key held strictly in RAM for an unlocked [`SealedProjectStore`].
///
/// Redacts [`fmt::Debug`], cannot be serialized, and zeroizes on drop.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct StoreKey([u8; 32]);

impl StoreKey {
    /// Wraps raw 32-byte key material in a zeroizing [`StoreKey`].
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Generates a fresh 256-bit key from OS randomness via `aws-lc-rs`.
    pub fn generate() -> Result<Self> {
        let mut raw = [0u8; 32];
        SystemRandom::new()
            .fill(&mut raw)
            .map_err(|_| Error::Random)?;
        Ok(Self(raw))
    }

    /// Constructs a [`StoreKey`] from a [`BlobKey`].
    pub fn from_blob_key(key: &BlobKey) -> Self {
        Self(*key.as_bytes())
    }

    /// Exposes the raw 32-byte key slice.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Debug for StoreKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StoreKey([REDACTED])")
    }
}

#[derive(Zeroize, ZeroizeOnDrop)]
struct DerivedStoreKeys {
    k_name: [u8; 32],
    k_blob: [u8; 32],
    k_db: [u8; 32],
    k_check: [u8; 32],
}

impl DerivedStoreKeys {
    fn derive(master: &StoreKey, store_id: &str) -> Result<Self> {
        let mut salt = Vec::with_capacity(STORE_SUBKEY_SALT.len() + store_id.len());
        salt.extend_from_slice(STORE_SUBKEY_SALT);
        salt.extend_from_slice(store_id.as_bytes());
        let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, &salt).extract(master.as_bytes());
        Ok(Self {
            k_name: expand_subkey(&prk, SUBKEY_NAME_INFO)?,
            k_blob: expand_subkey(&prk, SUBKEY_BLOB_INFO)?,
            k_db: expand_subkey(&prk, SUBKEY_DB_INFO)?,
            k_check: expand_subkey(&prk, SUBKEY_CHECK_INFO)?,
        })
    }

    fn key_check_mac(&self, store_id: &str) -> [u8; 32] {
        let hmac_key = hmac::Key::new(hmac::HMAC_SHA256, &self.k_check);
        let mut ctx = hmac::Context::with_key(&hmac_key);
        ctx.update(KEYCHECK_DOMAIN);
        ctx.update(store_id.as_bytes());
        let tag = ctx.sign();
        let mut out = [0u8; 32];
        out.copy_from_slice(tag.as_ref());
        out
    }
}

fn expand_subkey(prk: &hkdf::Prk, info: &[u8]) -> Result<[u8; 32]> {
    let info_slices = [info];
    let okm = prk
        .expand(&info_slices, hkdf::HKDF_SHA256)
        .map_err(|_| Error::Encrypt)?;
    let mut out = [0u8; 32];
    okm.fill(&mut out).map_err(|_| Error::Encrypt)?;
    Ok(out)
}

/// Metadata returned when a plaintext blob is sealed into a [`SealedProjectStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobMeta {
    /// Total number of plaintext bytes encrypted.
    pub plaintext_len: u64,
    /// Total number of authenticated `CZVB1` ciphertext bytes stored on disk.
    pub sealed_len: u64,
    /// SHA-256 digest of the plaintext stream, computed in the same pass as encryption.
    pub sha256: [u8; 32],
}

impl BlobMeta {
    /// Lowercase hex encoding of [`Self::sha256`].
    pub fn sha256_hex(&self) -> String {
        hex::encode(self.sha256)
    }
}

/// Random-access `Read + Seek` reader over an encrypted `CZVB1` blob inside a
/// [`SealedProjectStore`].
///
/// Wraps [`DecryptingFileReader`], seeking directly to 64 KiB AEAD frames in O(1) time without
/// decrypting the whole file or writing plaintext to disk, and keeping at most one 64 KiB
/// zeroizing plaintext chunk in RAM.
pub struct SealedBlobReader {
    inner: DecryptingFileReader,
}

impl SealedBlobReader {
    /// Total plaintext byte length of the blob.
    pub fn plaintext_len(&self) -> u64 {
        self.inner.plaintext_len()
    }

    /// Reads exact plaintext bytes at `offset` without modifying the current seek cursor.
    pub fn read_exact_at(&mut self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        self.inner.read_exact_at(buf, offset)
    }
}

impl Read for SealedBlobReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Seek for SealedBlobReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl fmt::Debug for SealedBlobReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SealedBlobReader")
            .field("plaintext_len", &self.inner.plaintext_len())
            .finish_non_exhaustive()
    }
}

/// Userspace zero-FUSE encrypted project and workspace store backed by `CZVB1` AEAD files.
///
/// Holds derived subkeys strictly in RAM while unlocked and zeroizes them immediately on
/// [`Self::lock`] or [`Drop`]. Safe to share across concurrent readers and writers (`Send + Sync`).
pub struct SealedProjectStore {
    root: PathBuf,
    blobs_dir: PathBuf,
    state_dir: PathBuf,
    store_id: String,
    keys: DerivedStoreKeys,
}

impl fmt::Debug for SealedProjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SealedProjectStore")
            .field("root", &self.root)
            .field("store_id", &self.store_id)
            .field("keys", &"[REDACTED]")
            .finish()
    }
}

impl SealedProjectStore {
    /// Opens (or initializes) an encrypted project store rooted at `root` bound to `store_id`
    /// using `key`.
    ///
    /// On an existing store, verifies the store's opaque `HMAC-SHA256` key-check tag in constant
    /// time so opening with the wrong [`StoreKey`] or wrong `store_id` fails immediately with
    /// [`Error::Unlock`]. On a brand-new empty directory, initializes `<root>/blobs`,
    /// `<root>/state`, and `<root>/store.mac` with private permissions (`0o700` / `0o600` on Unix).
    ///
    /// Consumes `key` and zeroizes it immediately after deriving the purpose-separated subkeys.
    pub fn open(
        root: impl AsRef<Path>,
        store_id: impl Into<String>,
        key: StoreKey,
    ) -> Result<Self> {
        let store_id = store_id.into();
        validate_store_id(&store_id)?;
        let keys = DerivedStoreKeys::derive(&key, &store_id)?;
        drop(key);

        let root = root.as_ref().to_path_buf();
        let blobs_dir = root.join(BLOBS_DIR);
        let state_dir = root.join(STATE_DIR);

        let created_root = create_private_dir(&root)?;
        let created_blobs = create_private_dir(&blobs_dir)?;
        let created_state = create_private_dir(&state_dir)?;

        ensure_or_verify_keycheck(&root, &blobs_dir, &state_dir, &store_id, &keys)?;

        if created_root || created_blobs || created_state {
            sync_dir(&root)?;
        }

        Ok(Self {
            root,
            blobs_dir,
            state_dir,
            store_id,
            keys,
        })
    }

    /// Root directory of this sealed store on disk.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Logical store identifier bound into subkey derivation and every blob's AAD.
    pub fn store_id(&self) -> &str {
        &self.store_id
    }

    /// Encrypts and atomically commits a media/asset blob from `reader` under `logical_path`.
    ///
    /// Streams plaintext directly into a private temporary file `.tmp.<rand>` in the target
    /// 2-hex shard directory (`blobs/<2-hex>/.tmp.<rand>`), encrypts as canonical 64 KiB `CZVB1`
    /// frames bound to `(store_id, logical_path)`, calls `sync_all()`, atomically renames over
    /// `blobs/<2-hex>/<hmac_name>.czvb1`, and fsyncs the parent directory. Any failure cleans up
    /// the temporary file and leaves any previously committed blob intact.
    pub fn put_blob(&self, logical_path: &str, mut reader: impl Read) -> Result<BlobMeta> {
        validate_logical_path(logical_path)?;
        let final_path = self.blob_path(logical_path);
        let shard_dir = final_path
            .parent()
            .ok_or(Error::Format("invalid blob storage path"))?;
        if create_private_dir(shard_dir)? {
            sync_dir(&self.blobs_dir)?;
        }

        let tmp_path = unique_temp_path(shard_dir)?;
        let blob_key = BlobKey::from_bytes(self.keys.k_blob);
        let aad = self.blob_aad(logical_path);

        let write_result = (|| -> Result<BlobMeta> {
            let file = create_private_file(&tmp_path)?;
            let mut enc = ChunkedEncryptingWriter::new(&blob_key, aad, file)?;
            let mut buf = Zeroizing::new(vec![0u8; BLOB_CHUNK_BYTES]);
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => enc.write_plaintext(&buf[..n])?,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(Error::Io(err)),
                }
            }
            let sealed = enc.finish()?;
            sealed.writer.sync_all()?;
            let sealed_len = sealed.writer.metadata()?.len();
            drop(sealed.writer);
            Ok(BlobMeta {
                plaintext_len: sealed.plaintext_len,
                sealed_len,
                sha256: sealed.sha256,
            })
        })();

        let meta = match write_result {
            Ok(meta) => meta,
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(err);
            }
        };

        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(Error::Io(err));
        }
        sync_dir(shard_dir)?;
        Ok(meta)
    }

    /// Opens an encrypted blob for O(1) random-access `Read + Seek` decryption.
    pub fn open_blob(&self, logical_path: &str) -> Result<SealedBlobReader> {
        validate_logical_path(logical_path)?;
        let path = self.blob_path(logical_path);
        let blob_key = BlobKey::from_bytes(self.keys.k_blob);
        let inner = DecryptingFileReader::open_path(&path, &blob_key, self.blob_aad(logical_path))?;
        Ok(SealedBlobReader { inner })
    }

    /// Returns whether an encrypted ciphertext file exists for `logical_path`.
    pub fn has_blob(&self, logical_path: &str) -> Result<bool> {
        validate_logical_path(logical_path)?;
        Ok(self.blob_path(logical_path).is_file())
    }

    /// Reads an exact plaintext byte range `[offset, offset + len)` from `logical_path` in O(1)
    /// seek time (decrypting only the 64 KiB `CZVB1` frames overlapping the requested range).
    ///
    /// Designed for HTTP `206 Partial Content` streaming (`<video src="...?pieces=true">`).
    /// Strictly verifies bounds before allocating: returns `Err(Error::Io(UnexpectedEof))` if
    /// `offset + len > plaintext_len` or on arithmetic overflow, and `Err(Error::Unlock)` if any
    /// touched chunk fails AEAD authentication.
    pub fn read_range(&self, logical_path: &str, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut reader = self.open_blob(logical_path)?;
        let len_u64 = u64::try_from(len).map_err(|_| {
            Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "byte range length overflow",
            ))
        })?;
        let end = offset.checked_add(len_u64).ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "byte range offset overflow",
            ))
        })?;
        if end > reader.plaintext_len() {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "byte range out of bounds",
            )));
        }
        let mut out = vec![0u8; len];
        reader.inner.read_exact_at_checked(&mut out, offset)?;
        Ok(out)
    }

    /// Deletes the encrypted ciphertext blob at `logical_path` to reclaim disk quota.
    ///
    /// Returns `Ok(true)` if a blob was removed, or `Ok(false)` if no blob existed at that path.
    pub fn delete_blob(&self, logical_path: &str) -> Result<bool> {
        validate_logical_path(logical_path)?;
        let path = self.blob_path(logical_path);
        match fs::remove_file(&path) {
            Ok(()) => {
                if let Some(shard_dir) = path.parent() {
                    sync_dir(shard_dir)?;
                }
                Ok(true)
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(Error::Io(err)),
        }
    }

    /// Atomically encrypts and persists an in-memory SQLite database snapshot (e.g., `project.db`
    /// or `state.db`) into `state/<hmac_db_name>.czvb1`.
    ///
    /// Uses dedicated `K_db` subkey + `DB_AAD_DOMAIN` + `store_id` + `db_name` AAD, writes to
    /// `state/.tmp.<rand>` (`0o600`), calls `sync_all()`, atomically renames over the committed
    /// snapshot, and fsyncs `state/`. Never writes plaintext SQLite or WAL files to disk.
    pub fn save_db_snapshot(&self, db_name: &str, plaintext_bytes: &[u8]) -> Result<()> {
        validate_db_name(db_name)?;
        create_private_dir(&self.state_dir)?;

        let final_path = self.db_path(db_name);
        let tmp_path = unique_temp_path(&self.state_dir)?;
        let db_key = BlobKey::from_bytes(self.keys.k_db);
        let aad = self.db_aad(db_name);

        let write_result = (|| -> Result<()> {
            let mut file = create_private_file(&tmp_path)?;
            seal_stream(&db_key, aad, Cursor::new(plaintext_bytes), &mut file)?;
            file.sync_all()?;
            drop(file);
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(Error::Io(err));
        }
        sync_dir(&self.state_dir)?;
        Ok(())
    }

    /// Loads and authenticates an encrypted SQLite database snapshot into zeroizing RAM.
    ///
    /// Returns `Ok(None)` if no snapshot has been persisted for `db_name` yet.
    pub fn load_db_snapshot(&self, db_name: &str) -> Result<Option<Zeroizing<Vec<u8>>>> {
        validate_db_name(db_name)?;
        let path = self.db_path(db_name);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(Error::Io(err)),
        };

        let db_key = BlobKey::from_bytes(self.keys.k_db);
        let mut plaintext = Zeroizing::new(Vec::new());
        open_stream(&db_key, self.db_aad(db_name), file, &mut *plaintext)?;
        Ok(Some(plaintext))
    }

    /// Deletes an encrypted database snapshot from `state/` to reclaim disk quota.
    ///
    /// Returns `Ok(true)` if removed, or `Ok(false)` if absent.
    pub fn delete_db_snapshot(&self, db_name: &str) -> Result<bool> {
        validate_db_name(db_name)?;
        let path = self.db_path(db_name);
        match fs::remove_file(&path) {
            Ok(()) => {
                sync_dir(&self.state_dir)?;
                Ok(true)
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(Error::Io(err)),
        }
    }

    /// Sums on-disk ciphertext bytes consumed across `blobs/` and `state/` for quota accounting.
    ///
    /// Ignores transient `NotFound` entries racing with concurrent renames/deletes and never
    /// follows symlinks.
    pub fn disk_usage_bytes(&self) -> Result<u64> {
        let blobs = sum_dir_files(&self.blobs_dir)?;
        let state = sum_dir_files(&self.state_dir)?;
        Ok(blobs.saturating_add(state))
    }

    /// Consumes this unlocked store handle and immediately zeroizes all derived subkeys in RAM.
    pub fn lock(mut self) {
        self.keys.zeroize();
    }

    fn blob_path(&self, logical_path: &str) -> PathBuf {
        let hmac_name = hmac_blob_name_impl(&self.keys.k_name, &format!("blob:{logical_path}"));
        self.blobs_dir
            .join(&hmac_name[..2])
            .join(format!("{hmac_name}{BLOB_EXT}"))
    }

    fn db_path(&self, db_name: &str) -> PathBuf {
        let hmac_name = hmac_blob_name_impl(&self.keys.k_name, &format!("db:{db_name}"));
        self.state_dir.join(format!("{hmac_name}{BLOB_EXT}"))
    }

    fn blob_aad<'a>(&'a self, logical_path: &'a str) -> BlobAadContext<'a> {
        BlobAadContext {
            domain: BLOB_AAD_DOMAIN,
            scope: &self.store_id,
            generation: STORE_GENERATION,
            blob_id: logical_path,
        }
    }

    fn db_aad<'a>(&'a self, db_name: &'a str) -> BlobAadContext<'a> {
        BlobAadContext {
            domain: DB_AAD_DOMAIN,
            scope: &self.store_id,
            generation: STORE_GENERATION,
            blob_id: db_name,
        }
    }
}

fn validate_store_id(store_id: &str) -> Result<()> {
    if store_id.is_empty()
        || store_id.len() > MAX_STORE_ID_BYTES
        || store_id.chars().any(char::is_control)
    {
        return Err(Error::Format("invalid sealed store identity"));
    }
    Ok(())
}

fn validate_logical_path(path: &str) -> Result<()> {
    if path.is_empty() || path.len() > MAX_LOGICAL_PATH_BYTES {
        return Err(Error::Format("invalid logical blob path"));
    }
    if path.starts_with('/') || path.ends_with('/') {
        return Err(Error::Format("logical blob path must be relative"));
    }
    if path.contains('\\') || path.chars().any(char::is_control) {
        return Err(Error::Format("logical blob path contains forbidden characters"));
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(Error::Format("logical blob path contains invalid segment"));
        }
    }
    Ok(())
}

fn validate_db_name(db_name: &str) -> Result<()> {
    if db_name.is_empty()
        || db_name.len() > MAX_DB_NAME_BYTES
        || db_name == "."
        || db_name == ".."
        || db_name.contains('/')
        || db_name.contains('\\')
        || db_name.chars().any(char::is_control)
    {
        return Err(Error::Format("invalid database snapshot name"));
    }
    Ok(())
}

fn ensure_or_verify_keycheck(
    root: &Path,
    blobs_dir: &Path,
    state_dir: &Path,
    store_id: &str,
    keys: &DerivedStoreKeys,
) -> Result<()> {
    let mac_path = root.join(KEYCHECK_FILE);
    let expected_mac = keys.key_check_mac(store_id);

    match fs::read(&mac_path) {
        Ok(raw) => verify_keycheck_bytes(&raw, &expected_mac),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            // Fail closed if ciphertext already exists on disk without `store.mac`: refuse to
            // overwrite/initialize a fresh key-check tag over an existing encrypted store.
            if dir_has_files(blobs_dir)? || dir_has_files(state_dir)? {
                return Err(Error::Unlock);
            }
            let encoded = hex::encode(expected_mac);
            let tmp_path = unique_temp_path(root)?;
            let write_res = (|| -> io::Result<()> {
                let mut file = create_private_file(&tmp_path)?;
                file.write_all(encoded.as_bytes())?;
                file.sync_all()?;
                Ok(())
            })();
            if let Err(err) = write_res {
                let _ = fs::remove_file(&tmp_path);
                return Err(Error::Io(err));
            }
            match fs::hard_link(&tmp_path, &mac_path) {
                Ok(()) => {
                    let _ = fs::remove_file(&tmp_path);
                    sync_dir(root)?;
                    Ok(())
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    let _ = fs::remove_file(&tmp_path);
                    let raw = fs::read(&mac_path)?;
                    verify_keycheck_bytes(&raw, &expected_mac)
                }
                Err(err) if err.kind() == io::ErrorKind::Unsupported => {
                    if let Err(rename_err) = fs::rename(&tmp_path, &mac_path) {
                        let _ = fs::remove_file(&tmp_path);
                        return Err(Error::Io(rename_err));
                    }
                    sync_dir(root)?;
                    Ok(())
                }
                Err(err) => {
                    let _ = fs::remove_file(&tmp_path);
                    Err(Error::Io(err))
                }
            }
        }
        Err(err) => Err(Error::Io(err)),
    }
}

fn verify_keycheck_bytes(raw: &[u8], expected_mac: &[u8; 32]) -> Result<()> {
    let text = std::str::from_utf8(raw)
        .map_err(|_| Error::Unlock)?
        .trim();
    if text.len() != 64 {
        return Err(Error::Unlock);
    }
    let stored = hex::decode(text).map_err(|_| Error::Unlock)?;
    if stored.len() != 32 {
        return Err(Error::Unlock);
    }
    verify_slices_are_equal(&stored, expected_mac).map_err(|_| Error::Unlock)?;
    Ok(())
}

fn unique_temp_path(dir: &Path) -> Result<PathBuf> {
    let mut rand_bytes = [0u8; 16];
    SystemRandom::new()
        .fill(&mut rand_bytes)
        .map_err(|_| Error::Random)?;
    Ok(dir.join(format!(".tmp.{}", hex::encode(rand_bytes))))
}

fn create_private_dir(path: &Path) -> Result<bool> {
    if path.is_dir() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(path)?.permissions().mode();
            if mode & 0o777 != 0o700 {
                fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
            }
        }
        return Ok(false);
    }
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(true)
}

fn create_private_file(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

#[cfg(unix)]
fn sync_dir(dir: &Path) -> Result<()> {
    File::open(dir)?.sync_all()?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_dir(_dir: &Path) -> Result<()> {
    Ok(())
}

fn dir_has_files(dir: &Path) -> Result<bool> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(Error::Io(err)),
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(Error::Io(err)),
        };
        let file_type = match entry.file_type() {
            Ok(ft) => ft,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(Error::Io(err)),
        };
        if file_type.is_file() {
            return Ok(true);
        }
        if file_type.is_dir() && dir_has_files(&entry.path())? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn sum_dir_files(dir: &Path) -> Result<u64> {
    let mut total = 0u64;
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(Error::Io(err)),
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(Error::Io(err)),
        };
        let file_type = match entry.file_type() {
            Ok(ft) => ft,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(Error::Io(err)),
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            total = total.saturating_add(sum_dir_files(&entry.path())?);
        } else if file_type.is_file() {
            match entry.metadata() {
                Ok(meta) => total = total.saturating_add(meta.len()),
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                Err(err) => return Err(Error::Io(err)),
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::blob::{FRAME_HEADER_BYTES, FULL_FRAME_BYTES, HEADER_BYTES, MIN_SEALED_BYTES};

    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}

    fn deterministic_bytes(len: usize, seed: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (((i.wrapping_mul(73)).wrapping_add(seed * 31 + 17)) % 251) as u8)
            .collect()
    }

    fn collect_all_paths(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir).unwrap() {
                let entry = entry.unwrap();
                let path = entry.path();
                out.push(path.clone());
                if entry.file_type().unwrap().is_dir() {
                    stack.push(path);
                }
            }
        }
        out
    }

    fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
        !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn types_are_thread_safe_redacted_and_zeroize() {
        assert_send_sync::<SealedProjectStore>();
        assert_send::<SealedBlobReader>();

        let mut key = StoreKey::from_bytes([0xAB; 32]);
        let key_dbg = format!("{key:?}");
        assert!(key_dbg.contains("[REDACTED]"));
        assert!(!key_dbg.contains("abab"));
        assert!(!key_dbg.contains("171"));

        let mut derived = DerivedStoreKeys::derive(&key, "proj-zeroize").unwrap();
        assert_ne!(derived.k_name, [0u8; 32]);
        assert_ne!(derived.k_blob, [0u8; 32]);
        assert_ne!(derived.k_db, [0u8; 32]);
        assert_ne!(derived.k_check, [0u8; 32]);
        // Strict purpose separation across all 4 HKDF subkeys.
        assert_ne!(derived.k_name, derived.k_blob);
        assert_ne!(derived.k_name, derived.k_db);
        assert_ne!(derived.k_blob, derived.k_db);
        assert_ne!(derived.k_db, derived.k_check);

        derived.zeroize();
        assert_eq!(derived.k_name, [0u8; 32]);
        assert_eq!(derived.k_blob, [0u8; 32]);
        assert_eq!(derived.k_db, [0u8; 32]);
        assert_eq!(derived.k_check, [0u8; 32]);

        let dir = tempfile::tempdir().unwrap();
        let store = SealedProjectStore::open(dir.path(), "proj-debug", key.clone()).unwrap();
        let store_dbg = format!("{store:?}");
        assert!(store_dbg.contains("[REDACTED]"));
        assert!(!store_dbg.contains("abab"));

        store.put_blob("probe.bin", &b"hello"[..]).unwrap();
        let reader = store.open_blob("probe.bin").unwrap();
        assert!(format!("{reader:?}").contains("SealedBlobReader"));
        drop(reader);

        store.lock();

        key.zeroize();
        assert_eq!(key.as_bytes(), &[0u8; 32]);
    }

    #[test]
    fn multi_chunk_blob_roundtrip_seek_and_read_range() {
        let dir = tempfile::tempdir().unwrap();
        let key = StoreKey::generate().unwrap();
        let store = SealedProjectStore::open(dir.path(), "proj-media-1", key.clone()).unwrap();

        // >256 KiB across 5 CZVB1 64 KiB chunks (4 full chunks + 37_863 B final chunk).
        let payload = deterministic_bytes(300_007, 1);
        let expected_sha = hex::encode(Sha256::digest(&payload));

        assert!(!store.has_blob("renders/clip-01.mp4").unwrap());
        let meta = store
            .put_blob("renders/clip-01.mp4", Cursor::new(&payload))
            .unwrap();
        assert!(store.has_blob("renders/clip-01.mp4").unwrap());
        assert_eq!(meta.plaintext_len, payload.len() as u64);
        assert_eq!(meta.sha256_hex(), expected_sha);
        assert!(meta.sealed_len > meta.plaintext_len);

        // Full read via SealedBlobReader.
        let mut reader = store.open_blob("renders/clip-01.mp4").unwrap();
        assert_eq!(reader.plaintext_len(), payload.len() as u64);
        let mut full = Vec::new();
        reader.read_to_end(&mut full).unwrap();
        assert_eq!(full, payload);

        // Random-offset Seek across chunk boundaries (chunk 3 -> chunk 1 -> tail).
        assert_eq!(reader.seek(SeekFrom::Start(210_000)).unwrap(), 210_000);
        let mut slice = vec![0u8; 8192];
        reader.read_exact(&mut slice).unwrap();
        assert_eq!(slice, payload[210_000..218_192]);

        assert_eq!(reader.seek(SeekFrom::Current(-100_000)).unwrap(), 118_192);
        let mut cross = vec![0u8; 90_000];
        reader.read_exact(&mut cross).unwrap();
        assert_eq!(cross, payload[118_192..208_192]);

        assert_eq!(
            reader.seek(SeekFrom::End(-1024)).unwrap(),
            payload.len() as u64 - 1024
        );
        let mut tail = Vec::new();
        reader.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, payload[payload.len() - 1024..]);

        // read_exact_at preserves cursor.
        reader.seek(SeekFrom::Start(777)).unwrap();
        let mut at_buf = vec![0u8; 256];
        reader.read_exact_at(&mut at_buf, 65_400).unwrap();
        assert_eq!(at_buf, payload[65_400..65_656]);
        assert_eq!(reader.stream_position().unwrap(), 777);

        // read_range crossing multiple chunk boundaries (chunk 0 -> 1 -> 2 -> 3).
        let ranged = store
            .read_range("renders/clip-01.mp4", 65_500, 140_000)
            .unwrap();
        assert_eq!(ranged, payload[65_500..205_500]);

        // Exact EOF range.
        let exact_eof = store
            .read_range("renders/clip-01.mp4", payload.len() as u64 - 37, 37)
            .unwrap();
        assert_eq!(exact_eof, payload[payload.len() - 37..]);

        // Zero-length ranges at start, middle, and exact EOF.
        assert!(store.read_range("renders/clip-01.mp4", 0, 0).unwrap().is_empty());
        assert!(
            store
                .read_range("renders/clip-01.mp4", 131_072, 0)
                .unwrap()
                .is_empty()
        );
        assert!(
            store
                .read_range("renders/clip-01.mp4", payload.len() as u64, 0)
                .unwrap()
                .is_empty()
        );

        // Out-of-bounds ranges rejected cleanly without panicking or over-allocating.
        for (offset, len) in [
            (payload.len() as u64, 1usize),
            (payload.len() as u64 - 5, 10),
            (payload.len() as u64 + 1, 0),
            (u64::MAX, 1),
            (0, usize::MAX),
        ] {
            let err = store
                .read_range("renders/clip-01.mp4", offset, len)
                .unwrap_err();
            assert!(
                matches!(err, Error::Io(ref io_err) if io_err.kind() == io::ErrorKind::UnexpectedEof),
                "expected UnexpectedEof for ({offset}, {len}), got {err:?}"
            );
        }

        // Exact chunk-boundary sizes including 0-byte blob.
        for size in [0usize, 1, BLOB_CHUNK_BYTES, BLOB_CHUNK_BYTES * 4] {
            let name = format!("boundaries/blob-{size}.bin");
            let data = deterministic_bytes(size, size + 3);
            let m = store.put_blob(&name, &data[..]).unwrap();
            assert_eq!(m.plaintext_len, size as u64);
            if size == 0 {
                assert_eq!(m.sealed_len, MIN_SEALED_BYTES);
            }
            assert_eq!(store.read_range(&name, 0, size).unwrap(), data);
        }

        // Re-open after lock and verify persistence across unlock cycles.
        store.lock();
        let reopened = SealedProjectStore::open(dir.path(), "proj-media-1", key).unwrap();
        assert_eq!(
            reopened
                .read_range("renders/clip-01.mp4", 196_500, 10_000)
                .unwrap(),
            payload[196_500..206_500]
        );
    }

    #[test]
    fn o1_random_access_does_not_decrypt_untouched_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let key = StoreKey::generate().unwrap();
        let store = SealedProjectStore::open(dir.path(), "proj-o1-seek", key).unwrap();

        let payload = deterministic_bytes(300_000, 9);
        store.put_blob("video/hero.mp4", &payload[..]).unwrap();

        // Corrupt a ciphertext byte strictly inside chunk 0 on disk.
        let disk_path = store.blob_path("video/hero.mp4");
        let mut raw = fs::read(&disk_path).unwrap();
        raw[(HEADER_BYTES + FRAME_HEADER_BYTES + 16) as usize] ^= 0x55;
        fs::write(&disk_path, &raw).unwrap();

        // Reading chunks 2..4 via O(1) seek never touches chunk 0 and succeeds!
        let offset = 2 * BLOB_CHUNK_BYTES as u64 + 1234;
        let len = 80_000usize;
        let slice = store.read_range("video/hero.mp4", offset, len).unwrap();
        assert_eq!(slice, payload[offset as usize..offset as usize + len]);

        // Reading chunk 0 fails AEAD authentication loudly with Error::Unlock.
        assert!(matches!(
            store.read_range("video/hero.mp4", 0, 64),
            Err(Error::Unlock)
        ));
    }

    #[test]
    fn atomic_db_snapshot_save_load_overwrite_and_absent() {
        let dir = tempfile::tempdir().unwrap();
        let key = StoreKey::generate().unwrap();
        let store = SealedProjectStore::open(dir.path(), "proj-db-1", key.clone()).unwrap();

        assert!(store.load_db_snapshot("project.db").unwrap().is_none());
        assert!(store.load_db_snapshot("state.db").unwrap().is_none());

        // Multi-chunk synthetic SQLite snapshot (~200 KiB).
        let mut db_v1 = b"SQLite format 3\0".to_vec();
        db_v1.extend_from_slice(&deterministic_bytes(200_000, 2));
        store.save_db_snapshot("project.db", &db_v1).unwrap();

        let loaded_v1 = store.load_db_snapshot("project.db").unwrap().unwrap();
        assert_eq!(loaded_v1.as_slice(), db_v1.as_slice());

        // Overwrite with smaller version 2 + store an independent `state.db` snapshot.
        let mut db_v2 = b"SQLite format 3\0".to_vec();
        db_v2.extend_from_slice(b"project-v2-committed-row");
        let state_v1 = b"SQLite format 3\0workspace-state-v1".to_vec();
        store.save_db_snapshot("project.db", &db_v2).unwrap();
        store.save_db_snapshot("state.db", &state_v1).unwrap();

        assert_eq!(
            store.load_db_snapshot("project.db").unwrap().unwrap().as_slice(),
            db_v2.as_slice()
        );
        assert_eq!(
            store.load_db_snapshot("state.db").unwrap().unwrap().as_slice(),
            state_v1.as_slice()
        );

        // Lock and re-open to verify on-disk durability.
        store.lock();
        let reopened = SealedProjectStore::open(dir.path(), "proj-db-1", key).unwrap();
        assert_eq!(
            reopened
                .load_db_snapshot("project.db")
                .unwrap()
                .unwrap()
                .as_slice(),
            db_v2.as_slice()
        );

        // Empty 0-byte snapshot round-trip + deletion.
        reopened.save_db_snapshot("empty.db", b"").unwrap();
        assert!(
            reopened
                .load_db_snapshot("empty.db")
                .unwrap()
                .unwrap()
                .is_empty()
        );
        assert!(reopened.delete_db_snapshot("empty.db").unwrap());
        assert!(!reopened.delete_db_snapshot("empty.db").unwrap());
        assert!(reopened.load_db_snapshot("empty.db").unwrap().is_none());
    }

    #[test]
    fn raw_disk_forensic_scan_finds_zero_plaintext_names_or_payloads() {
        let dir = tempfile::tempdir().unwrap();
        let key = StoreKey::generate().unwrap();
        let store_id = "proj-forensic-canary-99";
        let store = SealedProjectStore::open(dir.path(), store_id, key).unwrap();

        let video_canary = b"CANARY_SECRET_VIDEO_FRAMES_XYZ_987654321";
        let prompt_canary = b"CANARY_SECRET_PROMPT_CYBERPUNK_STORYBOARD";
        let db_canary = b"SQLite format 3\0CANARY_PROJECT_DB_SECRET_TABLE";
        let state_canary = b"SQLite format 3\0CANARY_WORKSPACE_STATE_TITLE";

        let mut video_payload = Vec::with_capacity(280_000);
        while video_payload.len() < 280_000 {
            video_payload.extend_from_slice(video_canary);
        }
        store
            .put_blob("secret-scene/hero.mp4", Cursor::new(&video_payload))
            .unwrap();
        store
            .put_blob("prompts/top-secret.txt", &prompt_canary[..])
            .unwrap();
        store.save_db_snapshot("project.db", db_canary).unwrap();
        store.save_db_snapshot("state.db", state_canary).unwrap();

        let forbidden_path_tokens = [
            "secret-scene",
            "hero.mp4",
            "hero",
            "prompts",
            "top-secret",
            "project.db",
            "state.db",
            store_id,
        ];
        let forbidden_content_canaries: &[&[u8]] = &[
            video_canary,
            prompt_canary,
            db_canary,
            state_canary,
            b"SQLite format 3",
            b"secret-scene/hero.mp4",
            b"project.db",
            b"state.db",
            store_id.as_bytes(),
        ];

        let all_paths = collect_all_paths(dir.path());
        let mut file_count = 0usize;
        for path in &all_paths {
            let rel = path.strip_prefix(dir.path()).unwrap();
            let rel_str = rel.to_string_lossy();

            for token in forbidden_path_tokens {
                assert!(
                    !rel_str.contains(token),
                    "plaintext token {token:?} leaked in on-disk path {rel_str:?}"
                );
            }

            let meta = fs::symlink_metadata(path).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = meta.permissions().mode() & 0o777;
                if meta.is_dir() {
                    assert_eq!(mode, 0o700, "dir {} must be 0o700", rel_str);
                } else if meta.is_file() {
                    assert_eq!(mode, 0o600, "file {} must be 0o600", rel_str);
                }
            }

            if meta.is_file() {
                file_count += 1;
                let raw = fs::read(path).unwrap();
                for canary in forbidden_content_canaries {
                    assert!(
                        !contains_subslice(&raw, canary),
                        "plaintext canary {:?} leaked inside on-disk file {}",
                        String::from_utf8_lossy(canary),
                        rel_str
                    );
                }
            }
        }
        // 2 blobs + 2 DB snapshots + 1 store.mac = 5 files on disk.
        assert_eq!(file_count, 5);
    }

    #[test]
    fn swap_replay_tamper_truncation_and_wrong_key_fail_loudly() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let dir_c = tempfile::tempdir().unwrap();

        let key_a = StoreKey::generate().unwrap();
        let key_b = StoreKey::generate().unwrap();

        let store_a = SealedProjectStore::open(dir_a.path(), "store-A", key_a.clone()).unwrap();
        let store_b = SealedProjectStore::open(dir_b.path(), "store-B", key_b.clone()).unwrap();
        // Store C uses the exact SAME key_a, but a DIFFERENT store_id ("store-C")!
        let store_c = SealedProjectStore::open(dir_c.path(), "store-C", key_a.clone()).unwrap();

        let data_1 = deterministic_bytes(140_000, 11);
        let data_2 = deterministic_bytes(140_000, 22);
        store_a.put_blob("assets/one.bin", &data_1[..]).unwrap();
        store_a.put_blob("assets/two.bin", &data_2[..]).unwrap();
        store_a.put_blob("assets/empty1.bin", &[][..]).unwrap();
        store_a.put_blob("assets/empty2.bin", &[][..]).unwrap();
        store_a.save_db_snapshot("project.db", b"proj-db-a").unwrap();
        store_a.save_db_snapshot("state.db", b"state-db-a").unwrap();

        // 1. Cross-path blob swap attack inside the same store -> fails AEAD!
        let p1 = store_a.blob_path("assets/one.bin");
        let p2 = store_a.blob_path("assets/two.bin");
        let raw_1 = fs::read(&p1).unwrap();
        let raw_2 = fs::read(&p2).unwrap();
        fs::write(&p1, &raw_2).unwrap();
        fs::write(&p2, &raw_1).unwrap();

        assert!(matches!(
            store_a.read_range("assets/one.bin", 0, 64),
            Err(Error::Unlock)
        ));
        assert!(matches!(
            store_a.read_range("assets/two.bin", 0, 64),
            Err(Error::Unlock)
        ));
        let mut swapped_reader = store_a.open_blob("assets/one.bin").unwrap();
        let mut tmp = [0u8; 32];
        assert_eq!(
            swapped_reader.read_exact(&mut tmp).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // Restore original files.
        fs::write(&p1, &raw_1).unwrap();
        fs::write(&p2, &raw_2).unwrap();

        // 1b. Cross-path swap of 0-byte blobs -> fails immediately on open_blob!
        let e1 = store_a.blob_path("assets/empty1.bin");
        let e2 = store_a.blob_path("assets/empty2.bin");
        let raw_e1 = fs::read(&e1).unwrap();
        let raw_e2 = fs::read(&e2).unwrap();
        fs::write(&e1, &raw_e2).unwrap();
        assert!(matches!(
            store_a.open_blob("assets/empty1.bin"),
            Err(Error::Unlock)
        ));
        fs::write(&e1, &raw_e1).unwrap();

        // 2. Cross-DB swap attack -> fails AEAD!
        let db1 = store_a.db_path("project.db");
        let db2 = store_a.db_path("state.db");
        let raw_db1 = fs::read(&db1).unwrap();
        let raw_db2 = fs::read(&db2).unwrap();
        fs::write(&db1, &raw_db2).unwrap();
        assert!(matches!(
            store_a.load_db_snapshot("project.db"),
            Err(Error::Unlock)
        ));

        // 3. Cross-domain blob copied into state/ DB path -> fails AEAD!
        store_a
            .put_blob("project.db", &b"blob-with-db-name"[..])
            .unwrap();
        let blob_named_db = fs::read(store_a.blob_path("project.db")).unwrap();
        fs::write(&db1, &blob_named_db).unwrap();
        assert!(matches!(
            store_a.load_db_snapshot("project.db"),
            Err(Error::Unlock)
        ));
        fs::write(&db1, &raw_db1).unwrap();

        // 4. Cross-store replay: store-A -> store-B (different key & store_id) AND
        //    store-A -> store-C (same key, different store_id) -> BOTH fail AEAD!
        for target_store in [&store_b, &store_c] {
            let dst_blob = target_store.blob_path("assets/one.bin");
            fs::create_dir_all(dst_blob.parent().unwrap()).unwrap();
            fs::write(&dst_blob, &raw_1).unwrap();
            assert!(matches!(
                target_store.read_range("assets/one.bin", 0, 128),
                Err(Error::Unlock)
            ));

            let dst_db = target_store.db_path("project.db");
            fs::write(&dst_db, &raw_db1).unwrap();
            assert!(matches!(
                target_store.load_db_snapshot("project.db"),
                Err(Error::Unlock)
            ));
        }

        // 5. Bit-flip tampering (magic header, chunk flags, ciphertext, AEAD tag).
        // 5a. Flip header magic byte -> Format error.
        let mut bad_magic = raw_1.clone();
        bad_magic[0] ^= 0x01;
        fs::write(&p1, &bad_magic).unwrap();
        assert!(matches!(
            store_a.open_blob("assets/one.bin"),
            Err(Error::Format(_))
        ));

        // 5b. Flip bit in chunk 1 ciphertext -> Unlock error.
        let mut bad_chunk1 = raw_1.clone();
        bad_chunk1[(HEADER_BYTES + FULL_FRAME_BYTES + FRAME_HEADER_BYTES + 7) as usize] ^= 0x80;
        fs::write(&p1, &bad_chunk1).unwrap();
        assert!(matches!(
            store_a.read_range("assets/one.bin", BLOB_CHUNK_BYTES as u64, 64),
            Err(Error::Unlock)
        ));

        // 5c. Flip bit in final chunk AEAD tag -> Unlock error.
        let mut bad_tag = raw_1.clone();
        let last_idx = bad_tag.len() - 1;
        bad_tag[last_idx] ^= 0x01;
        fs::write(&p1, &bad_tag).unwrap();
        assert!(matches!(
            store_a.read_range("assets/one.bin", 135_000, 64),
            Err(Error::Unlock)
        ));

        // 5d. Truncate 1 byte from final chunk -> fails loudly on read/open.
        fs::write(&p1, &raw_1[..raw_1.len() - 1]).unwrap();
        assert!(store_a.read_range("assets/one.bin", 135_000, 64).is_err());

        // 5e. Truncate entire final chunk (leaving chunk 1 with is_final=0 as last on disk) -> fails!
        let two_chunks_only = (HEADER_BYTES + 2 * FULL_FRAME_BYTES) as usize;
        fs::write(&p1, &raw_1[..two_chunks_only]).unwrap();
        assert!(matches!(
            store_a.read_range("assets/one.bin", BLOB_CHUNK_BYTES as u64, 64),
            Err(Error::Unlock)
        ));

        // 5f. Trailing garbage byte on DB snapshot -> fails loudly!
        let mut trailing_db = raw_db1.clone();
        trailing_db.push(0x42);
        fs::write(&db1, &trailing_db).unwrap();
        assert!(matches!(
            store_a.load_db_snapshot("project.db"),
            Err(Error::Unlock)
        ));

        // Restore clean files.
        fs::write(&p1, &raw_1).unwrap();
        fs::write(&db1, &raw_db1).unwrap();
        store_a.lock();

        // 6. Wrong StoreKey or wrong store_id fails loudly on open!
        assert!(matches!(
            SealedProjectStore::open(dir_a.path(), "store-A", key_b),
            Err(Error::Unlock)
        ));
        assert!(matches!(
            SealedProjectStore::open(dir_a.path(), "store-WRONG", key_a.clone()),
            Err(Error::Unlock)
        ));

        // Deleting store.mac on a populated store fails closed rather than silently re-minting!
        fs::remove_file(dir_a.path().join(KEYCHECK_FILE)).unwrap();
        assert!(matches!(
            SealedProjectStore::open(dir_a.path(), "store-A", key_a),
            Err(Error::Unlock)
        ));
    }

    #[test]
    fn path_traversal_and_invalid_inputs_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let key = StoreKey::generate().unwrap();

        // Invalid store IDs.
        let long_id = "x".repeat(MAX_STORE_ID_BYTES + 1);
        for bad_id in ["", "bad\0id", "bad\nid", long_id.as_str()] {
            assert!(matches!(
                SealedProjectStore::open(dir.path(), bad_id, key.clone()),
                Err(Error::Format(_))
            ));
        }

        let store = SealedProjectStore::open(dir.path(), "proj-validate", key).unwrap();

        let long_path = "a".repeat(MAX_LOGICAL_PATH_BYTES + 1);
        let bad_paths = [
            "",
            "/",
            "/abs/path.mp4",
            "trailing/",
            "a//b.mp4",
            ".",
            "..",
            "../escape",
            "a/../b",
            "a/./b",
            "a/..",
            "a\\b",
            "..\\escape",
            "a\0b",
            "a\nb",
            "a\rb",
            long_path.as_str(),
        ];
        for bad in bad_paths {
            assert!(
                matches!(store.put_blob(bad, &b"x"[..]), Err(Error::Format(_))),
                "put_blob should reject {bad:?}"
            );
            assert!(
                matches!(store.open_blob(bad), Err(Error::Format(_))),
                "open_blob should reject {bad:?}"
            );
            assert!(
                matches!(store.read_range(bad, 0, 1), Err(Error::Format(_))),
                "read_range should reject {bad:?}"
            );
            assert!(
                matches!(store.delete_blob(bad), Err(Error::Format(_))),
                "delete_blob should reject {bad:?}"
            );
            assert!(
                matches!(store.has_blob(bad), Err(Error::Format(_))),
                "has_blob should reject {bad:?}"
            );
        }

        let long_db = "d".repeat(MAX_DB_NAME_BYTES + 1);
        for bad_db in [
            "",
            ".",
            "..",
            "sub/project.db",
            "sub\\project.db",
            "/project.db",
            "proj\0.db",
            "proj\n.db",
            long_db.as_str(),
        ] {
            assert!(
                matches!(store.save_db_snapshot(bad_db, b"x"), Err(Error::Format(_))),
                "save_db_snapshot should reject {bad_db:?}"
            );
            assert!(
                matches!(store.load_db_snapshot(bad_db), Err(Error::Format(_))),
                "load_db_snapshot should reject {bad_db:?}"
            );
            assert!(
                matches!(store.delete_db_snapshot(bad_db), Err(Error::Format(_))),
                "delete_db_snapshot should reject {bad_db:?}"
            );
        }
    }

    #[test]
    fn interrupted_write_preserves_committed_blob_and_cleans_temp() {
        struct FailingReader {
            remaining: usize,
        }
        impl Read for FailingReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.remaining == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "simulated mid-stream failure",
                    ));
                }
                let n = buf.len().min(self.remaining);
                buf[..n].fill(0xEE);
                self.remaining -= n;
                Ok(n)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let key = StoreKey::generate().unwrap();
        let store = SealedProjectStore::open(dir.path(), "proj-atomic", key).unwrap();

        let original = deterministic_bytes(150_000, 5);
        store
            .put_blob("media/render.mp4", Cursor::new(&original))
            .unwrap();
        let usage_before = store.disk_usage_bytes().unwrap();

        // Attempt to overwrite with a reader that fails after 90 KiB (>1 full chunk).
        let err = store
            .put_blob("media/render.mp4", FailingReader { remaining: 90_000 })
            .unwrap_err();
        assert!(matches!(err, Error::Io(ref io_err) if io_err.kind() == io::ErrorKind::BrokenPipe));

        // Zero leaked `.tmp.*` files anywhere under `<root>`.
        for path in collect_all_paths(dir.path()) {
            let name = path.file_name().unwrap().to_string_lossy();
            assert!(
                !name.starts_with(".tmp."),
                "temp file leaked after failed put_blob: {}",
                path.display()
            );
        }
        assert_eq!(store.disk_usage_bytes().unwrap(), usage_before);

        // Original committed blob remains 100% intact.
        assert_eq!(
            store
                .read_range("media/render.mp4", 0, original.len())
                .unwrap(),
            original
        );
    }

    #[test]
    fn delete_blob_reclaims_disk_usage_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let key = StoreKey::generate().unwrap();
        let store = SealedProjectStore::open(dir.path(), "proj-quota", key).unwrap();

        assert_eq!(store.disk_usage_bytes().unwrap(), 0);

        let a = deterministic_bytes(150_000, 1);
        let b = deterministic_bytes(100_000, 2);
        let meta_a = store.put_blob("clips/a.mp4", &a[..]).unwrap();
        assert_eq!(store.disk_usage_bytes().unwrap(), meta_a.sealed_len);

        let meta_b = store.put_blob("clips/b.mp4", &b[..]).unwrap();
        assert_eq!(
            store.disk_usage_bytes().unwrap(),
            meta_a.sealed_len + meta_b.sealed_len
        );

        // Overwrite `a` with smaller data -> usage shrinks accurately.
        let a_small = deterministic_bytes(20_000, 3);
        let meta_a2 = store.put_blob("clips/a.mp4", &a_small[..]).unwrap();
        assert_eq!(
            store.disk_usage_bytes().unwrap(),
            meta_a2.sealed_len + meta_b.sealed_len
        );

        // Delete `a` -> reclaims exact `meta_a2.sealed_len` bytes.
        assert!(store.delete_blob("clips/a.mp4").unwrap());
        assert!(!store.delete_blob("clips/a.mp4").unwrap());
        assert!(!store.has_blob("clips/a.mp4").unwrap());
        assert_eq!(store.disk_usage_bytes().unwrap(), meta_b.sealed_len);

        // Delete `b` -> back to 0 bytes.
        assert!(store.delete_blob("clips/b.mp4").unwrap());
        assert_eq!(store.disk_usage_bytes().unwrap(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn concurrent_writers_and_readers_never_observe_torn_data() {
        use std::sync::Arc;

        let dir = tempfile::tempdir().unwrap();
        let key = StoreKey::generate().unwrap();
        let store = Arc::new(SealedProjectStore::open(dir.path(), "proj-conc", key).unwrap());

        let ver_a = vec![0xAAu8; 140_000];
        let ver_b = vec![0xBBu8; 140_000];
        store.put_blob("shared/blob.bin", &ver_a[..]).unwrap();
        store.save_db_snapshot("project.db", &ver_a).unwrap();

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let store = Arc::clone(&store);
            let payload = if tid % 2 == 0 {
                ver_a.clone()
            } else {
                ver_b.clone()
            };
            handles.push(std::thread::spawn(move || {
                for _ in 0..10 {
                    store.put_blob("shared/blob.bin", &payload[..]).unwrap();
                    store.save_db_snapshot("project.db", &payload).unwrap();
                }
            }));
        }
        for _ in 0..4 {
            let store = Arc::clone(&store);
            handles.push(std::thread::spawn(move || {
                for _ in 0..20 {
                    let slice = store.read_range("shared/blob.bin", 60_000, 20_000).unwrap();
                    assert!(
                        slice.iter().all(|&b| b == 0xAA) || slice.iter().all(|&b| b == 0xBB),
                        "reader observed torn blob data across chunk boundary"
                    );
                    let db = store.load_db_snapshot("project.db").unwrap().unwrap();
                    assert_eq!(db.len(), 140_000);
                    assert!(
                        db.iter().all(|&b| b == 0xAA) || db.iter().all(|&b| b == 0xBB),
                        "reader observed torn DB snapshot"
                    );
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        for path in collect_all_paths(dir.path()) {
            let name = path.file_name().unwrap().to_string_lossy();
            assert!(
                !name.starts_with(".tmp."),
                "temp file leaked after concurrent access: {}",
                path.display()
            );
        }
    }
}
