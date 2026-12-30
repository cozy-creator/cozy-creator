//! Zero-copy in-memory `BlobStore` (`cl-1495`): holds intermediate media (`4–512 MiB` images,
//! videos, and `cr-497` step checkpoints) in anonymous OS shared memory (`platform::shm::SharedSlabRo`:
//! Linux sealed `memfd`, macOS unlinked `shm_open`, Windows anonymous `CreateFileMappingW`) so
//! package-to-package calls pass scoped [`BlobId`]s (+ read-only FDs over `SCM_RIGHTS`) with
//! zero disk spools, zero byte copies, and deterministic FD reclamation.
//!
//! Security & isolation invariants:
//! - Every blob entry is strictly namespaced by [`BlobKey`] = `(vault_scope, project_id, actor, sha256)`
//!   so cross-vault, cross-project, and cross-actor SHA-256 guessing is impossible.
//! - Spills to disk ONLY when live RAM usage exceeds the configured ceiling AND BOTH the store
//!   (`spill_dir.is_some()`) AND the caller's [`BlobScope`] (`allow_disk_spill == true`) permit it.
//!   Sealed-vault, `zero_trace`, and local-private project scopes NEVER spill plaintext to disk.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use platform::shm::{SharedSlab, SharedSlabRo};

use crate::ephemeral::Part;

/// Default RAM ceiling for engine-owned intermediate blobs (`1 GiB`).
pub(crate) const DEFAULT_BLOB_STORE_MAX_RAM_BYTES: u64 = 1024 * 1024 * 1024;

/// 32-byte SHA-256 content identity for a blob in [`BlobStore`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct BlobId([u8; 32]);

impl BlobId {
    /// Compute the SHA-256 [`BlobId`] of `data`.
    pub(crate) fn from_bytes(data: &[u8]) -> Self {
        let mut h = tensorfs::sha256::Sha256::new();
        h.update(data);
        Self(h.finish())
    }

    /// Parse a 64-char hex string, `"sha256:<64-hex>"`, or `"blob:<64-hex>"` digest string.
    pub(crate) fn from_digest_str(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let hex = trimmed
            .strip_prefix("sha256:")
            .or_else(|| trimmed.strip_prefix("blob:"))
            .unwrap_or(trimmed);
        if hex.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for (i, chunk) in hex.as_bytes().chunks_exact(2).enumerate() {
            let hi = hex_nibble(chunk[0])?;
            let lo = hex_nibble(chunk[1])?;
            out[i] = (hi << 4) | lo;
        }
        Some(Self(out))
    }

    pub(crate) fn to_hex(self) -> String {
        tensorfs::sha256::hex(&self.0)
    }

    pub(crate) fn artifact_path(self) -> String {
        format!("blob:{}", self.to_hex())
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl fmt::Display for BlobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sha256:{}", self.to_hex())
    }
}

impl fmt::Debug for BlobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlobId({})", self.to_hex())
    }
}

/// Tenant & privacy namespace isolating every [`BlobStore`] entry (`cl-1495`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BlobScope {
    pub vault_scope: Option<String>,
    pub project_id: Option<String>,
    pub actor: String,
    /// True ONLY for unencrypted non-private local runs; ALWAYS false in sealed-vault,
    /// `zero_trace`, or local-private project scopes so plaintext never spills to global disk.
    pub allow_disk_spill: bool,
}

impl BlobScope {
    pub(crate) fn new(
        vault_scope: Option<String>,
        project_id: Option<String>,
        actor: impl Into<String>,
        allow_disk_spill: bool,
    ) -> Self {
        let allow_disk_spill = allow_disk_spill && vault_scope.is_none() && project_id.is_none();
        Self {
            vault_scope,
            project_id,
            actor: actor.into(),
            allow_disk_spill,
        }
    }

    pub(crate) fn key(&self, id: BlobId) -> BlobKey {
        BlobKey {
            vault_scope: self.vault_scope.clone(),
            project_id: self.project_id.clone(),
            actor: self.actor.clone(),
            id,
        }
    }
}

/// Full tenant-scoped key inside [`BlobStore`] (NEVER a global unscoped SHA-256).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BlobKey {
    pub vault_scope: Option<String>,
    pub project_id: Option<String>,
    pub actor: String,
    pub id: BlobId,
}

/// Metadata returned when inserting or inspecting a blob in [`BlobStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlobMeta {
    pub id: BlobId,
    pub length: u64,
    pub media_type: String,
    pub in_ram: bool,
}

/// Exported zero-copy transport handle for a `>= 4 MiB` child media `ByteGrant` (`cl-1495`).
pub(crate) enum ChildBlobExport {
    /// Sealed read-only OS shared-memory mapping sent via `SCM_RIGHTS` / `DuplicateHandle`.
    Slab(Arc<SharedSlabRo>),
    /// Spilled file path (ONLY possible in unencrypted non-private local mode over RAM cap).
    SpilledPath(PathBuf),
}

/// Live accounting snapshot of [`BlobStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlobStoreStats {
    pub live_blobs: usize,
    pub ram_blobs: usize,
    pub spilled_blobs: usize,
    pub ram_bytes: u64,
    pub spilled_bytes: u64,
    pub total_allocations: u64,
    pub total_spills: u64,
}

/// Disk-spilled blob file automatically unlinked when the last reference drops.
struct SpilledBlobFile {
    path: PathBuf,
}

impl Drop for SpilledBlobFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[derive(Clone)]
enum BlobBacking {
    Empty,
    SharedMemory(Arc<SharedSlabRo>),
    InMemory(Arc<[u8]>),
    SpilledFile(Arc<SpilledBlobFile>),
}

impl BlobBacking {
    fn is_in_ram(&self) -> bool {
        matches!(self, Self::Empty | Self::SharedMemory(_) | Self::InMemory(_))
    }
}

struct BlobEntry {
    backing: BlobBacking,
    length: u64,
    media_type: String,
    owners: HashSet<String>,
    seq: u64,
}

struct BlobStoreInner {
    entries: HashMap<BlobKey, BlobEntry>,
    ram_bytes: u64,
    reserved_ram_bytes: u64,
    spilled_bytes: u64,
    total_allocations: u64,
    total_spills: u64,
}

/// RAII atomic RAM budget reservation eliminating `max_ram_bytes` TOCTOU races across concurrent
/// `put_bytes` allocations (`cl-1495`).
struct RamReservation<'a> {
    inner: &'a Mutex<BlobStoreInner>,
    bytes: u64,
}

impl<'a> RamReservation<'a> {
    fn commit(mut self, inner: &mut BlobStoreInner) {
        inner.reserved_ram_bytes = inner.reserved_ram_bytes.saturating_sub(self.bytes);
        inner.ram_bytes = inner.ram_bytes.saturating_add(self.bytes);
        self.bytes = 0;
    }
}

impl Drop for RamReservation<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.reserved_ram_bytes = inner.reserved_ram_bytes.saturating_sub(self.bytes);
        }
    }
}

/// Engine-owned zero-copy intermediate media store (`cl-1495`).
pub(crate) struct BlobStore {
    max_ram_bytes: u64,
    spill_dir: Option<PathBuf>,
    next_seq: AtomicU64,
    inner: Mutex<BlobStoreInner>,
}

impl BlobStore {
    /// Create a [`BlobStore`] with the given RAM ceiling and optional disk-spill directory.
    ///
    /// Pass `spill_dir = None` in encrypted / `zero_trace` mode to guarantee plaintext blobs
    /// never spill to disk.
    pub(crate) fn new(max_ram_bytes: u64, spill_dir: Option<PathBuf>) -> Self {
        Self {
            max_ram_bytes,
            spill_dir,
            next_seq: AtomicU64::new(1),
            inner: Mutex::new(BlobStoreInner {
                entries: HashMap::new(),
                ram_bytes: 0,
                reserved_ram_bytes: 0,
                spilled_bytes: 0,
                total_allocations: 0,
                total_spills: 0,
            }),
        }
    }

    pub(crate) fn default_local(root: &Path) -> Self {
        Self::new(DEFAULT_BLOB_STORE_MAX_RAM_BYTES, Some(root.join("blob-spill")))
    }

    pub(crate) fn default_zero_trace() -> Self {
        Self::new(DEFAULT_BLOB_STORE_MAX_RAM_BYTES, None)
    }

    /// Store `data` in [`BlobStore`] within tenant `scope` under optional `owner` (e.g. a run id).
    ///
    /// Deduplicates strictly within `scope` by `(vault_scope, project_id, actor, sha256)`; when
    /// already present in the exact same scope, O(1)-pins `owner` with zero copies or allocations.
    pub(crate) fn put_bytes(
        &self,
        scope: &BlobScope,
        owner: Option<&str>,
        data: &[u8],
        media_type: &str,
    ) -> io::Result<BlobMeta> {
        let id = BlobId::from_bytes(data);
        let key = scope.key(id);
        let len = data.len() as u64;
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);

        let ram_reservation = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = inner.entries.get_mut(&key) {
                if let Some(owner) = owner {
                    entry.owners.insert(owner.to_owned());
                }
                return Ok(BlobMeta {
                    id,
                    length: entry.length,
                    media_type: entry.media_type.clone(),
                    in_ram: entry.backing.is_in_ram(),
                });
            }
            if len == 0 {
                None
            } else {
                let effective_used = inner.ram_bytes.saturating_add(inner.reserved_ram_bytes);
                if effective_used.saturating_add(len) > self.max_ram_bytes {
                    Self::evict_unowned_ram_locked(&mut inner, len, self.max_ram_bytes);
                }
                let effective_used = inner.ram_bytes.saturating_add(inner.reserved_ram_bytes);
                if effective_used.saturating_add(len) <= self.max_ram_bytes {
                    inner.reserved_ram_bytes = inner.reserved_ram_bytes.saturating_add(len);
                    Some(RamReservation {
                        inner: &self.inner,
                        bytes: len,
                    })
                } else {
                    Self::evict_unowned_spilled_locked(&mut inner);
                    None
                }
            }
        };

        let (backing, is_spill) = if len == 0 {
            (BlobBacking::Empty, false)
        } else if ram_reservation.is_some() {
            match allocate_sealed_slab(seq, data) {
                Ok(slab) => (BlobBacking::SharedMemory(Arc::new(slab)), false),
                Err(_) => (BlobBacking::InMemory(Arc::from(data)), false),
            }
        } else {
            if !scope.allow_disk_spill {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!(
                        "blob store RAM ceiling ({} bytes) exceeded with plaintext disk spill forbidden for encrypted/private scope",
                        self.max_ram_bytes
                    ),
                ));
            }
            let spill_dir = self.spill_dir.as_ref().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!(
                        "blob store RAM ceiling ({} bytes) exceeded with disk spill disabled (zero-trace/encrypted mode)",
                        self.max_ram_bytes
                    ),
                )
            })?;
            let spilled = write_spill_file(spill_dir, id, seq, data)?;
            (BlobBacking::SpilledFile(Arc::new(spilled)), true)
        };

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = inner.entries.get_mut(&key) {
            // Concurrent writer beat us to this exact `(scope, digest)`; `ram_reservation`
            // refunds automatically on drop and our duplicate backing drops outside lock.
            if let Some(owner) = owner {
                existing.owners.insert(owner.to_owned());
            }
            let meta = BlobMeta {
                id,
                length: existing.length,
                media_type: existing.media_type.clone(),
                in_ram: existing.backing.is_in_ram(),
            };
            drop(inner);
            drop(ram_reservation);
            drop(backing);
            return Ok(meta);
        }

        let mut owners = HashSet::new();
        if let Some(owner) = owner {
            owners.insert(owner.to_owned());
        }
        let in_ram = backing.is_in_ram();
        if let Some(res) = ram_reservation {
            res.commit(&mut inner);
        } else if !in_ram {
            inner.spilled_bytes = inner.spilled_bytes.saturating_add(len);
            if is_spill {
                inner.total_spills = inner.total_spills.saturating_add(1);
            }
        }
        inner.total_allocations = inner.total_allocations.saturating_add(1);
        inner.entries.insert(
            key,
            BlobEntry {
                backing,
                length: len,
                media_type: media_type.to_owned(),
                owners,
                seq,
            },
        );
        Ok(BlobMeta {
            id,
            length: len,
            media_type: media_type.to_owned(),
            in_ram,
        })
    }

    /// Read all bytes from `reader` and store them in [`BlobStore`] within `scope`.
    pub(crate) fn put_reader(
        &self,
        scope: &BlobScope,
        owner: Option<&str>,
        reader: &mut dyn Read,
        media_type: &str,
    ) -> io::Result<BlobMeta> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        self.put_bytes(scope, owner, &bytes, media_type)
    }

    fn evict_unowned_ram_locked(inner: &mut BlobStoreInner, incoming: u64, max_ram_bytes: u64) {
        let mut victims: Vec<(u64, BlobKey)> = inner
            .entries
            .iter()
            .filter(|(_, e)| e.owners.is_empty() && e.backing.is_in_ram() && e.length > 0)
            .map(|(key, e)| (e.seq, key.clone()))
            .collect();
        victims.sort_by_key(|(seq, _)| *seq);
        for (_, key) in victims {
            let effective = inner.ram_bytes.saturating_add(inner.reserved_ram_bytes);
            if effective.saturating_add(incoming) <= max_ram_bytes {
                break;
            }
            if let Some(removed) = inner.entries.remove(&key) {
                inner.ram_bytes = inner.ram_bytes.saturating_sub(removed.length);
            }
        }
    }

    fn evict_unowned_spilled_locked(inner: &mut BlobStoreInner) {
        let victims: Vec<BlobKey> = inner
            .entries
            .iter()
            .filter(|(_, e)| e.owners.is_empty() && !e.backing.is_in_ram())
            .map(|(key, _)| key.clone())
            .collect();
        for key in victims {
            if let Some(removed) = inner.entries.remove(&key) {
                inner.spilled_bytes = inner.spilled_bytes.saturating_sub(removed.length);
            }
        }
    }

    pub(crate) fn contains(&self, key: &BlobKey) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .contains_key(key)
    }

    pub(crate) fn meta(&self, key: &BlobKey) -> Option<BlobMeta> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.entries.get(key).map(|e| BlobMeta {
            id: key.id,
            length: e.length,
            media_type: e.media_type.clone(),
            in_ram: e.backing.is_in_ram(),
        })
    }

    /// True ONLY when `key` exists in this exact tenant namespace AND is actively pinned by `owner`.
    pub(crate) fn is_owned_by(&self, key: &BlobKey, owner: &str) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .entries
            .get(key)
            .is_some_and(|e| e.owners.contains(owner))
    }

    /// Borrow or construct a zero-copy export handle for a `>= 4 MiB` child `ByteGrant` (`cl-1495`).
    pub(crate) fn export_for_child_grant(&self, key: &BlobKey) -> io::Result<Option<ChildBlobExport>> {
        let backing = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.entries.get(key).map(|e| e.backing.clone())
        };
        let Some(backing) = backing else {
            return Ok(None);
        };
        match backing {
            BlobBacking::SharedMemory(slab) => Ok(Some(ChildBlobExport::Slab(slab))),
            BlobBacking::InMemory(bytes) => {
                let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
                let slab = allocate_sealed_slab(seq, &bytes)?;
                Ok(Some(ChildBlobExport::Slab(Arc::new(slab))))
            }
            BlobBacking::SpilledFile(spilled) => {
                Ok(Some(ChildBlobExport::SpilledPath(spilled.path.clone())))
            }
            BlobBacking::Empty => Ok(None),
        }
    }

    /// Copy the blob's bytes into a `Vec<u8>`.
    pub(crate) fn read_bytes(&self, key: &BlobKey) -> io::Result<Vec<u8>> {
        let backing = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner
                .entries
                .get(key)
                .map(|e| e.backing.clone())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("blob {} absent", key.id))
                })?
        };
        match backing {
            BlobBacking::Empty => Ok(Vec::new()),
            BlobBacking::SharedMemory(slab) => Ok(slab.as_slice().to_vec()),
            BlobBacking::InMemory(bytes) => Ok(bytes.to_vec()),
            BlobBacking::SpilledFile(spilled) => fs::read(&spilled.path),
        }
    }

    /// Open a zero-copy seekable [`Part`] for streaming without copying bytes or touching disk
    /// (unless spilled).
    pub(crate) fn open_part(&self, key: &BlobKey) -> io::Result<Part> {
        let backing = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner
                .entries
                .get(key)
                .map(|e| e.backing.clone())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("blob {} absent", key.id))
                })?
        };
        match backing {
            BlobBacking::Empty => Ok(Part::Bytes(Arc::from(&[][..]), 0)),
            BlobBacking::SharedMemory(slab) => Ok(Part::Shared(slab, 0)),
            BlobBacking::InMemory(bytes) => Ok(Part::Bytes(bytes, 0)),
            BlobBacking::SpilledFile(spilled) => Ok(Part::File(File::open(&spilled.path)?)),
        }
    }

    /// O(1)-pin `key` under `owner` (used when transferring child media ownership to a parent).
    pub(crate) fn pin_for_owner(&self, key: &BlobKey, owner: &str) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = inner.entries.get_mut(key) else {
            return false;
        };
        entry.owners.insert(owner.to_owned());
        true
    }

    /// Remove `owner` from a single `key`; immediately drops the blob if its owner set becomes empty.
    pub(crate) fn unpin_owner_blob(&self, key: &BlobKey, owner: &str) {
        let dropped = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let should_remove = inner
                .entries
                .get_mut(key)
                .is_some_and(|e| e.owners.remove(owner) && e.owners.is_empty());
            if should_remove {
                inner.entries.remove(key).map(|entry| {
                    if entry.backing.is_in_ram() {
                        inner.ram_bytes = inner.ram_bytes.saturating_sub(entry.length);
                    } else {
                        inner.spilled_bytes = inner.spilled_bytes.saturating_sub(entry.length);
                    }
                    entry
                })
            } else {
                None
            }
        };
        drop(dropped);
    }

    /// Release all blob ownership held by `owner` within `vault_scope`; any blob whose owner set
    /// becomes empty is immediately dropped (unmapping shared memory, closing its `memfd` FD, or
    /// unlinking its spill file).
    pub(crate) fn release_owner(&self, vault_scope: Option<&str>, owner: &str) {
        let mut dropped = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut to_remove = Vec::new();
            for (key, entry) in &mut inner.entries {
                if key.vault_scope.as_deref() != vault_scope {
                    continue;
                }
                if entry.owners.remove(owner) && entry.owners.is_empty() {
                    to_remove.push(key.clone());
                }
            }
            for key in to_remove {
                if let Some(entry) = inner.entries.remove(&key) {
                    if entry.backing.is_in_ram() {
                        inner.ram_bytes = inner.ram_bytes.saturating_sub(entry.length);
                    } else {
                        inner.spilled_bytes = inner.spilled_bytes.saturating_sub(entry.length);
                    }
                    dropped.push(entry);
                }
            }
        }
        // Drop backings outside the mutex so munmap/close/unlink never contend on lock.
        drop(dropped);
    }

    /// Unconditionally purge every blob belonging to sealed `vault_scope` (called on vault lock).
    pub(crate) fn purge_vault_scope(&self, vault_scope: &str) {
        let mut dropped = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<BlobKey> = inner
                .entries
                .keys()
                .filter(|k| k.vault_scope.as_deref() == Some(vault_scope))
                .cloned()
                .collect();
            for key in keys {
                if let Some(entry) = inner.entries.remove(&key) {
                    if entry.backing.is_in_ram() {
                        inner.ram_bytes = inner.ram_bytes.saturating_sub(entry.length);
                    } else {
                        inner.spilled_bytes = inner.spilled_bytes.saturating_sub(entry.length);
                    }
                    dropped.push(entry);
                }
            }
        }
        drop(dropped);
    }

    /// Unconditionally purge every blob (including memo-pinned blobs) belonging to private
    /// `project_id` (called on `close_private_storage` / `erase_project`).
    pub(crate) fn purge_project(&self, project_id: &str) {
        let mut dropped = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<BlobKey> = inner
                .entries
                .keys()
                .filter(|k| k.project_id.as_deref() == Some(project_id))
                .cloned()
                .collect();
            for key in keys {
                if let Some(entry) = inner.entries.remove(&key) {
                    if entry.backing.is_in_ram() {
                        inner.ram_bytes = inner.ram_bytes.saturating_sub(entry.length);
                    } else {
                        inner.spilled_bytes = inner.spilled_bytes.saturating_sub(entry.length);
                    }
                    dropped.push(entry);
                }
            }
        }
        drop(dropped);
    }

    /// Unconditionally clear every blob in the store (called on `flush_and_lock_sealed` / `wipe_ephemeral`).
    pub(crate) fn clear_all(&self) {
        let drained = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.ram_bytes = 0;
            inner.spilled_bytes = 0;
            std::mem::take(&mut inner.entries)
        };
        drop(drained);
    }

    pub(crate) fn stats(&self) -> BlobStoreStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ram_blobs = inner
            .entries
            .values()
            .filter(|e| e.backing.is_in_ram())
            .count();
        let spilled_blobs = inner.entries.len().saturating_sub(ram_blobs);
        BlobStoreStats {
            live_blobs: inner.entries.len(),
            ram_blobs,
            spilled_blobs,
            ram_bytes: inner.ram_bytes,
            spilled_bytes: inner.spilled_bytes,
            total_allocations: inner.total_allocations,
            total_spills: inner.total_spills,
        }
    }
}

fn allocate_sealed_slab(seq: u64, data: &[u8]) -> io::Result<SharedSlabRo> {
    let mut slab =
        SharedSlab::create(&format!("cozy-blob-{seq}"), data.len()).map_err(io::Error::from)?;
    slab.as_mut_slice().copy_from_slice(data);
    slab.seal().map_err(io::Error::from)
}

fn write_spill_file(
    spill_dir: &Path,
    id: BlobId,
    seq: u64,
    data: &[u8],
) -> io::Result<SpilledBlobFile> {
    fs::create_dir_all(spill_dir)?;
    let path = spill_dir.join(format!("{}-{seq}.blob", id.to_hex()));
    let mut file =
        platform::durable::Mode::mode(OpenOptions::new().write(true).create_new(true), 0o600)
            .open(&path)?;
    if let Err(err) = file.write_all(data) {
        drop(file);
        let _ = fs::remove_file(&path);
        return Err(err);
    }
    drop(file);
    Ok(SpilledBlobFile { path })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};

    /// The memory file behind `key`, as `(device, inode)`: a duplicated or received descriptor has the same.
    #[cfg(target_os = "linux")]
    fn memfd_of(store: &BlobStore, key: &BlobKey) -> (u64, u64) {
        use std::os::{fd::{AsFd, AsRawFd}, unix::fs::MetadataExt};
        let Some(ChildBlobExport::Slab(slab)) = store.export_for_child_grant(key).unwrap() else {
            panic!("expected SharedSlabRo export");
        };
        let meta = fs::metadata(format!("/proc/self/fd/{}", slab.as_fd().as_raw_fd())).unwrap();
        (meta.dev(), meta.ino())
    }

    /// This process's open descriptors of `memfds` only: tests running beside this one open and close others.
    #[cfg(target_os = "linux")]
    fn open_fds_of(memfds: &HashSet<(u64, u64)>) -> usize {
        use std::os::unix::fs::MetadataExt;
        fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|fd| fs::metadata(fd.ok()?.path()).ok())
            .filter(|meta| memfds.contains(&(meta.dev(), meta.ino())))
            .count()
    }

    fn local_scope(actor: &str) -> BlobScope {
        BlobScope::new(None, None, actor, true)
    }

    #[test]
    fn blob_store_zero_copy_memfd_roundtrip_scm_rights_and_zero_fd_leaks() {
        let dir = tempfile::tempdir().unwrap();
        let spill_dir = dir.path().join("spill");
        let store = BlobStore::new(64 << 20, Some(spill_dir.clone()));
        let scope = local_scope("actor-a");

        // 1. Round-trip 1 MiB blob via shared memory (`memfd` on Linux, `shm_open` on macOS,
        //    anonymous file mapping on Windows) and verify zero disk spill directory created.
        let payload: Vec<u8> = (0..(1 << 20)).map(|i| (i % 251) as u8).collect();
        let meta = store
            .put_bytes(&scope, Some("child-1"), &payload, "image/png")
            .expect("put_bytes in RAM");
        let key = scope.key(meta.id);
        assert!(meta.in_ram);
        assert_eq!(meta.length, payload.len() as u64);
        assert!(!spill_dir.exists(), "RAM blob must never create disk spill dir");
        #[cfg(target_os = "linux")]
        let mut memfds = HashSet::from([memfd_of(&store, &key)]);

        // Tenant isolation: another actor/project/vault MUST NOT see actor-a's blob!
        assert!(!store.contains(&local_scope("actor-b").key(meta.id)));
        assert!(!store.contains(&BlobScope::new(Some("vault-1".into()), None, "actor-a", false).key(meta.id)));
        assert!(!store.contains(&BlobScope::new(None, Some("proj-1".into()), "actor-a", false).key(meta.id)));

        // O(1) dedup + owner transfer to parent.
        assert!(store.pin_for_owner(&key, "parent-1"));
        store.release_owner(None, "child-1");
        assert!(
            store.contains(&key),
            "blob must remain alive while parent-1 still owns it"
        );

        // Zero-copy Part read + seek.
        let mut part = store.open_part(&key).expect("open_part");
        let mut head = [0u8; 16];
        part.read_exact(&mut head).unwrap();
        assert_eq!(&head[..], &payload[..16]);
        part.seek(SeekFrom::End(-16)).unwrap();
        let mut tail = [0u8; 16];
        part.read_exact(&mut tail).unwrap();
        assert_eq!(&tail[..], &payload[payload.len() - 16..]);
        drop(part);

        // Cross-process SCM_RIGHTS / DuplicateHandle slab transfer over LocalStream pair.
        let (tx, rx) = platform::ipc::pair().expect("ipc pair");
        let ChildBlobExport::Slab(slab) = store
            .export_for_child_grant(&key)
            .expect("export")
            .expect("slab present")
        else {
            panic!("expected SharedSlabRo export");
        };
        platform::shm::send_slab_fd(&tx, &slab).expect("send_slab_fd");
        let received = platform::shm::recv_slab_fd(&rx).expect("recv_slab_fd");
        assert_eq!(received.as_slice(), payload.as_slice());
        drop((slab, received, tx, rx));

        // Releasing parent-1 immediately frees the blob and closes its FD.
        store.release_owner(None, "parent-1");
        assert!(!store.contains(&key));
        assert_eq!(store.stats().live_blobs, 0);
        assert_eq!(store.stats().ram_bytes, 0);

        // 2. Verify ZERO FD leaks across 100 consecutive allocations & releases!
        for i in 0..100u32 {
            let mut buf = vec![0u8; 64 * 1024];
            buf[0..4].copy_from_slice(&i.to_le_bytes());
            let owner = format!("run-{i}");
            let m = store
                .put_bytes(&scope, Some(&owner), &buf, "application/octet-stream")
                .expect("allocate blob");
            let k = scope.key(m.id);
            assert!(m.in_ram);
            assert_eq!(store.read_bytes(&k).unwrap(), buf);
            #[cfg(target_os = "linux")]
            {
                let memfd = memfd_of(&store, &k);
                assert_eq!(open_fds_of(&HashSet::from([memfd])), 1, "a stored blob holds one FD");
                assert!(memfds.insert(memfd), "each blob has its own memfd");
            }
            store.release_owner(None, &owner);
            assert!(!store.contains(&k));
        }
        assert_eq!(store.stats().live_blobs, 0);
        assert_eq!(store.stats().ram_bytes, 0);
        #[cfg(target_os = "linux")]
        assert_eq!(open_fds_of(&memfds), 0, "zero FD leaks across {} memfd blobs", memfds.len());
    }

    #[test]
    fn blob_store_spills_cleanly_over_ram_cap_and_forbids_spill_for_private_and_zero_trace() {
        let dir = tempfile::tempdir().unwrap();
        let spill_dir = dir.path().join("spill");
        // Tiny 256 KiB RAM cap to exercise disk spill deterministically.
        let store = BlobStore::new(256 * 1024, Some(spill_dir.clone()));
        let pub_scope = local_scope("actor-a");

        let b1 = vec![0x11u8; 200 * 1024];
        let b2 = vec![0x22u8; 200 * 1024];
        let m1 = store.put_bytes(&pub_scope, Some("r1"), &b1, "image/png").unwrap();
        let m2 = store.put_bytes(&pub_scope, Some("r2"), &b2, "image/png").unwrap();
        assert!(m1.in_ram, "first 200 KiB blob fits in 256 KiB RAM cap");
        assert!(!m2.in_ram, "second 200 KiB blob must spill to disk");
        assert_eq!(store.stats().ram_blobs, 1);
        assert_eq!(store.stats().spilled_blobs, 1);
        assert_eq!(store.stats().total_spills, 1);
        assert_eq!(store.read_bytes(&pub_scope.key(m2.id)).unwrap(), b2);

        // Private project scope on the SAME local store MUST refuse plaintext disk spill!
        let priv_scope = BlobScope::new(None, Some("priv-proj-1".into()), "actor-a", true);
        assert!(!priv_scope.allow_disk_spill);
        let err = store
            .put_bytes(&priv_scope, Some("pr1"), &[0x55u8; 100 * 1024], "image/png")
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::OutOfMemory);
        assert_eq!(
            store.stats().spilled_blobs,
            1,
            "private project blob must NEVER write plaintext spill file"
        );

        // Releasing r2 unlinks the spill file immediately.
        store.release_owner(None, "r2");
        assert_eq!(store.stats().spilled_blobs, 0);
        assert_eq!(store.stats().spilled_bytes, 0);
        let remaining_spill_files = fs::read_dir(&spill_dir).unwrap().count();
        assert_eq!(remaining_spill_files, 0, "spilled file must unlink on release");

        // Zero-trace / encrypted mode (`spill_dir = None`) refuses plaintext disk spill cleanly!
        let zt = BlobStore::new(128 * 1024, None);
        let v_scope = BlobScope::new(Some("project:v1".into()), None, "actor-a", false);
        let _ok = zt.put_bytes(&v_scope, Some("z1"), &[0x33u8; 64 * 1024], "image/png").unwrap();
        let err = zt
            .put_bytes(&v_scope, Some("z2"), &[0x44u8; 100 * 1024], "image/png")
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::OutOfMemory);

        // Purging vault scope immediately frees every blob in that scope.
        zt.purge_vault_scope("project:v1");
        assert_eq!(zt.stats().live_blobs, 0);
        assert_eq!(zt.stats().ram_bytes, 0);
    }

    #[test]
    fn blob_store_concurrent_allocations_respect_max_ram_bytes_without_toctou() {
        let store = Arc::new(BlobStore::new(256 * 1024, None));
        let mut handles = Vec::new();
        for t in 0..8u8 {
            let store = Arc::clone(&store);
            handles.push(std::thread::spawn(move || {
                let scope = BlobScope::new(None, Some("priv".into()), format!("actor-{t}"), false);
                let data = vec![t + 1; 100 * 1024];
                store.put_bytes(&scope, Some("r"), &data, "application/octet-stream")
            }));
        }
        let mut ok_count = 0usize;
        for h in handles {
            if h.join().unwrap().is_ok() {
                ok_count += 1;
            }
        }
        assert!(ok_count <= 2, "256 KiB cap must admit at most two 100 KiB blobs, got {ok_count}");
        assert!(store.stats().ram_bytes <= 256 * 1024);
    }
}
