//! Persistent zero-knowledge encrypted project vault store (`<engine_root>/vaults/`).
//!
//! Strictly isolated from TensorFS model caches so [`crate::reclaim`] never evicts user vault
//! ciphertext, and enabled only on local machines with `machine.vault_enabled = true` (never on
//! ephemeral `--rental` pods).
use std::{
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use api::{
    error::Error,
    machine::{
        VaultBlobPutAnswer, VaultGenerationPurgeAnswer, VaultKeybagAck, VaultList,
        VaultLogAppendAnswer, VaultLogBatch, VaultLogEntry, VaultLogEnvelope, VaultRotation,
        VaultSummary,
    },
};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use platform::durable;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};

/// Default ciphertext storage quota across all vaults on this machine (100 GiB).
pub(crate) const DEFAULT_QUOTA_BYTES: u64 = 100u64 << 30;
/// Maximum accepted size of a portable `keybag.json` (64 KiB, matching `project-vault`).
pub(crate) const MAX_KEYBAG_BYTES: usize = 64 * 1024;
/// Maximum accepted size of a single encrypted CRDT log envelope ciphertext field (16 MiB).
pub(crate) const MAX_ENVELOPE_BYTES: usize = 16 << 20;
/// Maximum number of blob IDs checked in a single `POST /blobs/held` request.
pub(crate) const MAX_HELD_BATCH: usize = 10_000;
const DEFAULT_LOG_LIMIT: u32 = 256;
const MAX_LOG_LIMIT: u32 = 1000;
const MIN_GCM_TAG_BYTES: usize = 16;

/// Persistent SQLite-indexed zero-knowledge vault store rooted at `<engine_root>/vaults/`.
pub(crate) struct VaultStore {
    root: PathBuf,
    quota_bytes: u64,
    conn: Mutex<Connection>,
}

fn keybag_changed() -> Error {
    Error::conflict("vault_keybag_changed", "This backup's keys changed meanwhile. Sync again.")
}

/// What a keybag is known by, quoted as an `ETag` is.
pub(crate) fn keybag_tag(raw_json: &[u8]) -> String {
    format!("\"{}\"", api::ids::Digest::of(raw_json))
}

impl VaultStore {
    /// Opens or initializes the vault store strictly under `root` with a `quota_bytes` ceiling.
    pub(crate) fn open(root: &Path, quota_bytes: u64) -> io::Result<Self> {
        durable::private_dir(root).map_err(io::Error::from)?;
        let db_path = root.join("vaults.sqlite3");
        let conn = Connection::open(&db_path).map_err(sqlite_io)?;
        conn.busy_timeout(Duration::from_secs(30))
            .map_err(sqlite_io)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=FULL;
             PRAGMA foreign_keys=ON;

             CREATE TABLE IF NOT EXISTS vaults (
                 vault_id TEXT PRIMARY KEY,
                 generation INTEGER NOT NULL DEFAULT 0,
                 keybag_bytes INTEGER NOT NULL DEFAULT 0,
                 next_seq INTEGER NOT NULL DEFAULT 1,
                 updated_at_ms INTEGER NOT NULL DEFAULT 0
             );

             CREATE TABLE IF NOT EXISTS active_keybags (
                 vault_id TEXT PRIMARY KEY REFERENCES vaults(vault_id) ON DELETE CASCADE,
                 raw BLOB NOT NULL
             );

             CREATE TABLE IF NOT EXISTS log_envelopes (
                 vault_id TEXT NOT NULL,
                 seq INTEGER NOT NULL,
                 envelope_id TEXT NOT NULL,
                 generation INTEGER NOT NULL,
                 kind TEXT NOT NULL,
                 nonce TEXT NOT NULL,
                 ciphertext TEXT NOT NULL,
                 size_bytes INTEGER NOT NULL,
                 received_at_ms INTEGER NOT NULL,
                 PRIMARY KEY (vault_id, seq),
                 UNIQUE (vault_id, envelope_id),
                 FOREIGN KEY (vault_id) REFERENCES vaults(vault_id) ON DELETE CASCADE
             );

             CREATE INDEX IF NOT EXISTS idx_log_envelopes_gen
                 ON log_envelopes(vault_id, generation);

             CREATE TABLE IF NOT EXISTS blobs (
                 vault_id TEXT NOT NULL,
                 blob_id TEXT NOT NULL,
                 generation INTEGER NOT NULL,
                 size_bytes INTEGER NOT NULL,
                 stored_at_ms INTEGER NOT NULL,
                 PRIMARY KEY (vault_id, blob_id),
                 FOREIGN KEY (vault_id) REFERENCES vaults(vault_id) ON DELETE CASCADE
             );

             CREATE INDEX IF NOT EXISTS idx_blobs_gen
                 ON blobs(vault_id, generation);",
        )
        .map_err(sqlite_io)?;
        sweep_stale_tmp_blobs(root);
        Ok(Self {
            root: root.to_path_buf(),
            quota_bytes,
            conn: Mutex::new(conn),
        })
    }

    /// Lists all vaults held by this store along with global quota accounting.
    pub(crate) fn list_vaults(&self) -> Result<VaultList, Error> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn
            .prepare(
                "SELECT
                     v.vault_id,
                     v.generation,
                     v.next_seq,
                     v.keybag_bytes
                         + COALESCE((SELECT SUM(e.size_bytes) FROM log_envelopes e WHERE e.vault_id = v.vault_id), 0)
                         + COALESCE((SELECT SUM(b.size_bytes) FROM blobs b WHERE b.vault_id = v.vault_id), 0),
                     v.updated_at_ms
                 FROM vaults v
                 ORDER BY v.vault_id ASC",
            )
            .map_err(sqlite_err)?;
        let rows = stmt
            .query_map([], |row| {
                let vault_id: String = row.get(0)?;
                let generation = i64_to_u64(row.get::<_, i64>(1)?);
                let next_seq = i64_to_u64(row.get::<_, i64>(2)?);
                let bytes = i64_to_u64(row.get::<_, i64>(3)?);
                let updated_at_ms: i64 = row.get(4)?;
                Ok(VaultSummary {
                    vault_id,
                    generation,
                    atomic_rotation: true,
                    latest_seq: next_seq.saturating_sub(1),
                    bytes,
                    updated_at_ms,
                })
            })
            .map_err(sqlite_err)?;
        let mut vaults = Vec::new();
        let mut used_bytes = 0u64;
        for row in rows {
            let summary = row.map_err(sqlite_err)?;
            used_bytes = used_bytes.saturating_add(summary.bytes);
            vaults.push(summary);
        }
        Ok(VaultList {
            vaults,
            used_bytes,
            quota_bytes: self.quota_bytes,
        })
    }

    /// Initial keybag or rewrap, in place of the one whose [`keybag_tag`] is `replaces` (`None`: of none). A non-empty log needs an
    /// atomic replacement snapshot to rotate, including when the request comes from an older controller.
    pub(crate) fn put_keybag(
        &self,
        vault_id: &str,
        raw_json: &[u8],
        replaces: Option<&str>,
    ) -> Result<VaultKeybagAck, Error> {
        validate_hex64("vault_id", vault_id)?;
        let generation = keybag_generation(raw_json)?;
        let gen_i64 = validate_generation(generation)?;
        let new_bytes = raw_json.len() as u64;
        let new_bytes_i64 = u64_to_i64(new_bytes)?;

        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(sqlite_err)?;

        let existing: Option<(i64, i64, i64)> = tx
            .query_row(
                "SELECT generation, keybag_bytes, next_seq FROM vaults WHERE vault_id = ?1",
                [vault_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .map_err(sqlite_err)?;

        let old_bytes = match existing {
            Some((current_gen, old_keybag_bytes, next_seq)) => {
                if current_gen > 0 && gen_i64 > current_gen && next_seq > 1 {
                    return Err(Error::conflict(
                        "vault_snapshot_required",
                        "Publish a complete snapshot when rotating an existing backup. Update Cozy on the sending machine.",
                    ));
                }
                if gen_i64 < current_gen {
                    return Err(Error::conflict(
                        "vault_generation_downgrade",
                        format!(
                            "refusing keybag generation downgrade from {current_gen} to {generation}"
                        ),
                    ));
                }
                i64_to_u64(old_keybag_bytes)
            }
            None => 0,
        };
        if self.held_keybag(&tx, vault_id)?.map(|raw| keybag_tag(&raw)).as_deref() != replaces {
            return Err(keybag_changed());
        }

        let used = total_used_bytes(&tx)?;
        check_quota(used, old_bytes, new_bytes, self.quota_bytes)?;

        let now = now_ms();
        tx.execute(
            "INSERT INTO vaults(vault_id, generation, keybag_bytes, next_seq, updated_at_ms)
             VALUES(?1, ?2, ?3, 1, ?4)
             ON CONFLICT(vault_id) DO UPDATE SET
                 generation = excluded.generation,
                 keybag_bytes = excluded.keybag_bytes,
                 updated_at_ms = excluded.updated_at_ms",
            params![vault_id, gen_i64, new_bytes_i64, now],
        )
        .map_err(sqlite_err)?;
        tx.execute(
            "INSERT OR REPLACE INTO active_keybags(vault_id, raw) VALUES(?1, ?2)",
            params![vault_id, raw_json],
        )
        .map_err(sqlite_err)?;
        tx.commit().map_err(sqlite_err)?;

        Ok(VaultKeybagAck {
            vault_id: vault_id.to_owned(),
            generation,
            bytes: new_bytes,
        })
    }

    /// Reads the stored encrypted keybag JSON bytes for `vault_id`.
    pub(crate) fn get_keybag(&self, vault_id: &str) -> Result<Vec<u8>, Error> {
        validate_hex64("vault_id", vault_id)?;
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        self.held_keybag(&conn, vault_id)?.ok_or_else(|| {
            Error::not_found("vault_keybag_not_found", "no keybag is stored for this vault")
        })
    }

    fn held_keybag(&self, conn: &Connection, vault_id: &str) -> Result<Option<Vec<u8>>, Error> {
        // Prior stores kept the keybag in a file. Keep it readable until the first
        // transactional write. New keybags and generation pointers share one WAL.
        if let Some(raw) = conn
            .query_row(
                "SELECT raw FROM active_keybags WHERE vault_id = ?1",
                [vault_id],
                |row| row.get::<_, Vec<u8>>(0),
            )
            .optional()
            .map_err(sqlite_err)?
        {
            return Ok(Some(raw));
        }
        let has_keybag: Option<i64> = conn
            .query_row(
                "SELECT keybag_bytes FROM vaults WHERE vault_id = ?1",
                [vault_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(sqlite_err)?;
        if has_keybag.unwrap_or(0) <= 0 {
            return Ok(None);
        }
        // There is one: a file that is missing says nothing else.
        fs::read(self.vault_dir(vault_id).join("keybag.json")).map(Some).map_err(io_err)
    }

    /// Idempotently appends an encrypted CRDT log envelope, deduplicating on `envelope_id` and
    /// assigning a strictly monotonic per-vault `seq: u64`.
    pub(crate) fn append_log(
        &self,
        vault_id: &str,
        env: &VaultLogEnvelope,
    ) -> Result<VaultLogAppendAnswer, Error> {
        self.append(vault_id, env, None)
    }

    pub(crate) fn rotate(
        &self,
        vault_id: &str,
        rotation: &VaultRotation,
    ) -> Result<VaultLogAppendAnswer, Error> {
        if rotation.snapshot.kind != "snapshot"
            || keybag_generation(rotation.keybag.as_bytes())? != rotation.snapshot.generation
        {
            return Err(Error::validation(
                "vault_snapshot_required",
                "A rotation requires a snapshot sealed for the new keybag generation.",
            ));
        }
        self.append(vault_id, &rotation.snapshot, Some(rotation))
    }

    fn append(
        &self,
        vault_id: &str,
        env: &VaultLogEnvelope,
        rotation: Option<&VaultRotation>,
    ) -> Result<VaultLogAppendAnswer, Error> {
        validate_hex64("vault_id", vault_id)?;
        validate_hex64("envelope_id", &env.envelope_id)?;
        let gen_i64 = validate_generation(env.generation)?;
        if env.kind != "delta" && env.kind != "snapshot" {
            return Err(Error::validation(
                "vault_envelope_invalid",
                "envelope kind must be \"delta\" or \"snapshot\"",
            ));
        }
        validate_hex24("nonce", &env.nonce)?;
        if env.ciphertext.is_empty() || env.ciphertext.len() > MAX_ENVELOPE_BYTES {
            return Err(Error::validation(
                "vault_envelope_invalid",
                format!("envelope ciphertext must be between 1 and {MAX_ENVELOPE_BYTES} bytes"),
            ));
        }
        let decoded_ct = STANDARD.decode(&env.ciphertext).map_err(|_| {
            Error::validation(
                "vault_envelope_invalid",
                "envelope ciphertext must be valid base64",
            )
        })?;
        if decoded_ct.len() < MIN_GCM_TAG_BYTES {
            return Err(Error::validation(
                "vault_envelope_invalid",
                "envelope ciphertext is shorter than an AEAD authentication tag",
            ));
        }

        let size_bytes =
            (env.envelope_id.len() + env.kind.len() + env.nonce.len() + env.ciphertext.len())
                as u64;
        let size_i64 = u64_to_i64(size_bytes)?;

        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(sqlite_err)?;

        let active: i64 = tx
            .query_row(
                "SELECT generation FROM vaults WHERE vault_id = ?1",
                [vault_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(sqlite_err)?
            .unwrap_or(0);
        if let Some(request) = rotation {
            // By its id: another log can have as many entries.
            let last_entry: Option<String> = tx
                .query_row(
                    "SELECT envelope_id FROM log_envelopes WHERE vault_id = ?1 ORDER BY seq DESC LIMIT 1",
                    [vault_id],
                    |row| row.get(0),
                )
                .optional()
                .map_err(sqlite_err)?;
            if active == 0 || active >= gen_i64 || last_entry != request.last_entry {
                return Err(Error::conflict(
                    "vault_rotation_conflict",
                    "The backup changed before rotation. Resolve pending changes before rotating.",
                ));
            }
            if self.held_keybag(&tx, vault_id)?.is_none_or(|raw| keybag_tag(&raw) != request.replaces) {
                return Err(keybag_changed());
            }
            let mut blob_size = tx.prepare(
                "SELECT size_bytes FROM blobs WHERE vault_id = ?1 AND generation = ?2 AND blob_id = ?3"
            ).map_err(sqlite_err)?;
            for blob_id in &request.blob_ids {
                validate_hex64("blob_id", blob_id)?;
                let size = blob_size
                    .query_row(params![vault_id, gen_i64, blob_id], |row| {
                        row.get::<_, i64>(0)
                    })
                    .optional()
                    .map_err(sqlite_err)?;
                if !size.is_some_and(|n| {
                    self.blob_path(vault_id, blob_id)
                        .metadata()
                        .is_ok_and(|m| m.is_file() && m.len() == i64_to_u64(n))
                }) {
                    return Err(Error::conflict(
                        "vault_rotation_incomplete",
                        "Upload all snapshot media before rotating.",
                    ));
                }
            }
            tx.execute(
                "INSERT OR REPLACE INTO active_keybags(vault_id, raw) VALUES(?1, ?2)",
                params![vault_id, request.keybag.as_bytes()],
            )
            .map_err(sqlite_err)?;
            tx.execute(
                "UPDATE vaults SET generation = ?2, keybag_bytes = ?3 WHERE vault_id = ?1",
                params![vault_id, gen_i64, request.keybag.len() as i64],
            )
            .map_err(sqlite_err)?;
        } else if active > 0 && active != gen_i64 {
            return Err(Error::conflict(
                "vault_generation_mismatch",
                "This envelope is not for the active backup generation.",
            ));
        }

        let existing: Option<(i64, i64, String, String, String)> = tx
            .query_row(
                "SELECT seq, generation, kind, nonce, ciphertext
                 FROM log_envelopes
                 WHERE vault_id = ?1 AND envelope_id = ?2",
                params![vault_id, &env.envelope_id],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                    ))
                },
            )
            .optional()
            .map_err(sqlite_err)?;

        if let Some((seq, stored_gen, stored_kind, stored_nonce, stored_ct)) = existing {
            if stored_gen == gen_i64
                && stored_kind == env.kind
                && stored_nonce == env.nonce
                && stored_ct == env.ciphertext
            {
                return Ok(VaultLogAppendAnswer {
                    seq: i64_to_u64(seq),
                    envelope_id: env.envelope_id.clone(),
                    created: false,
                });
            }
            return Err(Error::conflict(
                "vault_envelope_conflict",
                "envelope_id already exists with different ciphertext payload",
            ));
        }

        let used = total_used_bytes(&tx)?;
        check_quota(used, 0, size_bytes, self.quota_bytes)?;

        let now = now_ms();
        tx.execute(
            "INSERT OR IGNORE INTO vaults(vault_id, generation, keybag_bytes, next_seq, updated_at_ms)
             VALUES(?1, 0, 0, 1, ?2)",
            params![vault_id, now],
        )
        .map_err(sqlite_err)?;

        let seq_i64: i64 = tx
            .query_row(
                "SELECT next_seq FROM vaults WHERE vault_id = ?1",
                [vault_id],
                |row| row.get(0),
            )
            .map_err(sqlite_err)?;
        let next_seq_i64 = seq_i64.checked_add(1).ok_or_else(|| {
            Error::capacity("vault_seq_exhausted", "vault log sequence number exhausted")
        })?;

        tx.execute(
            "UPDATE vaults SET next_seq = ?2, updated_at_ms = ?3 WHERE vault_id = ?1",
            params![vault_id, next_seq_i64, now],
        )
        .map_err(sqlite_err)?;

        tx.execute(
            "INSERT INTO log_envelopes(
                 vault_id, seq, envelope_id, generation, kind, nonce, ciphertext, size_bytes, received_at_ms
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                vault_id,
                seq_i64,
                &env.envelope_id,
                gen_i64,
                &env.kind,
                &env.nonce,
                &env.ciphertext,
                size_i64,
                now
            ],
        )
        .map_err(sqlite_err)?;
        tx.commit().map_err(sqlite_err)?;

        Ok(VaultLogAppendAnswer {
            seq: i64_to_u64(seq_i64),
            envelope_id: env.envelope_id.clone(),
            created: true,
        })
    }

    /// Reads an ordered batch of encrypted log envelopes with `seq > after_seq`.
    pub(crate) fn read_log(
        &self,
        vault_id: &str,
        after_seq: u64,
        limit: u32,
    ) -> Result<VaultLogBatch, Error> {
        validate_hex64("vault_id", vault_id)?;
        let after_i64 = u64_to_i64(after_seq)?;
        let clamped = if limit == 0 {
            DEFAULT_LOG_LIMIT
        } else {
            limit.min(MAX_LOG_LIMIT)
        };
        let fetch_limit = i64::from(clamped) + 1;

        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let (next_seq, active) = conn
            .query_row(
                "SELECT next_seq, generation FROM vaults WHERE vault_id = ?1",
                [vault_id],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)),
            )
            .optional()
            .map_err(sqlite_err)?
            .unwrap_or((1, 0));
        let latest_seq = i64_to_u64(next_seq).saturating_sub(1);

        let mut stmt = conn
            .prepare(
                "SELECT seq, envelope_id, generation, kind, nonce, ciphertext, received_at_ms
                 FROM log_envelopes
                 WHERE vault_id = ?1 AND seq > ?2 AND (?3 = 0 OR generation = ?3)
                 ORDER BY seq ASC
                 LIMIT ?4",
            )
            .map_err(sqlite_err)?;
        let rows = stmt
            .query_map(params![vault_id, after_i64, active, fetch_limit], |row| {
                Ok(VaultLogEntry {
                    seq: i64_to_u64(row.get::<_, i64>(0)?),
                    envelope: VaultLogEnvelope {
                        envelope_id: row.get(1)?,
                        generation: i64_to_u64(row.get::<_, i64>(2)?),
                        kind: row.get(3)?,
                        nonce: row.get(4)?,
                        ciphertext: row.get(5)?,
                    },
                    received_at_ms: row.get(6)?,
                })
            })
            .map_err(sqlite_err)?;

        let mut entries = Vec::new();
        for row in rows {
            entries.push(row.map_err(sqlite_err)?);
        }
        let has_more = entries.len() > clamped as usize;
        if has_more {
            entries.truncate(clamped as usize);
        }
        Ok(VaultLogBatch {
            entries,
            latest_seq,
            has_more,
        })
    }

    /// Returns the subset of `blob_ids` held whole by `vault_id`, preserving request order.
    pub(crate) fn blobs_held(
        &self,
        vault_id: &str,
        blob_ids: &[String],
    ) -> Result<Vec<String>, Error> {
        validate_hex64("vault_id", vault_id)?;
        if blob_ids.len() > MAX_HELD_BATCH {
            return Err(Error::validation(
                "vault_blob_batch_too_large",
                format!("at most {MAX_HELD_BATCH} blob_ids may be checked per request"),
            ));
        }
        for blob_id in blob_ids {
            validate_hex64("blob_id", blob_id)?;
        }

        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn
            .prepare("SELECT 1 FROM blobs WHERE vault_id = ?1 AND blob_id = ?2")
            .map_err(sqlite_err)?;
        let mut held = Vec::new();
        for blob_id in blob_ids {
            let indexed = stmt
                .query_row(params![vault_id, blob_id], |_| Ok(()))
                .optional()
                .map_err(sqlite_err)?
                .is_some();
            if indexed && self.blob_path(vault_id, blob_id).is_file() {
                held.push(blob_id.clone());
            }
        }
        Ok(held)
    }

    /// Validates vault/blob identifiers and generation before staging a streaming upload, and
    /// computes the remaining ciphertext quota (crediting any existing blob being replaced).
    pub(crate) fn prepare_blob_upload(
        &self,
        vault_id: &str,
        blob_id: &str,
        generation: Option<u64>,
    ) -> Result<PreparedBlobUpload, Error> {
        validate_hex64("vault_id", vault_id)?;
        validate_hex64("blob_id", blob_id)?;
        let explicit_gen = match generation {
            Some(g) => Some(validate_generation(g)?),
            None => None,
        };

        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let current_gen: i64 = conn
            .query_row(
                "SELECT generation FROM vaults WHERE vault_id = ?1",
                [vault_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(sqlite_err)?
            .unwrap_or(0);

        let effective_gen = match explicit_gen {
            Some(g) => i64_to_u64(g),
            None if current_gen > 0 => i64_to_u64(current_gen),
            None => {
                return Err(Error::validation(
                    "vault_generation_required",
                    "blob upload requires a keybag generation (upload keybag first or specify ?generation=)",
                ));
            }
        };

        let old_size: u64 = conn
            .query_row(
                "SELECT size_bytes FROM blobs WHERE vault_id = ?1 AND blob_id = ?2",
                params![vault_id, blob_id],
                |row| row.get::<_, i64>(0),
            )
            .optional()
            .map_err(sqlite_err)?
            .map(i64_to_u64)
            .unwrap_or(0);

        let used = total_used_bytes(&conn)?;
        let used_without_target = used.saturating_sub(old_size);
        let remaining_quota_bytes = self.quota_bytes.saturating_sub(used_without_target);
        Ok(PreparedBlobUpload {
            generation: effective_gen,
            remaining_quota_bytes,
        })
    }

    /// Allocates a private temporary file path inside `<root>/<vault_id>/blobs/` for streaming upload.
    pub(crate) fn stage_blob_path(&self, vault_id: &str) -> Result<PathBuf, Error> {
        validate_hex64("vault_id", vault_id)?;
        let blobs_dir = self.blobs_dir(vault_id);
        durable::private_dir(&blobs_dir).map_err(io_err)?;
        Ok(blobs_dir.join(format!(".tmp-{}", crate::uuid::simple())))
    }

    /// Commits a previously staged ciphertext blob into `<root>/<vault_id>/blobs/<blob_id>`.
    /// Always removes `staged_path` on error so no temporary ciphertext leaks on disk.
    pub(crate) fn commit_blob(
        &self,
        vault_id: &str,
        blob_id: &str,
        generation: Option<u64>,
        staged_path: &Path,
        size_bytes: u64,
    ) -> Result<VaultBlobPutAnswer, Error> {
        let result = self.commit_blob_inner(vault_id, blob_id, generation, staged_path, size_bytes);
        if result.is_err() {
            let _ = fs::remove_file(staged_path);
        }
        result
    }

    fn commit_blob_inner(
        &self,
        vault_id: &str,
        blob_id: &str,
        generation: Option<u64>,
        staged_path: &Path,
        size_bytes: u64,
    ) -> Result<VaultBlobPutAnswer, Error> {
        validate_hex64("vault_id", vault_id)?;
        validate_hex64("blob_id", blob_id)?;
        let size_i64 = u64_to_i64(size_bytes)?;
        let explicit_gen = match generation {
            Some(g) => Some(validate_generation(g)?),
            None => None,
        };

        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(sqlite_err)?;

        let current_gen: i64 = tx
            .query_row(
                "SELECT generation FROM vaults WHERE vault_id = ?1",
                [vault_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(sqlite_err)?
            .unwrap_or(0);

        let effective_gen_i64 = match explicit_gen {
            Some(g) => g,
            None if current_gen > 0 => current_gen,
            None => {
                return Err(Error::validation(
                    "vault_generation_required",
                    "blob upload requires a keybag generation (upload keybag first or specify ?generation=)",
                ));
            }
        };

        let old_size: Option<i64> = tx
            .query_row(
                "SELECT size_bytes FROM blobs WHERE vault_id = ?1 AND blob_id = ?2",
                params![vault_id, blob_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(sqlite_err)?;

        let used = total_used_bytes(&tx)?;
        check_quota(
            used,
            old_size.map(i64_to_u64).unwrap_or(0),
            size_bytes,
            self.quota_bytes,
        )?;

        let now = now_ms();
        tx.execute(
            "INSERT OR IGNORE INTO vaults(vault_id, generation, keybag_bytes, next_seq, updated_at_ms)
             VALUES(?1, 0, 0, 1, ?2)",
            params![vault_id, now],
        )
        .map_err(sqlite_err)?;

        let blobs_dir = self.blobs_dir(vault_id);
        let dest = self.blob_path(vault_id, blob_id);
        durable::rename_over(staged_path, &dest).map_err(io_err)?;
        durable::sync_dir(&blobs_dir).map_err(io_err)?;

        tx.execute(
            "INSERT INTO blobs(vault_id, blob_id, generation, size_bytes, stored_at_ms)
             VALUES(?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(vault_id, blob_id) DO UPDATE SET
                 generation = excluded.generation,
                 size_bytes = excluded.size_bytes,
                 stored_at_ms = excluded.stored_at_ms",
            params![vault_id, blob_id, effective_gen_i64, size_i64, now],
        )
        .map_err(sqlite_err)?;
        tx.execute(
            "UPDATE vaults SET updated_at_ms = ?2 WHERE vault_id = ?1",
            params![vault_id, now],
        )
        .map_err(sqlite_err)?;
        tx.commit().map_err(sqlite_err)?;

        Ok(VaultBlobPutAnswer {
            blob_id: blob_id.to_owned(),
            generation: i64_to_u64(effective_gen_i64),
            bytes: size_bytes,
            created: old_size.is_none(),
        })
    }

    /// Convenience helper for writing an in-memory ciphertext blob directly into the store.
    #[cfg(test)]
    pub(crate) fn put_blob(
        &self,
        vault_id: &str,
        blob_id: &str,
        generation: Option<u64>,
        data: &[u8],
    ) -> Result<VaultBlobPutAnswer, Error> {
        use std::{fs::OpenOptions, io::Write};
        let staged = self.stage_blob_path(vault_id)?;
        let write_res = (|| -> io::Result<()> {
            let mut file =
                durable::Mode::mode(OpenOptions::new().write(true).create_new(true), 0o600)
                    .open(&staged)?;
            file.write_all(data)?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&staged);
            return Err(io_err(err));
        }
        self.commit_blob(vault_id, blob_id, generation, &staged, data.len() as u64)
    }

    /// Opens an indexed ciphertext blob for streaming reads, returning `(file, length)`.
    pub(crate) fn open_blob(&self, vault_id: &str, blob_id: &str) -> Result<(File, u64), Error> {
        validate_hex64("vault_id", vault_id)?;
        validate_hex64("blob_id", blob_id)?;

        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let exists = conn
            .query_row(
                "SELECT 1 FROM blobs WHERE vault_id = ?1 AND blob_id = ?2",
                params![vault_id, blob_id],
                |_| Ok(()),
            )
            .optional()
            .map_err(sqlite_err)?
            .is_some();
        drop(conn);

        if !exists {
            return Err(Error::not_found(
                "vault_blob_not_found",
                "the requested ciphertext blob is not stored in this vault",
            ));
        }

        let path = self.blob_path(vault_id, blob_id);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Err(Error::not_found(
                    "vault_blob_not_found",
                    "the requested ciphertext blob is not stored in this vault",
                ));
            }
            Err(err) => return Err(io_err(err)),
        };
        let len = file.metadata().map_err(io_err)?.len();
        Ok((file, len))
    }

    /// Purges all CRDT log envelopes and ciphertext blobs belonging to a retired `generation`
    /// (`generation < current keybag generation`), keeping `next_seq` strictly monotonic.
    pub(crate) fn delete_generation(
        &self,
        vault_id: &str,
        generation: u64,
    ) -> Result<VaultGenerationPurgeAnswer, Error> {
        validate_hex64("vault_id", vault_id)?;
        let gen_i64 = validate_generation(generation)?;

        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let (blob_ids, deleted_envelopes, freed_bytes) = {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(sqlite_err)?;

            let current_gen: Option<i64> = tx
                .query_row(
                    "SELECT generation FROM vaults WHERE vault_id = ?1",
                    [vault_id],
                    |row| row.get(0),
                )
                .optional()
                .map_err(sqlite_err)?;

            let Some(current_gen) = current_gen else {
                return Err(Error::not_found(
                    "vault_not_found",
                    "no such vault is stored on this machine",
                ));
            };

            if current_gen == 0 || gen_i64 >= current_gen {
                return Err(Error::conflict(
                    "vault_generation_active",
                    format!(
                        "cannot purge generation {generation} while active keybag generation is {current_gen}"
                    ),
                ));
            }

            let (env_count, env_bytes): (i64, i64) = tx
                .query_row(
                    "SELECT COUNT(*), COALESCE(SUM(size_bytes), 0)
                     FROM log_envelopes
                     WHERE vault_id = ?1 AND generation = ?2",
                    params![vault_id, gen_i64],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .map_err(sqlite_err)?;

            let blob_rows: Vec<(String, i64)> = {
                let mut stmt = tx
                    .prepare(
                        "SELECT blob_id, size_bytes
                         FROM blobs
                         WHERE vault_id = ?1 AND generation = ?2",
                    )
                    .map_err(sqlite_err)?;
                let iter = stmt
                    .query_map(params![vault_id, gen_i64], |row| {
                        Ok((row.get(0)?, row.get(1)?))
                    })
                    .map_err(sqlite_err)?;
                let mut out = Vec::new();
                for row in iter {
                    out.push(row.map_err(sqlite_err)?);
                }
                out
            };

            let mut blob_bytes = 0u64;
            let mut blob_ids = Vec::with_capacity(blob_rows.len());
            for (blob_id, size) in blob_rows {
                blob_ids.push(blob_id);
                blob_bytes = blob_bytes.saturating_add(i64_to_u64(size));
            }

            tx.execute(
                "DELETE FROM log_envelopes WHERE vault_id = ?1 AND generation = ?2",
                params![vault_id, gen_i64],
            )
            .map_err(sqlite_err)?;
            tx.execute(
                "DELETE FROM blobs WHERE vault_id = ?1 AND generation = ?2",
                params![vault_id, gen_i64],
            )
            .map_err(sqlite_err)?;
            tx.execute(
                "UPDATE vaults SET updated_at_ms = ?2 WHERE vault_id = ?1",
                params![vault_id, now_ms()],
            )
            .map_err(sqlite_err)?;
            tx.commit().map_err(sqlite_err)?;

            let freed = i64_to_u64(env_bytes).saturating_add(blob_bytes);
            (blob_ids, i64_to_u64(env_count), freed)
        };

        // Keep `conn` locked across file unlinks + dir sync so a concurrent PUT on the same
        // blob_id cannot race between SQLite commit and unlink.
        let deleted_blobs = blob_ids.len() as u64;
        if !blob_ids.is_empty() {
            for blob_id in &blob_ids {
                let path = self.blob_path(vault_id, blob_id);
                if let Err(err) = fs::remove_file(&path) {
                    if err.kind() != io::ErrorKind::NotFound {
                        tracing::warn!(
                            "vault_store: failed to unlink purged blob {}: {err}",
                            path.display()
                        );
                    }
                }
            }
            let _ = durable::sync_dir(&self.blobs_dir(vault_id));
        }
        drop(conn);

        Ok(VaultGenerationPurgeAnswer {
            vault_id: vault_id.to_owned(),
            generation,
            deleted_envelopes,
            deleted_blobs,
            freed_bytes,
        })
    }

    fn vault_dir(&self, vault_id: &str) -> PathBuf {
        self.root.join(vault_id)
    }

    fn blobs_dir(&self, vault_id: &str) -> PathBuf {
        self.vault_dir(vault_id).join("blobs")
    }

    fn blob_path(&self, vault_id: &str, blob_id: &str) -> PathBuf {
        self.blobs_dir(vault_id).join(blob_id)
    }
}

/// Validated pre-upload context returned by [`VaultStore::prepare_blob_upload`].
pub(crate) struct PreparedBlobUpload {
    pub(crate) generation: u64,
    pub(crate) remaining_quota_bytes: u64,
}

/// Removes orphaned `.tmp-*` staging files left behind by interrupted uploads on startup.
fn sweep_stale_tmp_blobs(root: &Path) {
    let Ok(vault_entries) = fs::read_dir(root) else {
        return;
    };
    for vault_entry in vault_entries.flatten() {
        let blobs_dir = vault_entry.path().join("blobs");
        let Ok(blob_entries) = fs::read_dir(&blobs_dir) else {
            continue;
        };
        for blob_entry in blob_entries.flatten() {
            let name = blob_entry.file_name();
            if name.to_str().is_some_and(|s| s.starts_with(".tmp-")) {
                let path = blob_entry.path();
                if path.is_file() {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
}

fn keybag_generation(raw_json: &[u8]) -> Result<u64, Error> {
    if raw_json.is_empty() || raw_json.len() > MAX_KEYBAG_BYTES {
        return Err(Error::validation(
            "vault_keybag_invalid",
            format!("keybag must be between 1 and {MAX_KEYBAG_BYTES} bytes"),
        ));
    }
    let doc: serde_json::Value = serde_json::from_slice(raw_json)
        .map_err(|_| Error::validation("vault_keybag_invalid", "keybag body must be valid JSON"))?;
    let obj = doc.as_object().ok_or_else(|| {
        Error::validation("vault_keybag_invalid", "keybag body must be a JSON object")
    })?;
    let generation = obj
        .get("generation")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            Error::validation(
                "vault_invalid_generation",
                "keybag must contain a positive integer generation",
            )
        })?;
    Ok(generation)
}

fn total_used_bytes(conn: &Connection) -> Result<u64, Error> {
    let total: i64 = conn
        .query_row(
            "SELECT
                 COALESCE((SELECT SUM(keybag_bytes) FROM vaults), 0)
                 + COALESCE((SELECT SUM(size_bytes) FROM log_envelopes), 0)
                 + COALESCE((SELECT SUM(size_bytes) FROM blobs), 0)",
            [],
            |row| row.get(0),
        )
        .map_err(sqlite_err)?;
    Ok(i64_to_u64(total))
}

fn check_quota(used: u64, replacing: u64, incoming: u64, quota: u64) -> Result<(), Error> {
    let projected = used
        .saturating_sub(replacing)
        .checked_add(incoming)
        .ok_or_else(|| {
            Error::capacity(
                "vault_quota_exceeded",
                "vault ciphertext storage quota exceeded",
            )
        })?;
    if projected > quota {
        return Err(Error::capacity(
            "vault_quota_exceeded",
            format!("vault ciphertext storage quota exceeded ({projected} > {quota} bytes)"),
        ));
    }
    Ok(())
}

fn validate_hex64(field: &'static str, value: &str) -> Result<(), Error> {
    if value.len() != 64 || !value.bytes().all(is_lower_hex) {
        return Err(Error::validation(
            "vault_invalid_id",
            format!("{field} must be 64 lowercase hexadecimal characters"),
        ));
    }
    Ok(())
}

fn validate_hex24(field: &'static str, value: &str) -> Result<(), Error> {
    if value.len() != 24 || !value.bytes().all(is_lower_hex) {
        return Err(Error::validation(
            "vault_envelope_invalid",
            format!("{field} must be 24 lowercase hexadecimal characters"),
        ));
    }
    Ok(())
}

fn is_lower_hex(b: u8) -> bool {
    matches!(b, b'0'..=b'9' | b'a'..=b'f')
}

fn validate_generation(generation: u64) -> Result<i64, Error> {
    if generation == 0 {
        return Err(Error::validation(
            "vault_invalid_generation",
            "generation must be positive",
        ));
    }
    i64::try_from(generation).map_err(|_| {
        Error::validation(
            "vault_invalid_generation",
            "generation exceeds supported range",
        )
    })
}

fn u64_to_i64(value: u64) -> Result<i64, Error> {
    i64::try_from(value)
        .map_err(|_| Error::validation("vault_value_overflow", "integer exceeds supported range"))
}

fn i64_to_u64(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as i64)
}

fn sqlite_io(error: rusqlite::Error) -> io::Error {
    io::Error::other(format!("vault store sqlite: {error}"))
}

fn sqlite_err(error: rusqlite::Error) -> Error {
    Error::internal("vault_store_failed", format!("vault store sqlite: {error}"))
}

fn io_err(error: impl std::fmt::Display) -> Error {
    Error::internal("vault_store_io", format!("vault store I/O: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn hex_id(byte: u8) -> String {
        format!("{byte:02x}").repeat(32)
    }

    fn test_envelope(id_byte: u8, generation: u64, ct_bytes: &[u8]) -> VaultLogEnvelope {
        VaultLogEnvelope {
            envelope_id: hex_id(id_byte),
            generation,
            kind: "delta".into(),
            nonce: "aa".repeat(12),
            ciphertext: STANDARD.encode(ct_bytes),
        }
    }

    fn keybag_json(generation: u64, tag: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "format_version": 1,
            "generation": generation,
            "ciphertext_slot": tag,
        }))
        .unwrap()
    }

    #[test]
    fn keybag_enforces_monotonic_generation_and_allows_same_gen_rewrap() {
        let dir = tempfile::tempdir().unwrap();
        let store = VaultStore::open(&dir.path().join("vaults"), DEFAULT_QUOTA_BYTES).unwrap();
        let vault_id = hex_id(0x11);

        let g1 = keybag_json(1, "slot-v1");
        let ack1 = store.put_keybag(&vault_id, &g1, None).unwrap();
        assert_eq!(ack1.generation, 1);
        assert_eq!(store.get_keybag(&vault_id).unwrap(), g1);

        // Same generation replacement (e.g. passphrase change) succeeds.
        let g1_rewrap = keybag_json(1, "slot-v1-rewrapped");
        store.put_keybag(&vault_id, &g1_rewrap, Some(&keybag_tag(&g1))).unwrap();
        assert_eq!(store.get_keybag(&vault_id).unwrap(), g1_rewrap);

        // One made from a keybag that was replaced since, or from none, replaces nothing.
        for replaces in [Some(keybag_tag(&g1)), None] {
            let late = store.put_keybag(&vault_id, &keybag_json(1, "late"), replaces.as_deref()).unwrap_err();
            assert_eq!((late.code.as_str(), late.http_status()), ("vault_keybag_changed", 409));
        }
        assert_eq!(store.get_keybag(&vault_id).unwrap(), g1_rewrap);

        // Advancing to generation 2 succeeds.
        let g2 = keybag_json(2, "slot-v2");
        let ack2 = store.put_keybag(&vault_id, &g2, Some(&keybag_tag(&g1_rewrap))).unwrap();
        assert_eq!(ack2.generation, 2);
        assert_eq!(store.get_keybag(&vault_id).unwrap(), g2);

        // Downgrading back to generation 1 is strictly refused.
        let downgrade = store.put_keybag(&vault_id, &g1, None).unwrap_err();
        assert_eq!(downgrade.code, "vault_generation_downgrade");
        assert_eq!(downgrade.http_status(), 409);

        // Generation 0 is refused.
        let zero = store
            .put_keybag(&vault_id, &keybag_json(0, "zero"), None)
            .unwrap_err();
        assert_eq!(zero.code, "vault_invalid_generation");
        assert_eq!(zero.http_status(), 400);
    }

    #[test]
    fn log_append_is_idempotent_monotonic_and_replays_after_seq() {
        let dir = tempfile::tempdir().unwrap();
        let store = VaultStore::open(&dir.path().join("vaults"), DEFAULT_QUOTA_BYTES).unwrap();
        let vault_id = hex_id(0x22);

        let e1 = test_envelope(0x01, 1, &[1u8; 32]);
        let e2 = test_envelope(0x02, 1, &[2u8; 32]);
        let e3 = test_envelope(0x03, 1, &[3u8; 32]);

        let a1 = store.append_log(&vault_id, &e1).unwrap();
        assert_eq!(a1.seq, 1);
        assert!(a1.created);

        // Retrying identical envelope_id deduplicates and returns the same seq.
        let a1_dup = store.append_log(&vault_id, &e1).unwrap();
        assert_eq!(a1_dup.seq, 1);
        assert!(!a1_dup.created);

        // Reusing envelope_id with different payload conflicts.
        let mut conflicting = e1.clone();
        conflicting.ciphertext = STANDARD.encode([9u8; 32]);
        let conflict = store.append_log(&vault_id, &conflicting).unwrap_err();
        assert_eq!(conflict.code, "vault_envelope_conflict");
        assert_eq!(conflict.http_status(), 409);

        let a2 = store.append_log(&vault_id, &e2).unwrap();
        let a3 = store.append_log(&vault_id, &e3).unwrap();
        assert_eq!(a2.seq, 2);
        assert_eq!(a3.seq, 3);

        // Paginated replay via after=seq & limit.
        let page1 = store.read_log(&vault_id, 0, 2).unwrap();
        assert_eq!(page1.latest_seq, 3);
        assert!(page1.has_more);
        assert_eq!(page1.entries.len(), 2);
        assert_eq!(page1.entries[0].seq, 1);
        assert_eq!(page1.entries[1].seq, 2);

        let page2 = store.read_log(&vault_id, 2, 2).unwrap();
        assert_eq!(page2.latest_seq, 3);
        assert!(!page2.has_more);
        assert_eq!(page2.entries.len(), 1);
        assert_eq!(page2.entries[0].seq, 3);
        assert_eq!(page2.entries[0].envelope, e3);
    }

    #[test]
    fn blobs_held_put_get_and_retired_generation_purge_preserve_monotonic_seq() {
        let dir = tempfile::tempdir().unwrap();
        let store = VaultStore::open(&dir.path().join("vaults"), DEFAULT_QUOTA_BYTES).unwrap();
        let vault_id = hex_id(0x33);
        let b1 = hex_id(0xa1);
        let b2 = hex_id(0xa2);
        let b3 = hex_id(0xa3);

        store.put_keybag(&vault_id, &keybag_json(1, "g1"), None).unwrap();
        store
            .append_log(&vault_id, &test_envelope(0x10, 1, &[1u8; 24]))
            .unwrap();
        store
            .put_blob(&vault_id, &b1, None, b"CZVB1-gen1-blob-bytes")
            .unwrap();

        let held = store
            .blobs_held(&vault_id, &[b2.clone(), b1.clone(), b3.clone()])
            .unwrap();
        assert_eq!(held, vec![b1.clone()]);

        let (mut file, len) = store.open_blob(&vault_id, &b1).unwrap();
        let mut buf = Vec::new();
        file.read_to_end(&mut buf).unwrap();
        assert_eq!(len as usize, buf.len());
        assert_eq!(buf, b"CZVB1-gen1-blob-bytes");

        // Cannot purge active generation 1.
        let active_err = store.delete_generation(&vault_id, 1).unwrap_err();
        assert_eq!(active_err.code, "vault_generation_active");
        assert_eq!(active_err.http_status(), 409);

        // A bare keybag switch must not invalidate a published backup.
        assert_eq!(
            store
                .put_keybag(&vault_id, &keybag_json(2, "g2"), None)
                .unwrap_err()
                .code,
            "vault_snapshot_required"
        );
        let rotation = VaultRotation {
            keybag: String::from_utf8(keybag_json(2, "g2")).unwrap(),
            replaces: keybag_tag(&keybag_json(1, "g1")),
            last_entry: Some(hex_id(0x10)),
            snapshot: VaultLogEnvelope {
                kind: "snapshot".into(),
                ..test_envelope(0x20, 2, &[2u8; 24])
            },
            blob_ids: vec![b2.clone()],
        };
        assert_eq!(
            store.rotate(&vault_id, &rotation).unwrap_err().code,
            "vault_rotation_incomplete"
        );
        assert_eq!(store.get_keybag(&vault_id).unwrap(), keybag_json(1, "g1"));
        store
            .put_blob(&vault_id, &b2, Some(2), b"CZVB1-gen2-blob-bytes")
            .unwrap();
        let g2_env = store.rotate(&vault_id, &rotation).unwrap();
        let log = store.read_log(&vault_id, 0, 10).unwrap();
        assert_eq!(log.entries.len(), 1);
        assert_eq!(log.entries[0].envelope, rotation.snapshot);
        assert_eq!(g2_env.seq, 2);

        // Purge retired generation 1.
        let purged = store.delete_generation(&vault_id, 1).unwrap();
        assert_eq!(purged.deleted_envelopes, 1);
        assert_eq!(purged.deleted_blobs, 1);
        assert!(purged.freed_bytes > 0);

        // Gen 1 blob is gone from SQLite and disk; gen 2 blob remains.
        assert_eq!(
            store
                .blobs_held(&vault_id, &[b1.clone(), b2.clone()])
                .unwrap(),
            vec![b2.clone()]
        );
        assert_eq!(
            store.open_blob(&vault_id, &b1).unwrap_err().code,
            "vault_blob_not_found"
        );
        assert!(!dir
            .path()
            .join("vaults")
            .join(&vault_id)
            .join("blobs")
            .join(&b1)
            .exists());

        // Subsequent append after purge continues monotonically at seq 3.
        let next = store
            .append_log(&vault_id, &test_envelope(0x30, 2, &[3u8; 24]))
            .unwrap();
        assert_eq!(next.seq, 3);
    }

    /// The database says that a vault has a keybag: that its file is missing is an error, and not "none".
    #[test]
    fn a_keybag_that_is_missing_is_not_none() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("vaults");
        let store = VaultStore::open(&root, DEFAULT_QUOTA_BYTES).unwrap();
        let (id, kept) = (hex_id(0x4a), keybag_json(1, "kept"));
        fs::create_dir(root.join(&id)).unwrap();
        store
            .conn
            .lock()
            .unwrap()
            .execute(
                "INSERT INTO vaults (vault_id,generation,keybag_bytes) VALUES (?1,1,?2)",
                params![&id, kept.len() as i64],
            )
            .unwrap();
        assert_eq!(store.get_keybag(&id).unwrap_err().code, "vault_store_io");
        fs::write(root.join(&id).join("keybag.json"), &kept).unwrap();
        assert_eq!(store.get_keybag(&id).unwrap(), kept);
        assert_eq!(store.get_keybag(&hex_id(0x4b)).unwrap_err().code, "vault_keybag_not_found");
    }

    #[test]
    fn rotation_from_legacy_file_resists_racing_appends_and_survives_restart() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("vaults");
        let store = VaultStore::open(&root, DEFAULT_QUOTA_BYTES).unwrap();
        let id = hex_id(0x49);
        let legacy = keybag_json(1, "old");
        // Reconstruct the previous on-disk format, with no active_keybags row.
        fs::create_dir(root.join(&id)).unwrap();
        fs::write(root.join(&id).join("keybag.json"), &legacy).unwrap();
        store
            .conn
            .lock()
            .unwrap()
            .execute(
                "INSERT INTO vaults (vault_id,generation,keybag_bytes) VALUES (?1,1,?2)",
                params![&id, legacy.len() as i64],
            )
            .unwrap();
        let mut rotation = VaultRotation {
            last_entry: None,
            keybag: String::from_utf8(keybag_json(2, "new")).unwrap(),
            replaces: keybag_tag(&keybag_json(1, "another")),
            snapshot: VaultLogEnvelope {
                kind: "snapshot".into(),
                ..test_envelope(0x20, 2, &[2u8; 24])
            },
            blob_ids: vec![],
        };
        store
            .append_log(&id, &test_envelope(0x10, 1, &[1u8; 24]))
            .unwrap();
        assert_eq!(
            store.rotate(&id, &rotation).unwrap_err().code,
            "vault_rotation_conflict"
        );
        // As many entries, and another last one.
        rotation.last_entry = Some(hex_id(0x11));
        assert_eq!(store.rotate(&id, &rotation).unwrap_err().code, "vault_rotation_conflict");
        assert_eq!(store.get_keybag(&id).unwrap(), legacy);
        rotation.last_entry = Some(hex_id(0x10));
        assert_eq!(store.rotate(&id, &rotation).unwrap_err().code, "vault_keybag_changed");
        assert_eq!(store.get_keybag(&id).unwrap(), legacy);
        rotation.replaces = keybag_tag(&legacy);
        store.rotate(&id, &rotation).unwrap();
        drop(store);
        let store = VaultStore::open(&root, DEFAULT_QUOTA_BYTES).unwrap();
        assert_eq!(store.get_keybag(&id).unwrap(), rotation.keybag.as_bytes());
        let stale = store
            .append_log(&id, &test_envelope(0x11, 1, &[1u8; 24]))
            .unwrap_err();
        assert_eq!(stale.code, "vault_generation_mismatch");
        let page = store.read_log(&id, 0, 1).unwrap();
        assert!(!page.has_more);
        assert_eq!(page.latest_seq, 2);
        assert_eq!(page.entries[0].envelope, rotation.snapshot);
    }

    #[test]
    fn quota_enforcement_rejects_oversized_writes_and_reclaims_after_purge() {
        let dir = tempfile::tempdir().unwrap();
        let store = VaultStore::open(&dir.path().join("vaults"), 512).unwrap();
        let vault_id = hex_id(0x44);

        store
            .put_keybag(&vault_id, &keybag_json(1, "small"), None)
            .unwrap();
        store
            .put_blob(&vault_id, &hex_id(0xb1), Some(1), &[7u8; 300])
            .unwrap();

        // Exceeding 512 bytes returns 507 vault_quota_exceeded.
        let over = store
            .put_blob(&vault_id, &hex_id(0xb2), Some(1), &[8u8; 300])
            .unwrap_err();
        assert_eq!(over.code, "vault_quota_exceeded");
        assert_eq!(over.http_status(), 507);

        // Rotating and purging gen 1 frees quota so the new blob fits.
        store
            .put_keybag(&vault_id, &keybag_json(2, "small"), Some(&keybag_tag(&keybag_json(1, "small"))))
            .unwrap();
        store.delete_generation(&vault_id, 1).unwrap();
        store
            .put_blob(&vault_id, &hex_id(0xb2), Some(2), &[8u8; 300])
            .unwrap();
    }

    #[test]
    fn invalid_ids_prevent_path_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let store = VaultStore::open(&dir.path().join("vaults"), DEFAULT_QUOTA_BYTES).unwrap();

        for bad in ["../etc/passwd", "not-hex", &"A".repeat(64), &"0".repeat(63)] {
            let err = store.get_keybag(bad).unwrap_err();
            assert_eq!(err.code, "vault_invalid_id");
            assert_eq!(err.http_status(), 400);
        }
    }

    #[test]
    fn reuploading_existing_blob_near_quota_does_not_double_count() {
        let dir = tempfile::tempdir().unwrap();
        let quota = 512u64;
        let store = VaultStore::open(&dir.path().join("vaults"), quota).unwrap();
        let vault_id = hex_id(0x71);
        let b1 = hex_id(0xc1);
        let b2 = hex_id(0xc2);

        let keybag = keybag_json(1, "small");
        let kb_len = keybag.len() as u64;
        store.put_keybag(&vault_id, &keybag, None).unwrap();
        store.put_blob(&vault_id, &b1, None, &[1u8; 400]).unwrap();

        // Replacing b1 credits its existing 400 bytes; uploading a distinct b2 does not.
        let prep_replace = store.prepare_blob_upload(&vault_id, &b1, None).unwrap();
        assert_eq!(prep_replace.generation, 1);
        assert_eq!(prep_replace.remaining_quota_bytes, quota - kb_len);

        let prep_new = store.prepare_blob_upload(&vault_id, &b2, None).unwrap();
        assert_eq!(prep_new.generation, 1);
        assert_eq!(prep_new.remaining_quota_bytes, quota - kb_len - 400);

        // Re-uploading b1 with 420 bytes succeeds without double-counting the prior 400 bytes.
        let replaced = store.put_blob(&vault_id, &b1, None, &[2u8; 420]).unwrap();
        assert!(!replaced.created);
        assert_eq!(replaced.bytes, 420);

        // Exceeding quota even after crediting existing b1 still fails with 507.
        let over = store
            .put_blob(&vault_id, &b1, None, &[3u8; 500])
            .unwrap_err();
        assert_eq!(over.code, "vault_quota_exceeded");
        assert_eq!(over.http_status(), 507);
    }

    #[test]
    fn open_sweeps_stale_tmp_blob_files_and_preserves_committed_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("vaults");
        let vault_id = hex_id(0x72);
        let b1 = hex_id(0xd1);

        {
            let store = VaultStore::open(&root, DEFAULT_QUOTA_BYTES).unwrap();
            store.put_keybag(&vault_id, &keybag_json(1, "g1"), None).unwrap();
            store
                .put_blob(&vault_id, &b1, Some(1), b"CZVB1-committed")
                .unwrap();
        }

        let blobs_dir = root.join(&vault_id).join("blobs");
        let stale_tmp = blobs_dir.join(".tmp-crashed-upload");
        fs::write(&stale_tmp, b"partial-aborted-upload").unwrap();
        assert!(stale_tmp.is_file());

        let reopened = VaultStore::open(&root, DEFAULT_QUOTA_BYTES).unwrap();
        assert!(
            !stale_tmp.exists(),
            "stale .tmp-* staging file must be swept on VaultStore::open"
        );
        let (mut file, len) = reopened.open_blob(&vault_id, &b1).unwrap();
        let mut buf = Vec::new();
        file.read_to_end(&mut buf).unwrap();
        assert_eq!(len as usize, buf.len());
        assert_eq!(buf, b"CZVB1-committed");
    }
}
