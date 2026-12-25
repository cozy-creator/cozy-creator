//! Which commits of a SQLite database in WAL mode are on disk. Its connection commits without a sync (`synchronous=NORMAL`), and
//! whoever needs a commit to outlive a power loss waits for it, with no lock of the database held: one flush covers every commit
//! made before it. A commit nobody waits for is kept by the next flush or checkpoint, always after the commits before it.
use crate::durable::{sync_dir, DiskClass};
use std::{
    fs::OpenOptions,
    io,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Mutex, MutexGuard,
    },
};

pub struct Durable {
    /// Whether commits are flushed here; false means SQLite syncs each commit itself, or nothing need outlive the disk's machine.
    wal_enabled: AtomicBool,
    /// Write-ahead log path (`<db>-wal`).
    wal: PathBuf,
    /// Main database path, synced if the WAL was already checkpointed away.
    db: PathBuf,
    committed: AtomicU64,
    /// Its connection's `total_changes` at the newest number (`committed_at`).
    changes: AtomicU64,
    /// `(flushed_commit, wal_dir_synced)`: held while flushing, so one flush runs at a time.
    flushed: Mutex<(u64, bool)>,
    syncs: AtomicU64,
    /// How long the log was as it was last flushed, for the test that cuts the power: true until the log starts over from its beginning.
    flushed_bytes: AtomicU64,
}

impl Durable {
    pub fn for_path(db: PathBuf, wal: bool) -> Self {
        let mut journal = db.as_os_str().to_owned();
        journal.push("-wal");
        Self {
            wal_enabled: AtomicBool::new(wal),
            wal: journal.into(),
            db,
            committed: AtomicU64::new(0),
            changes: AtomicU64::new(0),
            flushed: Mutex::new((0, false)),
            syncs: AtomicU64::new(0),
            flushed_bytes: AtomicU64::new(0),
        }
    }

    /// `for_path` where the disk is one a host crash leaves: on an ephemeral one (a pod's overlay, which ends with the pod) no
    /// commit is flushed, as TensorFS flushes nothing there (tfs-122).
    pub fn on_disk(db: PathBuf) -> Self {
        let kept = DiskClass::of(db.parent().unwrap_or(&db)) != DiskClass::Ephemeral;
        Self::for_path(db, kept)
    }

    /// Whether commits are flushed here (`wait`).
    pub fn flushes(&self) -> bool {
        self.wal_enabled.load(Ordering::Acquire)
    }

    /// The `PRAGMA synchronous` its database's own connection takes.
    pub fn synchronous(&self) -> &'static str {
        if self.flushes() { "NORMAL" } else { "OFF" }
    }

    /// Updates whether WAL group-commit flushing is enabled and resets parent-directory sync state
    /// so the next WAL flush syncs the directory after a fresh open or reopen.
    pub fn set_wal(&self, enabled: bool) {
        self.wal_enabled.store(enabled, Ordering::Release);
        self.reset_dir_sync();
    }

    /// Marks the parent directory as needing a sync on the next WAL flush (e.g. after closing and
    /// truncating the WAL).
    pub fn reset_dir_sync(&self) {
        self.lock_flushed().1 = false;
    }

    /// Numbers a commit just made, under the writer lock.
    pub fn committed(&self) -> u64 {
        self.committed.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// The newest commit, under the writer lock, its connection having made `changes` in all: numbered now if any came since the last
    /// number, whoever made them. So a step that wrote nothing waits only for what isn't on disk yet.
    pub fn committed_at(&self, changes: u64) -> u64 {
        if self.changes.swap(changes, Ordering::AcqRel) == changes {
            return self.committed.load(Ordering::Acquire);
        }
        self.committed()
    }

    /// Returns once `commit` is on disk: covered by a flush already made, or by one made now of
    /// every commit numbered so far.
    pub fn wait(&self, commit: u64) -> io::Result<()> {
        if !self.wal_enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut state = self.lock_flushed();
        if state.0 >= commit {
            return Ok(());
        }
        let covers = self.committed.load(Ordering::Acquire);
        match OpenOptions::new().write(true).open(&self.wal) {
            Ok(file) => {
                let length = file.metadata()?.len();
                file.sync_data()?;
                self.flushed_bytes.store(length, Ordering::Release);
                if !state.1 {
                    if let Some(parent) = self.wal.parent().filter(|p| !p.as_os_str().is_empty()) {
                        sync_dir(parent).map_err(|e| match e {
                            crate::Error::Io { source, .. } => source,
                            other => io::Error::other(other.to_string()),
                        })?;
                    }
                    state.1 = true;
                }
            }
            // No WAL: a checkpoint removed it; sync the database file itself and re-sync parent dir on next WAL creation.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                state.1 = false;
                OpenOptions::new().write(true).open(&self.db)?.sync_data()?;
                self.flushed_bytes.store(0, Ordering::Release);
            }
            Err(e) => return Err(e),
        }
        self.syncs.fetch_add(1, Ordering::AcqRel);
        state.0 = covers;
        Ok(())
    }

    /// How many flushes it made.
    pub fn sync_count(&self) -> u64 {
        self.syncs.load(Ordering::Acquire)
    }

    /// How much of the log a power loss now is sure to leave.
    pub fn flushed_bytes(&self) -> u64 {
        self.flushed_bytes.load(Ordering::Acquire)
    }

    /// Holds off every flush, as a stalled disk does.
    pub fn lock_flushed(&self) -> MutexGuard<'_, (u64, bool)> {
        self.flushed.lock().unwrap_or_else(|e| e.into_inner())
    }
}
