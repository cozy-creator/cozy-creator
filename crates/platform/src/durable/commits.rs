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

#[cfg(feature = "flush-watch")]
type Watch = fn(&std::path::Path, u64);
/// Told of each flush before anyone who waits for it (`Durable::watch`).
#[cfg(feature = "flush-watch")]
static WATCH: Mutex<Option<Watch>> = Mutex::new(None);

/// `path` was flushed: a log, of which `sure` bytes are sure now, or a file or folder, whole.
#[cfg(feature = "flush-watch")]
pub(super) fn told(path: &std::path::Path, sure: u64) {
    if let Some(watch) = *WATCH.lock().unwrap_or_else(|e| e.into_inner()) {
        watch(path, sure);
    }
}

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
    /// How long a log without `log` was as it was last flushed, true until it starts over from its beginning.
    flushed_bytes: AtomicU64,
    /// The log that its database's connections have open (`sealed::flushed_by`).
    #[cfg(feature = "sqlite")]
    log: Mutex<Option<std::sync::Arc<super::log::Log>>>,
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
            #[cfg(feature = "sqlite")]
            log: Mutex::default(),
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
    /// number, whoever made them. So a step that wrote nothing waits only for what isn't on disk yet, also after a flush that failed.
    pub fn committed_at(&self, changes: u64) -> u64 {
        if self.changes.swap(changes, Ordering::AcqRel) == changes {
            return self.committed.load(Ordering::Acquire);
        }
        self.committed()
    }

    /// The last commit, if it isn't known to be on disk.
    pub fn owes(&self) -> Option<u64> {
        let last = self.committed.load(Ordering::Acquire);
        (self.flushes() && self.lock_flushed().0 < last).then_some(last)
    }

    #[cfg(feature = "sqlite")]
    pub(super) fn of(&self, log: Option<std::sync::Arc<super::log::Log>>) {
        *self.log.lock().unwrap_or_else(|e| e.into_inner()) = log;
    }

    #[cfg(feature = "sqlite")]
    fn log(&self) -> Option<std::sync::Arc<super::log::Log>> {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Why its database takes no save, if the disk refused a part of its log (`log`).
    #[cfg(feature = "sqlite")]
    pub fn refused(&self) -> Option<io::Error> {
        self.log()?.refused()
    }

    /// Flushes the log through the one file that is asked for every error of it. False if no connection has it open.
    fn settled(&self) -> io::Result<bool> {
        #[cfg(feature = "sqlite")]
        if let Some(log) = self.log() {
            return super::sealed::settle(&log, &self.db);
        }
        Ok(false)
    }

    fn sync_folder(&self) -> io::Result<()> {
        let folder = self.wal.parent().filter(|p| !p.as_os_str().is_empty());
        folder.map_or(Ok(()), sync_dir).map_err(|e| match e {
            crate::Error::Io { source, .. } => source,
            other => io::Error::other(other.to_string()),
        })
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
        let logged = match self.settled()? {
            true => Ok(()),
            false => OpenOptions::new().write(true).open(&self.wal).and_then(|file| {
                let length = file.metadata()?.len();
                file.sync_data()?;
                self.flushed_bytes.store(length, Ordering::Release);
                Ok(())
            }),
        };
        match logged {
            Ok(()) => {
                if !state.1 {
                    self.sync_folder()?;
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
        #[cfg(feature = "flush-watch")]
        told(&self.wal, self.flushed_bytes());
        state.0 = covers;
        Ok(())
    }

    /// How many flushes it made.
    pub fn sync_count(&self) -> u64 {
        self.syncs.load(Ordering::Acquire)
    }

    /// How much of the log a power loss now is sure to leave, for the test that cuts the power.
    pub fn flushed_bytes(&self) -> u64 {
        #[cfg(feature = "sqlite")]
        if let Some(log) = self.log() {
            return log.sure();
        }
        self.flushed_bytes.load(Ordering::Acquire)
    }

    /// Tells `told` of every flush somebody waits for in this process from now on (`told`), for the test that cuts the power at each.
    #[cfg(feature = "flush-watch")]
    pub fn watch(told: Watch) {
        *WATCH.lock().unwrap_or_else(|e| e.into_inner()) = Some(told);
    }

    /// Holds off every flush, as a stalled disk does.
    pub fn lock_flushed(&self) -> MutexGuard<'_, (u64, bool)> {
        self.flushed.lock().unwrap_or_else(|e| e.into_inner())
    }
}
