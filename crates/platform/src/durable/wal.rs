//! A SQLite database's WAL emptied once rows go (cl-984, cl-1031): checkpointed into the database and truncated, so no page
//! image of a deleted row stays in it. One rule for every store that deletes what must leave no trace (Engine's machine
//! journal, Calcifer's state.db).
//!
//! The store holds off its own readers while it empties (no read in flight), and the checkpoint never waits: a reader outside
//! the process that holds an older snapshot, or a write of its own in flight, leaves the emptying owed, said once. The store's
//! next write tries it again ([`Wal::retry`]), later ones at most once a second while it stays owed, and its next start does too.
use rusqlite::Connection;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        OnceLock,
    },
    time::{Duration, Instant},
};

/// How often a write tries an owed emptying again after its first retry: a reader held open for hours never makes every write
/// wait on the store's reads.
const AGAIN: Duration = Duration::from_secs(1);

/// The WAL of one database, and whether an emptying is owed.
pub struct Wal {
    name: &'static str,
    /// Monotonic epoch bumped on every `empty()` request so an older truncate completing can
    /// never clear a newer owed mark.
    owed_epoch: AtomicU64,
    /// Highest epoch whose emptying has succeeded. An emptying is owed while `owed_epoch > cleared_epoch`.
    cleared_epoch: AtomicU64,
    /// Whether the "still holds deleted rows' pages" warning has been logged for the current owed stretch.
    warned: AtomicBool,
    /// When a write last retried the owed emptying, in ms of this process's clock (`now`); 0: not since it became owed.
    retried: AtomicU64,
}

impl Wal {
    /// The WAL of the database a person knows as `name`.
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            owed_epoch: AtomicU64::new(0),
            cleared_epoch: AtomicU64::new(0),
            warned: AtomicBool::new(false),
            retried: AtomicU64::new(0),
        }
    }

    fn is_owed(&self) -> bool {
        self.owed_epoch.load(Ordering::Acquire) > self.cleared_epoch.load(Ordering::Acquire)
    }

    /// Emptied now, on any connection to the database, while the caller holds off its own readers: false, and owed, while a
    /// reader outside them holds an older snapshot or a write is in flight.
    pub fn empty(&self, connection: &Connection) -> bool {
        self.empty_with(|| truncate(connection))
    }

    fn empty_with(&self, run_truncate: impl FnOnce() -> bool) -> bool {
        // Owed before the checkpoint, not after: a busy TRUNCATE still copies and syncs what it can before it answers, and a write
        // that commits meanwhile must find it owed to retry it. A newly owed one is the next write's to retry at once.
        let ticket = self.owed_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let was_owed = ticket - 1 > self.cleared_epoch.load(Ordering::Acquire);
        if !was_owed {
            self.retried.store(0, Ordering::Release);
        }
        let emptied = run_truncate();
        if emptied {
            self.cleared_epoch.fetch_max(ticket, Ordering::AcqRel);
            if !self.is_owed() && self.warned.swap(false, Ordering::AcqRel) {
                tracing::info!("{}: its WAL, owed an emptying, is empty", self.name);
            }
        } else if self.cleared_epoch.load(Ordering::Acquire) < ticket
            && !self.warned.swap(true, Ordering::AcqRel)
        {
            self.retried.store(0, Ordering::Release);
            tracing::warn!(
                "{}: its WAL still holds deleted rows' pages, as a reader outside this process holds an older snapshot, or the disk refuses it; it's emptied after the next write",
                self.name
            );
        }
        emptied
    }

    /// Whether this write should retry the owed emptying now, the retry taken by it: the first write after it became owed, then
    /// one a second at most.
    pub fn retry(&self) -> bool {
        if !self.is_owed() {
            return false;
        }
        let (last, now) = (self.retried.load(Ordering::Acquire), now());
        (last == 0 || now.saturating_sub(last) >= AGAIN.as_millis() as u64)
            && self.retried.compare_exchange(last, now, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }
}

/// Milliseconds of this process's own clock, from its first use; never 0.
fn now() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// `wal_checkpoint(TRUNCATE)` once, never waiting on the connection's busy timeout: a reader that holds an older snapshot
/// answers it busy at once.
fn truncate(connection: &Connection) -> bool {
    let wait = connection.pragma_query_value(None, "busy_timeout", |row| row.get::<_, i64>(0)).map_or(0, |ms| ms.max(0).unsigned_abs());
    if connection.busy_timeout(Duration::ZERO).is_err() {
        return false;
    }
    let emptied = connection.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get::<_, i64>(0)).is_ok_and(|busy| busy == 0);
    let _ = connection.busy_timeout(Duration::from_millis(wait));
    emptied
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn empty_race_newer_owed_is_not_cleared_by_older_truncate() {
        let wal = Arc::new(Wal::new("test.db"));
        let entered = Arc::new(Barrier::new(2));
        let proceed = Arc::new(Barrier::new(2));

        let wal_a = wal.clone();
        let entered_a = entered.clone();
        let proceed_a = proceed.clone();
        let thread_a = std::thread::spawn(move || {
            wal_a.empty_with(|| {
                entered_a.wait();
                proceed_a.wait();
                true
            })
        });

        // Wait until Thread A is mid-truncate, then Thread B fails to truncate a newer delete.
        entered.wait();
        assert!(!wal.empty_with(|| false));
        // Release Thread A so its older truncate succeeds.
        proceed.wait();
        assert!(thread_a.join().unwrap());

        // Thread A's older success MUST NOT erase Thread B's newer owed mark.
        assert!(wal.is_owed());
        assert!(wal.retry());

        // A subsequent successful emptying clears the latest epoch.
        assert!(wal.empty_with(|| true));
        assert!(!wal.is_owed());
        assert!(!wal.retry());
    }
}
