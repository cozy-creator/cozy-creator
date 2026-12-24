//! A database's log on a full disk. A limit on how long a file may be stands for the disk: it cuts a write short just as a full disk
//! does.
#![cfg(unix)]
use platform::durable::sealed;
use rusqlite::{Connection, OpenFlags};

const BLOCK: u64 = 4096;

fn at_most(bytes: Option<u64>) {
    let limit = rustix::process::Rlimit {
        current: bytes,
        maximum: None,
    };
    rustix::process::setrlimit(rustix::process::Resource::Fsize, limit).unwrap();
}

fn save(database: &Connection) -> rusqlite::Result<usize> {
    database.execute("INSERT INTO saved(what) VALUES (?1)", ["x".repeat(3000)])
}

/// No write leaves a part of a block at the log's end, where an encrypted folder could never read it again: what was saved is still
/// read, and the same connection saves again once there's room.
#[test]
fn a_full_disk_leaves_the_log_whole() {
    // SAFETY: only ignores the signal that would end this process at the limit, so the write fails instead.
    unsafe { libc::signal(libc::SIGXFSZ, libc::SIG_IGN) };
    for limit in (100_000..400_000).step_by(23_456) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("project.db");
        let database = sealed::open(&path, OpenFlags::default()).unwrap();
        database.execute_batch("PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE saved(n INTEGER PRIMARY KEY, what TEXT)").unwrap();
        at_most(Some(limit));
        let mut saved = 0;
        while save(&database).is_ok() {
            saved += 1;
        }
        let log = std::fs::metadata(dir.path().join("project.db-wal"))
            .unwrap()
            .len();
        assert!(
            saved > 0 && log <= limit && log % BLOCK == 0,
            "{saved} saved, {log} bytes of log, {limit} at most"
        );
        assert!(!sealed::failed(&path));
        let count = |database: &Connection| {
            database
                .query_row("SELECT COUNT(*) FROM saved", [], |row| row.get::<_, i64>(0))
                .unwrap()
        };
        assert_eq!(
            count(&sealed::open(&path, OpenFlags::default()).unwrap()),
            saved
        );
        at_most(None);
        save(&database).unwrap();
        assert_eq!(count(&database), saved + 1);
        assert_eq!(
            database
                .query_row("PRAGMA integrity_check", [], |row| row.get::<_, String>(0))
                .unwrap(),
            "ok"
        );
    }
}
