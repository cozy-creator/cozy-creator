//! A process of its own, as many open one database at once here, and `full_disk` limits how long a file of its process may get.
#![cfg(unix)]
use std::path::{Path, PathBuf};

/// Processes that open the database, write a row and close it, over and over: often one closes it as the last while another opens it.
#[test]
fn a_database_opened_as_another_closes_it_keeps_every_row() {
    let open = |at: &Path| platform::durable::sealed::open(at, rusqlite::OpenFlags::default(), std::time::Duration::from_secs(60)).unwrap();
    if let Some(at) = std::env::var_os("OPENS_AND_CLOSES").map(PathBuf::from) {
        std::thread::scope(|scope| for _ in 0..2 { scope.spawn(|| for _ in 0..100 {
            open(&at).execute("INSERT INTO edits (text) VALUES (?1)", ["row".repeat(400)]).unwrap();
        }); });
        return;
    }
    let me = std::thread::current().name().unwrap().to_owned();
    let home = tempfile::tempdir().unwrap();
    let at = home.path().join("records.sqlite3");
    let beside = || ["records.sqlite3-wal", "records.sqlite3-shm"].map(|name| std::fs::metadata(at.with_file_name(name)).map(|meta| meta.len()).ok());
    let [first, second] = [(); 2].map(|_| open(&at));
    first.execute_batch("PRAGMA journal_mode = WAL; CREATE TABLE edits (n INTEGER PRIMARY KEY, text TEXT)").unwrap();
    second.execute("INSERT INTO edits (text) VALUES ('one')", []).unwrap();
    drop(first);
    assert!(beside()[1].is_some(), "another has it open");
    drop(second);
    assert_eq!(beside(), [Some(0), None]);
    let run = || std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", &me]).env("OPENS_AND_CLOSES", &at).stdout(std::process::Stdio::null()).spawn().unwrap();
    for mut process in [(); 4].map(|_| run()) { assert!(process.wait().unwrap().success()); }
    assert_eq!(beside(), [Some(0), None]);
    let conn = open(&at);
    assert_eq!(conn.query_row("SELECT COUNT(*) FROM edits", [], |row| row.get::<_, i64>(0)).unwrap(), 4 * 2 * 100 + 1);
    assert_eq!(conn.query_row("PRAGMA integrity_check", [], |row| row.get::<_, String>(0)).unwrap(), "ok");
}
