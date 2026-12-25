//! Throwaway (cl-1631): a process is killed and leaves its log, on any system. The next one writes that anew and saves, also while
//! somebody still reads the database.
use platform::durable::{Durable, sealed};
use rusqlite::{Connection, OpenFlags};
use std::{io::{BufRead as _, BufReader}, path::{Path, PathBuf}, process::{Command, Stdio}, time::{Duration, Instant}};

fn open(at: &Path, flags: OpenFlags) -> Connection {
    sealed::open(at, flags, Duration::from_secs(5)).unwrap()
}

fn save(conn: &Connection, durable: &Durable, n: i64) {
    conn.execute("INSERT INTO edits (n, text) VALUES (?1, ?2)", (n, "row".repeat(n as usize * 97 % 3000))).unwrap();
    durable.wait(durable.committed()).unwrap();
}

fn count(conn: &Connection) -> (i64, i64, String) {
    conn.query_row("SELECT COUNT(*), MAX(n), (SELECT integrity_check FROM pragma_integrity_check) FROM edits", [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?))).unwrap()
}

#[test]
fn a_log_that_a_killed_process_left_is_written_anew() {
    if let Some(at) = std::env::var_os("LEAVES").map(PathBuf::from) {
        let conn = open(&at, OpenFlags::default());
        conn.execute_batch("PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS edits (n INTEGER PRIMARY KEY, text TEXT)").unwrap();
        let durable = Durable::for_path(at, true);
        sealed::flushed_by(&conn, &durable).unwrap();
        for n in 1..=50 { save(&conn, &durable, n); }
        eprintln!("ready");
        loop { std::thread::sleep(Duration::from_secs(1)); }
    }
    let me = std::thread::current().name().unwrap().to_owned();
    for reads in [false, true] {
        let home = tempfile::tempdir().unwrap();
        let at = home.path().canonicalize().unwrap().join("project.db");
        let mut left = Command::new(std::env::current_exe().unwrap()).args(["--exact", &me, "--nocapture"]).env("LEAVES", &at).stderr(Stdio::piped()).stdout(Stdio::null()).spawn().unwrap();
        let ready = BufReader::new(left.stderr.take().unwrap()).lines().any(|line| line.unwrap().contains("ready"));
        left.kill().unwrap();
        left.wait().unwrap();
        assert!(ready);
        let files = || {
            let mut all: Vec<_> = std::fs::read_dir(home.path()).unwrap().map(|entry| { let entry = entry.unwrap(); (entry.file_name().into_string().unwrap(), entry.metadata().unwrap().len()) }).collect();
            all.sort();
            all
        };
        let was = files();
        let reader = reads.then(|| { let conn = open(&at, OpenFlags::SQLITE_OPEN_READ_ONLY); assert_eq!(count(&conn), (50, 50, "ok".into())); conn });
        let begun = Instant::now();
        let conn = std::thread::scope(|scope| {
            let conn = scope.spawn(|| open(&at, OpenFlags::default()));
            if reads { std::thread::sleep(Duration::from_millis(300)); }
            drop(reader);
            conn.join().unwrap()
        });
        println!("reader {reads}: {was:?}, opened in {:?}: {:?}", begun.elapsed(), files());
        let durable = Durable::for_path(at.clone(), true);
        sealed::flushed_by(&conn, &durable).unwrap();
        assert!(durable.refused().is_none());
        let long = |all: &[(String, u64)]| all.iter().find(|(name, _)| name == "project.db-wal").unwrap().1;
        assert!(long(&was) % 4096 == 0 && long(&files()) < long(&was), "the log was written anew, without the room behind it");
        assert!(!files().iter().any(|(name, _)| name.ends_with(".new")));
        assert_eq!(count(&conn), (50, 50, "ok".into()));
        save(&conn, &durable, 51);
        conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get::<_, i64>(0)).unwrap();
        save(&conn, &durable, 52);
        drop(conn);
        println!("closed: {:?}", files());
        assert_eq!(count(&open(&at, OpenFlags::default())), (52, 52, "ok".into()));
    }
}
