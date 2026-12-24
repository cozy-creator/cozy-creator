//! A database's log on a full disk. A limit on how long a file may be stands for the disk: it cuts a write short just as a full disk
//! does.
#![cfg(unix)]
use platform::durable::sealed;
use rusqlite::{Connection, OpenFlags, ffi};
use std::{
    ffi::{c_char, c_int, c_void},
    fs::File,
    os::unix::fs::MetadataExt,
    path::PathBuf,
    ptr,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

const BLOCK: u64 = 4096;

/// The limit is the whole process's: one test at a time.
fn limited() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    // SAFETY: only ignores the signal that would end this process at the limit, so the write fails instead.
    unsafe { libc::signal(libc::SIGXFSZ, libc::SIG_IGN) };
    ONE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn at_most(bytes: Option<u64>) {
    let limit = rustix::process::Rlimit {
        current: bytes,
        maximum: None,
    };
    rustix::process::setrlimit(rustix::process::Resource::Fsize, limit).unwrap();
}

const TABLE: &str = "PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE saved(n INTEGER PRIMARY KEY, what TEXT)";

fn count(database: &Connection) -> i64 {
    let sound: String = database
        .query_row("PRAGMA integrity_check", [], |row| row.get(0))
        .unwrap();
    assert_eq!(sound, "ok");
    database
        .query_row("SELECT COUNT(*) FROM saved", [], |row| row.get(0))
        .unwrap()
}

fn save(database: &Connection) -> rusqlite::Result<usize> {
    database.execute("INSERT INTO saved(what) VALUES (?1)", ["x".repeat(3000)])
}

/// No write leaves a part of a block at the log's end, where an encrypted folder could never read it again: what was saved is still
/// read, and the same connection saves again once there's room.
#[test]
fn a_full_disk_leaves_the_log_whole() {
    let _one = limited();
    for limit in (100_000..400_000).step_by(23_456) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("project.db");
        let database = sealed::open(&path, OpenFlags::default()).unwrap();
        database.execute_batch(TABLE).unwrap();
        at_most(Some(limit));
        let mut saved = 0;
        while save(&database).is_ok() {
            saved += 1;
        }
        let log = std::fs::metadata(dir.path().join("project.db-wal"))
            .unwrap()
            .len();
        assert!(
            saved > 0 && log % BLOCK == 0 && log <= limit && limit - log < BLOCK,
            "{saved} saved, {log} bytes of log, {limit} at most"
        );
        assert_eq!(
            count(&sealed::open(&path, OpenFlags::default()).unwrap()),
            saved
        );
        at_most(None);
        save(&database).unwrap();
        assert_eq!(count(&database), saved + 1);
    }
}

/// A log, and what it held.
static HELD: Mutex<Option<(PathBuf, Vec<u8>)>> = Mutex::new(None);
static WRITES: AtomicUsize = AtomicUsize::new(0);
static CUTS: AtomicUsize = AtomicUsize::new(0);
static LOST: AtomicUsize = AtomicUsize::new(0);

/// What a kill leaves at this moment: does the log still begin with what it held?
fn look(step: &AtomicUsize) {
    if let Some((log, held)) = &*HELD.lock().unwrap() {
        step.fetch_add(1, Ordering::Relaxed);
        if !std::fs::read(log).is_ok_and(|now| now.starts_with(held)) {
            LOST.fetch_add(1, Ordering::Relaxed);
        }
    }
}

extern "C" fn write(file: c_int, from: *const c_void, amount: usize) -> isize {
    look(&WRITES);
    // SAFETY: SQLite's own call.
    unsafe { libc::write(file, from, amount) }
}

extern "C" fn write_at(file: c_int, from: *const c_void, amount: usize, at: libc::off_t) -> isize {
    look(&WRITES);
    // SAFETY: SQLite's own call.
    unsafe { libc::pwrite(file, from, amount, at) }
}

/// The one file that can't be cut, by its number: a broken block at its beginning, as an encrypted folder has it.
static BROKEN: AtomicU64 = AtomicU64::new(0);

extern "C" fn cut(file: c_int, size: libc::off_t) -> c_int {
    look(&CUTS);
    // SAFETY: SQLite's own call, or one that fails.
    unsafe {
        let mut about: libc::stat = std::mem::zeroed();
        libc::fstat(file, &raw mut about);
        let broken = about.st_ino as u64 == BROKEN.load(Ordering::Relaxed);
        libc::ftruncate(if broken { -1 } else { file }, size)
    }
}

/// `look` before each call by which SQLite writes a file or cuts it.
fn look_at_every_step() {
    let set = |name: &std::ffi::CStr, call: *const c_void| {
        // SAFETY: SQLite's own way to replace a system call, by one with the same signature; it calls it as that.
        unsafe {
            let files = ffi::sqlite3_vfs_find(ptr::null());
            let name: *const c_char = name.as_ptr();
            let call = std::mem::transmute::<*const c_void, ffi::sqlite3_syscall_ptr>(call);
            let done = (*files).xSetSystemCall.expect("it can be replaced")(files, name, call);
            assert_eq!(done, ffi::SQLITE_OK);
        }
    };
    // Which of the three it writes by depends on how it was built.
    set(c"write", write as *const c_void);
    set(c"pwrite", write_at as *const c_void);
    set(c"pwrite64", write_at as *const c_void);
    set(c"ftruncate", cut as *const c_void);
}

/// The log of an earlier build, or of another program, may end within a block, in a save that is on the disk. Whether the next one
/// finds room or not, that save's bytes are neither cut nor written again, so a kill at any step leaves them.
#[test]
fn what_a_log_held_stays_at_every_step() {
    let _one = limited();
    look_at_every_step();
    for room in [0, 1, 3_000, 5_000, 9_000, 30_000, 70_000, 200_000] {
        let dir = tempfile::tempdir().unwrap();
        let (path, log) = (dir.path().join("a.db"), dir.path().join("a.db-wal"));
        let other = Connection::open(&path).unwrap();
        other.execute_batch(TABLE).unwrap();
        let mut saved = 0;
        while saved < 5 {
            saved += save(&other).unwrap() as i64;
        }
        let held = std::fs::read(&log).unwrap();
        let end = held.len() as u64;
        assert_ne!(end % BLOCK, 0);
        let database = sealed::open(&path, OpenFlags::default()).unwrap();
        database
            .execute_batch("PRAGMA wal_autocheckpoint=0")
            .unwrap();
        *HELD.lock().unwrap() = Some((log, held));
        at_most(Some(end + room));
        while save(&database).is_ok() {
            saved += 1;
        }
        let lost = LOST.load(Ordering::Relaxed);
        assert_eq!(
            lost, 0,
            "steps that touched what it held, {room} bytes free"
        );
        assert!(saved > 5 || room < 30_000, "none saved in {room} bytes");
        assert_eq!(
            count(&sealed::open(&path, OpenFlags::default()).unwrap()),
            saved
        );
        at_most(None);
        save(&database).unwrap();
        assert_eq!(count(&database), saved + 1);
        *HELD.lock().unwrap() = None;
    }
    let steps = [&WRITES, &CUTS, &LOST].map(|steps| steps.load(Ordering::Relaxed));
    assert!(steps[0] > 50 && steps[1] >= 8 && steps[2] == 0, "{steps:?}");
}

/// SQLite empties the index a crash left before it uses it. One it can't empty would keep the database shut for good.
#[test]
fn a_broken_index_is_made_anew() {
    let _one = limited();
    look_at_every_step();
    let dir = tempfile::tempdir().unwrap();
    let used = Connection::open(dir.path().join("a.db")).unwrap();
    used.execute_batch(TABLE).unwrap();
    save(&used).unwrap();
    for (name, flags) in [
        ("b.db", OpenFlags::SQLITE_OPEN_READ_WRITE),
        ("c.db", OpenFlags::SQLITE_OPEN_READ_ONLY),
    ] {
        for end in ["", "-wal", "-shm"] {
            let to = dir.path().join(format!("{name}{end}"));
            std::fs::copy(dir.path().join(format!("a.db{end}")), to).unwrap();
        }
        // Open for as long as its number stands for it.
        let index = File::open(dir.path().join(format!("{name}-shm"))).unwrap();
        BROKEN.store(index.metadata().unwrap().ino(), Ordering::Relaxed);
        let path = dir.path().join(name);
        let refused =
            Connection::open(&path)
                .unwrap()
                .query_row("SELECT COUNT(*) FROM saved", [], |row| row.get::<_, i64>(0));
        assert!(refused.is_err());
        assert_eq!(count(&sealed::open(&path, flags).unwrap()), 1);
        BROKEN.store(0, Ordering::Relaxed);
    }
}
