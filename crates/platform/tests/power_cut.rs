//! Review only, never committed: a power cut before every write, flush and cut of three sessions, their last closes included.
#![cfg(target_os = "linux")]
#![allow(unsafe_code)]
use platform::durable::{Durable, sealed};
use rusqlite::{Connection, OpenFlags, ffi};
use std::{
    ffi::{CStr, c_char, c_int, c_void},
    fs,
    path::{Path, PathBuf},
    ptr,
    sync::{Mutex, atomic::{AtomicU64, Ordering}},
    time::Duration,
};

const BLOCK: usize = 4096;
fn open(path: &Path) -> Connection { sealed::open(path, OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE, Duration::from_secs(5)).unwrap() }
fn beside(path: &Path, end: &str) -> PathBuf { let mut p = path.as_os_str().to_owned(); p.push(end); p.into() }
fn save(database: &Connection, n: i64) {
    // Each save also takes a page back to what it was two saves before.
    database.execute_batch("BEGIN").unwrap();
    database.execute("INSERT INTO saved(n, what) VALUES (?1, ?2)", (n, "x".repeat(n as usize * 397 % 9000))).unwrap();
    database.execute("INSERT OR REPLACE INTO flag VALUES (1, ?1)", [n % 2]).unwrap();
    database.execute_batch("COMMIT").unwrap();
}

/// One file: as written, as last flushed, and what the disk has if only its cuts since then reached it.
#[derive(Default, Clone)]
struct One { path: PathBuf, flushed: Option<Vec<u8>>, cut: Option<Vec<u8>>, was_cut: bool, first: bool }
#[derive(Default)]
struct Steps { files: Vec<One>, out: PathBuf, n: usize, seen: Vec<(PathBuf, String, i64, i64, bool)>, sure: i64, has: i64, refuse_cut: bool, lie: &'static str, order: Vec<String>, seed: u64 }
static STEPS: Mutex<Option<Steps>> = Mutex::new(None);
fn held() -> std::sync::MutexGuard<'static, Option<Steps>> { STEPS.lock().unwrap_or_else(|e| e.into_inner()) }
fn name_of(fd: c_int) -> PathBuf { fs::read_link(format!("/proc/self/fd/{fd}")).unwrap_or_default() }

fn step(what: &str, fd: c_int) {
    let mut held = held();
    let Some(s) = held.as_mut() else { return };
    let name = name_of(fd);
    if !s.files.iter().any(|f| f.path == name) { return; }
    s.n += 1;
    let short = name.file_name().unwrap().to_string_lossy().into_owned();
    s.order.push(format!("{what} {}", if short.ends_with("-wal") { "log" } else { "database" }));
    let now: Vec<Option<Vec<u8>>> = s.files.iter().map(|f| fs::read(&f.path).ok()).collect();
    let index = fs::read(beside(&s.files[0].path, "-shm")).ok();
    let mut random = |under: u64| { s.seed = s.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s.seed >> 33) % under };
    for kind in 0..12 {
        let mut state: Vec<Option<Vec<u8>>> = vec![];
        for (at, file) in s.files.iter().enumerate() {
            state.push(match kind {
                0 => now[at].clone(),
                1 | 2 if at == kind - 1 => file.flushed.clone(),
                1 | 2 => now[at].clone(),
                3 => file.flushed.clone(),
                // Any of the blocks written since its last flush, and its new length or not. A cut reached the disk before what follows it, or neither did.
                _ if file.was_cut && random(3) == 0 => file.flushed.clone(),
                _ => match (&now[at], &file.cut) {
                    (Some(new), old) => {
                        let old = old.clone().unwrap_or_default();
                        let long = if random(2) == 0 { new.len() } else { old.len().min(new.len()) };
                        let mostly = random(3);
                        let mut mixed = vec![0; long];
                        for from in (0..long).step_by(BLOCK) {
                            let to = (from + BLOCK).min(long);
                            let of = if match mostly { 0 => random(2) == 0, 1 => random(8) != 0, _ => random(8) == 0 } { new } else { &old };
                            for n in from..to { mixed[n] = of.get(n).copied().unwrap_or(0); }
                        }
                        Some(mixed)
                    }
                    (None, old) => old.clone(),
                },
            });
        }
        let Some(database) = &state[0] else { continue };
        let at = s.out.join(format!("{}-{kind}", s.n));
        fs::create_dir(&at).unwrap();
        fs::write(at.join("a.db"), database).unwrap();
        if let Some(log) = &state[1] { fs::write(at.join("a.db-wal"), log).unwrap(); }
        if kind % 2 == 0 && let Some(index) = &index { fs::write(at.join("a.db-shm"), index).unwrap(); }
        s.seen.push((at, format!("step {} before {what} of {short}, state {kind}", s.n), s.sure, s.has, s.files[0].first));
    }
}
fn flushed(fd: c_int) {
    let mut held = held();
    let Some(s) = held.as_mut() else { return };
    let (name, lie) = (name_of(fd), s.lie);
    let Some(file) = s.files.iter_mut().find(|f| f.path == name) else { return };
    if (lie == "log") == name.to_string_lossy().ends_with("-wal") && !lie.is_empty() { return; }
    let bytes = fs::read(&name).unwrap();
    (file.flushed, file.cut, file.was_cut, file.first) = (Some(bytes.clone()), Some(bytes), false, false);
}
#[unsafe(no_mangle)]
extern "C" fn fdatasync(fd: c_int) -> c_int { step("flush", fd); let r = unsafe { libc::syscall(libc::SYS_fdatasync, fd) } as c_int; flushed(fd); r }
#[unsafe(no_mangle)]
extern "C" fn fsync(fd: c_int) -> c_int { step("flush", fd); let r = unsafe { libc::syscall(libc::SYS_fsync, fd) } as c_int; flushed(fd); r }
extern "C" fn write_at(fd: c_int, from: *const c_void, n: usize, at: libc::off_t) -> isize {
    // The block a write is going into, or has gone into since the last flush, is what a power cut tears.
    if at == 0 && let Some(file) = held().as_mut().and_then(|s| s.files.iter_mut().find(|f| f.path == name_of(fd))) { file.first = true; }
    step("write", fd);
    if at == 0 && n >= BLOCK && inode(fd) == TORN.load(Ordering::SeqCst) { TORN.store(0, Ordering::SeqCst); }
    unsafe { libc::pwrite(fd, from, n, at) }
}
/// The database whose first block can't be read, as in an encrypted folder once a power cut tore it, until it's written whole.
static TORN: AtomicU64 = AtomicU64::new(0);
fn inode(fd: c_int) -> u64 { let mut of = unsafe { std::mem::zeroed::<libc::stat>() }; if unsafe { libc::fstat(fd, &raw mut of) } == 0 { of.st_ino } else { 0 } }
fn read_at(fd: c_int, to: *mut c_void, n: usize, at: libc::off_t) -> isize {
    let torn = TORN.load(Ordering::SeqCst);
    if torn != 0 && at < BLOCK as libc::off_t && inode(fd) == torn { unsafe { *libc::__errno_location() = libc::EIO; } return -1; }
    unsafe { libc::syscall(libc::SYS_pread64, fd, to, n, at) as isize }
}
#[unsafe(no_mangle)]
extern "C" fn pread64(fd: c_int, to: *mut c_void, n: usize, at: libc::off_t) -> isize { read_at(fd, to, n, at) }
#[unsafe(no_mangle)]
extern "C" fn pread(fd: c_int, to: *mut c_void, n: usize, at: libc::off_t) -> isize { read_at(fd, to, n, at) }
extern "C" fn cut(fd: c_int, to: libc::off_t) -> c_int {
    step(&format!("cut to {}", if to == 0 { "nothing" } else { "its size" }), fd);
    let name = name_of(fd);
    if held().as_ref().is_some_and(|s| s.refuse_cut) && name.to_string_lossy().ends_with("-wal") { return unsafe { libc::ftruncate(-1, to) }; }
    let done = unsafe { libc::ftruncate(fd, to) };
    if let Some(file) = held().as_mut().and_then(|s| s.files.iter_mut().find(|f| f.path == name))
        && let Some(cut) = &mut file.cut && cut.len() > to as usize { cut.truncate(to as usize); file.was_cut = true; }
    done
}
fn hook() {
    let set = |name: &CStr, call: *const c_void| unsafe {
        let files = ffi::sqlite3_vfs_find(ptr::null());
        let name: *const c_char = name.as_ptr();
        let call = std::mem::transmute::<*const c_void, ffi::sqlite3_syscall_ptr>(call);
        assert_eq!((*files).xSetSystemCall.unwrap()(files, name, call), ffi::SQLITE_OK);
    };
    set(c"pwrite", write_at as *const c_void);
    set(c"pwrite64", write_at as *const c_void);
    set(c"ftruncate", cut as *const c_void);
}

/// How many saves a state has, all of them the first ones, or why it can't be used.
fn found(at: &Path) -> Result<i64, String> {
    let said = |e: rusqlite::Error| e.to_string();
    let c = sealed::open(at, OpenFlags::SQLITE_OPEN_READ_WRITE, Duration::from_secs(5)).map_err(said)?;
    c.execute_batch("PRAGMA synchronous=OFF").map_err(said)?;
    let sound: String = c.query_row("PRAGMA integrity_check", [], |r| r.get(0)).map_err(said)?;
    if sound != "ok" { return Err(sound.lines().next().unwrap().into()); }
    let (count, last, whole): (i64, i64, bool) = c.query_row("SELECT COUNT(*), MAX(n), MIN(LENGTH(what) = n * 397 % 9000) FROM saved", [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).map_err(said)?;
    let up: i64 = c.query_row("SELECT up FROM flag", [], |r| r.get(0)).map_err(said)?;
    if up != last % 2 { return Err(format!("{count} saves, but the flag is {up}")); }
    if count != last || !whole { return Err(format!("{count} saves, the last is {last}, whole {whole}")); }
    Ok(count)
}

/// `waits`: each save is flushed before the next (`Durable::wait`), or none is. `closer`: who closes last. Returns the states that fell short.
fn sessions(waits: bool, closer: &str, refuse_cut: bool, lie: &'static str, seed: u64) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let base = fs::canonicalize(dir.path()).unwrap();
    let (path, out) = (base.join("a.db"), base.join("states"));
    fs::create_dir(&out).unwrap();
    {
        let c = open(&path);
        c.execute_batch("PRAGMA journal_mode=WAL; CREATE TABLE saved(n INTEGER PRIMARY KEY, what TEXT); CREATE TABLE flag(k INTEGER PRIMARY KEY, up INTEGER)").unwrap();
        for n in 1..=3 { save(&c, n); }
    }
    let files = [path.clone(), beside(&path, "-wal")].map(|path| { let bytes = fs::read(&path).ok(); One { path, flushed: bytes.clone(), cut: bytes, was_cut: false, first: false } }).into();
    *held() = Some(Steps { files, out, sure: 3, has: 3, refuse_cut, lie, seed, ..Steps::default() });
    let mut has = 3;
    let mut last = vec![];
    for session in 0..3 {
        let c = open(&path);
        let durable = Durable::for_path(path.clone(), true);
        sealed::flushed_by(&c, &durable).unwrap();
        c.execute_batch("PRAGMA wal_autocheckpoint=0").unwrap();
        let other = (closer == "another").then(|| open(&path));
        if let Some(other) = &other { other.query_row("SELECT COUNT(*) FROM saved", [], |_| Ok(())).unwrap(); }
        for turn in 0..5 {
            has += 1;
            held().as_mut().unwrap().has = has;
            save(&c, has);
            if waits {
                durable.wait(durable.committed()).unwrap();
                held().as_mut().unwrap().sure = has;
            }
            // One session copies its log midway, so the next save begins it anew.
            if session == 1 && turn == 2 { c.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |_| Ok(())).unwrap(); held().as_mut().unwrap().sure = has; }
        }
        held().as_mut().unwrap().order.push("close".into());
        drop(c);
        drop(other);
        // What the last close copied is on the disk, whoever waited.
        let mut held = held();
        let s = held.as_mut().unwrap();
        s.sure = has;
        let from = s.order.iter().rposition(|o| o == "close").unwrap();
        last = s.order[from + 1..].to_vec();
        // What stands on the disk between two sessions.
        drop(held);
        let log = fs::metadata(beside(&path, "-wal")).unwrap().len();
        assert_eq!((log == 0, beside(&path, "-shm").exists()), (!refuse_cut, false), "log {log}");
        step_between(&path);
    }
    let steps = held().take().unwrap();
    let mut short = vec![];
    let (mut torn, mut refused) = (0, 0);
    for (at, what, sure, had, first) in &steps.seen {
        if *first {
            let with = at.with_extension("torn");
            fs::create_dir(&with).unwrap();
            for file in fs::read_dir(at).unwrap() { let file = file.unwrap(); fs::copy(file.path(), with.join(file.file_name())).unwrap(); }
            let database = with.join("a.db");
            let ino = std::os::unix::fs::MetadataExt::ino(&fs::metadata(&database).unwrap());
            TORN.store(ino, Ordering::SeqCst);
            // That the stand-in works: nobody can read it.
            refused += i32::from(std::os::unix::fs::FileExt::read_at(&fs::File::open(&database).unwrap(), &mut [0; 100], 0).is_err());
            torn += 1;
            for again in ["", ", opened again"] {
                match found(&database) {
                    Ok(n) if n >= *sure && n <= *had => {}
                    Ok(n) => short.push(format!("{what}, its first block torn{again}: {n} saves, {sure} were sure of {had}")),
                    Err(why) => short.push(format!("{what}, its first block torn{again}: {why}")),
                }
            }
            TORN.store(0, Ordering::SeqCst);
        }
        match found(&at.join("a.db")) {
            Ok(n) if n >= *sure && n <= *had => {}
            Ok(n) => short.push(format!("{what}: {n} saves, {sure} were sure of {had}")),
            Err(why) => short.push(format!("{what}: {why}")),
        }
    }
    last.dedup();
    println!("{torn} of them with the first block torn too, {refused} of those couldn't be read before");
    assert!(torn > 0 && torn == refused);
    println!("waits {waits}, last closed by {closer}, cut refused {refuse_cut}, unflushed {lie:?}: {} steps, {} states, {} fell short; the last close: {}", steps.n, steps.seen.len(), short.len(), last.join(", "));
    assert_eq!(found(&path), Ok(has));
    short
}
/// The states after the last close's own last step.
fn step_between(path: &Path) {
    let file = fs::File::open(path).unwrap();
    step("anything after the close", std::os::fd::AsRawFd::as_raw_fd(&file));
}

#[test]
fn a_power_cut_at_every_step() {
    hook();
    let mut bad = vec![];
    for seed in 0..3 {
        for waits in [true, false] {
            for closer in ["its writer", "another"] {
                for refuse_cut in [false, true] { bad.extend(sessions(waits, closer, refuse_cut, "", seed)); }
            }
        }
    }
    assert!(bad.is_empty(), "{} fell short:\n{}", bad.len(), bad[..bad.len().min(20)].join("\n"));
    // That it would tell: a disk that says it flushed the one file and didn't.
    for lie in ["database", "log"] {
        let short = sessions(true, "its writer", false, lie, 9);
        println!("  {lie} never flushed, for one: {}", short.first().map_or("nothing", |s| s));
        assert!(!short.is_empty());
    }
}
