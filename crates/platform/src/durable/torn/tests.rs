//! The calls by which SQLite reads, writes and cuts files, and `super::read`, stand for an encrypted folder: a block is read or written
//! as a whole, and a torn one only written.
#![allow(unsafe_code)]
use super::{BACKING, Kept, beside, kept};
use crate::durable::{Durable, sealed};
use rusqlite::{Connection, OpenFlags, ffi};
use std::{
    collections::BTreeMap,
    ffi::{CStr, c_int, c_void},
    fs::{self, File},
    io,
    mem::zeroed,
    os::{fd::AsRawFd, unix::fs::MetadataExt},
    path::Path,
    ptr,
    sync::{Mutex, MutexGuard, PoisonError},
    time::Duration,
};

const BLOCK: u64 = 4096;
const PAGE: u64 = 4120;
const ALWAYS: u32 = u32::MAX;

/// Of a file, by its number, the blocks that can't be read, and how often. It is held open, so no other file gets that number.
static TORN: Mutex<BTreeMap<u64, (File, BTreeMap<u64, u32>)>> = Mutex::new(BTreeMap::new());

fn number(file: c_int) -> u64 {
    // SAFETY: only asks about an open file.
    unsafe {
        let mut about: libc::stat = zeroed();
        libc::fstat(file, &raw mut about);
        about.st_ino as u64
    }
}

/// Whether a call on `from..to` of `file` fails. One that writes whole blocks makes them good.
fn fails(file: c_int, from: i64, to: u64, writes: bool) -> bool {
    let (from, number) = (from as u64, number(file));
    let mut files = TORN.lock().unwrap();
    let Some((_, blocks)) = files.get_mut(&number) else {
        return false;
    };
    if writes {
        blocks.retain(|block, _| !(from <= block * BLOCK && (block + 1) * BLOCK <= to));
    }
    let mut failed = false;
    blocks.retain(|block, times| {
        if from < (block + 1) * BLOCK && block * BLOCK < to {
            failed = true;
            *times -= u32::from(*times != ALWAYS);
        }
        *times > 0
    });
    failed
}

/// As Linux 7.0 refuses a torn block that is read through its cache. For 6.8 it's EPERM.
fn refused() -> isize {
    // SAFETY: where this thread has its last error, which SQLite reads next.
    unsafe {
        #[cfg(target_os = "linux")]
        let error = libc::__errno_location();
        #[cfg(not(target_os = "linux"))]
        let error = libc::__error();
        *error = libc::EIO;
    }
    -1
}

pub(super) fn read(file: &File, at: usize) -> io::Result<()> {
    match fails(file.as_raw_fd(), at as i64, at as u64 + 1, false) {
        true => Err(io::Error::from_raw_os_error(libc::EIO)),
        false => Ok(()),
    }
}

extern "C" fn read_at(file: c_int, to: *mut c_void, amount: usize, at: libc::off_t) -> isize {
    if fails(file, at, at as u64 + amount as u64, false) {
        return refused();
    }
    // SAFETY: SQLite's own call.
    unsafe { libc::pread(file, to, amount, at) }
}

extern "C" fn write_at(file: c_int, from: *const c_void, amount: usize, at: libc::off_t) -> isize {
    if fails(file, at, at as u64 + amount as u64, true) {
        return refused();
    }
    // SAFETY: as above.
    unsafe { libc::pwrite(file, from, amount, at) }
}

extern "C" fn read_on(file: c_int, to: *mut c_void, amount: usize) -> isize {
    // SAFETY: only asks where an open file is.
    let at = unsafe { libc::lseek(file, 0, libc::SEEK_CUR) };
    if fails(file, at, at as u64 + amount as u64, false) {
        return refused();
    }
    // SAFETY: as above.
    unsafe { libc::read(file, to, amount) }
}

extern "C" fn write_on(file: c_int, from: *const c_void, amount: usize) -> isize {
    // SAFETY: only asks where an open file is.
    let at = unsafe { libc::lseek(file, 0, libc::SEEK_CUR) };
    if fails(file, at, at as u64 + amount as u64, true) {
        return refused();
    }
    // SAFETY: as above.
    unsafe { libc::write(file, from, amount) }
}

extern "C" fn cut(file: c_int, size: libc::off_t) -> c_int {
    let size_now = size as u64;
    let fails = size_now % BLOCK != 0 && fails(file, size, size_now + 1, false);
    if !fails && let Some((_, blocks)) = TORN.lock().unwrap().get_mut(&number(file)) {
        blocks.retain(|block, _| block * BLOCK < size_now);
    }
    // SAFETY: as above.
    unsafe { libc::ftruncate(if fails { -1 } else { file }, size) }
}

/// One test at a time, on an encrypted folder.
fn encrypted() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let set = |name: &CStr, call: *const c_void| {
        // SAFETY: SQLite's own way to replace a system call, by one with the same signature; it calls it as that.
        unsafe {
            let files = ffi::sqlite3_vfs_find(ptr::null());
            let call = std::mem::transmute::<*const c_void, ffi::sqlite3_syscall_ptr>(call);
            let done = (*files).xSetSystemCall.unwrap()(files, name.as_ptr(), call);
            assert_eq!(done, ffi::SQLITE_OK);
        }
    };
    // Which of them it uses depends on how it was built.
    set(c"read", read_on as *const c_void);
    set(c"pread", read_at as *const c_void);
    set(c"pread64", read_at as *const c_void);
    set(c"write", write_on as *const c_void);
    set(c"pwrite", write_at as *const c_void);
    set(c"pwrite64", write_at as *const c_void);
    set(c"ftruncate", cut as *const c_void);
    one
}

/// Only this block of the log can't be read, `times`. The disk has every byte of the encrypted log if it's torn.
fn block_fails(database: &Path, block: u64, times: u32, torn: bool) {
    let file = File::open(beside(database, "-wal")).unwrap();
    let log = file.metadata().unwrap();
    let mut files = TORN.lock().unwrap();
    files.clear();
    files.insert(log.ino(), (file, BTreeMap::from([(block, times)])));
    let backing = database.with_file_name(BACKING);
    let _ = fs::remove_dir_all(&backing);
    if torn {
        fs::create_dir_all(backing.join("inner")).unwrap();
        let stored = File::create(backing.join("inner/stored")).unwrap();
        let rest = log.len() % BLOCK;
        let blocks = log.len() / BLOCK * (BLOCK + 28);
        stored
            .set_len(16 + blocks + if rest == 0 { 0 } else { rest + 28 })
            .unwrap();
        stored.set_modified(log.modified().unwrap()).unwrap();
    }
}

fn tear(database: &Path, block: u64) {
    block_fails(database, block, ALWAYS, true);
}

fn try_open(database: &Path) -> rusqlite::Result<Connection> {
    sealed::open(database, OpenFlags::default(), Duration::from_secs(5))
}

/// Whose saves end where the next one begins, as those of earlier builds.
fn create(database: &Path) -> Connection {
    let open = try_open(database).unwrap();
    open.execute_batch("PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; PRAGMA synchronous=NORMAL; CREATE TABLE saved(n INTEGER PRIMARY KEY, what TEXT); CREATE INDEX by_what ON saved(what)").unwrap();
    open
}

fn save(database: &Connection, n: i64) {
    let what = format!("{n:04}{}", "x".repeat(n as usize * 397 % 9000));
    database
        .execute("INSERT INTO saved VALUES (?1, ?2)", (n, what))
        .unwrap();
}

fn found(database: &Connection) -> rusqlite::Result<i64> {
    let ask =
        "SELECT (SELECT integrity_check FROM pragma_integrity_check) = 'ok', COUNT(*) FROM saved";
    let (sound, found): (bool, i64) =
        database.query_row(ask, [], |row| Ok((row.get(0)?, row.get(1)?)))?;
    assert!(sound);
    Ok(found)
}

fn count(database: &Path) -> i64 {
    found(&try_open(database).unwrap()).unwrap()
}

/// Copies what the log has into the database: all of it, or an error.
fn copy_all(database: &Connection, how: &str) -> rusqlite::Result<()> {
    let ask = format!("PRAGMA wal_checkpoint({how})");
    let busy: i64 = database.query_row(&ask, [], |row| row.get(0))?;
    assert_eq!(busy, 0);
    Ok(())
}

/// Where the log's last save ends.
fn end(database: &Connection) -> u64 {
    let pages: u32 = database
        .query_row("PRAGMA wal_checkpoint(NOOP)", [], |row| row.get(1))
        .unwrap();
    u64::from(pages) * PAGE + 32
}

/// A database and its log, as a power loss leaves them.
struct Was {
    database: Vec<u8>,
    log: Vec<u8>,
}

impl Was {
    fn of(database: &Path) -> Self {
        let read = |path: &Path| fs::read(path).unwrap();
        Self {
            database: read(database),
            log: read(&beside(database, "-wal")),
        }
    }

    fn put(&self, database: &Path) {
        TORN.lock().unwrap().clear();
        for kept in kept(database) {
            let _ = fs::remove_file(kept.database);
            fs::remove_file(kept.log).unwrap();
        }
        let _ = fs::remove_file(beside(database, "-shm"));
        fs::write(database, &self.database).unwrap();
        fs::write(beside(database, "-wal"), &self.log).unwrap();
    }

    /// It stays shut, says why, and nothing of it was changed.
    fn stays(&self, database: &Path, why: &str) {
        let said = try_open(database).unwrap_err().to_string();
        assert!(said.contains(why) && said.contains("-wal"), "{said}");
        assert!(said.ends_with("Nothing was changed"), "{said}");
        self.is(database);
        assert!(kept(database).is_empty());
    }

    fn is(&self, database: &Path) {
        assert!(fs::read(database).unwrap() == self.database);
        assert!(fs::read(beside(database, "-wal")).unwrap() == self.log);
    }

    fn is_kept(&self, database: &Path, block: u64) -> Kept {
        let mut all = kept(database);
        let one = all.pop().unwrap();
        assert!(all.is_empty() && fs::read(&one.database).unwrap() == self.database);
        let (log, at) = (fs::read(&one.log).unwrap(), (block * BLOCK) as usize);
        let end = log.len().min(at + BLOCK as usize);
        assert!(log[..at] == self.log[..at] && log[end..] == self.log[end..]);
        assert!(log[at..end].iter().all(|byte| *byte == 0));
        one
    }
}

/// Whichever block of a log is torn, also one in which the log ends, no save is lost but the last, and that is said. With a later save
/// there, or what is lost in the database, all stays as it is.
#[test]
fn a_torn_block_costs_the_last_save_at_most() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    for copied in [0, 12, 20] {
        let from = dir.path().join(format!("{copied}.db"));
        let writer = create(&from);
        let mut ends = vec![end(&writer)];
        // Its read keeps the log from beginning anew once all of it is copied.
        let reader = Connection::open(&from).unwrap();
        for n in 1..=20 {
            save(&writer, n);
            ends.push(end(&writer));
            if n == copied {
                reader
                    .execute_batch("BEGIN; SELECT COUNT(*) FROM saved")
                    .unwrap();
                copy_all(&writer, "PASSIVE").unwrap();
            }
        }
        let last = ends[20];
        let to = dir.path().join("to.db");
        let mut opened = 0;
        for (block, length) in (0..=(last - 1) / BLOCK)
            .flat_map(|block| [60, 3156, BLOCK].map(|length| (block, length)))
        {
            let (begin, end) = (block * BLOCK, (block + 1) * BLOCK);
            let mut was = Was::of(&from);
            let mut asked = 20;
            if length < BLOCK {
                // The tables were flushed long before, and what was copied before that.
                if begin < ends[copied as usize] {
                    continue;
                }
                was.log.truncate((begin + length) as usize);
                asked = ends.iter().filter(|end| **end <= begin + length).count() as i64 - 1;
            }
            was.put(&to);
            tear(&to, block);
            let later = length == BLOCK && last - PAGE >= end;
            // Only the last save is torn, and each of its pages says whether the save ends with it.
            let own = ends[19] <= begin
                && !(ends[19]..last)
                    .step_by(PAGE as usize)
                    .any(|page| page < end && begin < page + 24);
            let database = match try_open(&to) {
                Ok(database) => database,
                Err(_) if later && !own => {
                    was.stays(&to, "more than the last save may be damaged");
                    continue;
                }
                Err(why) => {
                    assert_eq!(copied, 20, "block {block}: {why}");
                    was.stays(&to, "the database");
                    continue;
                }
            };
            opened += 1;
            let there = found(&database).unwrap();
            assert!(!later || there == 19, "block {block} of {last} bytes");
            let before = ends.iter().filter(|end| **end <= begin).count() as i64 - 1;
            assert!((before.max(copied)..=20).contains(&there), "{there} saves");
            // SQLite reads nothing of a page that the log ends in.
            let said = match length < BLOCK && kept(&to).is_empty() {
                true => 0,
                false => was.is_kept(&to, block).saves.unwrap(),
            };
            assert!(i64::from(said) >= asked - there, "{said}, not {asked}");
            save(&database, 100);
            drop(database);
            assert_eq!(count(&to), there + 1);
        }
        assert!(opened > 0 || copied == 20);
    }
}

/// A save ends before the block that the next one begins in, which a power loss tears as that one is written. So none of it is lost.
#[test]
fn a_save_shares_no_block_with_the_next() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create(&from);
    sealed::flushed_by(&writer, &Durable::for_path(from.clone(), true)).unwrap();
    for n in 1..=40 {
        save(&writer, n);
        Was::of(&from).put(&to);
        tear(&to, end(&writer) / BLOCK);
        assert_eq!(count(&to), n);
    }
}

/// Most saves leave the end of the page they come to last as it was: then the last one isn't lost either, wherever that page's older
/// version is.
#[test]
fn the_end_of_the_last_save_is_found_again() {
    let _one = encrypted();
    for (emptied, short) in [(false, false), (true, false), (true, true)] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.db");
        let database = create(&path);
        let what = "x".repeat(50);
        for n in 1..=30 {
            let row = (n, format!("{what}{n}"));
            database
                .execute("INSERT INTO saved VALUES (?1, ?2)", row)
                .unwrap();
        }
        if emptied {
            copy_all(&database, "TRUNCATE").unwrap();
        }
        database
            .execute("INSERT INTO saved VALUES (31, ?1)", [&what])
            .unwrap();
        let (mut was, end) = (Was::of(&path), end(&database));
        if short {
            // The power went as the log grew: it ends in the next page.
            was.log.truncate(end as usize + 60);
        }
        let (to, block) = (dir.path().join("to.db"), (end - 1) / BLOCK);
        was.put(&to);
        tear(&to, block);
        assert_eq!(count(&to), 31);
        was.is_kept(&to, block);
    }
}

/// A checkpoint copies page by page. The last save's end can't be read, so nothing of that save may get into the database, which would
/// keep half of it.
#[test]
fn nothing_is_copied_of_a_log_that_cannot_be_read_whole() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.db");
    let database = create(&path);
    for n in 1..=30 {
        save(&database, n);
    }
    database
        .execute_batch("CREATE TABLE more(n INTEGER PRIMARY KEY, what TEXT)")
        .unwrap();
    copy_all(&database, "TRUNCATE").unwrap();
    // One save in many pages. The last is a new one, filled from its end, so nothing says what was there.
    database.execute_batch("BEGIN").unwrap();
    for n in 1..=60 {
        let what = format!("{n:04}{}", "x".repeat(900));
        database
            .execute("INSERT INTO more VALUES (?1, ?2)", (n, what))
            .unwrap();
    }
    database.execute_batch("COMMIT").unwrap();
    let was = Was::of(&path);
    tear(&path, (end(&database) - 1) / BLOCK);
    copy_all(&database, "PASSIVE").unwrap_err();
    drop(database);
    was.is(&path);
    let database = try_open(&path).unwrap();
    let more: i64 = database
        .query_row("SELECT COUNT(*) FROM more", [], |row| row.get(0))
        .unwrap();
    assert_eq!((found(&database).unwrap(), more), (30, 0));
}

/// A checkpoint of an earlier build did copy it, up to the page it couldn't read, or a power loss kept some of its writes from the disk:
/// whichever page of the lost save the database has, it stays as it is.
#[test]
fn a_part_of_the_lost_save_in_the_database_is_seen() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.db");
    let database = create(&path);
    database.execute_batch("CREATE TABLE more(n)").unwrap();
    copy_all(&database, "TRUNCATE").unwrap();
    database.execute_batch("BEGIN").unwrap();
    save(&database, 22);
    database
        .execute_batch("INSERT INTO more VALUES (1); COMMIT")
        .unwrap();
    let (was, end) = (Was::of(&path), end(&database));
    let to = dir.path().join("to.db");
    let pages: Vec<_> = (32..end).step_by(PAGE as usize).collect();
    assert!(pages.len() > 3);
    for page in &pages[..pages.len() - 1] {
        let at = *page as usize;
        let number = u32::from_be_bytes(was.log[at..at + 4].try_into().unwrap()) as usize;
        let mut part = Was {
            database: was.database.clone(),
            log: was.log.clone(),
        };
        let there = (number - 1) * BLOCK as usize;
        part.database
            .resize(part.database.len().max(there + BLOCK as usize), 0);
        part.database[there..there + BLOCK as usize]
            .copy_from_slice(&was.log[at + 24..at + PAGE as usize]);
        // Not the last page's end, which the database may have.
        for block in 1..(pages[pages.len() - 1] / BLOCK) {
            part.put(&to);
            tear(&to, block);
            if block * BLOCK > *page {
                part.stays(&to, "");
            }
        }
        part.put(&to);
        tear(&to, (end - 1) / BLOCK);
        part.stays(
            &to,
            "the database already has a part of what was being saved",
        );
    }
}

/// Whichever blocks of a log can't be read any more, and however much of it was copied before: a project opens only as one of its saves
/// left it.
#[test]
fn it_opens_only_as_a_save_left_it() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let to = dir.path().join("to.db");
    let state = |database: &Connection| -> Vec<(i64, i64, i64)> {
        found(database).unwrap();
        let ask: Vec<_> = (0..5)
            .map(|table| format!("SELECT {table}, k, save FROM t{table}"))
            .collect();
        let mut ask = database
            .prepare(&(ask.join(" UNION ALL ") + " ORDER BY 1, 2"))
            .unwrap();
        let rows = ask.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)));
        rows.unwrap().map(Result::unwrap).collect()
    };
    let mut random = 0x9e37_79b9_7f4a_7c15_u64;
    let mut below = |most: u64| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random % most
    };
    let (mut opened, mut refused) = (0, 0);
    for story in 0..150 {
        let from = dir.path().join(format!("{story}.db"));
        let writer = create(&from);
        for table in 0..5 {
            let new = format!("CREATE TABLE t{table}(k INTEGER PRIMARY KEY, save INTEGER)");
            writer.execute_batch(&new).unwrap();
        }
        copy_all(&writer, "TRUNCATE").unwrap();
        writer.execute_batch("PRAGMA synchronous=OFF").unwrap();
        // Mostly the whole log is in the database.
        let copied = 20 - below(3) * below(4);
        let mut states = vec![state(&writer)];
        for save in 1..=20 {
            let add = format!("INSERT OR REPLACE INTO t{} VALUES (?1, ?2)", below(5));
            writer.execute(&add, (below(40) as i64, save)).unwrap();
            states.push(state(&writer));
            if save as u64 == copied {
                copy_all(&writer, "PASSIVE").unwrap();
            }
        }
        let (was, blocks) = (Was::of(&from), (end(&writer) - 1) / BLOCK + 1);
        let many = 1 + below(blocks.min(12));
        let first = [blocks - many, below(blocks - many + 1)][below(2) as usize];
        was.put(&to);
        tear(&to, first);
        for (_, torn) in TORN.lock().unwrap().values_mut() {
            torn.extend((first..first + many).map(|block| (block, ALWAYS)));
        }
        let Ok(database) = try_open(&to) else {
            was.is(&to);
            assert!(kept(&to).is_empty());
            refused += 1;
            continue;
        };
        opened += 1;
        let now = state(&database);
        let there = states.iter().rposition(|state| *state == now);
        let there = there.unwrap_or_else(|| panic!("{many} blocks: no save left it so"));
        assert!(20 - there <= kept(&to)[0].saves.unwrap() as usize);
    }
    assert!(opened > 0 && refused > 0, "{opened}, {refused}");
}

/// A read that fails for a moment, or for as long as the disk doesn't answer, costs nothing: only a block that the disk has, and the
/// encrypted folder refuses, is torn.
#[test]
fn a_read_that_fails_is_no_torn_block() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let from = dir.path().join("from.db");
    let writer = create(&from);
    for n in 1..=20 {
        save(&writer, n);
    }
    let (was, last) = (Was::of(&from), (end(&writer) - 1) / BLOCK);
    let to = dir.path().join("to.db");
    for (block, times) in [5, last]
        .into_iter()
        .flat_map(|block| (1..=9).map(move |times| (block, times)))
    {
        for torn in [false, true] {
            // Once the disk has given all of the log, a torn block fails for good.
            if torn && times > 3 {
                continue;
            }
            was.put(&to);
            block_fails(&to, block, times, torn);
            let there = (0..9).find_map(|_| {
                let database = try_open(&to).inspect_err(|_| was.is(&to)).ok()?;
                found(&database).ok()
            });
            assert_eq!(there, Some(20), "block {block} fails {times} times");
            assert!(kept(&to).is_empty());
        }
    }
    was.put(&to);
    block_fails(&to, last, ALWAYS, false);
    was.stays(&to, "Input/output error");
}

/// Behind what SQLite reads of a log a torn block costs nothing, and keeps nothing out: neither a checkpoint nor the next save.
#[test]
fn a_torn_block_behind_the_last_save_is_no_damage() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let from = dir.path().join("from.db");
    let writer = create(&from);
    save(&writer, 1);
    let begin = end(&writer);
    save(&writer, 22);
    let (mut was, last) = (Was::of(&from), (end(&writer) - 1) / BLOCK);
    // The save's first page is a mix of old and new blocks.
    was.log[begin as usize + 2000..][..100].fill(0xee);
    let to = dir.path().join("to.db");
    for copied in [false, true] {
        was.put(&to);
        tear(&to, last);
        let database = try_open(&to).unwrap();
        assert!(kept(&to).is_empty());
        if copied {
            copy_all(&database, "PASSIVE").unwrap();
        }
        save(&database, 30);
        assert_eq!(found(&database).unwrap(), 2);
        drop(database);
        assert_eq!(count(&to), 2);
    }
}

/// Nothing goes by what is kept: a sound database put in the place of the one that was damaged stays as it is.
#[test]
fn a_database_put_back_is_left_alone() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.db");
    let database = create(&path);
    save(&database, 1);
    copy_all(&database, "TRUNCATE").unwrap();
    let sound = fs::read(&path).unwrap();
    save(&database, 22);
    let was = Was::of(&path);
    let block = (end(&database) - 1) / BLOCK;
    let to = dir.path().join("to.db");
    was.put(&to);
    tear(&to, block);
    assert_eq!(count(&to), 1);
    was.is_kept(&to, block);
    // As an earlier build marked a save that it was to put right.
    for page in 1..=sound.len() as u64 / BLOCK {
        fs::write(
            beside(&to, &format!("-wal.damaged-{page}-half-{page}-100")),
            "",
        )
        .unwrap();
    }
    fs::write(&to, &sound).unwrap();
    assert_eq!(count(&to), 1);
    assert!(fs::read(&to).unwrap() == sound);
    was.is_kept(&to, block);
}

/// Until the log is replaced, all is as it was, whatever fails or stops, and the next try begins again with the same copies.
#[test]
fn a_repair_that_stopped_is_made_again() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let from = dir.path().join("from.db");
    let writer = create(&from);
    for n in 1..=20 {
        save(&writer, n);
    }
    let (was, block) = (Was::of(&from), (end(&writer) - 1) / BLOCK);
    let to = dir.path().join("to.db");
    let log = beside(&to, "-wal");
    let begin = || {
        was.put(&to);
        let log = File::options().write(true).open(&log).unwrap();
        log.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1000))
            .unwrap();
        tear(&to, block);
    };
    begin();
    let there = count(&to);
    let first = was.is_kept(&to, block);
    begin();
    // The power went as they were copied.
    fs::write(&first.database, "part of it").unwrap();
    fs::write(&first.log, "").unwrap();
    assert_eq!(count(&to), there);
    assert_eq!(was.is_kept(&to, block).log, first.log);
    // One of the copies can't be written.
    begin();
    fs::create_dir(&first.log).unwrap();
    let said = try_open(&to).unwrap_err().to_string();
    assert!(said.ends_with("Nothing was changed"), "{said}");
    was.is(&to);
    assert!(!first.database.exists());
    fs::remove_dir(&first.log).unwrap();
    assert_eq!(count(&to), there);
    was.is_kept(&to, block);
}

/// A log whose very first save was torn holds nothing, and doesn't keep the next one out: neither one so short that SQLite reads none of
/// it, nor a whole block.
#[test]
fn a_log_torn_as_it_began_begins_again() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.db");
    drop(create(&path));
    for (n, length) in [(1, 20), (2, 3000), (3, 65536)] {
        fs::write(beside(&path, "-wal"), vec![0; length]).unwrap();
        tear(&path, 0);
        let database = try_open(&path).unwrap();
        save(&database, n);
        drop(database);
        assert_eq!(count(&path), n);
    }
}
