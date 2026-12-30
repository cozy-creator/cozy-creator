//! The calls by which SQLite reads, writes and cuts files, and `super::read`, stand for an encrypted folder: a block is read or written
//! as a whole, and a torn one only written.
#![allow(unsafe_code)]
use super::{HAS, Kept, Log, beside, kept, views::Behind};
use crate::durable::{Durable, sealed};
use rusqlite::{Connection, OpenFlags, ffi};
use std::{
    collections::BTreeMap,
    ffi::{CStr, c_int, c_void},
    fs::{self, File},
    io,
    mem::zeroed,
    ops::Range,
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

/// Where the encrypted log of the last database is that a block was torn of.
static BEHIND: Mutex<Option<Behind>> = Mutex::new(None);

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
    // Somewhere else than the view, which doesn't tell where.
    let backing = database.parent().unwrap().join("elsewhere/files");
    let _ = fs::remove_dir_all(&backing);
    let behind = Behind::new(database.parent().unwrap(), &backing);
    *BEHIND.lock().unwrap() = Some(behind);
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

/// This block of the database can't be read either.
fn tear_too(database: &Path, block: u64) {
    let file = File::open(database).unwrap();
    let blocks = BTreeMap::from([(block, ALWAYS)]);
    let number = file.metadata().unwrap().ino();
    TORN.lock().unwrap().insert(number, (file, blocks));
}

/// These blocks of the log.
fn tear_all(database: &Path, blocks: &[u64]) {
    tear(database, blocks[0]);
    for (_, torn) in TORN.lock().unwrap().values_mut() {
        torn.extend(blocks.iter().map(|block| (*block, ALWAYS)));
    }
}

fn try_open(database: &Path) -> rusqlite::Result<Connection> {
    sealed::open(database, OpenFlags::default(), Duration::from_secs(5))
}

const LOG: &str = "PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0";
const SAVED: &str =
    "CREATE TABLE saved(n INTEGER PRIMARY KEY, what TEXT); CREATE INDEX by_what ON saved(what)";

/// Whose saves end where the next one begins, as those of earlier builds.
fn create(database: &Path) -> Connection {
    let open = try_open(database).unwrap();
    let how = format!("{LOG}; PRAGMA synchronous=NORMAL; {SAVED}");
    open.execute_batch(&how).unwrap();
    open
}

/// One whose saves end twice, each in a block that the next doesn't begin in, as those of builds from before cl-1623, or as `create` has it.
fn create_as(database: &Path, twice: bool) -> Connection {
    let open = create(database);
    if twice {
        flushed(&open, database);
        sealed::as_before(&open);
    }
    open
}

/// One whose saves end three times.
fn create_ours(database: &Path) -> Connection {
    let open = try_open(database).unwrap();
    open.execute_batch(LOG).unwrap();
    flushed(&open, database);
    open.execute_batch(SAVED).unwrap();
    open
}

fn flushed(open: &Connection, database: &Path) {
    sealed::flushed_by(open, &Durable::for_path(database.to_owned(), true)).unwrap();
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
    for (twice, copied) in [false, true]
        .into_iter()
        .flat_map(|twice| [0, 12, 20].map(|copied| (twice, copied)))
    {
        let from = dir.path().join(format!("{copied}-{twice}.db"));
        let writer = create_as(&from, twice);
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
            // The last save's end is behind the block, which its copy says nothing of.
            let later = length == BLOCK && last - PAGE * (1 + u64::from(twice)) >= end;
            // Only the last save is torn, and each of its pages says whether the save ends with it.
            let own = ends[19] <= begin
                && !(ends[19]..last)
                    .step_by(PAGE as usize)
                    .any(|page| page < end && begin < page + 24);
            let database = match try_open(&to) {
                Ok(database) => database,
                Err(why) => {
                    let damaged = "more than the last save may be damaged";
                    if later && !own && why.to_string().contains(damaged) {
                        was.stays(&to, damaged);
                        continue;
                    }
                    // Of a save whose last page is torn the second time, nothing is lost. So the next one may be the last.
                    assert_eq!(copied, 20, "block {block}: {why}");
                    was.stays(&to, "the database");
                    continue;
                }
            };
            opened += 1;
            let there = found(&database).unwrap();
            // Of a save before it that ends twice the copy may have all that is torn. Then not even the last is lost.
            let right = !later || there == 19 || twice && there == 20;
            assert!(right, "block {block} of {last} bytes: {there} saves");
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
    let writer = create_as(&from, true);
    for n in 1..=40 {
        save(&writer, n);
        Was::of(&from).put(&to);
        tear(&to, end(&writer) / BLOCK);
        assert_eq!(count(&to), n);
    }
}

/// Only the flush that ends a save is left to `flushed_by`. Without the one before a checkpoint, a power loss could leave a part of a save
/// in the database whose log never reached the disk.
#[test]
fn only_the_flush_of_a_save_is_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let writer = create_as(&dir.path().join("a.db"), true);
    let flushes = |what: &dyn Fn()| {
        sealed::FLUSHES.take();
        what();
        sealed::FLUSHES.take()
    };
    assert_eq!(flushes(&|| save(&writer, 1)), [0, 1]);
    let copies = || copy_all(&writer, "PASSIVE").unwrap();
    assert_eq!(flushes(&copies), [1, 0]);
    // The log begins anew, and its header is on the disk before a page is.
    assert_eq!(flushes(&|| save(&writer, 2)), [1, 1]);
    // Nor as the last closes it, which copies the log and then empties it.
    let writer = std::cell::Cell::new(Some(writer));
    assert_eq!(flushes(&|| drop(writer.take())), [1, 0]);
}

/// Whichever blocks of a save reached the disk as the power went, and whichever of them are torn: no save before it is lost, and the
/// project opens if it did with the log of an earlier build in the same state.
#[test]
fn a_save_that_ends_twice_keeps_no_project_shut() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let to = dir.path().join("to.db");
    let mut shut = vec![];
    let saves = [(0, 1), (0, 2), (2, 1), (2, 2), (2, 3)];
    for (before, pages, anew) in saves
        .into_iter()
        .flat_map(|(before, pages)| [false, true].map(|anew| (before, pages, anew)))
    {
        // The log without the save, with it, and the blocks that it wrote.
        let [once, twice] = [false, true].map(|twice| {
            let name = format!("{before}-{pages}-{anew}-{twice}.db");
            let from = dir.path().join(name);
            let writer = create_as(&from, twice);
            for table in 0..pages {
                let new = format!("CREATE TABLE t{table}(n INTEGER PRIMARY KEY)");
                writer.execute_batch(&new).unwrap();
            }
            let save = |n: i64| {
                let add = |table| format!("INSERT INTO t{table} VALUES ({n});");
                let all: String = (0..pages).map(add).collect();
                writer
                    .execute_batch(&format!("BEGIN; {all} COMMIT"))
                    .unwrap();
            };
            // A log that begins anew has older pages behind the new ones.
            if anew {
                (-9..=0).for_each(save);
            }
            copy_all(&writer, if anew { "RESTART" } else { "TRUNCATE" }).unwrap();
            (1..=before).for_each(save);
            let begin = if before == 0 { 32 } else { end(&writer) };
            let was = Was::of(&from).log;
            save(before + 1);
            let blocks = begin / BLOCK..(end(&writer) - 1) / BLOCK + 1;
            (was, Was::of(&from), blocks)
        });
        let written = (once.2.end - once.2.start) as u32;
        assert_eq!(twice.2.end - twice.2.start, u64::from(written) + 1);
        // Of each block, whether it is whole, torn or still as it was. How many saves are there then, and how many it says are missing.
        let opens = |(was, now, blocks): &(Vec<u8>, Was, Range<u64>), state: u32| {
            let is = |block: u64| match blocks.contains(&block) {
                true => state / 3_u32.pow((block - blocks.start) as u32) % 3,
                false => 0,
            };
            let mut left = Was {
                database: now.database.clone(),
                log: now.log.clone(),
            };
            for at in (blocks.start * BLOCK) as usize..left.log.len() {
                if is(at as u64 / BLOCK) == 2 {
                    left.log[at] = was.get(at).copied().unwrap_or(0);
                }
            }
            left.put(&to);
            let torn = blocks.clone().filter(|block| is(*block) == 1);
            tear(&to, torn.clone().next().ok_or("nothing is torn")?);
            for (_, all) in TORN.lock().unwrap().values_mut() {
                all.extend(torn.clone().map(|block| (block, ALWAYS)));
            }
            let database = try_open(&to).map_err(|why| why.to_string())?;
            assert_eq!(found(&database).unwrap(), 0);
            let there = (0..pages).map(|table| {
                let ask = format!("SELECT COUNT(*) FROM t{table} WHERE n > 0");
                let there = database.query_row(&ask, [], |row| row.get::<_, i64>(0));
                there.unwrap()
            });
            let there: Vec<_> = there.collect();
            assert!(there.iter().all(|other| *other == there[0]), "{there:?}");
            let said = kept(&to).first().map_or(0, |kept| kept.saves.unwrap());
            Ok::<_, String>((there[0], said))
        };
        let mut opened = 0;
        for state in 0..3_u32.pow(written) {
            // The new header is on the disk before a page is written.
            if anew && before == 0 && state % 3 == 2 {
                continue;
            }
            let Ok((_, said)) = opens(&once, state) else {
                continue;
            };
            // With no save before it the log doesn't show whether saves end twice, so it now opens in some states in which it didn't.
            if before == 0 && said > 1 {
                continue;
            }
            opened += 1;
            for more in 0..3 {
                let now = opens(&twice, state + more * 3_u32.pow(written));
                let what =
                    format!("{pages} pages after {before} saves, anew: {anew}, {state} and {more}");
                let (now, says) = match now {
                    Ok(now) => now,
                    Err(why) => {
                        shut.push(format!("{what}: {why}"));
                        continue;
                    }
                };
                assert!(now >= before, "{what}: {now} saves");
                let all = (0..written).all(|block| state / 3_u32.pow(block) % 3 < 2) && more < 2;
                let missing = (before + 1 - now) as u32;
                let right = !all || before == 0 || (missing..=2).contains(&says);
                assert!(right, "{what}: {says}");
            }
        }
        assert!(opened > 0);
    }
    assert!(shut.is_empty(), "{shut:#?}");
}

/// A flush fails and the next one succeeds: Linux counts what it couldn't write as written. So saves in the middle never reached the disk,
/// though a checkpoint copied them, and later ones did reach it. A log that ended before the gap would lay its older pages over newer ones.
#[test]
fn a_gap_with_a_save_behind_it_keeps_a_project_shut() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let to = dir.path().join("to.db");
    for (twice, copied) in [false, true]
        .into_iter()
        .flat_map(|twice| (2..=9).map(move |copied| (twice, copied)))
    {
        let from = dir.path().join(format!("{twice}-{copied}.db"));
        let writer = create_as(&from, twice);
        // Its read keeps the log from beginning anew.
        let reader = Connection::open(&from).unwrap();
        let mut ends = vec![end(&writer)];
        for n in 1..=10 {
            save(&writer, n);
            ends.push(end(&writer));
            if n == copied {
                let reads = "BEGIN; SELECT COUNT(*) FROM saved";
                reader.execute_batch(reads).unwrap();
                copy_all(&writer, "PASSIVE").unwrap();
            }
        }
        let now = Was::of(&from);
        // Which saves are lost, up to the last one copied. The first of their blocks is torn, and the last one too or not.
        for (lost, last, both) in (2..=copied)
            .flat_map(|lost| (copied + 1..=10).map(move |last| (lost, last)))
            .flat_map(|(lost, last)| [false, true].map(|both| (lost, last, both)))
        {
            let [first, end] = [lost - 1, copied].map(|save| ends[save as usize] / BLOCK);
            let mut was = Was {
                database: now.database.clone(),
                log: now.log[..ends[last as usize] as usize].to_vec(),
            };
            was.log[((first + 1) * BLOCK) as usize..(end * BLOCK) as usize].fill(0);
            was.put(&to);
            tear(&to, first);
            if both {
                for (_, all) in TORN.lock().unwrap().values_mut() {
                    all.insert(end, ALWAYS);
                }
            }
            let opened = try_open(&to).map(|database| found(&database));
            let what = format!("twice: {twice}, {lost} to {copied} of {last} are lost, {both}");
            let why = opened.expect_err(&what).to_string();
            assert!(why.ends_with("Nothing was changed"), "{what}: {why}");
            was.is(&to);
        }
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
/// left it. In a log of today's these are behind what was flushed, and it does open.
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
    let (mut opened, mut refused) = ([0; 3], [0; 3]);
    for story in 0..450 {
        let (kind, ours) = (story / 150, story >= 300);
        let from = dir.path().join(format!("{story}.db"));
        let writer = create(&from);
        for table in 0..5 {
            let new = format!("CREATE TABLE t{table}(k INTEGER PRIMARY KEY, save INTEGER)");
            writer.execute_batch(&new).unwrap();
        }
        copy_all(&writer, "TRUNCATE").unwrap();
        match kind {
            0 => writer.execute_batch("PRAGMA synchronous=OFF").unwrap(),
            _ => flushed(&writer, &from),
        }
        if kind == 1 {
            sealed::as_before(&writer);
        }
        // Mostly the whole log is in the database.
        let copied = match ours {
            true => 19 - below(12),
            false => 20 - below(3) * below(4),
        };
        let (mut states, mut sure) = (vec![state(&writer)], 0);
        let reader = Connection::open(&from).unwrap();
        for save in 1..=20 {
            let add = format!("INSERT OR REPLACE INTO t{} VALUES (?1, ?2)", below(5));
            writer.execute(&add, (below(40) as i64, save)).unwrap();
            states.push(state(&writer));
            if save as u64 == copied {
                if ours {
                    // Its read keeps the log from beginning anew.
                    let reads = "BEGIN; SELECT COUNT(*) FROM t0";
                    reader.execute_batch(reads).unwrap();
                    sure = end(&writer) / BLOCK;
                }
                copy_all(&writer, "PASSIVE").unwrap();
            }
        }
        let (was, blocks) = (Was::of(&from), (end(&writer) - 1) / BLOCK + 1 - sure);
        let many = 1 + below(blocks.min(12));
        let first = sure + [blocks - many, below(blocks - many + 1)][below(2) as usize];
        // All in a row, or only some of them.
        let some = below(2) == 0;
        let blocks: Vec<_> = (first..first + many)
            .filter(|_| !some || below(2) == 0)
            .collect();
        was.put(&to);
        tear_all(&to, &[&[first], &blocks[..]].concat());
        let Ok(database) = try_open(&to) else {
            was.is(&to);
            assert!(kept(&to).is_empty());
            refused[kind] += 1;
            continue;
        };
        opened[kind] += 1;
        let now = state(&database);
        let there = states.iter().rposition(|state| *state == now);
        let there = there.unwrap_or_else(|| panic!("{many} blocks: no save left it so"));
        let said = kept(&to)[0].saves;
        assert!(said.is_none_or(|said| 20 - there <= said as usize));
        assert!(!ours || there >= copied as usize);
    }
    let right = !opened.contains(&0) && !refused[..2].contains(&0) && refused[2] == 0;
    assert!(right, "{opened:?}, {refused:?}");
}

/// A page whose header is torn, and behind it the save's last one: that is no copy of it. Whichever two blocks can't be read any more, and
/// if only the first of them, where a save ends with a block and so only once: the project opens as a save left it, or stays shut.
#[test]
fn a_page_behind_a_torn_one_passes_for_no_copy_of_it() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let to = dir.path().join("to.db");
    let (mut opened, mut whole) = (0, 0);
    // The 340th page of a log ends with a block.
    for before in [1, 2, 3, 4, 169] {
        let from = dir.path().join(format!("{before}.db"));
        let writer = create_as(&from, true);
        let tables =
            "CREATE TABLE one(n INTEGER PRIMARY KEY); CREATE TABLE two(n INTEGER PRIMARY KEY)";
        writer.execute_batch(tables).unwrap();
        copy_all(&writer, "TRUNCATE").unwrap();
        for n in 1..=before {
            writer.execute("INSERT INTO one VALUES (?1)", [n]).unwrap();
        }
        let begin = end(&writer);
        assert_eq!(begin, 32 + 2 * PAGE * before as u64);
        let both = "BEGIN; INSERT INTO one VALUES (1000); INSERT INTO two VALUES (1000); COMMIT";
        writer.execute_batch(both).unwrap();
        // All of it is in the database.
        copy_all(&writer, "PASSIVE").unwrap();
        let end = end(&writer);
        assert_eq!(end.is_multiple_of(BLOCK), before == 169);
        let was = Was::of(&from);
        let first = if before == 169 { begin / BLOCK - 1 } else { 0 };
        let blocks = first..(end - 1) / BLOCK + 1;
        for (one, other) in blocks
            .clone()
            .flat_map(|one| (one..blocks.end).map(move |other| (one, other)))
        {
            was.put(&to);
            tear(&to, one);
            for (_, torn) in TORN.lock().unwrap().values_mut() {
                torn.insert(other, ALWAYS);
            }
            let Ok(database) = try_open(&to) else {
                was.is(&to);
                continue;
            };
            assert_eq!(found(&database).unwrap(), 0);
            let ask = "SELECT (SELECT COUNT(*) FROM one), (SELECT COUNT(*) FROM two)";
            let there: (i64, i64) = database
                .query_row(ask, [], |row| Ok((row.get(0)?, row.get(1)?)))
                .unwrap();
            let what = format!("blocks {one} and {other} after {before} saves: {there:?}");
            assert!(
                there == (before + 1, 1) || there.1 == 0 && there.0 <= before,
                "{what}"
            );
            (opened, whole) = (opened + 1, whole + i32::from(there.1 == 1));
        }
    }
    assert!(whole > 0 && opened >= whole, "{whole} of {opened}");
}

/// A save's last page is torn where its header is, and its copy behind it isn't: nothing of the save is lost.
#[test]
fn a_last_page_is_found_again_in_its_copy() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_as(&from, true);
    let mut found_again = 0;
    for n in 1..=20 {
        save(&writer, n);
        let copy = end(&writer) - PAGE;
        let block = (copy - PAGE) / BLOCK;
        // Of a last page's copy whose header is torn too nothing is left to go by.
        if (block + 1) * BLOCK > copy {
            continue;
        }
        let was = Was::of(&from);
        was.put(&to);
        tear(&to, block);
        // The page before it may lose its end in that block.
        if let Ok(database) = try_open(&to) {
            found_again += i64::from(found(&database).unwrap() == n);
        }
    }
    assert!(found_again > 0);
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

/// The power goes while a checkpoint writes a block of the database, which the log has. SQLite asks for the first one before it looks there.
#[test]
fn a_block_of_the_database_is_torn_as_the_log_is_copied() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_ours(&from);
    (1..=10).for_each(|n| save(&writer, n));
    copy_all(&writer, "PASSIVE").unwrap();
    (11..=20).for_each(|n| save(&writer, n));
    let was = Was::of(&from);
    let last = (end(&writer) - 1) / BLOCK;
    copy_all(&writer, "TRUNCATE").unwrap();
    let copied = fs::read(&from).unwrap();
    let blocks = was.database.chunks(BLOCK as usize);
    let written: Vec<_> = (0..)
        .zip(blocks.zip(copied.chunks(BLOCK as usize)))
        .filter_map(|(block, (old, new))| (old != new).then_some(block))
        .collect();
    assert!(written[0] == 0 && written.len() > 1);
    for block in written {
        // A plain disk gives back a half of the new one.
        let new = (block * BLOCK) as usize..(block * BLOCK + BLOCK / 2) as usize;
        was.put(&to);
        let mut half = was.database.clone();
        half[new.clone()].copy_from_slice(&copied[new]);
        fs::write(&to, half).unwrap();
        assert_eq!(count(&to), 20, "a half of block {block}");

        was.put(&to);
        tear_too(&to, block);
        let database = try_open(&to).unwrap();
        assert_eq!(found(&database).unwrap(), 20, "block {block}");
        save(&database, 21);
        drop(database);
        assert_eq!(count(&to), 21);
        assert!(kept(&to).is_empty());

        // A save was on its way meanwhile, so the end of the log is torn as well.
        was.put(&to);
        tear(&to, last);
        tear_too(&to, block);
        assert!((19..=20).contains(&count(&to)));
        let kept = kept(&to).pop().unwrap();
        let (mut there, torn) = (was.database.clone(), (block * BLOCK) as usize);
        there[torn..torn + BLOCK as usize].fill(0);
        assert!(fs::read(&kept.database).unwrap() == there);
    }

    // Nothing else has it.
    let small = "UPDATE saved SET what = upper(what) WHERE n = 1";
    writer.execute(small, []).unwrap();
    let was = Was::of(&from);
    was.put(&to);
    tear_too(&to, 0);
    let said = try_open(&to).unwrap_err().to_string();
    assert!(said.contains("its log doesn't have that part"), "{said}");
}

/// How often each save ends in a log that can be read.
fn how_often(log: Vec<u8>) -> Vec<usize> {
    let log = Log {
        bytes: log,
        torn: vec![],
    };
    let ends = log.ends().unwrap().0;
    let frames: Vec<_> = log.bytes[32..ends].chunks_exact(PAGE as usize).collect();
    let mut often = vec![0];
    for (at, page) in frames.iter().enumerate() {
        let same = |other: &[u8]| other[..8] == page[..8] && other[24..] == page[24..];
        match page[4..8] != [0; 4] {
            true if at > 0 && same(frames[at - 1]) => *often.last_mut().unwrap() += 1,
            true => often.push(1),
            false => {}
        }
    }
    often[1..].to_vec()
}

/// However long a log and its saves are, and also if SQLite wrote a part of one before its end and changed it again. SQLite's own files, by
/// which earlier builds read it, find the same.
#[test]
fn each_save_ends_three_times() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_ours(&from);
    writer.execute_batch("PRAGMA cache_size=8").unwrap();
    let begin = end(&writer);
    for n in 1..=700 {
        save(&writer, n);
        if n % 50 == 0 {
            let many = "BEGIN; UPDATE saved SET what = what || n; UPDATE saved SET what = n || what WHERE n < 9; COMMIT";
            writer.execute_batch(many).unwrap();
        }
    }
    let was = Was::of(&from);
    assert!(end(&writer) > begin + (64 << 20), "{}", end(&writer));
    let often = how_often(was.log.clone());
    assert!(often.len() > 700 && often.iter().all(|often| *often == 3));

    was.put(&to);
    let other = Connection::open(&to).unwrap();
    assert_eq!(found(&other).unwrap(), 700);
}

/// Several saves were on their way to the disk as the power went, so later ones can be there without the first. Whatever is there of them,
/// the project opens with all that were on the disk before: in the middle of a log, in one that begins anew, and also if a checkpoint had
/// copied some of them. One stays shut only if its log had just begun anew and nothing in it shows who wrote it.
#[test]
fn saves_that_went_to_the_disk_together_are_lost_together() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let to = dir.path().join("to.db");
    let mut dice = 1_u64;
    let mut roll = |sides: u64| {
        dice = dice
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (dice >> 33) % sides
    };
    let (mut gaps, mut shut) = (0, 0);
    for (copied, anew) in [(0, false), (3, false), (6, false), (6, true)] {
        let from = dir.path().join(format!("{copied}-{anew}.db"));
        let writer = create_ours(&from);
        let reader = Connection::open(&from).unwrap();
        for n in 1..=6 {
            save(&writer, n);
            if n == copied && !anew {
                // Its read keeps the log from beginning anew.
                let reads = "BEGIN; SELECT COUNT(*) FROM saved";
                reader.execute_batch(reads).unwrap();
                copy_all(&writer, "PASSIVE").unwrap();
            }
        }
        // The next save writes the block that this one ends in once more.
        let mut sure = end(&writer) / BLOCK;
        if anew {
            copy_all(&writer, "RESTART").unwrap();
            sure = 0;
        }
        let mut old = Was::of(&from).log;
        (7..=12).for_each(|n| save(&writer, n));
        let was = Was::of(&from);
        // The new header is on the disk before a page is written.
        old.resize(was.log.len(), 0);
        old[..32].copy_from_slice(&was.log[..32]);
        let blocks = sure..end(&writer).div_ceil(BLOCK);
        for _ in 0..400 {
            let mut left = Was {
                database: was.database.clone(),
                log: was.log.clone(),
            };
            let (most, mut torn, mut last) = (1 + roll(4), vec![], true);
            for block in blocks.clone() {
                let side = roll(5);
                if side < most / 2 {
                    let at = (block * BLOCK) as usize..((block + 1) * BLOCK) as usize;
                    left.log[at.clone()].copy_from_slice(&old[at]);
                } else if side < most {
                    torn.push(block);
                }
                last = side >= most / 2;
            }
            if torn.is_empty() {
                continue;
            }
            left.put(&to);
            tear_all(&to, &torn);
            let log = beside(&to, "-wal");
            let ours = Log::read(&log).unwrap().unwrap().is_ours(PAGE as usize);
            let database = match try_open(&to) {
                Ok(database) => database,
                Err(why) => {
                    assert!(anew && !ours, "{copied} {anew} {torn:?}: {why}");
                    left.is(&to);
                    shut += 1;
                    continue;
                }
            };
            let there = found(&database).unwrap();
            assert!((6..=12).contains(&there), "{there} saves with {torn:?}");
            if let Some(kept) = kept(&to).first() {
                // Nothing shows a save of which nothing is there.
                let right = |said| 12 - there <= i64::from(said) || !ours || !last;
                assert!(kept.saves.is_none_or(right));
                gaps += u32::from(kept.saves != Some(1));
            }
            // What was put right is still known for one of ours.
            save(&database, 100);
            let often = how_often(fs::read(&log).unwrap());
            assert!(!ours || often.iter().all(|often| *often == 3));
        }
    }
    println!("{gaps} gaps, {shut} shut");
    assert!(gaps > 300);
}

/// If an earlier build wrote a single save of a log, a gap in it may be in front of saves that were reported (cl-1631): an encrypted project
/// stays shut then. A gap that can be read ends the log for SQLite, so it opens as far as that, and the person is told.
#[test]
fn a_log_that_an_earlier_build_wrote_to_is_not_ours() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let to = dir.path().join("to.db");
    for (name, theirs) in [
        ("none", vec![]),
        ("begun", (1..=6).collect()),
        ("one", vec![3]),
        ("went on", (8..=12).collect()),
        ("behind", vec![10]),
    ] {
        let from = dir.path().join(format!("{name}.db"));
        let writer = create_ours(&from);
        let earlier = try_open(&from).unwrap();
        flushed(&earlier, &from);
        sealed::as_before(&earlier);
        let mut ends = vec![];
        for n in 1..=12 {
            save(
                if theirs.contains(&n) {
                    &earlier
                } else {
                    &writer
                },
                n,
            );
            ends.push(end(&writer));
        }
        let (was, ours) = (Was::of(&from), theirs.is_empty());
        let lost = ends[6].div_ceil(BLOCK)..ends[7] / BLOCK;
        was.put(&to);
        tear_all(&to, &lost.clone().collect::<Vec<_>>());
        match ours {
            true => {
                assert_eq!(count(&to), 7);
                assert!(kept(&to)[0].saves.is_none_or(|said| said >= 5));
            }
            false => was.stays(&to, "-wal"),
        }

        let mut left = Was {
            database: was.database.clone(),
            log: was.log.clone(),
        };
        left.log[(lost.start * BLOCK) as usize..(lost.end * BLOCK) as usize].fill(0);
        left.put(&to);
        assert_eq!(count(&to), 7, "{name}");
        match ours {
            true => assert!(kept(&to).is_empty()),
            false => {
                let kept = kept(&to).pop().unwrap();
                assert!(kept.saves >= Some(5) && fs::read(&kept.log).unwrap() == left.log);
                assert!(fs::read(&kept.database).unwrap() == left.database);
            }
        }
    }
}

/// Of a page that lost its end, the rest can be as the database has it. That is no part of the lost save.
#[test]
fn what_a_lost_page_has_in_common_with_the_database_is_no_sign_of_it() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_ours(&from);
    let other = "CREATE TABLE other(n INTEGER PRIMARY KEY)";
    writer.execute_batch(other).unwrap();
    save(&writer, 1);
    copy_all(&writer, "RESTART").unwrap();
    writer.execute("INSERT INTO other VALUES (1)", []).unwrap();
    let begin = end(&writer);
    // Its first page changes in its last byte alone.
    let small = "UPDATE saved SET what = substr(what, 1, length(what) - 1) || 'y'";
    writer.execute(small, []).unwrap();
    let mut left = Was::of(&from);
    let block = (begin + PAGE) / BLOCK;
    left.log[((block + 1) * BLOCK) as usize..].fill(0);
    left.put(&to);
    tear(&to, block);
    let database = try_open(&to).unwrap();
    assert_eq!(found(&database).unwrap(), 1);
    let ask = "SELECT COUNT(*) FROM saved WHERE what LIKE '%y'";
    let changed: i64 = database.query_row(ask, [], |row| row.get(0)).unwrap();
    assert_eq!((changed, kept(&to)[0].saves), (0, Some(1)));
}

/// A save also writes pages in which nothing changed. That the database has those of a lost one is no sign of it.
#[test]
fn a_page_that_a_lost_save_left_as_it_was_is_no_sign_of_it() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_ours(&from);
    let new = "CREATE TABLE more(n INTEGER PRIMARY KEY, what TEXT)";
    writer.execute_batch(new).unwrap();
    let more = "INSERT INTO more VALUES (?1, printf('%.5000c', 'x'))";
    writer.execute(more, [1]).unwrap();
    writer.execute(more, [2]).unwrap();
    // The second one's last page is free then, and stays as it is until the next takes it.
    writer.execute("DELETE FROM more", []).unwrap();
    copy_all(&writer, "RESTART").unwrap();
    writer.execute(more, [2]).unwrap();
    let was = Was::of(&from);
    let same = (32..end(&writer) as usize)
        .step_by(PAGE as usize)
        .filter(|at| {
            let page = u32::from_be_bytes(was.log[*at..at + 4].try_into().unwrap()) as usize;
            let there = (page - 1) * BLOCK as usize..page * BLOCK as usize;
            was.log[at + 24..at + PAGE as usize] == was.database[there]
        });
    assert!(same.count() > 0);
    was.put(&to);
    tear(&to, 1);
    let database = try_open(&to).unwrap();
    assert_eq!(found(&database).unwrap(), 0);
    let ask = "SELECT COUNT(*) FROM more";
    let there: i64 = database.query_row(ask, [], |row| row.get(0)).unwrap();
    assert_eq!((there, kept(&to)[0].saves), (0, Some(1)));
}

/// A save that takes something back leaves a page as the database has it, though nothing of it was copied. A lower page shows that no
/// checkpoint came so far.
#[test]
fn a_page_that_a_lost_save_took_back_is_no_sign_of_it() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_ours(&from);
    let flags = "CREATE TABLE flag(n INTEGER PRIMARY KEY, up INT); INSERT INTO flag VALUES (1, 0)";
    writer.execute_batch(flags).unwrap();
    (1..=3).for_each(|n| save(&writer, n));
    copy_all(&writer, "RESTART").unwrap();
    writer.execute("UPDATE flag SET up = 1", []).unwrap();
    save(&writer, 4);
    let sure = end(&writer);
    let back = "BEGIN; UPDATE flag SET up = 0; INSERT INTO saved VALUES (5, printf('%.12000c', 'y')); COMMIT";
    writer.execute_batch(back).unwrap();
    let was = Was::of(&from);
    for block in sure.div_ceil(BLOCK)..end(&writer).div_ceil(BLOCK) {
        was.put(&to);
        tear(&to, block);
        let database = try_open(&to).unwrap();
        let ask = "SELECT up FROM flag";
        let up: i64 = database.query_row(ask, [], |row| row.get(0)).unwrap();
        let there = (found(&database).unwrap(), up);
        let said = kept(&to).pop().map(|kept| kept.saves);
        // It is there once more in its last page's copies, or lost as a whole.
        assert!(
            there == (5, 0) || (there, &said) == ((4, 1), &Some(Some(1))),
            "block {block}: {there:?}, {said:?}"
        );
    }

    // The first save of a log that began anew, without its header: the lowest page that can be checked is as it was.
    let from = dir.path().join("began.db");
    let writer = create_ours(&from);
    for table in ["a", "b", "c", "d"] {
        let create = format!(
            "CREATE TABLE {table}(n INTEGER PRIMARY KEY, up INT); INSERT INTO {table} VALUES (1, 0)"
        );
        writer.execute_batch(&create).unwrap();
    }
    copy_all(&writer, "RESTART").unwrap();
    let back = "BEGIN; UPDATE a SET up = 1; UPDATE b SET up = 1; UPDATE c SET up = 1; UPDATE c SET up = 0; UPDATE d SET up = 1; COMMIT";
    writer.execute_batch(back).unwrap();
    Was::of(&from).put(&to);
    tear(&to, 0);
    let database = try_open(&to).unwrap();
    let ask = "SELECT a.up + b.up + c.up + d.up FROM a, b, c, d";
    let up: i64 = database.query_row(ask, [], |row| row.get(0)).unwrap();
    assert_eq!((up, kept(&to)[0].saves), (0, Some(1)));
}

/// A lost save wrote two pages as they were, and what it changed in the ones before them is lost, as with an edit of a project: nothing in the
/// log shows whether a checkpoint copied it so far. It's left out only if the database's owner finds nothing of it in what is left.
#[test]
fn a_save_that_may_be_there_in_part_is_left_out_if_the_owner_agrees() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_ours(&from);
    let tables = ["a", "b", "c", "d", "e"];
    for table in tables {
        let create = format!("CREATE TABLE {table}(n INTEGER PRIMARY KEY, up INT); INSERT INTO {table} VALUES (1, 0)");
        writer.execute_batch(&create).unwrap();
    }
    copy_all(&writer, "RESTART").unwrap();
    let root = |table: &str| -> u32 { writer.query_row("SELECT rootpage FROM sqlite_schema WHERE name = ?1", [table], |row| row.get(0)).unwrap() };
    let as_they_were = [root("c"), root("d")];
    let edit = tables.map(|table| format!("UPDATE {table} SET up = 1;")).concat();
    writer.execute_batch(&format!("BEGIN; {edit} UPDATE c SET up = 0; UPDATE d SET up = 0; COMMIT")).unwrap();
    let mut was = Was::of(&from);
    let ups = |database: &Connection| -> i64 {
        assert_eq!(found(database).unwrap(), 0);
        database.query_row("SELECT a.up + b.up + c.up + d.up + e.up FROM a, b, c, d, e", [], |row| row.get(0)).unwrap()
    };
    let in_memory = |database: &Connection| database.query_row("PRAGMA temp_store", [], |row| row.get::<_, i64>(0)).unwrap() == 2;
    let open_if = |agrees: bool| {
        sealed::open_if(&to, OpenFlags::default(), Duration::from_secs(5), Some(&|left, pages| {
            assert!(in_memory(left));
            assert_eq!((ups(left), pages), (0, &as_they_were[..]));
            agrees
        }))
    };
    // Its end is lost too the second time: then nothing in the log says which build wrote it.
    for ends in [true, false] {
        if !ends {
            was.log[32 + 4 * PAGE as usize..].fill(0);
        }
        was.put(&to);
        tear(&to, 1);
        was.stays(&to, HAS);
        assert!(open_if(false).unwrap_err().to_string().contains(HAS));
        was.is(&to);
        let database = open_if(true).unwrap();
        assert!(in_memory(&database) && in_memory(&writer));
        assert_eq!((ups(&database), was.is_kept(&to, 1).saves), (0, Some(1)), "{ends}");
    }
}

/// A checkpoint copied two saves, and a third came behind it, which changed a lower page. That the database doesn't have that one says nothing of
/// how far the checkpoint came: with any block of the two gone bad, no mix opens.
#[test]
fn a_page_changed_behind_a_copy_is_no_sign_that_nothing_was_copied() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_ours(&from);
    for table in ["a", "b", "c", "d"] {
        let create = format!(
            "CREATE TABLE {table}(n INTEGER PRIMARY KEY, up INT); INSERT INTO {table} VALUES (1, 0)"
        );
        writer.execute_batch(&create).unwrap();
    }
    copy_all(&writer, "RESTART").unwrap();
    let state = |database: &Connection| -> [i64; 4] {
        let ask = "SELECT a.up, b.up, c.up, d.up FROM a, b, c, d";
        let row = |row: &rusqlite::Row| Ok([row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?]);
        database.query_row(ask, [], row).unwrap()
    };
    let reader = Connection::open(&from).unwrap();
    let mut states = vec![state(&writer)];
    for (n, save) in [
        "UPDATE d SET up = 1",
        "UPDATE b SET up = 1; UPDATE c SET up = 1; UPDATE d SET up = 2",
        "UPDATE a SET up = 1",
    ]
    .into_iter()
    .enumerate()
    {
        writer
            .execute_batch(&format!("BEGIN; {save}; COMMIT"))
            .unwrap();
        states.push(state(&writer));
        if n == 1 {
            // Its read keeps the log from beginning anew.
            reader
                .execute_batch("BEGIN; SELECT COUNT(*) FROM a")
                .unwrap();
            copy_all(&writer, "PASSIVE").unwrap();
        }
    }
    let was = Was::of(&from);
    let (mut opened, mut shut) = (0, 0);
    for block in 0..end(&writer).div_ceil(BLOCK) {
        was.put(&to);
        tear(&to, block);
        match try_open(&to) {
            Ok(database) => {
                let now = state(&database);
                assert!(states.contains(&now), "block {block}: {now:?}");
                opened += 1;
            }
            Err(_) => shut += 1,
        }
    }
    assert!(
        opened > 0 && shut > 0,
        "{opened} opened, {shut} stayed shut"
    );
}

/// How many saves may be missing is said only if it can be told: a large save is one, and the older pages of a log that the database has all
/// of are none.
#[test]
fn only_what_may_be_missing_is_counted() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_ours(&from);
    (1..=60).for_each(|n| save(&writer, n));
    copy_all(&writer, "RESTART").unwrap();
    let was = Was::of(&from);
    // As the next save writes the log's first block.
    was.put(&to);
    tear(&to, 0);
    assert_eq!((count(&to), kept(&to)[0].saves), (60, Some(1)));

    let from = dir.path().join("large.db");
    let writer = create_ours(&from);
    (1..=3).for_each(|n| save(&writer, n));
    let sure = end(&writer);
    let large = "INSERT INTO saved VALUES (4, printf('%.400000c', 'y'))";
    writer.execute(large, []).unwrap();
    let was = Was::of(&from);
    let blocks = sure.div_ceil(BLOCK)..end(&writer) / BLOCK;
    was.put(&to);
    tear(&to, (blocks.start + blocks.end) / 2);
    assert_eq!((count(&to), kept(&to)[0].saves), (3, Some(1)));
    // Of all that is behind it nothing can be read, so nothing shows how many saves it was.
    was.put(&to);
    tear_all(&to, &blocks.collect::<Vec<_>>());
    assert_eq!((count(&to), kept(&to)[0].saves), (3, None));
}

/// A block that went bad after it was flushed, and a checkpoint of all that went as far as some page of the database, or to the end: none
/// opens as a mix.
#[test]
fn a_flushed_block_that_goes_bad_makes_no_mix() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
    let writer = create_ours(&from);
    copy_all(&writer, "RESTART").unwrap();
    (1..=6).for_each(|n| save(&writer, n));
    let was = Was::of(&from);
    let end = end(&writer);
    let newest: BTreeMap<_, _> = (32..end as usize)
        .step_by(PAGE as usize)
        .map(|at| {
            (
                u32::from_be_bytes(was.log[at..at + 4].try_into().unwrap()),
                at + 24,
            )
        })
        .collect();
    let (mut database, mut shut, mut opened) = (was.database.clone(), 0, 0);
    for (page, at) in newest {
        let there = (page as usize - 1) * BLOCK as usize;
        let all = database.len().max(there + BLOCK as usize);
        database.resize(all, 0);
        database[there..there + BLOCK as usize].copy_from_slice(&was.log[at..at + BLOCK as usize]);
        let left = Was {
            database: database.clone(),
            log: was.log.clone(),
        };
        for block in 1..end.div_ceil(BLOCK) {
            left.put(&to);
            tear(&to, block);
            match try_open(&to) {
                Ok(database) => {
                    found(&database).unwrap();
                    opened += 1;
                }
                Err(_) => {
                    left.is(&to);
                    shut += 1;
                }
            }
        }
    }
    println!("{opened} opened, {shut} stayed shut");
    assert!(opened > 0 && shut > 0);
}

/// SQLite reads nothing of a log whose first save has a gap. What an earlier build reported may be behind it.
#[test]
fn a_log_of_an_earlier_build_without_its_first_save_is_kept() {
    let _one = encrypted();
    let dir = tempfile::tempdir().unwrap();
    let to = dir.path().join("to.db");
    for ours in [true, false] {
        let from = dir.path().join(format!("{ours}.db"));
        let writer = match ours {
            true => create_ours(&from),
            false => create_as(&from, true),
        };
        (1..=3).for_each(|n| save(&writer, n));
        copy_all(&writer, "RESTART").unwrap();
        (4..=8).for_each(|n| save(&writer, n));
        let mut left = Was::of(&from);
        left.log[BLOCK as usize..2 * BLOCK as usize].fill(0);
        left.put(&to);
        assert_eq!(count(&to), 3);
        match kept(&to).pop() {
            None => assert!(ours),
            Some(kept) => {
                assert!(!ours && kept.saves >= Some(5));
                assert!(fs::read(&kept.log).unwrap() == left.log);
                // Once is enough.
                fs::remove_file(kept.log).unwrap();
                assert_eq!(count(&to), 3);
                assert!(super::kept(&to).is_empty());
            }
        }
    }
}
