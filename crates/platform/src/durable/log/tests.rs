//! What a disk has of a database and its log, beside what Linux has of them in memory: a flush takes there what was written since the one
//! before, and forgets what the disk refuses.
use super::{Index, Log};
use crate::durable::{Durable, FileAt as _, sealed, torn::beside};
use rusqlite::{Connection, ErrorCode, OpenFlags};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io,
    ops::Range,
    os::unix::fs::{MetadataExt as _, PermissionsExt as _},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc},
    thread,
    time::{Duration, Instant},
};

const BLOCK: usize = 4096;

/// A file on it.
struct Stored {
    path: PathBuf,
    has: Vec<u8>,
    /// The blocks that it never got.
    missing: BTreeSet<usize>,
    /// The file at the last flush, and the blocks written since, which may look the same.
    was: Vec<u8>,
    again: BTreeSet<usize>,
    /// Which blocks each of the next flushes loses.
    refuses: Vec<fn(usize, Range<usize>) -> bool>,
}

impl Stored {
    fn new(path: PathBuf) -> Self {
        let was = fs::read(&path).unwrap();
        Self {
            path,
            has: was.clone(),
            missing: BTreeSet::new(),
            was,
            again: BTreeSet::new(),
            refuses: vec![],
        }
    }

    /// Returns whether it lost nothing.
    fn flush(&mut self) -> bool {
        let now = fs::read(&self.path).unwrap();
        let block = |of: &[u8], at: usize| {
            of.get(at * BLOCK..of.len().min((at + 1) * BLOCK))
                .map(<[u8]>::to_vec)
        };
        let dirty: Vec<_> = (0..now.len().div_ceil(BLOCK))
            .filter(|at| self.again.contains(at) || block(&now, *at) != block(&self.was, *at))
            .collect();
        let all = dirty.first().copied().unwrap_or(0)..dirty.last().map_or(0, |last| last + 1);
        let refuses = (!self.refuses.is_empty()).then(|| self.refuses.remove(0));
        self.has.resize(now.len(), 0);
        let mut kept = true;
        for at in dirty {
            if refuses.is_some_and(|refuses| refuses(at, all.clone())) {
                kept = false;
                if at * BLOCK >= self.was.len() {
                    self.missing.insert(at);
                }
                continue;
            }
            let bytes = block(&now, at).unwrap();
            self.has[at * BLOCK..at * BLOCK + bytes.len()].copy_from_slice(&bytes);
            self.missing.remove(&at);
        }
        (self.was, self.again) = (now, BTreeSet::new());
        kept
    }
}

struct Disk {
    log: Stored,
    database: Stored,
    /// What happens as one does, and as the next one is under way.
    then: Option<Box<dyn FnOnce() + Send>>,
    during: Option<Box<dyn FnOnce() + Send>>,
    flushes: usize,
    /// What was written once more, and what the disk had before.
    repairs: Vec<(Range<usize>, Vec<u8>)>,
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

fn disk() -> MutexGuard<'static, Option<Disk>> {
    DISK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn is(disk: &Disk, file: &File) -> bool {
    let log = fs::metadata(&disk.log.path).map(|log| log.ino());
    log.is_ok_and(|log| log == file.metadata().unwrap().ino())
}

fn blocks(at: Range<u64>) -> Range<usize> {
    at.start as usize / BLOCK..(at.end as usize).div_ceil(BLOCK)
}

pub(super) fn touched(log: &Path, at: Range<u64>) {
    if let Some(disk) = disk().as_mut().filter(|disk| disk.log.path == log) {
        disk.log.again.extend(blocks(at));
    }
}

/// A checkpoint wrote this to the database of `log`.
pub(in crate::durable) fn copied(log: &Arc<Log>, at: Range<u64>) {
    if let Some(disk) = disk().as_mut().filter(|disk| disk.log.path == log.path) {
        disk.database.again.extend(blocks(at));
    }
}

/// The database of `log` was flushed: whether the disk has all of it.
pub(in crate::durable) fn kept(log: &Arc<Log>) -> bool {
    let mut disk = disk();
    let disk = disk.as_mut().filter(|disk| disk.log.path == log.path);
    disk.is_none_or(|disk| disk.database.flush())
}

pub(super) fn written(file: &File, at: Range<u64>) -> io::Result<()> {
    if let Some(disk) = disk().as_mut().filter(|disk| is(disk, file)) {
        let blocks = blocks(at);
        disk.repairs.push((blocks.clone(), disk.log.has.clone()));
        disk.log.again.extend(blocks);
    }
    Ok(())
}

pub(super) fn synced(file: &File) -> io::Result<()> {
    let mut held = disk();
    let Some(disk) = held.as_mut().filter(|disk| is(disk, file)) else {
        return Ok(());
    };
    let lost = !disk.log.flush();
    disk.flushes += 1;
    let then = [disk.then.take_if(|_| lost), disk.during.take()];
    drop(held);
    for then in then.into_iter().flatten() {
        then();
    }
    match lost {
        true => Err(io::Error::from_raw_os_error(libc::EIO)),
        false => Ok(()),
    }
}

/// A database that its own `Durable` flushes, on such a disk. One at a time.
struct Project {
    path: PathBuf,
    writer: Connection,
    durable: Durable,
    /// The last save that was reported as saved.
    saved: i64,
    dir: tempfile::TempDir,
    _one: MutexGuard<'static, ()>,
}

fn open(path: &Path) -> Connection {
    let database = sealed::open(path, OpenFlags::default(), Duration::from_secs(5)).unwrap();
    database.execute_batch("PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE IF NOT EXISTS saved(n INTEGER PRIMARY KEY, what TEXT)").unwrap();
    database
}

fn put(database: &Connection, n: i64) -> rusqlite::Result<usize> {
    database.execute(
        "INSERT INTO saved VALUES (?1, ?2)",
        (n, "x".repeat(n as usize * 397 % 9000)),
    )
}

/// Up to which save it has all, and none behind it.
fn all(path: &Path) -> i64 {
    let database = open(path);
    let ask = "SELECT (SELECT integrity_check FROM pragma_integrity_check) = 'ok', COUNT(*), COALESCE(MAX(n), 0) FROM saved";
    let (sound, count, last): (bool, i64, i64) = database
        .query_row(ask, [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .unwrap();
    assert!(sound && count == last, "{count} saves, the last is {last}");
    count
}

fn copy_all(database: &Connection, how: &str) -> rusqlite::Result<i64> {
    database.query_row(&format!("PRAGMA wal_checkpoint({how})"), [], |row| {
        row.get(0)
    })
}

impl Project {
    fn new() -> Self {
        static ONE: Mutex<()> = Mutex::new(());
        let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().canonicalize().unwrap().join("project.db");
        let writer = open(&path);
        let durable = Durable::for_path(path.clone(), true);
        sealed::flushed_by(&writer, &durable).unwrap();
        let mut project = Self {
            path,
            writer,
            durable,
            saved: 0,
            dir,
            _one: one,
        };
        *disk() = Some(Disk {
            log: Stored::new(project.log()),
            database: Stored::new(project.path.clone()),
            then: None,
            during: None,
            flushes: 0,
            repairs: vec![],
        });
        for n in 1..=5 {
            project.save(n).unwrap();
        }
        project.saved = 5;
        project
    }

    fn log(&self) -> PathBuf {
        beside(&self.path, "-wal")
    }

    fn save(&self, n: i64) -> io::Result<()> {
        put(&self.writer, n).map_err(io::Error::other)?;
        self.durable.wait(self.durable.committed())
    }

    fn refuses(&self, flushes: &[fn(usize, Range<usize>) -> bool]) {
        disk().as_mut().unwrap().log.refuses = flushes.to_vec();
    }

    /// How many flushes of the log reached the disk.
    fn flushes(&self) -> usize {
        disk().as_ref().unwrap().flushes
    }

    /// The database as the disk has it, and of its log what `log` says, elsewhere.
    fn with(&self, log: &[u8]) -> PathBuf {
        let to = self.dir.path().join("cut.db");
        let _ = fs::remove_file(beside(&to, "-shm"));
        fs::write(&to, &disk().as_ref().unwrap().database.has).unwrap();
        fs::write(beside(&to, "-wal"), log).unwrap();
        to
    }

    /// The computer goes off now: up to which save is all there?
    fn cut(&self) -> i64 {
        let has = disk().as_ref().unwrap().log.has.clone();
        all(&self.with(&has))
    }

    fn files(&self) -> [Vec<u8>; 2] {
        [&self.path, &self.log()].map(|path| fs::read(path).unwrap())
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        *disk() = None;
    }
}

const ALL: fn(usize, Range<usize>) -> bool = |_, _| true;
const FIRST: fn(usize, Range<usize>) -> bool = |at, all| at == all.start;
const HALF: fn(usize, Range<usize>) -> bool = |at, _| at % 2 == 0;

/// Whichever flushes fail, of the log or the database, and whatever the disk loses then: each save that was reported as saved is there after a power loss, at any
/// time, and with it all before. Also if the power goes while the lost part is written once more, and if saves go on meanwhile.
#[test]
fn a_save_is_on_the_disk_once_it_is_said_to_be() {
    let (mut repaired, mut refused, mut uncopied) = (0, 0, 0);
    for (seed, goes_on) in (1..=60_u64).flat_map(|seed| [(seed, false), (seed, true)]) {
        let mut project = Project::new();
        if goes_on {
            sealed::goes_on(&project.writer).unwrap();
        }
        let beside = open(&project.path);
        let reader = open(&project.path);
        let mut dice = seed;
        let mut roll = |sides: u64| {
            dice = dice
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (dice >> 33) % sides
        };
        let mut next = 6;
        for _ in 0..40 {
            match roll(11) {
                0 => {
                    let lost = [ALL, FIRST, HALF][roll(3) as usize];
                    project.refuses(&vec![lost; roll(3) as usize + 1]);
                }
                1 => uncopied += u32::from(copy_all(&beside, "PASSIVE").is_err()),
                // Whoever reads holds a checkpoint up, which then flushes nothing.
                8 => drop(reader.execute_batch(match reader.is_autocommit() {
                    true => "BEGIN; SELECT COUNT(*) FROM saved",
                    false => "COMMIT",
                })),
                9 => {
                    let lost = [ALL, FIRST, HALF][roll(3) as usize];
                    disk().as_mut().unwrap().database.refuses = vec![lost];
                }
                2 => {
                    // More than its cache holds, so a part of it is written, and taken back.
                    project
                        .writer
                        .execute_batch("PRAGMA cache_size=2; BEGIN")
                        .unwrap();
                    let _ = (next..next + 5).try_for_each(|n| put(&project.writer, n).map(drop));
                    let _ = project.writer.execute_batch("ROLLBACK");
                }
                _ => {
                    match project.save(next) {
                        Ok(()) => project.saved = next,
                        Err(_) => refused += 1,
                    }
                    let last = "SELECT COALESCE(MAX(n), 0) FROM saved";
                    let last: i64 = project
                        .writer
                        .query_row(last, [], |row| row.get(0))
                        .unwrap();
                    // Its header is new, and nothing of the log belongs to it yet.
                    let begins = || {
                        let log = fs::read(project.log()).unwrap();
                        log[16..24] != log[40..48]
                    };
                    assert!(
                        !goes_on || last == next || begins(),
                        "seed {seed}: {next} wasn't taken"
                    );
                    next = last + 1;
                }
            }
            let there = project.cut();
            assert!(
                project.saved <= there && there < next,
                "seed {seed}: {} said to be saved, {there} there",
                project.saved
            );
        }
        repaired += disk().as_ref().unwrap().repairs.len();
        project.refuses(&[]);
        project.save(next).unwrap();
        assert_eq!(project.cut(), next, "seed {seed}");
    }
    assert!(
        repaired > 50 && refused > 20 && uncopied > 20,
        "{repaired} repaired, {refused} refused, {uncopied} not copied"
    );
}

/// A checkpoint that a reader holds up flushes nothing, though what it copied counts as copied. The disk refuses a part of that: whoever
/// flushes next hears of it, once. The log doesn't begin anew before all was copied again.
#[test]
fn what_the_disk_refused_of_the_database_is_copied_again() {
    let project = Project::new();
    let reader = open(&project.path);
    let begin = "BEGIN; SELECT COUNT(*) FROM saved";
    reader.execute_batch(begin).unwrap();
    project.save(6).unwrap();
    copy_all(&project.writer, "PASSIVE").unwrap();
    disk().as_mut().unwrap().database.refuses = vec![ALL];
    reader.execute_batch("COMMIT").unwrap();
    assert!(copy_all(&project.writer, "PASSIVE").is_err());
    copy_all(&project.writer, "PASSIVE").unwrap();
    let head = || fs::read(project.log()).unwrap()[..32].to_vec();
    let was = head();
    project.save(7).unwrap();
    assert_ne!(head(), was, "the log began anew");
    assert_eq!(project.cut(), 7);
}

/// The power goes at each block of a repair: those before it are written, it is torn, and those behind it are as they were.
#[test]
fn a_power_loss_in_a_repair_takes_no_save_along() {
    for lost in [ALL, FIRST, HALF] {
        let project = Project::new();
        // Not waited for, so that the repair is of more than one.
        for n in 6..=9 {
            put(&project.writer, n).unwrap();
        }
        project.refuses(&[lost]);
        project.save(10).unwrap();
        let now = fs::read(project.log()).unwrap();
        let repairs = std::mem::take(&mut disk().as_mut().unwrap().repairs);
        let [(blocks, had)] = &repairs[..] else {
            panic!("{} repairs", repairs.len())
        };
        for torn in blocks.clone() {
            let (begin, end) = (torn * BLOCK, ((torn + 1) * BLOCK).min(now.len()));
            let mut there = had.clone();
            there.resize(now.len(), 0);
            there[blocks.start * BLOCK..begin].copy_from_slice(&now[blocks.start * BLOCK..begin]);
            // A plain disk writes a part of a block. Of an encrypted one nothing can be read then.
            for part in [0, 512, 2048] {
                there[begin..begin + part].copy_from_slice(&now[begin..begin + part]);
                assert!((5..=10).contains(&all(&project.with(&there))));
            }
            there[begin..end].fill(0);
            assert!((5..=10).contains(&all(&project.with(&there))));
        }
        assert_eq!(project.cut(), 10);
    }
}

/// Linux let go of what the disk refused, so what is read back is older. Nothing is written then, neither to the log nor the database, and
/// no save is taken until all have closed it.
#[test]
fn what_is_gone_from_memory_is_not_written_again() {
    [false, true].into_iter().for_each(is_not_written_again);
}

fn is_not_written_again(goes_on: bool) {
    let project = Project::new();
    if goes_on {
        sealed::goes_on(&project.writer).unwrap();
    }
    project.refuses(&[ALL]);
    let log = project.log();
    let has = disk().as_ref().unwrap().log.has.clone();
    disk().as_mut().unwrap().then = Some(Box::new(move || {
        let file = File::options().write(true).open(log).unwrap();
        file.write_all_at(&has, 0).unwrap();
        file.write_all_at(
            &vec![0; file.metadata().unwrap().len() as usize - has.len()],
            has.len() as u64,
        )
        .unwrap();
    }));
    assert!(project.save(6).is_err());
    let was = project.files();
    for n in 7..=9 {
        assert!(put(&project.writer, n).is_err());
        assert!(copy_all(&project.writer, "PASSIVE").is_err());
    }
    assert!(project.durable.refused().is_some());
    assert!(project.files() == was);
    assert_eq!(project.cut(), 5);
}

/// Saves go on while the disk refuses, and wait for nobody who asks it once more. None of them is taken for another program's, and none
/// counts as saved that came after the repair looked how far the log goes.
#[test]
fn a_repair_holds_up_no_save_that_goes_on() {
    let project = Project::new();
    sealed::goes_on(&project.writer).unwrap();
    project.refuses(&[ALL; 2]);
    assert!(project.save(6).is_err());
    let looked = index(&project.log());
    for n in 7..=9 {
        put(&project.writer, n).unwrap();
    }
    let log = Log::opened(&project.log(), false);
    log.again(&looked, false).unwrap();
    assert!(project.cut() >= 6);

    project.refuses(&[ALL; 2]);
    assert!(project.save(10).is_err());
    let other = open(&project.path);
    sealed::flushed_by(&other, &Durable::for_path(project.path.clone(), true)).unwrap();
    let (tell, told) = mpsc::channel();
    disk().as_mut().unwrap().during = Some(Box::new(move || {
        let (saved, saves) = mpsc::channel();
        thread::spawn(move || saved.send(put(&other, 11).and_then(|_| put(&other, 12))));
        tell.send(
            saves
                .recv_timeout(Duration::from_secs(10))
                .is_ok_and(|done| done.is_ok()),
        )
        .unwrap();
    }));
    let commit = project.durable.committed();
    project.durable.wait(commit).unwrap();
    assert!(told.recv().unwrap(), "a save waited for the disk");
    assert_eq!(project.cut(), 10);
    project.save(13).unwrap();
    assert_eq!(project.cut(), 13);
    log.closed();
}

/// An earlier process left a log, and the disk has no room to write it anew: saves go on, and it's written once more to its place.
#[test]
fn a_left_log_goes_on_in_its_place() {
    if rustix::process::geteuid().is_root() {
        return eprintln!("skipped: root writes to every folder");
    }
    let project = Project::new();
    let left = tempfile::tempdir().unwrap();
    let there = left.path().join("left.db");
    fs::copy(&project.path, &there).unwrap();
    fs::copy(project.log(), beside(&there, "-wal")).unwrap();
    File::create(beside(&there, "-shm")).unwrap();
    let log = || fs::metadata(beside(&there, "-wal")).unwrap().ino();
    let (was, mode) = (log(), |mode| {
        fs::set_permissions(left.path(), fs::Permissions::from_mode(mode)).unwrap();
    });
    mode(0o555);
    let writer = open(&there);
    assert!(put(&writer, 6).is_err());
    let durable = Durable::for_path(there.clone(), true);
    sealed::goes_on(&writer).unwrap();
    sealed::flushed_by(&writer, &durable).unwrap();
    put(&writer, 6).unwrap();
    assert!(durable.refused().is_some());
    durable.wait(durable.committed()).unwrap();
    assert!(durable.refused().is_none() && log() == was);
    mode(0o755);
    drop(writer);
    assert_eq!(all(&there), 6);
}

/// While the disk refuses, nothing goes into the database, also not as the last closes it, and the log stays. The next to open it, on a
/// sound disk, has all.
#[test]
fn nothing_is_copied_that_the_disk_refused() {
    let mut project = Project::new();
    let database = fs::read(&project.path).unwrap();
    project.refuses(&[ALL; 12]);
    assert!(project.save(6).is_err());
    assert!(project.save(7).is_err());
    assert!(copy_all(&open(&project.path), "PASSIVE").is_err());
    assert!(copy_all(&project.writer, "TRUNCATE").is_err());
    project.writer = Connection::open_in_memory().unwrap();
    assert!(fs::read(&project.path).unwrap() == database);
    assert!(project.durable.wait(project.durable.committed()).is_err());
    *disk() = None;
    assert_eq!(all(&project.path), 6);
}

/// Another program copied all and began the log anew, after a flush of ours failed and before the repair: what it saved stays.
#[test]
fn a_log_that_another_began_anew_is_left_alone() {
    let project = Project::new();
    let (path, count) = (project.path.clone(), project.path.clone());
    project.refuses(&[ALL]);
    disk().as_mut().unwrap().then = Some(Box::new(move || {
        let other = Connection::open(path).unwrap();
        copy_all(&other, "RESTART").unwrap();
        put(&other, 7).unwrap();
    }));
    project.save(6).unwrap();
    assert!(disk().as_ref().unwrap().repairs.is_empty());
    assert_eq!(all(&count), 7);
    project.save(8).unwrap();
    assert_eq!(all(&count), 8);
}

/// Another program saved behind ours: that may be on the disk, and in an encrypted folder a power loss could tear it if it were written once
/// more.
#[test]
fn what_another_saved_is_not_written_again() {
    let project = Project::new();
    put(&project.writer, 6).unwrap();
    put(&Connection::open(&project.path).unwrap(), 7).unwrap();
    let was = project.files();
    project.refuses(&[HALF]);
    assert!(project.durable.wait(project.durable.committed()).is_err());
    assert!(put(&project.writer, 8).is_err());
    assert!(disk().as_ref().unwrap().repairs.is_empty() && project.files() == was);
}

/// What its index says of the log at `path`, which hasn't begun anew.
fn index(path: &Path) -> Index {
    let log = fs::read(path).unwrap();
    let word = |at: usize| u32::from_be_bytes(log[at..at + 4].try_into().unwrap());
    let page = word(8) as usize;
    let last = (32..log.len() - 24 - page)
        .step_by(24 + page)
        .rfind(|at| word(at + 4) != 0)
        .unwrap();
    Index {
        page: page as u64,
        pages: ((last - 32) / (24 + page) + 1) as u64,
        copied: 0,
        salts: log[16..24].try_into().unwrap(),
        sum: [word(last + 16), word(last + 20)],
    }
}

/// This process saves twice between a repair's look at the log and its turn: neither is taken for another program's, for which all later
/// saves would be refused.
#[test]
fn two_saves_beside_a_repair_are_no_other_program_s() {
    let project = Project::new();
    put(&project.writer, 6).unwrap();
    let looked = index(&project.log());
    put(&project.writer, 7).unwrap();
    put(&project.writer, 8).unwrap();
    let log = Log::opened(&project.log(), false);
    project.refuses(&[ALL]);
    assert!(log.flush(true).is_err());
    log.again(&looked, false).unwrap();
    project.save(9).unwrap();
    assert_eq!(project.cut(), 9);
    log.closed();
}

/// The room taken ahead of a save is lost alone: it gets there all the same, as nothing could read or write a block of it later.
#[test]
fn the_room_behind_a_save_is_written_again_too() {
    const LAST: fn(usize, Range<usize>) -> bool = |at, all| at + 1 == all.end;
    let project = Project::new();
    let mut n = 6;
    // Until one takes more room.
    let long = |project: &Project| fs::metadata(project.log()).unwrap().len();
    loop {
        let was = long(&project);
        project.refuses(&[LAST]);
        project.save(n).unwrap();
        n += 1;
        if long(&project) > was {
            break;
        }
    }
    assert!(disk().as_ref().unwrap().log.missing.is_empty());
    assert_eq!(project.cut(), n - 1);
}

/// The one connection that writes keeps the lock on it, as for a project with an unfinished run. The repair goes on beside it, and what
/// needs the lock is done as it saves next.
#[test]
fn a_repair_needs_no_lock_that_another_connection_keeps() {
    let project = Project::new();
    sealed::keep(&project.writer).unwrap();
    project.refuses(&[ALL]);
    project.save(6).unwrap();
    assert_eq!(project.cut(), 6);
    project.save(7).unwrap();
    assert!(disk().as_ref().unwrap().log.missing.is_empty());
    assert_eq!(project.cut(), 7);
}

/// What a transaction that was taken back left behind the last save is no save: a log that is opened again is written anew without it.
#[test]
fn a_log_is_written_anew_without_what_was_taken_back() {
    let project = Project::new();
    let begin = "PRAGMA cache_size=2; BEGIN";
    project.writer.execute_batch(begin).unwrap();
    for n in 6..=12 {
        put(&project.writer, n).unwrap();
    }
    project.writer.execute_batch("ROLLBACK").unwrap();
    project.save(6).unwrap();
    let there = project.with(&fs::read(project.log()).unwrap());
    let log = || fs::metadata(beside(&there, "-wal")).unwrap().ino();
    let was = log();
    let _open = open(&there);
    assert_ne!(log(), was);
    assert_eq!(all(&there), 6);
}

/// The first to open it for writing writes the log anew that an earlier process left, and waits for those who only read it. All others of
/// this process go by what became of that until the last has closed it.
#[test]
fn a_left_log_is_seen_to_by_the_first_to_open_it() {
    if rustix::process::geteuid().is_root() {
        return eprintln!("skipped: root writes to every folder");
    }
    let project = Project::new();
    let left = tempfile::tempdir().unwrap();
    let there = left.path().join("left.db");
    fs::copy(&project.path, &there).unwrap();
    fs::copy(project.log(), beside(&there, "-wal")).unwrap();
    File::create(beside(&there, "-shm")).unwrap();
    let log = || fs::metadata(beside(&there, "-wal")).unwrap().ino();
    let reads = || {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY;
        sealed::open(&there, flags, Duration::from_secs(5)).unwrap()
    };
    // None can be made in this folder, as on a full disk.
    let mode = |mode| {
        let mode = fs::Permissions::from_mode(mode);
        fs::set_permissions(left.path(), mode).unwrap();
    };
    let was = log();
    mode(0o555);
    let first = open(&there);
    let writer = open(&there);
    mode(0o755);
    drop(first);
    let durable = Durable::for_path(there.clone(), true);
    sealed::watched_by(&writer, &durable).unwrap();
    assert!(durable.refused().is_some() && put(&writer, 6).is_err());
    drop(writer);

    let reader = reads();
    assert_eq!(log(), was);
    let writer = thread::scope(|scope| {
        let writer = scope.spawn(|| open(&there));
        thread::sleep(Duration::from_millis(50));
        drop(reader);
        writer.join().unwrap()
    });
    let anew = log();
    assert_ne!(anew, was);
    let _other = open(&there);
    assert_eq!(log(), anew);
    sealed::watched_by(&writer, &durable).unwrap();
    assert!(durable.refused().is_none());
    put(&writer, 6).unwrap();
    assert_eq!(all(&there), 6);
}

/// Another program has the database open: its log stays as it is, and nobody waits for that program.
#[test]
fn a_left_log_waits_for_no_other_program() {
    let project = Project::new();
    let there = project.with(&fs::read(project.log()).unwrap());
    let log = || fs::metadata(beside(&there, "-wal")).unwrap().ino();
    let (was, begun) = (log(), Instant::now());
    let other = Connection::open(&there).unwrap();
    other
        .query_row("SELECT COUNT(*) FROM saved", [], |_| Ok(()))
        .unwrap();
    let writer = open(&there);
    assert!(begun.elapsed() < Duration::from_secs(3) && log() == was);
    put(&writer, 6).unwrap();
    drop(other);
    assert_eq!(all(&there), 6);
}

/// A step that wrote nothing waits with the number of the save before it. If the flush of that one failed, it isn't on the disk for it
/// either, until it was written again.
#[test]
fn a_step_that_wrote_nothing_waits_for_the_repair() {
    let project = Project::new();
    put(&project.writer, 6).unwrap();
    let commit = || project.durable.committed_at(project.writer.total_changes());
    project.refuses(&[ALL; 6]);
    for _ in 0..3 {
        let left = disk().as_ref().unwrap().log.refuses.len();
        assert!(project.durable.wait(commit()).is_err());
        assert!(
            disk().as_ref().unwrap().log.refuses.len() < left,
            "the disk was asked"
        );
        assert_eq!(project.cut(), 5);
    }
    project.refuses(&[]);
    let flushes = project.durable.sync_count();
    project.durable.wait(commit()).unwrap();
    assert_eq!(project.cut(), 6);
    project.durable.wait(commit()).unwrap();
    assert_eq!(project.durable.sync_count(), flushes + 1);
}

/// A save that was written as a flush was under way isn't on the disk with it, and flushes itself. If nothing was written since a flush
/// began, the next one asks the disk for nothing.
#[test]
fn a_flush_does_only_for_what_was_written_before_it() {
    let project = Project::new();
    let log = Log::opened(&project.log(), false);
    let other = open(&project.path);
    sealed::flushed_by(&other, &project.durable).unwrap();
    put(&project.writer, 6).unwrap();
    disk().as_mut().unwrap().during = Some(Box::new(move || {
        put(&other, 7).unwrap();
    }));
    let flushes = project.flushes();
    log.flush(true).unwrap();
    assert_eq!((project.cut(), project.flushes()), (6, flushes + 1));
    log.flush(true).unwrap();
    assert_eq!((project.cut(), project.flushes()), (7, flushes + 2));
    log.flush(true).unwrap();
    copy_all(&project.writer, "PASSIVE").unwrap();
    assert_eq!(project.flushes(), flushes + 2);
    log.closed();
}

/// Who waits for a flush that the disk refuses hears of it too: it asks for no other, which would succeed.
#[test]
fn a_refused_flush_is_refused_to_all_who_wait_for_it() {
    let project = Project::new();
    let log = Log::opened(&project.log(), false);
    put(&project.writer, 6).unwrap();
    let commit = project.durable.committed();
    let (tell, waits) = mpsc::channel();
    let other = log.clone();
    project.refuses(&[ALL]);
    disk().as_mut().unwrap().then = Some(Box::new(move || {
        let waits = thread::spawn(move || other.flush(true).is_err());
        tell.send(waits).unwrap();
    }));
    let flushes = project.flushes();
    assert!(log.flush(true).is_err());
    assert!(waits.recv().unwrap().join().unwrap());
    assert!(log.flush(false).is_err());
    assert_eq!((project.cut(), project.flushes()), (5, flushes + 1));
    project.durable.wait(commit).unwrap();
    assert_eq!(project.cut(), 6);
    log.closed();
}

/// Another program's save is flushed before a checkpoint copies it, though this process wrote nothing since its own last flush. So too
/// if the checkpoint has a connection of its own.
#[test]
fn a_checkpoint_flushes_what_another_saved() {
    for own in [true, false] {
        let project = Project::new();
        let other = Connection::open(&project.path).unwrap();
        other.execute_batch("PRAGMA synchronous=OFF").unwrap();
        put(&other, 6).unwrap();
        assert_eq!(project.cut(), 5);
        let beside = open(&project.path);
        let copies = if own { &project.writer } else { &beside };
        copy_all(copies, "PASSIVE").unwrap();
        assert_eq!(project.cut(), 6);
    }
}

/// cr-571: a step that wrote nothing asks the disk again after a flush that failed, also for a log that no `Log` watches, as that of
/// Calcifer's own list.
#[test]
fn a_step_that_wrote_nothing_asks_a_plain_log_again() {
    let dir = tempfile::tempdir().unwrap();
    let durable = Durable::for_path(dir.path().join("runs.db"), true);
    let log = dir.path().join("runs.db-wal");
    // Nothing can be flushed there.
    fs::create_dir(&log).unwrap();
    for _ in 0..2 {
        assert!(durable.wait(durable.committed_at(7)).is_err());
    }
    fs::remove_dir(&log).unwrap();
    fs::write(&log, "a save").unwrap();
    for _ in 0..2 {
        durable.wait(durable.committed_at(7)).unwrap();
    }
    assert_eq!(durable.sync_count(), 1);
}

/// SQLite writes the header of the log's index twice. A checkpoint that meets a writer between the two, or finds that one died there,
/// can't tell what the log holds: it copies nothing, and no save is refused for it.
#[test]
fn a_checkpoint_beside_a_half_written_index_refuses_no_save() {
    for dies in [false, true] {
        let project = Project::new();
        let other = open(&project.path);
        sealed::flushed_by(&other, &project.durable).unwrap();
        put(&project.writer, 6).unwrap();
        let ((tell, writer), (go, goes)) = (mpsc::channel(), mpsc::channel::<()>());
        // The checkpoint has read the index, and flushes the log before it copies.
        disk().as_mut().unwrap().during = Some(Box::new(move || {
            if dies {
                sealed::dies_between(&other)();
                return;
            }
            let (stops, stopped) = mpsc::channel();
            let writes = thread::spawn(move || {
                sealed::BETWEEN.set(Some(Box::new(move || {
                    stops.send(()).unwrap();
                    let _ = goes.recv();
                })));
                put(&other, 7).unwrap();
            });
            stopped.recv().unwrap();
            tell.send(writes).unwrap();
        }));
        let copied = || {
            let ask = "PRAGMA wal_checkpoint(PASSIVE)";
            let row = |row: &rusqlite::Row| Ok([row.get(1)?, row.get(2)?]);
            project.writer.query_row(ask, [], row)
        };
        let met = copied().unwrap_err().sqlite_error_code();
        assert_eq!(met, Some(ErrorCode::DatabaseBusy));
        let mut last = 6;
        if !dies {
            go.send(()).unwrap();
            writer.recv().unwrap().join().unwrap();
            last = 7;
        }
        project.save(last + 1).unwrap();
        let [pages, there]: [i64; 2] = copied().unwrap();
        assert_eq!((there, project.cut()), (pages, last + 1));
    }
}

/// The last connection to close takes a checkpoint that ends well for one that copied everything, and empties the log. If the index can't be
/// read then, the log keeps all that it has.
#[test]
fn a_half_written_index_at_the_last_close_costs_no_save() {
    let mut project = Project::new();
    let nothing = Connection::open_in_memory().unwrap();
    let last = std::mem::replace(&mut project.writer, nothing);
    put(&last, 6).unwrap();
    let was = project.files();
    disk().as_mut().unwrap().during = Some(Box::new(sealed::dies_between(&last)));
    drop(last);
    assert!(
        disk().as_ref().unwrap().during.is_none(),
        "it flushed nothing"
    );
    assert!(
        project.files() == was,
        "the log lost what the database lacks"
    );
    assert_eq!(all(&project.path), 6);
}
