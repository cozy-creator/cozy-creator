//! What a disk has of a log, beside what Linux has of it in memory: a flush takes there what was written since the one before, and forgets
//! what the disk refuses.
use super::Log;
use crate::durable::{Durable, FileAt as _, sealed, torn::beside};
use rusqlite::{Connection, OpenFlags};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io,
    ops::Range,
    os::unix::fs::{MetadataExt as _, PermissionsExt as _},
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, PoisonError, mpsc},
    thread,
    time::Duration,
};

const BLOCK: usize = 4096;

struct Disk {
    log: PathBuf,
    has: Vec<u8>,
    /// The blocks that it never got.
    missing: BTreeSet<usize>,
    /// The log at the last flush, and the blocks written since, which may look the same.
    was: Vec<u8>,
    again: BTreeSet<usize>,
    /// Which blocks each of the next flushes loses.
    refuses: Vec<fn(usize, Range<usize>) -> bool>,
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
    let log = fs::metadata(&disk.log).map(|log| log.ino());
    log.is_ok_and(|log| log == file.metadata().unwrap().ino())
}

fn blocks(at: Range<u64>) -> Range<usize> {
    at.start as usize / BLOCK..(at.end as usize).div_ceil(BLOCK)
}

pub(super) fn touched(log: &Path, at: Range<u64>) {
    if let Some(disk) = disk().as_mut().filter(|disk| disk.log == log) {
        disk.again.extend(blocks(at));
    }
}

pub(super) fn written(file: &File, at: Range<u64>) -> io::Result<()> {
    if let Some(disk) = disk().as_mut().filter(|disk| is(disk, file)) {
        let blocks = blocks(at);
        disk.repairs.push((blocks.clone(), disk.has.clone()));
        disk.again.extend(blocks);
    }
    Ok(())
}

pub(super) fn synced(file: &File) -> io::Result<()> {
    let mut held = disk();
    let Some(disk) = held.as_mut().filter(|disk| is(disk, file)) else {
        return Ok(());
    };
    let now = fs::read(&disk.log).unwrap();
    let block = |of: &[u8], at: usize| {
        of.get(at * BLOCK..of.len().min((at + 1) * BLOCK))
            .map(<[u8]>::to_vec)
    };
    let dirty: Vec<_> = (0..now.len().div_ceil(BLOCK))
        .filter(|at| disk.again.contains(at) || block(&now, *at) != block(&disk.was, *at))
        .collect();
    let all = dirty.first().copied().unwrap_or(0)..dirty.last().map_or(0, |last| last + 1);
    let refuses = (!disk.refuses.is_empty()).then(|| disk.refuses.remove(0));
    disk.has.resize(now.len(), 0);
    let mut lost = false;
    for at in dirty {
        if refuses.is_some_and(|refuses| refuses(at, all.clone())) {
            lost = true;
            if at * BLOCK >= disk.was.len() {
                disk.missing.insert(at);
            }
            continue;
        }
        let bytes = block(&now, at).unwrap();
        disk.has[at * BLOCK..at * BLOCK + bytes.len()].copy_from_slice(&bytes);
        disk.missing.remove(&at);
    }
    (disk.was, disk.again) = (now, BTreeSet::new());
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
        let was = fs::read(project.log()).unwrap();
        *disk() = Some(Disk {
            log: project.log(),
            has: was.clone(),
            missing: BTreeSet::new(),
            was,
            again: BTreeSet::new(),
            refuses: vec![],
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
        disk().as_mut().unwrap().refuses = flushes.to_vec();
    }

    /// How many flushes of the log reached the disk.
    fn flushes(&self) -> usize {
        disk().as_ref().unwrap().flushes
    }

    /// The database, and of its log what `log` says, elsewhere.
    fn with(&self, log: &[u8]) -> PathBuf {
        let to = self.dir.path().join("cut.db");
        let _ = fs::remove_file(beside(&to, "-shm"));
        fs::copy(&self.path, &to).unwrap();
        fs::write(beside(&to, "-wal"), log).unwrap();
        to
    }

    /// The computer goes off now: up to which save is all there?
    fn cut(&self) -> i64 {
        let has = disk().as_ref().unwrap().has.clone();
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

/// Whichever flushes fail, and whatever the disk loses then: each save that was reported as saved is there after a power loss, at any
/// time, and with it all before. Also if the power goes while the lost part is written once more.
#[test]
fn a_save_is_on_the_disk_once_it_is_said_to_be() {
    let (mut repaired, mut refused) = (0, 0);
    for seed in 1..=60_u64 {
        let mut project = Project::new();
        let beside = open(&project.path);
        let mut dice = seed;
        let mut roll = |sides: u64| {
            dice = dice
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (dice >> 33) % sides
        };
        let mut next = 6;
        for _ in 0..40 {
            match roll(8) {
                0 => {
                    let lost = [ALL, FIRST, HALF][roll(3) as usize];
                    project.refuses(&vec![lost; roll(3) as usize + 1]);
                }
                1 => drop(copy_all(&beside, "PASSIVE")),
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
                    next = project
                        .writer
                        .query_row(last, [], |row| row.get::<_, i64>(0))
                        .unwrap()
                        + 1;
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
        repaired > 50 && refused > 20,
        "{repaired} repaired, {refused} refused"
    );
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
    let project = Project::new();
    project.refuses(&[ALL]);
    let log = project.log();
    let has = disk().as_ref().unwrap().has.clone();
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
    assert!(disk().as_ref().unwrap().missing.is_empty());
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
    assert!(disk().as_ref().unwrap().missing.is_empty());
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

/// Whoever opens it first, also only to read, writes the log anew that an earlier process left. All others of this process go by what became
/// of that until the last has closed it.
#[test]
fn a_left_log_is_seen_to_by_the_first_to_open_it() {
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
    let first = reads();
    let writer = open(&there);
    mode(0o755);
    drop(first);
    let durable = Durable::for_path(there.clone(), true);
    sealed::watched_by(&writer, &durable).unwrap();
    assert!(durable.refused().is_some() && put(&writer, 6).is_err());
    drop(writer);

    let first = reads();
    let anew = log();
    assert_ne!(anew, was);
    let writer = open(&there);
    assert_eq!(log(), anew);
    drop(first);
    sealed::watched_by(&writer, &durable).unwrap();
    assert!(durable.refused().is_none());
    put(&writer, 6).unwrap();
    assert_eq!(all(&there), 6);
}

/// A step that wrote nothing waits with the number of the save before it. If the flush of that one failed, it isn't on the disk for it
/// either, until it was written again.
#[test]
fn a_step_that_wrote_nothing_waits_for_the_repair() {
    let project = Project::new();
    put(&project.writer, 6).unwrap();
    let commit = project.durable.committed();
    project.refuses(&[ALL; 6]);
    for _ in 0..3 {
        let left = disk().as_ref().unwrap().refuses.len();
        assert!(project.durable.wait(commit).is_err());
        assert!(
            disk().as_ref().unwrap().refuses.len() < left,
            "the disk was asked"
        );
        assert_eq!(project.cut(), 5);
    }
    project.refuses(&[]);
    let flushes = project.durable.sync_count();
    project.durable.wait(commit).unwrap();
    assert_eq!(project.cut(), 6);
    project.durable.wait(commit).unwrap();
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

/// Another program's save is flushed before a checkpoint copies it, though this process wrote nothing since its own last flush.
#[test]
fn a_checkpoint_flushes_what_another_saved() {
    let project = Project::new();
    let other = Connection::open(&project.path).unwrap();
    other.execute_batch("PRAGMA synchronous=OFF").unwrap();
    put(&other, 6).unwrap();
    assert_eq!(project.cut(), 5);
    copy_all(&project.writer, "PASSIVE").unwrap();
    assert_eq!(project.cut(), 6);
}
