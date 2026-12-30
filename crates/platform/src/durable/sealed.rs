//! A project's SQLite databases, in a folder that may be encrypted (cl-1527). The encrypted folder's provider checks each 4 KiB
//! block as a whole. One only partly written, by a full disk or a power loss, can't be read at all, nor written in part, where a
//! plain disk gives back a mix of old and new. SQLite's log is made for such a mix, which its checksums leave out, and not for a
//! read that fails: it refuses the whole database. So here a full disk leaves no such block in a log, and a log whose last save has
//! one all the same is put right before SQLite reads it (`torn`, cl-1535).
//!
//! Nor does a save count, or go into the database, that the disk refused (`log`, cl-1631).
#![allow(unsafe_code)]
use super::{
    Durable,
    log::{Index, Log},
    torn,
};
use rusqlite::{Connection, ErrorCode, FileControl, OpenFlags, ffi};
use std::{
    array,
    ffi::{CStr, c_int, c_void},
    io,
    path::{Path, PathBuf},
    ptr, slice,
    sync::{
        Arc, LazyLock, PoisonError,
        atomic::{AtomicU32, Ordering, fence},
    },
    time::{Duration, Instant},
};

/// This program's SQLite keeps what it sorts or puts aside for a while in memory, for every database and whatever a connection asks for.
/// The repository's .cargo/config.toml builds it so, and nothing is built without that.
const _: &str = env!("LIBSQLITE3_FLAGS", "build from the repository, whose .cargo/config.toml sets this");

const BLOCK: i64 = 4096;
/// How much room a log takes at a time.
const STEP: i64 = 16 * BLOCK;

/// Opens the database at `path` with SQLite's own file access, but for its log, which takes the room it needs before it is written. If
/// nothing can be read, and nothing else has the database open, what stands beside it is put right first (`torn::mend`), or isn't
/// touched and this says why. It waits as long as `wait` for another's lock.
///
/// The last to close it leaves its log there, empty, without its index. A folder's copy made while the project was open has a log, and
/// one made over that copy later must have something to put in its place: SQLite would play the old log over the newer database
/// (cl-1619).
///
/// The first of this process to open it for writing first writes a log that an earlier process left anew (`torn::anew`): some of it may be
/// in memory alone. If that fails, it can be read, and no save is taken. It waits as long as `wait` for those in this process who only read
/// it. If another program has the database open, the log stays as it is.
pub fn open(path: &Path, flags: OpenFlags, wait: Duration) -> rusqlite::Result<Connection> {
    open_if(path, flags, wait, None)
}

/// As `open`. Where the database may have a part of a save that was lost, it's opened without that save if its owner `agrees`.
pub fn open_if(path: &Path, flags: OpenFlags, wait: Duration, agrees: Option<torn::Agrees>) -> rusqlite::Result<Connection> {
    let open = |flags| {
        LazyLock::force(&FILES);
        let database = Connection::open_with_flags_and_vfs(path, flags, NAME)?;
        database.busy_timeout(wait)?;
        database.file_control(None::<&str>, FileControl::PersistWal(&mut 1))?;
        // With any limit the last close empties the log. This one never cuts it before that.
        database.query_row(&format!("PRAGMA journal_size_limit = {}", i64::MAX), [], |_| Ok(()))?;
        // Tells a commit's flush from all others (`flush`).
        database.pragma_update(None, "checkpoint_fullfsync", "ON")?;
        Ok(database)
    };
    let alone = || open(OpenFlags::SQLITE_OPEN_READ_WRITE).and_then(Alone::with);
    let log = torn::log_of(path).map(|log| Opening(Log::opened(&log, true)));
    let writes = flags.contains(OpenFlags::SQLITE_OPEN_READ_WRITE);
    // Kept until what became of it is known to all who have it open.
    let mut left = log.as_ref().filter(|_| writes).map(|log| {
        log.0.writers.fetch_add(1, Ordering::SeqCst);
        log.0.left.lock().unwrap_or_else(PoisonError::into_inner)
    });
    let mut anew = Ok(None);
    if let Some(log) = log.as_ref().filter(|_| left.as_deref_mut().is_some_and(std::mem::take)) {
        let until = Instant::now() + wait;
        let only = loop {
            let read = log.0.is_read();
            let only = alone();
            if only.is_ok() || !(read || log.0.is_read()) || Instant::now() >= until {
                break only;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        match only {
            Ok(alone) => anew = torn::anew(&alone, path),
            Err(why) => tracing::warn!(
                "a {}: its log stays as an earlier process left it: {:?}",
                super::file_name(path),
                why.sqlite_error_code()
            ),
        }
    }
    let database: Connection = open(flags)?;
    let read = database.query_row("SELECT COUNT(*) FROM sqlite_schema", [], |_| Ok(()));
    match read.map_err(|error| (error.sqlite_error_code(), error)) {
        Err((Some(ErrorCode::SystemIoFailure), _)) => {
            drop(database);
            torn::mend(&alone()?, path, agrees)?;
            open(flags)
        }
        Err((Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked), error)) => Err(error),
        // What else is wrong, the caller's first use says.
        _ => {
            if let Some(log) = log_of(&database)? {
                // SAFETY: an open file of this module's.
                match (anew, unsafe { index(file(&database)?) }) {
                    (Ok(Some(end)), Some(index)) if index.end() == end => log.is_safe(&index),
                    (Err(why), _) => drop(log.refuse(why)),
                    _ => {}
                }
            }
            Ok(database)
        }
    }
}

/// Counts as a connection that has the log open.
struct Opening(Arc<Log>);

impl Drop for Opening {
    fn drop(&mut self) {
        self.0.closed();
    }
}

/// The log that `database` has open, if any.
fn log_of(database: &Connection) -> rusqlite::Result<Option<Arc<Log>>> {
    // SAFETY: this module opened the file.
    Ok(unsafe { shared(file(database)?).cloned() })
}

/// What is known of the log of `database`, if that is open.
unsafe fn shared<'a>(database: *mut ffi::sqlite3_file) -> Option<&'a Arc<Log>> {
    // SAFETY: a log that a file of this module names is open as long as it does.
    unsafe {
        let log = (*ours(database)).log;
        match log.is_null() {
            true => None,
            false => (*ours(log)).shared.as_ref(),
        }
    }
}

/// A database that nothing else has open, nor can open, as long as this is there.
pub(super) struct Alone {
    /// SQLite's own open file: to open and close it once more would let go of SQLite's locks on it.
    file: *mut ffi::sqlite3_file,
    _open: Connection,
}

impl Alone {
    /// Each one that uses a database's log or its index holds a shared lock on the database until it is closed. So SQLite too takes this
    /// one to know that it closes the last and may delete both.
    fn with(database: Connection) -> rusqlite::Result<Self> {
        let alone = Self {
            file: file(&database)?,
            _open: database,
        };
        // SAFETY: nothing was read of the file yet, so the connection holds no lock on it. `Alone` keeps it open, and lets go of the locks.
        unsafe {
            let file = alone.file;
            let lock = (*(*ours(file)).own).xLock.expect("a file locks");
            said(lock(file, ffi::SQLITE_LOCK_SHARED))?;
            said(lock(file, ffi::SQLITE_LOCK_EXCLUSIVE))?;
            Ok(alone)
        }
    }

    pub(super) fn size(&self) -> rusqlite::Result<u64> {
        let mut size = 0;
        // SAFETY: SQLite's own method, on its own open file.
        unsafe {
            said((*(*ours(self.file)).own)
                .xFileSize
                .expect("a file has a size")(
                self.file, &raw mut size
            ))?
        };
        Ok(size as u64)
    }

    /// Fills `to` from what it has at `at`, with zeros past its end.
    pub(super) fn read(&self, to: &mut [u8], at: u64) -> rusqlite::Result<()> {
        // SAFETY: as above.
        said(unsafe { get(self.file, to, at as i64) })
    }
}

impl Drop for Alone {
    fn drop(&mut self) {
        // SAFETY: as above; the connection is closed after it.
        unsafe {
            (*(*ours(self.file)).own).xUnlock.expect("a file unlocks")(
                self.file,
                ffi::SQLITE_LOCK_NONE,
            )
        };
    }
}

fn said(code: c_int) -> rusqlite::Result<()> {
    match code {
        ffi::SQLITE_OK => Ok(()),
        failed => Err(rusqlite::Error::SqliteFailure(
            ffi::Error::new(failed),
            None,
        )),
    }
}

const NAME: &CStr = c"cozy-project";

/// SQLite's own files, and where in a file of ours `Ours` begins, behind SQLite's.
struct Files {
    own: *mut ffi::sqlite3_vfs,
    behind: usize,
}
// SAFETY: SQLite's default VFS is registered for the life of the process, and any thread may call it.
unsafe impl Send for Files {}
// SAFETY: as above; nothing here writes to it.
unsafe impl Sync for Files {}

static FILES: LazyLock<Files> = LazyLock::new(|| {
    // SAFETY: the copy differs from the default VFS only in its name, in what it takes for a file, and in `xOpen`, which hands
    // everything on to the default one. Both, and the name, live as long as the process.
    unsafe {
        let own = ffi::sqlite3_vfs_find(ptr::null());
        let behind = ((*own).szOsFile as usize).next_multiple_of(align_of::<Ours>());
        let size = (behind + size_of::<Ours>()) as c_int;
        let ours = ffi::sqlite3_vfs {
            szOsFile: size,
            zName: NAME.as_ptr(),
            pNext: ptr::null_mut(),
            xOpen: Some(open_file),
            ..*own
        };
        ffi::sqlite3_vfs_register(Box::leak(Box::new(ours)), 0);
        Files { own, behind }
    }
});

/// What a log, or a database, has behind SQLite's own file.
struct Ours {
    own: *const ffi::sqlite3_io_methods,
    methods: ffi::sqlite3_io_methods,
    /// Where the last write to a log ended, and how far the log reached then.
    next: i64,
    room: i64,
    /// Of a log: its database, which the same connection has open, and what all connections of this process know of it.
    database: *mut ffi::sqlite3_file,
    shared: Option<Arc<Log>>,
    /// Of a database: its log, and what is known of it as it is copied from.
    log: *mut ffi::sqlite3_file,
    copies: Copies,
    /// Of a database: whether the lock on writing stays with this connection once SQLite gives it back (`keep`), and whether that is
    /// so now.
    keeps: bool,
    kept: bool,
    /// Of a database: whether this connection took that lock, and wrote nothing to the log since.
    begins: bool,
    /// Of a database: whether its log's commits are flushed elsewhere (`flushed_by`).
    flushed: bool,
}

/// Whether a checkpoint is under way, and all of the log it copies can be read.
#[derive(PartialEq)]
enum Copies {
    Not,
    Unknown,
    Whole,
}

unsafe fn ours(file: *mut ffi::sqlite3_file) -> *mut Ours {
    // SAFETY: SQLite gave `file` the size the VFS asks for, which ends in an `Ours`.
    unsafe { file.byte_add(FILES.behind).cast() }
}

unsafe extern "C" fn open_file(
    _: *mut ffi::sqlite3_vfs,
    name: ffi::sqlite3_filename,
    file: *mut ffi::sqlite3_file,
    flags: c_int,
    out: *mut c_int,
) -> c_int {
    // SAFETY: SQLite's own call, on its own VFS; `file` has room for both parts. Once it's open its methods are set, and SQLite
    // keeps `name` as it is until it is closed.
    unsafe {
        let opened = (*FILES.own).xOpen.expect("a VFS opens")(FILES.own, name, file, flags, out);
        let (log, database) = (
            flags & ffi::SQLITE_OPEN_WAL != 0,
            flags & ffi::SQLITE_OPEN_MAIN_DB != 0,
        );
        if opened == ffi::SQLITE_OK && (log || database) && !name.is_null() {
            let own = (*file).pMethods;
            let mut methods = *own;
            let (mut database, mut shared) = (ptr::null_mut(), None);
            if log {
                methods.xWrite = Some(write);
                methods.xSync = Some(flush);
                methods.xSectorSize = Some(ends);
                methods.xClose = Some(close);
                database = ffi::sqlite3_database_file_object(name);
                (*ours(database)).log = file;
                shared = Some(Log::opened(&named(name), false));
            } else {
                if methods.xShmMap.is_some() {
                    methods.xShmLock = Some(lock);
                    methods.xShmUnmap = Some(unmap);
                    #[cfg(all(test, unix))]
                    {
                        methods.xShmBarrier = Some(between);
                    }
                }
                methods.xFileControl = Some(control);
                methods.xRead = Some(begins);
                methods.xWrite = Some(copy);
                methods.xSync = Some(sync);
                // A write cut short breaks its whole block, not only the bytes that it writes. Told so, SQLite writes the last page of
                // a flushed commit once more, or as often as `ends` has it. The next commit begins in the block that the last of these
                // ends in, which holds nothing that is only there.
                let mut only_those = 0;
                let (what, with) = (ffi::SQLITE_FCNTL_POWERSAFE_OVERWRITE, &raw mut only_those);
                (*own).xFileControl.expect("a file answers")(file, what, with.cast());
            }
            ours(file).write(Ours {
                own,
                methods,
                next: -1,
                room: 0,
                database,
                shared,
                log: ptr::null_mut(),
                copies: Copies::Not,
                keeps: false,
                kept: false,
                begins: false,
                flushed: false,
            });
            (*file).pMethods = &raw const (*ours(file)).methods;
        }
        opened
    }
}

/// The path that SQLite gives a file.
unsafe fn named(name: ffi::sqlite3_filename) -> PathBuf {
    // SAFETY: SQLite's own name, which ends with a zero.
    let name = unsafe { CStr::from_ptr(name) };
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        std::ffi::OsStr::from_bytes(name.to_bytes()).into()
    }
    #[cfg(not(unix))]
    PathBuf::from(name.to_string_lossy().into_owned())
}

unsafe extern "C" fn close(file: *mut ffi::sqlite3_file) -> c_int {
    // SAFETY: SQLite's own call, on its own method, the last with this file.
    unsafe {
        let log = ours(file);
        (*ours((*log).database)).log = ptr::null_mut();
        if let Some(shared) = (*log).shared.take() {
            shared.closed();
        }
        (*(*log).own).xClose.expect("a file is closed")(file)
    }
}

/// Where the index of a log says how many of its pages the database has.
const COPIED: usize = 24;

/// What the index of the log of `database` begins with, by which its connection has read.
unsafe fn words<'a>(database: *mut ffi::sqlite3_file) -> Option<&'a [AtomicU32]> {
    let mut at: *mut c_void = ptr::null_mut();
    // SAFETY: SQLite's own method, on its own open file: where that has the first part of the index, which stays there while it's open.
    unsafe {
        let map = (*(*ours(database)).own).xShmMap?;
        if map(database, 0, 32768, 0, (&raw mut at).cast()) != ffi::SQLITE_OK || at.is_null() {
            return None;
        }
        Some(slice::from_raw_parts(at.cast::<AtomicU32>().cast_const(), 34))
    }
}

// What this thread does once, as it next is between the two copies of the index's header that it writes.
#[cfg(all(test, unix))]
thread_local!(pub(super) static BETWEEN: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) });

#[cfg(all(test, unix))]
unsafe extern "C" fn between(file: *mut ffi::sqlite3_file) {
    // SAFETY: SQLite's own call, on its own method. It also makes it between its two reads of the header, which is whole then.
    unsafe {
        (*(*ours(file)).own).xShmBarrier.expect("it has one")(file);
        let differ = |words: &[AtomicU32]| {
            (0..12).any(|at| {
                words[at].load(Ordering::SeqCst) != words[at + 12].load(Ordering::SeqCst)
            })
        };
        if words(file).is_some_and(differ)
            && let Some(then) = BETWEEN.take()
        {
            then();
        }
    }
}

/// Leaves the index of the log of `database`, which is open then, as a writer does that dies between the two.
#[cfg(all(test, unix))]
pub(super) fn dies_between(database: &Connection) -> impl FnOnce() + Send + 'static {
    let file = file(database).unwrap() as usize;
    move || {
        // SAFETY: an open file of this module's.
        let words = unsafe { words(file as *mut ffi::sqlite3_file) }.unwrap();
        words[12 + 2].fetch_add(1, Ordering::SeqCst);
    }
}

/// What the index of the log of `database` says. None while a writer is between the two copies of its header.
unsafe fn index(database: *mut ffi::sqlite3_file) -> Option<Index> {
    // SAFETY: as above, and only read here.
    let words = unsafe { words(database)? };
    let header =
        |from: usize| array::from_fn::<u32, 12, _>(|at| words[from + at].load(Ordering::Relaxed));
    // It's there twice, and SQLite writes the second one first.
    for _ in 0..10_000 {
        let one = header(0);
        fence(Ordering::SeqCst);
        if one != header(12) {
            std::thread::yield_now();
            continue;
        }
        let bytes = |at: usize| one[at].to_ne_bytes();
        let page = u64::from(u16::from_ne_bytes([bytes(3)[2], bytes(3)[3]]));
        return Some(Index {
            page: if page == 1 { 65536 } else { page },
            pages: one[4].into(),
            copied: words[COPIED].load(Ordering::Relaxed).into(),
            salts: [bytes(8), bytes(9)]
                .concat()
                .try_into()
                .expect("eight bytes"),
            sum: [one[6], one[7]],
        });
    }
    None
}

/// Whether every page that counts can be read, and is as it was written: its checksum is that of all before it.
unsafe fn whole(log: *mut ffi::sqlite3_file, index: &Index) -> bool {
    let mut header = [0; 32];
    // SAFETY: SQLite's own methods, on its own open file.
    let read = |to: &mut [u8], at| unsafe { get(log, to, at) == ffi::SQLITE_OK };
    if !read(&mut header, 0) {
        return false;
    }
    let word =
        |of: &[u8], at: usize| u32::from_be_bytes([of[at], of[at + 1], of[at + 2], of[at + 3]]);
    let mut sum = [word(&header, 24), word(&header, 28)];
    let mut page = vec![0; 24 + index.page as usize];
    (32..index.end() as i64).step_by(page.len()).all(|at| {
        read(&mut page, at) && {
            sum = torn::sum(&header, torn::sum(&header, sum, &page[..8]), &page[24..]);
            page[8..16] == index.salts && sum == [word(&page, 16), word(&page, 20)]
        }
    })
}

/// The lock (`WAL_WRITE_LOCK`) that a connection takes to write to a log. SQLite asks for it alone.
const WRITES: c_int = 0;
/// The one that a checkpoint has (`WAL_CKPT_LOCK`).
const COPIES: c_int = 1;
/// One of the locks (`WAL_READ_LOCK(1)`) that all have to be free for a log to begin anew.
const READS: c_int = 4;

unsafe extern "C" fn lock(
    file: *mut ffi::sqlite3_file,
    first: c_int,
    count: c_int,
    flags: c_int,
) -> c_int {
    // SAFETY: SQLite's own call, on its own method, which is there (`open_file`).
    unsafe {
        if first == WRITES && flags & ffi::SQLITE_SHM_EXCLUSIVE != 0 {
            (*ours(file)).begins = flags & ffi::SQLITE_SHM_LOCK != 0;
            if flags & ffi::SQLITE_SHM_UNLOCK != 0 && (*ours(file)).keeps {
                (*ours(file)).kept = true;
                return ffi::SQLITE_OK;
            }
            if std::mem::take(&mut (*ours(file)).kept) {
                return ffi::SQLITE_OK;
            }
            if flags & ffi::SQLITE_SHM_LOCK != 0
                && let Some(log) = shared(file).cloned()
            {
                let _turn = log.turn.lock().unwrap_or_else(PoisonError::into_inner);
                return (*(*ours(file)).own).xShmLock.expect("it locks")(file, first, count, flags);
            }
        }
        (*(*ours(file)).own).xShmLock.expect("it locks")(file, first, count, flags)
    }
}

/// A flush of a log: as its header is written, before a checkpoint, or as a commit ends, which may be left to `flushed_by`. The first two
/// are asked for as `SQLITE_SYNC_FULL` (`open`).
unsafe extern "C" fn flush(file: *mut ffi::sqlite3_file, how: c_int) -> c_int {
    // SAFETY: SQLite's own call, on the database that the log is of.
    unsafe {
        let database = (*ours(file)).database;
        let ends = how & 0x0f == ffi::SQLITE_SYNC_NORMAL;
        let left = (*ours(database)).flushed && ends;
        #[cfg(all(test, unix))]
        FLUSHES.with(|all| all.borrow_mut()[usize::from(left)] += 1);
        let log = (*ours(file)).shared.as_ref().expect("a log");
        // A save whose own flush fails was seen by nobody yet, and SQLite takes it back. Before the other two a log can't begin anew: a
        // header is written with the lock on writing, and a checkpoint copies what the database doesn't have.
        let done = match left {
            true => Ok(()),
            false => {
                // A checkpoint also copies what another program saved.
                let own = ends || index(database).is_some_and(|index| log.is_own(&index));
                let flushed = log.flush(own);
                let asks = !ends && !log.is_waited_for();
                flushed.or_else(|why| match index(database).filter(|_| asks) {
                    Some(index) => log.again(&index, false),
                    None => Err(why),
                })
            }
        };
        done.map_or(ffi::SQLITE_IOERR_FSYNC, |()| ffi::SQLITE_OK)
    }
}

/// Returns true once all that was written to `log`, which the database at `path` has, is on the disk. False if nobody has it open.
pub(super) fn settle(log: &Log, path: &Path) -> io::Result<bool> {
    if !log.stands()? {
        return Ok(false);
    }
    if log.flush(true).is_ok() {
        return Ok(true);
    }
    let database =
        Connection::open_with_flags_and_vfs(path, OpenFlags::SQLITE_OPEN_READ_WRITE, NAME)
            .and_then(|database| {
                database.busy_timeout(Duration::from_secs(10))?;
                // Only so that it has the log's index: `again` says whether what's in the log can still be read.
                let _ = database.query_row("SELECT COUNT(*) FROM sqlite_schema", [], |_| Ok(()));
                Ok(database)
            })
            .map_err(io::Error::other)?;
    let file = file(&database).map_err(io::Error::other)?;
    // SAFETY: SQLite's own methods, on its own open file, and locks of this connection, which holds none of them now.
    unsafe {
        let own = &*(*ours(file)).own;
        let lock = own.xShmLock.expect("it locks");
        // The log can't begin anew while this holds a reader's lock, and nobody writes to it with the other one. That one may be with a
        // connection of this process: it writes next, and does what is left (`Log::again`). Where saves go on, none waits for this.
        let turn = log.turn.lock().unwrap_or_else(PoisonError::into_inner);
        let alone = !log.is_waited_for()
            && lock(
                file,
                WRITES,
                1,
                ffi::SQLITE_SHM_LOCK | ffi::SQLITE_SHM_EXCLUSIVE,
            ) == ffi::SQLITE_OK;
        let turn = alone.then_some(turn);
        let (which, how) = match alone {
            true => (WRITES, ffi::SQLITE_SHM_EXCLUSIVE),
            false => (READS, ffi::SQLITE_SHM_SHARED),
        };
        // A reader that begins takes that one alone for a moment.
        let take = |which, how| {
            (0..10_000).any(|_| {
                let taken = lock(file, which, 1, ffi::SQLITE_SHM_LOCK | how) == ffi::SQLITE_OK;
                taken || {
                    std::thread::yield_now();
                    false
                }
            })
        };
        if !alone && !take(which, how) {
            return Err(io::Error::other("another program has the database"));
        }
        let done = match index(file) {
            // All is in the database.
            Some(index) if log.is_another(&index) || index.copied >= index.pages => {
                match take(COPIES, ffi::SQLITE_SHM_EXCLUSIVE) {
                    true => {
                        let flushed = sync(file, ffi::SQLITE_SYNC_FULL);
                        let gives = ffi::SQLITE_SHM_UNLOCK | ffi::SQLITE_SHM_EXCLUSIVE;
                        lock(file, COPIES, 1, gives);
                        said(flushed).map_err(io::Error::other)
                    }
                    false => Err(io::Error::other("a checkpoint is under way")),
                }
            }
            Some(index) => log.again(&index, alone),
            None => Err(io::Error::other("the log's index can't be read")),
        };
        lock(file, which, 1, ffi::SQLITE_SHM_UNLOCK | how);
        drop(turn);
        done.map(|()| true)
    }
}

// How many flushes of a log this thread made, and how many it left out.
#[cfg(all(test, unix))]
thread_local!(pub(super) static FLUSHES: std::cell::RefCell<[u32; 2]> = const { std::cell::RefCell::new([0; 2]) });

/// From now on `durable` says what the disk refuses of `database`, which only reads so far (`Durable::refused`).
pub fn watched_by(database: &Connection, durable: &Durable) -> rusqlite::Result<()> {
    durable.of(log_of(database)?);
    Ok(())
}

/// From now on `database` takes saves though the disk refused some, as long as those can still be written once more. They count as saved
/// only once all before them are on the disk (`Durable::wait`). Only one with which the log begins anew is refused: the disk has to have the
/// new header first, or a power loss could leave the old log before it. Not in an encrypted folder: a log that an earlier process left may be
/// written once more to its place, and a power loss could tear it.
pub fn goes_on(database: &Connection) -> rusqlite::Result<()> {
    // Its log is open once it was read.
    database.query_row("SELECT COUNT(*) FROM sqlite_schema", [], |_| Ok(()))?;
    if let Some(log) = log_of(database)? {
        // SAFETY: an open file of this module's.
        log.goes_on(unsafe { index(file(database)?) });
    }
    Ok(())
}

/// From now on `durable` flushes the commits of `database`, many at once, or none does if none need be flushed. SQLite only gives a
/// commit a block of its own to end in if it is to flush it (`synchronous=FULL`), so it's told to, and that flush is left out.
pub fn flushed_by(database: &Connection, durable: &Durable) -> rusqlite::Result<()> {
    let flushed = durable.flushes();
    // Its log is open once it was read.
    database.query_row("SELECT COUNT(*) FROM sqlite_schema", [], |_| Ok(()))?;
    durable.of(log_of(database)?);
    // SAFETY: this module opened the file.
    unsafe { (*ours(file(database)?)).flushed = flushed };
    database.execute_batch(match flushed {
        true => "PRAGMA synchronous=FULL",
        false => "PRAGMA synchronous=OFF",
    })
}

/// From now on `database` ends its saves as builds from before cl-1623 did, twice.
#[cfg(all(test, unix))]
pub(super) fn as_before(database: &Connection) {
    // SAFETY: this module opened the file, whose log is open.
    unsafe {
        let log = ours((*ours(file(database).unwrap())).log);
        (*log).methods.xSectorSize = (*(*log).own).xSectorSize;
    }
}

/// Gives back the lock on writing, if this connection has it and SQLite doesn't know.
unsafe fn release(file: *mut ffi::sqlite3_file) -> c_int {
    // SAFETY: SQLite's own method, which is there (`open_file`), for a lock of this connection.
    unsafe {
        if !std::mem::take(&mut (*ours(file)).kept) {
            return ffi::SQLITE_OK;
        }
        let lock = (*(*ours(file)).own).xShmLock.expect("it locks");
        let flags = ffi::SQLITE_SHM_UNLOCK | ffi::SQLITE_SHM_EXCLUSIVE;
        lock(file, WRITES, 1, flags)
    }
}

/// Another connection of this process keeps the index mapped, and with it a lock that isn't given back. SQLite has the whole database
/// locked here only as it closes the last, where it would delete the log's index with the log: the index goes though the log stays.
unsafe extern "C" fn unmap(file: *mut ffi::sqlite3_file, delete: c_int) -> c_int {
    // SAFETY: SQLite's own call, on its own methods, which are there (`open_file`); this question is answered with an `int`.
    unsafe {
        release(file);
        let mut held: c_int = 0;
        let ask = (*(*ours(file)).own).xFileControl.expect("a file answers");
        ask(file, ffi::SQLITE_FCNTL_LOCKSTATE, (&raw mut held).cast());
        let delete = c_int::from(delete != 0 || held == ffi::SQLITE_LOCK_EXCLUSIVE);
        (*(*ours(file)).own).xShmUnmap.expect("it unmaps")(file, delete)
    }
}

/// Keeps the lock on writing to `database`, in WAL mode, until `let_go` or its connection's end: SQLite gives it back after each
/// transaction. Others read the database as ever meanwhile, and none can write to it. Busy if another writes now.
pub fn keep(database: &Connection) -> rusqlite::Result<()> {
    // SAFETY: this module opened the file.
    unsafe {
        let file = ours(file(database)?);
        if (*file).kept {
            return Ok(());
        }
        (*file).keeps = true;
    }
    let taken = database.execute_batch("BEGIN IMMEDIATE; COMMIT");
    if taken.is_err() {
        let_go(database)?;
    }
    taken
}

/// Others may write to `database` again.
pub fn let_go(database: &Connection) -> rusqlite::Result<()> {
    // SAFETY: this module opened the file.
    let released = unsafe {
        let file = file(database)?;
        (*ours(file)).keeps = false;
        release(file)
    };
    said(released)
}

/// The file `database` has open (`open`).
fn file(database: &Connection) -> rusqlite::Result<*mut ffi::sqlite3_file> {
    let mut file: *mut ffi::sqlite3_file = ptr::null_mut();
    let (what, into) = (ffi::SQLITE_FCNTL_FILE_POINTER, (&raw mut file).cast());
    // SAFETY: an open connection, which answers this with a pointer.
    said(unsafe { ffi::sqlite3_file_control(database.handle(), c"main".as_ptr(), what, into) })?;
    Ok(file)
}

/// Fills `to` from a file, with zeros past its end.
unsafe fn get(file: *mut ffi::sqlite3_file, to: &mut [u8], at: i64) -> c_int {
    // SAFETY: SQLite's own method, on its own open file, with a buffer as long as it's told.
    unsafe {
        let read = (*(*ours(file)).own).xRead.expect("a file reads");
        match read(file, to.as_mut_ptr().cast(), to.len() as c_int, at) {
            ffi::SQLITE_IOERR_SHORT_READ => ffi::SQLITE_OK,
            done => done,
        }
    }
}

/// A checkpoint begins or ends.
unsafe extern "C" fn control(
    file: *mut ffi::sqlite3_file,
    what: c_int,
    with: *mut c_void,
) -> c_int {
    // SAFETY: SQLite's own call, on its own method.
    unsafe {
        match what {
            ffi::SQLITE_FCNTL_CKPT_START => (*ours(file)).copies = Copies::Unknown,
            ffi::SQLITE_FCNTL_CKPT_DONE => (*ours(file)).copies = Copies::Not,
            _ => {}
        }
        (*(*ours(file)).own).xFileControl.expect("a file answers")(file, what, with)
    }
}

/// A read of a database. As it opens one, SQLite asks for how it begins, only to know how large its pages are, and needs no answer: it goes
/// by the first page as it reads that, which may be in the log. A checkpoint may be writing the block as the power goes, and in an encrypted
/// folder that error would keep the project shut (cl-1623).
unsafe extern "C" fn begins(
    file: *mut ffi::sqlite3_file,
    to: *mut c_void,
    amount: c_int,
    at: ffi::sqlite3_int64,
) -> c_int {
    // SAFETY: SQLite's own call, on its own method, with room for `amount`.
    unsafe {
        let read = (*(*ours(file)).own).xRead.expect("a file reads")(file, to, amount, at);
        if read == ffi::SQLITE_OK || (at, amount) != (0, 100) {
            return read;
        }
        ptr::write_bytes(to.cast::<u8>(), 0, amount as usize);
        ffi::SQLITE_IOERR_SHORT_READ
    }
}

/// A write to a database. A checkpoint copies the log's pages in their order in the database, and ends at one it can't read. The last
/// save would then be there in part, and the log may lose the rest of it: nothing is copied unless all of the log is as it was written.
/// If it isn't, no more is saved to it: whoever opens it next reads it only up to there.
unsafe extern "C" fn copy(
    file: *mut ffi::sqlite3_file,
    from: *const c_void,
    amount: c_int,
    at: i64,
) -> c_int {
    // SAFETY: SQLite's own call, on its own method. A checkpoint has the log open.
    unsafe {
        if (*ours(file)).copies == Copies::Unknown {
            let log = (*ours(file)).log;
            // A writer is just between the two copies of the index's header, or died there: that says nothing of the log. Nothing is copied
            // now, and no save refused. The next checkpoint copies it, and has the index made anew if nobody writes it. Not `SQLITE_BUSY`:
            // SQLite makes a checkpoint that ends with that one a success, and the last to close the database then empties the log.
            let Some(index) = index(file) else {
                return ffi::SQLITE_BUSY_RECOVERY;
            };
            if !whole(log, &index) {
                let why = io::Error::other("a part of it isn't on the disk as it was written");
                (*ours(log)).shared.as_ref().expect("a log").refuse(why);
                return ffi::SQLITE_IOERR_READ;
            }
            (*ours(file)).copies = Copies::Whole;
        }
        #[cfg(all(test, unix))]
        if let Some(log) = shared(file) {
            super::log::tests::copied(log, at as u64..at as u64 + amount as u64);
        }
        (*(*ours(file)).own).xWrite.expect("a file writes")(file, from, amount, at)
    }
}

/// A flush of a database. A checkpoint makes one only if it copied the last page of the log. If it didn't get that far, its pages count as
/// copied all the same, and the next one's flush answers for them too. The one after that says nothing of what the disk refused (`log`), so
/// all is copied again.
unsafe extern "C" fn sync(file: *mut ffi::sqlite3_file, how: c_int) -> c_int {
    // SAFETY: SQLite's own call, on its own method. With a log open that is a checkpoint's, or `settle`'s, and its lock (`COPIES`) lets
    // nobody else write this word.
    unsafe {
        let flushed = (*(*ours(file)).own).xSync.expect("a file is flushed")(file, how);
        #[cfg(all(test, unix))]
        let flushed = match shared(file).is_none_or(super::log::tests::kept) {
            true => flushed,
            false => ffi::SQLITE_IOERR_FSYNC,
        };
        if flushed != ffi::SQLITE_OK
            && !(*ours(file)).log.is_null()
            && let Some(words) = words(file)
        {
            words[COPIED].store(0, Ordering::SeqCst);
        }
        flushed
    }
}

/// A write to a log. The room it needs is taken first: a write into room there is isn't cut short by a full disk.
unsafe extern "C" fn write(
    file: *mut ffi::sqlite3_file,
    from: *const c_void,
    amount: c_int,
    at: i64,
) -> c_int {
    // SAFETY: SQLite's own call, on its own methods.
    unsafe {
        let log = ours(file);
        let shared = (*log).shared.clone().expect("a log");
        let database = (*log).database;
        let begins = std::mem::take(&mut (*ours(database)).begins);
        if shared.writes(at as u64, index(database), begins).is_err() {
            return ffi::SQLITE_IOERR_WRITE;
        }
        // Not where the last one ended: the log has begun anew, and may have been cut short in between.
        if at != (*log).next {
            (*log).room = 0;
        }
        if (*log).next < 0 {
            clear(file, at);
        }
        let end = at + i64::from(amount);
        (*log).next = end;
        if end > (*log).room {
            let grown = grow(file, end);
            if grown != ffi::SQLITE_OK {
                return grown;
            }
        }
        let written = (*(*log).own).xWrite.expect("a file writes")(file, from, amount, at);
        let bytes = slice::from_raw_parts(from.cast::<u8>(), amount as usize);
        shared.wrote(bytes, at as u64, (*log).room as u64);
        written
    }
}

/// SQLite asks as it ends a commit that is to be flushed, and writes the last page again until the log reaches a multiple of this: here it is
/// there `torn::ENDS` times. An earlier build wrote it once or twice, so by that a log shows that nothing in it was reported as saved before
/// a flush of all before it took it to the disk (`log`).
unsafe extern "C" fn ends(file: *mut ffi::sqlite3_file) -> c_int {
    // SAFETY: SQLite's own call, on its own methods.
    unsafe {
        let log = ours(file);
        let page = (*log).shared.as_ref().expect("a log").page() + 24;
        // The commit's last write may have been its last page's header.
        let end = 32
            + ((*log).next as u64)
                .saturating_sub(32)
                .next_multiple_of(page);
        let till = end + (torn::ENDS as u64 - 1) * page;
        // The most that SQLite takes is 65536.
        let parts = till.div_ceil(65536);
        let each = till / parts;
        if (parts - 1) * each < end && end + (torn::ENDS as u64 - 2) * page < parts * each {
            return each as c_int;
        }
        (*(*log).own).xSectorSize.expect("a file has sectors")(file)
    }
}

/// Behind where a connection first writes to a log, nothing it holds counts. A block there that a power loss tore couldn't be written in
/// part, so it is written whole first.
unsafe fn clear(file: *mut ffi::sqlite3_file, at: i64) {
    let (mut size, mut block) = (0, [0; BLOCK as usize]);
    // SAFETY: SQLite's own methods, on its own file, with a buffer as long as they are told.
    unsafe {
        let own = &*(*ours(file)).own;
        own.xFileSize.expect("a file has a size")(file, &raw mut size);
        for at in ((at + BLOCK - 1) / BLOCK * BLOCK..size).step_by(BLOCK as usize) {
            if get(file, &mut block, at) != ffi::SQLITE_OK {
                block.fill(0);
                own.xWrite.expect("a file writes")(file, block.as_ptr().cast(), BLOCK as c_int, at);
            }
        }
    }
}

/// Makes a log reach `end`, and more if there's room, by zeros up to the end of a block, which no reader takes for a commit; or
/// leaves it as it was. What it held is neither cut nor written again, but for the one block that `put_back` is for.
unsafe fn grow(file: *mut ffi::sqlite3_file, end: i64) -> c_int {
    // SAFETY: SQLite's own methods, on its own file, with buffers as long as they are told.
    unsafe {
        let log = ours(file);
        let own = &*(*log).own;
        let mut size = 0;
        let sized = own.xFileSize.expect("a file has a size")(file, &raw mut size);
        if sized != ffi::SQLITE_OK {
            return sized;
        }
        (*log).room = size;
        if end <= size {
            return ffi::SQLITE_OK;
        }
        // A log not grown here may end within a block, with the last commit's end in it.
        let begin = size / BLOCK * BLOCK;
        let ending = || {
            let mut bytes = vec![0u8; (size - begin) as usize];
            let (to, amount) = (bytes.as_mut_ptr().cast(), bytes.len() as c_int);
            let read = own.xRead.expect("a file reads");
            match amount {
                0 => Ok(bytes),
                _ => match read(file, to, amount, begin) {
                    ffi::SQLITE_OK => Ok(bytes),
                    failed => Err(failed),
                },
            }
        };
        let held = match ending() {
            Ok(held) => held,
            Err(failed) => return failed,
        };
        let least = (end + BLOCK - 1) / BLOCK * BLOCK;
        let mut grown = ffi::SQLITE_FULL;
        for room in [least.max(begin + STEP), least] {
            let zeros = vec![0u8; (room - size) as usize];
            let (from, amount) = (zeros.as_ptr().cast(), zeros.len() as c_int);
            grown = own.xWrite.expect("a file writes")(file, from, amount, size);
            if grown == ffi::SQLITE_OK {
                (*log).room = room;
                break;
            }
            let mut undone = own.xTruncate.expect("a file is cut")(file, size);
            if ending().as_ref() != Ok(&held) {
                undone = put_back(file, begin, &held);
            }
            if undone != ffi::SQLITE_OK {
                break;
            }
        }
        grown
    }
}

/// Writes the log's last block again, which holds `bytes`. An encrypted block is only written whole, so a write after them that was
/// cut short took them along.
unsafe fn put_back(file: *mut ffi::sqlite3_file, begin: i64, bytes: &[u8]) -> c_int {
    // SAFETY: SQLite's own methods, on its own file, with a buffer as long as they are told.
    unsafe {
        let own = &*(*ours(file)).own;
        let mut done = own.xTruncate.expect("a file is cut")(file, begin);
        if done == ffi::SQLITE_OK {
            let (from, amount) = (bytes.as_ptr().cast(), bytes.len() as c_int);
            done = own.xWrite.expect("a file writes")(file, from, amount, begin);
        }
        if done == ffi::SQLITE_OK {
            done = own.xSync.expect("a file is flushed")(file, ffi::SQLITE_SYNC_NORMAL);
        }
        done
    }
}
