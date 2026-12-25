//! A project's SQLite databases, in a folder that may be encrypted (cl-1527). The encrypted folder's provider checks each 4 KiB
//! block as a whole. One only partly written, by a full disk or a power loss, can't be read at all, nor written in part, where a
//! plain disk gives back a mix of old and new. SQLite's log is made for such a mix, which its checksums leave out, and not for a
//! read that fails: it refuses the whole database. So here a full disk leaves no such block in a log, and a log whose last save has
//! one all the same is put right before SQLite reads it (`torn`, cl-1535).
#![allow(unsafe_code)]
use super::{Durable, torn};
use rusqlite::{Connection, ErrorCode, FileControl, OpenFlags, ffi};
use std::{
    ffi::{CStr, c_int, c_void},
    path::Path,
    ptr,
    sync::LazyLock,
    time::Duration,
};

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
pub fn open(path: &Path, flags: OpenFlags, wait: Duration) -> rusqlite::Result<Connection> {
    let open = |flags| {
        LazyLock::force(&FILES);
        let database = Connection::open_with_flags_and_vfs(path, flags, NAME)?;
        database.busy_timeout(wait)?;
        database.file_control(None::<&str>, FileControl::PersistWal(&mut 1))?;
        // With any limit the last close empties the log. This one never cuts it before that.
        database.query_row(&format!("PRAGMA journal_size_limit = {}", i64::MAX), [], |_| Ok(()))?;
        Ok(database)
    };
    let database: Connection = open(flags)?;
    let read = database.query_row("SELECT COUNT(*) FROM sqlite_schema", [], |_| Ok(()));
    match read.map_err(|error| (error.sqlite_error_code(), error)) {
        Err((Some(ErrorCode::SystemIoFailure), _)) => {
            drop(database);
            torn::mend(
                &Alone::with(open(OpenFlags::SQLITE_OPEN_READ_WRITE)?)?,
                path,
            )?;
            open(flags)
        }
        Err((Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked), error)) => Err(error),
        // What else is wrong, the caller's first use says.
        _ => Ok(database),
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
    /// Of a log: its database, which the same connection has open.
    database: *mut ffi::sqlite3_file,
    /// Of a database: its log, and what is known of it as it is copied from.
    log: *mut ffi::sqlite3_file,
    copies: Copies,
    /// Of a database: whether the lock on writing stays with this connection once SQLite gives it back (`keep`), and whether that is
    /// so now.
    keeps: bool,
    kept: bool,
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
            let mut database = ptr::null_mut();
            if log {
                methods.xWrite = Some(write);
                methods.xSync = Some(flush);
                database = ffi::sqlite3_database_file_object(name);
                (*ours(database)).log = file;
            } else {
                if methods.xShmMap.is_some() {
                    methods.xShmLock = Some(lock);
                    methods.xShmUnmap = Some(unmap);
                }
                methods.xFileControl = Some(control);
                methods.xWrite = Some(copy);
                // A write cut short breaks its whole block, not only the bytes that it writes. Told so, SQLite writes the last page of
                // a flushed commit once more if it ends within a block. The next commit begins in the block that this copy ends in,
                // which holds nothing that is only there.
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
                log: ptr::null_mut(),
                copies: Copies::Not,
                keeps: false,
                kept: false,
                flushed: false,
            });
            (*file).pMethods = &raw const (*ours(file)).methods;
        }
        opened
    }
}

/// Whether every page that SQLite takes for one of the log can be read: up to the first whose checksum isn't that of all before it.
unsafe fn whole(log: *mut ffi::sqlite3_file) -> bool {
    let (mut size, mut header) = (0, [0; 32]);
    // SAFETY: SQLite's own methods, on its own open file.
    let read = |to: &mut [u8], at| unsafe { get(log, to, at) == ffi::SQLITE_OK };
    if !read(&mut header, 0) {
        return false;
    }
    // SAFETY: as above.
    unsafe { (*(*ours(log)).own).xFileSize.expect("a file has a size")(log, &raw mut size) };
    let word =
        |of: &[u8], at: usize| u32::from_be_bytes([of[at], of[at + 1], of[at + 2], of[at + 3]]);
    let mut sum = [word(&header, 24), word(&header, 28)];
    let mut page = vec![0; 24 + word(&header, 8) as usize];
    for at in (32..size).step_by(page.len()) {
        if !read(&mut page, at) {
            return false;
        }
        sum = torn::sum(&header, torn::sum(&header, sum, &page[..8]), &page[24..]);
        if page[8..16] != header[16..24] || sum != [word(&page, 16), word(&page, 20)] {
            break;
        }
    }
    true
}

/// The lock (`WAL_WRITE_LOCK`) that a connection takes to write to a log. SQLite asks for it alone.
const WRITES: c_int = 0;

unsafe extern "C" fn lock(
    file: *mut ffi::sqlite3_file,
    first: c_int,
    count: c_int,
    flags: c_int,
) -> c_int {
    // SAFETY: SQLite's own call, on its own method, which is there (`open_file`).
    unsafe {
        if first == WRITES && flags & ffi::SQLITE_SHM_EXCLUSIVE != 0 {
            if flags & ffi::SQLITE_SHM_UNLOCK != 0 && (*ours(file)).keeps {
                (*ours(file)).kept = true;
                return ffi::SQLITE_OK;
            }
            if std::mem::take(&mut (*ours(file)).kept) {
                return ffi::SQLITE_OK;
            }
        }
        (*(*ours(file)).own).xShmLock.expect("it locks")(file, first, count, flags)
    }
}

/// A flush of a log: as its header is written, before a checkpoint, or as a commit ends, which may be left to `flushed_by`. Those two
/// are asked for as `SQLITE_SYNC_FULL` then.
unsafe extern "C" fn flush(file: *mut ffi::sqlite3_file, how: c_int) -> c_int {
    // SAFETY: SQLite's own call, on its own method, and on the database that the log is of.
    unsafe {
        let left = (*ours((*ours(file)).database)).flushed && how & 0x0f == ffi::SQLITE_SYNC_NORMAL;
        #[cfg(all(test, unix))]
        FLUSHES.with(|all| all.borrow_mut()[usize::from(left)] += 1);
        match left {
            true => ffi::SQLITE_OK,
            false => (*(*ours(file)).own).xSync.expect("a file is flushed")(file, how),
        }
    }
}

// How many flushes of a log this thread made, and how many it left out.
#[cfg(all(test, unix))]
thread_local!(pub(super) static FLUSHES: std::cell::RefCell<[u32; 2]> = const { std::cell::RefCell::new([0; 2]) });

/// From now on `durable` flushes the commits of `database`, many at once, or none does if none need be flushed. SQLite only gives a
/// commit a block of its own to end in if it is to flush it (`synchronous=FULL`), so it's told to, and that flush is left out.
pub fn flushed_by(database: &Connection, durable: &Durable) -> rusqlite::Result<()> {
    let flushed = durable.flushes();
    // SAFETY: this module opened the file.
    unsafe { (*ours(file(database)?)).flushed = flushed };
    database.execute_batch(match flushed {
        true => "PRAGMA checkpoint_fullfsync=ON; PRAGMA synchronous=FULL",
        false => "PRAGMA synchronous=OFF",
    })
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

/// A write to a database. A checkpoint copies the log's pages in their order in the database, and ends at one it can't read. The last
/// save would then be there in part, and the log may lose the rest of it: nothing is copied unless all of the log can be read.
unsafe extern "C" fn copy(
    file: *mut ffi::sqlite3_file,
    from: *const c_void,
    amount: c_int,
    at: i64,
) -> c_int {
    // SAFETY: SQLite's own call, on its own method. A checkpoint has the log open.
    unsafe {
        if (*ours(file)).copies == Copies::Unknown {
            if !whole((*ours(file)).log) {
                return ffi::SQLITE_IOERR_READ;
            }
            (*ours(file)).copies = Copies::Whole;
        }
        (*(*ours(file)).own).xWrite.expect("a file writes")(file, from, amount, at)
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
        (*(*log).own).xWrite.expect("a file writes")(file, from, amount, at)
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
