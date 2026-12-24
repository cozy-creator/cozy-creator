//! A project's SQLite databases, in a folder that may be encrypted (cl-1527). The encrypted folder's provider checks each 4 KiB
//! block as a whole. One only partly written, by a full disk or a power loss, can't be read at all, nor written in part, where a
//! plain disk gives back a mix of old and new. SQLite's log is made for such a mix, which its checksums leave out, and not for a
//! read that fails: it refuses the whole database. So here a full disk leaves no such block in a log.
#![allow(unsafe_code)]
use rusqlite::{Connection, ErrorCode, OpenFlags, ffi};
use std::{
    ffi::{CStr, OsString, c_char, c_int, c_void},
    fs,
    path::Path,
    ptr,
    sync::LazyLock,
};

const BLOCK: i64 = 4096;
/// How much room a log takes at a time.
const STEP: i64 = 16 * BLOCK;

/// Opens the database at `path` with SQLite's own file access, but for its log, which takes the room it needs before it is written,
/// and that log's index, which is made anew if it broke.
pub fn open(path: &Path, flags: OpenFlags) -> rusqlite::Result<Connection> {
    LazyLock::force(&FILES);
    let open = |flags| Connection::open_with_flags_and_vfs(path, flags, NAME);
    // The first read is what meets a broken index.
    let broken = |database: &Connection| {
        let read = database.query_row("SELECT COUNT(*) FROM sqlite_schema", [], |_| Ok(()));
        read.is_err_and(|error| error.sqlite_error_code() == Some(ErrorCode::SystemIoFailure))
    };
    let database = open(flags)?;
    // Only a connection that may write can lock the database for itself to make the index anew (`index`).
    if flags.contains(OpenFlags::SQLITE_OPEN_READ_ONLY) && broken(&database) {
        drop(database);
        broken(&open(OpenFlags::SQLITE_OPEN_READ_WRITE)?);
        return open(flags);
    }
    Ok(database)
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

/// What a log, or a database for the sake of its log's index, has behind SQLite's own file.
struct Ours {
    own: *const ffi::sqlite3_io_methods,
    methods: ffi::sqlite3_io_methods,
    name: *const c_char,
    /// Where the last write to a log ended, and how far the log reached then.
    next: i64,
    room: i64,
    /// Whether a database's index was asked for before.
    mapped: bool,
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
            if log {
                methods.xWrite = Some(write);
            } else if methods.xShmMap.is_some() {
                methods.xShmMap = Some(index);
            }
            ours(file).write(Ours {
                own,
                methods,
                name,
                next: -1,
                room: 0,
                mapped: false,
            });
            (*file).pMethods = &raw const (*ours(file)).methods;
        }
        opened
    }
}

/// Maps a part of a log's index, which only says where the log's pages are. A full disk or a power loss may leave one that SQLite
/// can't even empty, and then nothing opens the database: it is made anew, if nothing else has the database open.
unsafe extern "C" fn index(
    file: *mut ffi::sqlite3_file,
    region: c_int,
    size: c_int,
    extend: c_int,
    out: *mut *mut c_void,
) -> c_int {
    // SAFETY: SQLite's own call, on its own methods, which are there (`open_file`). Unmapping the index lets go of this connection's
    // locks on it, and SQLite wouldn't know. So that is only done at the connection's first call: `xShmLock` refuses every lock before
    // it. Later calls may hold one: SQLite extends the index under its write lock.
    unsafe {
        let own = &*(*ours(file)).own;
        let map = own.xShmMap.expect("it maps");
        let first = !std::mem::replace(&mut (*ours(file)).mapped, true);
        let mut done = map(file, region, size, extend, out);
        if !first || extend != 0 || done & 0xff != ffi::SQLITE_IOERR {
            return done;
        }
        let mut level = ffi::SQLITE_LOCK_NONE;
        let asked = (&raw mut level).cast();
        own.xFileControl.expect("a file answers")(file, ffi::SQLITE_FCNTL_LOCKSTATE, asked);
        if level != ffi::SQLITE_LOCK_SHARED {
            return done;
        }
        // The lock by which SQLite knows that it closes a database's last connection, and so may delete its log and index: each one
        // that uses them holds a shared lock on the database until it is closed.
        if own.xLock.expect("a file locks")(file, ffi::SQLITE_LOCK_EXCLUSIVE) == ffi::SQLITE_OK {
            own.xShmUnmap.expect("it unmaps")(file, 0);
            let database = CStr::from_ptr((*ours(file)).name).to_bytes();
            let mut index = OsString::from_encoded_bytes_unchecked(database.to_owned());
            index.push("-shm");
            if fs::remove_file(index).is_ok() {
                done = map(file, region, size, extend, out);
            }
        }
        own.xUnlock.expect("a file unlocks")(file, level);
        done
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
