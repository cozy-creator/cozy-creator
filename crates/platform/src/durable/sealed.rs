//! A project's SQLite databases, on a folder that may be encrypted (cl-1527). The encrypted folder's provider checks each 4 KiB
//! block as a whole. One only partly written, by a full disk or a power loss, can't be read at all, nor written in part, where a
//! plain disk gives back a mix of old and new. SQLite's log is made for such a mix, which its checksums leave out, and not for a
//! read that fails: it refuses the whole database, though all before that block is there.
//!
//! So a full disk leaves no such block (`open`), and a database that has one all the same is put right by whoever owns it: they
//! close it once it says so (`failed`), and `mend` it.
#![allow(unsafe_code)]
use rusqlite::{Connection, OpenFlags, ffi};
use std::{
    collections::HashSet,
    ffi::{CStr, c_char, c_int, c_void},
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    ptr,
    sync::{LazyLock, Mutex, MutexGuard, PoisonError},
    time::{SystemTime, UNIX_EPOCH},
};

const BLOCK: usize = 4096;
/// How much room a log takes at a time.
const STEP: i64 = 16 * BLOCK as i64;
const LOG: &str = "-wal";
const KEPT: &str = "-wal.damaged-";
const MENDED: &str = "-wal.mended";

/// Opens the database at `path` with SQLite's own file access but for its log, which takes the room it needs before it is written.
pub fn open(path: &Path, flags: OpenFlags) -> rusqlite::Result<Connection> {
    LazyLock::force(&FILES);
    Connection::open_with_flags_and_vfs(path, flags, NAME)
}

/// Whether the database at `path` has a log, or an index of it, that couldn't be read or written in this process since it was last
/// mended.
pub fn failed(path: &Path) -> bool {
    let failed = failures();
    !failed.is_empty() && failed.contains(&key(path))
}

static FAILED: LazyLock<Mutex<HashSet<Vec<u8>>>> = LazyLock::new(Mutex::default);

fn failures() -> MutexGuard<'static, HashSet<Vec<u8>>> {
    FAILED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// As SQLite names the database: by its real path.
fn key(path: &Path) -> Vec<u8> {
    super::canonical(path)
        .unwrap_or_else(|_| path.to_owned())
        .into_os_string()
        .into_encoded_bytes()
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
                methods.xRead = Some(read);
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
            });
            (*file).pMethods = &raw const (*ours(file)).methods;
        }
        opened
    }
}

/// Notes that the file at `file`, a log or a database whose log's index it is, couldn't be read or written.
unsafe fn note(file: *mut ffi::sqlite3_file) {
    // SAFETY: SQLite keeps the name until the file is closed.
    let name = unsafe { CStr::from_ptr((*ours(file)).name) }.to_bytes();
    failures().insert(name.strip_suffix(LOG.as_bytes()).unwrap_or(name).to_owned());
}

unsafe extern "C" fn read(
    file: *mut ffi::sqlite3_file,
    to: *mut c_void,
    amount: c_int,
    at: i64,
) -> c_int {
    // SAFETY: SQLite's own call, on its own method.
    unsafe {
        let done = (*(*ours(file)).own).xRead.expect("a file reads")(file, to, amount, at);
        if done != ffi::SQLITE_OK && done != ffi::SQLITE_IOERR_SHORT_READ {
            note(file);
        }
        done
    }
}

unsafe extern "C" fn index(
    file: *mut ffi::sqlite3_file,
    region: c_int,
    size: c_int,
    extend: c_int,
    out: *mut *mut c_void,
) -> c_int {
    // SAFETY: SQLite's own call, on its own method, which is there (`open_file`).
    unsafe {
        let done = (*(*ours(file)).own).xShmMap.expect("it maps")(file, region, size, extend, out);
        if done & 0xff == ffi::SQLITE_IOERR {
            note(file);
        }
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
        let done = (*(*log).own).xWrite.expect("a file writes")(file, from, amount, at);
        if done != ffi::SQLITE_OK {
            note(file);
        }
        done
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
        let block = BLOCK as i64;
        let begin = size / block * block;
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
            Err(failed) => {
                note(file);
                return failed;
            }
        };
        let least = (end + block - 1) / block * block;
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
                note(file);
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

fn beside(database: &Path, suffix: &str) -> PathBuf {
    let mut name = database.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

/// A database that nothing else has open, in this process or another, nor can open until this is dropped.
struct Alone {
    file: *mut ffi::sqlite3_file,
    _open: Connection,
}

impl Alone {
    /// Takes the lock by which SQLite itself knows that it closes a database's last connection: each one that uses a log holds a
    /// shared lock on the database until it is closed. `ResourceBusy` if there is one.
    fn with(database: &Path) -> io::Result<Self> {
        let held = open(database, OpenFlags::SQLITE_OPEN_READ_WRITE).map_err(io::Error::other)?;
        let mut file: *mut ffi::sqlite3_file = ptr::null_mut();
        // SAFETY: the connection is open and has used nothing yet, so its file has no lock but those taken here, in SQLite's order.
        unsafe {
            let found = ffi::sqlite3_file_control(
                held.handle(),
                c"main".as_ptr(),
                ffi::SQLITE_FCNTL_FILE_POINTER,
                (&raw mut file).cast(),
            );
            if found != ffi::SQLITE_OK || file.is_null() || (*file).pMethods.is_null() {
                return Err(io::Error::other("SQLite has no file for it"));
            }
            let alone = Self { file, _open: held };
            let lock = (*(*file).pMethods).xLock.expect("a database locks");
            for level in [ffi::SQLITE_LOCK_SHARED, ffi::SQLITE_LOCK_EXCLUSIVE] {
                match lock(file, level) {
                    ffi::SQLITE_OK => {}
                    ffi::SQLITE_BUSY => {
                        return Err(io::Error::new(
                            io::ErrorKind::ResourceBusy,
                            "another program has it open",
                        ));
                    }
                    code => return Err(io::Error::other(ffi::Error::new(code))),
                }
            }
            Ok(alone)
        }
    }

    /// Fills `to` from the database, on the file that is locked: closing another one on it would drop the lock.
    fn read(&self, to: &mut [u8], at: u64) -> bool {
        // SAFETY: the file is open, and `to` is as long as it's told.
        unsafe {
            let read = (*(*self.file).pMethods).xRead.expect("a file reads");
            read(
                self.file,
                to.as_mut_ptr().cast(),
                to.len() as c_int,
                at as i64,
            ) == ffi::SQLITE_OK
        }
    }
}

impl Drop for Alone {
    fn drop(&mut self) {
        // SAFETY: the file is open until the connection is dropped, after this.
        unsafe {
            let unlock = (*(*self.file).pMethods)
                .xUnlock
                .expect("a database unlocks");
            unlock(self.file, ffi::SQLITE_LOCK_NONE);
        }
    }
}

/// Makes `database` open again with all its log holds up to the last whole commit before a block that can't be read. That log is
/// kept beside it under a name of its own (`damaged`), and what can be read of it takes its place, with the rest of the commit cut
/// there where that is known (`rest`). The database itself is never written. The log it put aside. Changes nothing while anything
/// has the database open, and fails then if there is something to mend.
pub fn mend(database: &Path) -> io::Result<Option<PathBuf>> {
    let alone = match Alone::with(database) {
        Ok(alone) => alone,
        Err(error) if failed(database) || whole(&beside(database, LOG))?.is_some() => {
            return Err(error);
        }
        Err(_) => return Ok(None),
    };
    let (log, index, mended) = (
        beside(database, LOG),
        beside(database, "-shm"),
        beside(database, MENDED),
    );
    // Left by a mend that a crash cut off, before or after it had put the damaged log aside.
    if mended.try_exists()? {
        if log.try_exists()? {
            fs::remove_file(&mended)?
        } else {
            fs::rename(&mended, &log)?
        }
    }
    let whole = whole(&log)?;
    // Only says where the log's pages are, and SQLite makes it anew. A damaged one stops every open all the same.
    if (whole.is_some() || self::whole(&index)?.is_some()) && index.try_exists()? {
        fs::remove_file(&index)?;
    }
    let kept = whole
        .map(|whole| set_aside(&alone, database, whole))
        .transpose()?;
    failures().remove(&key(database));
    Ok(kept)
}

/// Puts the log of `database` aside, and the first `whole` bytes of it in its place.
fn set_aside(alone: &Alone, database: &Path, whole: u64) -> io::Result<PathBuf> {
    let (log, mended) = (beside(database, LOG), beside(database, MENDED));
    let mut beginning = File::create(&mended)?;
    io::copy(&mut File::open(&log)?.take(whole), &mut beginning)?;
    if let Ok(Some(rest)) = rest(alone, &log, whole) {
        // To the end of a block, as `grow` leaves a log.
        let end = whole as usize + rest.len();
        beginning.write_all(&rest)?;
        beginning.write_all(&vec![0; end.next_multiple_of(BLOCK) - end])?;
    }
    beginning.sync_all()?;
    drop(beginning);
    let at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis());
    let aside = beside(database, &format!("{KEPT}{at}"));
    fs::rename(&log, &aside)?;
    fs::rename(&mended, &log)?;
    super::sync_dir(database.parent().unwrap_or(Path::new("."))).map_err(io::Error::other)?;
    Ok(aside)
}

/// Whether `path` is a log `mend` put aside.
pub fn is_damaged(path: &Path) -> bool {
    let name = path.file_name().unwrap_or_default();
    name.to_string_lossy().contains(KEPT)
}

/// The bytes of the damaged log at `path`, with zeros for a block that can't be read.
pub fn salvaged(path: &Path) -> io::Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let mut bytes = vec![0; file.metadata()?.len() as usize];
    for (at, block) in bytes.chunks_mut(BLOCK).enumerate() {
        file.seek(SeekFrom::Start((at * BLOCK) as u64))?;
        if file.read_exact(block).is_err() {
            block.fill(0);
        }
    }
    Ok(bytes)
}

/// The damaged logs kept beside `database`.
pub fn damaged(database: &Path) -> Vec<PathBuf> {
    let name = format!(
        "{}{KEPT}",
        database.file_name().unwrap_or_default().to_string_lossy()
    );
    let entries = database
        .parent()
        .and_then(|dir| fs::read_dir(dir).ok())
        .into_iter()
        .flatten()
        .flatten();
    entries
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(&name))
        .map(|entry| entry.path())
        .collect()
}

/// How much of the file at `path` can be read, up to the first block that can't be; None if all can, or there's no such file.
fn whole(path: &Path) -> io::Result<Option<u64>> {
    let mut file = match File::open(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        opened => opened?,
    };
    let mut read = vec![0; 256 * BLOCK];
    let (mut at, mut most) = (0, read.len());
    loop {
        file.seek(SeekFrom::Start(at))?;
        match file.read(&mut read[..most]) {
            Ok(0) => return Ok(None),
            Ok(some) => at += some as u64,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            // A read of many blocks may fail for one of them.
            Err(_) if most > BLOCK => most = BLOCK,
            Err(_) => return Ok(Some(at - at % BLOCK as u64)),
        }
    }
}

const LOG_HEADER: u64 = 32;
const FRAME_HEADER: usize = 24;

/// What the log's first `whole` bytes lack of the page they end in, taken from the same page of the database, if the page's
/// checksum in the log says that it is just that. The block that broke is one two commits share: the end of the last whole one, and
/// the next, whose write failed. A checkpoint may have copied the last one into the database already. Without it in the log, the
/// pages before it there would hide some of what was copied, and not the rest.
fn rest(alone: &Alone, log: &Path, whole: u64) -> io::Result<Option<Vec<u8>>> {
    let word = |bytes: &[u8], at: usize| {
        u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
    };
    if whole <= LOG_HEADER {
        return Ok(None);
    }
    let mut log = File::open(log)?;
    let mut header = [0; LOG_HEADER as usize];
    log.read_exact(&mut header)?;
    // The least bit of the magic number: whether the checksums read the pages' words as big-endian.
    let big = word(&header, 0) & 1 == 1;
    let page = word(&header, 8) as usize;
    if !page.is_power_of_two() || !(512..=65536).contains(&page) {
        return Ok(None);
    }
    let frame = (FRAME_HEADER + page) as u64;
    let begins = LOG_HEADER + (whole - LOG_HEADER - 1) / frame * frame;
    let have = (whole - begins) as usize;
    if have < FRAME_HEADER || have as u64 == frame {
        return Ok(None);
    }
    // The checksum goes on from the one before it: the last frame's, or the log's own.
    let mut before = [0; 8];
    log.seek(SeekFrom::Start(if begins == LOG_HEADER {
        24
    } else {
        begins - frame + 16
    }))?;
    log.read_exact(&mut before)?;
    let mut bytes = vec![0; frame as usize];
    log.seek(SeekFrom::Start(begins))?;
    log.read_exact(&mut bytes[..have])?;
    let number = word(&bytes, 0);
    if number == 0 || bytes[8..16] != header[16..24] {
        return Ok(None);
    }
    let there = u64::from(number - 1) * page as u64 + (have - FRAME_HEADER) as u64;
    if !alone.read(&mut bytes[have..], there) {
        return Ok(None);
    }
    let (mut one, mut two) = (word(&before, 0), word(&before, 4));
    for pair in bytes[..8]
        .chunks_exact(8)
        .chain(bytes[FRAME_HEADER..].chunks_exact(8))
    {
        let read = |at: usize| {
            if big {
                word(pair, at)
            } else {
                word(pair, at).swap_bytes()
            }
        };
        one = one.wrapping_add(read(0)).wrapping_add(two);
        two = two.wrapping_add(read(4)).wrapping_add(one);
    }
    Ok(((one, two) == (word(&bytes, 16), word(&bytes, 20))).then(|| bytes.split_off(have)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(database: &Path) -> i64 {
        let open = open(database, OpenFlags::default()).unwrap();
        let sound: String = open
            .query_row("PRAGMA integrity_check", [], |row| row.get(0))
            .unwrap();
        assert_eq!(sound, "ok");
        open.query_row("SELECT COUNT(*) FROM saved", [], |row| row.get(0))
            .unwrap()
    }

    /// A log cut at any block opens with each commit that was whole before it, and with what a checkpoint had copied into the
    /// database, even where the block that broke holds the end of the last commit copied.
    #[test]
    fn a_log_cut_at_any_block_opens_with_the_commits_before_it() {
        let dir = tempfile::tempdir().unwrap();
        let (from, to) = (dir.path().join("from.db"), dir.path().join("to.db"));
        let writer = open(&from, OpenFlags::default()).unwrap();
        writer.execute_batch("PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE saved(n INTEGER PRIMARY KEY, what TEXT)").unwrap();
        // Where the log's last commit ends: the first frame past it is none of its own.
        let end = || {
            let frames: u32 = writer
                .query_row("PRAGMA wal_checkpoint(NOOP)", [], |row| row.get(1))
                .unwrap();
            u64::from(frames) * 4120 + 32
        };
        let mut ends = vec![end()];
        let mut copied = 0;
        // Its read keeps the log from beginning anew once all of it is copied.
        let reader = open(&from, OpenFlags::default()).unwrap();
        for n in 1..=40 {
            writer
                .execute(
                    "INSERT INTO saved VALUES (?1, ?2)",
                    (n, "x".repeat(n as usize * 397 % 9000)),
                )
                .unwrap();
            ends.push(end());
            if n == 25 {
                reader
                    .execute_batch("BEGIN; SELECT COUNT(*) FROM saved")
                    .unwrap();
                let busy: i64 = writer
                    .query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |row| row.get(0))
                    .unwrap();
                assert_eq!(busy, 0);
                copied = n;
            }
        }
        assert!(ends.is_sorted());
        let log = fs::read(beside(&from, LOG)).unwrap();
        let shared = ends[copied as usize] / BLOCK as u64 * BLOCK as u64;
        for whole in (shared..log.len() as u64).step_by(BLOCK) {
            fs::copy(&from, &to).unwrap();
            fs::write(beside(&to, LOG), &log).unwrap();
            let _ = fs::remove_file(beside(&to, "-shm"));
            let aside = set_aside(&Alone::with(&to).unwrap(), &to, whole).unwrap();
            assert_eq!(fs::read(&aside).unwrap(), log);
            let before = |until: u64| {
                (ends.iter().filter(|end| **end <= until).count() as i64 - 1).max(copied)
            };
            // The page the cut is in may be whole again too, where the database holds the rest of it.
            let page = (whole - 32).div_ceil(4120) * 4120 + 32;
            let found = rows(&to);
            assert!(
                [before(whole), before(page)].contains(&found),
                "{found} rows of a log cut at {whole}"
            );
            fs::remove_file(aside).unwrap();
        }
    }

    #[test]
    fn a_database_something_has_open_is_not_mended() {
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("a.db");
        let used = open(&database, OpenFlags::default()).unwrap();
        used.execute_batch("PRAGMA journal_mode=WAL; CREATE TABLE saved(n INTEGER PRIMARY KEY)")
            .unwrap();
        assert!(mend(&database).unwrap().is_none());
        failures().insert(key(&database));
        let refused = mend(&database).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::ResourceBusy);
        assert!(failed(&database) && beside(&database, "-shm").exists());
        drop(used);
        assert!(mend(&database).unwrap().is_none() && !failed(&database));
        assert_eq!(rows(&database), 0);
    }
}
