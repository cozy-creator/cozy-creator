//! Files: atomic replacement and crash durability, a name's own inode, positional I/O, modes and
//! owners, space, and what the disk under a path is. `File::sync_all` is already the strongest
//! flush each OS has: `fsync`, `F_FULLFSYNC` on macOS, `FlushFileBuffers` on Windows. Windows has
//! no POSIX owner or mode: a store there keeps the profile's ACL, so modes and owners are accepted
//! and left to the filesystem's defaults, and a directory needs no sync (NTFS journals its entries).
use crate::{Error, Result};
use std::{
    fs::{self, File, Metadata, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

mod commits;
mod disk;
#[cfg(feature = "sqlite")]
mod log;
mod private;
mod sys;
#[cfg(feature = "sqlite")]
pub mod sealed;
#[cfg(feature = "sqlite")]
pub mod torn;
pub mod views;
#[cfg(feature = "sqlite")]
pub mod wal;

pub use commits::Durable;
pub use disk::{
    AlignedSlabBuf, DIRECT_SLAB_ALIGN, DirectSlabPool, DirectSlabReader, DiskClass, Filesystem,
    MAX_DIRECT_SLAB_BYTES, SlabReadBackend, SlabReadRequest, SlabReadStats, cached, cached_pages,
    cached_pages_each, cached_runs, dont_need, filesystem, open_direct, page_size,
    renames_after_data, uncached_runs, will_need,
};
pub use private::{create_private_new, make_private_dir, open_to_others, shut_to_others};

static TEMPS: AtomicU64 = AtomicU64::new(0);

/// Whether a rename over a file failed because another program holds it open: Windows only.
pub fn held(error: &io::Error) -> bool {
    sys::held(error)
}

/// Renames `from` over `to`. On Windows, a program holding `to` open with no delete sharing, as a
/// scanner or an editor does for a moment, refuses it, so it's tried for as long as a moment lasts.
pub fn rename_over(from: &Path, to: &Path) -> io::Result<()> {
    sys::rename_over(from, to)
}

/// Gives `from` the name `to`, which nothing has: whatever is there by then stays as it is, and it's `AlreadyExists`.
pub fn rename_new(from: &Path, to: &Path) -> io::Result<()> {
    sys::rename_new(from, to)
}

/// [`rename_new`] on a filesystem that can't rename so, by a second name for the file; or, where there are none, [`claim_and_rename`].
#[cfg(unix)]
fn link_new(from: &Path, to: &Path) -> io::Result<()> {
    // Over a network the answer may be lost, and the second asking then finds the name taken, by this very file.
    let is_there = || matches!((FileId::at(from), FileId::at(to)), (Ok(from), Ok(to)) if from == to);
    if let Err(why) = fs::hard_link(from, to)
        && !is_there()
    {
        return match why.kind() {
            io::ErrorKind::AlreadyExists => Err(why),
            _ => claim_and_rename(from, to),
        };
    }
    let _ = fs::remove_file(from);
    Ok(())
}

/// Takes the name first, which only one can, and renames `from` over that. A crash in between leaves an empty file.
#[cfg(unix)]
fn claim_and_rename(from: &Path, to: &Path) -> io::Result<()> {
    let taken = OpenOptions::new().write(true).create_new(true).open(to)?;
    fs::rename(from, to).inspect_err(|_| {
        // Another drive may be mounted there by now, and the name be a file of its own.
        if matches!((FileId::of(&taken), FileId::at(to)), (Ok(taken), Ok(there)) if taken == there) {
            let _ = fs::remove_file(to);
        }
    })
}

/// Puts a copy of the program `new` at `target`, with `target`'s permissions, also while `target`
/// runs: the running process keeps its old file. On Windows, where a running program's file can be
/// renamed but not removed, the old one moves aside to a unique `.<name>.<pid>.<n>.old` until a
/// later replacement prunes unlocked `.old` files; if placing the new file fails after moving
/// `target` aside, the original is rolled back so `target` is never left missing.
pub fn replace_program(target: &Path, new: &Path) -> io::Result<()> {
    replace_program_impl(target, new, false, sys::MOVE_ASIDE_ON_REPLACE, rename_over)
}

/// [`replace_program`] with `new` itself, already flushed (`sync_all`) and gone afterwards: copied only from another disk.
pub fn place_program(target: &Path, new: &Path) -> io::Result<()> {
    replace_program_impl(target, new, true, sys::MOVE_ASIDE_ON_REPLACE, rename_over)
}

fn replace_program_impl(
    target: &Path,
    new: &Path,
    moves: bool,
    move_aside: bool,
    place: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    let dir = target
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = target.file_name().unwrap_or_default().to_string_lossy();
    let pid = std::process::id();
    let (temp, temp_file) = loop {
        let n = TEMPS.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".{name}.{pid}.{n}.swap"));
        match create_new(&candidate) {
            Ok(file) => break (candidate, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    };
    let mut moved_aside: Option<PathBuf> = None;
    let placed = (|| {
        drop(temp_file);
        // A moved one isn't opened again: Windows refuses that while a program that just ran is still let go.
        if !(moves && rename_over(new, &temp).is_ok()) {
            let mut file = OpenOptions::new().write(true).open(&temp)?;
            io::copy(&mut File::open(new)?, &mut file)?;
            file.sync_all()?;
        }
        if let Ok(meta) = fs::metadata(target).or_else(|_| fs::metadata(new)) {
            fs::set_permissions(&temp, meta.permissions())?;
        }
        if move_aside {
            prune_old_programs(dir, &name);
            let aside = loop {
                let n = TEMPS.fetch_add(1, Ordering::Relaxed);
                let candidate = dir.join(format!(".{name}.{pid}.{n}.old"));
                if !candidate.exists() {
                    break candidate;
                }
            };
            match rename_over(target, &aside) {
                Ok(()) => moved_aside = Some(aside),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        place(&temp, target)
    })();
    if placed.is_err() {
        let _ = fs::remove_file(&temp);
        if let Some(aside) = moved_aside {
            let _ = rename_over(&aside, target);
        }
    }
    placed
}

/// Best-effort cleanup of stale unlocked `.<name>.*.old` files left by earlier Windows replacements.
/// Files still held open by a running process are skipped silently.
fn prune_old_programs(dir: &Path, name: &str) {
    let prefix = format!(".{name}.");
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let file_name = file_name.to_string_lossy();
        if file_name.starts_with(&prefix) && file_name.ends_with(".old") {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Replaces `path` with `bytes`: a reader sees the old file or the new one, never a part, and after
/// this returns a crash keeps the new one. `mode` is the Unix permission; Windows keeps the
/// profile's ACL, and has no directory to sync: the rename is atomic in NTFS's journal.
pub fn replace(path: &Path, bytes: &[u8], mode: u32) -> Result<()> {
    renamed(path, bytes, mode, Flush::Durable)?;
    sync_dir(
        path.parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )
}

/// As `replace`, but nothing is made to survive a crash: for a record of a live process, which a
/// crash makes stale anyway. It never waits on the disk's write-back.
pub fn swap(path: &Path, bytes: &[u8], mode: u32) -> Result<()> {
    renamed(path, bytes, mode, Flush::Not)
}

/// Puts the finished `part` at `at`, unless that's there: its name says what's in it, so it's the same. In an encrypted project a file that is
/// replaced can seem to be missing to whoever opens it just then. Not [`rename_new`]: where that takes the name first, with an empty file,
/// whoever looks would take that for the finished one.
pub fn put_once(part: tempfile::TempPath, at: &Path) -> io::Result<()> {
    match part.persist_noclobber(at) {
        Err(_) if fs::metadata(at).is_ok_and(|there| there.len() > 0) => Ok(()),
        // An empty one is what a power loss left. And without replacing there, an encrypted project needs hard links, which not every disk has.
        Err(not) => not.path.persist(at).map_err(|why| why.error),
        Ok(()) => Ok(()),
    }
}

enum Flush {
    Durable,
    Not,
}

/// Writes `bytes` beside `path` and renames them over it, flushed first as `flush` says.
fn renamed(path: &Path, bytes: &[u8], mode: u32, flush: Flush) -> Result<()> {
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let Some(name) = path.file_name() else {
        return Err(Error::io("replace", path)(
            io::ErrorKind::InvalidInput.into(),
        ));
    };
    let (temp, mut file) = loop {
        let n = TEMPS.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(format!(
            ".{}.{}.{n}.tmp",
            name.to_string_lossy(),
            std::process::id()
        ));
        match create_new(&temp) {
            Ok(file) => break (temp, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(Error::io("create", temp)(error)),
        }
    };
    let written = file
        .write_all(bytes)
        .and_then(|()| set_file_mode(&file, mode).map_err(io::Error::from))
        .and_then(|()| match flush {
            Flush::Durable => file.sync_all(),
            Flush::Not => Ok(()),
        })
        .map_err(Error::io("write", &temp));
    drop(file);
    let renamed =
        written.and_then(|()| rename_over(&temp, path).map_err(Error::io("rename", path)));
    if renamed.is_err() {
        let _ = fs::remove_file(&temp);
    }
    renamed
}

/// Writes `file`'s bytes to the disk and waits for those alone, so a name given it after can't
/// name what isn't there: on Linux not for a journal commit, which waits for every file's.
/// Elsewhere, and where the disk is behind FUSE or a network, a flush. `for_good` makes the file durable.
/// After a failure the file goes: another flush can succeed though its bytes aren't on the disk.
pub fn ordered(file: &File) -> io::Result<()> {
    sys::ordered(file)
}

/// Returns once `path`, a file or a folder with all in it, outlives a power loss as it is now: its bytes, its size, and the name it was
/// given last. After `ordered` none of that is sure yet. A busy disk can hold it for seconds: ext4's journal commits every process's data
/// at once. So nobody else may wait for whoever calls this.
pub fn for_good(path: &Path) -> io::Result<()> {
    if path.is_dir() {
        for entry in fs::read_dir(path)? {
            for_good(&entry?.path())?;
        }
    }
    sys::for_good(path)?;
    #[cfg(feature = "flush-watch")]
    commits::told(path, u64::MAX);
    Ok(())
}

/// Paces a bulk writer to the disk: each step it writes starts for the disk at once and is waited for, so little of it is ever unwritten.
/// ext4 commits its journal with every file's data in it, and all share the disk's queue: unpaced, a download leaves gigabytes for any fsync to
/// wait behind, a person's save too, and its own last flush takes as long. Linux only; elsewhere nothing.
/// Each waits for its own file only, as waiting takes the disk's word for what it waited for: a failure here is the only one there is.
/// The last flush succeeds, and what is kept of the file looks whole until it leaves memory.
#[derive(Default, Debug, PartialEq)]
pub struct Paced {
    /// Written, not yet started.
    open: Option<(u64, u64)>,
    /// Started, not yet waited for: the next step is written meanwhile.
    started: Option<(u64, u64)>,
    /// One of many that write at once (`one_of_many`).
    many: bool,
}

/// The steps that the disk has of all `Paced::one_of_many` now, and how many it may have: as many as it takes within `Turn::WAIT`. So a slow
/// disk has few of them before a person's save, and a fast or distant one enough to be kept busy.
/// 100 ms is measured (cl-1792): at 250 a save waits twice as long on a slow disk, and the download is no faster.
struct Turns {
    taken: usize,
    most: usize,
}

static TURNS: (std::sync::Mutex<Turns>, std::sync::Condvar) = (std::sync::Mutex::new(Turns { taken: 0, most: 8 }), std::sync::Condvar::new());

struct Turn(std::time::Instant);

impl Turn {
    const WAIT: std::time::Duration = std::time::Duration::from_millis(100);

    fn take() -> Self {
        let turns = TURNS.0.lock().unwrap_or_else(|e| e.into_inner());
        TURNS.1.wait_while(turns, |turns| turns.taken >= turns.most).unwrap_or_else(|e| e.into_inner()).taken += 1;
        Self(std::time::Instant::now())
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        let mut turns = TURNS.0.lock().unwrap_or_else(|e| e.into_inner());
        if self.0.elapsed() >= Self::WAIT {
            turns.most = (turns.most - 1).max(4);
        } else if turns.taken >= turns.most {
            turns.most += 1;
        }
        turns.taken -= 1;
        drop(turns);
        TURNS.1.notify_all();
    }
}

impl Paced {
    const STEP: u64 = 8 << 20;
    const STEP_OF_MANY: u64 = 1 << 20;

    /// For a download's requests, and nobody else: a write that hangs keeps its turn. Each waits for its steps at once, and takes turns with the others (`Turns`).
    pub fn one_of_many() -> Self {
        Self { many: true, ..Self::default() }
    }

    /// `len` bytes were just written to `file` at `offset`. Err: the disk refused some of what
    /// was written before, and nothing of `file` may be kept.
    pub fn wrote(&mut self, file: &File, offset: u64, len: u64) -> io::Result<()> {
        let start = match self.open {
            Some((start, end)) if end == offset => start,
            _ => {
                self.start(file)?;
                offset
            }
        };
        self.open = Some((start, offset + len));
        if offset + len - start >= if self.many { Self::STEP_OF_MANY } else { Self::STEP } {
            self.start(file)?;
        }
        Ok(())
    }

    /// Returns once the disk has all that was written: a writer that ends leaves nothing for others to wait behind.
    pub fn finish(&mut self, file: &File) -> io::Result<()> {
        self.start(file)?;
        self.started.take().map_or(Ok(()), |started| sys::wait_range(file, started))
    }

    fn start(&mut self, file: &File) -> io::Result<()> {
        let Some(open) = self.open.take() else { return Ok(()) };
        if self.many {
            let _turn = Turn::take();
            return sys::wait_range(file, open);
        }
        let before = self.started.replace(open);
        sys::pace_range(file, open, before)
    }
}

/// Makes the entries of `dir` (a create, rename or unlink in it) survive a crash.
pub fn sync_dir(dir: &Path) -> Result<()> {
    sys::sync_dir(dir)
}

/// Creates the folder `path` and the ones between it and `root`, never `root` itself: once that's gone, `NotFound`.
pub fn create_dir_below(root: &Path, path: &Path) -> io::Result<()> {
    let create = || match fs::create_dir(path) {
        Err(_) if path.is_dir() => Ok(()),
        created => created,
    };
    match create() {
        Err(error) if error.kind() == io::ErrorKind::NotFound => match path.parent() {
            Some(parent) if parent != root && parent.starts_with(root) => create_dir_below(root, parent).and_then(|()| create()),
            _ => Err(error),
        },
        created => created,
    }
}

/// A handle on the directory `path`, held to keep naming it (Linux reaches a directory through its
/// descriptor). Windows opens a directory only with backup semantics.
pub fn open_dir(path: &Path) -> Result<File> {
    sys::open_dir(path).map_err(Error::io("open directory", path))
}

/// The current NT device behind a Windows drive root, independent of its reusable letter.
#[cfg(windows)]
pub fn drive_identity(path: &Path) -> Result<Option<String>> {
    sys::drive_identity(path)
}

/// Creates `path` (and its parents) and makes it private to this user: 0700 on Unix; on Windows
/// the profile's ACL already is.
pub fn private_dir(path: &Path) -> Result<()> {
    fs::create_dir_all(path).map_err(Error::io("create directory", path))?;
    sys::protect_private_dir(path)
}

/// This user's own private folder in `/tmp`, made if it isn't there. One that is a link, or another user's, is refused.
#[cfg(unix)]
pub fn own_tmp() -> Result<PathBuf> {
    let uid = crate::process::effective_uid();
    own_dir(PathBuf::from(format!("/tmp/cozy-vault-{uid}")), uid)
}
#[cfg(unix)]
fn own_dir(dir: PathBuf, uid: u32) -> Result<PathBuf> {
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _};
    match fs::DirBuilder::new().mode(0o700).create(&dir) {
        Err(e) if e.kind() != io::ErrorKind::AlreadyExists => return Err(Error::io("create directory", &dir)(e)),
        _ => {}
    }
    let meta = fs::symlink_metadata(&dir).map_err(Error::io("stat", &dir))?;
    if !meta.is_dir() || meta.uid() != uid {
        return Err(Error::io("use", &dir)(io::Error::new(io::ErrorKind::PermissionDenied, "it isn't this user's own folder")));
    }
    sys::protect_private_dir(&dir)?;
    Ok(dir)
}

/// The absolute path with every symlink resolved, in the spelling a user writes: Windows'
/// `canonicalize` answers a verbatim `\\?\` path, which is shortened where it can be.
pub fn canonical(path: &Path) -> Result<PathBuf> {
    sys::canonical(path)
}

/// Opens `path` itself: a symlink at the name is refused, and a FIFO there never blocks the open.
pub fn open_nofollow(path: &Path, opts: &OpenOptions) -> Result<File> {
    sys::open_nofollow(path, opts)
}

/// `OpenOptions::mode`, the permission a file is created with, on every OS.
pub trait Mode {
    fn mode(&mut self, mode: u32) -> &mut Self;
}

impl Mode for OpenOptions {
    fn mode(&mut self, mode: u32) -> &mut Self {
        sys::apply_open_mode(self, mode);
        self
    }
}

/// Sets a path's permission bits; a no-op on Windows, which keeps an ACL instead.
pub fn set_mode(path: &Path, mode: u32) -> Result<()> {
    sys::set_mode(path, mode)
}

/// Makes the directory at `path` private to this user, as [`private_dir`] does, but never what a link there leads to.
pub fn protect_own_dir(path: &Path) -> Result<()> {
    sys::protect_own_dir(path)
}

/// Where an open file or directory is now, wherever it was moved since it was opened (Linux, macOS): None once it's deleted, or
/// where that can't be known (Windows).
pub fn path_now(file: &File) -> Option<PathBuf> {
    sys::path_now(file)
}

/// Sets an open file's permission bits; a no-op on Windows.
pub fn set_file_mode(file: &File, mode: u32) -> Result<()> {
    sys::set_file_mode(file, mode)
}

/// A file's permission bits; `None` on Windows, which keeps an ACL instead.
pub fn mode(metadata: &Metadata) -> Option<u32> {
    sys::mode(metadata)
}

/// One file's identity: device and inode, or volume serial and file index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileId {
    pub dev: u64,
    pub ino: u64,
}

impl FileId {
    /// The identity of an open file.
    pub fn of(file: &File) -> Result<FileId> {
        sys::file_id_of(file)
    }

    /// The file or directory a path names, following symlinks.
    pub fn at(path: &Path) -> Result<FileId> {
        sys::file_id_at(path)
    }
}

/// Which bytes a file holds, without reading them: its identity, its length and when it last changed status. Another file put in its
/// place and any write to it move it, so what was read of the file holds while it's the same. Taken before the bytes are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stamp {
    id: FileId,
    length: u64,
    changed: std::time::SystemTime,
}

impl Stamp {
    /// The file `path` names, following symlinks.
    pub fn at(path: &Path) -> Result<Stamp> {
        let path = canonical(path)?;
        let length = fs::metadata(&path).map_err(Error::io("read", &path))?.len();
        Ok(Stamp { id: FileId::at(&path)?, length, changed: changed(&path)? })
    }
}

/// The device holding `path`, from cached attributes where the OS has them (Linux's
/// `STATX_DONT_SYNC`), so a hung network mount cannot hold the caller; elsewhere a plain stat,
/// which can. Windows names a volume by its serial.
pub fn device(path: &Path) -> Result<u64> {
    sys::device(path)
}

/// Hard links to the file `path` names itself, a symlink not followed: unlinking one of several
/// frees nothing.
pub fn links(path: &Path) -> Result<u64> {
    sys::links(path)
}

/// Sets a file's or a directory's times through a handle opened only for that: Windows sets
/// them only through attribute-write access, which Unix never needs (a 0444 file's owner can).
pub fn set_times(path: &Path, times: fs::FileTimes) -> Result<()> {
    sys::set_times(path, times)
}

/// When `path` itself last changed status: a link, an unlink, its mode or its bytes. Unix
/// ctime; NTFS ChangeTime.
pub fn changed(path: &Path) -> Result<std::time::SystemTime> {
    sys::changed(path)
}

/// Bytes a file holds on disk: a sparse file only what was written (Unix). An NTFS file is
/// not sparse unless asked, so on Windows it holds its length.
pub fn allocated(metadata: &Metadata) -> u64 {
    sys::allocated(metadata)
}

/// Positional I/O on every OS, by Unix `FileExt`'s names. Windows' positional calls move the
/// handle's cursor; it is put back, so a sequential reader of the same handle is unaffected.
pub trait FileAt {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize>;
    fn write_at(&self, buf: &[u8], offset: u64) -> io::Result<usize>;

    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
        while !buf.is_empty() {
            match self.read_at(buf, offset) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    fn write_all_at(&self, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
        while !buf.is_empty() {
            match self.write_at(buf, offset) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => {
                    buf = &buf[n..];
                    offset += n as u64;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}

impl FileAt for File {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        sys::read_at(self, buf, offset)
    }

    fn write_at(&self, buf: &[u8], offset: u64) -> io::Result<usize> {
        sys::write_at(self, buf, offset)
    }
}

/// The file at `path` as a log names it: its folder may be a person's project.
#[cfg(feature = "sqlite")]
fn file_name(path: &Path) -> std::ffi::os_str::Display<'_> {
    path.file_name().unwrap_or_default().display()
}

/// Makes a file's bytes survive a crash, by name. Unix syncs through any descriptor; Windows'
/// `FlushFileBuffers` needs a writable handle.
#[cfg(feature = "sqlite")]
pub(crate) fn sync_file(path: &Path) -> Result<()> {
    sys::sync_file(path)
}

/// The filesystem is full, or this user's quota is.
pub fn quota_or_space(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded
    )
}

/// The filesystem holding a path, in bytes and inodes. Inode counts are zero where the
/// filesystem has no inode limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Space {
    pub total: u64,
    pub free: u64,
    pub inodes: u64,
    pub free_inodes: u64,
}

/// The [`Space`] of the filesystem holding `path`; `free` counts only what this user may write.
pub fn space(path: &Path) -> Result<Space> {
    sys::space(path)
}

/// A symlink. Windows types it by what `target` is now, and needs Developer Mode or the
/// privilege: callers copy instead when it is refused.
pub fn symlink(target: &Path, link: &Path) -> Result<()> {
    sys::symlink(target, link)
}

/// A symlink whose own time of change is `modified`: what it points to was seen as it was then, and a reader can tell that it's still
/// the same. Refused on Windows, whose links need a privilege.
pub fn symlink_dated(target: &Path, link: &Path, modified: std::time::SystemTime) -> Result<()> {
    sys::symlink_dated(target, link, modified)
}

fn create_new(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder that a run made is on the disk with every file in it, however deep.
    #[cfg(feature = "flush-watch")]
    #[test]
    fn a_folder_is_there_for_good_with_all_in_it() {
        static WHOLE: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(vec![]);
        Durable::watch(|path, _| WHOLE.lock().unwrap().push(path.to_owned()));
        let dir = scratch_dir("for-good");
        let made = ["a.txt", "deeper/b.txt", "deeper/still/c.txt"].map(|file| dir.join(file));
        for file in &made {
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, b"made").unwrap();
        }
        for_good(&dir).unwrap();
        let whole = WHOLE.lock().unwrap().clone();
        assert!(made.iter().chain([&dir]).all(|file| whole.contains(file)), "{whole:?}");
        assert!(for_good(&dir.join("gone")).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// One of many waits for each step as it's whole and for the rest as it ends, and gives its turn back. A single writer has one step on its
    /// way while it writes the next.
    #[test]
    fn a_bulk_writer_leaves_nothing_unwritten_behind() {
        let file = tempfile::tempfile().unwrap();
        for (mut paced, step, on_its_way) in [(Paced::one_of_many(), Paced::STEP_OF_MANY, None), (Paced::default(), Paced::STEP, Some((0, Paced::STEP)))] {
            paced.wrote(&file, 0, step - 1).unwrap();
            assert_eq!(paced.open, Some((0, step - 1)));
            paced.wrote(&file, step - 1, 1).unwrap();
            assert_eq!((paced.open, paced.started), (None, on_its_way));
            paced.wrote(&file, step, 1).unwrap();
            paced.finish(&file).unwrap();
            assert_eq!((paced.open, paced.started), (None, None));
        }
        // Each step was waited for, and none is left. Quick ones let more in once every turn is taken, slow ones fewer.
        let most = || { let turns = TURNS.0.lock().unwrap(); assert_eq!(turns.taken, 0); turns.most };
        let before = most();
        drop(Turn::take());
        assert_eq!(most(), before);
        drop((0..before).map(|_| Turn::take()).collect::<Vec<_>>());
        assert_eq!(most(), before + 1);
        for _ in 0..300 { Turn::take().0 -= Turn::WAIT; }
        assert_eq!(most(), 4);
    }

    fn scratch_dir(label: &str) -> PathBuf {
        let n = TEMPS.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cozy-platform-durable-{label}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[cfg(unix)]
    #[test]
    fn a_users_own_folder_is_never_a_link_or_another_users() {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _, symlink};
        let dir = scratch_dir("own-dir");
        let uid = crate::process::effective_uid();
        let own = own_dir(dir.join("own"), uid).unwrap();
        fs::set_permissions(&own, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(fs::metadata(own_dir(own.clone(), uid).unwrap()).unwrap().mode() & 0o777, 0o700);
        symlink(&own, dir.join("link")).unwrap();
        fs::write(dir.join("file"), b"").unwrap();
        for (at, uid) in [(dir.join("link"), uid), (dir.join("file"), uid), (own, uid + 1)] {
            assert!(matches!(own_dir(at, uid), Err(Error::Io { source, .. }) if source.kind() == io::ErrorKind::PermissionDenied));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_placed_program_is_the_staged_file_itself_and_leaves_the_old_one_as_it_was() {
        let dir = scratch_dir("place");
        let (target, staged, kept) = (dir.join("cozy"), dir.join("cozy-new"), dir.join("cozy-kept"));
        fs::write(&target, b"old").unwrap();
        fs::hard_link(&target, &kept).unwrap();
        fs::write(&staged, b"new").unwrap();
        #[cfg(unix)]
        let made = std::os::unix::fs::MetadataExt::ino(&fs::metadata(&staged).unwrap());

        place_program(&target, &staged).unwrap();
        assert_eq!((fs::read(&target).unwrap().as_slice(), fs::read(&kept).unwrap().as_slice()), (&b"new"[..], &b"old"[..]));
        assert!(!staged.exists());
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::MetadataExt::ino(&fs::metadata(&target).unwrap()), made);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_file_gets_a_new_name_only_while_nothing_has_it() {
        let dir = scratch_dir("rename-new");
        let (from, to) = (dir.join("from"), dir.join("to"));
        let mut ways: Vec<fn(&Path, &Path) -> io::Result<()>> = vec![rename_new];
        #[cfg(unix)]
        ways.extend([link_new as fn(&Path, &Path) -> _, claim_and_rename]);
        for way in ways {
            fs::write(&from, b"new").unwrap();
            fs::write(&to, b"there").unwrap();
            assert_eq!(way(&from, &to).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
            assert_eq!((fs::read(&from).unwrap(), fs::read(&to).unwrap()), (b"new".to_vec(), b"there".to_vec()));
            fs::remove_file(&to).unwrap();
            way(&from, &to).unwrap();
            assert_eq!(fs::read(&to).unwrap(), b"new");
            assert!(!from.exists());
            fs::remove_file(&to).unwrap();
            // With nothing to name, the name stays free.
            assert_eq!(way(&from, &to).unwrap_err().kind(), io::ErrorKind::NotFound);
            assert!(!to.exists());
        }
        // It has the name already.
        #[cfg(unix)]
        {
            fs::write(&from, b"new").unwrap();
            fs::hard_link(&from, &to).unwrap();
            link_new(&from, &to).unwrap();
            assert!(!from.exists() && fs::read(&to).unwrap() == b"new");
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_folder_is_made_below_its_root_only_while_that_is_there() {
        let root = scratch_dir("below").join("root");
        let folder = root.join("a/b");
        assert_eq!(create_dir_below(&root, &folder).unwrap_err().kind(), io::ErrorKind::NotFound);
        assert!(!root.exists());
        fs::create_dir(&root).unwrap();
        create_dir_below(&root, &folder).unwrap();
        create_dir_below(&root, &folder).unwrap();
        fs::write(root.join("file"), b"").unwrap();
        assert_eq!(create_dir_below(&root, &root.join("file")).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert!(folder.is_dir());
        fs::remove_dir_all(root.parent().unwrap()).unwrap();
    }

    #[test]
    fn replace_program_windows_rollback_restores_target_on_second_rename_failure() {
        let dir = scratch_dir("rollback");
        let target = dir.join("cozy.exe");
        let staged = dir.join("cozy-new.exe");
        fs::write(&target, b"original-cozy-v1").unwrap();
        fs::write(&staged, b"updated-cozy-v2").unwrap();

        let err = replace_program_impl(&target, &staged, false, true, |_from, _to| {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "antivirus lock",
            ))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(fs::read(&target).unwrap(), b"original-cozy-v1");

        // No leftover .swap or .old files remain after rollback.
        let leftovers: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".swap") || name.ends_with(".old"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "unexpected leftover files: {leftovers:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replace_program_windows_creates_unique_old_and_prunes_unlocked_stale_old() {
        let dir = scratch_dir("prune");
        let target = dir.join("cozy.exe");
        let staged_v2 = dir.join("cozy-v2.exe");
        let staged_v3 = dir.join("cozy-v3.exe");
        fs::write(&target, b"v1").unwrap();
        fs::write(&staged_v2, b"v2").unwrap();
        fs::write(&staged_v3, b"v3").unwrap();
        // Seed a legacy .old file to verify it gets pruned too.
        fs::write(dir.join(".cozy.exe.old"), b"v0").unwrap();

        replace_program_impl(&target, &staged_v2, false, true, rename_over).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"v2");
        assert!(!dir.join(".cozy.exe.old").exists());
        let old_after_v2: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".old"))
            .map(|e| e.path())
            .collect();
        assert_eq!(old_after_v2.len(), 1);
        assert_eq!(fs::read(&old_after_v2[0]).unwrap(), b"v1");

        replace_program_impl(&target, &staged_v3, false, true, rename_over).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"v3");
        assert!(
            !old_after_v2[0].exists(),
            "previous unlocked .old should be pruned"
        );
        let old_after_v3: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".old"))
            .map(|e| e.path())
            .collect();
        assert_eq!(old_after_v3.len(), 1);
        assert_eq!(fs::read(&old_after_v3[0]).unwrap(), b"v2");
        let _ = fs::remove_dir_all(&dir);
    }
}
