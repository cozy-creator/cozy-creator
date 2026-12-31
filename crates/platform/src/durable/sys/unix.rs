//! Unix implementation of `platform::durable`.
#![allow(unsafe_code)]
#[cfg(target_os = "linux")]
use super::super::{DiskClass, disk::filesystem_of};
use super::super::{FileId, Space};
use crate::{Error, Result};
use std::{
    fs::{self, File, Metadata, OpenOptions},
    io,
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub(in crate::durable) const MOVE_ASIDE_ON_REPLACE: bool = false;

pub(in crate::durable) fn held(_error: &io::Error) -> bool {
    false
}

pub(in crate::durable) fn rename_over(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to)
}

pub(in crate::durable) fn rename_new(from: &Path, to: &Path) -> io::Result<()> {
    use rustix::{
        fs::{CWD, RenameFlags, renameat_with},
        io::Errno,
    };
    match renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE) {
        // Two of them are one on Linux.
        Err(why) if [Errno::INVAL, Errno::NOSYS, Errno::OPNOTSUPP, Errno::NOTSUP].contains(&why) => {
            super::super::link_new(from, to)
        }
        done => done.map_err(Into::into),
    }
}

#[cfg(target_os = "linux")]
const WAITED: libc::c_uint = libc::SYNC_FILE_RANGE_WAIT_BEFORE
    | libc::SYNC_FILE_RANGE_WRITE
    | libc::SYNC_FILE_RANGE_WAIT_AFTER;

/// `sync_file_range`, or false where this system doesn't have it for `file`: a call that asks for
/// nothing fails there too. Any other failure is a write the disk refused. Linux reports it once,
/// here, and counts the pages as written: a flush after it succeeds.
#[cfg(target_os = "linux")]
fn sync_range(file: &File, (start, end): (u64, u64), flags: libc::c_uint) -> io::Result<bool> {
    use std::os::fd::AsRawFd;
    let (at, len) = (start as libc::off64_t, (end - start) as libc::off64_t);
    // SAFETY: a descriptor the caller holds, and scalars.
    let ask = |flags| unsafe { libc::sync_file_range(file.as_raw_fd(), at, len, flags) } == 0;
    if ask(flags) {
        return Ok(true);
    }
    let refused = io::Error::last_os_error();
    if ask(0) { Err(refused) } else { Ok(false) }
}

#[cfg(target_os = "linux")]
pub(in crate::durable) fn ordered(file: &File) -> io::Result<()> {
    // Over FUSE or a network the pages leave this kernel for another's memory: only a flush goes on to the disk.
    let near = filesystem_of(file).class != DiskClass::Network;
    // An empty range is the whole file.
    match near && sync_range(file, (0, 0), WAITED)? {
        true => Ok(()),
        false => file.sync_data(),
    }
}

#[cfg(not(target_os = "linux"))]
pub(in crate::durable) fn ordered(file: &File) -> io::Result<()> {
    file.sync_data()
}

#[cfg(target_os = "linux")]
pub(in crate::durable) fn pace_range(
    file: &File,
    open: (u64, u64),
    before: Option<(u64, u64)>,
) -> io::Result<()> {
    match sync_range(file, open, libc::SYNC_FILE_RANGE_WRITE) {
        // Not started for now: its pages stay unwritten, and the wait for them tries again.
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::OutOfMemory | io::ErrorKind::WouldBlock
            ) => {}
        started => drop(started?),
    }
    before.map_or(Ok(()), |before| wait_range(file, before))
}

/// Returns once the disk has what was written to `range`.
#[cfg(target_os = "linux")]
pub(in crate::durable) fn wait_range(file: &File, range: (u64, u64)) -> io::Result<()> {
    sync_range(file, range, WAITED).map(drop)
}

#[cfg(not(target_os = "linux"))]
pub(in crate::durable) fn wait_range(_file: &File, _range: (u64, u64)) -> io::Result<()> {
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub(in crate::durable) fn pace_range(
    _file: &File,
    _open: (u64, u64),
    _before: Option<(u64, u64)>,
) -> io::Result<()> {
    Ok(())
}

pub(in crate::durable) fn sync_dir(dir: &Path) -> Result<()> {
    File::open(dir)
        .and_then(|dir| dir.sync_all())
        .map_err(Error::io("sync directory", dir))
}

pub(in crate::durable) fn open_dir(path: &Path) -> io::Result<File> {
    File::open(path)
}

pub(in crate::durable) fn protect_private_dir(path: &Path) -> Result<()> {
    let mode = fs::metadata(path)
        .map_err(Error::io("stat", path))?
        .permissions()
        .mode();
    // Read before writing: a mode rewritten on every open is a journal write on a busy disk.
    if mode & 0o777 != 0o700 {
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .map_err(Error::io("protect", path))?;
    }
    Ok(())
}

pub(in crate::durable) fn protect_own_dir(path: &Path) -> Result<()> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)
        .and_then(|dir| dir.set_permissions(fs::Permissions::from_mode(0o700)))
        .map_err(Error::io("protect", path))
}

pub(in crate::durable) fn canonical(path: &Path) -> Result<PathBuf> {
    Ok(fs::canonicalize(path)?)
}

pub(in crate::durable) fn open_nofollow(path: &Path, opts: &OpenOptions) -> Result<File> {
    let mut opts = opts.clone();
    opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    Ok(opts.open(path)?)
}

pub(in crate::durable) fn apply_open_mode(opts: &mut OpenOptions, mode: u32) {
    OpenOptionsExt::mode(opts, mode);
}

pub(in crate::durable) fn set_mode(path: &Path, mode: u32) -> Result<()> {
    fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    Ok(())
}

#[cfg(target_os = "linux")]
pub(in crate::durable) fn path_now(file: &File) -> Option<PathBuf> {
    use std::os::fd::AsRawFd;
    let path = fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()?;
    (path.is_absolute() && !path.to_string_lossy().ends_with(" (deleted)")).then_some(path)
}

#[cfg(target_os = "macos")]
pub(in crate::durable) fn path_now(file: &File) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStringExt;
    let path = rustix::fs::getpath(file).ok()?;
    Some(PathBuf::from(std::ffi::OsString::from_vec(
        path.into_bytes(),
    )))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(in crate::durable) fn path_now(_file: &File) -> Option<PathBuf> {
    None
}

pub(in crate::durable) fn set_file_mode(file: &File, mode: u32) -> Result<()> {
    file.set_permissions(fs::Permissions::from_mode(mode))?;
    Ok(())
}

pub(in crate::durable) fn mode(metadata: &Metadata) -> Option<u32> {
    Some(metadata.permissions().mode())
}

fn file_id(metadata: &Metadata) -> FileId {
    FileId {
        dev: metadata.dev(),
        ino: metadata.ino(),
    }
}

pub(in crate::durable) fn file_id_of(file: &File) -> Result<FileId> {
    Ok(file_id(&file.metadata()?))
}

pub(in crate::durable) fn file_id_at(path: &Path) -> Result<FileId> {
    Ok(file_id(&fs::metadata(path)?))
}

#[cfg(target_os = "linux")]
pub(in crate::durable) fn device(path: &Path) -> Result<u64> {
    use rustix::fs::{AtFlags, CWD, StatxFlags, statx};
    let stat = statx(CWD, path, AtFlags::STATX_DONT_SYNC, StatxFlags::BASIC_STATS)
        .map_err(io::Error::from)?;
    Ok(u64::from(stat.stx_dev_major) << 32 | u64::from(stat.stx_dev_minor))
}

#[cfg(not(target_os = "linux"))]
pub(in crate::durable) fn device(path: &Path) -> Result<u64> {
    Ok(fs::metadata(path)?.dev())
}

pub(in crate::durable) fn links(path: &Path) -> Result<u64> {
    Ok(fs::symlink_metadata(path)?.nlink())
}

pub(in crate::durable) fn set_times(path: &Path, times: fs::FileTimes) -> Result<()> {
    let file = File::open(path)?;
    Ok(file.set_times(times)?)
}

pub(in crate::durable) fn changed(path: &Path) -> Result<SystemTime> {
    let metadata = fs::symlink_metadata(path)?;
    Ok(UNIX_EPOCH + Duration::new(metadata.ctime().max(0) as u64, metadata.ctime_nsec() as u32))
}

pub(in crate::durable) fn allocated(metadata: &Metadata) -> u64 {
    metadata.len().min(metadata.blocks().saturating_mul(512))
}

pub(in crate::durable) fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    FileExt::read_at(file, buf, offset)
}

pub(in crate::durable) fn write_at(file: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
    FileExt::write_at(file, buf, offset)
}

#[cfg(feature = "sqlite")]
pub(in crate::durable) fn sync_file(path: &Path) -> Result<()> {
    File::open(path)?.sync_data()?;
    Ok(())
}

/// `fsync`: `fdatasync` leaves out a name that the file was given since its bytes went to the disk. Linux' own file systems put that name
/// on the disk with the file; elsewhere its folder is flushed too.
pub(in crate::durable) fn for_good(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()?;
    #[cfg(not(target_os = "linux"))]
    if let Some(folder) = path.parent() {
        File::open(folder)?.sync_all()?;
    }
    Ok(())
}

pub(in crate::durable) fn space(path: &Path) -> Result<Space> {
    let stat = rustix::fs::statvfs(path).map_err(io::Error::from)?;
    let unit = (stat.f_frsize as u64).max(1);
    #[allow(clippy::unnecessary_cast)] // the widths differ by OS
    Ok(Space {
        total: (stat.f_blocks as u64).saturating_mul(unit),
        free: (stat.f_bavail as u64).saturating_mul(unit),
        inodes: stat.f_files as u64,
        free_inodes: stat.f_favail as u64,
    })
}

pub(in crate::durable) fn symlink(target: &Path, link: &Path) -> Result<()> {
    std::os::unix::fs::symlink(target, link)?;
    Ok(())
}

pub(in crate::durable) fn symlink_dated(target: &Path, link: &Path, modified: SystemTime) -> Result<()> {
    let since = modified.duration_since(UNIX_EPOCH).map_err(io::Error::other)?;
    symlink(target, link)?;
    let at = rustix::time::Timespec { tv_sec: since.as_secs() as _, tv_nsec: since.subsec_nanos() as _ };
    let times = rustix::fs::Timestamps { last_access: at, last_modification: at };
    rustix::fs::utimensat(rustix::fs::CWD, link, &times, rustix::fs::AtFlags::SYMLINK_NOFOLLOW).map_err(io::Error::from)?;
    Ok(())
}
