//! Windows implementation of `platform::durable`.
#![allow(unsafe_code)]
use super::super::{FileId, Space};
use crate::{Error, Result};
use std::{
    ffi::OsString,
    fs::{self, File, Metadata, OpenOptions},
    io::{self, Seek},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::{FileExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_BASIC_INFO, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ,
    FILE_SHARE_WRITE, FILE_WRITE_ATTRIBUTES, FileBasicInfo, GetDiskFreeSpaceExW,
    GetFileInformationByHandle, GetFileInformationByHandleEx, GetFinalPathNameByHandleW,
    MoveFileExW, QueryDosDeviceW, VOLUME_NAME_NT,
};

pub(in crate::durable) const MOVE_ASIDE_ON_REPLACE: bool = true;

pub(in crate::durable) fn held(error: &io::Error) -> bool {
    const ACCESS_DENIED: i32 = 5;
    const SHARING_VIOLATION: i32 = 32;
    matches!(
        error.raw_os_error(),
        Some(ACCESS_DENIED | SHARING_VIOLATION)
    )
}

pub(in crate::durable) fn rename_new(from: &Path, to: &Path) -> io::Result<()> {
    let wide = |path: &Path| path.as_os_str().encode_wide().chain([0]).collect::<Vec<u16>>();
    let (from, to) = (wide(from), wide(to));
    // SAFETY: both names end in NUL and outlive the call. No flag: it replaces nothing.
    match unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0) } {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

pub(in crate::durable) fn rename_over(from: &Path, to: &Path) -> io::Result<()> {
    const MOMENT: Duration = Duration::from_secs(5);
    let began = Instant::now();
    let mut wait = Duration::from_millis(10);
    loop {
        match fs::rename(from, to) {
            Err(error) if held(&error) && began.elapsed() < MOMENT => {
                std::thread::sleep(wait);
                wait = (wait * 2).min(Duration::from_millis(250));
            }
            done => return done,
        }
    }
}

pub(in crate::durable) fn ordered(file: &File) -> io::Result<()> {
    file.sync_data()
}

pub(in crate::durable) fn pace_range(
    _file: &File,
    _open: (u64, u64),
    _before: Option<(u64, u64)>,
) -> io::Result<()> {
    Ok(())
}

pub(in crate::durable) fn wait_range(_file: &File, _range: (u64, u64)) -> io::Result<()> {
    Ok(())
}

pub(in crate::durable) fn sync_dir(_dir: &Path) -> Result<()> {
    Ok(())
}

pub(in crate::durable) fn open_dir(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

pub(in crate::durable) fn drive_identity(path: &Path) -> Result<Option<String>> {
    let written = path.to_string_lossy();
    let bytes = written.as_bytes();
    if bytes.len() != 3
        || !bytes[0].is_ascii_alphabetic()
        || bytes[1] != b':'
        || !matches!(bytes[2], b'\\' | b'/')
    {
        return Err(Error::io("read drive identity", path)(
            io::ErrorKind::InvalidInput.into(),
        ));
    }
    let drive = [bytes[0] as u16, b':' as u16, 0];
    let mut target = vec![0u16; 32768];
    // SAFETY: a terminated drive name and an output buffer of the declared length.
    let length =
        unsafe { QueryDosDeviceW(drive.as_ptr(), target.as_mut_ptr(), target.len() as u32) };
    if length == 0 {
        let error = io::Error::last_os_error();
        return if matches!(error.raw_os_error(), Some(2 | 3)) {
            Ok(None)
        } else {
            Err(Error::io("read drive identity", path)(error))
        };
    }
    let end = target
        .iter()
        .position(|value| *value == 0)
        .unwrap_or(length as usize);
    Ok(Some(String::from_utf16_lossy(&target[..end])))
}

pub(in crate::durable) fn protect_private_dir(_path: &Path) -> Result<()> {
    Ok(())
}

pub(in crate::durable) fn protect_own_dir(_path: &Path) -> Result<()> {
    Ok(())
}

pub(in crate::durable) fn canonical(path: &Path) -> Result<PathBuf> {
    let canonical = match fs::canonicalize(path) {
        Err(error) if error.raw_os_error() == Some(1005) => {
            canonical_device(path).map_err(Error::io("resolve virtual filesystem path", path))?
        }
        result => result?,
    };
    if let Some(rest) = canonical
        .to_str()
        .and_then(|text| text.strip_prefix(r"\\?\"))
    {
        let plain = match rest.strip_prefix(r"UNC\") {
            Some(share) => format!(r"\\{share}"),
            None if rest.as_bytes().get(1) == Some(&b':') => rest.to_string(),
            None => return Ok(canonical),
        };
        if plain.len() < 260 {
            return Ok(plain.into());
        }
    }
    Ok(canonical)
}

/// DOS names do not exist for every WinFsp volume. Resolve the real open object in the
/// NT namespace instead; retaining that device path also prevents drive-letter reuse
/// from redirecting a previously resolved path into another mounted project.
fn canonical_device(path: &Path) -> io::Result<PathBuf> {
    let file = OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    let mut buffer = vec![0u16; 32768];
    // SAFETY: a live file/directory handle and output buffer of the declared size. NT
    // normalized naming follows the actual handle, including symlinks; no lexical fallback.
    let length = unsafe {
        GetFinalPathNameByHandleW(
            file.as_raw_handle(),
            buffer.as_mut_ptr(),
            buffer.len() as u32,
            VOLUME_NAME_NT,
        )
    };
    if length == 0 {
        return Err(io::Error::last_os_error());
    }
    if length as usize >= buffer.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "virtual filesystem path is too long",
        ));
    }
    let resolved = OsString::from_wide(&buffer[..length as usize]);
    if !resolved.to_string_lossy().starts_with(r"\Device\") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected virtual filesystem device namespace",
        ));
    }
    let mut global = OsString::from(r"\\?\GLOBALROOT");
    global.push(resolved);
    Ok(global.into())
}

pub(in crate::durable) fn open_nofollow(path: &Path, opts: &OpenOptions) -> Result<File> {
    let mut opts = opts.clone();
    // The reparse point itself opens, so a link is seen and refused rather than followed.
    opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS);
    let file = opts.open(path)?;
    if file.metadata()?.file_type().is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is a symbolic link", path.display()),
        )
        .into());
    }
    Ok(file)
}

pub(in crate::durable) fn apply_open_mode(_opts: &mut OpenOptions, _mode: u32) {}

pub(in crate::durable) fn set_mode(_path: &Path, _mode: u32) -> Result<()> {
    Ok(())
}

pub(in crate::durable) fn path_now(_file: &File) -> Option<PathBuf> {
    None
}

pub(in crate::durable) fn set_file_mode(_file: &File, _mode: u32) -> Result<()> {
    Ok(())
}

pub(in crate::durable) fn mode(_metadata: &Metadata) -> Option<u32> {
    None
}

pub(in crate::durable) fn file_id_of(file: &File) -> Result<FileId> {
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: a handle this File owns and keeps open, and the struct the call fills.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(FileId {
        dev: info.dwVolumeSerialNumber as u64,
        ino: (info.nFileIndexHigh as u64) << 32 | info.nFileIndexLow as u64,
    })
}

pub(in crate::durable) fn file_id_at(path: &Path) -> Result<FileId> {
    let file = OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    file_id_of(&file)
}

pub(in crate::durable) fn device(path: &Path) -> Result<u64> {
    Ok(file_id_at(path)?.dev)
}

pub(in crate::durable) fn links(path: &Path) -> Result<u64> {
    let file = itself(path)?;
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: a handle this File owns and keeps open, and the struct the call fills.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(info.nNumberOfLinks as u64)
}

pub(in crate::durable) fn set_times(path: &Path, times: fs::FileTimes) -> Result<()> {
    let file = OpenOptions::new()
        .access_mode(FILE_WRITE_ATTRIBUTES)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    Ok(file.set_times(times)?)
}

pub(in crate::durable) fn changed(path: &Path) -> Result<SystemTime> {
    let file = itself(path)?;
    let mut info = FILE_BASIC_INFO::default();
    let size = std::mem::size_of::<FILE_BASIC_INFO>() as u32;
    // SAFETY: a handle this File owns and keeps open; FileBasicInfo fills a FILE_BASIC_INFO,
    // and `size` is that struct's size.
    if unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileBasicInfo,
            (&mut info as *mut FILE_BASIC_INFO).cast(),
            size,
        )
    } == 0
    {
        return Err(io::Error::last_os_error().into());
    }
    // 100 ns intervals since 1601, 11,644,473,600 s before the Unix epoch.
    let since = (info.ChangeTime as u64).saturating_sub(11_644_473_600 * 10_000_000);
    Ok(UNIX_EPOCH + Duration::from_nanos(since.saturating_mul(100)))
}

/// The file or directory `path` names itself, a reparse point not followed, open only to read
/// its attributes.
fn itself(path: &Path) -> Result<File> {
    Ok(OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?)
}

pub(in crate::durable) fn allocated(metadata: &Metadata) -> u64 {
    metadata.len()
}

pub(in crate::durable) fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    keep_cursor(file, |file| FileExt::seek_read(file, buf, offset))
}

pub(in crate::durable) fn write_at(file: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
    keep_cursor(file, |file| FileExt::seek_write(file, buf, offset))
}

fn keep_cursor(
    file: &File,
    positional: impl FnOnce(&File) -> io::Result<usize>,
) -> io::Result<usize> {
    let mut handle = file;
    let cursor = handle.stream_position()?;
    let done = positional(file);
    handle.seek(io::SeekFrom::Start(cursor))?;
    done
}

#[cfg(feature = "sqlite")]
pub(in crate::durable) fn sync_file(path: &Path) -> Result<()> {
    // A directory has nothing to flush on Windows: NTFS journals its entries.
    if !path.is_dir() {
        OpenOptions::new().write(true).open(path)?.sync_data()?;
    }
    Ok(())
}

/// `ordered` has flushed its bytes. NTFS journals its name, which nobody waits for, as nowhere here.
pub(in crate::durable) fn for_good(_path: &Path) -> io::Result<()> {
    Ok(())
}

pub(in crate::durable) fn space(path: &Path) -> Result<Space> {
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let (mut free, mut total) = (0u64, 0u64);
    // SAFETY: a NUL-terminated wide path and out-params of the right type.
    if unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, &mut total, std::ptr::null_mut()) }
        == 0
    {
        return Err(io::Error::last_os_error().into());
    }
    Ok(Space {
        total,
        free,
        inodes: 0,
        free_inodes: 0,
    })
}

pub(in crate::durable) fn symlink_dated(_: &Path, _: &Path, _: SystemTime) -> Result<()> {
    Err(io::Error::from(io::ErrorKind::Unsupported).into())
}

pub(in crate::durable) fn symlink(target: &Path, link: &Path) -> Result<()> {
    if link
        .parent()
        .unwrap_or(Path::new("."))
        .join(target)
        .is_dir()
    {
        std::os::windows::fs::symlink_dir(target, link)?;
    } else {
        std::os::windows::fs::symlink_file(target, link)?;
    }
    Ok(())
}
