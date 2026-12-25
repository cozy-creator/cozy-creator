//! Claims the kernel holds on a file and drops when its holder dies, SIGKILL and TerminateProcess
//! included. Whether something holds a lock is answered by trying to take it, never by a pidfile
//! or `/proc/locks`. std's `File::lock` is `flock(2)` on Unix and `LockFileEx` on Windows.
//!
//! Who holds a POSIX record lock (SQLite's) is the kernel's answer to a lock test (`F_GETLK`).
//! The test needs a descriptor on the file, and closing any descriptor on an inode drops every
//! POSIX lock this process holds on it (SQLite's own included), so the probe descriptor for an
//! inode, once opened, is never closed. Windows' locks name no holder.
#![allow(unsafe_code)]
use crate::{Error, Result, durable};
use std::{
    fs::{self, File, OpenOptions, TryLockError},
    io,
    marker::PhantomData,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

/// Whether a lock admits one holder or many that share it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Exclusive,
    Shared,
}

/// A lock on the file at a path, created on first take; its holder's record is `<path>.holder`.
#[derive(Clone, Debug)]
pub struct LockFile {
    path: PathBuf,
}

/// A claim; dropping it erases its published record, then releases it.
#[derive(Debug)]
pub struct Held {
    holder: PathBuf,
    published: AtomicBool,
    file: Option<File>,
}

impl LockFile {
    /// The lock at `path`; nothing is opened until it is taken.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// `None`: someone holds it.
    pub fn try_lock(&self, kind: Kind) -> Result<Option<Held>> {
        let file = self.open()?;
        let taken = match kind {
            Kind::Exclusive => file.try_lock(),
            Kind::Shared => file.try_lock_shared(),
        };
        match taken {
            Ok(()) => self.held(file, kind).map(Some),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(error)) => Err(Error::io("lock", &self.path)(error)),
        }
    }

    /// Whether someone holds it. A look shares the lock for a moment, so two at once don't take each other for its holder.
    pub fn taken(&self) -> Result<bool> {
        Ok(self.path.exists() && self.try_lock(Kind::Shared)?.is_none())
    }

    /// Takes it for good, exclusively; `None`: someone holds it. A look ([`Self::taken`]) that's just going on is no holder.
    pub fn claim(&self) -> Result<Option<Held>> {
        loop {
            if let Some(held) = self.try_lock(Kind::Exclusive)? {
                return Ok(Some(held));
            }
            if self.taken()? {
                return Ok(None);
            }
            std::thread::yield_now();
        }
    }

    /// Waits until the holder lets go: the kernel wakes the caller, nothing samples.
    pub fn lock(&self, kind: Kind) -> Result<Held> {
        let file = self.open()?;
        match kind {
            Kind::Exclusive => file.lock(),
            Kind::Shared => file.lock_shared(),
        }
        .map_err(Error::io("lock", &self.path))?;
        self.held(file, kind)
    }

    /// The record the holder published, read after a failed `try_lock`. A holder killed before it
    /// released leaves its record behind until the next exclusive taker erases it, so the record of
    /// a free lock names nobody.
    pub fn holder(&self) -> Result<Option<Vec<u8>>> {
        let path = self.holder_path();
        match fs::read(&path) {
            Ok(record) => Ok(Some(record)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Error::io("read lock holder", path)(error)),
        }
    }

    fn holder_path(&self) -> PathBuf {
        let mut name = self.path.clone().into_os_string();
        name.push(".holder");
        name.into()
    }

    fn open(&self) -> Result<File> {
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options
            .open(&self.path)
            .map_err(Error::io("open lock", &self.path))
    }

    /// An exclusive taker erases a killed predecessor's record: it names nobody now.
    fn held(&self, file: File, kind: Kind) -> Result<Held> {
        let holder = self.holder_path();
        if kind == Kind::Exclusive
            && let Err(error) = fs::remove_file(&holder)
            && error.kind() != io::ErrorKind::NotFound
        {
            return Err(Error::io("remove a stale lock holder", holder)(error));
        }
        Ok(Held {
            holder,
            published: AtomicBool::new(false),
            file: Some(file),
        })
    }
}

impl Held {
    /// Publishes what a caller whose `try_lock` failed may read: an address, a token, a birth. It
    /// lives beside the lock, not in it, because a Windows lock blocks other handles' reads. It
    /// describes a live holder, which a crash makes stale anyway, so it is never flushed: a
    /// holder's readiness never waits on the disk.
    pub fn publish(&self, record: &[u8]) -> Result<()> {
        durable::swap(&self.holder, record, 0o600)?;
        self.published.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// The claim as its open file, its published record kept: held while that file (and any copy a fork made) stays open.
    pub fn keep(mut self) -> File {
        self.published.store(false, Ordering::Relaxed);
        self.file.take().expect("a held lock has its file")
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if self.published.load(Ordering::Relaxed) {
            let _ = fs::remove_file(&self.holder);
        }
        // Explicitly release the kernel lock before closing the descriptor: on Unix, a
        // concurrent `fork()` before `execve()` temporarily duplicates the open file
        // description (even with `O_CLOEXEC`), so `close(2)` alone leaves `flock(2)` held
        // until the child execs or exits; `LOCK_UN` releases it immediately.
        if let Some(file) = self.file.take() {
            let _ = file.unlock();
        }
    }
}

/// An exclusive claim on a directory that leaves nothing in it, held until dropped on the
/// thread that took it: `flock` on the directory (Unix); a session-wide named mutex for its
/// canonical path on Windows, whose directories take no byte-range locks. Waits for a holder.
pub struct DirLock(#[allow(dead_code)] sys::DirLock, PhantomData<*const ()>);

/// Takes a [`DirLock`] on `path`, waiting while another holds it.
pub fn dir(path: &Path) -> Result<DirLock> {
    Ok(DirLock(sys::dir(path)?, PhantomData))
}

/// Claims a file that is also data, exclusively and without waiting; false while another
/// handle holds it. Unix `flock` bars no read or write. A Windows lock bars every other
/// handle's I/O on what it covers, so the claim is one byte far past any data.
pub fn try_claim(file: &std::fs::File) -> Result<bool> {
    sys::try_claim(file)
}

/// The shared side of [`try_claim`], waiting: `file` stays writable through this handle, and
/// `try_claim` (or a whole-file `try_lock`) elsewhere sees it held.
pub fn share(file: &std::fs::File) -> Result<()> {
    sys::share(file)
}

#[cfg(unix)]
mod sys {
    use crate::Result;

    use std::fs::File;

    use std::path::Path;

    pub(super) fn share(file: &File) -> Result<()> {
        Ok(file.lock_shared()?)
    }

    pub(super) fn try_claim(file: &File) -> Result<bool> {
        match file.try_lock() {
            Ok(()) => Ok(true),
            Err(std::fs::TryLockError::WouldBlock) => Ok(false),
            Err(std::fs::TryLockError::Error(error)) => Err(error.into()),
        }
    }

    /// Released when the descriptor unlocks and closes.
    pub(super) struct DirLock {
        directory: File,
    }

    impl Drop for DirLock {
        fn drop(&mut self) {
            let _ = self.directory.unlock();
        }
    }

    pub(super) fn dir(path: &Path) -> Result<DirLock> {
        let directory = File::open(path)?;
        directory.lock()?;
        Ok(DirLock { directory })
    }

}

#[cfg(windows)]
mod sys {
    use crate::Result;
    use sha2::{Digest, Sha256};
    use std::io;
    use std::path::Path;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_ABANDONED, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{
        CreateMutexW, INFINITE, ReleaseMutex, WaitForSingleObject,
    };

    /// Locks the byte at 2^63 - 2, which no file reaches, so the lock bars no I/O on data.
    fn lock_far(file: &std::fs::File, flags: u32) -> bool {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::LockFileEx;
        use windows_sys::Win32::System::IO::OVERLAPPED;
        let mut at = OVERLAPPED::default();
        at.Anonymous.Anonymous.Offset = u32::MAX - 1;
        at.Anonymous.Anonymous.OffsetHigh = i32::MAX as u32;
        // SAFETY: a handle this File owns and an OVERLAPPED that outlives the call.
        unsafe { LockFileEx(file.as_raw_handle(), flags, 0, 1, 0, &mut at) != 0 }
    }

    pub(super) fn share(file: &std::fs::File) -> Result<()> {
        match lock_far(file, 0) {
            true => Ok(()),
            false => Err(io::Error::last_os_error().into()),
        }
    }

    pub(super) fn try_claim(file: &std::fs::File) -> Result<bool> {
        use windows_sys::Win32::Foundation::ERROR_LOCK_VIOLATION;
        use windows_sys::Win32::Storage::FileSystem::{LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY};
        if lock_far(file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY) {
            return Ok(true);
        }
        let error = io::Error::last_os_error();
        match error.raw_os_error() {
            Some(code) if code == ERROR_LOCK_VIOLATION as i32 => Ok(false),
            _ => Err(error.into()),
        }
    }

    pub(super) struct DirLock(HANDLE);

    pub(super) fn dir(path: &Path) -> Result<DirLock> {
        let canonical = crate::durable::canonical(path)?
            .to_string_lossy()
            .to_lowercase();
        let digest = hex::encode(Sha256::digest(canonical.as_bytes()));
        let name: Vec<u16> = format!("Local\\cozy-dir-{digest}")
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: a NUL-terminated name; closed below on wait failure or on `DirLock::drop`.
        let mutex = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
        if mutex.is_null() {
            return Err(io::Error::last_os_error().into());
        }
        // An abandoned mutex (its holder died) is granted to the waiter.
        // Only construct `DirLock` (whose Drop calls `ReleaseMutex`) once ownership is acquired.
        // SAFETY: the live mutex handle created above.
        match unsafe { WaitForSingleObject(mutex, INFINITE) } {
            WAIT_OBJECT_0 | WAIT_ABANDONED => Ok(DirLock(mutex)),
            _ => {
                let error = io::Error::last_os_error();
                // SAFETY: `mutex` is not owned by this thread; close without releasing it.
                unsafe { CloseHandle(mutex) };
                Err(error.into())
            }
        }
    }

    impl Drop for DirLock {
        fn drop(&mut self) {
            // SAFETY: the mutex this thread took, then its handle.
            unsafe {
                ReleaseMutex(self.0);
                CloseHandle(self.0);
            }
        }
    }

}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn held_drop_releases_flock_even_with_duplicated_open_file_description() {
        let dir = std::env::temp_dir().join(format!(
            "cozy-platform-lock-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let lock = LockFile::new(dir.join("agent.lock"));
        let held = lock.try_lock(Kind::Exclusive).unwrap().expect("initial lock");
        // Simulate a concurrent fork() before execve(): duplicate the open file description.
        let dup = held.file.as_ref().unwrap().try_clone().unwrap();
        drop(held);
        assert!(
            lock.try_lock(Kind::Exclusive).unwrap().is_some(),
            "Held::drop must release flock(2) via LOCK_UN even while a duplicate fd exists"
        );
        drop(dup);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_look_is_no_holder() {
        let dir = tempfile::tempdir().unwrap();
        let lock = LockFile::new(dir.path().join("agent.lock"));
        assert!(!lock.taken().unwrap() && !dir.path().join("agent.lock").exists(), "a look makes no file");
        drop(lock.claim().unwrap().expect("a free lock"));
        std::thread::scope(|threads| {
            for _ in 0..2 {
                threads.spawn(|| (0..20_000).for_each(|_| assert!(!lock.taken().unwrap(), "a look took another for a holder")));
            }
        });
        let looking = AtomicBool::new(true);
        std::thread::scope(|threads| {
            threads.spawn(|| {
                while looking.load(Ordering::Relaxed) {
                    let _ = lock.taken();
                }
            });
            let refused = (0..20_000).filter(|_| !matches!(lock.claim(), Ok(Some(_)))).count();
            looking.store(false, Ordering::Relaxed);
            assert_eq!(refused, 0, "a claim took a look for a holder");
        });
        let _held = lock.claim().unwrap().expect("a free lock");
        assert!(lock.taken().unwrap() && lock.claim().unwrap().is_none());
    }
}
