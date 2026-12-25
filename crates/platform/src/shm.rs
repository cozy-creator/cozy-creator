//! Cross-process shared memory slabs (`cl-1443`, `tfs-316`): owner-allocated RW slabs sealed
//! read-only and shared zero-copy with workers over local IPC.
//!
//! - **Linux:** `memfd_create(MFD_CLOEXEC | MFD_ALLOW_SEALING)` + `ftruncate` + `mmap(MAP_SHARED)`;
//!   [`SharedSlab::seal`] unmaps RW and adds `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL`.
//! - **macOS:** `shm_open(O_RDWR | O_CREAT | O_EXCL)` (unique random name) + immediate
//!   `shm_unlink` (zero crash orphans) + `FD_CLOEXEC` + `ftruncate` + `mmap(MAP_SHARED)`.
//! - **Windows:** anonymous `CreateFileMappingW(INVALID_HANDLE_VALUE, ..., PAGE_READWRITE)` +
//!   `MapViewOfFile`; [`SharedSlab::seal`] unmaps RW and duplicates down to `FILE_MAP_READ`-only.
#![allow(unsafe_code)]

use crate::{Error, Result, handles::Owned, ipc::LocalStream};
use std::{io::{self, Read, Write}, ptr::NonNull, slice};
#[cfg(unix)]
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(windows)]
use std::os::windows::io::{AsHandle, AsRawHandle, BorrowedHandle, RawHandle};

/// Owner-side writable shared memory slab backed by an anonymous OS shared-memory object.
#[derive(Debug)]
pub struct SharedSlab {
    mapping: Mapping, // drops (unmaps) before `handle` closes
    handle: Owned,
}

/// Read-only view of a shared memory slab (owner-sealed or mapped from a received IPC handle).
#[derive(Debug)]
pub struct SharedSlabRo {
    mapping: Mapping, // drops (unmaps) before `handle` closes
    handle: Owned,
}

#[derive(Debug)]
struct Mapping {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `Mapping` owns an OS VM mapping with no thread-local state; unmapping from any thread is valid.
unsafe impl Send for Mapping {}
// SAFETY: `&SharedSlab` / `&SharedSlabRo` expose only `&[u8]`; mutation requires `&mut SharedSlab`.
unsafe impl Sync for Mapping {}

impl Mapping {
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is non-null, valid for reads of `len` bytes, and `len <= isize::MAX`.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is non-null, valid for RW of `len` bytes via `&mut self`, `len <= isize::MAX`.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) { sys::unmap(self.ptr, self.len); }
}

fn invalid_input(op: &'static str, msg: impl Into<String>) -> Error {
    Error::os(op)(io::Error::new(io::ErrorKind::InvalidInput, msg.into()))
}

fn validate_len(op: &'static str, len: usize) -> Result<()> {
    if len == 0 || len > isize::MAX as usize {
        return Err(invalid_input(op, format!("invalid shared slab length {len}")));
    }
    Ok(())
}

impl SharedSlab {
    /// Creates a zero-initialized writable shared memory slab of `len` bytes.
    pub fn create(name: &str, len: usize) -> Result<Self> {
        validate_len("create shared slab", len)?;
        let (handle, mapping) = sys::create_rw(name, len)?;
        Ok(Self { mapping, handle })
    }

    pub fn len(&self) -> usize { self.mapping.len }
    pub fn is_empty(&self) -> bool { self.mapping.len == 0 }
    pub fn as_ptr(&self) -> *const u8 { self.mapping.ptr.as_ptr() }
    pub fn as_mut_ptr(&mut self) -> *mut u8 { self.mapping.ptr.as_ptr() }
    pub fn as_slice(&self) -> &[u8] { self.mapping.as_slice() }
    pub fn as_mut_slice(&mut self) -> &mut [u8] { self.mapping.as_mut_slice() }
    pub fn export_ro_handle(&self) -> Result<Owned> { sys::clone_ro_handle(&self.handle) }

    /// Unmaps the RW view, seals the backing object immutable (Linux `F_SEAL_SHRINK | F_SEAL_GROW
    /// | F_SEAL_WRITE | F_SEAL_SEAL`; Windows `FILE_MAP_READ` duplicate), and remaps read-only.
    pub fn seal(self) -> Result<SharedSlabRo> {
        let len = self.mapping.len;
        // Release RW mapping first so Linux `F_SEAL_WRITE` never returns `EBUSY`.
        drop(self.mapping);
        SharedSlabRo::from_handle(sys::seal_handle(self.handle)?, len)
    }

    /// Unmaps the owner view and returns the underlying owned OS handle (`OwnedFd` / `OwnedHandle`).
    pub fn into_handle(self) -> Owned { drop(self.mapping); self.handle }
    #[cfg(unix)]
    pub fn into_fd(self) -> OwnedFd { self.into_handle() }
}

impl SharedSlabRo {
    /// Maps an owned OS shared-memory handle read-only for `len` bytes.
    pub fn from_handle(handle: Owned, len: usize) -> Result<Self> {
        validate_len("map read-only shared slab", len)?;
        let mapping = sys::map_ro(&handle, len)?;
        Ok(Self { mapping, handle })
    }

    #[cfg(unix)]
    pub fn from_fd(fd: OwnedFd, len: usize) -> Result<Self> { Self::from_handle(fd, len) }
    pub fn as_ptr(&self) -> *const u8 { self.mapping.ptr.as_ptr() }
    pub fn len(&self) -> usize { self.mapping.len }
    pub fn is_empty(&self) -> bool { self.mapping.len == 0 }
    pub fn as_slice(&self) -> &[u8] { self.mapping.as_slice() }
    pub fn export_ro_handle(&self) -> Result<Owned> { sys::clone_ro_handle(&self.handle) }
    pub fn into_handle(self) -> Owned { drop(self.mapping); self.handle }
    #[cfg(unix)]
    pub fn into_fd(self) -> OwnedFd { self.into_handle() }
}

impl AsRef<[u8]> for SharedSlab { fn as_ref(&self) -> &[u8] { self.as_slice() } }
impl AsMut<[u8]> for SharedSlab { fn as_mut(&mut self) -> &mut [u8] { self.as_mut_slice() } }
impl AsRef<[u8]> for SharedSlabRo { fn as_ref(&self) -> &[u8] { self.as_slice() } }
#[cfg(unix)]
impl AsFd for SharedSlab { fn as_fd(&self) -> BorrowedFd<'_> { self.handle.as_fd() } }
#[cfg(unix)]
impl AsFd for SharedSlabRo { fn as_fd(&self) -> BorrowedFd<'_> { self.handle.as_fd() } }
#[cfg(windows)]
impl AsHandle for SharedSlab { fn as_handle(&self) -> BorrowedHandle<'_> { self.handle.as_handle() } }
#[cfg(windows)]
impl AsRawHandle for SharedSlab { fn as_raw_handle(&self) -> RawHandle { self.handle.as_raw_handle() } }
#[cfg(windows)]
impl AsHandle for SharedSlabRo { fn as_handle(&self) -> BorrowedHandle<'_> { self.handle.as_handle() } }
#[cfg(windows)]
impl AsRawHandle for SharedSlabRo { fn as_raw_handle(&self) -> RawHandle { self.handle.as_raw_handle() } }

/// Sends a read-only slab's descriptor/handle and exact byte length over a local stream via
/// [`crate::handles::send_fd`] (`SCM_RIGHTS` on Unix, `DuplicateHandle` on Windows).
pub fn send_slab_fd(stream: &LocalStream, slab: &SharedSlabRo) -> Result<()> {
    crate::handles::send_fd(stream, slab)?;
    let mut writer = stream;
    writer.write_all(&(slab.len() as u64).to_le_bytes()).map_err(Error::os("send shared slab length"))
}

/// Receives a shared slab's descriptor/handle and byte length via [`crate::handles::recv_fd`] and
/// maps it read-only as a [`SharedSlabRo`].
pub fn recv_slab_fd(stream: &LocalStream) -> Result<SharedSlabRo> {
    let handle = crate::handles::recv_fd(stream)?;
    let mut len_bytes = [0u8; 8];
    let mut reader = stream;
    reader.read_exact(&mut len_bytes).map_err(Error::os("receive shared slab length"))?;
    let len = usize::try_from(u64::from_le_bytes(len_bytes))
        .map_err(|_| invalid_input("receive shared slab length", "length exceeds usize::MAX"))?;
    SharedSlabRo::from_handle(handle, len)
}

#[cfg(unix)]
mod sys {
    use super::{Mapping, invalid_input};
    use crate::{Error, Result};
    use std::{ffi::CString, io, mem::MaybeUninit, os::fd::{AsRawFd, FromRawFd, OwnedFd}, ptr::{self, NonNull}};

    #[cfg(target_os = "linux")]
    fn create_backing_fd(name: &str) -> Result<OwnedFd> {
        let mut bytes: Vec<u8> = name.bytes().filter(|&b| b != 0 && b != b'/').take(200).collect();
        if bytes.is_empty() { bytes.extend_from_slice(b"cozy-slab"); }
        let c_name = CString::new(bytes).expect("NUL bytes were filtered out");
        // SAFETY: `c_name` is a NUL-terminated C string; flags request CLOEXEC and sealing.
        let fd = unsafe { libc::memfd_create(c_name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
        if fd < 0 { return Err(Error::os("memfd_create")(io::Error::last_os_error())); }
        // SAFETY: `memfd_create` succeeded and returned a newly owned descriptor.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    #[cfg(target_os = "macos")]
    fn create_backing_fd(_name: &str) -> Result<OwnedFd> {
        for _ in 0..16 {
            let mut nonce = [0u8; 12];
            getrandom::fill(&mut nonce)
                .map_err(|e| Error::os("name shared slab")(io::Error::other(e.to_string())))?;
            // macOS PSHMNAMLEN is 31 bytes including leading '/': "/cz" + 24 hex = 27 bytes.
            let c_name = CString::new(format!("/cz{}", hex::encode(nonce))).expect("valid hex");
            // SAFETY: `c_name` is NUL-terminated; `shm_open` is variadic on macOS so mode is
            // promoted to `c_uint` matching the C ABI.
            let fd = unsafe {
                libc::shm_open(c_name.as_ptr(), libc::O_RDWR | libc::O_CREAT | libc::O_EXCL, 0o600 as libc::c_uint)
            };
            if fd < 0 {
                let err = io::Error::last_os_error();
                if matches!(err.kind(), io::ErrorKind::AlreadyExists | io::ErrorKind::Interrupted) { continue; }
                return Err(Error::os("shm_open")(err));
            }
            // SAFETY: `shm_open` returned a newly owned descriptor.
            let owned = unsafe { OwnedFd::from_raw_fd(fd) };
            // SAFETY: unlink immediately so zero orphan entries survive crashes.
            if unsafe { libc::shm_unlink(c_name.as_ptr()) } < 0 {
                return Err(Error::os("shm_unlink")(io::Error::last_os_error()));
            }
            // SAFETY: `owned` is live and `FD_CLOEXEC` is a valid `c_int` flag.
            if unsafe { libc::fcntl(owned.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
                return Err(Error::os("set shared slab cloexec")(io::Error::last_os_error()));
            }
            return Ok(owned);
        }
        Err(Error::os("shm_open")(io::Error::new(io::ErrorKind::AlreadyExists, "exhausted shm name retries")))
    }

    pub(super) fn create_rw(name: &str, len: usize) -> Result<(OwnedFd, Mapping)> {
        let fd = create_backing_fd(name)?;
        let size = libc::off_t::try_from(len)
            .map_err(|_| invalid_input("size shared slab", "length exceeds off_t::MAX"))?;
        loop {
            // SAFETY: `fd` is a live writable descriptor and `size > 0`.
            if unsafe { libc::ftruncate(fd.as_raw_fd(), size) } == 0 { break; }
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted { return Err(Error::os("ftruncate shared slab")(err)); }
        }
        let mapping = mmap_fd(&fd, len, libc::PROT_READ | libc::PROT_WRITE)?;
        // A program that another thread starts would hold a copy of the mapping until it runs, and sealing would fail (`EBUSY`).
        // SAFETY: `mapping` is live and `len` bytes long.
        #[cfg(target_os = "linux")]
        if unsafe { libc::madvise(mapping.ptr.as_ptr().cast(), len, libc::MADV_DONTFORK) } < 0 {
            return Err(Error::os("keep shared slab from children")(io::Error::last_os_error()));
        }
        Ok((fd, mapping))
    }

    pub(super) fn seal_handle(fd: OwnedFd) -> Result<OwnedFd> {
        #[cfg(target_os = "linux")]
        {
            let seals = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE | libc::F_SEAL_SEAL;
            // SAFETY: `fd` is a live memfd with `MFD_ALLOW_SEALING` and no active RW mappings.
            if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, seals) } < 0 {
                return Err(Error::os("seal shared slab")(io::Error::last_os_error()));
            }
        }
        Ok(fd)
    }

    pub(super) fn map_ro(fd: &OwnedFd, len: usize) -> Result<Mapping> {
        let mut st = MaybeUninit::<libc::stat>::zeroed();
        // SAFETY: `fd` is a live descriptor and `st` is a writable `libc::stat` buffer.
        if unsafe { libc::fstat(fd.as_raw_fd(), st.as_mut_ptr()) } < 0 {
            return Err(Error::os("stat shared slab")(io::Error::last_os_error()));
        }
        // SAFETY: `fstat` succeeded and initialized `st`.
        let st = unsafe { st.assume_init() };
        if st.st_size < 0 || (st.st_size as u64) < (len as u64) {
            return Err(invalid_input("validate shared slab size", format!("backing size ({}) < {len}", st.st_size)));
        }
        mmap_fd(fd, len, libc::PROT_READ)
    }

    fn mmap_fd(fd: &OwnedFd, len: usize, prot: libc::c_int) -> Result<Mapping> {
        // SAFETY: `fd` is a live descriptor backed by >= `len` bytes (`len > 0`).
        let addr = unsafe { libc::mmap(ptr::null_mut(), len, prot, libc::MAP_SHARED, fd.as_raw_fd(), 0) };
        if addr == libc::MAP_FAILED || addr.is_null() {
            return Err(Error::os("mmap shared slab")(io::Error::last_os_error()));
        }
        // SAFETY: checked non-null and not `MAP_FAILED` above.
        Ok(Mapping { ptr: unsafe { NonNull::new_unchecked(addr.cast::<u8>()) }, len })
    }

    pub(super) fn unmap(ptr: NonNull<u8>, len: usize) {
        // SAFETY: `ptr` and `len` come from a single successful `mmap` and are unmapped once.
        unsafe { libc::munmap(ptr.as_ptr().cast(), len); }
    }

    pub(super) fn clone_ro_handle(fd: &OwnedFd) -> Result<OwnedFd> {
        fd.try_clone().map_err(Error::os("duplicate shared slab fd"))
    }
}

#[cfg(windows)]
mod sys {
    use super::{Mapping, invalid_input};
    use crate::{Error, Result};
    use std::{io, os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle}, ptr::{self, NonNull}};
    use windows_sys::Win32::{
        Foundation::{DuplicateHandle, HANDLE, INVALID_HANDLE_VALUE},
        System::{
            Memory::{
                CreateFileMappingW, FILE_MAP, FILE_MAP_READ, FILE_MAP_WRITE,
                MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
            },
            Threading::GetCurrentProcess,
        },
    };

    pub(super) fn create_rw(_name: &str, len: usize) -> Result<(OwnedHandle, Mapping)> {
        let size = u64::try_from(len)
            .map_err(|_| invalid_input("create shared slab", "length exceeds u64::MAX"))?;
        // SAFETY: anonymous pagefile-backed section with validated non-zero size.
        let raw = unsafe {
            CreateFileMappingW(INVALID_HANDLE_VALUE, ptr::null(), PAGE_READWRITE, (size >> 32) as u32, size as u32, ptr::null())
        };
        if raw.is_null() { return Err(Error::os("create shared slab")(io::Error::last_os_error())); }
        // SAFETY: `CreateFileMappingW` returned a newly owned non-null section handle.
        let handle = unsafe { OwnedHandle::from_raw_handle(raw) };
        let mapping = map_view(&handle, len, FILE_MAP_READ | FILE_MAP_WRITE)?;
        Ok((handle, mapping))
    }

    pub(super) fn seal_handle(handle: OwnedHandle) -> Result<OwnedHandle> { clone_ro_handle(&handle) }
    pub(super) fn map_ro(handle: &OwnedHandle, len: usize) -> Result<Mapping> { map_view(handle, len, FILE_MAP_READ) }

    fn map_view(handle: &OwnedHandle, len: usize, access: FILE_MAP) -> Result<Mapping> {
        // SAFETY: `handle` is a live section handle; `MapViewOfFile` validates `len` and rights.
        let view = unsafe { MapViewOfFile(handle.as_raw_handle(), access, 0, 0, len) };
        let Some(ptr) = NonNull::new(view.Value.cast::<u8>()) else {
            return Err(Error::os("map shared slab")(io::Error::last_os_error()));
        };
        Ok(Mapping { ptr, len })
    }

    pub(super) fn unmap(ptr: NonNull<u8>, _len: usize) {
        // SAFETY: `ptr` was returned by `MapViewOfFile` and is unmapped once on drop.
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: ptr.as_ptr().cast() }); }
    }

    pub(super) fn clone_ro_handle(handle: &OwnedHandle) -> Result<OwnedHandle> {
        let mut target: HANDLE = ptr::null_mut();
        // SAFETY: `GetCurrentProcess()` is the current pseudo-handle, `handle` is live, and
        // `FILE_MAP_READ` without `DUPLICATE_SAME_ACCESS` enforces read-only mapping rights.
        let ok = unsafe {
            let cur = GetCurrentProcess();
            DuplicateHandle(cur, handle.as_raw_handle(), cur, &mut target, FILE_MAP_READ, 0, 0)
        };
        if ok == 0 || target.is_null() {
            return Err(Error::os("duplicate read-only shared slab handle")(io::Error::last_os_error()));
        }
        // SAFETY: `DuplicateHandle` succeeded and transferred ownership of `target`.
        Ok(unsafe { OwnedHandle::from_raw_handle(target) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FOUR_MIB: usize = 4 * 1024 * 1024;
    fn pattern_byte(i: usize) -> u8 { ((i.wrapping_mul(131)) ^ (i >> 8) ^ (i >> 16) ^ 0x5A) as u8 }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_slab_is_sealed_while_a_program_starts() {
        use std::os::unix::process::CommandExt;
        let slab = SharedSlab::create("cozy-seal-fork", 4096).unwrap();
        let (forked, child) = std::sync::mpsc::channel();
        let (mut said, says) = std::io::pipe().unwrap();
        let mut program = std::process::Command::new("true");
        // SAFETY: only calls that are safe between fork and exec.
        unsafe { program.pre_exec(move || { (&says).write_all(b"x")?; libc::usleep(500_000); Ok(()) }) };
        std::thread::spawn(move || forked.send(program.status()).unwrap());
        said.read_exact(&mut [0]).unwrap();
        slab.seal().unwrap();
        assert!(child.recv().unwrap().unwrap().success());
    }

    #[test]
    fn shared_slab_4mib_seal_ipc_roundtrip_and_drop() {
        let label = format!("cozy-shm-roundtrip-{}", std::process::id());
        let mut slab = SharedSlab::create(&label, FOUR_MIB).expect("create 4 MiB slab");
        assert_eq!(slab.len(), FOUR_MIB);
        assert!(!slab.is_empty());
        for (i, byte) in slab.as_mut_slice().iter_mut().enumerate() { *byte = pattern_byte(i); }

        let ro = slab.seal().expect("seal 4 MiB slab");
        let (tx, rx) = crate::ipc::pair().expect("create local IPC pair");
        send_slab_fd(&tx, &ro).expect("send slab fd");
        let worker = recv_slab_fd(&rx).expect("recv and map slab ro");

        assert_eq!(worker.len(), FOUR_MIB);
        assert_ne!(worker.as_ptr(), ro.as_ptr());
        assert_eq!(worker.as_slice(), ro.as_slice());

        // Drop owner view first; worker view remains valid and byte-for-byte identical.
        drop(ro);
        for (i, &byte) in worker.as_slice().iter().enumerate() {
            assert_eq!(byte, pattern_byte(i), "mismatch at byte {i}");
        }
        #[cfg(target_os = "linux")]
        assert!(std::fs::read_to_string("/proc/self/maps").unwrap().contains(&label));

        drop(worker);
        #[cfg(target_os = "linux")]
        assert!(!std::fs::read_to_string("/proc/self/maps").unwrap().contains(&label));
    }

    #[test]
    fn zero_length_and_oversized_mappings_rejected() {
        assert!(SharedSlab::create("empty", 0).is_err());
        let ro = SharedSlab::create("small", 4096).unwrap().seal().unwrap();
        assert!(SharedSlabRo::from_handle(ro.export_ro_handle().unwrap(), 0).is_err());
        #[cfg(unix)]
        assert!(SharedSlabRo::from_fd(ro.export_ro_handle().unwrap(), FOUR_MIB).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_seal_write_rejects_rw_mmap_write_and_truncate() {
        use std::os::fd::AsRawFd;

        let mut slab = SharedSlab::create("cozy-seal-check", FOUR_MIB).unwrap();
        slab.as_mut_slice()[0] = 0xAB;
        let ro = slab.seal().unwrap();
        let (tx, rx) = std::os::unix::net::UnixStream::pair().unwrap();
        send_slab_fd(&tx, &ro).unwrap();
        let worker = recv_slab_fd(&rx).unwrap();
        let fd = worker.as_fd().as_raw_fd();

        // SAFETY: `fd` is a live memfd owned by `worker`.
        let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
        let required = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;
        assert_eq!(seals & required, required, "missing seals: {seals:#x}");

        let rw_prot = libc::PROT_READ | libc::PROT_WRITE;
        // SAFETY: `fd` is a live sealed memfd; PROT_WRITE MAP_SHARED must fail with EPERM.
        let rw_map = unsafe { libc::mmap(std::ptr::null_mut(), FOUR_MIB, rw_prot, libc::MAP_SHARED, fd, 0) };
        assert_eq!(rw_map, libc::MAP_FAILED);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));

        let payload = [0xFFu8; 4];
        // SAFETY: `fd` is live and `payload` is readable; write must fail with EPERM.
        let written = unsafe { libc::write(fd, payload.as_ptr().cast(), payload.len()) };
        assert_eq!(written, -1);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        // SAFETY: `fd` is live; shrink must fail with EPERM.
        let shrunk = unsafe { libc::ftruncate(fd, 4096) };
        assert_eq!(shrunk, -1);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        // SAFETY: `fd` is live; grow must fail with EPERM.
        let grown = unsafe { libc::ftruncate(fd, (FOUR_MIB * 2) as libc::off_t) };
        assert_eq!(grown, -1);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));

        if let Ok(f) = std::fs::OpenOptions::new().read(true).write(true).open(format!("/proc/self/fd/{fd}")) {
            // SAFETY: `f` is a live fd referencing the same sealed memfd.
            let m = unsafe { libc::mmap(std::ptr::null_mut(), FOUR_MIB, rw_prot, libc::MAP_SHARED, f.as_raw_fd(), 0) };
            assert_eq!(m, libc::MAP_FAILED);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        }
        assert_eq!(worker.as_slice()[0], 0xAB);
    }

    #[cfg(windows)]
    #[test]
    fn windows_sealed_handle_rejects_rw_map() {
        use windows_sys::Win32::{Foundation::ERROR_ACCESS_DENIED, System::Memory::{FILE_MAP_WRITE, MapViewOfFile}};

        let mut slab = SharedSlab::create("cozy-seal-win", FOUR_MIB).unwrap();
        slab.as_mut_slice()[0] = 0xCD;
        let ro = slab.seal().unwrap();
        let dup = ro.export_ro_handle().unwrap();
        // SAFETY: `dup` is a live FILE_MAP_READ-only section handle; FILE_MAP_WRITE must fail.
        let rw_view = unsafe { MapViewOfFile(dup.as_raw_handle(), FILE_MAP_WRITE, 0, 0, FOUR_MIB) };
        assert!(rw_view.Value.is_null());
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(ERROR_ACCESS_DENIED as i32));
        assert_eq!(SharedSlabRo::from_handle(dup, FOUR_MIB).unwrap().as_slice()[0], 0xCD);
    }
}
