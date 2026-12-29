//! What a crash can take from a Store, read off the filesystem the Store actually lives on, and
//! what the page cache holds of a file.
//!
//! An fsync protects bytes against the machine going down before its page cache is written.
//! Whether that protection is worth paying for depends on where the bytes live, and only the
//! mount can say that — never a flag, never an environment variable.
//!
//! The rule, from `statfs(2)` of the Store root (Linux):
//!
//! - **Ephemeral** — tmpfs, ramfs, overlayfs. RAM, or a container's writable layer, which the
//!   platform discards with the machine or container (a RunPod container disk is erased when
//!   the pod stops). Nothing a crash could leave behind is ever read again, and a process
//!   crash leaves the page cache intact, so no fsync is made. What a flush would also say,
//!   that the disk refused a write, isn't heard there (cl-1647).
//! - **Network** — NFS, SMB/CIFS, FUSE, Ceph, 9p, AFS, Coda, GFS2, OCFS2, Lustre, GPFS.
//!   Another machine may read it, and close-to-open is the only ordering that machine sees:
//!   bytes are flushed before their name is published, as before.
//! - **Persistent** — everything else (ext4, xfs, btrfs, zfs, ...), a `statfs` that fails,
//!   and every non-Linux platform. The safe side: it survives a crash of this machine.
#![allow(unsafe_code)]
use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    fs::File,
    io,
    ops::{Deref, DerefMut},
    path::Path,
    ptr::NonNull,
    sync::atomic::{AtomicU64, Ordering},
};

use super::FileAt;

/// What a crash can take from a filesystem's bytes, by the rule in the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiskClass {
    Ephemeral,
    Persistent,
    Network,
}

impl DiskClass {
    /// The class of the filesystem holding `path`.
    pub fn of(path: &Path) -> DiskClass {
        filesystem(path).class
    }

}

/// The filesystem holding a path: its class and the name it was recognised by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Filesystem {
    pub class: DiskClass,
    /// `ext4`, `overlayfs`, `nfs`, ...; `other` for an unrecognised magic, `unknown` when
    /// `statfs` failed or the platform has no magic.
    pub kind: &'static str,
}

/// The filesystem holding `path`, from `statfs`; Persistent and `unknown` when that fails.
#[cfg(target_os = "linux")]
pub fn filesystem(path: &Path) -> Filesystem {
    told(rustix::fs::statfs(path))
}

/// The filesystem holding `file`, as `filesystem` says it.
#[cfg(target_os = "linux")]
pub(super) fn filesystem_of(file: &File) -> Filesystem {
    told(rustix::fs::fstatfs(file))
}

#[cfg(target_os = "linux")]
fn told(stat: rustix::io::Result<rustix::fs::StatFs>) -> Filesystem {
    #[allow(clippy::unnecessary_cast)] // f_type's width differs by target
    let magic = stat.ok().map(|stat| stat.f_type as u64);
    match magic {
        Some(magic) => classify(magic & 0xffff_ffff),
        None => Filesystem {
            class: DiskClass::Persistent,
            kind: "unknown",
        },
    }
}

#[cfg(not(target_os = "linux"))]
pub fn filesystem(_path: &Path) -> Filesystem {
    Filesystem {
        class: DiskClass::Persistent,
        kind: "unknown",
    }
}

/// Superblock magics from `linux/magic.h` and the filesystems' own headers.
#[cfg(target_os = "linux")]
fn classify(magic: u64) -> Filesystem {
    use DiskClass::*;
    let (class, kind) = match magic {
        0x0102_1994 => (Ephemeral, "tmpfs"),
        0x8584_58f6 => (Ephemeral, "ramfs"),
        0x794c_7630 => (Ephemeral, "overlayfs"),
        0x6969 => (Network, "nfs"),
        0x517b => (Network, "smb"),
        0xff53_4d42 => (Network, "cifs"),
        0xfe53_4d42 => (Network, "smb2"),
        0x6573_5546 => (Network, "fuse"),
        0x00c3_6400 => (Network, "ceph"),
        0x0102_1997 => (Network, "9p"),
        0x5346_414f | 0x6b41_4653 => (Network, "afs"),
        0x7375_7245 => (Network, "coda"),
        0x0116_1970 => (Network, "gfs2"),
        0x7461_636f => (Network, "ocfs2"),
        0x0bd0_0bd0 => (Network, "lustre"),
        0x4750_4653 => (Network, "gpfs"),
        0xef53 => (Persistent, "ext4"),
        0x5846_5342 => (Persistent, "xfs"),
        0x9123_683e => (Persistent, "btrfs"),
        0x2fc1_2fc1 => (Persistent, "zfs"),
        0xf2f5_2010 => (Persistent, "f2fs"),
        _ => (Persistent, "other"),
    };
    Filesystem { class, kind }
}

/// Whether a rename over a file in `dir` reaches the disk only after the new file's bytes do, with
/// no flush asked: ext4 in its default ordered mode, whose `auto_da_alloc` writes a file renamed
/// over another before the rename commits, and anything a crash erases. Elsewhere a writer flushes
/// first (`ordered`).
#[cfg(target_os = "linux")]
pub fn renames_after_data(dir: &Path) -> bool {
    use std::{collections::HashMap, os::unix::fs::MetadataExt, sync::Mutex};
    static SEEN: Mutex<Option<HashMap<u64, bool>>> = Mutex::new(None);
    let fs = filesystem(dir);
    if fs.class == DiskClass::Ephemeral {
        return true;
    }
    let Some(dev) = std::fs::metadata(dir).ok().map(|meta| meta.dev()).filter(|_| fs.kind == "ext4") else {
        return false;
    };
    let mut seen = SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    *seen.get_or_insert_with(HashMap::new).entry(dev).or_insert_with(|| ordered_ext4(dev))
}

#[cfg(not(target_os = "linux"))]
pub fn renames_after_data(_dir: &Path) -> bool {
    false
}

/// Whether device `dev`'s ext4 orders data before a rename: neither `noauto_da_alloc` nor
/// `data=writeback` among its mount's options (`/proc/self/mountinfo`).
#[cfg(target_os = "linux")]
fn ordered_ext4(dev: u64) -> bool {
    let (major, minor) = (((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff), (dev & 0xff) | ((dev >> 12) & !0xff));
    let Ok(mounts) = std::fs::read_to_string("/proc/self/mountinfo") else { return false };
    let named = format!("{major}:{minor}");
    mounts.lines().filter(|line| line.split(' ').nth(2) == Some(named.as_str())).any(|line| {
        let options = line.split(" - ").nth(1).and_then(|rest| rest.split(' ').nth(2)).unwrap_or_default();
        !options.split(',').any(|option| option == "noauto_da_alloc" || option == "data=writeback")
    })
}

/// A second description of `file`'s inode that bypasses the page cache, or `None` where the
/// filesystem refuses it. Linux reopens through `/proc/self/fd` with `O_DIRECT`; elsewhere no
/// direct read is offered and callers read buffered.
pub fn open_direct(file: &File) -> crate::Result<Option<File>> {
    #[cfg(target_os = "linux")]
    {
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        let path = format!("/proc/self/fd/{}", file.as_raw_fd());
        Ok(File::options().read(true).custom_flags(libc::O_DIRECT).open(path).ok())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        Ok(None)
    }
}

/// Whether the page cache holds every page of `[off, off+len)`; `None` where the OS cannot say,
/// which callers treat as cold.
pub fn cached(file: &File, off: u64, len: u64) -> Option<bool> {
    cached_pages(file, off, len).map(|(held, of)| held >= of)
}

/// How many of the pages of `[off, off+len)` the page cache holds, and of how many; `None` where
/// the OS cannot say.
pub fn cached_pages(file: &File, off: u64, len: u64) -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        linux::cached_pages(file, off, len)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, off, len);
        None
    }
}

/// `cached_pages` for each of `ranges` of one file, asked together: on overlayfs, whose files report
/// no pages of their own, one mapping of their span and one `mincore(2)`, not one of each a range.
pub fn cached_pages_each(file: &File, ranges: &[(u64, u64)]) -> Vec<Option<(u64, u64)>> {
    #[cfg(target_os = "linux")]
    {
        linux::cached_pages_each(file, ranges)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        vec![None; ranges.len()]
    }
}

/// The runs of `[off, off+len)` the page cache does not hold, as `[start, end)` byte ranges clipped
/// to it, by `mincore(2)` over a mapping (it never faults one in); `None` where the OS cannot say.
pub fn uncached_runs(file: &File, off: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    #[cfg(target_os = "linux")]
    {
        linux::uncached_runs(file, off, len)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, off, len);
        None
    }
}

/// The OS's page size.
pub fn page_size() -> u64 {
    #[cfg(target_os = "linux")]
    {
        linux::page_size()
    }
    #[cfg(not(target_os = "linux"))]
    {
        4096
    }
}

/// The pages of `file` the page cache holds, as `(first page, count)` runs of [`page_size`]
/// bytes, by `mincore(2)` over a mapping (it never faults one in); empty where the OS cannot say.
pub fn cached_runs(file: &File) -> Vec<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        linux::cached_runs(file)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        vec![]
    }
}

/// Asks the kernel to read `[off, off+len)` of `file` into the page cache in the background
/// (`POSIX_FADV_WILLNEED`, macOS: `F_RDADVISE`): reclaimable cache, nothing read into this process.
/// Nothing where the OS has no such advice.
pub fn will_need(file: &File, off: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        // Advice: it reads nothing into this process.
        let _ = rustix::fs::fadvise(file, off, std::num::NonZeroU64::new(len), rustix::fs::Advice::WillNeed);
    }
    #[cfg(target_os = "macos")]
    let _ = rustix::fs::fcntl_rdadvise(file, off, len);
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (file, off, len);
    }
}

/// Advises the kernel that `[off, off+len)` of `file` will not be needed soon so it can evict
/// those pages from the OS page cache (`POSIX_FADV_DONTNEED` on Linux; no-op elsewhere).
pub fn dont_need(file: &File, off: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        if let Some(n) = std::num::NonZeroU64::new(len) {
            let _ = rustix::fs::fadvise(file, off, Some(n), rustix::fs::Advice::DontNeed);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, off, len);
    }
}

/// Required byte alignment for `O_DIRECT` weight slabs (4 KiB, matching `cozytensors/2` spec §10).
pub const DIRECT_SLAB_ALIGN: usize = 4096;

/// Maximum single transfer window submitted to the kernel per slab read (64 MiB, matching
/// `cozytensors/2` spec §10). Larger caller requests are transparently split into `<= 64 MiB`
/// direct-aligned chunks.
pub const MAX_DIRECT_SLAB_BYTES: usize = 64 * 1024 * 1024;

/// Default Linux `io_uring` submission queue depth for [`DirectSlabReader`].
const DEFAULT_SLAB_QUEUE_DEPTH: u32 = 32;

/// Owned byte buffer guaranteed to be aligned to [`DIRECT_SLAB_ALIGN`] (4 KiB) for zero-copy
/// `O_DIRECT` and `io_uring` `IORING_OP_READ_FIXED` weight slab streaming.
pub struct AlignedSlabBuf {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

// SAFETY: `AlignedSlabBuf` uniquely owns its heap allocation and has no thread-affine state.
unsafe impl Send for AlignedSlabBuf {}
// SAFETY: Shared references only allow immutable slice access to the owned allocation.
unsafe impl Sync for AlignedSlabBuf {}

impl AlignedSlabBuf {
    /// Allocate a zero-initialized buffer of `len` bytes aligned to [`DIRECT_SLAB_ALIGN`] (4 KiB).
    pub fn new_zeroed(len: usize) -> io::Result<Self> {
        let alloc_len = len.max(DIRECT_SLAB_ALIGN);
        let layout = Layout::from_size_align(alloc_len, DIRECT_SLAB_ALIGN)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        // SAFETY: `layout.size() >= DIRECT_SLAB_ALIGN > 0` and alignment is a power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("failed to allocate {alloc_len}-byte 4 KiB-aligned slab buffer"),
            ));
        };
        Ok(Self { ptr, len, layout })
    }

    /// Logical byte length of the slab buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the logical byte length is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the buffer contents as a byte slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to a live allocation of at least `self.len` initialized bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Borrow the buffer contents as a mutable byte slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` grants exclusive access to the live allocation of `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Deref for AlignedSlabBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedSlabBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for AlignedSlabBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for AlignedSlabBuf {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for AlignedSlabBuf {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `alloc_zeroed` with exact `self.layout`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// One slab read request passed to [`DirectSlabReader::read_batch`].
pub struct SlabReadRequest<'a> {
    pub offset: u64,
    pub buf: &'a mut [u8],
}

/// Execution backend selected for a [`DirectSlabReader`] or [`DirectSlabPool`] read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabReadBackend {
    /// Linux `io_uring` (`IORING_OP_READ` / `IORING_OP_READ_FIXED`) over an `O_DIRECT` fd.
    IoUringDirect,
    /// Linux `pread` over an `O_DIRECT` fd (used when `io_uring` is unavailable/blocked).
    PreadDirect,
    /// Portable positioned `FileAt::read_exact_at` + `POSIX_FADV_DONTNEED` page-cache eviction.
    BufferedDontNeed,
}

/// Cumulative I/O telemetry snapshot for a [`DirectSlabReader`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlabReadStats {
    pub direct_bytes: u64,
    pub fallback_bytes: u64,
    pub io_uring_ops: u64,
    pub pread_direct_ops: u64,
    pub buffered_ops: u64,
}

#[derive(Default)]
struct SlabReadCounters {
    direct_bytes: AtomicU64,
    fallback_bytes: AtomicU64,
    io_uring_ops: AtomicU64,
    pread_direct_ops: AtomicU64,
    buffered_ops: AtomicU64,
}

impl SlabReadCounters {
    fn record(&self, backend: SlabReadBackend, bytes: u64, ops: u64) {
        match backend {
            SlabReadBackend::IoUringDirect => {
                self.direct_bytes.fetch_add(bytes, Ordering::Relaxed);
                self.io_uring_ops.fetch_add(ops, Ordering::Relaxed);
            }
            SlabReadBackend::PreadDirect => {
                self.direct_bytes.fetch_add(bytes, Ordering::Relaxed);
                self.pread_direct_ops.fetch_add(ops, Ordering::Relaxed);
            }
            SlabReadBackend::BufferedDontNeed => {
                self.fallback_bytes.fetch_add(bytes, Ordering::Relaxed);
                self.buffered_ops.fetch_add(ops, Ordering::Relaxed);
            }
        }
    }

    fn snapshot(&self) -> SlabReadStats {
        SlabReadStats {
            direct_bytes: self.direct_bytes.load(Ordering::Relaxed),
            fallback_bytes: self.fallback_bytes.load(Ordering::Relaxed),
            io_uring_ops: self.io_uring_ops.load(Ordering::Relaxed),
            pread_direct_ops: self.pread_direct_ops.load(Ordering::Relaxed),
            buffered_ops: self.buffered_ops.load(Ordering::Relaxed),
        }
    }
}

/// Direct NVMe weight-slab reader for streaming 4 KiB-aligned `<= 64 MiB` slabs directly into
/// caller-provided page-aligned (or CUDA pinned host) buffers with zero OS page-cache pollution.
///
/// - On Linux: uses `io_uring` over an `O_DIRECT` file descriptor when permitted by the kernel,
///   falling back transparently to `pread(O_DIRECT)` if `io_uring` is unavailable/blocked, and
///   to buffered `pread` + `POSIX_FADV_DONTNEED` for unaligned requests or filesystems that
///   refuse `O_DIRECT` (such as `tmpfs`).
/// - On macOS / Windows: portable positioned [`FileAt::read_exact_at`] implementation.
pub struct DirectSlabReader {
    buffered: File,
    direct: Option<File>,
    align: usize,
    #[cfg(target_os = "linux")]
    uring: Option<std::sync::Mutex<linux::IoUringDirectQueue>>,
    counters: SlabReadCounters,
}

impl DirectSlabReader {
    /// Open a direct slab reader over an already-open read handle using the default queue depth.
    pub fn open(file: &File) -> io::Result<Self> {
        Self::open_with_queue_depth(file, DEFAULT_SLAB_QUEUE_DEPTH)
    }

    /// Open a direct slab reader over `path` using the default queue depth.
    pub fn open_path(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        Self::open(&file)
    }

    /// Open a direct slab reader with an explicit Linux `io_uring` submission queue depth.
    pub fn open_with_queue_depth(file: &File, queue_depth: u32) -> io::Result<Self> {
        let buffered = file.try_clone()?;
        let direct = open_direct(&buffered).ok().flatten();
        let align = DIRECT_SLAB_ALIGN.max(page_size() as usize);
        #[cfg(target_os = "linux")]
        let uring = if direct.is_some() {
            linux::IoUringDirectQueue::new(queue_depth.clamp(1, 256))
                .ok()
                .map(std::sync::Mutex::new)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        let _ = queue_depth;
        Ok(Self {
            buffered,
            direct,
            align,
            #[cfg(target_os = "linux")]
            uring,
            counters: SlabReadCounters::default(),
        })
    }

    /// Required alignment (in bytes) for zero-copy `O_DIRECT` transfers (always a multiple of 4 KiB).
    #[inline]
    pub fn align(&self) -> usize {
        self.align
    }

    /// Returns `true` when an `O_DIRECT` descriptor was successfully opened for this file.
    #[inline]
    pub fn has_direct_fd(&self) -> bool {
        self.direct.is_some()
    }

    /// Returns `true` when Linux `io_uring` is active on top of the `O_DIRECT` descriptor.
    #[inline]
    pub fn has_io_uring(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.uring.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Cumulative byte and operation counters recorded by this reader.
    pub fn stats(&self) -> SlabReadStats {
        self.counters.snapshot()
    }

    /// Returns `true` iff `(offset, buf)` satisfies `O_DIRECT` offset, pointer, and length alignment.
    #[inline]
    pub fn is_direct_aligned(&self, offset: u64, buf: &[u8]) -> bool {
        let a = self.align;
        !buf.is_empty()
            && offset.is_multiple_of(a as u64)
            && (buf.as_ptr() as usize).is_multiple_of(a)
            && buf.len().is_multiple_of(a)
    }

    /// Read `buf.len()` bytes starting at `offset` directly into `buf`.
    ///
    /// Splits reads larger than [`MAX_DIRECT_SLAB_BYTES`] into `<= 64 MiB` direct-aligned windows.
    /// Automatically falls back to buffered `FileAt::read_exact_at` + [`dont_need`] when the
    /// request is unaligned or the underlying filesystem rejects `O_DIRECT`.
    pub fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<SlabReadBackend> {
        if buf.is_empty() {
            return Ok(self.preferred_backend());
        }
        let mut req = [SlabReadRequest { offset, buf }];
        self.read_batch(&mut req)
    }

    /// Submit a batch of positioned slab reads, coalescing all `O_DIRECT`-eligible slabs into
    /// Linux `io_uring` submission waves (keeping NVMe queue depth high) and servicing any
    /// unaligned requests via buffered `pread` + [`dont_need`].
    pub fn read_batch(&self, requests: &mut [SlabReadRequest<'_>]) -> io::Result<SlabReadBackend> {
        if requests.is_empty() || requests.iter().all(|r| r.buf.is_empty()) {
            return Ok(self.preferred_backend());
        }

        #[cfg(target_os = "linux")]
        {
            if let Some(direct_fd) = self.direct.as_ref() {
                let mut saw_uring = false;
                let mut saw_pread = false;
                let mut saw_buffered = false;

                // Collect chunked views of direct-eligible requests so every kernel submission stays
                // `<= MAX_DIRECT_SLAB_BYTES` and 4 KiB-aligned.
                let mut direct_slices: Vec<(u64, &mut [u8])> = Vec::new();
                let mut buffered_slices: Vec<(u64, &mut [u8])> = Vec::new();

                for req in requests.iter_mut() {
                    if req.buf.is_empty() {
                        continue;
                    }
                    if self.is_direct_aligned(req.offset, req.buf) {
                        let chunk_cap = MAX_DIRECT_SLAB_BYTES - (MAX_DIRECT_SLAB_BYTES % self.align);
                        let mut cur_off = req.offset;
                        for chunk in req.buf.chunks_mut(chunk_cap) {
                            let chunk_len = chunk.len() as u64;
                            direct_slices.push((cur_off, chunk));
                            cur_off = cur_off.checked_add(chunk_len).ok_or_else(|| {
                                io::Error::new(io::ErrorKind::InvalidInput, "slab offset overflow")
                            })?;
                        }
                    } else {
                        buffered_slices.push((req.offset, req.buf));
                    }
                }

                if !direct_slices.is_empty() {
                    let mut retry_with_pread = false;
                    let mut retry_with_buffered = false;
                    if let Some(uring_mutex) = self.uring.as_ref() {
                        let mut uring = uring_mutex
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        match uring.read_direct_batch(direct_fd, &mut direct_slices) {
                            Ok(bytes) => {
                                saw_uring = true;
                                self.counters.record(
                                    SlabReadBackend::IoUringDirect,
                                    bytes,
                                    direct_slices.len() as u64,
                                );
                            }
                            Err(linux::UringReadError::Unsupported) => {
                                retry_with_pread = true;
                            }
                            Err(linux::UringReadError::DirectRejected) => {
                                retry_with_buffered = true;
                            }
                            Err(linux::UringReadError::Io(e)) => return Err(e),
                        }
                    } else {
                        retry_with_pread = true;
                    }

                    if retry_with_pread {
                        match read_direct_pread_batch(direct_fd, &mut direct_slices) {
                            Ok(bytes) => {
                                saw_pread = true;
                                self.counters.record(
                                    SlabReadBackend::PreadDirect,
                                    bytes,
                                    direct_slices.len() as u64,
                                );
                            }
                            Err(e) if is_direct_rejection(&e) => {
                                retry_with_buffered = true;
                            }
                            Err(e) => return Err(e),
                        }
                    }

                    if retry_with_buffered {
                        for (off, slice) in direct_slices {
                            self.read_buffered_dont_need(off, slice)?;
                            saw_buffered = true;
                        }
                    }
                }

                for (off, slice) in buffered_slices {
                    self.read_buffered_dont_need(off, slice)?;
                    saw_buffered = true;
                }

                return Ok(if saw_uring && !saw_pread && !saw_buffered {
                    SlabReadBackend::IoUringDirect
                } else if (saw_uring || saw_pread) && !saw_buffered {
                    SlabReadBackend::PreadDirect
                } else {
                    SlabReadBackend::BufferedDontNeed
                });
            }
        }

        for req in requests.iter_mut() {
            if !req.buf.is_empty() {
                self.read_buffered_dont_need(req.offset, req.buf)?;
            }
        }
        Ok(SlabReadBackend::BufferedDontNeed)
    }

    fn read_buffered_dont_need(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.buffered.read_exact_at(buf, offset)?;
        dont_need(&self.buffered, offset, buf.len() as u64);
        self.counters
            .record(SlabReadBackend::BufferedDontNeed, buf.len() as u64, 1);
        Ok(())
    }

    fn preferred_backend(&self) -> SlabReadBackend {
        if self.has_io_uring() {
            SlabReadBackend::IoUringDirect
        } else if self.has_direct_fd() {
            SlabReadBackend::PreadDirect
        } else {
            SlabReadBackend::BufferedDontNeed
        }
    }
}

/// Safe RAII pool of 4 KiB-aligned slab buffers pre-registered with Linux `io_uring`
/// (`IORING_REGISTER_BUFFERS`) for true zero-copy `IORING_OP_READ_FIXED` weight streaming.
///
/// Falls back cleanly to [`DirectSlabReader::read_batch`] when `io_uring` fixed-buffer
/// registration is unavailable (non-Linux, seccomp-restricted containers, or unaligned reads).
pub struct DirectSlabPool {
    // Field drop order is load-bearing: `uring` (which unregisters buffers and closes the ring fd)
    // MUST drop before `slots` so the kernel never observes freed buffer memory.
    #[cfg(target_os = "linux")]
    uring: Option<linux::IoUringDirectQueue>,
    reader: DirectSlabReader,
    slots: Vec<AlignedSlabBuf>,
    slot_bytes: usize,
}

impl DirectSlabPool {
    /// Create a fixed-buffer direct slab pool of `slot_count` 4 KiB-aligned buffers (`slot_bytes`
    /// each, `<= MAX_DIRECT_SLAB_BYTES`) over `file`.
    pub fn open(file: &File, slot_count: usize, slot_bytes: usize) -> io::Result<Self> {
        if slot_count == 0 || slot_count > u16::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("DirectSlabPool slot_count={slot_count} must be in 1..={}", u16::MAX),
            ));
        }
        if slot_bytes == 0 || slot_bytes > MAX_DIRECT_SLAB_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "DirectSlabPool slot_bytes={slot_bytes} must be in 1..={MAX_DIRECT_SLAB_BYTES}"
                ),
            ));
        }
        let reader = DirectSlabReader::open_with_queue_depth(
            file,
            (slot_count as u32).clamp(1, 256),
        )?;
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            slots.push(AlignedSlabBuf::new_zeroed(slot_bytes)?);
        }
        #[cfg(target_os = "linux")]
        let uring = if reader.has_direct_fd() {
            linux::IoUringDirectQueue::new((slot_count as u32).clamp(1, 256))
                .ok()
                .and_then(|mut q| match q.register_buffers(&slots) {
                    Ok(()) => Some(q),
                    Err(_) => None,
                })
        } else {
            None
        };
        Ok(Self {
            #[cfg(target_os = "linux")]
            uring,
            reader,
            slots,
            slot_bytes,
        })
    }

    /// Number of aligned slab slots owned by this pool.
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Capacity in bytes of each aligned slab slot.
    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Borrow the contents of slab slot `index`.
    #[inline]
    pub fn slot(&self, index: usize) -> Option<&[u8]> {
        self.slots.get(index).map(AlignedSlabBuf::as_slice)
    }

    /// Returns `true` when buffers are registered with Linux `io_uring` (`IORING_REGISTER_BUFFERS`).
    #[inline]
    pub fn has_registered_buffers(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.uring.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Read a batch of `(slot_idx, file_offset, len)` slabs into the pool's registered slots.
    ///
    /// Every `slot_idx` in `ops` must be distinct and `< slot_count()`, and every `len <= slot_bytes()`.
    /// Uses Linux `IORING_OP_READ_FIXED` over `O_DIRECT` when registered and 4 KiB-aligned,
    /// falling back transparently to `pread(O_DIRECT)` / buffered `pread` + `POSIX_FADV_DONTNEED`.
    pub fn read_fixed_batch(&mut self, ops: &[(usize, u64, usize)]) -> io::Result<SlabReadBackend> {
        if ops.is_empty() {
            return Ok(self.reader.preferred_backend());
        }
        let mut seen = vec![false; self.slots.len()];
        for &(slot_idx, _off, len) in ops {
            if slot_idx >= self.slots.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("slot_idx {slot_idx} out of range 0..{}", self.slots.len()),
                ));
            }
            if len > self.slot_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("read len {len} exceeds slot_bytes {}", self.slot_bytes),
                ));
            }
            if seen[slot_idx] {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("duplicate slot_idx {slot_idx} in read_fixed_batch"),
                ));
            }
            seen[slot_idx] = true;
        }

        #[cfg(target_os = "linux")]
        {
            let align = self.reader.align();
            let all_direct_aligned = ops.iter().all(|&(_, off, len)| {
                len == 0
                    || (off.is_multiple_of(align as u64) && len.is_multiple_of(align))
            });
            if all_direct_aligned
                && let (Some(direct_fd), Some(uring)) =
                    (self.reader.direct.as_ref(), self.uring.as_mut())
            {
                match uring.read_fixed_batch(direct_fd, &mut self.slots, ops) {
                    Ok(bytes) => {
                        self.reader.counters.record(
                            SlabReadBackend::IoUringDirect,
                            bytes,
                            ops.len() as u64,
                        );
                        return Ok(SlabReadBackend::IoUringDirect);
                    }
                    Err(linux::UringReadError::Unsupported | linux::UringReadError::DirectRejected) => {
                        // Fall through to `DirectSlabReader` fallback path below.
                    }
                    Err(linux::UringReadError::Io(e)) => return Err(e),
                }
            }
        }

        // Portable / fallback path: service each `(slot_idx, offset, len)` through `DirectSlabReader`.
        let mut backend = SlabReadBackend::IoUringDirect;
        let mut first = true;
        for &(slot_idx, off, len) in ops {
            if len == 0 {
                continue;
            }
            let used = self
                .reader
                .read_exact_at(off, &mut self.slots[slot_idx].as_mut_slice()[..len])?;
            if first {
                backend = used;
                first = false;
            } else if used == SlabReadBackend::BufferedDontNeed
                || (used == SlabReadBackend::PreadDirect
                    && backend == SlabReadBackend::IoUringDirect)
            {
                backend = used;
            }
        }
        Ok(if first {
            self.reader.preferred_backend()
        } else {
            backend
        })
    }
}

#[cfg(target_os = "linux")]
fn is_direct_rejection(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::EINVAL | libc::EOPNOTSUPP | libc::ENOSYS)
    )
}

#[cfg(target_os = "linux")]
fn read_direct_pread_batch(direct_fd: &File, slices: &mut [(u64, &mut [u8])]) -> io::Result<u64> {
    let mut total = 0u64;
    for (offset, buf) in slices.iter_mut() {
        direct_fd.read_exact_at(buf, *offset)?;
        total += buf.len() as u64;
    }
    Ok(total)
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs::File;
    use std::os::fd::AsRawFd;

    /// From `cachestat(2)`: a pure query (unlike an `RWF_NOWAIT` read, which starts readahead on
    /// a miss). Where that cannot answer, the pages are counted through a mapping: a kernel
    /// without it (< 6.5), a container whose seccomp filter refuses it, and overlayfs (a
    /// container's root), whose files report no pages of their own.
    pub(super) fn cached_pages(file: &File, off: u64, len: u64) -> Option<(u64, u64)> {
        #[repr(C)]
        struct Range {
            off: u64,
            len: u64,
        }
        #[repr(C)]
        #[derive(Default)]
        struct Stat {
            nr_cache: u64,
            nr_dirty: u64,
            nr_writeback: u64,
            nr_evicted: u64,
            nr_recently_evicted: u64,
        }
        const SYS_CACHESTAT: libc::c_long = 451;
        let page = page_size();
        let of = (off + len).div_ceil(page) - off / page;
        let range = Range { off, len };
        let mut stat = Stat::default();
        // SAFETY: the documented cachestat ABI; both structs outlive the call.
        let rc = unsafe { libc::syscall(SYS_CACHESTAT, file.as_raw_fd(), &range, &mut stat, 0) };
        if rc == 0 && (stat.nr_cache >= of || !overlay(file)) {
            return Some((stat.nr_cache.min(of), of));
        }
        resident(file, off, len, page).map(|held| (held, of))
    }

    pub(super) fn page_size() -> u64 {
        (rustix::param::page_size() as u64).max(4096)
    }

    pub(super) fn cached_runs(file: &File) -> Vec<(u64, u64)> {
        let Ok(len) = file.metadata().map(|m| m.len() as usize) else { return vec![] };
        if len == 0 {
            return vec![];
        }
        // SAFETY: a read-only shared mapping of our descriptor, unmapped below.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED {
            return vec![];
        }
        let mut pages = vec![0u8; len.div_ceil(page_size() as usize)];
        // SAFETY: the vector holds one byte per page of the mapping.
        let ok = unsafe { libc::mincore(p, len, pages.as_mut_ptr()) } == 0;
        // SAFETY: unmaps the mapping made above, which nothing else references.
        unsafe { libc::munmap(p, len) };
        if !ok {
            return vec![];
        }
        let (mut runs, mut start) = (vec![], None);
        for (i, byte) in pages.iter().chain([&0]).enumerate() {
            match (byte & 1 == 1, start) {
                (true, None) => start = Some(i),
                (false, Some(s)) => {
                    runs.push((s as u64, (i - s) as u64));
                    start = None;
                }
                _ => (),
            }
        }
        runs
    }

    fn overlay(file: &File) -> bool {
        const OVERLAYFS_SUPER_MAGIC: i64 = 0x794c7630;
        #[allow(clippy::unnecessary_cast)] // f_type is not an i64 on every target
        rustix::fs::fstatfs(file).is_ok_and(|fs| fs.f_type as i64 == OVERLAYFS_SUPER_MAGIC)
    }

    pub(super) fn cached_pages_each(file: &File, ranges: &[(u64, u64)]) -> Vec<Option<(u64, u64)>> {
        let (Some(from), Some(to)) = (ranges.iter().map(|r| r.0).min(), ranges.iter().map(|r| r.0 + r.1).max()) else {
            return Vec::new();
        };
        if !overlay(file) {
            return ranges.iter().map(|&(off, len)| cached_pages(file, off, len)).collect();
        }
        // mincore(2) looks up every page it is asked of in the page cache, ~1 ms a 64 MiB chunk: asked
        // of every page, it cost a load 17-24 ms a GB on an RTX 4090 pod (cl-1318). A range's share
        // held, from `SAMPLES` of its pages spread over it, is what its read needs.
        let page = page_size();
        let start = from - from % page;
        let n = (to - start) as usize;
        // SAFETY: a read-only shared mapping of our descriptor, unmapped below; nothing faults it in.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), n, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), start as libc::off_t) };
        if p == libc::MAP_FAILED {
            return vec![None; ranges.len()];
        }
        let held = |at: u64, pages: u64| -> Option<u64> {
            let mut core = vec![0u8; pages as usize];
            // SAFETY: `[at, at + pages)` lies inside the mapping, and `core` holds a byte a page.
            let ok = unsafe { libc::mincore(p.cast::<u8>().add((at * page) as usize).cast(), (pages * page) as usize, core.as_mut_ptr()) } == 0;
            ok.then(|| core.iter().filter(|b| *b & 1 == 1).count() as u64)
        };
        let out = ranges.iter().map(|&(off, len)| {
            let (first, end) = (off / page - start / page, (off + len).div_ceil(page) - start / page);
            let of = end - first;
            if of <= SAMPLES {
                return held(first, of).map(|h| (h, of));
            }
            let hits = (0..SAMPLES).map(|i| held(first + i * of / SAMPLES, 1)).sum::<Option<u64>>()?;
            Some((hits * of / SAMPLES, of))
        }).collect();
        // SAFETY: unmaps the mapping made above, which nothing else references.
        unsafe { libc::munmap(p, n) };
        out
    }

    /// Pages of a range `cached_pages_each` asks of overlayfs, at most.
    const SAMPLES: u64 = 8;

    pub(super) fn uncached_runs(file: &File, off: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        let page = page_size();
        let start = off - off % page;
        let core = residency(file, start, (off + len - start) as usize, page)?;
        let (end, mut runs, mut open) = (off + len, Vec::new(), None);
        for (i, byte) in core.iter().chain([&1]).enumerate() {
            let at = (start + i as u64 * page).clamp(off, end);
            match (byte & 1 == 0 && i < core.len(), open) {
                (true, None) => open = Some(at),
                (false, Some(from)) => {
                    runs.push((from, at));
                    open = None;
                }
                _ => (),
            }
        }
        Some(runs)
    }

    /// The pages of `[off, off+len)` in core, by `mincore(2)` over a mapping (never faults).
    fn resident(file: &File, off: u64, len: u64, page: u64) -> Option<u64> {
        let start = off - off % page;
        residency(file, start, (off + len - start) as usize, page).map(|pages| pages.iter().filter(|b| *b & 1 == 1).count() as u64)
    }

    /// `mincore(2)`'s vector for `n` bytes of `file` from `start` (page aligned), over a mapping.
    fn residency(file: &File, start: u64, n: usize, page: u64) -> Option<Vec<u8>> {
        if n == 0 {
            return Some(Vec::new());
        }
        // SAFETY: a read-only shared mapping of our descriptor, unmapped below.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                n,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                start as libc::off_t,
            )
        };
        if p == libc::MAP_FAILED {
            return None;
        }
        let mut pages = vec![0u8; n.div_ceil(page as usize)];
        // SAFETY: the vector holds one byte per page of the mapping.
        let ok = unsafe { libc::mincore(p, n, pages.as_mut_ptr()) } == 0;
        // SAFETY: unmaps the mapping made above, which nothing else references.
        unsafe { libc::munmap(p, n) };
        ok.then_some(pages)
    }

    // =========================================================================
    // Minimal Linux `io_uring` UAPI direct slab reader (`IORING_OP_READ` and
    // `IORING_OP_READ_FIXED` via `IORING_REGISTER_BUFFERS`), zero extra crates.
    // =========================================================================

    const IORING_OP_READ_FIXED: u8 = 4;
    const IORING_OP_READ: u8 = 22;
    const IORING_ENTER_GETEVENTS: u32 = 1;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1;
    const IORING_REGISTER_BUFFERS: libc::c_uint = 0;
    const IORING_UNREGISTER_BUFFERS: libc::c_uint = 1;
    const IORING_OFF_SQ_RING: u64 = 0;
    const IORING_OFF_CQ_RING: u64 = 0x8000_0000;
    const IORING_OFF_SQES: u64 = 0x1000_0000;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        addr3: u64,
        _pad2: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    const _: () = assert!(std::mem::size_of::<IoUringParams>() == 120);
    const _: () = assert!(std::mem::size_of::<IoUringSqe>() == 64);
    const _: () = assert!(std::mem::size_of::<IoUringCqe>() == 16);

    pub(super) enum UringReadError {
        /// Kernel does not support the opcode or `io_uring` operation; fall back to `pread(O_DIRECT)`.
        Unsupported,
        /// Underlying filesystem rejected `O_DIRECT` alignment/flags; fall back to buffered + `dont_need`.
        DirectRejected,
        /// Genuine I/O failure (e.g., `UnexpectedEof`, `EIO`).
        Io(std::io::Error),
    }

    pub(super) struct IoUringDirectQueue {
        fd: libc::c_int,
        sq_ring_ptr: *mut u8,
        sq_ring_len: usize,
        cq_ring_ptr: *mut u8,
        cq_ring_len: usize,
        sqes_ptr: *mut IoUringSqe,
        sqes_len: usize,
        sq_entries: u32,
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
        buffers_registered: bool,
    }

    // SAFETY: `IoUringDirectQueue` owns its file descriptor and mmap regions exclusively and is
    // only accessed under exclusive `&mut self` (or via a `Mutex`).
    unsafe impl Send for IoUringDirectQueue {}

    impl IoUringDirectQueue {
        pub(super) fn new(entries: u32) -> std::io::Result<Self> {
            let mut params = IoUringParams::default();
            // SAFETY: `SYS_io_uring_setup` ABI takes `(entries, *mut IoUringParams)`.
            let fd = unsafe {
                libc::syscall(libc::SYS_io_uring_setup, entries, &mut params as *mut IoUringParams)
            };
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let fd = fd as libc::c_int;

            let sq_sz = params.sq_off.array as usize
                + params.sq_entries as usize * std::mem::size_of::<u32>();
            let cq_sz = params.cq_off.cqes as usize
                + params.cq_entries as usize * std::mem::size_of::<IoUringCqe>();
            let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            let sq_ring_len = if single_mmap { sq_sz.max(cq_sz) } else { sq_sz };

            // SAFETY: Valid `io_uring` fd and documented `IORING_OFF_SQ_RING` mmap offset.
            let sq_raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    sq_ring_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    fd,
                    IORING_OFF_SQ_RING as libc::off_t,
                )
            };
            if sq_raw == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error();
                // SAFETY: `fd` is owned and open.
                unsafe { libc::close(fd) };
                return Err(err);
            }
            let sq_ring_ptr = sq_raw.cast::<u8>();

            let (cq_ring_ptr, cq_ring_len) = if single_mmap {
                (sq_ring_ptr, 0usize)
            } else {
                // SAFETY: Valid `io_uring` fd and documented `IORING_OFF_CQ_RING` mmap offset.
                let cq_raw = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        cq_sz,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_POPULATE,
                        fd,
                        IORING_OFF_CQ_RING as libc::off_t,
                    )
                };
                if cq_raw == libc::MAP_FAILED {
                    let err = std::io::Error::last_os_error();
                    // SAFETY: Unmap SQ ring and close `fd` on setup failure.
                    unsafe {
                        libc::munmap(sq_ring_ptr.cast(), sq_ring_len);
                        libc::close(fd);
                    }
                    return Err(err);
                }
                (cq_raw.cast::<u8>(), cq_sz)
            };

            let sqes_len = params.sq_entries as usize * std::mem::size_of::<IoUringSqe>();
            // SAFETY: Valid `io_uring` fd and documented `IORING_OFF_SQES` mmap offset.
            let sqes_raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    sqes_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    fd,
                    IORING_OFF_SQES as libc::off_t,
                )
            };
            if sqes_raw == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error();
                // SAFETY: Unmap previously mapped rings and close `fd` on setup failure.
                unsafe {
                    if cq_ring_len > 0 {
                        libc::munmap(cq_ring_ptr.cast(), cq_ring_len);
                    }
                    libc::munmap(sq_ring_ptr.cast(), sq_ring_len);
                    libc::close(fd);
                }
                return Err(err);
            }

            Ok(Self {
                fd,
                sq_ring_ptr,
                sq_ring_len,
                cq_ring_ptr,
                cq_ring_len,
                sqes_ptr: sqes_raw.cast::<IoUringSqe>(),
                sqes_len,
                sq_entries: params.sq_entries,
                sq_off: params.sq_off,
                cq_off: params.cq_off,
                buffers_registered: false,
            })
        }

        pub(super) fn register_buffers(
            &mut self,
            slots: &[super::AlignedSlabBuf],
        ) -> std::io::Result<()> {
            let iovecs: Vec<libc::iovec> = slots
                .iter()
                .map(|b| libc::iovec {
                    iov_base: b.as_ptr().cast_mut().cast(),
                    iov_len: b.layout.size(),
                })
                .collect();
            // SAFETY: `iovecs` remains valid for the duration of the syscall and points to the
            // caller's owned `AlignedSlabBuf` backing regions, which outlive `self`.
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_register,
                    self.fd,
                    IORING_REGISTER_BUFFERS,
                    iovecs.as_ptr(),
                    iovecs.len() as libc::c_uint,
                )
            };
            if rc < 0 {
                return Err(std::io::Error::last_os_error());
            }
            self.buffers_registered = true;
            Ok(())
        }

        pub(super) fn read_direct_batch(
            &mut self,
            direct_fd: &File,
            slices: &mut [(u64, &mut [u8])],
        ) -> Result<u64, UringReadError> {
            let raw_fd = direct_fd.as_raw_fd();
            let mut progress = vec![0usize; slices.len()];
            let mut total_bytes = 0u64;

            loop {
                let mut wave: Vec<usize> = Vec::new();
                for (i, (_, buf)) in slices.iter().enumerate() {
                    if progress[i] < buf.len() {
                        wave.push(i);
                        if wave.len() == self.sq_entries as usize {
                            break;
                        }
                    }
                }
                if wave.is_empty() {
                    return Ok(total_bytes);
                }

                self.submit_and_reap_wave(
                    &wave,
                    |idx| {
                        let (off, buf) = &mut slices[idx];
                        let done = progress[idx];
                        let rem = &mut buf[done..];
                        IoUringSqe {
                            opcode: IORING_OP_READ,
                            fd: raw_fd,
                            off: *off + done as u64,
                            addr: rem.as_mut_ptr() as u64,
                            len: rem.len() as u32,
                            user_data: idx as u64,
                            ..IoUringSqe::default()
                        }
                    },
                    &mut progress,
                    &mut total_bytes,
                )?;
            }
        }

        pub(super) fn read_fixed_batch(
            &mut self,
            direct_fd: &File,
            slots: &mut [super::AlignedSlabBuf],
            ops: &[(usize, u64, usize)],
        ) -> Result<u64, UringReadError> {
            if !self.buffers_registered {
                return Err(UringReadError::Unsupported);
            }
            let raw_fd = direct_fd.as_raw_fd();
            let mut progress = vec![0usize; ops.len()];
            let mut total_bytes = 0u64;

            loop {
                let mut wave: Vec<usize> = Vec::new();
                for (i, &(_, _, len)) in ops.iter().enumerate() {
                    if progress[i] < len {
                        wave.push(i);
                        if wave.len() == self.sq_entries as usize {
                            break;
                        }
                    }
                }
                if wave.is_empty() {
                    return Ok(total_bytes);
                }

                self.submit_and_reap_wave(
                    &wave,
                    |op_idx| {
                        let (slot_idx, off, len) = ops[op_idx];
                        let done = progress[op_idx];
                        let rem = &mut slots[slot_idx].as_mut_slice()[done..len];
                        IoUringSqe {
                            opcode: IORING_OP_READ_FIXED,
                            fd: raw_fd,
                            off: off + done as u64,
                            addr: rem.as_mut_ptr() as u64,
                            len: rem.len() as u32,
                            user_data: op_idx as u64,
                            buf_index: slot_idx as u16,
                            ..IoUringSqe::default()
                        }
                    },
                    &mut progress,
                    &mut total_bytes,
                )?;
            }
        }

        fn submit_and_reap_wave(
            &mut self,
            wave: &[usize],
            mut build_sqe: impl FnMut(usize) -> IoUringSqe,
            progress: &mut [usize],
            total_bytes: &mut u64,
        ) -> Result<(), UringReadError> {
            use std::sync::atomic::{AtomicU32, Ordering};

            // SAFETY: Ring offsets come directly from the kernel's `IoUringParams` within our live
            // mmap regions (`sq_ring_ptr`, `cq_ring_ptr`, `sqes_ptr`).
            let (sq_head, sq_tail, sq_mask, sq_array, cq_head, cq_tail, cq_mask, cqes) = unsafe {
                let sq_head = &*self.sq_ring_ptr.add(self.sq_off.head as usize).cast::<AtomicU32>();
                let sq_tail = &*self.sq_ring_ptr.add(self.sq_off.tail as usize).cast::<AtomicU32>();
                let sq_mask = *self
                    .sq_ring_ptr
                    .add(self.sq_off.ring_mask as usize)
                    .cast::<u32>();
                let sq_array = self.sq_ring_ptr.add(self.sq_off.array as usize).cast::<u32>();
                let cq_head = &*self.cq_ring_ptr.add(self.cq_off.head as usize).cast::<AtomicU32>();
                let cq_tail = &*self.cq_ring_ptr.add(self.cq_off.tail as usize).cast::<AtomicU32>();
                let cq_mask = *self
                    .cq_ring_ptr
                    .add(self.cq_off.ring_mask as usize)
                    .cast::<u32>();
                let cqes = self
                    .cq_ring_ptr
                    .add(self.cq_off.cqes as usize)
                    .cast::<IoUringCqe>();
                (sq_head, sq_tail, sq_mask, sq_array, cq_head, cq_tail, cq_mask, cqes)
            };

            let orig_tail = sq_tail.load(Ordering::Relaxed);
            let mut tail = orig_tail;
            for &req_idx in wave {
                let slot = tail & sq_mask;
                // SAFETY: `slot < sq_entries`; we exclusively own this queue and wave <= sq_entries.
                unsafe {
                    self.sqes_ptr.add(slot as usize).write(build_sqe(req_idx));
                    sq_array.add(slot as usize).write(slot);
                }
                tail = tail.wrapping_add(1);
            }
            sq_tail.store(tail, Ordering::Release);

            // Always reap ALL CQEs for the submitted wave before returning any error so the kernel
            // never writes into a caller buffer after this function returns.
            let mut completed = 0usize;
            let mut first_err: Option<UringReadError> = None;

            while completed < wave.len() {
                let to_submit = tail.wrapping_sub(sq_head.load(Ordering::Acquire));
                let min_complete = (wave.len() - completed) as u32;
                // SAFETY: `self.fd` is a valid `io_uring` fd; all SQE buffers remain alive until
                // this loop finishes reaping every submitted CQE.
                let rc = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_enter,
                        self.fd,
                        to_submit,
                        min_complete,
                        IORING_ENTER_GETEVENTS,
                        std::ptr::null::<libc::c_void>(),
                        0usize,
                    )
                };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EINTR) {
                        // Continue draining any CQEs that arrived before retrying enter.
                    } else if to_submit == wave.len() as u32 && completed == 0 {
                        // Nothing was consumed by the kernel; roll back `sq_tail` cleanly.
                        sq_tail.store(orig_tail, Ordering::Release);
                        return Err(match err.raw_os_error() {
                            Some(libc::ENOSYS | libc::EOPNOTSUPP | libc::EPERM) => {
                                UringReadError::Unsupported
                            }
                            Some(libc::EINVAL) => UringReadError::DirectRejected,
                            _ => UringReadError::Io(err),
                        });
                    } else if first_err.is_none() {
                        first_err = Some(UringReadError::Io(err));
                    }
                }

                let mut head = cq_head.load(Ordering::Relaxed);
                let cqe_tail = cq_tail.load(Ordering::Acquire);
                while head != cqe_tail {
                    // SAFETY: `head & cq_mask < cq_entries` and `head != cqe_tail` guarantees kernel published CQE.
                    let cqe = unsafe { cqes.add((head & cq_mask) as usize).read() };
                    head = head.wrapping_add(1);
                    completed += 1;

                    let req_idx = cqe.user_data as usize;
                    if cqe.res < 0 {
                        let errno = -cqe.res;
                        if errno != libc::EINTR && errno != libc::EAGAIN && first_err.is_none() {
                            first_err = Some(match errno {
                                libc::ENOSYS | libc::EOPNOTSUPP => UringReadError::Unsupported,
                                libc::EINVAL => UringReadError::DirectRejected,
                                _ => UringReadError::Io(std::io::Error::from_raw_os_error(errno)),
                            });
                        }
                    } else if cqe.res == 0 {
                        if first_err.is_none() {
                            first_err = Some(UringReadError::Io(std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                "unexpected EOF during io_uring direct slab read",
                            )));
                        }
                    } else {
                        let n = cqe.res as usize;
                        if req_idx < progress.len() {
                            progress[req_idx] += n;
                        }
                        *total_bytes += n as u64;
                    }
                }
                cq_head.store(head, Ordering::Release);
            }

            if let Some(err) = first_err {
                return Err(err);
            }
            Ok(())
        }
    }

    impl Drop for IoUringDirectQueue {
        fn drop(&mut self) {
            if self.buffers_registered {
                // SAFETY: Unregister buffers before closing ring fd and before backing buffers drop.
                unsafe {
                    let _ = libc::syscall(
                        libc::SYS_io_uring_register,
                        self.fd,
                        IORING_UNREGISTER_BUFFERS,
                        std::ptr::null::<libc::c_void>(),
                        0 as libc::c_uint,
                    );
                }
            }
            // SAFETY: Unmap all mmaps created in `new` and close the owned `io_uring` fd.
            unsafe {
                libc::munmap(self.sqes_ptr.cast(), self.sqes_len);
                if self.cq_ring_len > 0 {
                    libc::munmap(self.cq_ring_ptr.cast(), self.cq_ring_len);
                }
                libc::munmap(self.sq_ring_ptr.cast(), self.sq_ring_len);
                libc::close(self.fd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn write_test_slab_file(len: usize) -> (tempfile::NamedTempFile, Vec<u8>) {
        let mut tmp = tempfile::NamedTempFile::new().expect("create temp slab file");
        let payload: Vec<u8> = (0..len).map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8).collect();
        tmp.write_all(&payload).expect("write payload");
        tmp.flush().expect("flush payload");
        (tmp, payload)
    }

    #[test]
    fn direct_slab_reader_reads_4k_aligned_and_detects_eof() {
        let len = DIRECT_SLAB_ALIGN * 16; // 64 KiB
        let (tmp, payload) = write_test_slab_file(len);
        let reader = DirectSlabReader::open_path(tmp.path()).expect("open DirectSlabReader");
        assert!(reader.align() >= DIRECT_SLAB_ALIGN);
        assert!(reader.align().is_power_of_two());

        let slab_len = DIRECT_SLAB_ALIGN * 4;
        let mut buf = AlignedSlabBuf::new_zeroed(slab_len).expect("alloc aligned slab");
        assert_eq!((buf.as_ptr() as usize) % DIRECT_SLAB_ALIGN, 0);
        assert!(reader.is_direct_aligned(DIRECT_SLAB_ALIGN as u64 * 2, &buf));

        let backend = reader
            .read_exact_at(DIRECT_SLAB_ALIGN as u64 * 2, &mut buf)
            .expect("4 KiB aligned read");
        assert_eq!(&buf[..], &payload[DIRECT_SLAB_ALIGN * 2..DIRECT_SLAB_ALIGN * 6]);

        let stats = reader.stats();
        match backend {
            SlabReadBackend::IoUringDirect | SlabReadBackend::PreadDirect => {
                assert_eq!(stats.direct_bytes, slab_len as u64);
                assert_eq!(stats.fallback_bytes, 0);
            }
            SlabReadBackend::BufferedDontNeed => {
                assert_eq!(stats.fallback_bytes, slab_len as u64);
            }
        }

        // Reading past EOF fails cleanly with UnexpectedEof.
        let err = reader
            .read_exact_at((len - DIRECT_SLAB_ALIGN) as u64, &mut buf)
            .expect_err("read past EOF must fail");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn direct_slab_reader_unaligned_falls_back_to_buffered_dont_need() {
        let len = DIRECT_SLAB_ALIGN * 4 + 333;
        let (tmp, payload) = write_test_slab_file(len);
        let reader = DirectSlabReader::open_path(tmp.path()).expect("open DirectSlabReader");

        // Unaligned offset and non-4K length.
        let mut unaligned = vec![0u8; 777];
        assert!(!reader.is_direct_aligned(137, &unaligned));
        let backend = reader
            .read_exact_at(137, &mut unaligned)
            .expect("unaligned read");
        assert_eq!(backend, SlabReadBackend::BufferedDontNeed);
        assert_eq!(unaligned, payload[137..137 + 777]);

        // 4 KiB-aligned offset & pointer, but non-4K length -> buffered fallback.
        let mut aligned_short = AlignedSlabBuf::new_zeroed(1500).expect("alloc short aligned");
        assert!(!reader.is_direct_aligned(DIRECT_SLAB_ALIGN as u64, &aligned_short));
        let backend = reader
            .read_exact_at(DIRECT_SLAB_ALIGN as u64, &mut aligned_short)
            .expect("short length read");
        assert_eq!(backend, SlabReadBackend::BufferedDontNeed);
        assert_eq!(
            &aligned_short[..],
            &payload[DIRECT_SLAB_ALIGN..DIRECT_SLAB_ALIGN + 1500]
        );
        assert_eq!(reader.stats().buffered_ops, 2);
        assert_eq!(reader.stats().fallback_bytes, 777 + 1500);
    }

    #[test]
    fn direct_slab_reader_multi_slab_batch_across_queue_waves_and_mixed_alignment() {
        let len = DIRECT_SLAB_ALIGN * 24;
        let (tmp, payload) = write_test_slab_file(len);
        // Tiny queue depth (2) exercises multi-wave submission across 6 aligned slabs.
        let file = tmp.reopen().expect("reopen");
        let reader = DirectSlabReader::open_with_queue_depth(&file, 2).expect("open queue_depth=2");

        let mut bufs: Vec<AlignedSlabBuf> = (0..6)
            .map(|_| AlignedSlabBuf::new_zeroed(DIRECT_SLAB_ALIGN * 2).expect("alloc"))
            .collect();
        let offsets = [
            0u64,
            DIRECT_SLAB_ALIGN as u64 * 4,
            DIRECT_SLAB_ALIGN as u64 * 10,
            DIRECT_SLAB_ALIGN as u64 * 2,
            DIRECT_SLAB_ALIGN as u64 * 18,
            DIRECT_SLAB_ALIGN as u64 * 22,
        ];
        {
            let mut reqs: Vec<SlabReadRequest<'_>> = bufs
                .iter_mut()
                .zip(offsets.iter().copied())
                .map(|(b, offset)| SlabReadRequest {
                    offset,
                    buf: b.as_mut_slice(),
                })
                .collect();
            reader.read_batch(&mut reqs).expect("multi-wave batch read");
        }
        for (buf, &off) in bufs.iter().zip(offsets.iter()) {
            let start = off as usize;
            assert_eq!(&buf[..], &payload[start..start + DIRECT_SLAB_ALIGN * 2]);
        }

        // Mixed batch: 1 aligned slab + 1 unaligned slice in the same `read_batch` call.
        let mut aligned = AlignedSlabBuf::new_zeroed(DIRECT_SLAB_ALIGN).expect("alloc");
        let mut unaligned = vec![0u8; 519];
        let backend = reader
            .read_batch(&mut [
                SlabReadRequest {
                    offset: DIRECT_SLAB_ALIGN as u64 * 5,
                    buf: aligned.as_mut_slice(),
                },
                SlabReadRequest {
                    offset: 913,
                    buf: &mut unaligned,
                },
            ])
            .expect("mixed batch read");
        assert_eq!(backend, SlabReadBackend::BufferedDontNeed);
        assert_eq!(
            &aligned[..],
            &payload[DIRECT_SLAB_ALIGN * 5..DIRECT_SLAB_ALIGN * 6]
        );
        assert_eq!(unaligned, payload[913..913 + 519]);
    }

    #[test]
    fn direct_slab_pool_registered_fixed_batch_and_validation() {
        let len = DIRECT_SLAB_ALIGN * 16;
        let (tmp, payload) = write_test_slab_file(len);
        let file = tmp.reopen().expect("reopen");
        let mut pool = DirectSlabPool::open(&file, 4, DIRECT_SLAB_ALIGN * 2)
            .expect("open DirectSlabPool");
        assert_eq!(pool.slot_count(), 4);
        assert_eq!(pool.slot_bytes(), DIRECT_SLAB_ALIGN * 2);

        let ops = [
            (0usize, 0u64, DIRECT_SLAB_ALIGN * 2),
            (2usize, DIRECT_SLAB_ALIGN as u64 * 6, DIRECT_SLAB_ALIGN),
            (3usize, DIRECT_SLAB_ALIGN as u64 * 12, DIRECT_SLAB_ALIGN * 2),
        ];
        let _backend = pool
            .read_fixed_batch(&ops)
            .expect("registered fixed-buffer batch read");
        for &(slot_idx, off, n) in &ops {
            let start = off as usize;
            assert_eq!(&pool.slot(slot_idx).unwrap()[..n], &payload[start..start + n]);
        }

        // Duplicate slot indices and out-of-range lengths must fail loudly.
        let dup_err = pool
            .read_fixed_batch(&[(1, 0, DIRECT_SLAB_ALIGN), (1, DIRECT_SLAB_ALIGN as u64, DIRECT_SLAB_ALIGN)])
            .expect_err("duplicate slot must be rejected");
        assert_eq!(dup_err.kind(), io::ErrorKind::InvalidInput);
        let oob_err = pool
            .read_fixed_batch(&[(0, 0, DIRECT_SLAB_ALIGN * 3)])
            .expect_err("oversized read must be rejected");
        assert_eq!(oob_err.kind(), io::ErrorKind::InvalidInput);
    }
}
