//! The read engine (design §13): byte ranges of files into destinations. TensorFS reads every
//! byte; a caller (varena, the Python surface) only says where they go. Raw destinations make
//! this the crate's one unsafe seam outside `platform`.
#![allow(unsafe_code)]

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod decode;
#[cfg(feature = "cuda")]
mod device;
mod host;
#[cfg(unix)]
pub(crate) mod metrics;
mod plan;
mod probe;
pub mod source;
pub mod view;

#[cfg(feature = "cuda")]
pub use device::DeviceBuffer;
#[cfg(feature = "fault-hooks")]
pub use device::fail_pieces;
pub use plan::Target;
pub use probe::{ceiling, disk, keep_ceilings_in, Ceiling};
pub use view::{Span, StoredPart};

/// `[ptr, ptr + len)` registered with this device's context: a copy from it is one DMA.
///
/// # Safety
/// The range stays mapped until the guard is released, and every copy from it finishes first.
#[cfg(feature = "cuda")]
pub unsafe fn register(device: i32, ptr: *mut u8, len: usize) -> cuda::Result<cuda::HostPin> {
    // SAFETY: this function's own contract.
    unsafe { device::register(device, ptr, len) }
}

/// `[ptr, ptr + len)` registered with this device's context and mapped for it, with the address
/// the device reads it at: a kernel may read and write it in place.
///
/// # Safety
/// As `register`, and nothing reaches the range through the device once the guard is released.
#[cfg(feature = "cuda")]
pub unsafe fn register_mapped(
    device: i32,
    ptr: *mut u8,
    len: usize,
) -> cuda::Result<(cuda::HostPin, u64)> {
    // SAFETY: this function's own contract.
    unsafe { device::register_mapped(device, ptr, len) }
}

/// What `device` reports for reading registered host memory at the host's own address
/// (`CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM`): non-zero where it can.
#[cfg(feature = "cuda")]
pub fn host_pointer_attribute(device: i32) -> cuda::Result<i32> {
    device::host_pointer_attribute(device)
}

/// `len` bytes of object `obj` from `off`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectRange {
    pub obj: crate::format::ObjectRef,
    pub off: u64,
    pub len: u64,
}

/// Where placed bytes come from.
#[derive(Debug, Clone)]
pub enum ItemSource {
    Object(ObjectRange),
    Inline(std::sync::Arc<[u8]>),
}

use std::fs::File;
use std::time::Instant;

/// `dst.len()` bytes of `src` into `dst`.
#[derive(Clone, Copy, Debug)]
pub struct Copy<'a> {
    pub src: Src<'a>,
    pub dst: Dst,
}

/// Where a copy's bytes come from.
#[derive(Clone, Copy, Debug)]
pub enum Src<'a> {
    /// Fill the destination with zeroes, without a file or a host staging slab.
    Zero,
    /// A file from an offset.
    File(&'a File, u64),
    /// Host memory (a sealed layout's mapping): RAM to the destination, no disk.
    Host(*const u8),
    /// Device bytes ordered on the producer's stream (0: the CUDA default stream; [`COMPLETE`]:
    /// none, their writers are known complete).
    Device {
        device: i32,
        ptr: u64,
        stream: usize,
    },
}

/// A [`Src::Device`] stream for bytes whose writers are known complete (a resident page): the
/// copy waits for no producer, so it never queues behind compute.
pub const COMPLETE: usize = usize::MAX;

impl Src<'_> {
    /// Itself, unless it is device bytes with no producer to wait for ([`COMPLETE`]).
    #[cfg(feature = "cuda")]
    pub(crate) fn ordered(self) -> Option<Self> {
        match self {
            Src::Device { stream: COMPLETE, .. } => None,
            src => Some(src),
        }
    }
}

/// Where a copy's bytes go: host or device memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dst {
    Host {
        ptr: *mut u8,
        len: usize,
    },
    /// Device memory (`ptr` a `CUdeviceptr`), ordered on `stream` (a `CUstream`; 0: the
    /// engine's own).
    Device {
        device: i32,
        ptr: u64,
        len: usize,
        stream: usize,
    },
}

// SAFETY: sources and destinations are addresses; `read`'s contract lends them to the engine.
unsafe impl Send for Dst {}
// SAFETY: as above.
unsafe impl Sync for Dst {}
// SAFETY: as above.
unsafe impl Send for Src<'_> {}
// SAFETY: as above.
unsafe impl Sync for Src<'_> {}

impl Dst {
    pub fn host(buf: &mut [u8]) -> Dst {
        Dst::Host {
            ptr: buf.as_mut_ptr(),
            len: buf.len(),
        }
    }

    pub fn len(&self) -> usize {
        match *self {
            Dst::Host { len, .. } | Dst::Device { len, .. } => len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// It and `next` as one destination, when `next` starts where it ends (same device and
    /// stream for device memory).
    fn joined(self, next: Dst) -> Option<Dst> {
        match (self, next) {
            (Dst::Host { ptr, len }, Dst::Host { ptr: at, len: more }) if ptr.wrapping_add(len) == at => {
                Some(Dst::Host { ptr, len: len + more })
            }
            (
                Dst::Device { device, ptr, len, stream },
                Dst::Device { device: d, ptr: at, len: more, stream: s },
            ) if d == device && s == stream && ptr.checked_add(len as u64) == Some(at) => {
                Some(Dst::Device { device, ptr, len: len + more, stream })
            }
            _ => None,
        }
    }

    /// `len` bytes of it from `at`.
    pub(crate) fn slice(self, at: usize, len: usize) -> Dst {
        assert!(
            at + len <= self.len(),
            "{at}+{len} outside a {} byte destination",
            self.len()
        );
        match self {
            Dst::Host { ptr, .. } => Dst::Host {
                ptr: ptr.wrapping_add(at),
                len,
            },
            Dst::Device {
                device,
                ptr,
                stream,
                ..
            } => Dst::Device {
                device,
                ptr: ptr + at as u64,
                len,
                stream,
            },
        }
    }
}

/// Told once all of a copy's device work is issued: its index and the engine streams it went on.
/// Its bytes land in order there, so an event the caller records on each completes after them.
pub(crate) type Issued<'a> = &'a (dyn Fn(usize, &[usize]) + Sync);

/// `copies` in order, each one whose source and destination both continue the previous copy's
/// merged into it: a fill reads one run per contiguous range, not one copy per tensor (v7's
/// cold SDXL: thousands of small staged copies per fill). With each run, its first copy's index.
pub(crate) fn coalesce(copies: Vec<Copy<'_>>) -> (Vec<Copy<'_>>, Vec<usize>) {
    let mut out: Vec<Copy> = Vec::with_capacity(copies.len());
    let mut firsts = Vec::with_capacity(copies.len());
    for (i, c) in copies.into_iter().enumerate() {
        if let Some(last) = out.last_mut() {
            let n = last.dst.len();
            let follows = match (last.src, c.src) {
                (Src::Zero, Src::Zero) => true,
                (Src::File(a, at), Src::File(b, from)) => std::ptr::eq(a, b) && at.checked_add(n as u64) == Some(from),
                (Src::Host(a), Src::Host(b)) => a.wrapping_add(n) == b,
                (Src::Device { device, ptr, stream }, Src::Device { device: d, ptr: from, stream: s }) => {
                    device == d && stream == s && ptr.checked_add(n as u64) == Some(from)
                }
                _ => false,
            };
            if let (true, Some(dst)) = (follows, last.dst.joined(c.dst)) {
                last.dst = dst;
                continue;
            }
        }
        out.push(c);
        firsts.push(i);
    }
    (out, firsts)
}

/// Device regions' alignment in [`pack`]: DLPack's data alignment and Varena's working-block alignment, enough
/// for every dtype and vector load.
pub const DEVICE_ALIGN: usize = 256;

/// Regions of `lens` packed in order into one allocation, each at the next multiple of
/// `align`: their offsets and the allocation's length. `None` on overflow.
pub fn pack(lens: impl IntoIterator<Item = usize>, align: usize) -> Option<(Vec<usize>, usize)> {
    let mut end = 0usize;
    let offsets = (lens.into_iter())
        .map(|len| {
            let at = end.checked_next_multiple_of(align)?;
            end = at.checked_add(len)?;
            Some(at)
        })
        .collect::<Option<Vec<_>>>()?;
    Some((offsets, end))
}

/// Called by [`read`] once for each copy that landed, with its index in `copies`, as soon as its
/// bytes are complete at the destination: device bytes then serve any later stream operation.
/// It runs on a TensorFS thread (a reader, or the reading one as the read ends), must not block
/// or call into TensorFS, and copies land in no set order. A read that fails returns `Err`, and a
/// copy it did not call back for did not land.
#[derive(Clone)]
pub struct Landed(pub std::sync::Arc<dyn Fn(usize) + Send + Sync>);

/// Native cooperative control for one owned read. Progress counts issued bytes (host
/// destinations: finished pieces); checked read completion remains the only publication
/// certificate.
#[derive(Default)]
pub struct ReadControl {
    cancel: std::sync::atomic::AtomicBool,
    issued: std::sync::atomic::AtomicU64,
}

impl ReadControl {
    pub fn cancel(&self) { self.cancel.store(true, std::sync::atomic::Ordering::Release); }
    pub fn canceled(&self) -> bool { self.cancel.load(std::sync::atomic::Ordering::Acquire) }
    pub(crate) fn issue(&self, bytes: usize) {
        self.issued.fetch_add(bytes as u64, std::sync::atomic::Ordering::Release);
    }
}

impl std::fmt::Debug for Landed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Landed")
    }
}

/// How `read` runs: threads, request size, device streams, O_DIRECT and a landing hook.
#[derive(Clone, Debug)]
pub struct ReadOpts {
    /// Reads in flight at once.
    pub threads: usize,
    /// Bytes per read: a copy is cut on this grid of file offsets.
    pub request: usize,
    /// Copy streams per device (device destinations).
    pub streams: usize,
    /// Read a range the page cache mostly lacks with O_DIRECT once the cache has no room for it,
    /// where the filesystem allows.
    pub direct: bool,
    /// Told of each copy as it lands, before the read returns; `None` costs nothing.
    pub landed: Option<Landed>,
}

impl Default for ReadOpts {
    fn default() -> ReadOpts {
        ReadOpts {
            threads: 16,
            request: 1 << 20,
            streams: 2,
            direct: true,
            landed: None,
        }
    }
}

/// What a `read` did: bytes and time, split by direct, cached and bounced bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadStats {
    pub bytes: u64,
    pub ns: u64,
    /// Bytes read with O_DIRECT, past the page cache.
    pub direct: u64,
    /// Bytes read through the page cache.
    pub cached: u64,
    /// Of `direct`, bytes that went through an aligned bounce buffer (a destination or end
    /// O_DIRECT cannot reach).
    pub bounced: u64,
    pub pin_ns: u64,
    pub staged: u64,
    pub busy_ns: u64,
}

impl ReadStats {
}

/// Copy `copy` failed.
#[derive(Debug, thiserror::Error)]
#[error("copy {copy}: {source}")]
pub struct Error {
    pub copy: usize,
    #[source]
    pub source: std::io::Error,
}

#[cfg(feature = "cuda")]
impl Error {
}

/// Check completion of this device's engine streams and retained decode work. No driver,
/// context or staging pool is initialized if this process has never made an engine for it.
/// A producer's own stream must be checked separately before its owner is released.
#[cfg(feature = "cuda")]
pub fn drain(device: i32) -> cuda::Result<()> {
    device::drain(device)
}

/// Every copy, at once: reads on `opts.threads` threads, each cut on the `opts.request` grid,
/// buffered for a range the page cache mostly holds or has room for, else O_DIRECT (straight into
/// the destination where it is aligned with the file, else through a bounce buffer).
///
/// # Safety
/// Each destination is valid for writes of its length, the destinations do not overlap, and
/// nothing else reads or writes them while the operation may access them; each host source
/// is valid for reads of its destination's length. Success proves completion. After a CUDA
/// error, retain all device destinations and direct host/device source owners until `drain`
/// succeeds for every participating device and producer streams are also checked complete.
/// An error or best-effort destructor is not a proof that borrowed memory is reusable.
/// Host destinations use joined CPU copies from owned staging, never asynchronous GPU writes.
pub unsafe fn read(copies: &[Copy], opts: &ReadOpts) -> Result<ReadStats, Error> {
    // SAFETY: the caller's contract is `read`'s own (above).
    unsafe { read_impl(copies, opts, false, None, None) }
}

/// Temporary host sources are copied only into the same bounded engine-owned B7 slots.
/// GPU work never borrows those host source addresses beyond this call, including on error.
/// Device destination ownership still follows `read`'s checked error-completion contract.
/// `issued` hears of each device copy as its work is all issued (host destinations: never).
pub(crate) unsafe fn read_staged(copies: &[Copy], opts: &ReadOpts, issued: Option<Issued>) -> Result<ReadStats, Error> {
    // SAFETY: the caller's contract is `read`'s own, with host sources staged.
    unsafe { read_impl(copies, opts, true, issued, None) }
}

/// The same staging engine with cooperative cancellation between bounded copy pieces.
/// Cancellation still joins already submitted work before returning an ordinary error.
pub(crate) unsafe fn read_staged_cancelable(
    copies: &[Copy], opts: &ReadOpts, cancel: &ReadControl, issued: Option<Issued>,
) -> Result<ReadStats, Error> {
    // SAFETY: identical destination/source ownership contract to read_staged.
    unsafe { read_impl(copies, opts, true, issued, Some(cancel)) }
}

unsafe fn read_impl(
    copies: &[Copy],
    opts: &ReadOpts,
    staged_host: bool,
    issued: Option<Issued>,
    cancel: Option<&ReadControl>,
) -> Result<ReadStats, Error> {
    let start = Instant::now();
    for (copy, c) in copies.iter().enumerate() {
        let n = c.dst.len() as u64;
        let invalid = match c.src {
            Src::File(_, offset) if offset.checked_add(n).is_none() => {
                Some("source file range overflows")
            }
            Src::Device { ptr, .. } if (ptr == 0 && n != 0) || ptr.checked_add(n).is_none() => {
                Some("invalid CUDA source range")
            }
            _ => match c.dst {
                Dst::Device { ptr, .. } if (ptr == 0 && n != 0) || ptr.checked_add(n).is_none() => {
                    Some("invalid CUDA destination range")
                }
                _ => None,
            },
        };
        if let Some(detail) = invalid {
            return Err(Error {
                copy,
                source: std::io::Error::new(std::io::ErrorKind::InvalidInput, detail),
            });
        }
    }
    let cold = cold(copies, opts);
    let (host, devices): (Vec<_>, Vec<_>) =
        copies.iter().copied().enumerate().partition(|(_, c)| {
            !matches!(c.src, Src::Device { .. }) && !matches!(c.dst, Dst::Device { .. })
        });
    let host_copies: Vec<_> = host.iter().map(|(_, c)| *c).collect();
    let mut stats = if host_copies.is_empty() {
        ReadStats::default()
    } else {
        #[cfg(unix)]
        let host_start = Instant::now();
        let host_cold: Vec<Cold> = host.iter().map(|&(i, _)| cold[i].clone()).collect();
        // SAFETY: host copies keep `read`'s contract.
        let stats = unsafe { host::fill(&host_copies, &host_cold, opts, cancel) }.map_err(|e| Error {
            copy: host[e.copy].0,
            source: e.source,
        })?;
        #[cfg(unix)]
        disk_run(&host_copies, &stats, host_start.elapsed().as_nanos() as u64);
        if let Some(landed) = &opts.landed {
            host.iter().for_each(|(copy, _)| (landed.0)(*copy));
        }
        stats
    };
    #[cfg(feature = "cuda")]
    {
        // SAFETY: device copies keep `read`'s contract.
        let device = unsafe { device::fill(&devices, &cold, opts, staged_host, issued, cancel) }?;
        stats.direct += device.direct;
        stats.cached += device.cached;
        stats.bounced += device.bounced;
        stats.pin_ns += device.pin_ns;
        stats.staged += device.staged;
        stats.busy_ns += device.busy_ns;
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (staged_host, issued);
    #[cfg(not(feature = "cuda"))]
    if let Some((copy, _)) = devices.first() {
        return Err(Error {
            copy: *copy,
            source: std::io::Error::new(std::io::ErrorKind::Unsupported, "this build has no GPU path"),
        });
    }
    stats.bytes = copies.iter().map(|c| c.dst.len() as u64).sum();
    stats.ns = start.elapsed().as_nanos() as u64;
    Ok(stats)
}

/// How a copy's file bytes are read (`cold`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum Cold {
    /// Through the page cache: the pages it holds from memory, the rest from disk into it.
    #[default]
    Cached,
    /// Past the page cache (O_DIRECT): it holds none of them and has no room to keep them.
    Direct,
    /// Past the page cache in these `[start, end)` file ranges only, the holes in what it holds: a
    /// byte already in memory is never read again from disk.
    Holes(Vec<(u64, u64)>),
}

impl Cold {
    /// Whether any of it reads past the page cache.
    pub(crate) fn direct(&self) -> bool {
        !matches!(self, Cold::Cached)
    }

    /// `[at, end)` cut where it enters or leaves a hole: each part, and whether it reads past the cache.
    pub(crate) fn parts(&self, at: u64, end: u64) -> Vec<(u64, u64, bool)> {
        let holes = match self {
            Cold::Cached => return vec![(at, end, false)],
            Cold::Direct => return vec![(at, end, true)],
            Cold::Holes(holes) => holes,
        };
        let (mut out, mut cursor) = (Vec::new(), at);
        for &(from, to) in holes {
            let (from, to) = (from.max(at), to.min(end));
            if from >= to {
                continue;
            }
            if from > cursor {
                out.push((cursor, from, false));
            }
            out.push((from, to, true));
            cursor = to;
        }
        if cursor < end {
            out.push((cursor, end, false));
        }
        out
    }
}

/// How each copy reads (`Cold`, O_DIRECT only where `opts.direct` allows), judged once a read,
/// never per piece. Every copy reads through the page cache while it could hold this read's
/// missing bytes once the clean cache it holds now gives way, within what the machine's one host
/// admission leaves (`varena::ledger::host::admission`: never what it has promised to pins), so
/// weights read again (a fresh executor, a paged step) or staged ahead come from memory. Judged by memory nothing holds, a cache full of older bytes sent every
/// later read past it: H3's text encoder in a fresh executor read 9.6 GB of 26.4 again from disk
/// (cl-1318). Past the room, memory pinned and held leaves the cache nowhere to keep them: a copy
/// reads O_DIRECT, except what the cache holds of it, which reads from the cache.
fn cold(copies: &[Copy], opts: &ReadOpts) -> Vec<Cold> {
    let page = platform::durable::page_size();
    // Each copy's pages the cache holds, and of how many: None where the OS can't say (cold).
    let mut seen: Vec<Option<(u64, u64)>> = vec![Some((0, 0)); copies.len()];
    // Each file's copies asked together: on overlayfs (a container's root) that is one mapping of
    // the file, not one a copy, each of which took the mmap lock beside the reads (cl-1318).
    let mut files: Vec<(&File, Vec<usize>)> = Vec::new();
    for (i, c) in copies.iter().enumerate() {
        if let Src::File(f, _) = c.src {
            if opts.direct && !c.dst.is_empty() {
                match files.iter_mut().find(|(known, _)| std::ptr::eq(*known, f)) {
                    Some((_, of)) => of.push(i),
                    None => files.push((f, vec![i])),
                }
            }
        }
    }
    for (f, of) in &files {
        let ranges: Vec<(u64, u64)> = of.iter().map(|&i| match copies[i].src {
            Src::File(_, at) => (at, copies[i].dst.len() as u64),
            _ => unreachable!("only file copies"),
        }).collect();
        for (&i, held) in of.iter().zip(platform::durable::cached_pages_each(f, &ranges)) {
            seen[i] = held;
        }
    }
    let missing = |i: usize| match seen[i] {
        Some((held, of)) => (of - held) * page,
        None => copies[i].dst.len() as u64,
    };
    let need: u64 = (0..copies.len()).map(missing).sum();
    let past = need > 0 && varena::ledger::host::admission(&varena::ledger::host::budget()) < i64::try_from(need).unwrap_or(i64::MAX);
    if !past {
        return vec![Cold::Cached; copies.len()];
    }
    // Short of room: what the cache holds still reads from it, and only its holes from disk.
    (0..copies.len()).map(|i| match (copies[i].src, seen[i]) {
        (Src::File(..), _) if missing(i) == 0 => Cold::Cached,
        (Src::File(f, at), Some((held, _))) if held > 0 => {
            platform::durable::uncached_runs(f, at, copies[i].dst.len() as u64).map_or(Cold::Direct, Cold::Holes)
        }
        (Src::File(..), _) => Cold::Direct,
        _ => Cold::Cached,
    }).collect()
}

/// The file reads among `copies`, as one disk run against their volume's ceiling (`metrics`).
#[cfg(unix)]
fn disk_run(copies: &[Copy], stats: &ReadStats, ns: u64) {
    let mut files: Vec<&File> = Vec::new();
    let mut bytes = 0;
    for c in copies {
        if let Src::File(f, _) = c.src {
            bytes += c.dst.len() as u64;
            if !files.iter().any(|known| std::ptr::eq(*known, f)) {
                files.push(f);
            }
        }
    }
    if bytes > 0 {
        metrics::disk_run(&files, ns, stats.direct, stats.cached);
    }
}
