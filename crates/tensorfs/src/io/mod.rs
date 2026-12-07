//! The read engine (design §13): byte ranges of files into destinations. TensorFS reads every
//! byte; a caller (varena, the Python surface) only says where they go. Raw destinations make
//! this the crate's one unsafe seam outside `platform`.
#![allow(unsafe_code)]

mod host;
#[cfg(unix)]
pub(crate) mod metrics;
mod plan;
// `probe.rs` retains its `cfg(feature = "cuda")` guard so this slice stays disjoint from Slice 1's
// `io/probe.rs` changes; GPU ceilings are provided by `tensorfs_cuda::ceiling`.
#[allow(unexpected_cfgs)]
mod probe;
pub mod source;
pub mod view;

pub use host::{read_parts, Bounce, Read as PieceRead};
pub use plan::Target;
pub use probe::{ceiling, disk, keep_ceilings_in, Ceiling};
pub use view::{Span, StoredPart};

/// Look up a per-boot ceiling entry kept in TensorFS's ceiling table (`tmp/ceilings/table`).
pub fn ceiling_known(key: &str) -> Option<Vec<f64>> {
    probe::known(key)
}

/// Persist a per-boot ceiling entry in TensorFS's ceiling table when its first value improves on
/// what is already kept.
pub fn ceiling_keep(key: &str, values: &[f64]) {
    probe::keep(key, values);
}

/// Backend hook for non-host copies (e.g. CUDA H2D/D2H/D2D/peer/memset in `tensorfs-cuda`),
/// built on top of pure-CPU planning, coldness detection, and host read primitives.
pub trait FillDestination {
    /// Execute non-host `copies` (each paired with its original index in the read), using `cold`
    /// (indexed by original copy index), `opts`, and optional staging/issue/cancel hooks.
    ///
    /// # Safety
    /// Every source and destination must satisfy [`read_with`]'s ownership, non-overlap, and
    /// completion contract.
    unsafe fn fill(
        &self,
        copies: &[(usize, Copy<'_>)],
        cold: &[Cold],
        opts: &ReadOpts,
        staged_host: bool,
        issued: Option<Issued<'_>>,
        cancel: Option<&ReadControl>,
    ) -> Result<ReadStats, Error>;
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
    pub fn ordered(self) -> Option<Self> {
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
    pub fn slice(self, at: usize, len: usize) -> Dst {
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
pub type Issued<'a> = &'a (dyn Fn(usize, &[usize]) + Sync);

/// `copies` in order, each one whose source and destination both continue the previous copy's
/// merged into it: a fill reads one run per contiguous range, not one copy per tensor (v7's
/// cold SDXL: thousands of small staged copies per fill). With each run, its first copy's index.
pub fn coalesce(copies: Vec<Copy<'_>>) -> (Vec<Copy<'_>>, Vec<usize>) {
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
    pub fn issue(&self, bytes: usize) {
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
    /// Remaining page-cache budget in bytes when host-admission-aware `O_DIRECT` is active
    /// (populated by callers such as `tensorfs-cuda` from `varena::ledger::host::admission`).
    /// When `None`, reads stay in the page cache without consulting any external host ledger.
    pub cache_budget: Option<u64>,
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
            cache_budget: None,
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

/// Every copy, at once: reads on `opts.threads` threads, each cut on the `opts.request` grid,
/// buffered for a range the page cache mostly holds or has room for, else O_DIRECT (straight into
/// the destination where it is aligned with the file, else through a bounce buffer).
///
/// This pure-CPU entry point handles host destinations only; non-host copies return
/// `io::ErrorKind::Unsupported` unless executed via [`read_with`] with a [`FillDestination`]
/// backend such as `tensorfs_cuda::CudaFill`.
///
/// # Safety
/// Each destination is valid for writes of its length, the destinations do not overlap, and
/// nothing else reads or writes them while the operation may access them; each host source
/// is valid for reads of its destination's length.
pub unsafe fn read(copies: &[Copy], opts: &ReadOpts) -> Result<ReadStats, Error> {
    // SAFETY: the caller's contract is `read`'s own (above).
    unsafe { read_with(copies, opts, false, None, None, None) }
}

/// Like [`read`], with optional host-source staging, issue observer, cancellation, and a
/// [`FillDestination`] backend for non-host copies.
///
/// # Safety
/// Same ownership, non-overlap, and completion contract as [`read`] and `destination`.
pub unsafe fn read_with(
    copies: &[Copy],
    opts: &ReadOpts,
    staged_host: bool,
    issued: Option<Issued>,
    cancel: Option<&ReadControl>,
    destination: Option<&dyn FillDestination>,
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
    if !devices.is_empty() {
        let Some(backend) = destination else {
            return Err(Error {
                copy: devices[0].0,
                source: std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    "this build has no GPU path",
                ),
            });
        };
        // SAFETY: device copies keep `read_with`'s contract.
        let device = unsafe { backend.fill(&devices, &cold, opts, staged_host, issued, cancel) }?;
        stats.direct += device.direct;
        stats.cached += device.cached;
        stats.bounced += device.bounced;
        stats.pin_ns += device.pin_ns;
        stats.staged += device.staged;
        stats.busy_ns += device.busy_ns;
    }
    stats.bytes = copies.iter().map(|c| c.dst.len() as u64).sum();
    stats.ns = start.elapsed().as_nanos() as u64;
    Ok(stats)
}

/// How a copy's file bytes are read (`cold`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Cold {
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
    pub fn direct(&self) -> bool {
        !matches!(self, Cold::Cached)
    }

    /// `[at, end)` cut where it enters or leaves a hole: each part, and whether it reads past the cache.
    pub fn parts(&self, at: u64, end: u64) -> Vec<(u64, u64, bool)> {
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

/// How each copy reads (`Cold`, O_DIRECT only where `opts.direct` and `opts.cache_budget` allow),
/// judged once per read, never per piece. Every copy reads through the page cache while the
/// injected `cache_budget` can hold this read's missing bytes (never what host admission has
/// promised to pins), so weights read again or staged ahead come from memory. Past the budget,
/// uncached ranges read O_DIRECT while pages already in the cache still read from it.
pub fn cold(copies: &[Copy], opts: &ReadOpts) -> Vec<Cold> {
    let Some(budget) = opts.cache_budget.filter(|_| opts.direct) else {
        return vec![Cold::Cached; copies.len()];
    };
    let page = platform::durable::page_size();
    // Each copy's pages the cache holds, and of how many: None where the OS can't say (cold).
    let mut seen: Vec<Option<(u64, u64)>> = vec![Some((0, 0)); copies.len()];
    // Each file's copies asked together: on overlayfs (a container's root) that is one mapping of
    // the file, not one a copy, each of which took the mmap lock beside the reads (cl-1318).
    let mut files: Vec<(&File, Vec<usize>)> = Vec::new();
    for (i, c) in copies.iter().enumerate() {
        if let Src::File(f, _) = c.src {
            if !c.dst.is_empty() {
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
    let past = need > 0 && budget < need;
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
pub fn disk_run(copies: &[Copy], stats: &ReadStats, ns: u64) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockDeviceFill {
        calls: AtomicUsize,
        copied: AtomicUsize,
    }

    impl FillDestination for MockDeviceFill {
        unsafe fn fill(
            &self,
            copies: &[(usize, Copy<'_>)],
            _cold: &[Cold],
            _opts: &ReadOpts,
            _staged_host: bool,
            _issued: Option<Issued<'_>>,
            _cancel: Option<&ReadControl>,
        ) -> Result<ReadStats, Error> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let bytes: usize = copies.iter().map(|(_, c)| c.dst.len()).sum();
            self.copied.fetch_add(bytes, Ordering::Relaxed);
            Ok(ReadStats {
                staged: bytes as u64,
                ..ReadStats::default()
            })
        }
    }

    #[test]
    fn pure_cpu_read_refuses_device_destination_without_backend() {
        let copy = Copy {
            src: Src::Zero,
            dst: Dst::Device {
                device: 0,
                ptr: 0x1000,
                len: 16,
                stream: 0,
            },
        };
        // SAFETY: no backend is supplied, so the engine returns `Unsupported` without dereferencing `ptr`.
        let err = unsafe { read(&[copy], &ReadOpts::default()) }.unwrap_err();
        assert_eq!(err.copy, 0);
        assert_eq!(err.source.kind(), std::io::ErrorKind::Unsupported);
    }

    #[test]
    fn read_with_splits_host_and_device_copies_across_backend() {
        let mut host_dst = [0xAAu8; 32];
        let copies = [
            Copy {
                src: Src::Zero,
                dst: Dst::host(&mut host_dst),
            },
            Copy {
                src: Src::Zero,
                dst: Dst::Device {
                    device: 0,
                    ptr: 0x2000,
                    len: 64,
                    stream: 0,
                },
            },
        ];
        let mock = MockDeviceFill {
            calls: AtomicUsize::new(0),
            copied: AtomicUsize::new(0),
        };
        // SAFETY: `host_dst` is exclusively owned for this call; `MockDeviceFill` does not dereference the mock device pointer.
        let stats = unsafe { read_with(&copies, &ReadOpts::default(), false, None, None, Some(&mock)) }.unwrap();
        assert_eq!(host_dst, [0u8; 32]);
        assert_eq!(mock.calls.load(Ordering::Relaxed), 1);
        assert_eq!(mock.copied.load(Ordering::Relaxed), 64);
        assert_eq!(stats.staged, 64);
        assert_eq!(stats.bytes, 96);
    }

    #[test]
    fn cold_respects_injected_cache_budget_and_defaults_cached_when_none() {
        let len = 64 << 10;
        let tmp = tempfile::NamedTempFile::new().unwrap();
        // A freshly extended file has no pages faulted into the page cache (even on tmpfs),
        // exercising both the cached and O_DIRECT decision branches deterministically.
        tmp.as_file().set_len(len as u64).unwrap();
        tmp.as_file().sync_all().unwrap();
        let file = tmp.reopen().unwrap();
        #[cfg(target_os = "linux")]
        let _ = rustix::fs::fadvise(&file, 0, None, rustix::fs::Advice::DontNeed);
        let mut dst = vec![0u8; len];
        let copy = Copy {
            src: Src::File(&file, 0),
            dst: Dst::host(&mut dst),
        };
        // Default `cache_budget: None` stays in page cache without consulting any external ledger.
        assert_eq!(cold(&[copy], &ReadOpts::default()), vec![Cold::Cached]);
        // Generous budget also stays cached.
        let generous = ReadOpts {
            cache_budget: Some(u64::MAX),
            ..ReadOpts::default()
        };
        assert_eq!(cold(&[copy], &generous), vec![Cold::Cached]);
        // `direct: false` stays cached even when budget is 0.
        let no_direct = ReadOpts {
            direct: false,
            cache_budget: Some(0),
            ..ReadOpts::default()
        };
        assert_eq!(cold(&[copy], &no_direct), vec![Cold::Cached]);
        // `direct: true` with `cache_budget: Some(0)` on an uncached range bypasses the page cache.
        let zero_budget = ReadOpts {
            direct: true,
            cache_budget: Some(0),
            ..ReadOpts::default()
        };
        let decision = cold(&[copy], &zero_budget);
        assert_eq!(decision.len(), 1);
        assert!(
            decision[0].direct(),
            "expected Cold::Direct or Cold::Holes when uncached bytes exceed cache_budget, got {:?}",
            decision[0]
        );
    }
}
