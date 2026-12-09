//! Host destinations: positioned reads on a few threads, each copy cut on the request grid.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};

use platform::durable;

use super::{Cold, Copy, Dst, Error, ReadControl, ReadOpts, ReadStats, Src};
use crate::format::layout::ALIGN;

/// O_DIRECT's alignment of offsets, lengths and addresses.
const A: u64 = ALIGN;

/// Neighbouring reads of one file this close merge into one read (through a bounce buffer when
/// it goes O_DIRECT): a pack's small tensors cost one request, not one each.
const MERGE_GAP: u64 = 64 << 10;

/// Reads smaller than this run inline on the calling thread instead of dispatching to the pool.
const PARALLEL_THRESHOLD: usize = 256 << 10;

/// One copy's share of a piece.
struct Seg {
    copy: usize,
    offset: u64,
    len: usize,
    dst: usize,
}

/// One read: segments of one file in file order, within one request (or one host range).
struct Span {
    file: Option<usize>,
    segs: Range<usize>,
}

#[derive(Default)]
struct Tally {
    direct: AtomicU64,
    cached: AtomicU64,
    bounced: AtomicU64,
}

/// `cold[i]`: how copy `i` reads (`super::cold`). `cancel` stops it between pieces
/// and counts each finished piece as issued.
///
/// # Safety
/// As [`super::read`], for host destinations only.
pub(super) unsafe fn fill(
    copies: &[Copy],
    cold: &[Cold],
    opts: &ReadOpts,
    cancel: Option<&ReadControl>,
) -> Result<ReadStats, Error> {
    let issue = |n: usize| {
        if let Some(c) = cancel {
            c.issue(n)
        }
    };
    let grid = (opts.request as u64).max(A).checked_next_multiple_of(A)
        .ok_or_else(|| invalid(0, "read request alignment overflows"))?;
    let mut index: HashMap<*const File, usize> = HashMap::new();
    let mut files: Vec<&File> = Vec::new();
    let (mut segs, mut pieces, mut total_bytes) = (Vec::<Seg>::new(), Vec::<Span>::new(), 0usize);
    for (i, c) in copies.iter().enumerate() {
        let Dst::Host { ptr, len } = c.dst else { unreachable!("host copies only") };
        let (file, offset) = match c.src {
            Src::Zero => {
                // SAFETY: the caller lends this exclusive destination until return.
                if len != 0 { unsafe { std::slice::from_raw_parts_mut(ptr, len) }.fill(0); }
                issue(len);
                continue;
            }
            Src::File(f, offset) => {
                let i = *index.entry(f as *const File).or_insert_with(|| {
                    files.push(f);
                    files.len() - 1
                });
                (Some(i), offset)
            }
            Src::Host(p) => (None, p as u64),
            Src::Device { .. } => unreachable!("host sources only"),
        };
        let end = offset.checked_add(len as u64).ok_or_else(|| invalid(i, "source range overflows"))?;
        let mut at = offset;
        while at < end {
            let next = (at - at % grid).saturating_add(grid).min(end);
            let joins = file.is_some()
                && pieces.last().is_some_and(|p| {
                    let (first, last) = (&segs[p.segs.start], &segs[p.segs.end - 1]);
                    let last_end = last.offset + last.len as u64;
                    p.file == file && cold[first.copy] == cold[i] && !matches!(cold[i], Cold::Holes(_))
                        && at >= last_end && at - last_end <= MERGE_GAP
                        && next - first.offset <= grid
                });
            let seg_len = (next - at) as usize;
            total_bytes = total_bytes.saturating_add(seg_len);
            segs.push(Seg { copy: i, offset: at, len: seg_len, dst: ptr as usize + (at - offset) as usize });
            match joins {
                true => pieces.last_mut().unwrap().segs.end += 1,
                false => pieces.push(Span { file, segs: segs.len() - 1..segs.len() }),
            }
            at = next;
        }
    }
    let direct: Vec<OnceLock<Option<File>>> = files.iter().map(|_| OnceLock::new()).collect();
    let (tally, next, failed, error) = (Tally::default(), AtomicUsize::new(0), AtomicBool::new(false), Mutex::new(None));
    let work = |bounce: &mut Bounce| {
        while !failed.load(Relaxed) {
            let Some(p) = pieces.get(next.fetch_add(1, Relaxed)) else { return };
            let segs = &segs[p.segs.clone()];
            if cancel.is_some_and(ReadControl::canceled) {
                let source = io::Error::new(io::ErrorKind::Interrupted, "native read canceled");
                let copy = segs[0].copy;
                error.lock().unwrap().get_or_insert(Error { copy, source });
                failed.store(true, Relaxed);
                return;
            }
            // SAFETY: a segment lies inside its copy's destination, which the caller lends us.
            let dst = |s: &Seg| unsafe { std::slice::from_raw_parts_mut(s.dst as *mut u8, s.len) };
            let Some(i) = p.file else {
                // SAFETY: and inside its host source.
                dst(&segs[0]).copy_from_slice(unsafe { std::slice::from_raw_parts(segs[0].offset as *const u8, segs[0].len) });
                issue(segs[0].len);
                continue;
            };
            let (file, last) = (files[i], &segs[segs.len() - 1]);
            let (from, to) = (segs[0].offset, last.offset + last.len as u64);
            let open = || direct[i].get_or_init(|| durable::open_direct(file).ok().flatten()).as_ref();
            let kind = &cold[segs[0].copy];
            let r = match (kind.direct().then(open).flatten(), segs) {
                // A partly held copy (never merged): its holes past the cache, the rest from it.
                (_, [s]) if matches!(kind, Cold::Holes(_)) => read_parts(file, open, kind, s.offset, dst(s), bounce).map(|read| {
                    tally.direct.fetch_add(read.direct, Relaxed);
                    tally.bounced.fetch_add(read.bounced, Relaxed);
                    tally.cached.fetch_add(read.cached, Relaxed);
                }),
                (Some(d), [s]) => direct_piece(d, s.offset, dst(s), bounce, &tally),
                (Some(d), _) => bounce.fill(d, from, (to - from) as usize).map(|cover| {
                    for s in segs {
                        let at = (s.offset - from) as usize;
                        dst(s).copy_from_slice(&cover[at..at + s.len]);
                    }
                    let n = segs.iter().map(|s| s.len as u64).sum();
                    tally.direct.fetch_add(n, Relaxed);
                    tally.bounced.fetch_add(n, Relaxed);
                }),
                (None, _) => segs.iter().try_for_each(|s| {
                    read_exact_at(file, dst(s), s.offset)?;
                    tally.cached.fetch_add(s.len as u64, Relaxed);
                    Ok(())
                }),
            };
            match r {
                Ok(()) => issue(segs.iter().map(|s| s.len).sum()),
                Err(source) => {
                    let copy = segs[0].copy;
                    error.lock().unwrap().get_or_insert(Error { copy, source });
                    failed.store(true, Relaxed);
                }
            }
        }
    };
    let workers = if pieces.len() <= 1 || total_bytes < PARALLEL_THRESHOLD {
        1
    } else {
        opts.threads.clamp(1, pieces.len())
    };
    match workers {
        1 => work(&mut Bounce::default()),
        n => pool::run(n - 1, &work),
    }
    if let Some(e) = error.into_inner().unwrap() {
        return Err(e);
    }
    Ok(ReadStats {
        direct: tally.direct.into_inner(),
        cached: tally.cached.into_inner(),
        bounced: tally.bounced.into_inner(),
        ..ReadStats::default()
    })
}

fn invalid(copy: usize, detail: &str) -> Error {
    Error { copy, source: io::Error::new(io::ErrorKind::InvalidInput, detail) }
}

/// The bytes a read moved: past the page cache, of them through a bounce buffer, and through it.
#[derive(Default)]
pub struct Read {
    pub direct: u64,
    pub bounced: u64,
    pub cached: u64,
}

/// `dst.len()` bytes of `file` at `at`, as `cold` says: each hole past the page cache through
/// `direct` (an O_DIRECT description of the file; none: through the cache), the rest through it.
/// Used by device staging backends (`tensorfs-cuda`) and host reads' partly held copies.
pub fn read_parts<'f>(
    file: &File,
    direct: impl Fn() -> Option<&'f File>,
    cold: &Cold,
    at: u64,
    dst: &mut [u8],
    bounce: &mut Bounce,
) -> io::Result<Read> {
    let (tally, mut read) = (Tally::default(), Read::default());
    for (from, to, past) in cold.parts(at, at + dst.len() as u64) {
        let part = &mut dst[(from - at) as usize..(to - at) as usize];
        match past.then(&direct).flatten() {
            Some(d) => direct_piece(d, from, part, bounce, &tally)?,
            None => {
                read_exact_at(file, part, from)?;
                read.cached += part.len() as u64;
            }
        }
    }
    read.direct = tally.direct.into_inner();
    read.bounced = tally.bounced.into_inner();
    Ok(read)
}

/// `dst.len()` bytes at `at` past the page cache: the aligned middle straight into `dst` when
/// its address agrees with the file offset, the rest through `bounce`.
fn direct_piece(d: &File, at: u64, dst: &mut [u8], bounce: &mut Bounce, tally: &Tally) -> io::Result<()> {
    let end = at + dst.len() as u64;
    let (lo, hi) = (at.next_multiple_of(A), end - end % A);
    let mut bounced = dst.len() as u64;
    if (dst.as_ptr() as u64) % A == at % A && lo < hi {
        let (head, rest) = dst.split_at_mut((lo - at) as usize);
        let (middle, tail) = rest.split_at_mut((hi - lo) as usize);
        read_direct(d, middle, lo, middle.len())?;
        bounce.read(d, at, head)?;
        bounce.read(d, hi, tail)?;
        bounced = (head.len() + tail.len()) as u64;
    } else {
        bounce.read(d, at, dst)?;
    }
    tally.direct.fetch_add(dst.len() as u64, Relaxed);
    tally.bounced.fetch_add(bounced, Relaxed);
    Ok(())
}

/// At least `need` bytes at `at` into `buf`, both aligned, by O_DIRECT reads. The file may end
/// inside `buf` but not before `need`.
fn read_direct(d: &File, buf: &mut [u8], at: u64, need: usize) -> io::Result<()> {
    let mut done = 0;
    while done < need {
        let n = match read_at(d, &mut buf[done..], at + done as u64) {
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        // A short read resumes on the alignment; one that ends before `need` is the file's end.
        let next = done + n;
        let next = if next < need { next - next % A as usize } else { next };
        if next <= done {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("O_DIRECT read ended at {}", at + done as u64)));
        }
        done = next;
    }
    Ok(())
}

fn read_exact_at(f: &File, mut buf: &mut [u8], mut at: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match read_at(f, buf, at) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("the file ends at {at}"))),
            Ok(n) => (buf, at) = (&mut buf[n..], at + n as u64),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
pub(super) fn read_at(f: &File, buf: &mut [u8], at: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, at)
}

#[cfg(windows)]
pub(super) fn read_at(f: &File, buf: &mut [u8], at: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, buf, at)
}

/// One thread's aligned buffer for O_DIRECT reads its destination cannot take: zeroed, and one
/// alignment longer than asked, so an aligned start always fits.
#[derive(Default)]
pub struct Bounce {
    buf: Vec<u8>,
}

impl Bounce {
    /// `out.len()` bytes at `at`.
    fn read(&mut self, d: &File, at: u64, out: &mut [u8]) -> io::Result<()> {
        if !out.is_empty() {
            out.copy_from_slice(self.fill(d, at, out.len())?);
        }
        Ok(())
    }

    /// `len` bytes at `at`, read through the aligned cover of that range.
    fn fill(&mut self, d: &File, at: u64, len: usize) -> io::Result<&[u8]> {
        let from = at - at % A;
        let need = (at - from) as usize + len;
        let buf = self.get(need.next_multiple_of(A as usize));
        read_direct(d, buf, from, need)?;
        Ok(&buf[(at - from) as usize..need])
    }

    pub(super) fn get(&mut self, len: usize) -> &mut [u8] {
        let a = A as usize;
        if self.buf.len() < len + a {
            self.buf = vec![0; len + a];
        }
        let at = self.buf.as_ptr().align_offset(a);
        &mut self.buf[at..at + len]
    }
}

/// Reusable, fork-safe worker pool for parallel host reads. Each worker keeps its own aligned
/// [`Bounce`] buffer across calls, avoiding repeated OS thread spawns and buffer churn.
mod pool {
    use super::{Bounce, Condvar, Mutex, A};
    use std::any::Any;
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    use std::sync::PoisonError;

    const MAX_WORKERS: usize = 32;
    const MAX_RETAINED_BOUNCE: usize = (4 << 20) + A as usize;

    struct Batch {
        id: u64,
        func: *const (dyn Fn(&mut Bounce) + Sync),
        unclaimed: usize,
        running: usize,
        panic: Option<Box<dyn Any + Send>>,
    }

    // SAFETY: `func` points to a `Sync` closure that outlives every worker executing it because
    // `DispatchGuard::drop` waits until `running == 0` before returning to the caller.
    unsafe impl Send for Batch {}

    struct PoolState {
        next_id: u64,
        workers: usize,
        batches: Vec<Batch>,
    }

    struct Pool {
        state: Mutex<PoolState>,
        wake: Condvar,
        done: Condvar,
    }

    impl Pool {
        fn new() -> Self {
            Self {
                state: Mutex::new(PoolState {
                    next_id: 1,
                    workers: 0,
                    batches: Vec::new(),
                }),
                wake: Condvar::new(),
                done: Condvar::new(),
            }
        }
    }

    struct DispatchGuard<'a> {
        pool: &'a Pool,
        id: Option<u64>,
    }

    impl Drop for DispatchGuard<'_> {
        fn drop(&mut self) {
            let Some(id) = self.id.take() else { return };
            let mut state = self.pool.state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(batch) = state.batches.iter_mut().find(|b| b.id == id) {
                batch.unclaimed = 0;
            }
            while state.batches.iter().any(|b| b.id == id && b.running > 0) {
                state = self.pool.done.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
            let panic = state
                .batches
                .iter()
                .position(|b| b.id == id)
                .and_then(|idx| state.batches.swap_remove(idx).panic);
            drop(state);
            if let Some(payload) = panic {
                if !std::thread::panicking() {
                    resume_unwind(payload);
                }
            }
        }
    }

    pub(super) fn run(helpers: usize, work: &(dyn Fn(&mut Bounce) + Sync)) {
        if helpers == 0 {
            work(&mut Bounce::default());
            return;
        }
        let Some(pool) = global() else {
            work(&mut Bounce::default());
            return;
        };
        // SAFETY: `DispatchGuard` guarantees all workers finish running `func` before `run`
        // returns (including on unwind), so the erased lifetime never outlives `work`.
        let func: *const (dyn Fn(&mut Bounce) + Sync) = unsafe {
            std::mem::transmute::<&(dyn Fn(&mut Bounce) + Sync), &'static (dyn Fn(&mut Bounce) + Sync)>(work)
        };
        let desired = helpers.min(MAX_WORKERS);
        let id = {
            let mut state = pool.state.lock().unwrap_or_else(PoisonError::into_inner);
            while state.workers < desired {
                if std::thread::Builder::new()
                    .name("tensorfs-io".into())
                    .spawn(move || worker_loop(pool))
                    .is_ok()
                {
                    state.workers += 1;
                } else {
                    break;
                }
            }
            let grant = helpers.min(state.workers);
            if grant > 0 {
                let id = state.next_id;
                state.next_id = state.next_id.wrapping_add(1).max(1);
                state.batches.push(Batch {
                    id,
                    func,
                    unclaimed: grant,
                    running: 0,
                    panic: None,
                });
                pool.wake.notify_all();
                Some(id)
            } else {
                None
            }
        };
        let _guard = DispatchGuard { pool, id };
        work(&mut Bounce::default());
    }

    fn worker_loop(pool: &'static Pool) {
        let mut bounce = Bounce::default();
        loop {
            let (id, func) = {
                let mut state = pool.state.lock().unwrap_or_else(PoisonError::into_inner);
                loop {
                    if let Some(batch) = state.batches.iter_mut().find(|b| b.unclaimed > 0) {
                        batch.unclaimed -= 1;
                        batch.running += 1;
                        break (batch.id, batch.func);
                    }
                    state = pool.wake.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
            };
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: `batch.running > 0` keeps `DispatchGuard` waiting so `func` is valid.
                unsafe { (*func)(&mut bounce) };
            }));
            if bounce.buf.capacity() > MAX_RETAINED_BOUNCE {
                bounce = Bounce::default();
            }
            let mut state = pool.state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(batch) = state.batches.iter_mut().find(|b| b.id == id) {
                if let Err(payload) = outcome {
                    if batch.panic.is_none() {
                        batch.panic = Some(payload);
                    }
                }
                batch.running -= 1;
                if batch.running == 0 {
                    pool.done.notify_all();
                }
            }
        }
    }

    #[cfg(unix)]
    fn global() -> Option<&'static Pool> {
        use std::ptr;
        use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

        static SLOT: AtomicPtr<Pool> = AtomicPtr::new(ptr::null_mut());
        static REGISTERED: AtomicBool = AtomicBool::new(false);

        extern "C" fn after_fork() {
            // Only an atomic store: abandon the inherited pool (whose workers do not exist
            // in the child and whose mutex may be locked by a vanished parent thread).
            SLOT.store(ptr::null_mut(), Ordering::Release);
        }

        if !REGISTERED.load(Ordering::Acquire) {
            // SAFETY: `after_fork` has C ABI and performs only an atomic pointer store.
            if unsafe { libc::pthread_atfork(None, None, Some(after_fork)) } != 0 {
                return None;
            }
            REGISTERED.store(true, Ordering::Release);
        }
        let mut slot = SLOT.load(Ordering::Acquire);
        if slot.is_null() {
            let candidate = Box::into_raw(Box::new(Pool::new()));
            slot = match SLOT.compare_exchange(ptr::null_mut(), candidate, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => candidate,
                Err(published) => {
                    // SAFETY: `candidate` was never published and belongs solely to this thread.
                    unsafe { drop(Box::from_raw(candidate)); }
                    published
                }
            };
        }
        // SAFETY: published pools live for the remainder of this process; fork children reset `SLOT`.
        Some(unsafe { &*slot })
    }

    #[cfg(not(unix))]
    fn global() -> Option<&'static Pool> {
        use std::sync::OnceLock;
        static POOL: OnceLock<&'static Pool> = OnceLock::new();
        Some(*POOL.get_or_init(|| Box::leak(Box::new(Pool::new()))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn reusable_pool_handles_inline_parallel_and_concurrent_reads() {
        // 3 MiB file split across 1 MiB pieces so parallel pool dispatch is exercised.
        let payload: Vec<u8> = (0u32..(3 << 20)).map(|i| ((i.wrapping_mul(31) ^ (i >> 8)) & 0xff) as u8).collect();
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&payload).unwrap();
        tmp.flush().unwrap();
        let file = tmp.reopen().unwrap();

        // 1. Tiny read (< PARALLEL_THRESHOLD) takes the inline fast path.
        let mut tiny = vec![0u8; 4096];
        let copy = Copy { src: Src::File(&file, 8192), dst: Dst::host(&mut tiny) };
        // SAFETY: `tiny` is exclusively borrowed for this synchronous call.
        let stats = unsafe { crate::io::read(&[copy], &ReadOpts::default()) }.unwrap();
        assert_eq!(stats.bytes, 4096);
        assert_eq!(tiny, &payload[8192..12288]);

        // 2. Multi-piece large read (>= PARALLEL_THRESHOLD) uses the reusable worker pool.
        let mut out = vec![0u8; payload.len()];
        let copy = Copy { src: Src::File(&file, 0), dst: Dst::host(&mut out) };
        let opts = ReadOpts { threads: 4, request: 512 << 10, ..ReadOpts::default() };
        // SAFETY: `out` is exclusively borrowed for this synchronous call.
        let stats = unsafe { crate::io::read(&[copy], &opts) }.unwrap();
        assert_eq!(stats.bytes, payload.len() as u64);
        assert_eq!(out, payload);

        // 3. Concurrent callers sharing the global pool must complete without deadlock or corruption.
        std::thread::scope(|s| {
            for _ in 0..4 {
                let file = &file;
                let payload = &payload;
                let opts = opts.clone();
                s.spawn(move || {
                    for _ in 0..3 {
                        let mut buf = vec![0u8; payload.len()];
                        let copy = Copy { src: Src::File(file, 0), dst: Dst::host(&mut buf) };
                        // SAFETY: `buf` is exclusively owned by this thread for the call.
                        unsafe { crate::io::read(&[copy], &opts) }.unwrap();
                        assert_eq!(&buf, payload);
                    }
                });
            }
        });
    }
}
