//! Retained regions: state a model writes on the card once and reads every step (a prefix's
//! K/V). The core keeps one resident while there is room. A pinned host copy, taken on its own
//! stream behind compute, refills it: once that copy lands the core may evict the region and
//! fill it ahead of its next use, like a weight. Until then it stays pinned, so no byte is lost.
//! A write the card has no room for goes straight to that host copy, from the tensors it copies,
//! and the region is filled from it at its first use, as an evicted one is.
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, OnceLock, Weak};

use pyo3::{exceptions::{PyRuntimeError, PyValueError}, prelude::*};
use tensorfs::io::{self, Dst, ReadOpts, Src};
use tensorfs_cuda::cuda;

use super::pages::{Page, PyPages, Tier, WINDOW};
use super::{raise, release_region, source, use_region, Deferred, PyDevice, PyUse};

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

struct Retained {
    tier: Arc<Tier>,
    /// The one write: (offset, device address, bytes) of each tensor, taken by the first fill, and
    /// whether its host copy is taken.
    writes: Mutex<Option<(Vec<(u64, u64, usize)>, bool)>>,
    /// The host copy, once it landed.
    host: Mutex<Option<Arc<Page>>>,
    /// The region's pin when it has no host copy, and the stream that wrote it if one may still
    /// be taken: under pressure the core's ask spills it (`on_card`). A failed copy keeps it here.
    held: Mutex<Option<(varena::Pin, Option<u64>)>>,
}

impl Drop for Retained {
    fn drop(&mut self) {
        if let Some(page) = lock(&self.host).take().and_then(Arc::into_inner) {
            self.tier.spare(page);
        }
    }
}

struct RetainedSource(Arc<Retained>);

impl varena::Source for RetainedSource {
    fn ahead(&self) -> bool {
        lock(&self.0.host).is_some()
    }

    /// A demand fill copies on the consumer's stream, never through the reads ahead.
    fn reads(&self) -> bool {
        false
    }

    fn fill(&self, fill: varena::Fill, consumer: Option<u64>) -> varena::Result<Option<varena::Pin>> {
        let host = lock(&self.0.host).clone();
        match (host, consumer) {
            (Some(page), Some(consumer)) => {
                let len = fill.len();
                let copies: Vec<_> = page.windows().take_while(|(at, _)| *at < len)
                    .map(|(at, window)| Part::Host(at as u64, page.ptr() as u64 + at as u64, window.min(len - at))).collect();
                stream_fill(fill, consumer, &copies, Box::new(Holds(page))).map(Some)
            }
            (Some(page), None) => {
                if let Err(error) = refill(&fill, &page) {
                    return Err(source::abort(fill, varena::Error::Callback(error.to_string())));
                }
                source::publish(fill, None)
            }
            (None, Some(consumer)) => {
                let Some((writes, copied)) = lock(&self.0.writes).take() else {
                    source::decline(fill);
                    return Err(varena::Error::Invalid("a retained region's bytes are gone"));
                };
                let copies: Vec<_> = writes.iter().map(|&(at, from, len)| Part::Device(at, from, len)).collect();
                let pin = stream_fill(fill, consumer, &copies, Box::new(Holds(())))?;
                match copied {
                    true => spill(&self.0, pin.try_clone()?, consumer),
                    false => {
                        // It goes after every weight, once the core has asked for it (`on_card`).
                        pin.region().set_high(true)?;
                        *lock(&self.0.held) = Some((pin.try_clone()?, Some(consumer)));
                        on_card(&self.0, pin.device());
                    }
                }
                Ok(Some(pin))
            }
            (None, None) => {
                source::decline(fill);
                Err(varena::Error::Busy)
            }
        }
    }
}

/// What a stream-ordered fill's copies read, held until they complete.
struct Holds<T: Send + 'static>(T);
// SAFETY: retiring drops only host memory or nothing; the core retires it after its producers.
unsafe impl<T: Send + 'static> varena::FillResource for Holds<T> {
    fn retire(&mut self) -> varena::Result<varena::FillRetirement> {
        Ok(varena::FillRetirement::Complete)
    }
}

/// One copy into the region at an offset: from the card or from a registered host page.
enum Part {
    Device(u64, u64, usize),
    Host(u64, u64, usize),
}

/// The ahead worker's refill: one DMA per registered window of its host copy.
fn refill(fill: &varena::Fill, page: &Page) -> Result<(), io::Error> {
    let len = fill.len();
    let copies: Vec<_> = page.windows().take_while(|(at, _)| *at < len).map(|(at, window)| io::Copy {
        // SAFETY: `at` lies inside the page.
        src: Src::Host(unsafe { page.ptr().add(at) }),
        dst: Dst::Device { device: fill.device(), ptr: fill.ptr() + at as u64, len: window.min(len - at), stream: 0 },
    }).collect();
    // SAFETY: the Fill is exclusive, and the Retained holds the page through this read.
    unsafe { tensorfs_cuda::read(&copies, &ReadOpts::default()) }.map(drop)
}

/// `copies` into the region on the consumer's stream, published in that stream's order: the
/// caller's thread waits for nothing.
fn stream_fill(fill: varena::Fill, consumer: u64, copies: &[Part], holds: Box<dyn varena::FillResource>) -> varena::Result<varena::Pin> {
    let device = fill.device();
    // SAFETY: the consumer stream is the one writer; `holds` keeps the host source until it is done.
    let mut session = unsafe { fill.into_async(varena::FillOwners::new(vec![consumer], vec![holds])) };
    let destination = session.begin()?;
    let copied = (|| -> cuda::Result<()> {
        let driver = cuda::driver()?;
        // SAFETY: `spiller`'s primary context is retained for process lifetime.
        let _context = unsafe { cuda::CtxGuard::enter(spiller(device)?.context as cuda::CUcontext) }?;
        let stream = consumer as cuda::CUstream;
        for copy in copies {
            // SAFETY: live device spans of this context, or a registered host page `holds` keeps;
            // the fill owns the destination.
            match *copy {
                Part::Device(at, from, len) => cuda::check("cuMemcpyDtoDAsync", unsafe {
                    (driver.memcpy_dtod_async)(destination.ptr + at, from, len, stream)
                })?,
                Part::Host(at, from, len) => cuda::check("cuMemcpyHtoDAsync", unsafe {
                    (driver.memcpy_htod_async)(destination.ptr + at, from as *const std::ffi::c_void, len, stream)
                })?,
            }
        }
        Ok(())
    })();
    if let Err(error) = copied {
        let cause = varena::Error::Callback(error.to_string());
        // SAFETY: nothing submits again; what was enqueued went on the consumer stream.
        let _ = unsafe { session.abort(cause.clone()) };
        return Err(cause);
    }
    // SAFETY: every byte is enqueued on the consumer, and nothing else writes.
    unsafe { session.publish_to(consumer) }
}

struct Job {
    retained: Weak<Retained>,
    pin: varena::Pin,
    /// The stream that wrote it: a copy refused for room is asked again behind it.
    stream: u64,
    /// Recorded on the writer's stream after its copies.
    ready: usize,
    /// Told once the copy landed or failed: an ask waits for its spills.
    done: Option<mpsc::Sender<()>>,
}

struct Spiller {
    context: usize,
    jobs: Mutex<mpsc::Sender<Job>>,
}

/// This device's spill worker: one stream, one copy at a time, never the caller's thread.
fn spiller(device: i32) -> cuda::Result<Arc<Spiller>> {
    static SPILLERS: OnceLock<Mutex<HashMap<i32, Arc<Spiller>>>> = OnceLock::new();
    let mut spillers = lock(SPILLERS.get_or_init(Mutex::default));
    if let Some(spiller) = spillers.get(&device) {
        return Ok(spiller.clone());
    }
    let (_, context) = cuda::primary_context(device)?;
    let (sender, jobs) = mpsc::channel();
    let raw = context as usize;
    std::thread::Builder::new().name(format!("varena-spill-{device}"))
        .spawn(move || run(device, raw, jobs))
        .map_err(|error| cuda::Error::CudaUnavailable(format!("spill worker could not start: {error}")))?;
    let spiller = Arc::new(Spiller { context: context as usize, jobs: Mutex::new(sender) });
    spillers.insert(device, spiller.clone());
    Ok(spiller)
}

static WARNED: AtomicBool = AtomicBool::new(false);

/// Its copy failed: the region keeps this pin, and stays on the card until its owner goes.
fn keep(retained: &Weak<Retained>, pin: varena::Pin, error: &str) {
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!("a retained region stays on the card: its host copy failed: {error}");
    }
    if let Some(retained) = retained.upgrade() {
        *lock(&retained.held) = Some((pin, None));
    }
}

/// One device's retained regions kept on the card, and the cache owner the core asks once every
/// weight that could go has gone: it spills them, so they leave in the next class like weights,
/// whatever the room did since their call decided to keep them (a foreign program, a display).
struct OnCard {
    regions: Mutex<Vec<Weak<Retained>>>,
    owner: OnceLock<varena::CacheOwner>,
}

fn on_card(retained: &Arc<Retained>, device: i32) {
    static DEVICES: OnceLock<Mutex<HashMap<i32, Arc<OnCard>>>> = OnceLock::new();
    let card = lock(DEVICES.get_or_init(Mutex::default)).entry(device)
        .or_insert_with(|| Arc::new(OnCard { regions: Mutex::default(), owner: OnceLock::new() })).clone();
    {
        let mut regions = lock(&card.regions);
        regions.retain(|region| region.strong_count() != 0);
        regions.push(Arc::downgrade(retained));
    }
    let asked = card.clone();
    let owner = card.owner.get_or_init(|| {
        varena::CacheOwner::new(device, move |bytes| Ok(asked.spill(bytes)))
            .expect("a retained regions' cache owner")
    });
    let _ = owner.touch();
}

impl OnCard {
    /// Spill at least `bytes` of them, oldest first, and wait for the copies: each then goes
    /// unpinned, with its host copy, in the core's next class.
    fn spill(&self, bytes: usize) -> varena::cache_owner::CallbackResult {
        let mut regions = lock(&self.regions);
        regions.retain(|region| region.strong_count() != 0);
        let (done, landed) = mpsc::channel();
        let (mut asked, mut freed) = (0, 0);
        while freed < bytes && !regions.is_empty() {
            let weak = regions.remove(0);
            let Some(retained) = weak.upgrade() else { continue };
            let Some((pin, Some(stream))) = lock(&retained.held).take() else { continue };
            freed += pin.len();
            if queue(&weak, pin, stream, Some(done.clone())) {
                asked += 1;
            }
        }
        drop(regions);
        for _ in 0..asked {
            let _ = landed.recv();
        }
        if asked == 0 { varena::cache_owner::CallbackResult::Declined } else { varena::cache_owner::CallbackResult::Returned }
    }
}

/// Queue the host copy of a region just written on `consumer`.
fn spill(retained: &Arc<Retained>, pin: varena::Pin, consumer: u64) {
    queue(&Arc::downgrade(retained), pin, consumer, None);
}

/// The host copy of a region `stream` wrote, behind that stream's work so far. False: it could not
/// be queued, and the region keeps its pin.
fn queue(retained: &Weak<Retained>, pin: varena::Pin, stream: u64, done: Option<mpsc::Sender<()>>) -> bool {
    let ready = (|| -> Result<(Arc<Spiller>, usize), String> {
        let spiller = spiller(pin.device()).map_err(|error| error.to_string())?;
        let driver = cuda::driver().map_err(|error| error.to_string())?;
        // SAFETY: `spiller`'s primary context is retained for process lifetime.
        let _context = unsafe { cuda::CtxGuard::enter(spiller.context as cuda::CUcontext) }.map_err(|error| error.to_string())?;
        let mut event = std::ptr::null_mut();
        // SAFETY: an out-parameter, then a live event and stream of this context.
        unsafe {
            cuda::check("cuEventCreate", (driver.event_create)(&mut event, cuda::EVENT_DISABLE_TIMING))
                .map_err(|error| error.to_string())?;
            if let Err(error) = cuda::check("cuEventRecord", (driver.event_record)(event, stream as cuda::CUstream)) {
                (driver.event_destroy)(event);
                return Err(error.to_string());
            }
        }
        Ok((spiller, event as usize))
    })();
    let (spiller, ready) = match ready {
        Ok(ready) => ready,
        Err(error) => {
            keep(retained, pin, &error);
            return false;
        }
    };
    let sent = lock(&spiller.jobs).send(Job { retained: retained.clone(), pin, stream, ready, done });
    if let Err(mpsc::SendError(job)) = sent {
        keep(&job.retained, job.pin, "the spill worker is gone");
        return false;
    }
    true
}

fn run(device: i32, context: usize, jobs: mpsc::Receiver<Job>) {
    let stream = cuda::Stream::new(device);
    // The last copy's tier and size: idle, the worker makes the next one's page.
    let mut last: Option<(Arc<Tier>, usize)> = None;
    loop {
        let job = match jobs.try_recv() {
            Ok(job) => job,
            Err(mpsc::TryRecvError::Disconnected) => return,
            Err(mpsc::TryRecvError::Empty) => {
                if let Some((tier, len)) = last.take() {
                    tier.spare_ahead(len);
                }
                match jobs.recv() {
                    Ok(job) => job,
                    Err(_) => return,
                }
            }
        };
        last = job.retained.upgrade().map(|retained| (retained.tier.clone(), job.pin.len()));
        let copied = match &stream {
            Ok(stream) => copy(&job, stream, context),
            Err(error) => Err(error.to_string()),
        };
        if let Ok(driver) = cuda::driver() {
            // SAFETY: recorded by `spill`, waited on by this stream's copies, which finished or failed.
            unsafe { (driver.event_destroy)(job.ready as cuda::CUevent) };
        }
        match copied {
            Ok(Some(page)) => {
                match job.retained.upgrade() {
                    Some(retained) => *lock(&retained.host) = Some(Arc::new(page)),
                    None => drop(page),
                }
                // SAFETY: the writer finished before the copy began, and the copy has completed.
                release_region(unsafe { job.pin.into_completed_region() });
            }
            // No host room now, idle peers asked: it stays on the card and spillable, so the
            // core's next ask tries again (Paul 11-07: keep trying while any lever can make it fit).
            Ok(None) => match job.retained.upgrade() {
                Some(retained) => {
                    *lock(&retained.held) = Some((job.pin, Some(job.stream)));
                    on_card(&retained, device);
                }
                None => drop(job.pin),
            },
            Err(error) => keep(&job.retained, job.pin, &error),
        }
        if let Some(done) = job.done {
            let _ = done.send(());
        }
    }
}

/// Whether `error` is the core's refusal of room (`raise`'s `Exhausted`, for both of varena's).
fn refusal(py: Python<'_>, error: &PyErr) -> bool {
    py.import("tensorfs.varena.api").and_then(|api| api.getattr("Exhausted"))
        .is_ok_and(|class| error.is_instance(py, &class))
}

/// `parts`, live on the card and ordered on `stream`, straight into a registered host page taken
/// for the region, and the page its host copy: the region's fill reads it from there. False: no
/// host room for it either. The copies run on `stream` and are waited for, so the tensors they
/// read may go when this returns.
fn land(retained: &Retained, device: i32, stream: u64, parts: &[(u64, u64, usize)], len: usize) -> Result<bool, String> {
    let Some(page) = retained.tier.retained_page(len)? else { return Ok(false) };
    let copied = (|| -> cuda::Result<()> {
        let driver = cuda::driver()?;
        // SAFETY: `spiller`'s primary context is retained for process lifetime.
        let _context = unsafe { cuda::CtxGuard::enter(spiller(device)?.context as cuda::CUcontext) }?;
        let raw = stream as cuda::CUstream;
        for &(at, from, bytes) in parts {
            let (mut at, mut from, end) = (at as usize, from, at as usize + bytes);
            // One copy a registered window of the page.
            while at < end {
                let stop = end.min((at / WINDOW + 1) * WINDOW);
                // SAFETY: a live device span ordered on `stream`, into the registered page.
                cuda::check("cuMemcpyDtoHAsync", unsafe {
                    (driver.memcpy_dtoh_async)(page.ptr().add(at).cast(), from, stop - at, raw)
                })?;
                from += (stop - at) as u64;
                at = stop;
            }
        }
        // SAFETY: the caller's live stream.
        cuda::check("cuStreamSynchronize", unsafe { (driver.stream_synchronize)(raw) })
    })();
    match copied {
        Ok(()) => {
            *lock(&retained.host) = Some(Arc::new(page));
            Ok(true)
        }
        Err(error) => {
            // Unproven: the driver may still write the page, so it is never freed.
            std::mem::forget(page);
            Err(error.to_string())
        }
    }
}

/// The region's bytes into a registered host page, after its writer, window by window. None: no
/// host room for it now.
fn copy(job: &Job, stream: &cuda::Stream, context: usize) -> Result<Option<Page>, String> {
    let len = job.pin.len();
    let tier = job.retained.upgrade().map(|retained| retained.tier.clone()).ok_or("its owner went")?;
    let Some(page) = tier.retained_page(len)? else { return Ok(None) };
    let copied = (|| -> cuda::Result<()> {
        let driver = cuda::driver()?;
        // SAFETY: `context` is the spill worker's retained primary context for this device.
        let _context = unsafe { cuda::CtxGuard::enter(context as cuda::CUcontext) }?;
        let raw = stream.raw() as cuda::CUstream;
        // SAFETY: a live stream and an event recorded after the writer's copies.
        cuda::check("cuStreamWaitEvent", unsafe { (driver.stream_wait_event)(raw, job.ready as cuda::CUevent, 0) })?;
        for (at, window) in page.windows().take_while(|(at, _)| *at < len) {
            // SAFETY: the pin keeps the device span mapped; `at` lies inside the registered page.
            cuda::check("cuMemcpyDtoHAsync", unsafe {
                (driver.memcpy_dtoh_async)(page.ptr().add(at).cast(), job.pin.ptr() + at as u64, window.min(len - at), raw)
            })?;
        }
        stream.drain()
    })();
    match copied {
        Ok(()) => Ok(Some(page)),
        Err(error) => {
            // Unproven: the driver may still write the page, so it is never freed.
            std::mem::forget(page);
            Err(error.to_string())
        }
    }
}

#[pyclass(name = "_VarenaRetained", module = "tensorfs._ext", frozen)]
pub(super) struct PyRetained {
    region: Deferred<Arc<varena::Region>>,
    retained: Arc<Retained>,
}

impl Drop for PyRetained {
    fn drop(&mut self) {
        drop(lock(&self.retained.held).take());
        if let Some(region) = self.region.value.take() {
            if self.region.pid == std::process::id() {
                release_region(region);
            } else {
                std::mem::forget(region);
            }
        }
    }
}

#[pymethods]
impl PyRetained {
    /// A retained Region of `bytes` on `device`, its host copy in `pages`' memory.
    #[new]
    fn new(py: Python<'_>, device: PyRef<'_, PyDevice>, pages: PyRef<'_, PyPages>, bytes: usize) -> PyResult<Self> {
        let owner = device.owner()?;
        let retained = Arc::new(Retained {
            tier: pages.tier.clone(), writes: Mutex::new(None), host: Mutex::new(None), held: Mutex::new(None),
        });
        let source = Arc::new(RetainedSource(retained.clone()));
        let region = py.detach(|| owner.region(bytes, source).and_then(|region| region.set_retained().map(|()| region)))
            .map_err(|error| raise(py, error))?;
        Ok(Self { region: Deferred::new(region), retained })
    }

    /// Copy `parts`, (offset, device address, bytes) of live tensors ordered on `stream`, into the
    /// region on `stream`, pinned for it. Once, before any other use. `spill`: a host copy is taken
    /// behind compute, and the region is evictable once it lands; else it stays on the card.
    /// None: the card had no room for the region with everything evictable gone, so the parts went
    /// to its host copy, and its first use fills it from there (`use_on`), as an evicted one.
    /// Qwen-Image 2's prefix K/V at a 6 GiB cap: 677 MB a layer beside the 4 GiB its step held.
    #[pyo3(signature = (stream, parts, *, spill = true))]
    fn write(&self, py: Python<'_>, stream: u64, parts: Vec<(u64, u64, usize)>, spill: bool) -> PyResult<Option<PyUse>> {
        if parts.iter().any(|&(at, _, len)| at as usize + len > self.region.len()) {
            return Err(PyValueError::new_err("a retained part lies past its region"));
        }
        *lock(&self.retained.writes) = Some((parts.clone(), spill));
        let refused = match use_region(py, &self.region, stream) {
            Ok(used) => return Ok(Some(used)),
            Err(error) if refusal(py, &error) => error,
            Err(error) => return Err(error),
        };
        lock(&self.retained.writes).take();
        let (retained, device, len) = (&self.retained, self.region.device(), self.region.len());
        match py.detach(|| land(retained, device, stream, &parts, len)) {
            Ok(true) => Ok(None),
            Ok(false) => Err(refused),
            Err(error) => Err(PyRuntimeError::new_err(format!("{refused}; its host copy failed too: {error}"))),
        }
    }

    /// Its device address: the same with or without its bytes on the card.
    #[getter]
    fn ptr(&self) -> u64 {
        self.region.ptr()
    }

    /// Pinned for `stream`: refilled from its host copy if it was evicted.
    fn use_on(&self, py: Python<'_>, stream: u64) -> PyResult<PyUse> {
        use_region(py, &self.region, stream)
    }

    /// Whether its host copy has landed.
    #[getter]
    fn landed(&self) -> bool {
        lock(&self.retained.host).is_some()
    }

    #[getter]
    fn resident(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.region.is_resident()).map_err(|error| raise(py, error))
    }
}
