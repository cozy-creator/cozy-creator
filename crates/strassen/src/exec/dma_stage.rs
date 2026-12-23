//! Direct pinned-host DMA staging ring (`PinnedDmaRing`) with bounded 2-slot host staging
//! (`<= 128 MiB`, `#5375`), VFIO-safe reusable pageable bounce staging (`var-051`), opt-in
//! `cuMemHostRegister` zero-copy upload, persistent `HostWeightSlab` direct async H2D, and
//! pageable fallback.
//!
//! Strictly `#![forbid(unsafe_code)]` — zero raw CUDA FFI! Reuses `crate::cuda_ffi` safe RAII
//! wrappers and `varena::PinnedHostBudget` / `varena::ledger::host` admission.

#![forbid(unsafe_code)]

#[cfg(feature = "cuda")]
use std::collections::VecDeque;
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread::JoinHandle;

use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{
    ContextHandle, CudaDriver, DeviceBuf, PinnedH2DTransfer, PinnedHostBuf, StreamHandle, SyncEvent,
};
use crate::exec::executor::ExecError;

pub const PINNED_DMA_RING_SLOTS: usize = 2;
pub const DEFAULT_PINNED_DMA_SLOT_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_PINNED_DMA_STAGE_BYTES: usize = 128 * 1024 * 1024;
pub const HOST_PAGE_ALIGN_BYTES: usize = 4096;

/// Reusable pageable bounce chunk size (`4 MiB`), matching Linux VFIO safe staging (`var-051`).
///
/// OS `pread()` MUST NEVER target `cuMemHostAlloc` DMA-pinned pages directly: on cloud VFIO GPUs
/// that collapses NVMe throughput by ~200x (~16 MB/s vs 3–7 GB/s). Reading into pre-faulted
/// 4 MiB pageable bounce buffers and copying via user-space `memcpy` preserves full bandwidth.
pub const DMA_BOUNCE_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Maximum idle pre-faulted pageable bounce buffers retained process-wide (`8 × 4 MiB = 32 MiB`).
pub const DMA_BOUNCE_MAX_BUFFERS: usize = 8;

/// Persistent bounded background I/O worker threads for parallel `pread` into pageable bounce
/// buffers (replaces per-tensor `std::thread::scope` thread spawning).
pub const DMA_IO_WORKER_THREADS: usize = 4;

const DMA_MIN_BOUNCE_BYTES: usize = 64 * 1024;
const DMA_PARALLEL_READ_MIN_BYTES: usize = 8 * 1024 * 1024;
#[cfg(any(feature = "cuda", test))]
const ZERO_PAD_CHUNK_BYTES: usize = 4096;
#[cfg(any(feature = "cuda", test))]
static ZERO_PAD_BUF: [u8; ZERO_PAD_CHUNK_BYTES] = [0u8; ZERO_PAD_CHUNK_BYTES];

#[cfg(feature = "cuda")]
const MAX_IN_FLIGHT_PINNED_SLABS: usize = 4;

/// Configuration for [`PinnedDmaRing`] (default `2 × 64 MiB = 128 MiB` max host staging RAM).
///
/// `enable_zero_copy_register` defaults to `false` (`review-5400-exec` S8) so unmeasured per-call
/// page pin/unpin overhead is disabled until TensorFS chunk-lifetime registration is wired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedDmaConfig {
    pub slot_bytes: usize,
    pub max_total_bytes: usize,
    pub enable_zero_copy_register: bool,
}

impl Default for PinnedDmaConfig {
    fn default() -> Self {
        Self {
            slot_bytes: DEFAULT_PINNED_DMA_SLOT_BYTES,
            max_total_bytes: MAX_PINNED_DMA_STAGE_BYTES,
            enable_zero_copy_register: false,
        }
    }
}

impl PinnedDmaConfig {
    #[inline]
    pub fn effective_max_total_bytes(&self) -> usize {
        self.max_total_bytes.min(MAX_PINNED_DMA_STAGE_BYTES)
    }
    #[inline]
    pub fn effective_slot_bytes(&self) -> usize {
        self.slot_bytes
            .min(self.effective_max_total_bytes() / PINNED_DMA_RING_SLOTS)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DmaUploadKind {
    ZeroCopyRegistered,
    PersistentSlab,
    PinnedRing,
    PageableFallback,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaUploadOutcome {
    pub kind: Option<DmaUploadKind>,
    pub bytes: u64,
    pub zero_copy_bytes: u64,
    pub pinned_ring_bytes: u64,
    pub fallback_bytes: u64,
    pub stage_peak_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaUploadTelemetry {
    pub pinned_dma_bytes_total: u64,
    pub pinned_dma_zero_copy_bytes_total: u64,
    pub pinned_dma_fallback_bytes_total: u64,
    pub pinned_stage_peak_bytes: u64,
}

/// Telemetry counters for [`DmaBouncePool`] VFIO-safe pageable staging.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BouncePoolTelemetry {
    pub reads_total: u64,
    pub bytes_total: u64,
    pub buffer_allocs_total: u64,
    pub buffer_reuses_total: u64,
    pub parallel_batches_total: u64,
}

/// One coalesced positioned read from an open chunk/shard file into a destination buffer range.
#[derive(Debug, Clone)]
pub struct CoalescedFileRead {
    pub file: Arc<File>,
    pub file_offset: u64,
    pub dst_offset: usize,
    pub len: usize,
}

/// One segment streamed through [`PinnedDmaRing::upload_spans`] without intermediate heap copies.
#[derive(Debug, Clone, Copy)]
pub enum DmaStageSpan<'a> {
    FileSlice {
        file: &'a Arc<File>,
        offset: u64,
        length: usize,
    },
    Bytes(&'a [u8]),
    ZeroPad(usize),
}

impl DmaStageSpan<'_> {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::FileSlice { length, .. } => *length,
            Self::Bytes(b) => b.len(),
            Self::ZeroPad(n) => *n,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn check_dma_cancel(cancel: Option<&AtomicBool>) -> Result<(), ExecError> {
    super::cancel::check()?;
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err(ExecError::Cancelled);
    }
    Ok(())
}

struct IoReadJob {
    file: Arc<File>,
    file_offset: u64,
    dst_offset: usize,
    len: usize,
    buf: Vec<u8>,
    reply: mpsc::Sender<IoReadReply>,
}

struct IoReadReply {
    dst_offset: usize,
    len: usize,
    buf: Vec<u8>,
    result: std::io::Result<()>,
}

struct PersistentIoWorkers {
    tx: Option<mpsc::Sender<IoReadJob>>,
    handles: Vec<JoinHandle<()>>,
}

impl PersistentIoWorkers {
    fn spawn(worker_count: usize) -> Self {
        let count = worker_count.max(1);
        let (tx, rx) = mpsc::channel::<IoReadJob>();
        let shared_rx = Arc::new(Mutex::new(rx));
        let mut handles = Vec::with_capacity(count);
        for idx in 0..count {
            let rx = Arc::clone(&shared_rx);
            let builder = std::thread::Builder::new().name(format!("cozy-dma-io-{idx}"));
            let spawn_res = builder.spawn(move || {
                loop {
                    let job = {
                        let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                        guard.recv()
                    };
                    let Ok(mut job) = job else {
                        break;
                    };
                    let res = cozytensors::direct::read_file_exact_at(
                        &job.file,
                        &mut job.buf[..job.len],
                        job.file_offset,
                    );
                    let _ = job.reply.send(IoReadReply {
                        dst_offset: job.dst_offset,
                        len: job.len,
                        buf: job.buf,
                        result: res,
                    });
                }
            });
            if let Ok(handle) = spawn_res {
                handles.push(handle);
            }
        }
        Self {
            tx: Some(tx),
            handles,
        }
    }

    #[inline]
    fn sender(&self) -> Option<&mpsc::Sender<IoReadJob>> {
        (!self.handles.is_empty()).then_some(self.tx.as_ref()).flatten()
    }
}

impl Drop for PersistentIoWorkers {
    fn drop(&mut self) {
        self.tx.take();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Bounded pool of reusable pre-faulted pageable bounce buffers paired with a lazily-spawned
/// persistent I/O worker pool (`var-051`).
///
/// Guarantees:
/// 1. OS `pread()` / `seek_read()` NEVER writes directly into `cuMemHostAlloc` pinned memory.
/// 2. Pageable bounce buffers are reused without `mmap`/`munmap` minor page-fault churn
///    (bounded strictly to `max_bufs × chunk_bytes`, default `32 MiB`).
/// 3. Parallel multi-chunk NVMe reads reuse persistent workers instead of spawning OS threads
///    per tensor.
pub struct DmaBouncePool {
    free_bufs: Mutex<Vec<Vec<u8>>>,
    max_bufs: usize,
    chunk_bytes: usize,
    worker_count: usize,
    workers: OnceLock<PersistentIoWorkers>,
    reads_total: AtomicU64,
    bytes_total: AtomicU64,
    buffer_allocs_total: AtomicU64,
    buffer_reuses_total: AtomicU64,
    parallel_batches_total: AtomicU64,
}

struct OwnedBounceGuard<'a> {
    pool: &'a DmaBouncePool,
    buf: Option<Vec<u8>>,
}

impl OwnedBounceGuard<'_> {
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf.as_mut().expect("bounce buf live").as_mut_slice()
    }
}

impl Drop for OwnedBounceGuard<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.return_buf(buf);
        }
    }
}

impl Default for DmaBouncePool {
    fn default() -> Self {
        Self::new()
    }
}

impl DmaBouncePool {
    pub fn new() -> Self {
        Self::with_limits(
            DMA_IO_WORKER_THREADS,
            DMA_BOUNCE_MAX_BUFFERS,
            DMA_BOUNCE_CHUNK_BYTES,
        )
    }

    pub fn with_limits(worker_count: usize, max_bufs: usize, chunk_bytes: usize) -> Self {
        Self {
            free_bufs: Mutex::new(Vec::with_capacity(max_bufs.min(16))),
            max_bufs: max_bufs.max(1),
            chunk_bytes: chunk_bytes.max(4096),
            worker_count: worker_count.max(1),
            workers: OnceLock::new(),
            reads_total: AtomicU64::new(0),
            bytes_total: AtomicU64::new(0),
            buffer_allocs_total: AtomicU64::new(0),
            buffer_reuses_total: AtomicU64::new(0),
            parallel_batches_total: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    pub fn pooled_buffer_count(&self) -> usize {
        self.free_bufs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn telemetry(&self) -> BouncePoolTelemetry {
        BouncePoolTelemetry {
            reads_total: self.reads_total.load(Ordering::Relaxed),
            bytes_total: self.bytes_total.load(Ordering::Relaxed),
            buffer_allocs_total: self.buffer_allocs_total.load(Ordering::Relaxed),
            buffer_reuses_total: self.buffer_reuses_total.load(Ordering::Relaxed),
            parallel_batches_total: self.parallel_batches_total.load(Ordering::Relaxed),
        }
    }

    fn take_buf(&self, desired_len: usize) -> Vec<u8> {
        let min_len = DMA_MIN_BOUNCE_BYTES.min(self.chunk_bytes);
        let target = desired_len.clamp(min_len, self.chunk_bytes);
        let popped = self
            .free_bufs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop();
        match popped {
            Some(mut buf) => {
                self.buffer_reuses_total.fetch_add(1, Ordering::Relaxed);
                if buf.len() < target {
                    buf.resize(target, 0);
                }
                buf
            }
            None => {
                self.buffer_allocs_total.fetch_add(1, Ordering::Relaxed);
                vec![0u8; target]
            }
        }
    }

    fn return_buf(&self, buf: Vec<u8>) {
        if buf.capacity() <= self.chunk_bytes.saturating_add(64 * 1024) {
            let mut pool = self.free_bufs.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < self.max_bufs {
                pool.push(buf);
            }
        }
    }

    fn checkout(&self, desired_len: usize) -> OwnedBounceGuard<'_> {
        OwnedBounceGuard {
            pool: self,
            buf: Some(self.take_buf(desired_len)),
        }
    }

    fn read_file_sync_via_bounce(
        &self,
        file: &File,
        file_off: u64,
        dst: &mut [u8],
        cancel: Option<&AtomicBool>,
    ) -> Result<(), ExecError> {
        if dst.is_empty() {
            return Ok(());
        }
        let mut guard = self.checkout(dst.len());
        let bounce = guard.as_mut_slice();
        let mut done = 0usize;
        while done < dst.len() {
            check_dma_cancel(cancel)?;
            let take = (dst.len() - done).min(self.chunk_bytes).min(bounce.len());
            let pos = file_off
                .checked_add(done as u64)
                .ok_or_else(|| ExecError::Backend {
                    context: "dma_bounce_read".to_owned(),
                    detail: "file offset overflow".to_owned(),
                })?;
            cozytensors::direct::read_file_exact_at(file, &mut bounce[..take], pos).map_err(
                |e| ExecError::Backend {
                    context: "dma_bounce_read".to_owned(),
                    detail: format!("read {take} B at offset {pos}: {e}"),
                },
            )?;
            dst[done..done + take].copy_from_slice(&bounce[..take]);
            self.reads_total.fetch_add(1, Ordering::Relaxed);
            self.bytes_total.fetch_add(take as u64, Ordering::Relaxed);
            done += take;
        }
        Ok(())
    }

    /// Read `dst.len()` bytes from `file` at `file_off` into `dst` strictly through reusable
    /// pageable bounce buffers (never issuing `pread` directly onto `dst`).
    pub fn read_file_exact_via_bounce(
        &self,
        file: &File,
        file_off: u64,
        dst: &mut [u8],
        cancel: Option<&AtomicBool>,
    ) -> Result<(), ExecError> {
        if dst.is_empty() {
            return Ok(());
        }
        let parallel_min = DMA_PARALLEL_READ_MIN_BYTES.min(self.chunk_bytes.saturating_mul(2));
        if dst.len() >= parallel_min
            && self.worker_count > 1
            && let Ok(cloned) = file.try_clone()
        {
            let arc_file = Arc::new(cloned);
            return self.read_arc_file_exact_via_bounce(&arc_file, file_off, dst, cancel);
        }
        self.read_file_sync_via_bounce(file, file_off, dst, cancel)
    }

    /// Zero-dup variant of [`Self::read_file_exact_via_bounce`] for callers holding `Arc<File>`.
    pub fn read_arc_file_exact_via_bounce(
        &self,
        file: &Arc<File>,
        file_off: u64,
        dst: &mut [u8],
        cancel: Option<&AtomicBool>,
    ) -> Result<(), ExecError> {
        if dst.is_empty() {
            return Ok(());
        }
        let parallel_min = DMA_PARALLEL_READ_MIN_BYTES.min(self.chunk_bytes.saturating_mul(2));
        if dst.len() < parallel_min || self.worker_count <= 1 {
            return self.read_file_sync_via_bounce(file.as_ref(), file_off, dst, cancel);
        }
        let span = CoalescedFileRead {
            file: Arc::clone(file),
            file_offset: file_off,
            dst_offset: 0,
            len: dst.len(),
        };
        self.read_coalesced_spans_via_bounce(&[span], dst, cancel)
    }

    /// Read multiple coalesced `(file, file_offset, dst_offset, len)` spans into `dst` strictly
    /// through reusable pageable bounce buffers, overlapping persistent I/O workers with CPU
    /// `memcpy` into `dst` when `>= 2` chunks are scheduled.
    pub fn read_coalesced_spans_via_bounce(
        &self,
        spans: &[CoalescedFileRead],
        dst: &mut [u8],
        cancel: Option<&AtomicBool>,
    ) -> Result<(), ExecError> {
        if spans.is_empty() {
            return Ok(());
        }
        let mut chunks: Vec<(Arc<File>, u64, usize, usize)> = Vec::with_capacity(spans.len());
        let mut total_bytes = 0usize;
        for sp in spans {
            if sp.len == 0 {
                continue;
            }
            let end = sp
                .dst_offset
                .checked_add(sp.len)
                .ok_or_else(|| ExecError::Backend {
                    context: "dma_bounce_spans".to_owned(),
                    detail: "span dst_offset + len overflow".to_owned(),
                })?;
            if end > dst.len() {
                return Err(ExecError::ByteLengthMismatch {
                    context: "dma_bounce_spans".to_owned(),
                    expected: end,
                    actual: dst.len(),
                });
            }
            let mut off = 0usize;
            while off < sp.len {
                let take = (sp.len - off).min(self.chunk_bytes);
                let foff = sp
                    .file_offset
                    .checked_add(off as u64)
                    .ok_or_else(|| ExecError::Backend {
                        context: "dma_bounce_spans".to_owned(),
                        detail: "span file_offset overflow".to_owned(),
                    })?;
                chunks.push((Arc::clone(&sp.file), foff, sp.dst_offset + off, take));
                off += take;
            }
            total_bytes = total_bytes.saturating_add(sp.len);
        }
        if total_bytes == 0 {
            return Ok(());
        }

        // Single chunk or single worker: run synchronously on caller with zero channel overhead.
        if chunks.len() <= 1 || self.worker_count <= 1 {
            let max_len = chunks.iter().map(|c| c.3).max().unwrap_or(0);
            let mut guard = self.checkout(max_len);
            let bounce = guard.as_mut_slice();
            for (file, foff, doff, len) in chunks {
                check_dma_cancel(cancel)?;
                cozytensors::direct::read_file_exact_at(&file, &mut bounce[..len], foff).map_err(
                    |e| ExecError::Backend {
                        context: "dma_bounce_spans".to_owned(),
                        detail: format!("read {len} B at offset {foff}: {e}"),
                    },
                )?;
                dst[doff..doff + len].copy_from_slice(&bounce[..len]);
                self.reads_total.fetch_add(1, Ordering::Relaxed);
                self.bytes_total.fetch_add(len as u64, Ordering::Relaxed);
            }
            return Ok(());
        }

        let workers = self
            .workers
            .get_or_init(|| PersistentIoWorkers::spawn(self.worker_count));
        let Some(tx) = workers.sender() else {
            let max_len = chunks.iter().map(|c| c.3).max().unwrap_or(0);
            let mut guard = self.checkout(max_len);
            let bounce = guard.as_mut_slice();
            for (file, foff, doff, len) in chunks {
                check_dma_cancel(cancel)?;
                cozytensors::direct::read_file_exact_at(&file, &mut bounce[..len], foff).map_err(
                    |e| ExecError::Backend {
                        context: "dma_bounce_spans".to_owned(),
                        detail: format!("read {len} B at offset {foff}: {e}"),
                    },
                )?;
                dst[doff..doff + len].copy_from_slice(&bounce[..len]);
                self.reads_total.fetch_add(1, Ordering::Relaxed);
                self.bytes_total.fetch_add(len as u64, Ordering::Relaxed);
            }
            return Ok(());
        };

        self.parallel_batches_total.fetch_add(1, Ordering::Relaxed);
        let (reply_tx, reply_rx) = mpsc::channel::<IoReadReply>();
        let window = self.max_bufs.min(chunks.len()).max(1);
        let mut next_idx = 0usize;
        let mut in_flight = 0usize;
        let mut first_err: Option<ExecError> = None;

        while next_idx < window {
            if let Err(err) = check_dma_cancel(cancel) {
                first_err = Some(err);
                break;
            }
            let (file, foff, doff, len) = &chunks[next_idx];
            let buf = self.take_buf(*len);
            let job = IoReadJob {
                file: Arc::clone(file),
                file_offset: *foff,
                dst_offset: *doff,
                len: *len,
                buf,
                reply: reply_tx.clone(),
            };
            if tx.send(job).is_err() {
                first_err = Some(ExecError::Backend {
                    context: "dma_bounce_spans".to_owned(),
                    detail: "persistent DMA I/O worker channel closed".to_owned(),
                });
                break;
            }
            in_flight += 1;
            next_idx += 1;
        }

        while in_flight > 0 {
            let reply = match reply_rx.recv() {
                Ok(r) => r,
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(ExecError::Backend {
                            context: "dma_bounce_spans".to_owned(),
                            detail: "persistent DMA I/O worker disconnected".to_owned(),
                        });
                    }
                    break;
                }
            };
            in_flight -= 1;
            let IoReadReply {
                dst_offset,
                len,
                mut buf,
                result,
            } = reply;
            match result {
                Ok(()) => {
                    if first_err.is_none() {
                        dst[dst_offset..dst_offset + len].copy_from_slice(&buf[..len]);
                        self.reads_total.fetch_add(1, Ordering::Relaxed);
                        self.bytes_total.fetch_add(len as u64, Ordering::Relaxed);
                    }
                }
                Err(io_err) => {
                    if first_err.is_none() {
                        first_err = Some(ExecError::Backend {
                            context: "dma_bounce_spans".to_owned(),
                            detail: format!("parallel bounce read ({len} B): {io_err}"),
                        });
                    }
                }
            }

            if first_err.is_none() && next_idx < chunks.len() {
                if let Err(err) = check_dma_cancel(cancel) {
                    first_err = Some(err);
                    self.return_buf(buf);
                    continue;
                }
                let (file, foff, doff, next_len) = &chunks[next_idx];
                if buf.len() < *next_len {
                    buf.resize(*next_len, 0);
                }
                self.buffer_reuses_total.fetch_add(1, Ordering::Relaxed);
                let job = IoReadJob {
                    file: Arc::clone(file),
                    file_offset: *foff,
                    dst_offset: *doff,
                    len: *next_len,
                    buf,
                    reply: reply_tx.clone(),
                };
                if tx.send(job).is_err() {
                    first_err = Some(ExecError::Backend {
                        context: "dma_bounce_spans".to_owned(),
                        detail: "persistent DMA I/O worker channel closed".to_owned(),
                    });
                } else {
                    in_flight += 1;
                    next_idx += 1;
                }
            } else {
                self.return_buf(buf);
            }
        }
        drop(reply_tx);
        first_err.map_or(Ok(()), Err)
    }
}

/// Process-wide VFIO-safe [`DmaBouncePool`] (`<= 32 MiB` bounded pageable bounce RAM,
/// 4 persistent I/O workers).
pub fn global_dma_bounce_pool() -> Arc<DmaBouncePool> {
    static GLOBAL_BOUNCE: OnceLock<Arc<DmaBouncePool>> = OnceLock::new();
    Arc::clone(GLOBAL_BOUNCE.get_or_init(|| Arc::new(DmaBouncePool::new())))
}

#[cfg(any(feature = "cuda", test))]
trait DmaRingBackend {
    type Dst: ?Sized;
    type Stream: Copy;
    type Slot: AsMut<[u8]>;
    type Transfer;
    fn alloc_slot(
        &self,
        bytes: usize,
        budget: &Arc<varena::PinnedHostBudget>,
    ) -> Result<Option<Self::Slot>, ExecError>;
    fn launch(
        &self,
        dst: &Self::Dst,
        off: usize,
        slot: Self::Slot,
        len: usize,
        stream: Self::Stream,
    ) -> Result<Self::Transfer, ExecError>;
    fn wait_on(&self, xfer: &Self::Transfer, stream: Self::Stream) -> Result<(), ExecError>;
    fn wait_reclaim(&self, xfer: Self::Transfer) -> Result<Self::Slot, ExecError>;
    fn try_registered(
        &mut self,
        dst: &Self::Dst,
        off: usize,
        data: &[u8],
        stream: Self::Stream,
        budget: &Arc<varena::PinnedHostBudget>,
    ) -> Result<bool, ExecError>;
    fn pageable_fallback(
        &self,
        dst: &Self::Dst,
        off: usize,
        data: &[u8],
        stream: Self::Stream,
    ) -> Result<(), ExecError>;
}

#[cfg(any(feature = "cuda", test))]
enum SlotState<B: DmaRingBackend> {
    Idle(B::Slot),
    InFlight {
        xfer: B::Transfer,
        cap: usize,
        launch_seq: u64,
    },
}

#[cfg(any(feature = "cuda", test))]
struct DmaRingCore<B: DmaRingBackend> {
    backend: B,
    budget: Arc<varena::PinnedHostBudget>,
    bounce_pool: Arc<DmaBouncePool>,
    config: PinnedDmaConfig,
    slots: Vec<Option<SlotState<B>>>,
    next_slot: usize,
    active_ring_bytes: usize,
    next_launch_seq: u64,
    telemetry: DmaUploadTelemetry,
}

#[cfg(any(feature = "cuda", test))]
impl<B: DmaRingBackend> DmaRingCore<B> {
    fn new(backend: B, budget: Arc<varena::PinnedHostBudget>, config: PinnedDmaConfig) -> Self {
        Self::with_bounce_pool(backend, budget, global_dma_bounce_pool(), config)
    }

    fn with_bounce_pool(
        backend: B,
        budget: Arc<varena::PinnedHostBudget>,
        bounce_pool: Arc<DmaBouncePool>,
        config: PinnedDmaConfig,
    ) -> Self {
        Self {
            backend,
            budget,
            bounce_pool,
            config,
            slots: Vec::with_capacity(PINNED_DMA_RING_SLOTS),
            next_slot: 0,
            active_ring_bytes: 0,
            next_launch_seq: 0,
            telemetry: DmaUploadTelemetry::default(),
        }
    }

    fn ensure_slots(&mut self) -> Result<bool, ExecError> {
        if !self.slots.is_empty() {
            return Ok(true);
        }
        let mut target = (self.budget.remaining_bytes() / PINNED_DMA_RING_SLOTS)
            .min(self.config.effective_slot_bytes());
        if target >= HOST_PAGE_ALIGN_BYTES {
            target &= !(HOST_PAGE_ALIGN_BYTES - 1);
        }
        if target == 0 {
            return Ok(false);
        }
        let mut sizes = vec![target];
        for step in [16 * 1024 * 1024, 4 * 1024 * 1024] {
            if step < target {
                sizes.push(step);
            }
        }
        let max_total = self.config.effective_max_total_bytes();
        for (i, &sz) in sizes.iter().enumerate() {
            if sz == 0 || sz.saturating_mul(PINNED_DMA_RING_SLOTS) > max_total {
                continue;
            }
            let Some(mut s0) = self.backend.alloc_slot(sz, &self.budget)? else {
                continue;
            };
            let len0 = s0.as_mut().len();
            if let Some(mut s1) = self.backend.alloc_slot(sz, &self.budget)? {
                let total = len0.saturating_add(s1.as_mut().len());
                self.slots
                    .extend([Some(SlotState::Idle(s0)), Some(SlotState::Idle(s1))]);
                self.active_ring_bytes = total;
                self.telemetry.pinned_stage_peak_bytes =
                    self.telemetry.pinned_stage_peak_bytes.max(total as u64);
                return Ok(true);
            }
            if i + 1 < sizes.len() {
                drop(s0);
                continue;
            }
            self.slots.push(Some(SlotState::Idle(s0)));
            self.active_ring_bytes = len0;
            self.telemetry.pinned_stage_peak_bytes =
                self.telemetry.pinned_stage_peak_bytes.max(len0 as u64);
            return Ok(true);
        }
        Ok(false)
    }

    fn remove_broken_slot(&mut self, idx: usize, cap: usize) {
        self.active_ring_bytes = self.active_ring_bytes.saturating_sub(cap);
        if idx < self.slots.len() {
            self.slots.remove(idx);
        }
        self.next_slot = self.next_slot.checked_rem(self.slots.len()).unwrap_or(0);
    }

    fn reclaim_slot(&mut self, idx: usize) -> Result<B::Slot, ExecError> {
        match self.slots.get_mut(idx).and_then(Option::take) {
            Some(SlotState::Idle(slot)) => Ok(slot),
            Some(SlotState::InFlight { xfer, cap, .. }) => match self.backend.wait_reclaim(xfer) {
                Ok(slot) => Ok(slot),
                Err(err) => {
                    self.remove_broken_slot(idx, cap);
                    Err(err)
                }
            },
            None => Err(ExecError::Backend {
                context: "dma_stage".to_owned(),
                detail: format!("slot {idx} missing"),
            }),
        }
    }

    fn upload_registered_readonly(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        data: &[u8],
        stream: B::Stream,
        cancel: Option<&AtomicBool>,
    ) -> Result<usize, ExecError> {
        if !self.config.enable_zero_copy_register
            || data.len() < HOST_PAGE_ALIGN_BYTES
            || !(data.as_ptr() as usize).is_multiple_of(HOST_PAGE_ALIGN_BYTES)
        {
            return Ok(0);
        }
        let win = self
            .config
            .effective_slot_bytes()
            .max(HOST_PAGE_ALIGN_BYTES)
            & !(HOST_PAGE_ALIGN_BYTES - 1);
        let mut off = 0usize;
        while off < data.len() {
            check_dma_cancel(cancel)?;
            let n = (data.len() - off).min(win);
            if n < HOST_PAGE_ALIGN_BYTES
                || !self.backend.try_registered(
                    dst,
                    dst_off + off,
                    &data[off..off + n],
                    stream,
                    &self.budget,
                )?
            {
                break;
            }
            self.telemetry.pinned_dma_zero_copy_bytes_total = self
                .telemetry
                .pinned_dma_zero_copy_bytes_total
                .saturating_add(n as u64);
            self.telemetry.pinned_dma_bytes_total = self
                .telemetry
                .pinned_dma_bytes_total
                .saturating_add(n as u64);
            off += n;
        }
        Ok(off)
    }

    fn outcome(
        &self,
        kind: Option<DmaUploadKind>,
        bytes: usize,
        zc: usize,
        ring: usize,
        fb: usize,
    ) -> DmaUploadOutcome {
        DmaUploadOutcome {
            kind,
            bytes: bytes as u64,
            zero_copy_bytes: zc as u64,
            pinned_ring_bytes: ring as u64,
            fallback_bytes: fb as u64,
            stage_peak_bytes: self.telemetry.pinned_stage_peak_bytes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_slot(
        &mut self,
        idx: usize,
        num: usize,
        cap: usize,
        dst: &B::Dst,
        dst_off: usize,
        slot: B::Slot,
        n: usize,
        stream: B::Stream,
    ) -> Result<(), ExecError> {
        match self.backend.launch(dst, dst_off, slot, n, stream) {
            Ok(xfer) => {
                self.next_launch_seq = self.next_launch_seq.wrapping_add(1);
                self.slots[idx] = Some(SlotState::InFlight {
                    xfer,
                    cap,
                    launch_seq: self.next_launch_seq,
                });
                self.next_slot = (idx + 1) % num;
                self.telemetry.pinned_dma_bytes_total = self
                    .telemetry
                    .pinned_dma_bytes_total
                    .saturating_add(n as u64);
                Ok(())
            }
            Err(err) => {
                // Remove ONLY the failed slot. Any earlier successful in-flight slots
                // remain tracked in `self.slots` with their monotonic `launch_seq`, so
                // `fence_compute` and `drain` still order and reclaim them (`cr-444` P0-3).
                self.remove_broken_slot(idx, cap);
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_file_slice_inner(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        file: &File,
        arc_file: Option<&Arc<File>>,
        file_off: u64,
        len: usize,
        stream: B::Stream,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        if len == 0 {
            return Ok(self.outcome(None, 0, 0, 0, 0));
        }
        check_dma_cancel(cancel)?;
        if self.ensure_slots()? {
            let mut off = 0usize;
            while off < len {
                check_dma_cancel(cancel)?;
                if self.slots.is_empty() {
                    break;
                }
                let (num, idx) = (self.slots.len(), self.next_slot % self.slots.len());
                let mut slot = self.reclaim_slot(idx)?;
                if let Err(err) = check_dma_cancel(cancel) {
                    self.slots[idx] = Some(SlotState::Idle(slot));
                    return Err(err);
                }
                let (cap, n) = (slot.as_mut().len(), (len - off).min(slot.as_mut().len()));
                // VFIO-safe bounce staging: NEVER direct `pread()` into `cuMemHostAlloc` pages!
                let read_res = match arc_file {
                    Some(af) => self.bounce_pool.read_arc_file_exact_via_bounce(
                        af,
                        file_off + off as u64,
                        &mut slot.as_mut()[..n],
                        cancel,
                    ),
                    None => self.bounce_pool.read_file_exact_via_bounce(
                        file,
                        file_off + off as u64,
                        &mut slot.as_mut()[..n],
                        cancel,
                    ),
                };
                if let Err(err) = read_res {
                    self.slots[idx] = Some(SlotState::Idle(slot));
                    return Err(err);
                }
                self.launch_slot(idx, num, cap, dst, dst_off + off, slot, n, stream)?;
                off += n;
            }
            if off == len {
                return Ok(self.outcome(Some(DmaUploadKind::PinnedRing), len, 0, len, 0));
            }
        }
        // Pageable fallback: stream via reusable <= 4 MiB bounce buffer without temporary full-tensor `Vec`.
        let mut guard = self.bounce_pool.checkout(len);
        let chunk_cap = self.bounce_pool.chunk_bytes().min(guard.as_mut_slice().len());
        let mut off = 0usize;
        while off < len {
            check_dma_cancel(cancel)?;
            let take = (len - off).min(chunk_cap);
            let slice = &mut guard.as_mut_slice()[..take];
            cozytensors::direct::read_file_exact_at(file, slice, file_off + off as u64).map_err(
                |e| ExecError::Backend {
                    context: "dma_ring_fallback_read".to_owned(),
                    detail: format!("read {take} B at offset {}: {e}", file_off + off as u64),
                },
            )?;
            self.bounce_pool.reads_total.fetch_add(1, Ordering::Relaxed);
            self.bounce_pool
                .bytes_total
                .fetch_add(take as u64, Ordering::Relaxed);
            self.backend
                .pageable_fallback(dst, dst_off + off, slice, stream)?;
            off += take;
        }
        self.telemetry.pinned_dma_fallback_bytes_total = self
            .telemetry
            .pinned_dma_fallback_bytes_total
            .saturating_add(len as u64);
        Ok(self.outcome(Some(DmaUploadKind::PageableFallback), len, 0, 0, len))
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_file_slice(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        file: &File,
        file_off: u64,
        len: usize,
        stream: B::Stream,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        self.upload_file_slice_inner(dst, dst_off, file, None, file_off, len, stream, cancel)
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_arc_file_slice(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        file: &Arc<File>,
        file_off: u64,
        len: usize,
        stream: B::Stream,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        self.upload_file_slice_inner(
            dst,
            dst_off,
            file.as_ref(),
            Some(file),
            file_off,
            len,
            stream,
            cancel,
        )
    }

    /// Zero-allocation zero-fill upload (zeroes inline inside a pinned ring slot or streams
    /// static `ZERO_PAD_BUF` in fallback).
    fn upload_zeros(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        len: usize,
        stream: B::Stream,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        if len == 0 {
            return Ok(self.outcome(None, 0, 0, 0, 0));
        }
        check_dma_cancel(cancel)?;
        if self.ensure_slots()? {
            let mut off = 0usize;
            while off < len {
                check_dma_cancel(cancel)?;
                if self.slots.is_empty() {
                    break;
                }
                let (num, idx) = (self.slots.len(), self.next_slot % self.slots.len());
                let mut slot = self.reclaim_slot(idx)?;
                if let Err(err) = check_dma_cancel(cancel) {
                    self.slots[idx] = Some(SlotState::Idle(slot));
                    return Err(err);
                }
                let (cap, n) = (slot.as_mut().len(), (len - off).min(slot.as_mut().len()));
                slot.as_mut()[..n].fill(0);
                self.launch_slot(idx, num, cap, dst, dst_off + off, slot, n, stream)?;
                off += n;
            }
            if off == len {
                return Ok(self.outcome(Some(DmaUploadKind::PinnedRing), len, 0, len, 0));
            }
        }
        let mut off = 0usize;
        while off < len {
            check_dma_cancel(cancel)?;
            let take = (len - off).min(ZERO_PAD_BUF.len());
            self.backend
                .pageable_fallback(dst, dst_off + off, &ZERO_PAD_BUF[..take], stream)?;
            off += take;
        }
        self.telemetry.pinned_dma_fallback_bytes_total = self
            .telemetry
            .pinned_dma_fallback_bytes_total
            .saturating_add(len as u64);
        Ok(self.outcome(Some(DmaUploadKind::PageableFallback), len, 0, 0, len))
    }

    /// Coalesced multi-span upload packing contiguous `FileSlice` + `Bytes` + `ZeroPad` spans
    /// into each pinned ring slot before launching ONE async H2D DMA per filled slot (eliminating
    /// `ZeroPad` heap allocations and per-span ring-slot stalls).
    fn upload_spans(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        spans: &[DmaStageSpan<'_>],
        stream: B::Stream,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        let total_len: usize = spans.iter().map(DmaStageSpan::len).sum();
        if total_len == 0 {
            return Ok(self.outcome(None, 0, 0, 0, 0));
        }
        check_dma_cancel(cancel)?;
        if self.ensure_slots()? && !self.slots.is_empty() {
            let mut span_idx = 0usize;
            let mut span_off = 0usize;
            let mut written_total = 0usize;
            while written_total < total_len {
                check_dma_cancel(cancel)?;
                if self.slots.is_empty() {
                    break;
                }
                let (num, idx) = (self.slots.len(), self.next_slot % self.slots.len());
                let mut slot = self.reclaim_slot(idx)?;
                if let Err(err) = check_dma_cancel(cancel) {
                    self.slots[idx] = Some(SlotState::Idle(slot));
                    return Err(err);
                }
                let cap = slot.as_mut().len();
                let mut slot_pos = 0usize;
                let mut file_reads: Vec<CoalescedFileRead> = Vec::new();
                while slot_pos < cap && span_idx < spans.len() {
                    let sp = spans[span_idx];
                    let sp_len = sp.len();
                    if span_off >= sp_len {
                        span_idx += 1;
                        span_off = 0;
                        continue;
                    }
                    let take = (sp_len - span_off).min(cap - slot_pos);
                    match sp {
                        DmaStageSpan::FileSlice { file, offset, .. } => {
                            let foff = offset + span_off as u64;
                            let can_merge = file_reads.last().is_some_and(|prev| {
                                Arc::ptr_eq(&prev.file, file)
                                    && prev.file_offset.checked_add(prev.len as u64) == Some(foff)
                                    && prev.dst_offset.checked_add(prev.len) == Some(slot_pos)
                            });
                            if can_merge {
                                let prev = file_reads.last_mut().expect("last exists");
                                prev.len += take;
                            } else {
                                file_reads.push(CoalescedFileRead {
                                    file: Arc::clone(file),
                                    file_offset: foff,
                                    dst_offset: slot_pos,
                                    len: take,
                                });
                            }
                        }
                        DmaStageSpan::Bytes(bytes) => {
                            slot.as_mut()[slot_pos..slot_pos + take]
                                .copy_from_slice(&bytes[span_off..span_off + take]);
                        }
                        DmaStageSpan::ZeroPad(_) => {
                            slot.as_mut()[slot_pos..slot_pos + take].fill(0);
                        }
                    }
                    slot_pos += take;
                    span_off += take;
                    if span_off == sp_len {
                        span_idx += 1;
                        span_off = 0;
                    }
                }
                if !file_reads.is_empty() {
                    // Sort by `(file_id, file_offset)` for sequential NVMe bounce reads.
                    file_reads.sort_by_key(|r| (Arc::as_ptr(&r.file) as usize, r.file_offset));
                    if let Err(err) = self.bounce_pool.read_coalesced_spans_via_bounce(
                        &file_reads,
                        &mut slot.as_mut()[..slot_pos],
                        cancel,
                    ) {
                        self.slots[idx] = Some(SlotState::Idle(slot));
                        return Err(err);
                    }
                }
                self.launch_slot(
                    idx,
                    num,
                    cap,
                    dst,
                    dst_off + written_total,
                    slot,
                    slot_pos,
                    stream,
                )?;
                written_total += slot_pos;
            }
            if written_total == total_len {
                return Ok(self.outcome(
                    Some(DmaUploadKind::PinnedRing),
                    total_len,
                    0,
                    total_len,
                    0,
                ));
            }
        }

        // Pageable fallback: zero-alloc ZeroPad + reusable bounce buffer for FileSlices.
        let mut cur_dst = dst_off;
        for &sp in spans {
            match sp {
                DmaStageSpan::FileSlice {
                    file,
                    offset,
                    length,
                } => {
                    if length > 0 {
                        let _ = self.upload_arc_file_slice(
                            dst, cur_dst, file, offset, length, stream, cancel,
                        )?;
                        cur_dst += length;
                    }
                }
                DmaStageSpan::Bytes(bytes) => {
                    if !bytes.is_empty() {
                        check_dma_cancel(cancel)?;
                        self.backend.pageable_fallback(dst, cur_dst, bytes, stream)?;
                        self.telemetry.pinned_dma_fallback_bytes_total = self
                            .telemetry
                            .pinned_dma_fallback_bytes_total
                            .saturating_add(bytes.len() as u64);
                        cur_dst += bytes.len();
                    }
                }
                DmaStageSpan::ZeroPad(n) => {
                    if n > 0 {
                        let _ = self.upload_zeros(dst, cur_dst, n, stream, cancel)?;
                        cur_dst += n;
                    }
                }
            }
        }
        Ok(self.outcome(
            Some(DmaUploadKind::PageableFallback),
            total_len,
            0,
            0,
            total_len,
        ))
    }

    fn upload_bytes(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        data: &[u8],
        stream: B::Stream,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        if data.is_empty() {
            return Ok(self.outcome(None, 0, 0, 0, 0));
        }
        check_dma_cancel(cancel)?;
        let zc = self.upload_registered_readonly(dst, dst_off, data, stream, cancel)?;
        let (tail, tail_dst) = (&data[zc..], dst_off + zc);
        if tail.is_empty() {
            return Ok(self.outcome(Some(DmaUploadKind::ZeroCopyRegistered), zc, zc, 0, 0));
        }
        if self.ensure_slots()? {
            let mut off = 0usize;
            while off < tail.len() {
                check_dma_cancel(cancel)?;
                if self.slots.is_empty() {
                    break;
                }
                let (num, idx) = (self.slots.len(), self.next_slot % self.slots.len());
                let mut slot = self.reclaim_slot(idx)?;
                if let Err(err) = check_dma_cancel(cancel) {
                    self.slots[idx] = Some(SlotState::Idle(slot));
                    return Err(err);
                }
                let (cap, n) = (
                    slot.as_mut().len(),
                    (tail.len() - off).min(slot.as_mut().len()),
                );
                slot.as_mut()[..n].copy_from_slice(&tail[off..off + n]);
                self.launch_slot(idx, num, cap, dst, tail_dst + off, slot, n, stream)?;
                off += n;
            }
            if off == tail.len() {
                return Ok(self.outcome(
                    Some(DmaUploadKind::PinnedRing),
                    data.len(),
                    zc,
                    tail.len(),
                    0,
                ));
            }
        }
        check_dma_cancel(cancel)?;
        self.backend
            .pageable_fallback(dst, tail_dst, tail, stream)?;
        self.telemetry.pinned_dma_fallback_bytes_total = self
            .telemetry
            .pinned_dma_fallback_bytes_total
            .saturating_add(tail.len() as u64);
        Ok(self.outcome(
            Some(DmaUploadKind::PageableFallback),
            data.len(),
            zc,
            0,
            tail.len(),
        ))
    }

    /// Order `compute_stream` behind EVERY currently in-flight transfer (in launch order),
    /// independent of slot indices so a failed later launch never drops an earlier fence
    /// (`cr-444` P0-3).
    fn fence_compute(&self, compute_stream: B::Stream) -> Result<(), ExecError> {
        let mut pending: Vec<(u64, &B::Transfer)> = self
            .slots
            .iter()
            .filter_map(|slot| match slot {
                Some(SlotState::InFlight {
                    xfer, launch_seq, ..
                }) => Some((*launch_seq, xfer)),
                _ => None,
            })
            .collect();
        pending.sort_by_key(|(seq, _)| *seq);
        for (_, xfer) in pending {
            self.backend.wait_on(xfer, compute_stream)?;
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<(), ExecError> {
        let mut first_err = None;
        let mut idx = 0usize;
        while idx < self.slots.len() {
            if matches!(self.slots[idx], Some(SlotState::InFlight { .. })) {
                match self.reclaim_slot(idx) {
                    Ok(slot) => {
                        self.slots[idx] = Some(SlotState::Idle(slot));
                        idx += 1;
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        // `reclaim_slot` removed the broken slot at `idx`, so do not increment.
                    }
                }
            } else {
                idx += 1;
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    #[cfg(test)]
    #[inline]
    fn telemetry(&self) -> DmaUploadTelemetry {
        self.telemetry
    }

    #[cfg(test)]
    #[inline]
    fn active_ring_bytes(&self) -> usize {
        self.active_ring_bytes
    }
}

#[cfg(any(feature = "cuda", test))]
impl<B: DmaRingBackend> Drop for DmaRingCore<B> {
    fn drop(&mut self) {
        let _ = self.drain();
        self.slots.clear();
        self.active_ring_bytes = 0;
    }
}

#[cfg(feature = "cuda")]
fn map_dma_err(ctx: &str, bytes: u64, err: crate::Error) -> ExecError {
    match err {
        crate::Error::Cancelled => ExecError::Cancelled,
        crate::Error::OutOfMemory(m) => ExecError::OutOfMemory {
            location: format!("{ctx}: {m}"),
            requested_bytes: bytes,
            available_bytes: 0,
        },
        other => ExecError::Backend {
            context: ctx.to_owned(),
            detail: other.to_string(),
        },
    }
}

#[cfg(feature = "cuda")]
struct CudaPinnedSlot {
    buf: PinnedHostBuf,
    event: SyncEvent,
}

#[cfg(feature = "cuda")]
impl AsMut<[u8]> for CudaPinnedSlot {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        self.buf.as_mut_slice()
    }
}

#[cfg(feature = "cuda")]
struct CudaDmaOps {
    driver: Arc<CudaDriver>,
    context: ContextHandle,
    reg_event: Option<SyncEvent>,
}

#[cfg(feature = "cuda")]
impl DmaRingBackend for CudaDmaOps {
    type Dst = DeviceBuf;
    type Stream = StreamHandle;
    type Slot = CudaPinnedSlot;
    type Transfer = PinnedH2DTransfer;
    fn alloc_slot(
        &self,
        bytes: usize,
        budget: &Arc<varena::PinnedHostBudget>,
    ) -> Result<Option<CudaPinnedSlot>, ExecError> {
        let _ctx = self
            .driver
            .push_context(self.context)
            .map_err(|e| map_dma_err("dma_slot_ctx", bytes as u64, e))?;
        let Some(buf) =
            PinnedHostBuf::try_alloc_zeroed_budgeted(Arc::clone(&self.driver), bytes, budget)
                .map_err(|e| map_dma_err("dma_slot_alloc", bytes as u64, e))?
        else {
            return Ok(None);
        };
        let event = SyncEvent::new(Arc::clone(&self.driver), self.context)
            .map_err(|e| map_dma_err("dma_event", 0, e))?;
        Ok(Some(CudaPinnedSlot { buf, event }))
    }
    fn launch(
        &self,
        dst: &DeviceBuf,
        off: usize,
        slot: CudaPinnedSlot,
        len: usize,
        stream: StreamHandle,
    ) -> Result<PinnedH2DTransfer, ExecError> {
        dst.upload_pinned_async(off, slot.buf, len, stream, slot.event)
            .map_err(|e| map_dma_err("dma_h2d", len as u64, e))
    }
    fn wait_on(&self, xfer: &PinnedH2DTransfer, stream: StreamHandle) -> Result<(), ExecError> {
        xfer.wait_on(stream)
            .map_err(|e| map_dma_err("dma_fence", 0, e))
    }
    fn wait_reclaim(&self, xfer: PinnedH2DTransfer) -> Result<CudaPinnedSlot, ExecError> {
        let (buf, event) = xfer
            .wait_reclaim()
            .map_err(|e| map_dma_err("dma_reclaim", 0, e))?;
        Ok(CudaPinnedSlot { buf, event })
    }
    fn try_registered(
        &mut self,
        dst: &DeviceBuf,
        off: usize,
        data: &[u8],
        stream: StreamHandle,
        budget: &Arc<varena::PinnedHostBudget>,
    ) -> Result<bool, ExecError> {
        if self.reg_event.is_none() {
            self.reg_event = Some(
                SyncEvent::new(Arc::clone(&self.driver), self.context)
                    .map_err(|e| map_dma_err("dma_reg_event", 0, e))?,
            );
        }
        dst.try_upload_registered_readonly(
            off,
            data,
            stream,
            self.reg_event.as_ref().expect("set"),
            budget,
        )
        .map_err(|e| map_dma_err("dma_reg_ro", data.len() as u64, e))
    }
    fn pageable_fallback(
        &self,
        dst: &DeviceBuf,
        off: usize,
        data: &[u8],
        stream: StreamHandle,
    ) -> Result<(), ExecError> {
        dst.upload_at_sync(off, data, stream)
            .map_err(|e| map_dma_err("dma_fallback", data.len() as u64, e))
    }
}

#[cfg(feature = "cuda")]
struct InFlightSlabTransfer {
    _slab: Arc<crate::exec::host_slab_pool::HostWeightSlab>,
    event: SyncEvent,
}

/// Bounded 2-slot page-locked host DMA staging ring (`<= 128 MiB`, `#5375`) with VFIO-safe
/// pageable bounce staging, persistent [`crate::exec::HostWeightSlab`] async H2D, opt-in
/// `cuMemHostRegister_v2(READ_ONLY | PORTABLE)` fast path, and pageable fallback.
pub struct PinnedDmaRing {
    #[cfg(feature = "cuda")]
    in_flight_slabs: VecDeque<InFlightSlabTransfer>,
    #[cfg(feature = "cuda")]
    free_slab_events: Vec<SyncEvent>,
    #[cfg(feature = "cuda")]
    core: DmaRingCore<CudaDmaOps>,
    #[cfg(feature = "cuda")]
    copy_stream: StreamHandle,
    #[cfg(not(feature = "cuda"))]
    config: PinnedDmaConfig,
    #[cfg(not(feature = "cuda"))]
    telemetry: DmaUploadTelemetry,
}

impl Drop for PinnedDmaRing {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        {
            let _ = self.drain();
            self.free_slab_events.clear();
        }
    }
}

impl PinnedDmaRing {
    #[cfg(feature = "cuda")]
    pub fn new(
        driver: Arc<CudaDriver>,
        context: ContextHandle,
        copy_stream: StreamHandle,
        config: PinnedDmaConfig,
    ) -> Self {
        Self::with_budget(
            driver,
            context,
            copy_stream,
            Arc::clone(varena::global_pinned_host_budget()),
            config,
        )
    }

    #[cfg(feature = "cuda")]
    pub fn with_budget(
        driver: Arc<CudaDriver>,
        context: ContextHandle,
        copy_stream: StreamHandle,
        budget: Arc<varena::PinnedHostBudget>,
        config: PinnedDmaConfig,
    ) -> Self {
        Self {
            in_flight_slabs: VecDeque::with_capacity(MAX_IN_FLIGHT_PINNED_SLABS),
            free_slab_events: Vec::with_capacity(MAX_IN_FLIGHT_PINNED_SLABS),
            core: DmaRingCore::new(
                CudaDmaOps {
                    driver,
                    context,
                    reg_event: None,
                },
                budget,
                config,
            ),
            copy_stream,
        }
    }

    #[cfg(not(feature = "cuda"))]
    pub fn new_host_stub(config: PinnedDmaConfig) -> Self {
        Self {
            config,
            telemetry: DmaUploadTelemetry::default(),
        }
    }

    #[inline]
    pub fn config(&self) -> PinnedDmaConfig {
        #[cfg(feature = "cuda")]
        {
            self.core.config
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.config
        }
    }

    #[inline]
    pub fn telemetry(&self) -> DmaUploadTelemetry {
        #[cfg(feature = "cuda")]
        {
            self.core.telemetry
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.telemetry
        }
    }

    #[inline]
    pub fn active_pinned_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            self.core.active_ring_bytes
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    #[inline]
    pub fn peak_pinned_bytes(&self) -> u64 {
        self.telemetry().pinned_stage_peak_bytes
    }

    #[cfg(feature = "cuda")]
    pub fn upload_bytes(
        &mut self,
        dst: &DeviceBuf,
        dst_offset: usize,
        data: &[u8],
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        self.core
            .upload_bytes(dst, dst_offset, data, self.copy_stream, cancel)
    }

    /// VFIO-safe direct-from-file upload: stages chunks through the reusable 4 MiB pageable bounce
    /// pool before copying into the pinned CUDA DMA ring (eliminating the ~200x cloud VFIO
    /// `pread`-into-pinned-RAM cliff and per-tensor `std::thread::scope` spawning).
    #[cfg(feature = "cuda")]
    pub fn upload_file_slice(
        &mut self,
        dst: &DeviceBuf,
        dst_offset: usize,
        file: &File,
        file_offset: u64,
        len: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        self.core.upload_file_slice(
            dst,
            dst_offset,
            file,
            file_offset,
            len,
            self.copy_stream,
            cancel,
        )
    }

    /// Zero-dup variant of [`Self::upload_file_slice`] for callers holding `Arc<File>`.
    #[cfg(feature = "cuda")]
    pub fn upload_arc_file_slice(
        &mut self,
        dst: &DeviceBuf,
        dst_offset: usize,
        file: &Arc<File>,
        file_offset: u64,
        len: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        self.core.upload_arc_file_slice(
            dst,
            dst_offset,
            file,
            file_offset,
            len,
            self.copy_stream,
            cancel,
        )
    }

    /// Zero-allocation zero-pad upload into `dst[dst_offset..dst_offset + len]`.
    #[cfg(feature = "cuda")]
    pub fn upload_zeros(
        &mut self,
        dst: &DeviceBuf,
        dst_offset: usize,
        len: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        self.core
            .upload_zeros(dst, dst_offset, len, self.copy_stream, cancel)
    }

    /// Coalesced multi-span upload packing `FileSlice` + `Bytes` + `ZeroPad` into pinned ring
    /// slots with zero `ZeroPad` heap allocations and VFIO-safe bounce reads.
    #[cfg(feature = "cuda")]
    pub fn upload_spans(
        &mut self,
        dst: &DeviceBuf,
        dst_offset: usize,
        spans: &[DmaStageSpan<'_>],
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        self.core
            .upload_spans(dst, dst_offset, spans, self.copy_stream, cancel)
    }

    /// Zero-copy async H2D DMA directly from a persistent page-locked
    /// [`crate::exec::HostWeightSlab`] onto `self.copy_stream` (~20–25 GB/s PCIe H2D, 0 disk
    /// syscalls, 0 CPU copies), keeping the `Arc<HostWeightSlab>` pinned alive until its recorded
    /// `SyncEvent` completes.
    #[cfg(feature = "cuda")]
    pub(crate) fn upload_pinned_slab_async(
        &mut self,
        dst: &DeviceBuf,
        dst_offset: usize,
        slab: Arc<crate::exec::host_slab_pool::HostWeightSlab>,
        src_offset: usize,
        len: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        if len == 0 {
            return Ok(self.core.outcome(None, 0, 0, 0, 0));
        }
        check_dma_cancel(cancel)?;
        let end = src_offset
            .checked_add(len)
            .ok_or_else(|| ExecError::Backend {
                context: "dma_pinned_slab".to_owned(),
                detail: "slab src_offset + len overflow".to_owned(),
            })?;
        if end > slab.byte_len() {
            return Err(ExecError::ByteLengthMismatch {
                context: "dma_pinned_slab".to_owned(),
                expected: end,
                actual: slab.byte_len(),
            });
        }
        if !slab.is_cuda_pinned() {
            return self.upload_bytes(dst, dst_offset, &slab.as_slice()[src_offset..end], cancel);
        }

        // Bound in-flight slab keepalives so completed transfers release Arc borrows promptly.
        while self.in_flight_slabs.len() >= MAX_IN_FLIGHT_PINNED_SLABS {
            if let Some(old) = self.in_flight_slabs.pop_front() {
                let res = old.event.synchronize();
                self.free_slab_events.push(old.event);
                drop(old._slab);
                res.map_err(|e| map_dma_err("dma_slab_reclaim", 0, e))?;
            }
        }
        let event = match self.free_slab_events.pop() {
            Some(ev) => ev,
            None => SyncEvent::new(
                Arc::clone(&self.core.backend.driver),
                self.core.backend.context,
            )
            .map_err(|e| map_dma_err("dma_slab_event", 0, e))?,
        };
        {
            let _ctx = self
                .core
                .backend
                .driver
                .push_context(self.core.backend.context)
                .map_err(|e| map_dma_err("dma_slab_ctx", len as u64, e))?;
            let pinned = slab
                .cuda_pinned_buf()
                .expect("is_cuda_pinned checked above");
            dst.upload_at_from_pinned_async(dst_offset, pinned, src_offset, len, self.copy_stream)
                .map_err(|e| map_dma_err("dma_slab_h2d", len as u64, e))?;
            if let Err(err) = event.record(self.copy_stream) {
                // Synchronize stream BEFORE dropping `slab` so DMA never reads freed host RAM.
                let _ = self
                    .core
                    .backend
                    .driver
                    .synchronize_stream(self.copy_stream);
                self.free_slab_events.push(event);
                return Err(map_dma_err("dma_slab_event_record", 0, err));
            }
        }
        self.in_flight_slabs
            .push_back(InFlightSlabTransfer { _slab: slab, event });
        self.core.telemetry.pinned_dma_bytes_total = self
            .core
            .telemetry
            .pinned_dma_bytes_total
            .saturating_add(len as u64);
        Ok(self
            .core
            .outcome(Some(DmaUploadKind::PersistentSlab), len, 0, len, 0))
    }

    #[cfg(feature = "cuda")]
    pub fn upload_registered_readonly(
        &mut self,
        dst: &DeviceBuf,
        dst_offset: usize,
        data: &[u8],
        cancel: Option<&AtomicBool>,
    ) -> Result<usize, ExecError> {
        self.core
            .upload_registered_readonly(dst, dst_offset, data, self.copy_stream, cancel)
    }

    #[cfg(feature = "cuda")]
    pub fn fence_compute(&self, compute_stream: StreamHandle) -> Result<(), ExecError> {
        self.core.fence_compute(compute_stream)?;
        for xfer in &self.in_flight_slabs {
            xfer.event
                .wait_on(compute_stream)
                .map_err(|e| map_dma_err("dma_slab_fence", 0, e))?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn drain(&mut self) -> Result<(), ExecError> {
        let mut first_err = self.core.drain().err();
        while let Some(xfer) = self.in_flight_slabs.pop_front() {
            if let Err(err) = xfer.event.synchronize() {
                let _ = self
                    .core
                    .backend
                    .driver
                    .synchronize_stream(self.copy_stream);
                if first_err.is_none() {
                    first_err = Some(map_dma_err("dma_slab_drain", 0, err));
                }
            }
            self.free_slab_events.push(xfer.event);
            drop(xfer._slab);
        }
        first_err.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::io::Write;

    use super::*;

    /// Test-only conformance proof summary verifying `DmaRingCore` fence retention across injected
    /// launch failures, wrap-around failures, and mid-upload cancellation (`cr-444` P0-3).
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct DmaFenceRetentionProof {
        second_slot_failure_fenced_slot0: bool,
        wrapped_slot_failure_fenced_slot1: bool,
        cancel_after_chunk0_fenced_slot0: bool,
        recovered_after_slot_removal: bool,
        stage_peak_bytes: u64,
        final_budget_used_bytes: usize,
    }

    fn verify_dma_ring_fence_retention_on_second_slot_failure()
    -> Result<DmaFenceRetentionProof, String> {
        #[derive(Debug, PartialEq, Eq)]
        enum Event {
            Launch(usize),
            Reclaim(usize),
            Fence(usize),
        }

        struct ProbeSlot {
            id: usize,
            data: Vec<u8>,
            _res: varena::PinnedHostReservation,
        }
        impl AsMut<[u8]> for ProbeSlot {
            fn as_mut(&mut self) -> &mut [u8] {
                &mut self.data
            }
        }

        struct ProbeXfer {
            slot: Option<ProbeSlot>,
            dst: Arc<RefCell<Vec<u8>>>,
            off: usize,
            len: usize,
            log: Arc<RefCell<Vec<Event>>>,
            done: bool,
        }
        impl ProbeXfer {
            fn finish(&mut self) {
                if !self.done
                    && let Some(s) = &self.slot
                {
                    self.dst.borrow_mut()[self.off..self.off + self.len]
                        .copy_from_slice(&s.data[..self.len]);
                    self.log.borrow_mut().push(Event::Reclaim(s.id));
                    self.done = true;
                }
            }
        }
        impl Drop for ProbeXfer {
            fn drop(&mut self) {
                self.finish();
                self.slot = None;
            }
        }

        struct ProbeBackend {
            next: RefCell<usize>,
            log: Arc<RefCell<Vec<Event>>>,
            fail_launch_on: Option<(usize, usize)>,
            cancel_after_first: Option<Arc<AtomicBool>>,
        }
        impl DmaRingBackend for ProbeBackend {
            type Dst = Arc<RefCell<Vec<u8>>>;
            type Stream = u8;
            type Slot = ProbeSlot;
            type Transfer = ProbeXfer;

            fn alloc_slot(
                &self,
                bytes: usize,
                budget: &Arc<varena::PinnedHostBudget>,
            ) -> Result<Option<ProbeSlot>, ExecError> {
                let Some(res) = budget.try_reserve(bytes) else {
                    return Ok(None);
                };
                let mut n = self.next.borrow_mut();
                let id = *n;
                *n += 1;
                Ok(Some(ProbeSlot {
                    id,
                    data: vec![0u8; bytes],
                    _res: res,
                }))
            }

            fn launch(
                &self,
                dst: &Self::Dst,
                off: usize,
                slot: ProbeSlot,
                len: usize,
                _: u8,
            ) -> Result<ProbeXfer, ExecError> {
                if self.fail_launch_on == Some((slot.id, off)) {
                    return Err(ExecError::Backend {
                        context: "dma_fence_probe".into(),
                        detail: format!("injected slot {} launch failure at offset {off}", slot.id),
                    });
                }
                self.log.borrow_mut().push(Event::Launch(slot.id));
                if let Some(flag) = &self.cancel_after_first {
                    flag.store(true, Ordering::Release);
                }
                Ok(ProbeXfer {
                    slot: Some(slot),
                    dst: Arc::clone(dst),
                    off,
                    len,
                    log: Arc::clone(&self.log),
                    done: false,
                })
            }

            fn wait_on(&self, x: &ProbeXfer, _: u8) -> Result<(), ExecError> {
                if let Some(s) = &x.slot {
                    self.log.borrow_mut().push(Event::Fence(s.id));
                }
                Ok(())
            }

            fn wait_reclaim(&self, mut x: ProbeXfer) -> Result<ProbeSlot, ExecError> {
                x.finish();
                x.slot.take().ok_or_else(|| ExecError::Backend {
                    context: "dma_fence_probe".into(),
                    detail: "missing slot in wait_reclaim".into(),
                })
            }

            fn try_registered(
                &mut self,
                _dst: &Self::Dst,
                _off: usize,
                _data: &[u8],
                _stream: u8,
                _budget: &Arc<varena::PinnedHostBudget>,
            ) -> Result<bool, ExecError> {
                Ok(false)
            }

            fn pageable_fallback(
                &self,
                dst: &Self::Dst,
                off: usize,
                data: &[u8],
                _: u8,
            ) -> Result<(), ExecError> {
                dst.borrow_mut()[off..off + data.len()].copy_from_slice(data);
                Ok(())
            }
        }

        let cfg = PinnedDmaConfig {
            slot_bytes: 4096,
            max_total_bytes: 8192,
            enable_zero_copy_register: false,
        };
        let budget = varena::PinnedHostBudget::with_limit(64 * 1024);

        let (second_slot_fenced, recovered, stage_peak) = {
            let log = Arc::new(RefCell::new(Vec::new()));
            let mut ring = DmaRingCore::new(
                ProbeBackend {
                    next: RefCell::new(0),
                    log: Arc::clone(&log),
                    fail_launch_on: Some((1, 8)),
                    cancel_after_first: None,
                },
                Arc::clone(&budget),
                cfg,
            );
            let dst = Arc::new(RefCell::new(vec![0u8; 16]));
            ring.upload_bytes(&dst, 0, &[1, 2, 3, 4], 1, None)
                .map_err(|e| format!("slot 0 upload failed: {e}"))?;
            if ring.upload_bytes(&dst, 8, &[5, 6, 7, 8], 1, None).is_ok() {
                return Err("injected slot 1 launch failure unexpectedly succeeded".into());
            }
            ring.fence_compute(2)
                .map_err(|e| format!("fence_compute after slot 1 failure: {e}"))?;
            let fenced_s0 = log.borrow().contains(&Event::Fence(0));
            if !fenced_s0 {
                return Err(format!(
                    "slot 0 was NOT fenced after slot 1 launch failure: {:?}",
                    log.borrow()
                ));
            }
            if ring.active_ring_bytes() > cfg.effective_max_total_bytes() {
                return Err(format!(
                    "active_ring_bytes {} > cap {}",
                    ring.active_ring_bytes(),
                    cfg.effective_max_total_bytes()
                ));
            }
            ring.upload_bytes(&dst, 8, &[5, 6, 7, 8], 1, None)
                .map_err(|e| format!("recovery upload failed: {e}"))?;
            ring.fence_compute(2)
                .map_err(|e| format!("recovery fence failed: {e}"))?;
            ring.drain()
                .map_err(|e| format!("recovery drain failed: {e}"))?;
            if !log.borrow().contains(&Event::Launch(0))
                || !log.borrow().contains(&Event::Reclaim(0))
            {
                return Err(format!(
                    "slot 0 launch/reclaim missing from DMA log: {:?}",
                    log.borrow()
                ));
            }
            let ok_bytes =
                &dst.borrow()[0..4] == &[1, 2, 3, 4] && &dst.borrow()[8..12] == &[5, 6, 7, 8];
            if !ok_bytes {
                return Err("DMA recovery bytes corrupted".into());
            }
            (
                fenced_s0,
                ok_bytes,
                ring.telemetry().pinned_stage_peak_bytes,
            )
        };

        let wrapped_fenced = {
            let log = Arc::new(RefCell::new(Vec::new()));
            let mut ring = DmaRingCore::new(
                ProbeBackend {
                    next: RefCell::new(0),
                    log: Arc::clone(&log),
                    fail_launch_on: Some((0, 8)),
                    cancel_after_first: None,
                },
                Arc::clone(&budget),
                cfg,
            );
            let dst = Arc::new(RefCell::new(vec![0u8; 16]));
            ring.upload_bytes(&dst, 0, &[1, 2, 3, 4], 1, None)
                .map_err(|e| format!("wrap slot 0 failed: {e}"))?;
            ring.upload_bytes(&dst, 4, &[5, 6, 7, 8], 1, None)
                .map_err(|e| format!("wrap slot 1 failed: {e}"))?;
            if ring
                .upload_bytes(&dst, 8, &[9, 10, 11, 12], 1, None)
                .is_ok()
            {
                return Err("injected wrapped slot 0 launch failure unexpectedly succeeded".into());
            }
            ring.fence_compute(2)
                .map_err(|e| format!("wrap fence_compute failed: {e}"))?;
            let fenced_s1 = log.borrow().contains(&Event::Fence(1));
            if !fenced_s1 {
                return Err(format!(
                    "slot 1 was NOT fenced after wrapped slot 0 failure: {:?}",
                    log.borrow()
                ));
            }
            ring.drain()
                .map_err(|e| format!("wrap drain failed: {e}"))?;
            if &dst.borrow()[0..8] != &[1, 2, 3, 4, 5, 6, 7, 8] {
                return Err("wrap drain lost committed bytes".into());
            }
            fenced_s1
        };

        let cancel_fenced = {
            let log = Arc::new(RefCell::new(Vec::new()));
            let cancel = Arc::new(AtomicBool::new(false));
            let mut ring = DmaRingCore::new(
                ProbeBackend {
                    next: RefCell::new(0),
                    log: Arc::clone(&log),
                    fail_launch_on: None,
                    cancel_after_first: Some(Arc::clone(&cancel)),
                },
                Arc::clone(&budget),
                cfg,
            );
            let dst = Arc::new(RefCell::new(vec![0u8; 8192]));
            let payload = vec![42u8; 8192];
            match ring.upload_bytes(&dst, 0, &payload, 1, Some(&cancel)) {
                Err(ExecError::Cancelled) => {}
                other => {
                    return Err(format!(
                        "expected ExecError::Cancelled after chunk 0, got {other:?}"
                    ));
                }
            }
            ring.fence_compute(2)
                .map_err(|e| format!("cancel fence_compute failed: {e}"))?;
            let fenced_s0 = log.borrow().contains(&Event::Fence(0));
            if !fenced_s0 {
                return Err(format!(
                    "slot 0 was NOT fenced after mid-upload cancellation: {:?}",
                    log.borrow()
                ));
            }
            ring.drain()
                .map_err(|e| format!("cancel drain failed: {e}"))?;
            fenced_s0
        };

        let final_budget_used = budget.used_bytes();
        if final_budget_used != 0 {
            return Err(format!(
                "PinnedHostBudget leaked {final_budget_used} B after ring drop"
            ));
        }

        Ok(DmaFenceRetentionProof {
            second_slot_failure_fenced_slot0: second_slot_fenced,
            wrapped_slot_failure_fenced_slot1: wrapped_fenced,
            cancel_after_chunk0_fenced_slot0: cancel_fenced,
            recovered_after_slot_removal: recovered,
            stage_peak_bytes: stage_peak,
            final_budget_used_bytes: final_budget_used,
        })
    }

    #[test]
    fn control_dma_ring_fences_prior_upload_after_second_launch_failure() {
        let proof = verify_dma_ring_fence_retention_on_second_slot_failure()
            .expect("P0-3 DMA ring fence retention proof must pass");
        assert!(proof.second_slot_failure_fenced_slot0);
        assert!(proof.wrapped_slot_failure_fenced_slot1);
        assert!(proof.cancel_after_chunk0_fenced_slot0);
        assert!(proof.recovered_after_slot_removal);
        assert!(proof.stage_peak_bytes <= 8192);
        assert_eq!(proof.final_budget_used_bytes, 0);
    }

    #[derive(Debug, PartialEq, Eq)]
    enum OpLog {
        Launch(usize, usize, usize),
        Reclaim(usize),
        Fence(usize),
        ZeroCopy(usize),
        Fallback(usize),
    }

    struct MockSlot {
        id: usize,
        data: Vec<u8>,
        _res: varena::PinnedHostReservation,
    }
    impl AsMut<[u8]> for MockSlot {
        fn as_mut(&mut self) -> &mut [u8] {
            &mut self.data
        }
    }

    struct MockXfer {
        slot: Option<MockSlot>,
        dst: Arc<RefCell<Vec<u8>>>,
        off: usize,
        len: usize,
        log: Arc<RefCell<Vec<OpLog>>>,
        done: bool,
    }
    impl MockXfer {
        fn finish(&mut self) {
            if !self.done
                && let Some(s) = &self.slot
            {
                self.dst.borrow_mut()[self.off..self.off + self.len]
                    .copy_from_slice(&s.data[..self.len]);
                self.log.borrow_mut().push(OpLog::Reclaim(s.id));
                self.done = true;
            }
        }
    }
    impl Drop for MockXfer {
        fn drop(&mut self) {
            self.finish();
            self.slot = None;
        }
    }

    struct MockOps {
        next: RefCell<usize>,
        log: Arc<RefCell<Vec<OpLog>>>,
        fail_launch_on: Option<(usize, usize)>,
        cancel_after_first_launch: Option<Arc<AtomicBool>>,
    }
    impl MockOps {
        fn new(log: Arc<RefCell<Vec<OpLog>>>) -> Self {
            Self {
                next: RefCell::new(0),
                log,
                fail_launch_on: None,
                cancel_after_first_launch: None,
            }
        }
    }

    impl DmaRingBackend for MockOps {
        type Dst = Arc<RefCell<Vec<u8>>>;
        type Stream = u8;
        type Slot = MockSlot;
        type Transfer = MockXfer;
        fn alloc_slot(
            &self,
            bytes: usize,
            budget: &Arc<varena::PinnedHostBudget>,
        ) -> Result<Option<MockSlot>, ExecError> {
            let Some(res) = budget.try_reserve(bytes) else {
                return Ok(None);
            };
            let mut n = self.next.borrow_mut();
            let id = *n;
            *n += 1;
            Ok(Some(MockSlot {
                id,
                data: vec![0u8; bytes],
                _res: res,
            }))
        }
        fn launch(
            &self,
            dst: &Self::Dst,
            off: usize,
            slot: MockSlot,
            len: usize,
            _: u8,
        ) -> Result<MockXfer, ExecError> {
            if self.fail_launch_on == Some((slot.id, off)) {
                return Err(ExecError::Backend {
                    context: "mock".into(),
                    detail: "injected launch failure".into(),
                });
            }
            self.log.borrow_mut().push(OpLog::Launch(slot.id, off, len));
            if let Some(flag) = &self.cancel_after_first_launch {
                flag.store(true, Ordering::Release);
            }
            Ok(MockXfer {
                slot: Some(slot),
                dst: Arc::clone(dst),
                off,
                len,
                log: Arc::clone(&self.log),
                done: false,
            })
        }
        fn wait_on(&self, x: &MockXfer, _: u8) -> Result<(), ExecError> {
            if let Some(s) = &x.slot {
                self.log.borrow_mut().push(OpLog::Fence(s.id));
            }
            Ok(())
        }
        fn wait_reclaim(&self, mut x: MockXfer) -> Result<MockSlot, ExecError> {
            x.finish();
            Ok(x.slot.take().unwrap())
        }
        fn try_registered(
            &mut self,
            dst: &Self::Dst,
            off: usize,
            data: &[u8],
            _: u8,
            budget: &Arc<varena::PinnedHostBudget>,
        ) -> Result<bool, ExecError> {
            let Some(_r) = budget.try_reserve(
                (data.len() + HOST_PAGE_ALIGN_BYTES - 1) & !(HOST_PAGE_ALIGN_BYTES - 1),
            ) else {
                return Ok(false);
            };
            dst.borrow_mut()[off..off + data.len()].copy_from_slice(data);
            self.log.borrow_mut().push(OpLog::ZeroCopy(data.len()));
            Ok(true)
        }
        fn pageable_fallback(
            &self,
            dst: &Self::Dst,
            off: usize,
            data: &[u8],
            _: u8,
        ) -> Result<(), ExecError> {
            dst.borrow_mut()[off..off + data.len()].copy_from_slice(data);
            self.log.borrow_mut().push(OpLog::Fallback(data.len()));
            Ok(())
        }
    }

    #[test]
    fn pinned_dma_ring_fences_slots_bounds_128mib_cap_and_falls_back_on_budget_decline() {
        assert!(!PinnedDmaConfig::default().enable_zero_copy_register);
        let over = PinnedDmaConfig {
            slot_bytes: 256 << 20,
            max_total_bytes: 512 << 20,
            enable_zero_copy_register: true,
        };
        assert_eq!(
            (
                over.effective_max_total_bytes(),
                over.effective_slot_bytes()
            ),
            (MAX_PINNED_DMA_STAGE_BYTES, DEFAULT_PINNED_DMA_SLOT_BYTES)
        );
        let budget = varena::PinnedHostBudget::with_limit(64 * 1024);
        let log = Arc::new(RefCell::new(Vec::new()));
        let cfg = PinnedDmaConfig {
            slot_bytes: 4096,
            max_total_bytes: 8192,
            enable_zero_copy_register: true,
        };
        let mut ring = DmaRingCore::new(MockOps::new(Arc::clone(&log)), Arc::clone(&budget), cfg);
        let raw: Vec<u8> = (0..20 * 1024 + HOST_PAGE_ALIGN_BYTES)
            .map(|i| (i % 251) as u8)
            .collect();
        let align = (HOST_PAGE_ALIGN_BYTES - (raw.as_ptr() as usize % HOST_PAGE_ALIGN_BYTES))
            % HOST_PAGE_ALIGN_BYTES;
        let (unaligned, dst) = (
            &raw[align + 1..align + 1 + 20 * 1024],
            Arc::new(RefCell::new(vec![0u8; 20 * 1024])),
        );
        let out = ring.upload_bytes(&dst, 0, unaligned, 1, None).unwrap();
        assert_eq!(
            (
                out.kind,
                out.pinned_ring_bytes,
                ring.telemetry.pinned_stage_peak_bytes
            ),
            (Some(DmaUploadKind::PinnedRing), 20 * 1024, 8192)
        );
        ring.fence_compute(2).unwrap();
        ring.drain().unwrap();
        assert_eq!(*dst.borrow(), unaligned);
        let ops = log.borrow();
        assert_eq!(
            ops[0..4],
            [
                OpLog::Launch(0, 0, 4096),
                OpLog::Launch(1, 4096, 4096),
                OpLog::Reclaim(0),
                OpLog::Launch(0, 8192, 4096)
            ]
        );
        assert!(ops.contains(&OpLog::Fence(0)));
        drop(ops);
        let (aligned, dst_zc) = (
            &raw[align..align + 8192],
            Arc::new(RefCell::new(vec![0u8; 8192])),
        );
        let out_zc = ring.upload_bytes(&dst_zc, 0, aligned, 1, None).unwrap();
        assert_eq!(
            (out_zc.kind, out_zc.zero_copy_bytes),
            (Some(DmaUploadKind::ZeroCopyRegistered), 8192)
        );
        assert_eq!(*dst_zc.borrow(), aligned);
        drop(ring);
        assert_eq!(budget.used_bytes(), 0);
        let mut fb = DmaRingCore::new(
            MockOps::new(Arc::new(RefCell::new(Vec::new()))),
            varena::PinnedHostBudget::with_limit(0),
            cfg,
        );
        let dst_fb = Arc::new(RefCell::new(vec![0u8; 8192]));
        let out_fb = fb.upload_bytes(&dst_fb, 0, aligned, 1, None).unwrap();
        assert_eq!(
            (
                out_fb.kind,
                out_fb.fallback_bytes,
                fb.telemetry.pinned_stage_peak_bytes
            ),
            (Some(DmaUploadKind::PageableFallback), 8192, 0)
        );
        assert_eq!(*dst_fb.borrow(), aligned);
    }

    #[test]
    fn fence_preserves_prior_in_flight_uploads_across_launch_error_wrap_cancel_and_reuse() {
        let cfg = PinnedDmaConfig {
            slot_bytes: 4096,
            max_total_bytes: 8192,
            enable_zero_copy_register: false,
        };

        // 1. Exact cr-444 P0-3 repro: slot 0 succeeds, slot 1 fails -> fence_compute MUST fence 0!
        for fail in [false, true] {
            let log = Arc::new(RefCell::new(Vec::new()));
            let mut ops = MockOps::new(Arc::clone(&log));
            if fail {
                ops.fail_launch_on = Some((1, 8));
            }
            let mut ring =
                DmaRingCore::new(ops, varena::PinnedHostBudget::with_limit(64 * 1024), cfg);
            let dst = Arc::new(RefCell::new(vec![0u8; 16]));
            ring.upload_bytes(&dst, 0, &[1, 2, 3, 4], 1, None).unwrap();
            if fail {
                assert!(ring.upload_bytes(&dst, 8, &[5, 6, 7, 8], 1, None).is_err());
            }
            ring.fence_compute(2).unwrap();
            assert!(
                log.borrow()
                    .iter()
                    .any(|op| matches!(op, OpLog::Fence(0) | OpLog::Reclaim(0))),
                "first transfer must be fenced before compute (fail={fail}): {:?}",
                log.borrow()
            );
            // Subsequent reuse after error still works cleanly using the surviving slot!
            ring.upload_bytes(&dst, 8, &[5, 6, 7, 8], 1, None).unwrap();
            ring.fence_compute(2).unwrap();
            ring.drain().unwrap();
            assert_eq!(&dst.borrow()[0..4], &[1, 2, 3, 4]);
            assert_eq!(&dst.borrow()[8..12], &[5, 6, 7, 8]);
        }

        // 2. Reversed slot order / wrap: slot 0 succeeds, slot 1 succeeds, wrapped slot 0 fails
        //    -> slots.remove(0) shifts slot 1 to index 0, and fence_compute MUST STILL fence 1!
        {
            let log = Arc::new(RefCell::new(Vec::new()));
            let mut ops = MockOps::new(Arc::clone(&log));
            ops.fail_launch_on = Some((0, 8));
            let mut ring =
                DmaRingCore::new(ops, varena::PinnedHostBudget::with_limit(64 * 1024), cfg);
            let dst = Arc::new(RefCell::new(vec![0u8; 16]));
            ring.upload_bytes(&dst, 0, &[1, 2, 3, 4], 1, None).unwrap();
            ring.upload_bytes(&dst, 4, &[5, 6, 7, 8], 1, None).unwrap();
            assert!(
                ring.upload_bytes(&dst, 8, &[9, 10, 11, 12], 1, None)
                    .is_err()
            );
            ring.fence_compute(2).unwrap();
            assert!(
                log.borrow().contains(&OpLog::Fence(1)),
                "slot 1 must remain fenced after wrapped slot 0 fails: {:?}",
                log.borrow()
            );
            ring.drain().unwrap();
            assert_eq!(&dst.borrow()[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        }

        // 3. Cancellation after first chunk still fences the already-launched slot 0.
        {
            let log = Arc::new(RefCell::new(Vec::new()));
            let cancel = Arc::new(AtomicBool::new(false));
            let mut ops = MockOps::new(Arc::clone(&log));
            ops.cancel_after_first_launch = Some(Arc::clone(&cancel));
            let mut ring =
                DmaRingCore::new(ops, varena::PinnedHostBudget::with_limit(64 * 1024), cfg);
            let dst = Arc::new(RefCell::new(vec![0u8; 8192]));
            let payload = vec![42u8; 8192];
            let err = ring
                .upload_bytes(&dst, 0, &payload, 1, Some(&cancel))
                .unwrap_err();
            assert!(matches!(err, ExecError::Cancelled));
            ring.fence_compute(2).unwrap();
            assert!(log.borrow().contains(&OpLog::Fence(0)));
            ring.drain().unwrap();
            assert_eq!(&dst.borrow()[..4096], &[42u8; 4096]);
        }
    }

    #[test]
    fn bounce_pool_stages_parallel_and_sync_reads_with_buffer_reuse() {
        let payload: Vec<u8> = (0..(48 * 1024)).map(|i| ((i * 37) % 251) as u8).collect();
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        tmp.write_all(&payload).expect("write");
        tmp.flush().expect("flush");
        let file = Arc::new(tmp.reopen().expect("reopen"));

        // 4 KiB bounce chunks with 3 persistent workers and max 3 pooled buffers -> triggers
        // sliding-window parallel dispatch + buffer reuse across 12 chunks.
        let pool = Arc::new(DmaBouncePool::with_limits(3, 3, 4096));
        let mut out_parallel = vec![0u8; payload.len()];
        pool.read_arc_file_exact_via_bounce(&file, 0, &mut out_parallel, None)
            .expect("parallel bounce read");
        assert_eq!(out_parallel, payload);

        let t1 = pool.telemetry();
        assert_eq!(t1.bytes_total, payload.len() as u64);
        assert_eq!(t1.reads_total, 12);
        assert_eq!(t1.parallel_batches_total, 1);
        assert!(t1.buffer_allocs_total <= 3);
        assert!(t1.buffer_reuses_total >= 9);
        assert!(pool.pooled_buffer_count() <= 3);

        // Second read reuses already-pooled buffers with zero new allocations.
        let mut out_second = vec![0u8; 8192];
        pool.read_file_exact_via_bounce(file.as_ref(), 4096, &mut out_second, None)
            .expect("second bounce read");
        assert_eq!(out_second, payload[4096..12288]);
        assert_eq!(pool.telemetry().buffer_allocs_total, t1.buffer_allocs_total);
    }

    #[test]
    fn dma_ring_upload_file_slice_and_spans_use_bounce_pool_and_zero_pad_inline() {
        let payload: Vec<u8> = (0..(16 * 1024)).map(|i| ((i * 13 + 7) % 253) as u8).collect();
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        tmp.write_all(&payload).expect("write");
        tmp.flush().expect("flush");
        let file = Arc::new(tmp.reopen().expect("reopen"));

        let bounce = Arc::new(DmaBouncePool::with_limits(2, 4, 4096));
        let cfg = PinnedDmaConfig {
            slot_bytes: 8192,
            max_total_bytes: 16384,
            enable_zero_copy_register: false,
        };
        let budget = varena::PinnedHostBudget::with_limit(64 * 1024);
        let log = Arc::new(RefCell::new(Vec::new()));
        let mut ring = DmaRingCore::with_bounce_pool(
            MockOps::new(Arc::clone(&log)),
            Arc::clone(&budget),
            Arc::clone(&bounce),
            cfg,
        );

        // 1. upload_file_slice routes through bounce pool and copies exact bytes.
        let dst = Arc::new(RefCell::new(vec![0xAAu8; payload.len()]));
        let out = ring
            .upload_file_slice(&dst, 0, file.as_ref(), 0, payload.len(), 1, None)
            .expect("upload_file_slice");
        assert_eq!(out.kind, Some(DmaUploadKind::PinnedRing));
        ring.drain().unwrap();
        assert_eq!(*dst.borrow(), payload);
        assert_eq!(bounce.telemetry().bytes_total, payload.len() as u64);

        // 2. upload_spans packs [FileSlice(4000), ZeroPad(128), Bytes(64), FileSlice(2000)] into
        //    ONE single 8 KiB ring slot launch with inline zeroing (zero ZeroPad heap allocs).
        log.borrow_mut().clear();
        let inline_scale = [0x5Au8; 64];
        let total = 4000 + 128 + 64 + 2000;
        let dst_spans = Arc::new(RefCell::new(vec![0xFFu8; total]));
        let spans = [
            DmaStageSpan::FileSlice {
                file: &file,
                offset: 512,
                length: 4000,
            },
            DmaStageSpan::ZeroPad(128),
            DmaStageSpan::Bytes(&inline_scale),
            DmaStageSpan::FileSlice {
                file: &file,
                offset: 8192,
                length: 2000,
            },
        ];
        let out_sp = ring
            .upload_spans(&dst_spans, 0, &spans, 1, None)
            .expect("upload_spans");
        assert_eq!(out_sp.kind, Some(DmaUploadKind::PinnedRing));
        assert_eq!(out_sp.bytes, total as u64);
        ring.drain().unwrap();
        let launch_count = log
            .borrow()
            .iter()
            .filter(|op| matches!(op, OpLog::Launch(..)))
            .count();
        assert_eq!(launch_count, 1, "all 4 spans coalesce into 1 ring slot launch");
        let got = dst_spans.borrow();
        assert_eq!(&got[0..4000], &payload[512..4512]);
        assert_eq!(&got[4000..4128], &[0u8; 128]);
        assert_eq!(&got[4128..4192], &inline_scale);
        assert_eq!(&got[4192..total], &payload[8192..10192]);

        // 3. Pageable fallback (0 pinned budget) also preserves exact bytes & ZeroPad zeroing.
        let mut fb = DmaRingCore::with_bounce_pool(
            MockOps::new(Arc::new(RefCell::new(Vec::new()))),
            varena::PinnedHostBudget::with_limit(0),
            Arc::clone(&bounce),
            cfg,
        );
        let dst_fb = Arc::new(RefCell::new(vec![0xEEu8; total]));
        let out_fb = fb
            .upload_spans(&dst_fb, 0, &spans, 1, None)
            .expect("fallback upload_spans");
        assert_eq!(out_fb.kind, Some(DmaUploadKind::PageableFallback));
        assert_eq!(*dst_fb.borrow(), *got);

        drop(ring);
        drop(fb);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn bounce_pool_cancellation_aborts_cleanly_without_leaking_buffers() {
        let payload = vec![0x3Cu8; 32 * 1024];
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        tmp.write_all(&payload).expect("write");
        tmp.flush().expect("flush");
        let file = Arc::new(tmp.reopen().expect("reopen"));

        let pool = DmaBouncePool::with_limits(2, 2, 4096);
        let cancel = AtomicBool::new(true);
        let mut dst = vec![0u8; payload.len()];
        let err = pool
            .read_arc_file_exact_via_bounce(&file, 0, &mut dst, Some(&cancel))
            .unwrap_err();
        assert!(matches!(err, ExecError::Cancelled));
        assert!(pool.pooled_buffer_count() <= 2);
    }
}
