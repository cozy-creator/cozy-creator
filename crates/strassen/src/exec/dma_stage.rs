//! Carries weights to the card through pinned host memory (`<= 128 MiB`, `#5375`, `cr-519`).
//!
//! The memory is split into pieces. A piece holds part of a large tensor or many small ones, however
//! far apart they lie on disk and on the card, and is one job for a reader. Reader threads fill the
//! pieces while the caller goes on (it makes the next tensor's memory on the card, say), and the
//! caller's thread starts the copies in the order they were queued. So reading, copying and the
//! caller's own work overlap. What a weight needs on the card once it's there ([`DmaRing::then`])
//! starts in that order too.
//!
//! Weights that every step copies in are read before they're asked for, as far as there are pieces
//! ([`DmaRing::follow`], [`super::read_ahead`]). If the RAM can't hold them all, there are more pieces
//! ([`reach`]), so that the disk goes on while the card computes.

#![forbid(unsafe_code)]

#[cfg(any(feature = "cuda", test))]
use std::collections::VecDeque;
#[cfg(any(feature = "cuda", test))]
use std::fs::File;
#[cfg(any(feature = "cuda", test))]
use std::ops::Range;
#[cfg(any(feature = "cuda", test))]
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, mpsc};

use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{
    ContextHandle, CudaDriver, DeviceBuf, PinnedH2DTransfer, PinnedHostBuf, StreamHandle, SyncEvent,
};
#[cfg(any(feature = "cuda", test))]
use crate::exec::{
    executor::ExecError,
    graph::WeightRef,
    read_ahead::{Ahead, AheadPiece, ReadsOf},
};
#[cfg(any(feature = "cuda", test))]
use crate::exec::cuda_backend::Nvfp4ScaleFile;
#[cfg(feature = "cuda")]
use crate::exec::executor::map_strassen_err;
#[cfg(feature = "cuda")]
use crate::{engine::CudaEngineInner, exec::tensor_store::HostBytes};

pub const DEFAULT_PINNED_DMA_SLOT_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_PINNED_DMA_STAGE_BYTES: usize = 128 * 1024 * 1024;

/// A cache line, so two readers' neighbouring parts don't share one.
#[cfg(any(feature = "cuda", test))]
const PART_ALIGN: usize = 64;
/// More threads than this don't read a file in RAM faster (`cr-519`, two machines).
#[cfg(any(feature = "cuda", test))]
pub(super) const READERS: usize = 8;

/// Size of one pinned piece, and of all of them (at most [`MAX_PINNED_DMA_STAGE_BYTES`], unless weights are read further ahead).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedDmaConfig {
    pub slot_bytes: usize,
    pub max_total_bytes: usize,
}

impl Default for PinnedDmaConfig {
    fn default() -> Self {
        Self {
            slot_bytes: DEFAULT_PINNED_DMA_SLOT_BYTES,
            max_total_bytes: MAX_PINNED_DMA_STAGE_BYTES,
        }
    }
}

/// What a ring has queued for the card since it was last asked.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg(any(feature = "cuda", test))]
pub(crate) struct DmaUploadOutcome {
    pub(crate) pinned_bytes: u64,
    /// Went through ordinary memory, because no pinned memory was to be had.
    pub(crate) pageable_bytes: u64,
    /// Pinned memory the ring holds.
    pub(crate) stage_bytes: u64,
}

/// Writes the bytes from an offset on.
#[cfg(any(feature = "cuda", test))]
pub(crate) type Maker = dyn Fn(usize, &mut [u8]) -> Result<(), ExecError> + Send + Sync;

/// Where queued bytes come from.
#[derive(Clone)]
#[cfg(any(feature = "cuda", test))]
pub(crate) enum UploadSource {
    File(Arc<File>, u64),
    Bytes(Arc<dyn AsRef<[u8]> + Send + Sync>, usize),
    /// Made by the reader, right in pinned memory: writes the bytes from the given offset on.
    Made(Arc<Maker>, usize),
    /// Scales that the reader puts in cuBLASLt's order.
    Scales(Arc<Nvfp4ScaleFile>, usize),
}

/// How many bytes weights are read ahead, of which every step copies in `from_files`. If the RAM that is `free` can hold them all, they come
/// from there, and reading further than a few pieces gains nothing. If not, an eighth of what weights have of the RAM, with the copies `kept`
/// there: that much the disk can read while the card computes.
#[cfg(any(feature = "cuda", test))]
pub(super) fn reach(from_files: u64, free: u64, kept: u64) -> usize {
    let bytes = if from_files <= free { 0 } else { (free.saturating_add(kept) / 8).min(from_files) };
    usize::try_from(bytes).unwrap_or(usize::MAX).max(MAX_PINNED_DMA_STAGE_BYTES)
}

#[cfg(any(feature = "cuda", test))]
impl UploadSource {
    pub(crate) fn bytes(bytes: Vec<u8>) -> Self {
        Self::Bytes(Arc::new(bytes), 0)
    }

    pub(super) fn skip(&self, n: usize) -> Self {
        match self {
            Self::File(file, at) => Self::File(Arc::clone(file), at + n as u64),
            Self::Bytes(bytes, at) => Self::Bytes(Arc::clone(bytes), at + n),
            Self::Made(make, at) => Self::Made(Arc::clone(make), at + n),
            Self::Scales(scales, at) => Self::Scales(Arc::clone(scales), at + n),
        }
    }

    /// Whether both begin with the same bytes, as far as that can be told without reading them.
    pub(super) fn is(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::File(a, at), Self::File(b, other)) => at == other && Arc::ptr_eq(a, b),
            (Self::Bytes(a, at), Self::Bytes(b, other)) => at == other && std::ptr::addr_eq(Arc::as_ptr(a), Arc::as_ptr(b)),
            (Self::Scales(a, at), Self::Scales(b, other)) => at == other && a.is(b),
            _ => false,
        }
    }

    /// Its first `len` bytes needn't stay in the page cache.
    fn leaves_ram(&self, len: usize) {
        if let Self::File(file, at) = self {
            platform::durable::wont_need(file, *at, len as u64);
        }
    }

    pub(super) fn read(&self, buf: &mut [u8]) -> Result<(), ExecError> {
        let err = |detail: String| ExecError::Backend {
            context: "dma_ring_read".to_owned(),
            detail,
        };
        match self {
            Self::File(file, at) => cozytensors::direct::read_file_exact_at(file, buf, *at)
                .map_err(|e| err(format!("read {} B at offset {at}: {e}", buf.len()))),
            Self::Bytes(bytes, at) => {
                let src = (**bytes).as_ref();
                let part = src.get(*at..*at + buf.len()).ok_or_else(|| {
                    err(format!("{} B at {at} exceed {} B", buf.len(), src.len()))
                })?;
                buf.copy_from_slice(part);
                Ok(())
            }
            Self::Made(make, at) => make(*at, buf),
            Self::Scales(scales, at) => scales.read(*at, buf),
        }
    }
}

/// One range of a piece and where on the card it goes.
#[cfg(any(feature = "cuda", test))]
pub(crate) struct CopyPart<D> {
    pub(crate) dst: D,
    pub(crate) dst_offset: usize,
    pub(crate) offset: usize,
    pub(crate) len: usize,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) trait DmaRingBackend {
    /// Shared ownership: a copy may start after the caller has let go of the buffer.
    type Dst: Clone;
    type Stream: Copy;
    type Slot: AsMut<[u8]> + Send + 'static;
    type Transfer;
    fn alloc_slot(
        &self,
        bytes: usize,
        budget: &Arc<varena::PinnedHostBudget>,
    ) -> Result<Option<Self::Slot>, ExecError>;
    fn launch(
        &self,
        slot: Self::Slot,
        parts: &[CopyPart<Self::Dst>],
        stream: Self::Stream,
    ) -> Result<Self::Transfer, ExecError>;
    fn is_done(&self, xfer: &Self::Transfer) -> bool;
    fn wait_on(&self, xfer: &Self::Transfer, stream: Self::Stream) -> Result<(), ExecError>;
    fn wait_reclaim(&self, xfer: Self::Transfer) -> Result<Self::Slot, ExecError>;
    fn copy_pageable(
        &self,
        dst: &Self::Dst,
        off: usize,
        data: &[u8],
        stream: Self::Stream,
    ) -> Result<(), ExecError>;
}

#[cfg(any(feature = "cuda", test))]
type Job = Box<dyn FnOnce() + Send>;

/// The process's reader threads, which start at first use and stay.
#[cfg(any(feature = "cuda", test))]
#[derive(Default)]
struct Readers {
    /// First what somebody waits for, then what is read ahead.
    jobs: Mutex<[VecDeque<Job>; 2]>,
    more: Condvar,
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wanted {
    Now,
    Ahead,
}

/// Runs `job` on one of the process's reader threads. What is wanted now goes before all that is read ahead.
#[cfg(any(feature = "cuda", test))]
fn on_reader(wanted: Wanted, job: Job) {
    static POOL: OnceLock<Option<Arc<Readers>>> = OnceLock::new();
    fn lock(readers: &Readers) -> std::sync::MutexGuard<'_, [VecDeque<Job>; 2]> {
        readers.jobs.lock().unwrap_or_else(PoisonError::into_inner)
    }
    let pool = POOL.get_or_init(|| {
        let pool = Arc::new(Readers::default());
        let started = (0..READERS)
            .filter(|i| {
                let pool = Arc::clone(&pool);
                let read = move || {
                    loop {
                        let mut jobs = lock(&pool);
                        let job = loop {
                            let next = jobs.iter_mut().find_map(VecDeque::pop_front);
                            match next {
                                Some(job) => break job,
                                None => jobs = pool.more.wait(jobs).unwrap_or_else(PoisonError::into_inner),
                            }
                        };
                        drop(jobs);
                        // The ring sees a panic as a piece that never came back.
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    }
                };
                std::thread::Builder::new()
                    .name(format!("weight-reader-{i}"))
                    .spawn(read)
                    .is_ok()
            })
            .count();
        (started > 0).then_some(pool)
    });
    match pool {
        Some(pool) => {
            lock(pool)[usize::from(wanted == Wanted::Ahead)].push_back(job);
            pool.more.notify_one();
        }
        None => job(),
    }
}

/// A piece on its way to a reader, or with one, which sends it back filled.
#[cfg(any(feature = "cuda", test))]
pub(super) struct Filling<S> {
    /// Until a reader begins with it.
    waits: Arc<Mutex<Option<S>>>,
    filled: mpsc::Receiver<(S, Result<(), ExecError>)>,
}

#[cfg(any(feature = "cuda", test))]
impl<S: AsMut<[u8]> + Send + 'static> Filling<S> {
    /// Without `stays`, what is read leaves the page cache again.
    fn begin(slot: S, reads: Vec<(UploadSource, Range<usize>)>, wanted: Wanted, stays: bool) -> Self {
        let waits = Arc::new(Mutex::new(Some(slot)));
        let (send, filled) = mpsc::sync_channel(1);
        let slot = Arc::clone(&waits);
        on_reader(wanted, Box::new(move || {
            let Some(mut slot) = slot.lock().unwrap_or_else(PoisonError::into_inner).take() else { return };
            let buf = slot.as_mut();
            let read = reads
                .into_iter()
                .try_for_each(|(src, range)| {
                    let len = range.len();
                    src.read(&mut buf[range])?;
                    if !stays {
                        src.leaves_ram(len);
                    }
                    Ok(())
                });
            let _ = send.send((slot, read));
        }));
        Self { waits, filled }
    }

    /// The piece, whatever is in it: at once if no reader has begun, else when it has ended. `None` if that panicked.
    fn take_back(self) -> Option<S> {
        let waits = self.waits.lock().unwrap_or_else(PoisonError::into_inner).take();
        waits.or_else(|| Some(self.filled.recv().ok()?.0))
    }
}

/// A piece being planned: nothing is read until it is handed to a reader.
#[cfg(any(feature = "cuda", test))]
struct Piece<B: DmaRingBackend> {
    slot: B::Slot,
    used: usize,
    reads: Vec<(UploadSource, Range<usize>)>,
    parts: Vec<CopyPart<B::Dst>>,
}

/// Puts work on the copy stream.
#[cfg(any(feature = "cuda", test))]
pub(crate) type After = Box<dyn FnOnce() -> Result<(), ExecError> + Send>;

/// A piece whose copy starts once it is filled.
#[cfg(any(feature = "cuda", test))]
struct Reading<B: DmaRingBackend> {
    filling: Filling<B::Slot>,
    parts: Vec<CopyPart<B::Dst>>,
    then: Vec<After>,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) struct DmaRing<B: DmaRingBackend> {
    backend: B,
    stream: B::Stream,
    budget: Arc<varena::PinnedHostBudget>,
    slot_bytes: usize,
    /// As many pieces as it has where nothing is read further ahead.
    usual_slots: usize,
    max_slots: usize,
    /// There was no RAM for another piece beside those there are. Asking for each anew takes time, so that waits for the next step or load.
    refused: bool,
    /// Pieces allocated, wherever they are now.
    slots: usize,
    idle: Vec<B::Slot>,
    open: Option<Piece<B>>,
    reading: VecDeque<Reading<B>>,
    copying: VecDeque<B::Transfer>,
    /// The weights that every step copies in. Its pieces go back to whoever needs one now.
    ahead: Option<Ahead<B>>,
    /// The weights that are being queued are of the block whose turn it is there.
    in_turn: bool,
    /// A piece's copy failed, and with it every weight in that piece.
    lost: bool,
    queued: DmaUploadOutcome,
}

#[cfg(any(feature = "cuda", test))]
impl<B: DmaRingBackend> DmaRing<B> {
    pub(super) fn with_backend(
        backend: B,
        stream: B::Stream,
        budget: Arc<varena::PinnedHostBudget>,
        config: PinnedDmaConfig,
    ) -> Self {
        let total = config.max_total_bytes.min(MAX_PINNED_DMA_STAGE_BYTES);
        let slot_bytes = (config.slot_bytes.min(total) & !(PART_ALIGN - 1)).max(PART_ALIGN);
        Self {
            backend,
            stream,
            budget,
            slot_bytes,
            usual_slots: total / slot_bytes,
            max_slots: total / slot_bytes,
            refused: false,
            slots: 0,
            idle: Vec::new(),
            open: None,
            reading: VecDeque::new(),
            copying: VecDeque::new(),
            ahead: None,
            in_turn: false,
            lost: false,
            queued: DmaUploadOutcome::default(),
        }
    }

    /// Runs `queue_all`, which queues weights, and returns once every copy it queued has started.
    /// If it fails, what hasn't started is dropped, so it can't land in a buffer used again.
    pub(crate) fn load<T>(
        &mut self,
        queue_all: impl FnOnce(&mut Self) -> Result<T, ExecError>,
    ) -> Result<T, ExecError> {
        self.refused &= self.in_turn;
        let res = queue_all(self).and_then(|out| self.start_queued().map(|()| out));
        if res.is_err() {
            self.abandon();
        }
        res
    }

    /// Like [`Self::load`], but if `queue_all` runs out of memory by itself, what it queued before is still
    /// copied, and its error comes back within `Ok`. After an `Err` nothing that was queued is whole for sure.
    pub(crate) fn load_until_full(
        &mut self,
        queue_all: impl FnOnce(&mut Self) -> Result<(), ExecError>,
    ) -> Result<Result<(), ExecError>, ExecError> {
        self.lost = false;
        self.load(|ring| match queue_all(ring) {
            Err(full @ ExecError::OutOfMemory { .. }) if !ring.lost => Ok(Err(full)),
            done => done.map(Ok),
        })
    }

    /// A step begins that copies in the weights of these blocks, in this order, as those behind it will: they're read ahead, up to the ring's
    /// size. `reads_of` says what that is for a block, and which blocks stay in RAM. If that's what the ring follows already, it goes on with it.
    pub(crate) fn follow<'a>(
        &mut self,
        round: impl Iterator<Item = &'a Vec<WeightRef>> + Clone,
        reads_of: impl FnOnce() -> (ReadsOf, Vec<bool>),
    ) -> Result<(), ExecError> {
        self.refused = false;
        if self.follows(round.clone()) {
            self.ahead.as_mut().into_iter().for_each(Ahead::comes_again);
        } else {
            self.forget();
            let (reads_of, stay) = reads_of();
            self.ahead = Some(Ahead::new(round.cloned().collect(), stay, reads_of));
        }
        self.read_on()
    }

    pub(crate) fn follows<'a>(&self, round: impl Iterator<Item = &'a Vec<WeightRef>>) -> bool {
        self.ahead.as_ref().is_some_and(|ahead| ahead.is_of(round))
    }

    /// [`Self::load`] for a block of the round that the ring follows.
    pub(crate) fn load_block<T>(
        &mut self,
        weights: &[WeightRef],
        queue_all: impl FnOnce(&mut Self) -> Result<T, ExecError>,
    ) -> Result<T, ExecError> {
        let passed_over = self.ahead.as_mut().map(|ahead| ahead.turn_to(weights));
        let (in_turn, passed_over) = passed_over.unwrap_or_default();
        self.free(passed_over);
        self.in_turn = in_turn;
        let res = self.load(queue_all);
        self.in_turn = false;
        let out = res?;
        if in_turn {
            let left = self.ahead.as_mut().map(Ahead::turn_is_over).unwrap_or_default();
            self.free(left);
        }
        self.read_on()?;
        Ok(out)
    }

    /// Has free pieces filled with what will be asked for next.
    fn read_on(&mut self) -> Result<(), ExecError> {
        while self.ahead.is_some() && let Some(slot) = self.free_slot()? {
            let ahead = self.ahead.as_mut().expect("checked above");
            let Some(fill) = ahead.next_fill(self.slot_bytes, PART_ALIGN) else {
                self.idle.push(slot);
                break;
            };
            ahead.is_filled_with(fill, |reads, stays| Filling::begin(slot, reads, Wanted::Ahead, stays));
        }
        Ok(())
    }

    fn free(&mut self, pieces: Vec<AheadPiece<B>>) {
        for piece in pieces {
            match piece.filling.take_back() {
                Some(slot) => self.idle.push(slot),
                None => self.slots -= 1,
            }
        }
    }

    fn forget(&mut self) {
        let pieces = self.ahead.take().map(|mut ahead| ahead.forget());
        self.free(pieces.unwrap_or_default());
    }

    /// Forgets the round it followed and has as many pieces from now on as `bytes` take, the usual ones at least. More than those are locked
    /// at once, as far as there is RAM.
    pub(crate) fn resize(&mut self, bytes: usize) -> Result<(), ExecError> {
        self.forget();
        self.drain()?;
        self.refused = false;
        self.max_slots = self.usual_slots.max(bytes / self.slot_bytes);
        if !self.budget.may_return(self.max_slots.saturating_sub(self.slots) * self.slot_bytes) {
            self.max_slots = self.usual_slots;
        }
        while self.slots > self.max_slots && self.idle.pop().is_some() {
            self.slots -= 1;
        }
        while self.max_slots > self.usual_slots && self.slots < self.max_slots {
            match self.backend.alloc_slot(self.slot_bytes, &self.budget)? {
                Some(slot) => self.idle.push(slot),
                None => break,
            }
            self.slots += 1;
        }
        Ok(())
    }

    /// Follows no round any more and keeps the usual pieces only. Returns how many bytes of RAM went.
    pub(crate) fn rest(&mut self) -> Result<usize, ExecError> {
        let before = self.bytes();
        self.resize(0)?;
        Ok(before - self.bytes())
    }

    /// If it's larger than usual, the RAM goes to somebody who can't do without. It grows again with the next round.
    pub(crate) fn makes_way(&mut self) -> Result<(), ExecError> {
        if self.slots > self.usual_slots { self.rest().map(drop) } else { Ok(()) }
    }

    /// Page-locked RAM that the ring has.
    pub(crate) fn bytes(&self) -> usize {
        self.slots * self.slot_bytes
    }

    /// Returns once every copy queued so far has started. What is then launched on the copy stream
    /// runs behind them. Only within [`Self::load`].
    pub(crate) fn start_queued(&mut self) -> Result<(), ExecError> {
        self.dispatch();
        while self.start_next(true)? {}
        Ok(())
    }

    /// Queues `len` bytes of `src` for `dst[dst_off..]`. Only within [`Self::load`].
    pub(crate) fn queue(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        src: &UploadSource,
        len: usize,
    ) -> Result<(), ExecError> {
        let mut done = 0;
        while done < len {
            super::cancel::check()?;
            if self.in_turn {
                let n = self.send_ahead(dst, dst_off + done, &src.skip(done), len - done)?;
                if n > 0 {
                    done += n;
                    self.queued.pinned_bytes += n as u64;
                    continue;
                }
            }
            if self.open.is_none() {
                self.open = self.take_slot()?.map(|slot| Piece {
                    slot,
                    used: 0,
                    reads: Vec::new(),
                    parts: Vec::new(),
                });
            }
            let Some(piece) = &mut self.open else {
                return self.queue_pageable(dst, dst_off + done, &src.skip(done), len - done);
            };
            let at = piece.used;
            let n = (len - done).min(self.slot_bytes - at);
            piece.reads.push((src.skip(done), at..at + n));
            piece.parts.push(CopyPart {
                dst: dst.clone(),
                dst_offset: dst_off + done,
                offset: at,
                len: n,
            });
            piece.used = (at + n).next_multiple_of(PART_ALIGN);
            if piece.used == self.slot_bytes {
                self.hand_on();
            }
            if self.in_turn && let Some(ahead) = &mut self.ahead {
                ahead.is_read(&src.skip(done), n);
            }
            done += n;
            self.queued.pinned_bytes += n as u64;
        }
        Ok(())
    }

    /// Sends what is read ahead of `src` to the card. Returns how many bytes that is.
    fn send_ahead(&mut self, dst: &B::Dst, dst_off: usize, src: &UploadSource, len: usize) -> Result<usize, ExecError> {
        let Some(ahead) = &mut self.ahead else { return Ok(0) };
        let n = ahead.send(dst, dst_off, src, len);
        if n > 0 && self.start_sent(false) {
            while self.start_next(false)? {}
            self.read_on()?;
        }
        Ok(n)
    }

    /// Whether the piece asked for now is ready to be copied: if all in it has been asked for, or with `partly` if anything has. Then the
    /// rest of it is read again.
    fn start_sent(&mut self, partly: bool) -> bool {
        let Some(piece) = self.ahead.as_mut().and_then(|ahead| ahead.take_sent(partly)) else { return false };
        self.reading.push_back(Reading { filling: piece.filling, parts: piece.parts, then: Vec::new() });
        true
    }

    /// Runs `after` as soon as every copy queued so far has started, and before one queued later does. Only within [`Self::load`].
    pub(crate) fn then(&mut self, after: After) -> Result<(), ExecError> {
        self.dispatch();
        match self.reading.back_mut() {
            Some(last) => last.then.push(after),
            None => after().inspect_err(|_| self.lost = true)?,
        }
        Ok(())
    }

    /// `alloc`, and once more if the card is full: by then what is queued has started, and `work`, which it used, is free.
    /// Only within [`Self::load`].
    pub(crate) fn making_room<W, T>(
        &mut self,
        work: &mut Option<W>,
        alloc: impl Fn() -> Result<T, ExecError>,
    ) -> Result<T, ExecError> {
        match alloc() {
            Err(ExecError::OutOfMemory { .. }) if work.is_some() => {
                self.start_queued()?;
                *work = None;
                tracing::debug!("the card is full: a load gives back the memory its LoRA merges worked in");
                alloc()
            }
            done => done,
        }
    }

    /// Without any pinned memory: read into ordinary memory and copy from there.
    fn queue_pageable(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        src: &UploadSource,
        len: usize,
    ) -> Result<(), ExecError> {
        let mut tmp = vec![0u8; len.min(DEFAULT_PINNED_DMA_SLOT_BYTES)];
        let mut done = 0;
        while done < len {
            super::cancel::check()?;
            let n = (len - done).min(tmp.len());
            src.skip(done).read(&mut tmp[..n])?;
            self.backend
                .copy_pageable(dst, dst_off + done, &tmp[..n], self.stream)?;
            done += n;
            self.queued.pageable_bytes += n as u64;
        }
        Ok(())
    }

    /// Ends the pieces that something has been queued in.
    fn dispatch(&mut self) {
        self.start_sent(true);
        self.hand_on();
    }

    /// Hands the open piece to a reader.
    fn hand_on(&mut self) {
        let Some(piece) = self.open.take() else {
            return;
        };
        let stays = !self.in_turn || self.ahead.as_ref().is_none_or(Ahead::this_stays);
        self.reading.push_back(Reading {
            filling: Filling::begin(piece.slot, piece.reads, Wanted::Now, stays),
            parts: piece.parts,
            then: Vec::new(),
        });
    }

    /// Starts the oldest piece's copy if it is filled, or waits for that. False if there is none.
    fn start_next(&mut self, wait: bool) -> Result<bool, ExecError> {
        if wait && self.in_turn {
            self.read_on()?;
        }
        let Some(oldest) = self.reading.front().map(|reading| &reading.filling.filled) else {
            return Ok(false);
        };
        let filled = if wait {
            oldest.recv().ok()
        } else {
            match oldest.try_recv() {
                Ok(filled) => Some(filled),
                Err(mpsc::TryRecvError::Empty) => return Ok(false),
                Err(mpsc::TryRecvError::Disconnected) => None,
            }
        };
        let (parts, then) = self
            .reading
            .pop_front()
            .map(|r| (r.parts, r.then))
            .unwrap_or_default();
        let Some((slot, read)) = filled else {
            self.lost = true;
            self.slots -= 1;
            return Err(ExecError::Backend {
                context: "dma_ring_read".to_owned(),
                detail: "a reader thread panicked".to_owned(),
            });
        };
        if let Err(err) = read {
            self.lost = true;
            self.idle.push(slot);
            return Err(err);
        }
        match self.backend.launch(slot, &parts, self.stream) {
            Ok(xfer) => {
                self.copying.push_back(xfer);
                then.into_iter()
                    .try_for_each(|after| after())
                    .inspect_err(|_| self.lost = true)?;
                Ok(true)
            }
            Err(err) => {
                self.lost = true;
                self.slots -= 1;
                Err(err)
            }
        }
    }

    /// A free piece, waiting for one if all are in use. `None` if no pinned memory is to be had.
    fn take_slot(&mut self) -> Result<Option<B::Slot>, ExecError> {
        loop {
            while self.start_next(false)? {}
            if let Some(slot) = self.free_slot()? {
                return Ok(Some(slot));
            }
            if let Some(piece) = self.ahead.as_mut().and_then(Ahead::take_last) {
                self.free(vec![piece]);
                continue;
            }
            if self.start_sent(true) {
                continue;
            }
            // With only one copy under way, starting the next one keeps the card busy.
            if self.copying.len() > 1 || self.reading.is_empty() {
                return self.reclaim_next();
            }
            self.start_next(true)?;
        }
    }

    /// A piece that nothing is in any more, or a new one, without waiting for it.
    fn free_slot(&mut self) -> Result<Option<B::Slot>, ExecError> {
        if let Some(slot) = self.idle.pop() {
            return Ok(Some(slot));
        }
        if (self.copying.front()).is_some_and(|oldest| self.backend.is_done(oldest)) {
            return self.reclaim_next();
        }
        if self.slots < self.max_slots && !self.refused {
            if let Some(slot) = self.backend.alloc_slot(self.slot_bytes, &self.budget)? {
                self.slots += 1;
                return Ok(Some(slot));
            }
            self.refused = self.slots > 0;
        }
        Ok(None)
    }

    fn reclaim_next(&mut self) -> Result<Option<B::Slot>, ExecError> {
        let Some(oldest) = self.copying.pop_front() else {
            return Ok(None);
        };
        match self.backend.wait_reclaim(oldest) {
            Ok(slot) => Ok(Some(slot)),
            Err(err) => {
                self.lost = true;
                self.slots -= 1;
                Err(err)
            }
        }
    }

    /// Drops what was queued and hasn't started, and what was read ahead. Waits for the readers that still fill a piece.
    fn abandon(&mut self) {
        self.idle.extend(self.open.take().map(|piece| piece.slot));
        for reading in self.reading.drain(..) {
            match reading.filling.take_back() {
                Some(slot) => self.idle.push(slot),
                None => self.slots -= 1,
            }
        }
        let pieces = self.ahead.as_mut().map(Ahead::forget);
        self.free(pieces.unwrap_or_default());
    }

    /// What was queued since the last call.
    pub(crate) fn take_outcome(&mut self) -> DmaUploadOutcome {
        DmaUploadOutcome {
            stage_bytes: self.bytes() as u64,
            ..std::mem::take(&mut self.queued)
        }
    }

    /// Makes `compute_stream` wait for every copy under way, also after a failed load (`cr-444`).
    pub(crate) fn fence_compute(&self, compute_stream: B::Stream) -> Result<(), ExecError> {
        self.copying
            .iter()
            .try_for_each(|xfer| self.backend.wait_on(xfer, compute_stream))
    }

    /// Waits for every copy under way.
    pub(crate) fn drain(&mut self) -> Result<(), ExecError> {
        let mut res = Ok(());
        while !self.copying.is_empty() {
            match self.reclaim_next() {
                Ok(slot) => self.idle.extend(slot),
                Err(err) => res = res.and(Err(err)),
            }
        }
        res
    }
}

#[cfg(any(feature = "cuda", test))]
impl<B: DmaRingBackend> Drop for DmaRing<B> {
    fn drop(&mut self) {
        self.abandon();
        let _ = self.drain();
    }
}

#[cfg(feature = "cuda")]
fn map_dma_err(ctx: &str, bytes: u64, err: crate::Error) -> ExecError {
    match err {
        // Another program's memory doesn't step this one's plan down.
        crate::Error::ForeignMemoryPressure { .. } => ExecError::Backend { context: ctx.to_owned(), detail: err.to_string() },
        err => map_strassen_err(ctx, bytes, err),
    }
}

#[cfg(feature = "cuda")]
pub(crate) struct CudaPinnedSlot {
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
pub(crate) struct CudaDmaOps {
    driver: Arc<CudaDriver>,
    context: ContextHandle,
}

#[cfg(feature = "cuda")]
impl DmaRingBackend for CudaDmaOps {
    type Dst = Arc<DeviceBuf>;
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
        slot: CudaPinnedSlot,
        parts: &[CopyPart<Arc<DeviceBuf>>],
        stream: StreamHandle,
    ) -> Result<PinnedH2DTransfer, ExecError> {
        let ranges = (parts.iter()).map(|p| (&*p.dst, p.dst_offset, p.offset, p.len));
        slot.buf
            .copy_parts_async(ranges, stream, slot.event)
            .map_err(|e| map_dma_err("dma_h2d", parts.iter().map(|p| p.len as u64).sum(), e))
    }
    fn is_done(&self, xfer: &PinnedH2DTransfer) -> bool {
        xfer.is_done()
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
    fn copy_pageable(
        &self,
        dst: &Arc<DeviceBuf>,
        off: usize,
        data: &[u8],
        stream: StreamHandle,
    ) -> Result<(), ExecError> {
        dst.upload_at_sync(off, data, stream)
            .map_err(|e| map_dma_err("dma_fallback", data.len() as u64, e))
    }
}

/// The ring that carries weights to a CUDA card.
#[cfg(feature = "cuda")]
pub(crate) type PinnedDmaRing = DmaRing<CudaDmaOps>;

/// Copies that the card makes by itself from page-locked RAM, which stays until it's done with them.
#[cfg(feature = "cuda")]
#[derive(Default)]
pub(crate) struct LockedCopies(VecDeque<(SyncEvent, Arc<HostBytes>)>);

#[cfg(feature = "cuda")]
impl LockedCopies {
    /// Starts to copy all of `from` to `at` in `dst`, behind what the copying stream has to do. False if `from` isn't
    /// page-locked.
    pub(crate) fn start(&mut self, cuda: &CudaEngineInner, dst: &DeviceBuf, at: usize, from: &Arc<HostBytes>) -> Result<bool, ExecError> {
        let Some(locked) = from.locked() else { return Ok(false) };
        let failed = |e| map_dma_err("dma_locked", locked.len() as u64, e);
        let (driver, stream) = (cuda.driver_arc(), cuda.copy_stream());
        let done = SyncEvent::new(Arc::clone(&driver), cuda.context_handle()).map_err(failed)?;
        let started = dst.upload_at_from_pinned_async(at, locked, 0, locked.len(), stream).and_then(|()| done.record(stream));
        if let Err(err) = started {
            let _ = driver.synchronize_stream(stream);
            return Err(failed(err));
        }
        self.0.push_back((done, Arc::clone(from)));
        Ok(true)
    }

    /// Waits until the card is done with all of them.
    pub(crate) fn finish(&mut self) {
        for (done, from) in self.0.drain(..) {
            if let Err(err) = done.synchronize() {
                tracing::error!("a copy to the card may still run, so its RAM stays: {err}");
                std::mem::forget(from);
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for LockedCopies {
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(feature = "cuda")]
impl PinnedDmaRing {
    pub(crate) fn new(
        driver: Arc<CudaDriver>,
        context: ContextHandle,
        copy_stream: StreamHandle,
        config: PinnedDmaConfig,
    ) -> Self {
        Self::with_backend(
            CudaDmaOps { driver, context },
            copy_stream,
            Arc::clone(varena::global_pinned_host_budget()),
            config,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use super::*;

    const SLOT: usize = 4096;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Op {
        Start(usize),
        Reclaim(usize),
        Fence(usize),
    }

    struct Slot {
        id: usize,
        data: Vec<u8>,
        _held: varena::PinnedHostReservation,
    }
    impl AsMut<[u8]> for Slot {
        fn as_mut(&mut self) -> &mut [u8] {
            &mut self.data
        }
    }

    fn full() -> ExecError {
        ExecError::past_limit("mock".into(), 0, 0)
    }

    type Card = Rc<RefCell<Vec<u8>>>;

    /// A card whose copies land as late as they may: when their piece is taken back.
    #[derive(Default)]
    struct Mock {
        log: Rc<RefCell<Vec<Op>>>,
        ids: Cell<usize>,
        starts: Cell<usize>,
        fail_start: Cell<Option<usize>>,
        cancel_on_start: Option<Arc<AtomicBool>>,
    }

    impl DmaRingBackend for Mock {
        type Dst = Card;
        type Stream = u8;
        type Slot = Slot;
        type Transfer = (Slot, Vec<CopyPart<Card>>);

        fn alloc_slot(
            &self,
            bytes: usize,
            budget: &Arc<varena::PinnedHostBudget>,
        ) -> Result<Option<Slot>, ExecError> {
            Ok(budget.try_reserve(bytes).map(|_held| Slot {
                id: self.ids.replace(self.ids.get() + 1),
                data: vec![0; bytes],
                _held,
            }))
        }
        fn launch(
            &self,
            slot: Slot,
            parts: &[CopyPart<Card>],
            _: u8,
        ) -> Result<Self::Transfer, ExecError> {
            let nth = self.starts.replace(self.starts.get() + 1);
            if self.fail_start.get() == Some(nth) {
                return Err(full());
            }
            self.log.borrow_mut().push(Op::Start(slot.id));
            if let Some(flag) = &self.cancel_on_start {
                flag.store(true, Ordering::Release);
            }
            let parts = parts.iter().map(|p| CopyPart {
                dst: Rc::clone(&p.dst),
                ..*p
            });
            Ok((slot, parts.collect()))
        }
        fn is_done(&self, _: &Self::Transfer) -> bool {
            false
        }
        fn wait_on(&self, (slot, _): &Self::Transfer, _: u8) -> Result<(), ExecError> {
            self.log.borrow_mut().push(Op::Fence(slot.id));
            Ok(())
        }
        fn wait_reclaim(&self, (slot, parts): Self::Transfer) -> Result<Slot, ExecError> {
            for p in parts {
                p.dst.borrow_mut()[p.dst_offset..][..p.len]
                    .copy_from_slice(&slot.data[p.offset..][..p.len]);
            }
            self.log.borrow_mut().push(Op::Reclaim(slot.id));
            Ok(slot)
        }
        fn copy_pageable(
            &self,
            dst: &Card,
            off: usize,
            data: &[u8],
            _: u8,
        ) -> Result<(), ExecError> {
            dst.borrow_mut()[off..][..data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    /// Two pieces of 4 KiB, as far as `limit` allows.
    fn ring(mock: Mock, limit: usize) -> DmaRing<Mock> {
        let config = PinnedDmaConfig {
            slot_bytes: SLOT,
            max_total_bytes: 2 * SLOT,
        };
        DmaRing::with_backend(mock, 1, varena::PinnedHostBudget::with_limit(limit), config)
    }

    fn card(bytes: usize) -> Card {
        Rc::new(RefCell::new(vec![0; bytes]))
    }

    fn weight(bytes: usize, seed: usize) -> Vec<u8> {
        (0..bytes).map(|i| ((i + seed) % 251) as u8 + 1).collect()
    }

    fn file(bytes: &[u8]) -> Arc<File> {
        use std::io::Write;
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(bytes).unwrap();
        Arc::new(file)
    }

    #[test]
    fn weights_arrive_whole_from_files_and_memory_within_the_cap() {
        let big = weight(5 * SLOT + 123, 7);
        let small = weight(100, 3);
        for limit in [64 * 1024, SLOT, 0] {
            let mut ring = ring(Mock::default(), limit);
            let budget = Arc::clone(&ring.budget);
            let dst = card(big.len() + small.len());
            let src = UploadSource::File(file(&[&[9; 50], &big[..]].concat()), 50);
            ring.load(|ring| {
                ring.queue(&dst, 0, &src, big.len())?;
                ring.queue(
                    &dst,
                    big.len(),
                    &UploadSource::bytes(small.clone()),
                    small.len(),
                )
            })
            .unwrap();
            assert!(budget.used_bytes() <= 2 * SLOT);
            let out = ring.take_outcome();
            let all = (big.len() + small.len()) as u64;
            let pinned = if limit == 0 { 0 } else { all };
            assert_eq!(
                (out.pinned_bytes, out.pageable_bytes),
                (pinned, all - pinned)
            );
            assert_eq!(out.stage_bytes, limit.min(2 * SLOT) as u64);
            ring.drain().unwrap();
            assert!(
                *dst.borrow() == [&big[..], &small[..]].concat(),
                "limit {limit}"
            );
            drop(ring);
            assert_eq!(budget.used_bytes(), 0);
        }
        let default = PinnedDmaConfig::default();
        assert!(default.max_total_bytes <= MAX_PINNED_DMA_STAGE_BYTES);
    }

    #[test]
    fn small_weights_share_a_piece() {
        let mut ring = ring(Mock::default(), 64 * 1024);
        let all = weight(100 * 40, 9);
        let dst = card(200 * 100);
        ring.load(|ring| {
            for (i, w) in all.chunks(40).enumerate() {
                ring.queue(&dst, 200 * i, &UploadSource::bytes(w.to_vec()), w.len())?;
            }
            Ok(())
        })
        .unwrap();
        // 40 bytes take a cache line of 64, so 64 of them fill a piece.
        assert_eq!(*ring.backend.log.borrow(), [Op::Start(0), Op::Start(1)]);
        ring.drain().unwrap();
        for (i, w) in all.chunks(40).enumerate() {
            assert!(
                dst.borrow()[200 * i..][..40] == *w
                    && dst.borrow()[200 * i + 40..][..160] == [0; 160]
            );
        }
    }

    /// Bytes that can't be read before the sender says so.
    struct Later(Mutex<mpsc::Receiver<()>>, Vec<u8>);
    impl AsRef<[u8]> for Later {
        fn as_ref(&self) -> &[u8] {
            let go = self.0.lock().unwrap();
            go.recv_timeout(Duration::from_secs(20))
                .expect("the caller never went on");
            &self.1
        }
    }

    #[test]
    fn the_caller_goes_on_while_a_weight_is_read_and_copies_keep_their_order() {
        let (go, wait) = mpsc::channel();
        let (first, second) = (weight(SLOT, 1), weight(SLOT, 2));
        let slow = UploadSource::Bytes(Arc::new(Later(Mutex::new(wait), first.clone())), 0);
        let mut ring = ring(Mock::default(), 64 * 1024);
        let started = Arc::new(Mutex::new(Vec::new()));
        let after = |n: u8| -> After {
            let started = Arc::clone(&started);
            Box::new(move || Ok(started.lock().unwrap().push(n)))
        };
        let dst = card(2 * SLOT + 1);
        ring.load(|ring| {
            ring.queue(&dst, 0, &slow, SLOT)?;
            ring.then(after(1))?;
            assert!(started.lock().unwrap().is_empty(), "its weight isn't there yet");
            ring.queue(&dst, SLOT, &UploadSource::bytes(second.clone()), 1)?;
            ring.then(after(2))?;
            go.send(()).unwrap();
            // Both pieces are in use, so this one waits for the first copy and what follows it.
            ring.queue(&dst, SLOT + 1, &UploadSource::bytes(second.clone()), SLOT)?;
            assert_eq!(started.lock().unwrap()[0], 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(*started.lock().unwrap(), [1, 2]);
        ring.then(after(3)).unwrap();
        assert_eq!(*started.lock().unwrap(), [1, 2, 3]);
        assert_eq!(ring.backend.log.borrow()[..2], [Op::Start(0), Op::Start(1)]);
        ring.drain().unwrap();
        assert!(*dst.borrow() == [&first[..], &second[..1], &second[..]].concat());
    }

    /// `cr-444` P0-3: what is under way must still be waited for when a later copy can't start.
    #[test]
    fn control_dma_ring_fences_prior_upload_after_second_launch_failure() {
        let all = weight(4 * SLOT, 5);
        for fail in 0..4 {
            let mock = Mock::default();
            mock.fail_start.set(Some(fail));
            let mut ring = ring(mock, 64 * 1024);
            let budget = Arc::clone(&ring.budget);
            let dst = card(all.len());
            let load = |ring: &mut DmaRing<Mock>| {
                ring.load(|ring| ring.queue(&dst, 0, &UploadSource::bytes(all.clone()), all.len()))
            };
            assert!(load(&mut ring).is_err());
            ring.fence_compute(2).unwrap();
            let log = ring.backend.log.borrow().clone();
            let count = |f: fn(&Op) -> bool| log.iter().filter(|op| f(op)).count();
            let started = count(|op| matches!(op, Op::Start(_)));
            let landed = count(|op| matches!(op, Op::Reclaim(_)));
            let fenced = count(|op| matches!(op, Op::Fence(_)));
            assert_eq!((started, landed + fenced), (fail, fail), "{log:?}");
            // Nothing is left behind, and the ring still works.
            load(&mut ring).unwrap();
            ring.drain().unwrap();
            assert!(*dst.borrow() == all, "failure at {fail}");
            drop(ring);
            assert_eq!(budget.used_bytes(), 0);
        }
    }

    #[test]
    fn weights_queued_before_the_card_is_full_arrive_unless_a_copy_is_lost() {
        let all: Vec<_> = (0..12).map(|seed| weight(SLOT / 2, seed)).collect();
        for fail in (0..6).map(Some).chain([None]) {
            let mock = Mock::default();
            mock.fail_start.set(fail);
            let mut ring = ring(mock, 64 * 1024);
            let cards: Vec<_> = all.iter().map(|w| card(w.len())).collect();
            let res = ring.load_until_full(|ring| {
                for (dst, w) in cards.iter().zip(&all) {
                    ring.queue(dst, 0, &UploadSource::bytes(w.clone()), w.len())?;
                }
                Err(full())
            });
            ring.drain().unwrap();
            let whole = cards.iter().zip(&all).all(|(dst, w)| *dst.borrow() == *w);
            assert_eq!((matches!(res, Ok(Err(_))), whole), (fail.is_none(), fail.is_none()), "failure at {fail:?}");
        }
        // Work behind a copy that finds no memory has left its weight unfinished, whether it runs late or at once.
        for copies in [0, 1] {
            let (mut ring, dst, src) = (ring(Mock::default(), 64 * 1024), card(9), UploadSource::bytes(weight(9, 1)));
            let res = ring.load_until_full(|ring| {
                ring.queue(&dst, 0, &src, 9 * copies)?;
                ring.then(Box::new(|| Err(full())))
            });
            assert!(matches!(res, Err(ExecError::OutOfMemory { .. })), "{copies} copies: {res:?}");
        }
    }

    #[test]
    fn a_full_card_gets_back_what_queued_work_used() {
        let (mut ring, dst, src) = (ring(Mock::default(), 64 * 1024), card(9), UploadSource::bytes(weight(9, 1)));
        let memory = Arc::new(());
        let mut work = Some(Arc::clone(&memory));
        ring.load(|ring| {
            ring.queue(&dst, 0, &src, 9)?;
            let used = work.clone();
            ring.then(Box::new(move || Ok(drop(used))))?;
            ring.making_room(&mut work, || if Arc::strong_count(&memory) == 1 { Ok(()) } else { Err(full()) })?;
            assert!(work.is_none());
            // Nothing is left to give back.
            assert!(matches!(ring.making_room(&mut work, || Err::<(), _>(full())), Err(ExecError::OutOfMemory { .. })));
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn a_failed_or_canceled_load_lands_nothing_in_a_buffer_used_again() {
        let old = weight(5 * SLOT, 1);
        let new = weight(5 * SLOT, 2);
        let dst = card(old.len());

        // The file ends within the third piece.
        let mut failed = ring(Mock::default(), 64 * 1024);
        let short = UploadSource::File(file(&old[..2 * SLOT + 9]), 0);
        let res = failed.load(|ring| ring.queue(&dst, 0, &short, old.len()));
        assert!(
            matches!(res, Err(ExecError::Backend { context, .. }) if context == "dma_ring_read")
        );

        let stop = Arc::new(AtomicBool::new(false));
        let mut canceled = ring(
            Mock {
                cancel_on_start: Some(Arc::clone(&stop)),
                ..Mock::default()
            },
            64 * 1024,
        );
        let res = crate::exec::cancel::with_request_cancellation(stop, || {
            let src = UploadSource::bytes(old.clone());
            canceled.load(|ring| ring.queue(&dst, 0, &src, old.len()))
        });
        assert!(matches!(res, Err(ExecError::Cancelled)));

        for mut ring in [failed, canceled] {
            assert!(ring.open.is_none() && ring.reading.is_empty());
            let src = UploadSource::bytes(new.clone());
            ring.load(|ring| ring.queue(&dst, 0, &src, new.len()))
                .unwrap();
            ring.drain().unwrap();
            assert!(*dst.borrow() == new);
        }
    }
}
