//! Direct pinned-host DMA staging ring (`PinnedDmaRing`) with bounded 2-slot host staging
//! (`<= 128 MiB`, `#5375`), opt-in `cuMemHostRegister` zero-copy upload, and pageable fallback.
//!
//! Strictly `#![forbid(unsafe_code)]` — zero raw CUDA FFI! Reuses `crate::cuda_ffi` safe RAII
//! wrappers and `varena::PinnedHostBudget` / `varena::ledger::host` admission.

#![forbid(unsafe_code)]

#[cfg(any(feature = "cuda", test))]
use std::sync::Arc;
#[cfg(any(feature = "cuda", test))]
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{
    ContextHandle, CudaDriver, DeviceBuf, PinnedH2DTransfer, PinnedHostBuf, StreamHandle, SyncEvent,
};
#[cfg(any(feature = "cuda", test))]
use crate::exec::executor::ExecError;

pub const PINNED_DMA_RING_SLOTS: usize = 2;
pub const DEFAULT_PINNED_DMA_SLOT_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_PINNED_DMA_STAGE_BYTES: usize = 128 * 1024 * 1024;
pub const HOST_PAGE_ALIGN_BYTES: usize = 4096;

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

#[cfg(any(feature = "cuda", test))]
fn check_dma_cancel(cancel: Option<&AtomicBool>) -> Result<(), ExecError> {
    super::cancel::check()?;
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err(ExecError::Cancelled);
    }
    Ok(())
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
        Self {
            backend,
            budget,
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

    fn upload_file_slice(
        &mut self,
        dst: &B::Dst,
        dst_off: usize,
        file: &std::fs::File,
        file_off: u64,
        len: usize,
        stream: B::Stream,
        cancel: Option<&AtomicBool>,
    ) -> Result<DmaUploadOutcome, ExecError> {
        if len == 0 {
            return Ok(self.outcome(None, 0, 0, 0, 0));
        }
        check_dma_cancel(cancel)?;
        let read_chunk = |buf: &mut [u8], pos: u64| -> Result<(), ExecError> {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                const PARALLEL_READ_MIN_BYTES: usize = 8 * 1024 * 1024;
                const PARALLEL_READ_CHUNK_BYTES: usize = 4 * 1024 * 1024;
                const MAX_READ_THREADS: usize = 8;
                if buf.len() >= PARALLEL_READ_MIN_BYTES {
                    let threads = (buf.len() / PARALLEL_READ_CHUNK_BYTES).clamp(2, MAX_READ_THREADS);
                    let stride = buf.len().div_ceil(threads).next_multiple_of(4096);
                    return std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(threads);
                        let mut rem = buf;
                        let mut cur_pos = pos;
                        while !rem.is_empty() {
                            let take = rem.len().min(stride);
                            let (head, tail) = rem.split_at_mut(take);
                            let slice_pos = cur_pos;
                            handles.push(scope.spawn(move || {
                                file.read_exact_at(head, slice_pos).map_err(|e| ExecError::Backend {
                                    context: "dma_ring_read_exact_at".to_owned(),
                                    detail: format!("read {} B at offset {slice_pos}: {e}", head.len()),
                                })
                            }));
                            rem = tail;
                            cur_pos = cur_pos.saturating_add(take as u64);
                        }
                        for h in handles {
                            h.join().map_err(|_| ExecError::Backend {
                                context: "dma_ring_read_exact_at".to_owned(),
                                detail: "parallel pread worker panicked".to_owned(),
                            })??;
                        }
                        Ok(())
                    });
                }
                file.read_exact_at(buf, pos).map_err(|e| ExecError::Backend {
                    context: "dma_ring_read_exact_at".to_owned(),
                    detail: format!("read {} B at offset {pos}: {e}", buf.len()),
                })
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = file.try_clone().map_err(|e| ExecError::Backend {
                    context: "dma_ring_file_clone".to_owned(),
                    detail: e.to_string(),
                })?;
                f.seek(SeekFrom::Start(pos)).map_err(|e| ExecError::Backend {
                    context: "dma_ring_seek".to_owned(),
                    detail: e.to_string(),
                })?;
                f.read_exact(buf).map_err(|e| ExecError::Backend {
                    context: "dma_ring_read".to_owned(),
                    detail: e.to_string(),
                })
            }
        };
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
                if let Err(err) = read_chunk(&mut slot.as_mut()[..n], file_off + off as u64) {
                    self.slots[idx] = Some(SlotState::Idle(slot));
                    return Err(err);
                }
                match self.backend.launch(dst, dst_off + off, slot, n, stream) {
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
                        off += n;
                    }
                    Err(err) => {
                        self.remove_broken_slot(idx, cap);
                        return Err(err);
                    }
                }
            }
            if off == len {
                return Ok(self.outcome(Some(DmaUploadKind::PinnedRing), len, 0, len, 0));
            }
        }
        // Fallback when pinned slots are unavailable: read into temporary buffer and pageable H2D.
        check_dma_cancel(cancel)?;
        let mut tmp = vec![0u8; len];
        read_chunk(&mut tmp, file_off)?;
        self.backend.pageable_fallback(dst, dst_off, &tmp, stream)?;
        self.telemetry.pinned_dma_fallback_bytes_total = self
            .telemetry
            .pinned_dma_fallback_bytes_total
            .saturating_add(len as u64);
        Ok(self.outcome(Some(DmaUploadKind::PageableFallback), len, 0, 0, len))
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
                let dst_slice = &mut slot.as_mut()[..n];
                let src_slice = &tail[off..off + n];
                const PARALLEL_COPY_MIN_BYTES: usize = 8 * 1024 * 1024;
                const PARALLEL_COPY_CHUNK_BYTES: usize = 4 * 1024 * 1024;
                if n >= PARALLEL_COPY_MIN_BYTES {
                    let threads = (n / PARALLEL_COPY_CHUNK_BYTES).clamp(2, 8);
                    let stride = n.div_ceil(threads).next_multiple_of(4096);
                    std::thread::scope(|scope| {
                        let mut d_rem = dst_slice;
                        let mut s_rem = src_slice;
                        while !d_rem.is_empty() {
                            let take = d_rem.len().min(stride);
                            let (dh, dt) = d_rem.split_at_mut(take);
                            let (sh, st) = s_rem.split_at(take);
                            scope.spawn(move || dh.copy_from_slice(sh));
                            d_rem = dt;
                            s_rem = st;
                        }
                    });
                } else {
                    dst_slice.copy_from_slice(src_slice);
                }
                match self.backend.launch(dst, tail_dst + off, slot, n, stream) {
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
                        off += n;
                    }
                    Err(err) => {
                        // Remove ONLY the failed slot. Any earlier successful in-flight slots
                        // remain tracked in `self.slots` with their monotonic `launch_seq`, so
                        // `fence_compute` and `drain` still order and reclaim them (`cr-444` P0-3).
                        self.remove_broken_slot(idx, cap);
                        return Err(err);
                    }
                }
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

/// Bounded 2-slot page-locked host DMA staging ring (`<= 128 MiB`, `#5375`) with
/// opt-in `cuMemHostRegister_v2(READ_ONLY | PORTABLE)` fast path and pageable fallback.
pub struct PinnedDmaRing {
    #[cfg(feature = "cuda")]
    core: DmaRingCore<CudaDmaOps>,
    #[cfg(feature = "cuda")]
    copy_stream: StreamHandle,
    #[cfg(not(feature = "cuda"))]
    config: PinnedDmaConfig,
    #[cfg(not(feature = "cuda"))]
    telemetry: DmaUploadTelemetry,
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

    /// Zero-allocation direct-from-file upload: reads chunks via `pread` straight into the
    /// pinned CUDA DMA ring without intermediate `Vec<u8>` heap allocation or `File::open`.
    #[cfg(feature = "cuda")]
    pub fn upload_file_slice(
        &mut self,
        dst: &DeviceBuf,
        dst_offset: usize,
        file: &std::fs::File,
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
        self.core.fence_compute(compute_stream)
    }

    #[cfg(feature = "cuda")]
    pub fn drain(&mut self) -> Result<(), ExecError> {
        self.core.drain()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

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
}
