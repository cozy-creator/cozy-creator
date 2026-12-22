//! Direct pinned-host DMA staging ring, `cuMemHostRegister` zero-copy weight uploader, and
//! headroom-guarded cross-stage prefetch queue (`cr-429`).
//!
//! Strictly `#![forbid(unsafe_code)]` — zero raw CUDA FFI! Reuses `crate::cuda_ffi` safe RAII
//! wrappers and `varena::PinnedHostBudget` / `varena::ledger::host` admission.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, VecDeque};
#[cfg(any(feature = "cuda", test))]
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{
    ContextHandle, CudaDriver, DeviceBuf, PinnedH2DTransfer, PinnedHostBuf, StreamHandle, SyncEvent,
};
#[cfg(any(feature = "cuda", test))]
use crate::exec::executor::ExecError;
use crate::exec::graph::{OpGraph, WeightRef};
use crate::exec::planner::CompiledPlan;

pub const PINNED_DMA_RING_SLOTS: usize = 2;
pub const DEFAULT_PINNED_DMA_SLOT_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_PINNED_DMA_STAGE_BYTES: usize = 128 * 1024 * 1024;
pub const HOST_PAGE_ALIGN_BYTES: usize = 4096;
pub const DEFAULT_PREFETCH_VRAM_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// Configuration for [`PinnedDmaRing`] (default `2 × 64 MiB = 128 MiB` max host staging RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedDmaConfig { pub slot_bytes: usize, pub max_total_bytes: usize, pub enable_zero_copy_register: bool }
impl Default for PinnedDmaConfig {
    fn default() -> Self {
        Self { slot_bytes: DEFAULT_PINNED_DMA_SLOT_BYTES, max_total_bytes: MAX_PINNED_DMA_STAGE_BYTES, enable_zero_copy_register: true }
    }
}
impl PinnedDmaConfig {
    #[inline] pub fn effective_max_total_bytes(&self) -> usize { self.max_total_bytes.min(MAX_PINNED_DMA_STAGE_BYTES) }
    #[inline] pub fn effective_slot_bytes(&self) -> usize { self.slot_bytes.min(self.effective_max_total_bytes() / PINNED_DMA_RING_SLOTS) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DmaUploadKind { ZeroCopyRegistered, PinnedRing, PageableFallback }

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaUploadOutcome {
    pub kind: Option<DmaUploadKind>, pub bytes: u64, pub zero_copy_bytes: u64,
    pub pinned_ring_bytes: u64, pub fallback_bytes: u64, pub stage_peak_bytes: u64,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaUploadTelemetry {
    pub pinned_dma_bytes_total: u64, pub pinned_dma_zero_copy_bytes_total: u64,
    pub pinned_dma_fallback_bytes_total: u64, pub pinned_stage_peak_bytes: u64,
}
#[cfg(any(feature = "cuda", test))]
fn cancelled_err() -> ExecError { ExecError::Backend { context: "dma_stage".into(), detail: "DMA upload cancelled".into() } }
#[cfg(any(feature = "cuda", test))]
trait DmaRingBackend {
    type Dst: ?Sized; type Stream: Copy; type Slot: AsMut<[u8]>; type Transfer;
    fn alloc_slot(&self, bytes: usize, budget: &Arc<varena::PinnedHostBudget>) -> Result<Option<Self::Slot>, ExecError>;
    fn launch(&self, dst: &Self::Dst, off: usize, slot: Self::Slot, len: usize, stream: Self::Stream) -> Result<Self::Transfer, ExecError>;
    fn wait_on(&self, xfer: &Self::Transfer, stream: Self::Stream) -> Result<(), ExecError>;
    fn wait_reclaim(&self, xfer: Self::Transfer) -> Result<Self::Slot, ExecError>;
    fn try_registered(&mut self, dst: &Self::Dst, off: usize, data: &[u8], stream: Self::Stream, budget: &Arc<varena::PinnedHostBudget>) -> Result<bool, ExecError>;
    fn pageable_fallback(&self, dst: &Self::Dst, off: usize, data: &[u8], stream: Self::Stream) -> Result<(), ExecError>;
}
#[cfg(any(feature = "cuda", test))]
enum SlotState<B: DmaRingBackend> { Idle(B::Slot), InFlight(B::Transfer) }
#[cfg(any(feature = "cuda", test))]
struct DmaRingCore<B: DmaRingBackend> {
    backend: B, budget: Arc<varena::PinnedHostBudget>, config: PinnedDmaConfig,
    slots: Vec<Option<SlotState<B>>>, next_slot: usize, active_ring_bytes: usize,
    last_slot: Option<usize>, telemetry: DmaUploadTelemetry,
}

#[cfg(any(feature = "cuda", test))]
impl<B: DmaRingBackend> DmaRingCore<B> {
    fn new(backend: B, budget: Arc<varena::PinnedHostBudget>, config: PinnedDmaConfig) -> Self {
        Self { backend, budget, config, slots: Vec::with_capacity(PINNED_DMA_RING_SLOTS), next_slot: 0, active_ring_bytes: 0, last_slot: None, telemetry: DmaUploadTelemetry::default() }
    }

    fn ensure_slots(&mut self) -> Result<bool, ExecError> {
        if !self.slots.is_empty() { return Ok(true); }
        let mut target = (self.budget.remaining_bytes() / PINNED_DMA_RING_SLOTS).min(self.config.effective_slot_bytes());
        if target >= HOST_PAGE_ALIGN_BYTES { target &= !(HOST_PAGE_ALIGN_BYTES - 1); }
        if target == 0 { return Ok(false); }
        let mut sizes = vec![target];
        for step in [16 * 1024 * 1024, 4 * 1024 * 1024] { if step < target { sizes.push(step); } }
        let max_total = self.config.effective_max_total_bytes();
        for (i, &sz) in sizes.iter().enumerate() {
            if sz == 0 || sz.saturating_mul(PINNED_DMA_RING_SLOTS) > max_total { continue; }
            let Some(mut s0) = self.backend.alloc_slot(sz, &self.budget)? else { continue; };
            let len0 = s0.as_mut().len();
            if let Some(mut s1) = self.backend.alloc_slot(sz, &self.budget)? {
                let total = len0.saturating_add(s1.as_mut().len());
                self.slots.extend([Some(SlotState::Idle(s0)), Some(SlotState::Idle(s1))]);
                self.active_ring_bytes = total;
                self.telemetry.pinned_stage_peak_bytes = self.telemetry.pinned_stage_peak_bytes.max(total as u64);
                return Ok(true);
            }
            if i + 1 < sizes.len() { drop(s0); continue; }
            self.slots.push(Some(SlotState::Idle(s0)));
            self.active_ring_bytes = len0;
            self.telemetry.pinned_stage_peak_bytes = self.telemetry.pinned_stage_peak_bytes.max(len0 as u64);
            return Ok(true);
        }
        Ok(false)
    }

    fn reclaim_slot(&mut self, idx: usize) -> Result<B::Slot, ExecError> {
        match self.slots.get_mut(idx).and_then(Option::take) {
            Some(SlotState::Idle(slot)) => Ok(slot),
            Some(SlotState::InFlight(xfer)) => self.backend.wait_reclaim(xfer),
            None => Err(ExecError::Backend { context: "dma_stage".to_owned(), detail: format!("slot {idx} missing") }),
        }
    }

    fn upload_registered_readonly(&mut self, dst: &B::Dst, dst_off: usize, data: &[u8], stream: B::Stream, cancel: Option<&AtomicBool>) -> Result<usize, ExecError> {
        if !self.config.enable_zero_copy_register || data.len() < HOST_PAGE_ALIGN_BYTES || !(data.as_ptr() as usize).is_multiple_of(HOST_PAGE_ALIGN_BYTES) { return Ok(0); }
        let win = self.config.effective_slot_bytes().max(HOST_PAGE_ALIGN_BYTES) & !(HOST_PAGE_ALIGN_BYTES - 1);
        let mut off = 0usize;
        while off < data.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) { return Err(cancelled_err()); }
            let n = (data.len() - off).min(win);
            if n < HOST_PAGE_ALIGN_BYTES || !self.backend.try_registered(dst, dst_off + off, &data[off..off + n], stream, &self.budget)? { break; }
            self.telemetry.pinned_dma_zero_copy_bytes_total = self.telemetry.pinned_dma_zero_copy_bytes_total.saturating_add(n as u64);
            self.telemetry.pinned_dma_bytes_total = self.telemetry.pinned_dma_bytes_total.saturating_add(n as u64);
            off += n;
        }
        Ok(off)
    }

    fn outcome(&self, kind: Option<DmaUploadKind>, bytes: usize, zc: usize, ring: usize, fb: usize) -> DmaUploadOutcome {
        DmaUploadOutcome {
            kind, bytes: bytes as u64, zero_copy_bytes: zc as u64, pinned_ring_bytes: ring as u64,
            fallback_bytes: fb as u64, stage_peak_bytes: self.telemetry.pinned_stage_peak_bytes,
        }
    }

    fn upload_bytes(&mut self, dst: &B::Dst, dst_off: usize, data: &[u8], stream: B::Stream, cancel: Option<&AtomicBool>) -> Result<DmaUploadOutcome, ExecError> {
        if data.is_empty() { return Ok(self.outcome(None, 0, 0, 0, 0)); }
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) { return Err(cancelled_err()); }
        let zc = self.upload_registered_readonly(dst, dst_off, data, stream, cancel)?;
        let (tail, tail_dst) = (&data[zc..], dst_off + zc);
        if tail.is_empty() { return Ok(self.outcome(Some(DmaUploadKind::ZeroCopyRegistered), zc, zc, 0, 0)); }
        if self.ensure_slots()? {
            let mut off = 0usize;
            while off < tail.len() {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) { return Err(cancelled_err()); }
                let (num, idx) = (self.slots.len(), self.next_slot % self.slots.len());
                let mut slot = self.reclaim_slot(idx)?;
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) { self.slots[idx] = Some(SlotState::Idle(slot)); return Err(cancelled_err()); }
                let (cap, n) = (slot.as_mut().len(), (tail.len() - off).min(slot.as_mut().len()));
                slot.as_mut()[..n].copy_from_slice(&tail[off..off + n]);
                match self.backend.launch(dst, tail_dst + off, slot, n, stream) {
                    Ok(xfer) => {
                        self.slots[idx] = Some(SlotState::InFlight(xfer));
                        self.last_slot = Some(idx);
                        self.next_slot = (idx + 1) % num;
                        self.telemetry.pinned_dma_bytes_total = self.telemetry.pinned_dma_bytes_total.saturating_add(n as u64);
                        off += n;
                    }
                    Err(err) => {
                        self.active_ring_bytes = self.active_ring_bytes.saturating_sub(cap);
                        self.slots.remove(idx);
                        self.next_slot = self.next_slot.checked_rem(self.slots.len()).unwrap_or(0);
                        self.last_slot = None;
                        return Err(err);
                    }
                }
            }
            return Ok(self.outcome(Some(DmaUploadKind::PinnedRing), data.len(), zc, tail.len(), 0));
        }
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) { return Err(cancelled_err()); }
        self.backend.pageable_fallback(dst, tail_dst, tail, stream)?;
        self.telemetry.pinned_dma_fallback_bytes_total = self.telemetry.pinned_dma_fallback_bytes_total.saturating_add(tail.len() as u64);
        Ok(self.outcome(Some(DmaUploadKind::PageableFallback), data.len(), zc, 0, tail.len()))
    }

    fn fence_compute(&self, compute_stream: B::Stream) -> Result<(), ExecError> {
        if let Some(idx) = self.last_slot && let Some(Some(SlotState::InFlight(xfer))) = self.slots.get(idx) {
            self.backend.wait_on(xfer, compute_stream)?;
        }
        Ok(())
    }
    fn drain(&mut self) -> Result<(), ExecError> {
        let mut first_err = None;
        for idx in 0..self.slots.len() {
            if matches!(self.slots[idx], Some(SlotState::InFlight(_))) {
                match self.reclaim_slot(idx) {
                    Ok(slot) => self.slots[idx] = Some(SlotState::Idle(slot)),
                    Err(err) if first_err.is_none() => first_err = Some(err),
                    Err(_) => {}
                }
            }
        }
        self.last_slot = None;
        first_err.map_or(Ok(()), Err)
    }
}
#[cfg(any(feature = "cuda", test))]
impl<B: DmaRingBackend> Drop for DmaRingCore<B> {
    fn drop(&mut self) { let _ = self.drain(); self.slots.clear(); self.active_ring_bytes = 0; }
}
#[cfg(feature = "cuda")]
fn map_dma_err(ctx: &str, bytes: u64, err: crate::Error) -> ExecError {
    match err {
        crate::Error::OutOfMemory(m) => ExecError::OutOfMemory { location: format!("{ctx}: {m}"), requested_bytes: bytes, available_bytes: 0 },
        other => ExecError::Backend { context: ctx.to_owned(), detail: other.to_string() },
    }
}
#[cfg(feature = "cuda")]
struct CudaPinnedSlot { buf: PinnedHostBuf, event: SyncEvent }
#[cfg(feature = "cuda")]
impl AsMut<[u8]> for CudaPinnedSlot { #[inline] fn as_mut(&mut self) -> &mut [u8] { self.buf.as_mut_slice() } }
#[cfg(feature = "cuda")]
struct CudaDmaOps { driver: Arc<CudaDriver>, context: ContextHandle, reg_event: Option<SyncEvent> }
#[cfg(feature = "cuda")]
impl DmaRingBackend for CudaDmaOps {
    type Dst = DeviceBuf; type Stream = StreamHandle; type Slot = CudaPinnedSlot; type Transfer = PinnedH2DTransfer;
    fn alloc_slot(&self, bytes: usize, budget: &Arc<varena::PinnedHostBudget>) -> Result<Option<CudaPinnedSlot>, ExecError> {
        let _ctx = self.driver.push_context(self.context).map_err(|e| map_dma_err("dma_slot_ctx", bytes as u64, e))?;
        let Some(buf) = PinnedHostBuf::try_alloc_zeroed_budgeted(Arc::clone(&self.driver), bytes, budget).map_err(|e| map_dma_err("dma_slot_alloc", bytes as u64, e))? else { return Ok(None); };
        let event = SyncEvent::new(Arc::clone(&self.driver), self.context).map_err(|e| map_dma_err("dma_event", 0, e))?;
        Ok(Some(CudaPinnedSlot { buf, event }))
    }
    fn launch(&self, dst: &DeviceBuf, off: usize, slot: CudaPinnedSlot, len: usize, stream: StreamHandle) -> Result<PinnedH2DTransfer, ExecError> {
        dst.upload_pinned_async(off, slot.buf, len, stream, slot.event).map_err(|e| map_dma_err("dma_h2d", len as u64, e))
    }
    fn wait_on(&self, xfer: &PinnedH2DTransfer, stream: StreamHandle) -> Result<(), ExecError> { xfer.wait_on(stream).map_err(|e| map_dma_err("dma_fence", 0, e)) }
    fn wait_reclaim(&self, xfer: PinnedH2DTransfer) -> Result<CudaPinnedSlot, ExecError> {
        let (buf, event) = xfer.wait_reclaim().map_err(|e| map_dma_err("dma_reclaim", 0, e))?;
        Ok(CudaPinnedSlot { buf, event })
    }
    fn try_registered(&mut self, dst: &DeviceBuf, off: usize, data: &[u8], stream: StreamHandle, budget: &Arc<varena::PinnedHostBudget>) -> Result<bool, ExecError> {
        if self.reg_event.is_none() { self.reg_event = Some(SyncEvent::new(Arc::clone(&self.driver), self.context).map_err(|e| map_dma_err("dma_reg_event", 0, e))?); }
        dst.try_upload_registered_readonly(off, data, stream, self.reg_event.as_ref().expect("set"), budget).map_err(|e| map_dma_err("dma_reg_ro", data.len() as u64, e))
    }
    fn pageable_fallback(&self, dst: &DeviceBuf, off: usize, data: &[u8], stream: StreamHandle) -> Result<(), ExecError> {
        dst.upload_at_sync(off, data, stream).map_err(|e| map_dma_err("dma_fallback", data.len() as u64, e))
    }
}
/// Bounded 2-slot page-locked host DMA staging ring (`<= 128 MiB`, `#5375`) with
/// `cuMemHostRegister_v2(READ_ONLY | PORTABLE)` zero-copy fast path and pageable fallback.
pub struct PinnedDmaRing {
    #[cfg(feature = "cuda")] core: DmaRingCore<CudaDmaOps>,
    #[cfg(feature = "cuda")] copy_stream: StreamHandle,
    #[cfg(not(feature = "cuda"))] config: PinnedDmaConfig,
    #[cfg(not(feature = "cuda"))] telemetry: DmaUploadTelemetry,
}
impl PinnedDmaRing {
    #[cfg(feature = "cuda")] pub fn new(driver: Arc<CudaDriver>, context: ContextHandle, copy_stream: StreamHandle, config: PinnedDmaConfig) -> Self { Self::with_budget(driver, context, copy_stream, Arc::clone(varena::global_pinned_host_budget()), config) }
    #[cfg(feature = "cuda")] pub fn with_budget(driver: Arc<CudaDriver>, context: ContextHandle, copy_stream: StreamHandle, budget: Arc<varena::PinnedHostBudget>, config: PinnedDmaConfig) -> Self { Self { core: DmaRingCore::new(CudaDmaOps { driver, context, reg_event: None }, budget, config), copy_stream } }
    #[cfg(not(feature = "cuda"))] pub fn new_host_stub(config: PinnedDmaConfig) -> Self { Self { config, telemetry: DmaUploadTelemetry::default() } }
    #[inline] pub fn config(&self) -> PinnedDmaConfig { #[cfg(feature = "cuda")] { self.core.config } #[cfg(not(feature = "cuda"))] { self.config } }
    #[inline] pub fn telemetry(&self) -> DmaUploadTelemetry { #[cfg(feature = "cuda")] { self.core.telemetry } #[cfg(not(feature = "cuda"))] { self.telemetry } }
    #[inline] pub fn active_pinned_bytes(&self) -> usize { #[cfg(feature = "cuda")] { self.core.active_ring_bytes } #[cfg(not(feature = "cuda"))] { 0 } }
    #[inline] pub fn peak_pinned_bytes(&self) -> u64 { self.telemetry().pinned_stage_peak_bytes }
    #[cfg(feature = "cuda")] pub fn upload_bytes(&mut self, dst: &DeviceBuf, dst_offset: usize, data: &[u8], cancel: Option<&AtomicBool>) -> Result<DmaUploadOutcome, ExecError> { self.core.upload_bytes(dst, dst_offset, data, self.copy_stream, cancel) }
    #[cfg(feature = "cuda")] pub fn upload_registered_readonly(&mut self, dst: &DeviceBuf, dst_offset: usize, data: &[u8], cancel: Option<&AtomicBool>) -> Result<usize, ExecError> { self.core.upload_registered_readonly(dst, dst_offset, data, self.copy_stream, cancel) }
    #[cfg(feature = "cuda")] pub fn fence_compute(&self, compute_stream: StreamHandle) -> Result<(), ExecError> { self.core.fence_compute(compute_stream) }
    #[cfg(feature = "cuda")] pub fn drain(&mut self) -> Result<(), ExecError> { self.core.drain() }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagePrefetchItem { pub slot: String, pub key: String, pub bytes: u64 }
impl StagePrefetchItem {
    pub fn new(slot: impl Into<String>, key: impl Into<String>, bytes: u64) -> Self { Self { slot: slot.into(), key: key.into(), bytes } }
    pub fn from_weight_ref(w: &WeightRef) -> Self { Self { slot: w.slot.clone(), key: w.key.clone(), bytes: w.bytes } }
    #[inline] pub fn binding_key(&self) -> (String, String) { (self.slot.clone(), self.key.clone()) }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagePrefetchPolicy { pub reserve_margin_bytes: u64, pub max_prefetch_bytes: Option<u64> }
impl Default for StagePrefetchPolicy { fn default() -> Self { Self { reserve_margin_bytes: DEFAULT_PREFETCH_VRAM_RESERVE_BYTES, max_prefetch_bytes: None } } }
impl StagePrefetchPolicy {
    #[inline] pub fn admissible_budget_bytes(&self, free_vram_bytes: u64) -> u64 {
        let headroom = free_vram_bytes.saturating_sub(self.reserve_margin_bytes);
        self.max_prefetch_bytes.map_or(headroom, |c| headroom.min(c))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchStepOutcome { AlreadyResident, Prefetched { charged_vram_bytes: u64 }, Cancelled, HeadroomExhausted }
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagePrefetchReport {
    pub prefetched_items: usize, pub already_resident_items: usize, pub skipped_items: usize,
    pub prefetched_bytes: u64, pub cancelled: bool, pub stopped_on_headroom: bool,
}
/// Single-owner FIFO queue of upcoming stage weights drained strictly under VRAM headroom
/// limits and cooperative cancellation (`cr-429`).
#[derive(Debug, Default)]
pub struct StagePrefetchQueue { pending: VecDeque<StagePrefetchItem> }
impl StagePrefetchQueue {
    pub fn new() -> Self { Self::default() }
    pub fn from_plan_prefix(graph: &OpGraph, plan: &CompiledPlan) -> Self { let mut q = Self::new(); q.enqueue_plan_prefix(graph, plan); q }
    pub fn enqueue(&mut self, item: StagePrefetchItem) { self.pending.push_back(item); }
    pub fn enqueue_weights<'a>(&mut self, weights: impl IntoIterator<Item = &'a WeightRef>) { self.pending.extend(weights.into_iter().map(StagePrefetchItem::from_weight_ref)); }
    pub fn enqueue_plan_prefix(&mut self, graph: &OpGraph, plan: &CompiledPlan) {
        let mut seen = BTreeSet::new();
        for w in graph.pinned_weights.iter().chain(graph.blocks.iter().take(plan.pinned_prefix_blocks).flat_map(|b| b.weights.iter())) {
            if seen.insert((w.slot.clone(), w.key.clone())) { self.pending.push_back(StagePrefetchItem::from_weight_ref(w)); }
        }
    }
    #[inline] pub fn len(&self) -> usize { self.pending.len() }
    #[inline] pub fn is_empty(&self) -> bool { self.pending.is_empty() }
    pub fn clear(&mut self) { self.pending.clear(); }
    pub fn drain_with_budget<F>(&mut self, free_vram: u64, policy: StagePrefetchPolicy, cancel: Option<&AtomicBool>, mut step: F) -> StagePrefetchReport
    where F: FnMut(&StagePrefetchItem, u64) -> PrefetchStepOutcome {
        let (mut report, mut remaining) = (StagePrefetchReport::default(), policy.admissible_budget_bytes(free_vram));
        while !self.pending.is_empty() {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                report.cancelled = true; report.skipped_items = self.pending.len(); self.pending.clear(); break;
            }
            let item = self.pending.pop_front().expect("non-empty queue");
            match step(&item, remaining) {
                PrefetchStepOutcome::AlreadyResident => report.already_resident_items += 1,
                PrefetchStepOutcome::Prefetched { charged_vram_bytes } => {
                    remaining = remaining.saturating_sub(charged_vram_bytes);
                    report.prefetched_items += 1;
                    report.prefetched_bytes = report.prefetched_bytes.saturating_add(item.bytes);
                }
                PrefetchStepOutcome::Cancelled => { report.cancelled = true; report.skipped_items = self.pending.len() + 1; self.pending.clear(); break; }
                PrefetchStepOutcome::HeadroomExhausted => { report.stopped_on_headroom = true; report.skipped_items = self.pending.len() + 1; self.pending.clear(); break; }
            }
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Debug, PartialEq, Eq)]
    enum OpLog { Launch(usize, usize, usize), Reclaim(usize), Fence(usize), ZeroCopy(usize), Fallback(usize) }
    struct MockSlot { id: usize, data: Vec<u8>, _res: varena::PinnedHostReservation }
    impl AsMut<[u8]> for MockSlot { fn as_mut(&mut self) -> &mut [u8] { &mut self.data } }
    struct MockXfer { slot: Option<MockSlot>, dst: Arc<RefCell<Vec<u8>>>, off: usize, len: usize, log: Arc<RefCell<Vec<OpLog>>>, done: bool }
    impl MockXfer {
        fn finish(&mut self) {
            if !self.done && let Some(s) = &self.slot {
                self.dst.borrow_mut()[self.off..self.off + self.len].copy_from_slice(&s.data[..self.len]);
                self.log.borrow_mut().push(OpLog::Reclaim(s.id));
                self.done = true;
            }
        }
    }
    impl Drop for MockXfer { fn drop(&mut self) { self.finish(); self.slot = None; } }
    struct MockOps { next: RefCell<usize>, log: Arc<RefCell<Vec<OpLog>>> }
    impl DmaRingBackend for MockOps {
        type Dst = Arc<RefCell<Vec<u8>>>; type Stream = u8; type Slot = MockSlot; type Transfer = MockXfer;
        fn alloc_slot(&self, bytes: usize, budget: &Arc<varena::PinnedHostBudget>) -> Result<Option<MockSlot>, ExecError> {
            let Some(res) = budget.try_reserve(bytes) else { return Ok(None); };
            let mut n = self.next.borrow_mut(); let id = *n; *n += 1;
            Ok(Some(MockSlot { id, data: vec![0u8; bytes], _res: res }))
        }
        fn launch(&self, dst: &Self::Dst, off: usize, slot: MockSlot, len: usize, _: u8) -> Result<MockXfer, ExecError> {
            self.log.borrow_mut().push(OpLog::Launch(slot.id, off, len));
            Ok(MockXfer { slot: Some(slot), dst: Arc::clone(dst), off, len, log: Arc::clone(&self.log), done: false })
        }
        fn wait_on(&self, x: &MockXfer, _: u8) -> Result<(), ExecError> { if let Some(s) = &x.slot { self.log.borrow_mut().push(OpLog::Fence(s.id)); } Ok(()) }
        fn wait_reclaim(&self, mut x: MockXfer) -> Result<MockSlot, ExecError> { x.finish(); Ok(x.slot.take().unwrap()) }
        fn try_registered(&mut self, dst: &Self::Dst, off: usize, data: &[u8], _: u8, budget: &Arc<varena::PinnedHostBudget>) -> Result<bool, ExecError> {
            let Some(_r) = budget.try_reserve((data.len() + HOST_PAGE_ALIGN_BYTES - 1) & !(HOST_PAGE_ALIGN_BYTES - 1)) else { return Ok(false); };
            dst.borrow_mut()[off..off + data.len()].copy_from_slice(data);
            self.log.borrow_mut().push(OpLog::ZeroCopy(data.len()));
            Ok(true)
        }
        fn pageable_fallback(&self, dst: &Self::Dst, off: usize, data: &[u8], _: u8) -> Result<(), ExecError> {
            dst.borrow_mut()[off..off + data.len()].copy_from_slice(data);
            self.log.borrow_mut().push(OpLog::Fallback(data.len()));
            Ok(())
        }
    }

    #[test]
    fn pinned_dma_ring_fences_slots_bounds_128mib_cap_and_falls_back_on_budget_decline() {
        let over = PinnedDmaConfig { slot_bytes: 256 << 20, max_total_bytes: 512 << 20, enable_zero_copy_register: true };
        assert_eq!((over.effective_max_total_bytes(), over.effective_slot_bytes()), (MAX_PINNED_DMA_STAGE_BYTES, DEFAULT_PINNED_DMA_SLOT_BYTES));
        let budget = varena::PinnedHostBudget::with_limit(64 * 1024);
        let log = Arc::new(RefCell::new(Vec::new()));
        let cfg = PinnedDmaConfig { slot_bytes: 4096, max_total_bytes: 8192, enable_zero_copy_register: true };
        let mut ring = DmaRingCore::new(MockOps { next: RefCell::new(0), log: Arc::clone(&log) }, Arc::clone(&budget), cfg);
        let raw: Vec<u8> = (0..20 * 1024 + HOST_PAGE_ALIGN_BYTES).map(|i| (i % 251) as u8).collect();
        let align = (HOST_PAGE_ALIGN_BYTES - (raw.as_ptr() as usize % HOST_PAGE_ALIGN_BYTES)) % HOST_PAGE_ALIGN_BYTES;
        let (unaligned, dst) = (&raw[align + 1..align + 1 + 20 * 1024], Arc::new(RefCell::new(vec![0u8; 20 * 1024])));
        let out = ring.upload_bytes(&dst, 0, unaligned, 1, None).unwrap();
        assert_eq!((out.kind, out.pinned_ring_bytes, ring.telemetry.pinned_stage_peak_bytes), (Some(DmaUploadKind::PinnedRing), 20 * 1024, 8192));
        ring.fence_compute(2).unwrap();
        ring.drain().unwrap();
        assert_eq!(*dst.borrow(), unaligned);
        let ops = log.borrow();
        assert_eq!(ops[0..4], [OpLog::Launch(0, 0, 4096), OpLog::Launch(1, 4096, 4096), OpLog::Reclaim(0), OpLog::Launch(0, 8192, 4096)]);
        assert!(ops.contains(&OpLog::Fence(0)));
        drop(ops);
        let (aligned, dst_zc) = (&raw[align..align + 8192], Arc::new(RefCell::new(vec![0u8; 8192])));
        let out_zc = ring.upload_bytes(&dst_zc, 0, aligned, 1, None).unwrap();
        assert_eq!((out_zc.kind, out_zc.zero_copy_bytes), (Some(DmaUploadKind::ZeroCopyRegistered), 8192));
        assert_eq!(*dst_zc.borrow(), aligned);
        drop(ring);
        assert_eq!(budget.used_bytes(), 0);
        let mut fb = DmaRingCore::new(MockOps { next: RefCell::new(0), log: Arc::new(RefCell::new(Vec::new())) }, varena::PinnedHostBudget::with_limit(0), cfg);
        let dst_fb = Arc::new(RefCell::new(vec![0u8; 8192]));
        let out_fb = fb.upload_bytes(&dst_fb, 0, aligned, 1, None).unwrap();
        assert_eq!((out_fb.kind, out_fb.fallback_bytes, fb.telemetry.pinned_stage_peak_bytes), (Some(DmaUploadKind::PageableFallback), 8192, 0));
        assert_eq!(*dst_fb.borrow(), aligned);
    }

    #[test]
    fn stage_prefetch_queue_guards_vram_headroom_preserves_active_pins_and_handles_cancellation() {
        use crate::author::{MemoryWeightResolver, Net};
        use crate::exec::{ExecBackend, ExecTarget, HardwareBudget, LiveBackendConfig, LiveExecBackend, TensorDesc, WeightByteSource, compile_plan_ladder};
        use crate::kernels::SmArch;
        use crate::tensor::DType;
        use crate::v1::engine::Engine;

        let hw = HardwareBudget { usable_vram_bytes: 64 << 20, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        let mut backend = LiveExecBackend::with_config(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 * 1024), LiveBackendConfig::default());
        backend.insert_weight_bytes("model", "active.weight", vec![1u8; 4096]);
        for k in ["next0.weight", "next1.weight", "next2.weight"] { backend.insert_weight_bytes("model", k, vec![2u8; 8192]); }
        let mut r = MemoryWeightResolver::new(); r.insert_f32("model", "active.weight", vec![32, 32]).unwrap();
        let g = Net::record(&[("x", TensorDesc::contiguous(vec![1, 32], DType::F32))], &r, |n, x| n.linear("active", x[0], 32)).unwrap();
        backend.prepare(&g, compile_plan_ladder(&g, ExecTarget::CpuRef, &hw).unwrap().primary().unwrap()).unwrap();
        backend.config_mut().oom_limit_bytes = Some(64 * 1024);
        let mut q = StagePrefetchQueue::new();
        for k in ["next0.weight", "next1.weight", "next2.weight"] { q.enqueue(StagePrefetchItem::new("model", k, 8192)); }
        let rep = backend.prefetch_pinned_weights(&mut q, StagePrefetchPolicy { reserve_margin_bytes: 40 * 1024, max_prefetch_bytes: None }, None);
        assert_eq!((rep.stopped_on_headroom, rep.cancelled, rep.prefetched_items, rep.skipped_items, q.is_empty()), (true, false, 2, 1, true));
        assert_eq!((backend.resident_pinned_weight_count(), backend.prefetched_weight_count(), backend.stats().overlap_prefetch_bytes_total), (1, 2, 16 * 1024));
        backend.config_mut().oom_limit_bytes = None;
        let mut r2 = MemoryWeightResolver::new(); r2.insert_f32("model", "next0.weight", vec![64, 32]).unwrap();
        let g2 = Net::record(&[("x", TensorDesc::contiguous(vec![1, 32], DType::F32))], &r2, |n, x| n.linear("next0", x[0], 64)).unwrap();
        backend.prepare(&g2, compile_plan_ladder(&g2, ExecTarget::CpuRef, &hw).unwrap().primary().unwrap()).unwrap();
        assert_eq!((backend.stats().pinned_bytes_uploaded_last_run, backend.stats().warm_prepare_hits), (0, 1));
        struct CancelAfterFirst(Arc<AtomicBool>);
        impl WeightByteSource for CancelAfterFirst {
            fn load_weight_bytes(&self, _: &str, key: &str) -> Result<Vec<u8>, ExecError> {
                if key == "vae.0" { self.0.store(true, Ordering::Release); }
                Ok(vec![7u8; 1024])
            }
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let mut cb = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        cb.bind_weight_source(Arc::new(CancelAfterFirst(Arc::clone(&cancel))));
        let mut vq = StagePrefetchQueue::new();
        for k in ["vae.0", "vae.1", "vae.2"] { vq.enqueue(StagePrefetchItem::new("vae", k, 1024)); }
        let cr = cb.prefetch_pinned_weights(&mut vq, StagePrefetchPolicy { reserve_margin_bytes: 0, max_prefetch_bytes: None }, Some(&cancel));
        assert_eq!((cr.cancelled, cr.prefetched_items, cr.skipped_items, vq.is_empty()), (true, 1, 2, true));
        assert_eq!((cb.prefetched_weight_count(), cb.stats().overlap_prefetch_bytes_total), (1, 1024));
    }
}
