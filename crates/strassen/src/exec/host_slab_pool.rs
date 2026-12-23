//! Unified persistent pinned host weight slab pool (`HostWeightSlabPool`, `var-051`).
//!
//! Single-authority host-RAM cache for `LiveExecBackend` backed strictly by
//! [`varena::PinnedHostBudget`]:
//! - Keyed by `(checkpoint_digest, component, slab_key, adapter_digest)` so shared blocks,
//!   pinned weights, and baked LoRA overlays deduplicate cleanly across sessions and GPUs without
//!   cross-model collisions.
//! - Materializes block/weight groups via [`SlabAssemblyPlan`]: sorts file spans by
//!   `(file_id, file_offset)`, coalesces contiguous reads, reads through the VFIO-safe
//!   [`DmaBouncePool`], pre-widens BF16/F16 quant scales to F32 once, and pre-zeroes 256-byte
//!   alignment gaps and 512-byte GGML tails once inside a zero-initialized contiguous host slab.
//! - Enforces strict `varena::PinnedHostBudget` accounting and LRU eviction (preferring stale
//!   other-checkpoint slabs first) so host RAM never OOMs and falls back cleanly to streaming
//!   through [`crate::exec::PinnedDmaRing`] whenever budget or live host admission declines.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{ContextHandle, CudaDriver, DeviceBuf, PinnedHostBuf, StreamHandle};
use crate::exec::dma_stage::{CoalescedFileRead, DmaBouncePool, global_dma_bounce_pool};
use crate::exec::executor::ExecError;
use crate::exec::graph::QUANT_PART_ALIGN;
use crate::toolkit::diffusion::bf16_bits_to_f32;
use crate::v1::adapter::f16_bits_to_f32;

/// Maximum tracked access-counter keys before pruning to bound metadata memory.
const MAX_ACCESS_COUNTER_KEYS: usize = 16_384;

/// Canonical identity key for one materialized host weight slab in [`HostWeightSlabPool`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HostSlabKey {
    /// Content digest of the backing checkpoint or versioned weight source.
    pub checkpoint_digest: String,
    /// Component or mounted slot name (e.g. `"transformer"`, `"model"`, `"vae"`).
    pub component: String,
    /// Block/group or individual weight identifier inside the component.
    pub slab_key: String,
    /// 256-bit effective adapter stack digest (`[0u8; 32]` when unadapted).
    pub adapter_digest: [u8; 32],
}

impl HostSlabKey {
    pub fn new(
        checkpoint_digest: impl Into<String>,
        component: impl Into<String>,
        slab_key: impl Into<String>,
        adapter_digest: [u8; 32],
    ) -> Self {
        Self {
            checkpoint_digest: checkpoint_digest.into(),
            component: component.into(),
            slab_key: slab_key.into(),
            adapter_digest,
        }
    }

    /// Build a canonical key for one pinned weight tensor `(slot, scoped_key)`.
    pub fn for_weight(
        checkpoint_digest: impl Into<String>,
        component: impl Into<String>,
        slot: &str,
        scoped_key: &str,
        adapter_digest: [u8; 32],
    ) -> Self {
        Self::new(
            checkpoint_digest,
            component,
            format!("w:{slot}:{scoped_key}"),
            adapter_digest,
        )
    }

    /// Build a canonical key for one streamed block or logical weight group.
    pub fn for_block_group(
        checkpoint_digest: impl Into<String>,
        component: impl Into<String>,
        group_id: impl AsRef<str>,
        adapter_digest: [u8; 32],
    ) -> Self {
        Self::new(
            checkpoint_digest,
            component,
            format!("blk:{}", group_id.as_ref()),
            adapter_digest,
        )
    }
}

/// Configuration for [`HostWeightSlabPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostSlabPoolConfig {
    /// Optional pool-local byte ceiling (still strictly bounded by [`varena::PinnedHostBudget`]).
    /// `None` permits using up to the full `PinnedHostBudget` limit.
    pub max_bytes: Option<usize>,
    /// Minimum prior fills (`prev_fills`) before promoting a streaming block slab into persistent
    /// host RAM (`1` avoids cold-pass `cuMemHostAlloc` stalls and promotes on first refill;
    /// `0` promotes immediately on first fill).
    pub promote_after_fills: u64,
    /// Whether to check live OS `MemAvailable` / cgroup headroom via
    /// [`varena::live_host_admission_allows`] before allocating new slabs.
    pub enforce_live_admission: bool,
}

impl Default for HostSlabPoolConfig {
    fn default() -> Self {
        Self {
            max_bytes: None,
            promote_after_fills: 1,
            enforce_live_admission: true,
        }
    }
}

/// Observability counters for [`HostWeightSlabPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostSlabPoolStats {
    pub entries: usize,
    pub resident_bytes: usize,
    pub pinned_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
    pub demote_captures: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    pub budget_declines: u64,
    pub coalesced_file_reads: u64,
    pub raw_file_spans: u64,
    pub widened_scales_cached: u64,
}

/// Source scalar dtype for quantization scale widening into canonical FP32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScaleSrcDtype {
    F32,
    Bf16,
    F16,
}

/// Widen a contiguous FP32/BF16/FP16 quantization scale payload into canonical little-endian FP32.
pub fn widen_scale_slice_to_f32(
    src: &[u8],
    src_dtype: ScaleSrcDtype,
    dst: &mut [u8],
    ctx: &str,
) -> Result<(), ExecError> {
    match src_dtype {
        ScaleSrcDtype::F32 => {
            if src.len() != dst.len() {
                return Err(ExecError::ByteLengthMismatch {
                    context: format!("{ctx}(scale:f32)"),
                    expected: dst.len(),
                    actual: src.len(),
                });
            }
            dst.copy_from_slice(src);
            Ok(())
        }
        ScaleSrcDtype::Bf16 | ScaleSrcDtype::F16 => {
            if !dst.len().is_multiple_of(4)
                || !src.len().is_multiple_of(2)
                || src.len().saturating_mul(2) != dst.len()
            {
                return Err(ExecError::ByteLengthMismatch {
                    context: format!("{ctx}(scale:{src_dtype:?})"),
                    expected: dst.len() / 2,
                    actual: src.len(),
                });
            }
            let (src_chunks, _) = src.as_chunks::<2>();
            let (dst_chunks, _) = dst.as_chunks_mut::<4>();
            for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
                let bits = u16::from_le_bytes(*s);
                let val = match src_dtype {
                    ScaleSrcDtype::Bf16 => bf16_bits_to_f32(bits),
                    ScaleSrcDtype::F16 => f16_bits_to_f32(bits),
                    ScaleSrcDtype::F32 => unreachable!(),
                };
                *d = val.to_le_bytes();
            }
            Ok(())
        }
    }
}

/// One segment inside a tensor packed into a [`SlabAssemblyPlan`].
pub enum SlabInputPart {
    /// Direct byte range inside an open checkpoint chunk or shard file.
    FileSlice {
        file: Arc<File>,
        offset: u64,
        length: usize,
    },
    /// Owned inline bytes (e.g. host-generated constants or small overrides).
    Inline(Vec<u8>),
    /// Shared immutable inline bytes (e.g. already-widened scale cache entry).
    SharedInline(Arc<Vec<u8>>),
    /// Zero-copy shared read-only byte source (e.g. baked LoRA weight in `BakedWeightCache`).
    ReadonlyArc(Arc<dyn AsRef<[u8]> + Send + Sync>),
    /// Quantization scale on disk to be widened once to FP32 during slab materialization.
    WidenedScale {
        file: Arc<File>,
        offset: u64,
        raw_len: usize,
        src_dtype: ScaleSrcDtype,
        dst_len: usize,
    },
    /// Zero-filled alignment padding between packed parts (free inside a zeroed slab).
    ZeroPad(usize),
}

impl fmt::Debug for SlabInputPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileSlice { offset, length, .. } => f
                .debug_struct("FileSlice")
                .field("offset", offset)
                .field("length", length)
                .finish(),
            Self::Inline(v) => f.debug_tuple("Inline").field(&v.len()).finish(),
            Self::SharedInline(v) => f.debug_tuple("SharedInline").field(&v.len()).finish(),
            Self::ReadonlyArc(a) => f
                .debug_tuple("ReadonlyArc")
                .field(&(**a).as_ref().len())
                .finish(),
            Self::WidenedScale {
                offset,
                raw_len,
                src_dtype,
                dst_len,
                ..
            } => f
                .debug_struct("WidenedScale")
                .field("offset", offset)
                .field("raw_len", raw_len)
                .field("src_dtype", src_dtype)
                .field("dst_len", dst_len)
                .finish(),
            Self::ZeroPad(n) => f.debug_tuple("ZeroPad").field(n).finish(),
        }
    }
}

impl SlabInputPart {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::FileSlice { length, .. } => *length,
            Self::Inline(v) => v.len(),
            Self::SharedInline(v) => v.len(),
            Self::ReadonlyArc(a) => (**a).as_ref().len(),
            Self::WidenedScale { dst_len, .. } => *dst_len,
            Self::ZeroPad(n) => *n,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One logical weight tensor scheduled into a contiguous block slab.
#[derive(Debug)]
pub struct SlabTensorInput {
    pub slot: String,
    pub key: String,
    pub expected_bytes: usize,
    pub extra_zero_tail: usize,
    pub parts: Vec<SlabInputPart>,
}

enum InlinePatchData {
    Owned(Vec<u8>),
    Shared(Arc<Vec<u8>>),
    Readonly(Arc<dyn AsRef<[u8]> + Send + Sync>),
}

impl InlinePatchData {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Shared(v) => v.as_slice(),
            Self::Readonly(a) => (**a).as_ref(),
        }
    }
}

struct InlinePatchOp {
    dst_offset: usize,
    data: InlinePatchData,
}

struct ScaleWidenOp {
    file: Arc<File>,
    file_offset: u64,
    raw_len: usize,
    src_dtype: ScaleSrcDtype,
    dst_offset: usize,
    dst_len: usize,
    context: String,
}

/// Deterministic, offset-sorted, coalesced materialization plan for one contiguous host slab.
///
/// Built from one or more [`SlabTensorInput`]s packed at `align_bytes` (default `256` bytes),
/// coalescing contiguous `(file, file_offset, dst_offset)` reads while leaving 256-byte gaps,
/// `ZeroPad` spans, and 512-byte GGML tails zero-initialized with zero extra allocations.
pub struct SlabAssemblyPlan {
    total_bytes: usize,
    tensor_offsets: BTreeMap<(String, String), (usize, usize)>,
    raw_span_count: usize,
    coalesced_reads: Vec<CoalescedFileRead>,
    inline_patches: Vec<InlinePatchOp>,
    scale_widens: Vec<ScaleWidenOp>,
    zero_pad_bytes: usize,
}

impl SlabAssemblyPlan {
    /// Build a coalesced assembly plan packing `tensors` at `align_bytes` alignment (typically
    /// [`QUANT_PART_ALIGN`] = 256 B).
    pub fn build(tensors: Vec<SlabTensorInput>, align_bytes: usize) -> Result<Self, ExecError> {
        let align = align_bytes.max(1);
        let mut cursor = 0usize;
        let mut tensor_offsets = BTreeMap::new();
        let mut raw_reads: Vec<(usize, Arc<File>, u64, usize, usize)> = Vec::new();
        let mut inline_patches = Vec::new();
        let mut scale_widens = Vec::new();
        let mut zero_pad_bytes = 0usize;

        for tensor in tensors {
            let aligned = cursor.checked_next_multiple_of(align).ok_or_else(|| {
                ExecError::Backend {
                    context: "host_slab_plan".to_owned(),
                    detail: "slab alignment offset overflow".to_owned(),
                }
            })?;
            zero_pad_bytes = zero_pad_bytes.saturating_add(aligned - cursor);
            cursor = aligned;

            let tensor_start = cursor;
            let mut part_cursor = tensor_start;
            for part in tensor.parts {
                match part {
                    SlabInputPart::FileSlice {
                        file,
                        offset,
                        length,
                    } => {
                        if length > 0 {
                            let file_id = Arc::as_ptr(&file) as usize;
                            raw_reads.push((file_id, file, offset, part_cursor, length));
                            part_cursor = part_cursor.checked_add(length).ok_or_else(|| {
                                ExecError::Backend {
                                    context: "host_slab_plan".to_owned(),
                                    detail: "file slice offset overflow".to_owned(),
                                }
                            })?;
                        }
                    }
                    SlabInputPart::Inline(v) => {
                        let len = v.len();
                        if len > 0 {
                            inline_patches.push(InlinePatchOp {
                                dst_offset: part_cursor,
                                data: InlinePatchData::Owned(v),
                            });
                            part_cursor = part_cursor.checked_add(len).ok_or_else(|| {
                                ExecError::Backend {
                                    context: "host_slab_plan".to_owned(),
                                    detail: "inline patch offset overflow".to_owned(),
                                }
                            })?;
                        }
                    }
                    SlabInputPart::SharedInline(v) => {
                        let len = v.len();
                        if len > 0 {
                            inline_patches.push(InlinePatchOp {
                                dst_offset: part_cursor,
                                data: InlinePatchData::Shared(v),
                            });
                            part_cursor = part_cursor.checked_add(len).ok_or_else(|| {
                                ExecError::Backend {
                                    context: "host_slab_plan".to_owned(),
                                    detail: "shared inline patch offset overflow".to_owned(),
                                }
                            })?;
                        }
                    }
                    SlabInputPart::ReadonlyArc(a) => {
                        let len = (*a).as_ref().len();
                        if len > 0 {
                            inline_patches.push(InlinePatchOp {
                                dst_offset: part_cursor,
                                data: InlinePatchData::Readonly(a),
                            });
                            part_cursor = part_cursor.checked_add(len).ok_or_else(|| {
                                ExecError::Backend {
                                    context: "host_slab_plan".to_owned(),
                                    detail: "readonly patch offset overflow".to_owned(),
                                }
                            })?;
                        }
                    }
                    SlabInputPart::WidenedScale {
                        file,
                        offset,
                        raw_len,
                        src_dtype,
                        dst_len,
                    } => {
                        if dst_len > 0 {
                            scale_widens.push(ScaleWidenOp {
                                file,
                                file_offset: offset,
                                raw_len,
                                src_dtype,
                                dst_offset: part_cursor,
                                dst_len,
                                context: format!("{}:{}", tensor.slot, tensor.key),
                            });
                            part_cursor = part_cursor.checked_add(dst_len).ok_or_else(|| {
                                ExecError::Backend {
                                    context: "host_slab_plan".to_owned(),
                                    detail: "widened scale offset overflow".to_owned(),
                                }
                            })?;
                        }
                    }
                    SlabInputPart::ZeroPad(n) => {
                        if n > 0 {
                            zero_pad_bytes = zero_pad_bytes.saturating_add(n);
                            part_cursor = part_cursor.checked_add(n).ok_or_else(|| {
                                ExecError::Backend {
                                    context: "host_slab_plan".to_owned(),
                                    detail: "zero pad offset overflow".to_owned(),
                                }
                            })?;
                        }
                    }
                }
            }

            let actual_bytes = part_cursor - tensor_start;
            if actual_bytes != tensor.expected_bytes {
                return Err(ExecError::ByteLengthMismatch {
                    context: format!("host_slab_plan({}:{})", tensor.slot, tensor.key),
                    expected: tensor.expected_bytes,
                    actual: actual_bytes,
                });
            }
            tensor_offsets.insert((tensor.slot, tensor.key), (tensor_start, actual_bytes));
            zero_pad_bytes = zero_pad_bytes.saturating_add(tensor.extra_zero_tail);
            cursor = part_cursor
                .checked_add(tensor.extra_zero_tail)
                .ok_or_else(|| ExecError::Backend {
                    context: "host_slab_plan".to_owned(),
                    detail: "extra tail offset overflow".to_owned(),
                })?;
        }

        let raw_span_count = raw_reads.len();
        // Sort by `(file_id, file_offset, dst_offset)` for sequential NVMe access and span coalescing.
        raw_reads.sort_by_key(|(fid, _, foff, doff, _)| (*fid, *foff, *doff));

        let mut coalesced_reads: Vec<CoalescedFileRead> = Vec::with_capacity(raw_reads.len());
        for (_, file, file_offset, dst_offset, len) in raw_reads {
            let can_merge = coalesced_reads.last().is_some_and(|prev| {
                Arc::ptr_eq(&prev.file, &file)
                    && prev.file_offset.checked_add(prev.len as u64) == Some(file_offset)
                    && prev.dst_offset.checked_add(prev.len) == Some(dst_offset)
            });
            if can_merge {
                let prev = coalesced_reads.last_mut().expect("last exists");
                prev.len = prev.len.checked_add(len).ok_or_else(|| ExecError::Backend {
                    context: "host_slab_plan".to_owned(),
                    detail: "coalesced file span length overflow".to_owned(),
                })?;
            } else {
                coalesced_reads.push(CoalescedFileRead {
                    file,
                    file_offset,
                    dst_offset,
                    len,
                });
            }
        }

        Ok(Self {
            total_bytes: cursor,
            tensor_offsets,
            raw_span_count,
            coalesced_reads,
            inline_patches,
            scale_widens,
            zero_pad_bytes,
        })
    }

    /// Build using Strassen's canonical 256-byte alignment ([`QUANT_PART_ALIGN`]).
    pub fn build_aligned(tensors: Vec<SlabTensorInput>) -> Result<Self, ExecError> {
        Self::build(tensors, QUANT_PART_ALIGN as usize)
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn tensor_offsets(&self) -> &BTreeMap<(String, String), (usize, usize)> {
        &self.tensor_offsets
    }

    #[inline]
    pub fn raw_span_count(&self) -> usize {
        self.raw_span_count
    }

    #[inline]
    pub fn coalesced_read_count(&self) -> usize {
        self.coalesced_reads.len()
    }

    #[inline]
    pub fn coalesced_reads(&self) -> &[CoalescedFileRead] {
        &self.coalesced_reads
    }

    #[inline]
    pub fn widened_scale_count(&self) -> usize {
        self.scale_widens.len()
    }

    #[inline]
    pub fn zero_pad_bytes(&self) -> usize {
        self.zero_pad_bytes
    }

    /// Materialize this plan into a pre-zeroed `dst` slice (`dst.len() >= self.total_bytes`)
    /// using the VFIO-safe [`DmaBouncePool`].
    pub fn materialize_into(
        &self,
        dst: &mut [u8],
        bounce_pool: &DmaBouncePool,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), ExecError> {
        if dst.len() < self.total_bytes {
            return Err(ExecError::ByteLengthMismatch {
                context: "host_slab_materialize".to_owned(),
                expected: self.total_bytes,
                actual: dst.len(),
            });
        }
        if self.total_bytes == 0 {
            return Ok(());
        }
        let target = &mut dst[..self.total_bytes];
        if !self.coalesced_reads.is_empty() {
            bounce_pool.read_coalesced_spans_via_bounce(&self.coalesced_reads, target, cancel)?;
        }
        for patch in &self.inline_patches {
            super::cancel::check()?;
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(ExecError::Cancelled);
            }
            let slice = patch.data.as_slice();
            target[patch.dst_offset..patch.dst_offset + slice.len()].copy_from_slice(slice);
        }
        for op in &self.scale_widens {
            super::cancel::check()?;
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(ExecError::Cancelled);
            }
            let mut raw = vec![0u8; op.raw_len];
            bounce_pool.read_arc_file_exact_via_bounce(
                &op.file,
                op.file_offset,
                &mut raw,
                cancel,
            )?;
            widen_scale_slice_to_f32(
                &raw,
                op.src_dtype,
                &mut target[op.dst_offset..op.dst_offset + op.dst_len],
                &op.context,
            )?;
        }
        Ok(())
    }
}

enum HostSlabBacking {
    #[cfg(feature = "cuda")]
    CudaPinned(PinnedHostBuf),
    HostBudgeted {
        bytes: Vec<u8>,
        _reservation: varena::PinnedHostReservation,
    },
}

impl HostSlabBacking {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(feature = "cuda")]
            Self::CudaPinned(buf) => buf.as_slice(),
            Self::HostBudgeted { bytes, .. } => bytes.as_slice(),
        }
    }

    #[inline]
    fn is_cuda_pinned(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::CudaPinned(_) => true,
            Self::HostBudgeted { .. } => false,
        }
    }
}

/// One immutable materialized weight slab retained in [`HostWeightSlabPool`].
///
/// Backed by portable page-locked [`PinnedHostBuf`] (`CU_MEMHOSTALLOC_PORTABLE`) on CUDA or a
/// `varena::PinnedHostBudget`-charged byte buffer on CPU. Dropping the last [`Arc`] automatically
/// releases the host memory and credits exact bytes back to `varena::PinnedHostBudget`.
pub struct HostWeightSlab {
    key: HostSlabKey,
    backing: HostSlabBacking,
    byte_len: usize,
    tensor_offsets: BTreeMap<(String, String), (usize, usize)>,
}

impl HostWeightSlab {
    #[inline]
    pub fn key(&self) -> &HostSlabKey {
        &self.key
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub fn is_cuda_pinned(&self) -> bool {
        self.backing.is_cuda_pinned()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.backing.as_slice()[..self.byte_len]
    }

    #[inline]
    pub fn tensor_offsets(&self) -> &BTreeMap<(String, String), (usize, usize)> {
        &self.tensor_offsets
    }

    /// Borrow the exact byte slice of tensor `(slot, key)` inside this contiguous slab.
    pub fn tensor_slice(&self, slot: &str, key: &str) -> Option<&[u8]> {
        let &(off, len) = self.tensor_offsets.get(&(slot.to_owned(), key.to_owned()))?;
        self.as_slice().get(off..off + len)
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub(crate) fn cuda_pinned_buf(&self) -> Option<&PinnedHostBuf> {
        match &self.backing {
            HostSlabBacking::CudaPinned(buf) => Some(buf),
            HostSlabBacking::HostBudgeted { .. } => None,
        }
    }
}

struct SlabEntry {
    slab: Arc<HostWeightSlab>,
    lru_seq: u64,
    bytes: usize,
    is_pinned: bool,
}

struct PoolInner {
    entries: HashMap<HostSlabKey, SlabEntry>,
    lru: BTreeMap<u64, HostSlabKey>,
    access_counts: HashMap<HostSlabKey, u64>,
    next_seq: u64,
    stats: HostSlabPoolStats,
}

impl PoolInner {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            access_counts: HashMap::new(),
            next_seq: 1,
            stats: HostSlabPoolStats::default(),
        }
    }

    #[inline]
    fn next_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        seq
    }

    fn touch(&mut self, key: &HostSlabKey) -> Option<Arc<HostWeightSlab>> {
        let new_seq = self.next_seq();
        let entry = self.entries.get_mut(key)?;
        self.lru.remove(&entry.lru_seq);
        entry.lru_seq = new_seq;
        self.lru.insert(new_seq, key.clone());
        Some(Arc::clone(&entry.slab))
    }

    fn remove_key(&mut self, key: &HostSlabKey) -> Option<SlabEntry> {
        let removed = self.entries.remove(key)?;
        self.lru.remove(&removed.lru_seq);
        self.stats.entries = self.entries.len();
        self.stats.resident_bytes = self.stats.resident_bytes.saturating_sub(removed.bytes);
        if removed.is_pinned {
            self.stats.pinned_bytes = self.stats.pinned_bytes.saturating_sub(removed.bytes);
        }
        Some(removed)
    }

    /// Pop the coldest evictable (`Arc::strong_count == 1`) slab, preferring slabs belonging to
    /// other checkpoints before evicting slabs from `protected_checkpoint`.
    fn pop_coldest_evictable(&mut self, protected_checkpoint: Option<&str>) -> Option<SlabEntry> {
        let mut fallback_key: Option<HostSlabKey> = None;
        let mut preferred_key: Option<HostSlabKey> = None;
        for key in self.lru.values() {
            let Some(entry) = self.entries.get(key) else {
                continue;
            };
            if Arc::strong_count(&entry.slab) != 1 {
                continue;
            }
            if let Some(protected) = protected_checkpoint
                && key.checkpoint_digest == protected
            {
                if fallback_key.is_none() {
                    fallback_key = Some(key.clone());
                }
                continue;
            }
            preferred_key = Some(key.clone());
            break;
        }
        let victim_key = preferred_key.or(fallback_key)?;
        let removed = self.remove_key(&victim_key)?;
        self.stats.evictions = self.stats.evictions.saturating_add(1);
        self.stats.evicted_bytes = self.stats.evicted_bytes.saturating_add(removed.bytes as u64);
        Some(removed)
    }
}

/// Unified persistent host-RAM slab pool backed by [`varena::PinnedHostBudget`] and LRU eviction.
pub struct HostWeightSlabPool {
    budget: Arc<varena::PinnedHostBudget>,
    config: HostSlabPoolConfig,
    bounce_pool: Arc<DmaBouncePool>,
    inner: Mutex<PoolInner>,
}

impl Default for HostWeightSlabPool {
    fn default() -> Self {
        Self::with_budget(
            Arc::clone(varena::global_pinned_host_budget()),
            HostSlabPoolConfig::default(),
        )
    }
}

impl HostWeightSlabPool {
    pub fn with_budget(
        budget: Arc<varena::PinnedHostBudget>,
        config: HostSlabPoolConfig,
    ) -> Self {
        Self::with_budget_and_bounce_pool(budget, config, global_dma_bounce_pool())
    }

    pub fn with_budget_and_bounce_pool(
        budget: Arc<varena::PinnedHostBudget>,
        config: HostSlabPoolConfig,
        bounce_pool: Arc<DmaBouncePool>,
    ) -> Self {
        Self {
            budget,
            config,
            bounce_pool,
            inner: Mutex::new(PoolInner::new()),
        }
    }

    #[inline]
    pub fn budget(&self) -> &Arc<varena::PinnedHostBudget> {
        &self.budget
    }

    #[inline]
    pub fn config(&self) -> HostSlabPoolConfig {
        self.config
    }

    #[inline]
    pub fn bounce_pool(&self) -> &Arc<DmaBouncePool> {
        &self.bounce_pool
    }

    pub fn stats(&self) -> HostSlabPoolStats {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).stats
    }

    /// Effective byte ceiling combining `self.budget.limit_bytes()` and optional `config.max_bytes`.
    #[inline]
    pub fn effective_limit_bytes(&self) -> usize {
        let budget_limit = self.budget.limit_bytes();
        self.config
            .max_bytes
            .map_or(budget_limit, |cap| cap.min(budget_limit))
    }

    /// Approximate remaining bytes available before LRU eviction or budget exhaustion.
    pub fn remaining_capacity_bytes(&self) -> usize {
        let budget_rem = self.budget.remaining_bytes();
        if let Some(cap) = self.config.max_bytes {
            let used = self
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .stats
                .resident_bytes;
            budget_rem.min(cap.saturating_sub(used))
        } else {
            budget_rem
        }
    }

    /// Look up `key`, touching LRU on hit and updating hit/miss telemetry.
    pub fn get(&self, key: &HostSlabKey) -> Option<Arc<HostWeightSlab>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slab) = inner.touch(key) {
            inner.stats.hits = inner.stats.hits.saturating_add(1);
            Some(slab)
        } else {
            inner.stats.misses = inner.stats.misses.saturating_add(1);
            None
        }
    }

    /// Touch and return `key` if already cached without mutating hit/miss telemetry.
    fn get_existing_touch(&self, key: &HostSlabKey) -> Option<Arc<HostWeightSlab>> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .touch(key)
    }

    /// Record a streaming miss for `key` and return `(prev_fills, should_promote)`.
    pub fn record_miss_and_should_promote(&self, key: &HostSlabKey) -> (u64, bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.access_counts.len() >= MAX_ACCESS_COUNTER_KEYS
            && !inner.access_counts.contains_key(key)
        {
            inner.access_counts.clear();
        }
        let count = inner.access_counts.entry(key.clone()).or_insert(0);
        let prev = *count;
        *count = count.saturating_add(1);
        (prev, prev >= self.config.promote_after_fills)
    }

    /// Evict coldest idle slabs (dropping their backing memory strictly outside the mutex) until
    /// `needed_bytes` fits within `config.max_bytes`, `varena::PinnedHostBudget`, and (when
    /// enabled) live OS host admission.
    fn ensure_room_for(&self, needed_bytes: usize, protected_checkpoint: Option<&str>) -> bool {
        if needed_bytes == 0 {
            return true;
        }
        if needed_bytes > self.effective_limit_bytes() {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.stats.budget_declines = inner.stats.budget_declines.saturating_add(1);
            return false;
        }

        loop {
            let victim = {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                let under_pool_cap = self.config.max_bytes.is_none_or(|cap| {
                    inner.stats.resident_bytes.saturating_add(needed_bytes) <= cap
                });
                let under_budget = self.budget.remaining_bytes() >= needed_bytes;
                let admitted = !self.config.enforce_live_admission
                    || varena::live_host_admission_allows(needed_bytes);
                if under_pool_cap && under_budget && admitted {
                    return true;
                }
                match inner.pop_coldest_evictable(protected_checkpoint) {
                    Some(v) => v,
                    None => {
                        inner.stats.budget_declines =
                            inner.stats.budget_declines.saturating_add(1);
                        return false;
                    }
                }
            };
            // Drop victim OUTSIDE `self.inner` lock so `cuMemFreeHost` / budget credit never
            // executes while holding the pool mutex.
            drop(victim);
        }
    }

    fn reserve_host_budget(&self, bytes: usize) -> Option<varena::PinnedHostReservation> {
        if self.config.enforce_live_admission {
            self.budget.try_reserve_live(bytes)
        } else {
            self.budget.try_reserve(bytes)
        }
    }

    fn insert_materialized(
        &self,
        slab: Arc<HostWeightSlab>,
        plan: Option<&SlabAssemblyPlan>,
        is_demote_capture: bool,
    ) -> Arc<HostWeightSlab> {
        let key = slab.key.clone();
        let bytes = slab.byte_len;
        let is_pinned = slab.is_cuda_pinned();
        let (result, displaced) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = inner.touch(&key) {
                (existing, Some(slab))
            } else {
                let seq = inner.next_seq();
                inner.lru.insert(seq, key.clone());
                inner.entries.insert(
                    key,
                    SlabEntry {
                        slab: Arc::clone(&slab),
                        lru_seq: seq,
                        bytes,
                        is_pinned,
                    },
                );
                inner.stats.entries = inner.entries.len();
                inner.stats.resident_bytes = inner.stats.resident_bytes.saturating_add(bytes);
                if is_pinned {
                    inner.stats.pinned_bytes = inner.stats.pinned_bytes.saturating_add(bytes);
                }
                if is_demote_capture {
                    inner.stats.demote_captures = inner.stats.demote_captures.saturating_add(1);
                } else {
                    inner.stats.promotions = inner.stats.promotions.saturating_add(1);
                }
                if let Some(p) = plan {
                    inner.stats.coalesced_file_reads = inner
                        .stats
                        .coalesced_file_reads
                        .saturating_add(p.coalesced_read_count() as u64);
                    inner.stats.raw_file_spans = inner
                        .stats
                        .raw_file_spans
                        .saturating_add(p.raw_span_count() as u64);
                    inner.stats.widened_scales_cached = inner
                        .stats
                        .widened_scales_cached
                        .saturating_add(p.widened_scale_count() as u64);
                }
                (slab, None)
            }
        };
        drop(displaced);
        result
    }

    /// Materialize `plan` into a budget-tracked host slab (`HostBudgeted` backing) and insert it
    /// into this pool, LRU-evicting colder slabs if necessary. Returns `Ok(None)` when `plan` is
    /// empty or does not fit within [`varena::PinnedHostBudget`].
    pub fn try_materialize_host(
        &self,
        key: HostSlabKey,
        plan: &SlabAssemblyPlan,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Arc<HostWeightSlab>>, ExecError> {
        if let Some(hit) = self.get_existing_touch(&key) {
            return Ok(Some(hit));
        }
        let total = plan.total_bytes();
        if total == 0 {
            return Ok(None);
        }
        let mut reservation = None;
        for _ in 0..2 {
            if !self.ensure_room_for(total, Some(&key.checkpoint_digest)) {
                return Ok(None);
            }
            if let Some(res) = self.reserve_host_budget(total) {
                reservation = Some(res);
                break;
            }
        }
        let Some(res) = reservation else {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.stats.budget_declines = inner.stats.budget_declines.saturating_add(1);
            return Ok(None);
        };
        let mut bytes = vec![0u8; total];
        plan.materialize_into(&mut bytes, &self.bounce_pool, cancel)?;
        let slab = Arc::new(HostWeightSlab {
            key,
            backing: HostSlabBacking::HostBudgeted {
                bytes,
                _reservation: res,
            },
            byte_len: total,
            tensor_offsets: plan.tensor_offsets().clone(),
        });
        Ok(Some(self.insert_materialized(slab, Some(plan), false)))
    }

    /// Materialize `plan` directly into a portable page-locked [`PinnedHostBuf`] (`cuMemHostAlloc`)
    /// tracked under [`varena::PinnedHostBudget`] and insert it into this pool.
    ///
    /// Returns `Ok(None)` without error when `PinnedHostBudget` or live OS host admission declines
    /// so callers degrade cleanly to streaming through [`crate::exec::PinnedDmaRing`].
    #[cfg(feature = "cuda")]
    pub fn try_materialize_cuda(
        &self,
        key: HostSlabKey,
        plan: &SlabAssemblyPlan,
        driver: Arc<CudaDriver>,
        context: ContextHandle,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Arc<HostWeightSlab>>, ExecError> {
        if let Some(hit) = self.get_existing_touch(&key) {
            return Ok(Some(hit));
        }
        let total = plan.total_bytes();
        if total == 0 {
            return Ok(None);
        }
        let mut pinned_opt = None;
        for _ in 0..2 {
            if !self.ensure_room_for(total, Some(&key.checkpoint_digest)) {
                return Ok(None);
            }
            let _ctx = driver.push_context(context).map_err(|e| ExecError::Backend {
                context: "host_slab_cuda_ctx".to_owned(),
                detail: e.to_string(),
            })?;
            match PinnedHostBuf::try_alloc_zeroed_budgeted(
                Arc::clone(&driver),
                total,
                &self.budget,
            ) {
                Ok(Some(buf)) => {
                    pinned_opt = Some(buf);
                    break;
                }
                Ok(None) => continue,
                Err(e) => {
                    return Err(ExecError::Backend {
                        context: "host_slab_cuda_alloc".to_owned(),
                        detail: e.to_string(),
                    });
                }
            }
        }
        let Some(mut pinned) = pinned_opt else {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.stats.budget_declines = inner.stats.budget_declines.saturating_add(1);
            return Ok(None);
        };
        // Materialize strictly via VFIO-safe bounce pool (NEVER direct `pread` into `pinned`!).
        plan.materialize_into(pinned.as_mut_slice(), &self.bounce_pool, cancel)?;
        let slab = Arc::new(HostWeightSlab {
            key,
            backing: HostSlabBacking::CudaPinned(pinned),
            byte_len: total,
            tensor_offsets: plan.tensor_offsets().clone(),
        });
        Ok(Some(self.insert_materialized(slab, Some(plan), false)))
    }

    /// Capture an already-resident GPU [`DeviceBuf`] slice into page-locked host RAM via PCIe D2H
    /// during `demote()` (`WarmResidency::HostRam`), returning `(slab, newly_captured)` or `None`
    /// if host budget declined.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_capture_from_device(
        &self,
        key: HostSlabKey,
        src: &DeviceBuf,
        src_offset: usize,
        byte_len: usize,
        tensor_offsets: BTreeMap<(String, String), (usize, usize)>,
        driver: Arc<CudaDriver>,
        context: ContextHandle,
        copy_stream: StreamHandle,
    ) -> Result<Option<(Arc<HostWeightSlab>, bool)>, ExecError> {
        if let Some(existing) = self.get_existing_touch(&key) {
            return Ok(Some((existing, false)));
        }
        if byte_len == 0 {
            return Ok(None);
        }
        let mut pinned_opt = None;
        for _ in 0..2 {
            if !self.ensure_room_for(byte_len, Some(&key.checkpoint_digest)) {
                return Ok(None);
            }
            let _ctx = driver.push_context(context).map_err(|e| ExecError::Backend {
                context: "host_slab_d2h_ctx".to_owned(),
                detail: e.to_string(),
            })?;
            match PinnedHostBuf::try_alloc_zeroed_budgeted(
                Arc::clone(&driver),
                byte_len,
                &self.budget,
            ) {
                Ok(Some(buf)) => {
                    pinned_opt = Some(buf);
                    break;
                }
                Ok(None) => continue,
                Err(e) => {
                    return Err(ExecError::Backend {
                        context: "host_slab_d2h_alloc".to_owned(),
                        detail: e.to_string(),
                    });
                }
            }
        }
        let Some(mut pinned) = pinned_opt else {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.stats.budget_declines = inner.stats.budget_declines.saturating_add(1);
            return Ok(None);
        };
        {
            let _ctx = driver.push_context(context).map_err(|e| ExecError::Backend {
                context: "host_slab_d2h_copy_ctx".to_owned(),
                detail: e.to_string(),
            })?;
            src.download_at_to_pinned_sync(src_offset, &mut pinned, byte_len, copy_stream)
                .map_err(|e| ExecError::Backend {
                    context: "host_slab_d2h_copy".to_owned(),
                    detail: e.to_string(),
                })?;
        }
        let slab = Arc::new(HostWeightSlab {
            key,
            backing: HostSlabBacking::CudaPinned(pinned),
            byte_len,
            tensor_offsets,
        });
        Ok(Some((self.insert_materialized(slab, None, true), true)))
    }

    /// Capture host-resident weight bytes into this pool during CPU `demote()` / tests using the
    /// exact same [`varena::PinnedHostBudget`] + LRU eviction rules as [`Self::try_capture_from_device`].
    pub fn try_capture_host_bytes(
        &self,
        key: HostSlabKey,
        data: &[u8],
        tensor_offsets: BTreeMap<(String, String), (usize, usize)>,
    ) -> Option<(Arc<HostWeightSlab>, bool)> {
        if let Some(existing) = self.get_existing_touch(&key) {
            return Some((existing, false));
        }
        let byte_len = data.len();
        if byte_len == 0 {
            return None;
        }
        let mut reservation = None;
        for _ in 0..2 {
            if !self.ensure_room_for(byte_len, Some(&key.checkpoint_digest)) {
                return None;
            }
            if let Some(res) = self.reserve_host_budget(byte_len) {
                reservation = Some(res);
                break;
            }
        }
        let Some(res) = reservation else {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.stats.budget_declines = inner.stats.budget_declines.saturating_add(1);
            return None;
        };
        let slab = Arc::new(HostWeightSlab {
            key,
            backing: HostSlabBacking::HostBudgeted {
                bytes: data.to_vec(),
                _reservation: res,
            },
            byte_len,
            tensor_offsets,
        });
        Some((self.insert_materialized(slab, None, true), true))
    }

    /// Evict coldest idle slabs until at least `target_bytes` have been released (returns exact
    /// bytes freed). Slabs actively borrowed by in-flight transfers (`Arc::strong_count > 1`) are
    /// never evicted mid-transfer.
    pub fn evict_to_free_bytes(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        let mut freed = 0usize;
        let mut dropped = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            while freed < target_bytes {
                let Some(victim) = inner.pop_coldest_evictable(None) else {
                    break;
                };
                freed = freed.saturating_add(victim.bytes);
                dropped.push(victim);
            }
        }
        drop(dropped);
        freed
    }

    /// Remove all cached slabs belonging to `checkpoint_digest` (returns bytes removed).
    pub fn invalidate_checkpoint(&self, checkpoint_digest: &str) -> usize {
        let mut removed_entries = Vec::new();
        let mut freed = 0usize;
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<HostSlabKey> = inner
                .entries
                .keys()
                .filter(|k| k.checkpoint_digest == checkpoint_digest)
                .cloned()
                .collect();
            for k in keys {
                if let Some(entry) = inner.remove_key(&k) {
                    freed = freed.saturating_add(entry.bytes);
                    removed_entries.push(entry);
                }
            }
            inner
                .access_counts
                .retain(|k, _| k.checkpoint_digest != checkpoint_digest);
        }
        drop(removed_entries);
        freed
    }

    /// Remove all cached slabs matching `(checkpoint_digest, component)` (returns bytes removed).
    pub fn invalidate_component(&self, checkpoint_digest: &str, component: &str) -> usize {
        let mut removed_entries = Vec::new();
        let mut freed = 0usize;
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<HostSlabKey> = inner
                .entries
                .keys()
                .filter(|k| k.checkpoint_digest == checkpoint_digest && k.component == component)
                .cloned()
                .collect();
            for k in keys {
                if let Some(entry) = inner.remove_key(&k) {
                    freed = freed.saturating_add(entry.bytes);
                    removed_entries.push(entry);
                }
            }
            inner
                .access_counts
                .retain(|k, _| !(k.checkpoint_digest == checkpoint_digest && k.component == component));
        }
        drop(removed_entries);
        freed
    }

    /// Clear all cached slabs and access counters (returns bytes removed).
    pub fn clear(&self) -> usize {
        let (freed, drained) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let freed = inner.stats.resident_bytes;
            let drained: Vec<SlabEntry> = inner.entries.drain().map(|(_, v)| v).collect();
            inner.lru.clear();
            inner.access_counts.clear();
            inner.stats.entries = 0;
            inner.stats.resident_bytes = 0;
            inner.stats.pinned_bytes = 0;
            (freed, drained)
        };
        drop(drained);
        freed
    }
}

/// Process-wide single-authority [`HostWeightSlabPool`] backed by [`varena::global_pinned_host_budget`].
pub fn global_host_weight_slab_pool() -> &'static Arc<HostWeightSlabPool> {
    static GLOBAL_POOL: OnceLock<Arc<HostWeightSlabPool>> = OnceLock::new();
    GLOBAL_POOL.get_or_init(|| Arc::new(HostWeightSlabPool::default()))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;
    use crate::toolkit::diffusion::f32_to_bf16_bits;
    use crate::v1::adapter::f32_to_f16_bits;

    fn write_temp_chunk(bytes: &[u8]) -> (tempfile::NamedTempFile, Arc<File>) {
        let mut tmp = tempfile::NamedTempFile::new().expect("create temp chunk");
        tmp.write_all(bytes).expect("write temp chunk");
        tmp.flush().expect("flush temp chunk");
        let file = Arc::new(tmp.reopen().expect("reopen temp chunk"));
        (tmp, file)
    }

    fn test_pool(limit_bytes: usize, promote_after_fills: u64) -> (Arc<varena::PinnedHostBudget>, HostWeightSlabPool) {
        let budget = varena::PinnedHostBudget::with_limit(limit_bytes);
        let bounce = Arc::new(DmaBouncePool::with_limits(2, 4, 4096));
        let pool = HostWeightSlabPool::with_budget_and_bounce_pool(
            Arc::clone(&budget),
            HostSlabPoolConfig {
                max_bytes: None,
                promote_after_fills,
                enforce_live_admission: false,
            },
            bounce,
        );
        (budget, pool)
    }

    #[test]
    fn coalesced_plan_sorts_merges_widens_scales_and_prezeroes_256b_gaps() {
        // Chunk file layout:
        // [0..256):    tensor B body
        // [256..512):  tensor A body part 0
        // [512..768):  tensor A body part 1 (contiguous with part 0 in file AND dst!)
        // [768..776):  4 BF16 scales (8 bytes -> widened to 16 bytes FP32)
        // [776..784):  4 F16 scales (8 bytes -> widened to 16 bytes FP32)
        let mut chunk = vec![0u8; 1024];
        for (i, b) in chunk[0..256].iter_mut().enumerate() {
            *b = (0xB0u8).wrapping_add(i as u8);
        }
        for (i, b) in chunk[256..768].iter_mut().enumerate() {
            *b = (0xA0u8).wrapping_add(i as u8);
        }
        let bf16_vals = [1.5_f32, -2.25, 0.5, 4.0];
        for (i, &v) in bf16_vals.iter().enumerate() {
            chunk[768 + i * 2..768 + i * 2 + 2].copy_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let f16_vals = [0.25_f32, -0.75, 3.5, 8.0];
        for (i, &v) in f16_vals.iter().enumerate() {
            chunk[776 + i * 2..776 + i * 2 + 2].copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        let (_tmp, file) = write_temp_chunk(&chunk);

        // Tensor A: 512B weight (split into 2 adjacent file slices) + 12B ZeroPad + 16B widened BF16 scale = 540B
        // Tensor B: starts at next 256B boundary (768), 256B weight + 16B widened F16 scale = 272B + 512B GGML zero tail
        let plan = SlabAssemblyPlan::build_aligned(vec![
            SlabTensorInput {
                slot: "model".into(),
                key: "blk.0.q.weight".into(),
                expected_bytes: 512 + 12 + 16,
                extra_zero_tail: 0,
                parts: vec![
                    SlabInputPart::FileSlice {
                        file: Arc::clone(&file),
                        offset: 256,
                        length: 256,
                    },
                    SlabInputPart::FileSlice {
                        file: Arc::clone(&file),
                        offset: 512,
                        length: 256,
                    },
                    SlabInputPart::ZeroPad(12),
                    SlabInputPart::WidenedScale {
                        file: Arc::clone(&file),
                        offset: 768,
                        raw_len: 8,
                        src_dtype: ScaleSrcDtype::Bf16,
                        dst_len: 16,
                    },
                ],
            },
            SlabTensorInput {
                slot: "model".into(),
                key: "blk.0.k.weight".into(),
                expected_bytes: 256 + 16,
                extra_zero_tail: 512,
                parts: vec![
                    SlabInputPart::FileSlice {
                        file: Arc::clone(&file),
                        offset: 0,
                        length: 256,
                    },
                    SlabInputPart::WidenedScale {
                        file: Arc::clone(&file),
                        offset: 776,
                        raw_len: 8,
                        src_dtype: ScaleSrcDtype::F16,
                        dst_len: 16,
                    },
                ],
            },
        ])
        .expect("build plan");

        // 3 raw file spans -> 2 coalesced reads (A's two adjacent 256B spans merged into one 512B read),
        // sorted by file_offset (B at offset 0 comes BEFORE A at offset 256!).
        assert_eq!(plan.raw_span_count(), 3);
        assert_eq!(plan.coalesced_read_count(), 2);
        assert_eq!(plan.coalesced_reads()[0].file_offset, 0);
        assert_eq!(plan.coalesced_reads()[0].len, 256);
        assert_eq!(plan.coalesced_reads()[1].file_offset, 256);
        assert_eq!(plan.coalesced_reads()[1].len, 512);
        assert_eq!(plan.widened_scale_count(), 2);
        // 540 aligns up to 768 (gap = 228B) + 272B tensor B + 512B GGML tail = 1552B
        assert_eq!(plan.total_bytes(), 768 + 272 + 512);

        let (budget, pool) = test_pool(64 * 1024, 0);
        let key = HostSlabKey::for_block_group("sha-a", "transformer", "blk0", [0u8; 32]);
        let slab = pool
            .try_materialize_host(key.clone(), &plan, None)
            .expect("materialize")
            .expect("fits budget");

        // Verify tensor A bytes, internal 12B ZeroPad, widened BF16 scales, and 228B inter-tensor gap.
        let a_slice = slab.tensor_slice("model", "blk.0.q.weight").unwrap();
        assert_eq!(&a_slice[0..512], &chunk[256..768]);
        assert_eq!(&a_slice[512..524], &[0u8; 12]);
        let got_bf16: Vec<f32> = a_slice[524..540]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(got_bf16, bf16_vals);
        assert!(slab.as_slice()[540..768].iter().all(|&b| b == 0));

        // Verify tensor B bytes, widened F16 scales, and 512B GGML zero tail.
        let b_slice = slab.tensor_slice("model", "blk.0.k.weight").unwrap();
        assert_eq!(&b_slice[0..256], &chunk[0..256]);
        let got_f16: Vec<f32> = b_slice[256..272]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(got_f16, f16_vals);
        assert!(slab.as_slice()[768 + 272..].iter().all(|&b| b == 0));

        // Verify bounce pool was used and budget accounting is exact.
        assert!(pool.bounce_pool().telemetry().reads_total >= 4);
        assert_eq!(budget.used_bytes(), plan.total_bytes());
        assert_eq!(pool.stats().widened_scales_cached, 2);

        // Warm hit returns exact same Arc without re-reading disk.
        let before_reads = pool.bounce_pool().telemetry().reads_total;
        let hit = pool.get(&key).expect("warm hit");
        assert!(Arc::ptr_eq(&slab, &hit));
        assert_eq!(pool.bounce_pool().telemetry().reads_total, before_reads);

        drop(slab);
        drop(hit);
        pool.clear();
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn lru_eviction_respects_tight_budget_protects_in_flight_and_prefers_other_checkpoint() {
        // Budget holds exactly 2 × 4 KiB = 8 KiB.
        let (budget, pool) = test_pool(8 * 1024, 0);

        let k_m1_0 = HostSlabKey::for_block_group("minimax-h3", "dit", "blk0", [0u8; 32]);
        let k_m1_1 = HostSlabKey::for_block_group("minimax-h3", "dit", "blk1", [0u8; 32]);
        let k_q4_0 = HostSlabKey::for_block_group("qwen-4", "llm", "blk0", [0u8; 32]);
        let k_q4_1 = HostSlabKey::for_block_group("qwen-4", "llm", "blk1", [0u8; 32]);

        let (s0, new0) = pool
            .try_capture_host_bytes(k_m1_0.clone(), &vec![0x11; 4096], BTreeMap::new())
            .expect("m1_0 fits");
        assert!(new0);
        let (s1, new1) = pool
            .try_capture_host_bytes(k_m1_1.clone(), &vec![0x22; 4096], BTreeMap::new())
            .expect("m1_1 fits");
        assert!(new1);
        assert_eq!(budget.used_bytes(), 8192);

        // Touch m1_0 so m1_1 is coldest, AND hold an external Arc on m1_1 simulating in-flight DMA:
        // trying to insert q4_0 must NOT evict the borrowed m1_1, so it evicts idle m1_0 instead!
        let _touch = pool.get(&k_m1_0).unwrap();
        drop(_touch);
        drop(s0); // m1_0 is now idle (strong_count == 1); s1 still borrows m1_1 (strong_count == 2)!
        let (q0, _) = pool
            .try_capture_host_bytes(k_q4_0.clone(), &vec![0x33; 4096], BTreeMap::new())
            .expect("q4_0 evicts idle m1_0 while sparing borrowed m1_1");
        assert!(pool.get(&k_m1_0).is_none());
        assert!(pool.get(&k_m1_1).is_some());
        assert_eq!(budget.used_bytes(), 8192);

        // Now release both s1 and q0; inserting q4_1 must prefer evicting other-checkpoint m1_1
        // BEFORE self-evicting q4_0 (even though we touch m1_1 after q4_0!).
        let _ = pool.get(&k_m1_1);
        drop(s1);
        drop(q0);
        let (_q1, _) = pool
            .try_capture_host_bytes(k_q4_1.clone(), &vec![0x44; 4096], BTreeMap::new())
            .expect("q4_1 prefers evicting minimax-h3 over qwen-4");
        assert!(pool.get(&k_m1_1).is_none());
        assert!(pool.get(&k_q4_0).is_some());
        assert!(pool.get(&k_q4_1).is_some());
        assert_eq!(budget.used_bytes(), 8192);

        // Oversized slab (16 KiB > 8 KiB budget) must decline cleanly WITHOUT wiping cached slabs!
        let k_huge = HostSlabKey::for_block_group("huge", "dit", "big", [0u8; 32]);
        assert!(
            pool.try_capture_host_bytes(k_huge, &vec![0x99; 16 * 1024], BTreeMap::new())
                .is_none()
        );
        assert!(pool.get(&k_q4_0).is_some());
        assert!(pool.get(&k_q4_1).is_some());
        assert!(pool.stats().budget_declines >= 1);

        drop(_q1);
        pool.clear();
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn promote_after_fills_policy_skips_cold_pass_and_promotes_on_refill() {
        let (_budget, pool) = test_pool(64 * 1024, 1);
        let key = HostSlabKey::for_block_group("sha-stream", "dit", "blk7", [0u8; 32]);
        assert_eq!(pool.record_miss_and_should_promote(&key), (0, false));
        assert_eq!(pool.record_miss_and_should_promote(&key), (1, true));
        assert_eq!(pool.record_miss_and_should_promote(&key), (2, true));
    }

    #[test]
    fn adapter_digest_isolates_lora_vs_base_slabs() {
        let (budget, pool) = test_pool(64 * 1024, 0);
        let k_base = HostSlabKey::for_weight("sha-x", "dit", "model", "w0", [0u8; 32]);
        let k_lora = HostSlabKey::for_weight("sha-x", "dit", "model", "w0", [7u8; 32]);

        let (sb, _) = pool
            .try_capture_host_bytes(k_base.clone(), &[1, 2, 3, 4], BTreeMap::new())
            .unwrap();
        let (sl, _) = pool
            .try_capture_host_bytes(k_lora.clone(), &[9, 8, 7, 6], BTreeMap::new())
            .unwrap();
        assert_eq!(pool.get(&k_base).unwrap().as_slice(), &[1, 2, 3, 4]);
        assert_eq!(pool.get(&k_lora).unwrap().as_slice(), &[9, 8, 7, 6]);
        drop((sb, sl));
        assert_eq!(pool.invalidate_checkpoint("sha-x"), 8);
        assert_eq!(budget.used_bytes(), 0);
    }
}
