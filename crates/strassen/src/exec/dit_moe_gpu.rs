//! Production CUDA GPU execution engine for MAGI-2 / DiT MoE workloads (`strassen::exec::dit_moe_gpu`,
//! `cr-805` Phase 2B).
//!
//! Strictly `#![forbid(unsafe_code)]`: every CUDA Driver / cuBLASLt / NCCL / sidecar kernel call
//! goes exclusively through safe wrappers in [`crate::cuda_ffi`], [`crate::engine`], and
//! [`crate::dist`].
//!
//! Provides:
//! - [`DitQuantFormat`], [`DitAttentionBackend`], [`DitStepMetrics`], [`SlabWeightHandle`],
//!   [`QuantMatrixSlabLayout`], [`MoeExpertSlabLayout`], [`MoeExpertSlabBatch`],
//!   [`DitAttentionConfig`], [`MoeHeadConfig`], and [`KernelParityReport`] (always available).
//! - [`ThreeTierWeightBank`] (`#[cfg(feature = "cuda")]`): Tier-0 VRAM `DeviceBuf`, Tier-1
//!   page-locked host RAM `PinnedHostBuf`, and Tier-2 slabs on disk, read ahead
//!   with 2-slot double-buffered async staging overlapping slab `k + 1` NVMe -> Pinned -> VRAM H2D
//!   on `copy_stream` with slab `k` compute on `compute_stream`.
//! - [`DitMoeGpuExecutor`] (`#[cfg(feature = "cuda")]`): quantized linear dispatch (`Bf16`, `F32`,
//!   `Int8ConvRot`, `W4a8ConvRot`, `NvFp4` with automatic `M % 16` zero-padding, `Int4ConvRot`),
//!   4-stream mHC (`mhc_sinkhorn20_4x4`, `mhc_pre_mix4`, `mhc_post_update4`), attention with exact
//!   learned sinks + output gate (`FlashBf16Lse` native GQA, `SageInt8Dense`, `SageFp8Dense`, plus
//!   multi-GPU Ulysses SP), full GPU-resident MoE head forward (`router -> topk -> permute ->
//!   gather -> staged double-buffered slab expert loop -> combine`), multi-GPU Head-EP All-to-All,
//!   and an all-10-kernel parity + CUDA Graph capture/replay bit-equivalence verification suite.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::exec::graph::WeightEncoding;

#[cfg(feature = "cuda")]
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::sync::{Arc, Weak};
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{
    ContextHandle, CuDevicePtr, CudaDriver, DeviceBuf, InitProof, PinnedHostBuf, RamToLock, SyncEvent, TimingEvent,
    UninitByteSlice,
};
#[cfg(feature = "cuda")]
use crate::dist::gpu::UlyssesRankWorkspace;
#[cfg(feature = "cuda")]
use crate::dist::UlyssesCrossPlan;
#[cfg(feature = "cuda")]
use crate::engine::{CaptureSegmentError, CudaEngineInner, Engine, GraphSlotKey, NcclProcessRankComm};
#[cfg(feature = "cuda")]
use crate::exec::dit_moe_kernels::{
    attention_apply_sinks_gate_bf16, bf16_to_f32, exact_sigmoid_f32, f32_to_bf16_rn,
    flash_attention_bf16_lse_ref, int4_convrot_unpack_to_int8_ref, kron_regular_h4_256_f32,
    mhc_post_update4_bf16, mhc_pre_mix4_bf16, mhc_sinkhorn20_4x4_f32,
    mhc_sinkhorn20_4x4_with_mode_f32, moe_gather_bf16_ref,
    moe_topk_sigmoid_biased_f32, swiglu7_bf16, swiglu7_convrot256_quantize_int8_bf16,
};
#[cfg(feature = "cuda")]
use crate::exec::dma_stage::{PinnedDmaConfig, PinnedDmaRing, READERS, UploadSource};
#[cfg(feature = "cuda")]
use crate::exec::read_ahead::{Piece, ReadAhead, Room};
#[cfg(feature = "cuda")]
use crate::exec::schedule_opt::act_quant_layout;
#[cfg(feature = "cuda")]
use crate::kernels::abi::StrassenAttnDesc;
#[cfg(feature = "cuda")]
use crate::{Error, Result};

/// Quantization / storage format for DiT MoE linear weights executed by [`DitMoeGpuExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DitQuantFormat {
    /// Dense BF16 `[out, in]`.
    Bf16,
    /// Dense FP32 `[out, in]`.
    F32,
    /// `int8.convrot`: INT8 rotated weights `[out, in]` + FP32 per-row `w_scale[out]`.
    Int8ConvRot,
    /// `w4a8.convrot`: packed 4-bit codes `[out, in / 2]` + E4M3 group scales `[out, in / 16]`
    /// + FP32 codebook `[16]` + FP32 per-row `w_scale[out]`.
    W4a8ConvRot,
    /// NVIDIA FP4 E2M1 (`nvfp4`): packed 4-bit values + cuBLASLt E4M3 block scales + FP32 `alpha`.
    NvFp4,
    /// `int4.convrot`: packed signed 4-bit low-first nibbles `[-8, +7]` `[out, in / 2]`
    /// + FP32 per-row `w_scale[out]`, unpacked to exact `i8` for `gemm_int8_mma`.
    Int4ConvRot,
}

impl DitQuantFormat {
    /// Returns `true` for formats backed by `int8_rotate_quantize` + `gemm_int8_mma`.
    #[inline]
    pub const fn is_convrot_int8_family(self) -> bool {
        matches!(self, Self::Int8ConvRot | Self::W4a8ConvRot | Self::Int4ConvRot)
    }

    /// Returns `true` when `swiglu7_convrot256_quantize_int8` can feed `down_proj` directly.
    #[inline]
    pub const fn uses_swiglu7_convrot256(self) -> bool {
        self.is_convrot_int8_family()
    }

    /// Reusable INT8 unpack scratch bytes required for an `[out_features, in_features]` weight.
    #[inline]
    pub const fn unpack_bytes(self, out_features: usize, in_features: usize) -> usize {
        match self {
            Self::W4a8ConvRot | Self::Int4ConvRot => out_features.saturating_mul(in_features),
            Self::Bf16 | Self::F32 | Self::Int8ConvRot | Self::NvFp4 => 0,
        }
    }

    /// Corresponding planner [`WeightEncoding`] for activation scratch sizing.
    #[inline]
    pub const fn to_weight_encoding(self) -> WeightEncoding {
        match self {
            Self::Bf16 => WeightEncoding::Bf16,
            Self::F32 => WeightEncoding::F32,
            Self::Int8ConvRot | Self::Int4ConvRot => WeightEncoding::Int8,
            Self::W4a8ConvRot => WeightEncoding::W4a8,
            Self::NvFp4 => WeightEncoding::NvFp4,
        }
    }
}

/// Attention kernel backend selectable per block or run in [`DitMoeGpuExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DitAttentionBackend {
    /// Exact BF16 FlashAttention with native GQA and `[B, H_q, S_q]` natural-log LSE
    /// (`flash_attention_bf16_lse`).
    #[default]
    FlashBf16Lse,
    /// Strassen Sage INT8 dense MMA attention (`StrassenAttnDesc::MODE_INT8_DENSE`, BSH LSE).
    SageInt8Dense,
    /// Strassen Sage FP8 dense attention (`StrassenAttnDesc::MODE_FP8_DENSE`, BSH LSE).
    SageFp8Dense,
}

/// Configuration for [`DitMoeGpuExecutor::attention_with_sinks_gate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DitAttentionConfig {
    pub backend: DitAttentionBackend,
    pub batch: usize,
    pub heads_q: usize,
    pub heads_kv: usize,
    pub seq_q: usize,
    pub seq_k: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub causal: bool,
    pub gate_is_f32: bool,
    pub gate_per_head: bool,
    /// When `true` and an `NcclProcessRankComm` with `world_size > 1` is attached, executes
    /// Ulysses Sequence Parallelism (`seq_q`/`seq_k` are global sequence lengths across ranks;
    /// `q`/`out` hold local sequence shards `[S_q_r, H_q, D]`, `k`/`v` hold `[S_k_r, H_kv, D]`,
    /// `sinks` holds global `[H_q]`, and `gate` holds local sequence-sharded values).
    pub use_ulysses_sp: bool,
}

/// Configuration for [`DitMoeGpuExecutor::moe_head_forward`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeHeadConfig {
    pub num_tokens: usize,
    pub d_head: usize,
    pub inter_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub gate_first: bool,
}

/// Per-step latency, I/O, DMA, and residency telemetry collected by [`DitMoeGpuExecutor`] and
/// [`ThreeTierWeightBank`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DitStepMetrics {
    pub step_ms: f64,
    pub attn_ms: f64,
    pub moe_ms: f64,
    pub comm_ms: f64,
    pub disk_read_bytes: u64,
    /// Waited for weights from the disk that weren't there yet when they were needed.
    pub disk_wait_ms: f64,
    pub h2d_bytes: u64,
    pub h2d_ms: f64,
    pub peak_vram_bytes: u64,
    pub vram_resident_slabs: usize,
    pub ram_resident_slabs: usize,
    pub disk_streamed_slabs: usize,
}

impl DitStepMetrics {
    /// Reset all timing, transfer, and peak-VRAM counters to zero.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Accumulate another [`DitStepMetrics`] snapshot into `self`.
    pub fn accumulate(&mut self, other: &Self) {
        self.step_ms += other.step_ms;
        self.attn_ms += other.attn_ms;
        self.moe_ms += other.moe_ms;
        self.comm_ms += other.comm_ms;
        self.disk_read_bytes = self.disk_read_bytes.saturating_add(other.disk_read_bytes);
        self.disk_wait_ms += other.disk_wait_ms;
        self.h2d_bytes = self.h2d_bytes.saturating_add(other.h2d_bytes);
        self.h2d_ms += other.h2d_ms;
        self.peak_vram_bytes = self.peak_vram_bytes.max(other.peak_vram_bytes);
        self.vram_resident_slabs = self.vram_resident_slabs.max(other.vram_resident_slabs);
        self.ram_resident_slabs = self.ram_resident_slabs.max(other.ram_resident_slabs);
        self.disk_streamed_slabs = self.disk_streamed_slabs.saturating_add(other.disk_streamed_slabs);
    }

    /// Update `peak_vram_bytes` high-water mark from a sampled live VRAM byte count.
    #[inline]
    pub fn update_peak_vram(&mut self, used_bytes: u64) {
        self.peak_vram_bytes = self.peak_vram_bytes.max(used_bytes);
    }
}

/// Physical storage tier of one weight slab in [`ThreeTierWeightBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlabTier {
    /// Tier 0: permanently resident in GPU VRAM (`DeviceBuf`).
    Vram,
    /// Tier 1: permanently resident in CUDA page-locked host RAM (`PinnedHostBuf`).
    PinnedHostRam,
    /// Tier 2: streamed on demand from NVMe and read ahead.
    DirectDisk,
}

/// Handle identifying one logical weight slab managed by [`ThreeTierWeightBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SlabWeightHandle {
    pub slab_id: u32,
    pub tier: SlabTier,
    pub byte_len: usize,
    pub disk_offset: u64,
}

impl SlabWeightHandle {
    /// Construct a Tier-0 VRAM handle.
    #[inline]
    pub const fn vram(slab_id: u32, byte_len: usize) -> Self {
        Self { slab_id, tier: SlabTier::Vram, byte_len, disk_offset: 0 }
    }

    /// Construct a Tier-1 pinned host RAM handle.
    #[inline]
    pub const fn pinned_ram(slab_id: u32, byte_len: usize) -> Self {
        Self { slab_id, tier: SlabTier::PinnedHostRam, byte_len, disk_offset: 0 }
    }

    /// Construct a Tier-2 direct NVMe handle (4 KiB-aligned `disk_offset` for `O_DIRECT`).
    #[inline]
    pub const fn direct_disk(slab_id: u32, disk_offset: u64, byte_len: usize) -> Self {
        Self { slab_id, tier: SlabTier::DirectDisk, byte_len, disk_offset }
    }
}

/// Relative byte offsets of one linear weight `[out_features, in_features]` inside a slab buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantMatrixSlabLayout {
    pub format: DitQuantFormat,
    pub out_features: usize,
    pub in_features: usize,
    pub weight_offset: usize,
    /// Per-row FP32 `w_scale` (`Int8ConvRot`/`W4a8ConvRot`/`Int4ConvRot`) or packed E4M3 scales (`NvFp4`).
    pub scale_offset: Option<usize>,
    /// E4M3 group scales `[out, in/16]` (`W4a8ConvRot`) or scalar FP32 `alpha` (`NvFp4`).
    pub aux_offset: Option<usize>,
    /// FP32 `[16]` codebook (`W4a8ConvRot`).
    pub codebook_offset: Option<usize>,
    /// Optional BF16 `[out_features]` bias.
    pub bias_offset: Option<usize>,
    /// True when `NvFp4` scales stored inside the slab are in canonical `cozytensors/2`
    /// `row_major` layout rather than pre-tiled `cublas_128x4` layout.
    #[serde(default)]
    pub scale_is_row_major: bool,
}

impl QuantMatrixSlabLayout {
    /// Resolve relative slab offsets against a live GPU `slab_base` device address.
    #[cfg(feature = "cuda")]
    #[inline]
    pub const fn resolve(&self, slab_base: u64) -> QuantLinearWeight {
        QuantLinearWeight {
            format: self.format,
            out_features: self.out_features,
            in_features: self.in_features,
            weight_ptr: slab_base + self.weight_offset as u64,
            scale_ptr: match self.scale_offset {
                Some(off) => Some(slab_base + off as u64),
                None => None,
            },
            aux_ptr: match self.aux_offset {
                Some(off) => Some(slab_base + off as u64),
                None => None,
            },
            codebook_ptr: match self.codebook_offset {
                Some(off) => Some(slab_base + off as u64),
                None => None,
            },
            bias_ptr: match self.bias_offset {
                Some(off) => Some(slab_base + off as u64),
                None => None,
            },
            scale_is_row_major: self.scale_is_row_major,
        }
    }
}

/// Slab-relative layout of a single MAGI-2 MoE expert (`gate_up` + `down`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeExpertSlabLayout {
    pub expert_index: usize,
    pub gate_up: QuantMatrixSlabLayout,
    pub down: QuantMatrixSlabLayout,
}

/// One contiguous slab batch packing one or more MoE experts for overlapped streaming + compute.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeExpertSlabBatch {
    pub slab: SlabWeightHandle,
    pub experts: Vec<MoeExpertSlabLayout>,
}

/// Single-kernel parity entry returned inside [`KernelParityReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelParityEntry {
    pub kernel_name: String,
    pub passed: bool,
    pub max_abs_err: f32,
    pub tolerance: f32,
    pub detail: String,
}

/// Aggregated result of [`DitMoeGpuExecutor::run_kernel_parity_suite`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KernelParityReport {
    pub entries: Vec<KernelParityEntry>,
    pub cuda_graph_bit_exact: bool,
    pub cuda_graph_detail: String,
}

impl KernelParityReport {
    /// Returns `true` iff every tested kernel passed its parity threshold AND CUDA Graph
    /// capture + replay matched eager execution bit-for-bit.
    pub fn all_passed(&self) -> bool {
        !self.entries.is_empty()
            && self.entries.iter().all(|e| e.passed)
            && self.cuda_graph_bit_exact
    }
}

// ============================================================================
// CUDA GPU Implementation (`#[cfg(feature = "cuda")]`)
// ============================================================================

/// Safe RAII GPU device buffer allocated through [`DitMoeGpuExecutor`] (zero `unsafe`,
/// zero `strassen::internal` exposure for model crates).
#[cfg(feature = "cuda")]
pub struct DitGpuBuf(DeviceBuf);

#[cfg(feature = "cuda")]
impl DitGpuBuf {
    /// Raw 64-bit CUDA device virtual address (`CUdeviceptr`).
    #[inline]
    pub fn ptr(&self) -> u64 {
        self.0.ptr()
    }

    /// Checked byte-offset device pointer inside this buffer.
    #[inline]
    pub fn ptr_at(&self, byte_offset: usize) -> Result<u64> {
        self.0.ptr_at(byte_offset)
    }

    /// Allocated buffer capacity in bytes.
    #[inline]
    pub fn bytes(&self) -> usize {
        self.0.bytes()
    }
}

/// Live GPU device-pointer descriptor for one linear weight `[out_features, in_features]`.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantLinearWeight {
    pub format: DitQuantFormat,
    pub out_features: usize,
    pub in_features: usize,
    pub weight_ptr: CuDevicePtr,
    pub scale_ptr: Option<CuDevicePtr>,
    pub aux_ptr: Option<CuDevicePtr>,
    pub codebook_ptr: Option<CuDevicePtr>,
    pub bias_ptr: Option<CuDevicePtr>,
    /// True when `NvFp4` scales at `scale_ptr` are in canonical `cozytensors/2` `row_major`
    /// layout rather than pre-tiled `cublas_128x4` layout (auto-tiled on GPU via `copy_strided`).
    pub scale_is_row_major: bool,
}

#[cfg(feature = "cuda")]
impl QuantLinearWeight {
    #[inline]
    pub const fn bf16(out_features: usize, in_features: usize, weight_ptr: CuDevicePtr) -> Self {
        Self {
            format: DitQuantFormat::Bf16,
            out_features,
            in_features,
            weight_ptr,
            scale_ptr: None,
            aux_ptr: None,
            codebook_ptr: None,
            bias_ptr: None,
            scale_is_row_major: false,
        }
    }

    #[inline]
    pub const fn f32(out_features: usize, in_features: usize, weight_ptr: CuDevicePtr) -> Self {
        Self {
            format: DitQuantFormat::F32,
            out_features,
            in_features,
            weight_ptr,
            scale_ptr: None,
            aux_ptr: None,
            codebook_ptr: None,
            bias_ptr: None,
            scale_is_row_major: false,
        }
    }

    #[inline]
    pub const fn int8_convrot(
        out_features: usize,
        in_features: usize,
        weight_ptr: CuDevicePtr,
        w_scale_ptr: CuDevicePtr,
    ) -> Self {
        Self {
            format: DitQuantFormat::Int8ConvRot,
            out_features,
            in_features,
            weight_ptr,
            scale_ptr: Some(w_scale_ptr),
            aux_ptr: None,
            codebook_ptr: None,
            bias_ptr: None,
            scale_is_row_major: false,
        }
    }

    #[inline]
    pub const fn w4a8_convrot(
        out_features: usize,
        in_features: usize,
        codes_ptr: CuDevicePtr,
        w_scale_ptr: CuDevicePtr,
        group_scales_ptr: CuDevicePtr,
        codebook_ptr: CuDevicePtr,
    ) -> Self {
        Self {
            format: DitQuantFormat::W4a8ConvRot,
            out_features,
            in_features,
            weight_ptr: codes_ptr,
            scale_ptr: Some(w_scale_ptr),
            aux_ptr: Some(group_scales_ptr),
            codebook_ptr: Some(codebook_ptr),
            bias_ptr: None,
            scale_is_row_major: false,
        }
    }

    #[inline]
    pub const fn int4_convrot(
        out_features: usize,
        in_features: usize,
        packed_s4_ptr: CuDevicePtr,
        w_scale_ptr: CuDevicePtr,
    ) -> Self {
        Self {
            format: DitQuantFormat::Int4ConvRot,
            out_features,
            in_features,
            weight_ptr: packed_s4_ptr,
            scale_ptr: Some(w_scale_ptr),
            aux_ptr: None,
            codebook_ptr: None,
            bias_ptr: None,
            scale_is_row_major: false,
        }
    }

    #[inline]
    pub const fn nvfp4(
        out_features: usize,
        in_features: usize,
        weight_ptr: CuDevicePtr,
        w_scales_ptr: CuDevicePtr,
        alpha_ptr: CuDevicePtr,
    ) -> Self {
        Self {
            format: DitQuantFormat::NvFp4,
            out_features,
            in_features,
            weight_ptr,
            scale_ptr: Some(w_scales_ptr),
            aux_ptr: Some(alpha_ptr),
            codebook_ptr: None,
            bias_ptr: None,
            scale_is_row_major: false,
        }
    }

    #[inline]
    pub const fn with_bias(mut self, bias_ptr: CuDevicePtr) -> Self {
        self.bias_ptr = Some(bias_ptr);
        self
    }

    #[inline]
    pub const fn with_row_major_scales(mut self, row_major: bool) -> Self {
        self.scale_is_row_major = row_major;
        self
    }
}

#[cfg(feature = "cuda")]
struct StagingSlot {
    device_buf: Option<DeviceBuf>,
    h2d_done: SyncEvent,
    compute_done: SyncEvent,
    in_flight_slab: Option<u32>,
    h2d_pending: bool,
    compute_pending: bool,
}

#[cfg(feature = "cuda")]
impl StagingSlot {
    fn new(cuda: &CudaEngineInner) -> Result<Self> {
        let driver = cuda.driver_arc();
        let ctx = cuda.context_handle();
        Ok(Self {
            device_buf: None,
            h2d_done: SyncEvent::new(Arc::clone(&driver), ctx)?,
            compute_done: SyncEvent::new(driver, ctx)?,
            in_flight_slab: None,
            h2d_pending: false,
            compute_pending: false,
        })
    }

    /// Starts to copy `ram` here, behind what still computes with the slot.
    fn copy_from(&mut self, ram: &PinnedHostBuf, bytes: usize, stream: crate::cuda_ffi::StreamHandle) -> Result<()> {
        if std::mem::take(&mut self.compute_pending) {
            self.compute_done.wait_on(stream)?;
        }
        let card = (self.device_buf.as_ref()).ok_or_else(|| Error::Kernel("no room on the card for a slab".into()))?;
        card.upload_at_from_pinned_async(0, ram, 0, bytes, stream)?;
        self.h2d_done.record(stream)?;
        self.h2d_pending = true;
        Ok(())
    }

    fn ensure_device_buf(&mut self, cuda: &CudaEngineInner, need_bytes: usize) -> Result<&DeviceBuf> {
        let need = need_bytes.max(256);
        if self.device_buf.as_ref().is_none_or(|b| b.bytes() < need) {
            if self.compute_pending {
                self.compute_done.synchronize()?;
                self.compute_pending = false;
            }
            if self.h2d_pending {
                self.h2d_done.synchronize()?;
                self.h2d_pending = false;
            }
            self.device_buf = None;
            let buf = DeviceBuf::alloc_on_stream(
                cuda.driver_arc(),
                cuda.device(),
                need,
                cuda.compute_stream(),
            )?;
            buf.record_stream(cuda.copy_stream())?;
            self.device_buf = Some(buf);
            self.in_flight_slab = None;
        }
        self.device_buf
            .as_ref()
            .ok_or_else(|| Error::Kernel("staging device_buf missing after allocation".into()))
    }
}

/// A stretch of a slab: where in the slab, and what goes there.
#[cfg(feature = "cuda")]
pub struct SlabPart {
    at: usize,
    bytes: usize,
    from: UploadSource,
}

#[cfg(feature = "cuda")]
impl SlabPart {
    pub fn made(at: usize, bytes: Vec<u8>) -> Self {
        Self { at, bytes: bytes.len(), from: UploadSource::bytes(bytes) }
    }

    pub fn in_file(at: usize, file: &Arc<std::fs::File>, offset: u64, bytes: usize) -> Self {
        Self { at, bytes, from: UploadSource::File(Arc::clone(file), offset) }
    }
}

/// Weights that lie together, by what they are made of: `parts` follow each other, with gaps at most.
#[cfg(feature = "cuda")]
pub struct Slab {
    pub id: u32,
    pub bytes: usize,
    pub parts: Vec<SlabPart>,
}

#[cfg(feature = "cuda")]
impl Slab {
    /// Writes the slab where it stays, each byte once, zeros in the gaps.
    fn fill(&self, mut left: UninitByteSlice<'_>) -> std::io::Result<InitProof> {
        let (mut at, mut done) = (0, InitProof::empty());
        for part in &self.parts {
            let (gap, rest) = left.split_at(part.at - at);
            let (now, rest) = rest.split_at(part.bytes);
            done = done.combine(gap.zero()).combine(match &part.from {
                UploadSource::File(file, offset) => now.read_exact_at(file, *offset)?,
                UploadSource::Bytes(bytes, from) => now.copy_from(&(**bytes).as_ref()[*from..][..part.bytes]),
                UploadSource::Made(..) => return Err(std::io::ErrorKind::Unsupported.into()),
            });
            (at, left) = (part.at + part.bytes, rest);
        }
        Ok(done.combine(left.zero()))
    }

    /// The slab in ordinary RAM, for tests.
    #[doc(hidden)]
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        let mut out = vec![0; self.bytes];
        for part in &self.parts {
            part.from.read(&mut out[part.at..][..part.bytes]).map_err(|err| Error::Weights(err.to_string()))?;
        }
        Ok(out)
    }

    /// `None` if the budget for page-locked RAM or the machine has no room for it, or it can't be locked.
    fn in_ram(&self, driver: &Arc<CudaDriver>, context: ContextHandle) -> Result<Option<PinnedHostBuf>> {
        let Some(mut ram) = RamToLock::try_alloc(self.bytes, varena::global_pinned_host_budget()) else {
            return Ok(None);
        };
        let filled = self.fill(ram.as_uninit())?;
        let _context = driver.push_context(context)?;
        Ok(ram.lock(Arc::clone(driver), filled).inspect_err(|err| tracing::warn!("weights stay out of RAM: {err}")).ok())
    }
}

/// A room of the ring that slabs from the disk go through.
#[cfg(feature = "cuda")]
struct LockedRoom {
    ram: PinnedHostBuf,
    copied: SyncEvent,
    copying: bool,
    driver: Arc<CudaDriver>,
    context: ContextHandle,
}

#[cfg(feature = "cuda")]
impl Room for LockedRoom {
    fn emptied(&mut self) -> std::io::Result<&mut [u8]> {
        if std::mem::take(&mut self.copying) {
            let _context = self.driver.push_context(self.context).map_err(std::io::Error::other)?;
            self.copied.synchronize().map_err(std::io::Error::other)?;
        }
        Ok(self.ram.as_mut_slice())
    }
}

/// Weights in slabs, each on the card, in page-locked RAM or on disk. What isn't on the card goes there through two rooms in
/// turn, so that one is filled while the card computes with the other. What is on disk is read ahead ([`ReadAhead`]).
#[cfg(feature = "cuda")]
pub struct ThreeTierWeightBank {
    vram_slabs: HashMap<u32, Arc<DeviceBuf>>,
    pinned_ram_slabs: HashMap<u32, PinnedHostBuf>,
    ahead: Option<ReadAhead<LockedRoom>>,
    disk_slabs: usize,
    staging: [StagingSlot; 2],
    disk_read_bytes: u64,
    disk_wait_ms: f64,
    h2d_bytes: u64,
    h2d_ms: f64,
    disk_streamed_slabs: usize,
    /// Last, so that it goes last: buffers are freed on its streams.
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl ThreeTierWeightBank {
    /// `staged`: bytes of the largest slab that will pass through the two rooms on the card, which are made now so that no step
    /// has to. With 0 they are made as they are needed.
    pub fn new(engine: Arc<Engine>, staged: usize) -> Result<Self> {
        engine.bind_current_thread_context()?;
        let cuda = engine.cuda_inner()?;
        let mut staging = [StagingSlot::new(cuda)?, StagingSlot::new(cuda)?];
        if staged > 0 {
            for slot in &mut staging {
                slot.ensure_device_buf(cuda, staged)?;
            }
        }
        Ok(Self {
            vram_slabs: HashMap::new(),
            pinned_ram_slabs: HashMap::new(),
            ahead: None,
            disk_slabs: 0,
            staging,
            disk_read_bytes: 0,
            disk_wait_ms: 0.0,
            h2d_bytes: 0,
            h2d_ms: 0.0,
            disk_streamed_slabs: 0,
            engine,
        })
    }

    /// What the budget for page-locked RAM still has.
    pub fn ram_left() -> u64 {
        let budget = varena::global_pinned_host_budget();
        budget.limit_bytes().saturating_sub(budget.used_bytes()) as u64
    }

    /// Loads slabs onto the card. Returns those it had no room for.
    pub fn load_vram(&mut self, slabs: Vec<Slab>) -> Result<Vec<Slab>> {
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let stream = cuda.copy_stream();
        let failed = |err: crate::exec::executor::ExecError| Error::Weights(format!("onto the card: {err}"));
        let mut ring = PinnedDmaRing::new(cuda.driver_arc(), cuda.context_handle(), stream, PinnedDmaConfig::default());
        let mut refused = Vec::new();
        for slab in slabs {
            let room = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), slab.bytes.max(256), cuda.compute_stream());
            let Ok(room) = room.map(Arc::new) else {
                refused.push(slab);
                continue;
            };
            room.record_stream(stream)?;
            ring.load(|ring| slab.parts.iter().try_for_each(|part| ring.queue(&room, part.at, &part.from, part.bytes)))
                .map_err(failed)?;
            self.vram_slabs.insert(slab.id, room);
        }
        drop(ring);
        self.engine.sync_copy()?;
        Ok(refused)
    }

    /// Reads slabs into page-locked RAM, several at once, each straight to where it stays. Returns those it had no room for.
    pub fn load_ram(&mut self, slabs: Vec<Slab>) -> Result<Vec<Slab>> {
        let cuda = self.engine.cuda_inner()?;
        let (driver, context) = (cuda.driver_arc(), cuda.context_handle());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let read = || {
            let mut done = Vec::new();
            loop {
                let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(slab) = slabs.get(n) else { return Ok::<_, Error>(done) };
                // Nothing is left to the others after an error.
                let ram = slab.in_ram(&driver, context).inspect_err(|_| next.store(slabs.len(), std::sync::atomic::Ordering::Relaxed))?;
                done.push((n, ram));
            }
        };
        let done = std::thread::scope(|threads| {
            let readers: Vec<_> = (0..READERS.min(slabs.len())).map(|_| threads.spawn(read)).collect();
            let joined = readers.into_iter().map(|reader| reader.join());
            joined.map(|done| done.unwrap_or_else(|_| Err(Error::Weights("a reader panicked".into())))).collect::<Result<Vec<_>>>()
        })?;
        let mut slabs: Vec<_> = slabs.into_iter().map(Some).collect();
        for (n, ram) in done.into_iter().flatten() {
            if let Some(ram) = ram {
                let id = slabs[n].take().map(|slab| slab.id).expect("each is read once");
                self.pinned_ram_slabs.insert(id, ram);
            }
        }
        Ok(slabs.into_iter().flatten().collect())
    }

    /// Leaves slabs on disk and reads them ahead in the order of `round`, which every step goes through. `rooms` of them are in
    /// RAM at a time.
    pub fn leave_on_disk(&mut self, file: Arc<std::fs::File>, round: Vec<Piece>, rooms: usize) -> Result<()> {
        let Some(bytes) = round.iter().map(|piece| piece.bytes).max() else { return Ok(()) };
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let (driver, context) = (cuda.driver_arc(), cuda.context_handle());
        let mut made = Vec::new();
        for _ in 0..rooms.min(round.len()) {
            let Some(mut ram) = RamToLock::try_alloc(bytes, varena::global_pinned_host_budget()) else { break };
            let filled = ram.as_uninit().zero();
            made.push(LockedRoom {
                ram: ram.lock(Arc::clone(&driver), filled)?,
                copied: SyncEvent::new(Arc::clone(&driver), context)?,
                copying: false,
                driver: Arc::clone(&driver),
                context,
            });
        }
        if made.is_empty() {
            return Err(Error::Weights(format!("no page-locked RAM for one piece of {bytes} B from the disk")));
        }
        self.disk_slabs = round.len();
        self.ahead = Some(ReadAhead::new(file, round, made));
        Ok(())
    }

    #[inline]
    pub fn vram_slab_count(&self) -> usize {
        self.vram_slabs.len()
    }

    #[inline]
    pub fn ram_slab_count(&self) -> usize {
        self.pinned_ram_slabs.len()
    }

    #[inline]
    pub fn disk_slab_count(&self) -> usize {
        self.disk_slabs
    }

    /// Asynchronously stage `handle` into double-buffer slot `slot_idx & 1` on `copy_stream`.
    ///
    /// - Tier 0 (`Vram`): zero-cost no-op.
    /// - Tier 1 (`PinnedHostRam`): waits for prior `compute_done` on `copy_stream` in hardware and
    ///   enqueues `upload_at_from_pinned_async` + records `h2d_done`.
    /// - Tier 2 (`DirectDisk`): the same from the room it was read into, which then gets the next slab.
    pub fn prefetch_slab(&mut self, handle: SlabWeightHandle, slot_idx: usize) -> Result<()> {
        if handle.tier == SlabTier::Vram || handle.byte_len == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let copy_stream = cuda.copy_stream();
        let slot = &mut self.staging[slot_idx & 1];

        if slot.in_flight_slab == Some(handle.slab_id) && slot.h2d_pending {
            return Ok(());
        }

        // Ensure VRAM staging buffer is allocated (will drain pending events only if resizing).
        slot.ensure_device_buf(cuda, handle.byte_len)?;

        match handle.tier {
            SlabTier::Vram => unreachable!(),
            SlabTier::PinnedHostRam => {
                let pinned = self.pinned_ram_slabs.get(&handle.slab_id).ok_or_else(|| {
                    Error::Weights(format!("missing Tier-1 PinnedHostRam slab_id={}", handle.slab_id))
                })?;
                if pinned.len() < handle.byte_len {
                    return Err(Error::Weights(format!(
                        "Tier-1 slab_id={} len {} < handle.byte_len {}",
                        handle.slab_id,
                        pinned.len(),
                        handle.byte_len
                    )));
                }
                let started = Instant::now();
                slot.copy_from(pinned, handle.byte_len, copy_stream)?;
                self.h2d_bytes = self.h2d_bytes.saturating_add(handle.byte_len as u64);
                self.h2d_ms += started.elapsed().as_secs_f64() * 1e3;
                slot.in_flight_slab = Some(handle.slab_id);
            }
            SlabTier::DirectDisk => {
                let ahead = (self.ahead.as_mut())
                    .ok_or_else(|| Error::Weights(format!("slab {} isn't read from the disk", handle.slab_id)))?;
                let waited = Instant::now();
                let mut room = ahead.take(handle.slab_id)?;
                self.disk_read_bytes = self.disk_read_bytes.saturating_add(handle.byte_len as u64);
                self.disk_wait_ms += waited.elapsed().as_secs_f64() * 1e3;
                self.disk_streamed_slabs = self.disk_streamed_slabs.saturating_add(1);

                let started = Instant::now();
                let copied = slot.copy_from(&room.ram, handle.byte_len, copy_stream).and_then(|()| room.copied.record(copy_stream));
                room.copying = true;
                ahead.give_back(room);
                copied?;
                self.h2d_bytes = self.h2d_bytes.saturating_add(handle.byte_len as u64);
                self.h2d_ms += started.elapsed().as_secs_f64() * 1e3;
                slot.in_flight_slab = Some(handle.slab_id);
            }
        }

        Ok(())
    }

    /// Obtain the live GPU device address for `handle` on `compute_stream`, automatically
    /// prefetching if not already in flight and inserting a hardware stream wait on `h2d_done`.
    pub fn acquire_slab_device_ptr(
        &mut self,
        handle: SlabWeightHandle,
        slot_idx: usize,
    ) -> Result<CuDevicePtr> {
        if handle.tier == SlabTier::Vram {
            let buf = self.vram_slabs.get(&handle.slab_id).ok_or_else(|| {
                Error::Weights(format!("missing Tier-0 VRAM slab_id={}", handle.slab_id))
            })?;
            if buf.bytes() < handle.byte_len {
                return Err(Error::Weights(format!(
                    "Tier-0 VRAM slab_id={} len {} < handle.byte_len {}",
                    handle.slab_id,
                    buf.bytes(),
                    handle.byte_len
                )));
            }
            return Ok(buf.ptr());
        }

        if self.staging[slot_idx & 1].in_flight_slab != Some(handle.slab_id) {
            self.prefetch_slab(handle, slot_idx)?;
        }

        let cuda = self.engine.cuda_inner()?;
        let slot = &self.staging[slot_idx & 1];
        if slot.h2d_pending {
            slot.h2d_done.wait_on(cuda.compute_stream())?;
        }
        let dev = slot
            .device_buf
            .as_ref()
            .ok_or_else(|| Error::Kernel("staging device_buf missing after prefetch".into()))?;
        Ok(dev.ptr())
    }

    /// Record `compute_done` on `compute_stream` after kernels finish reading a staged slab so
    /// `copy_stream` can safely reuse `slot_idx & 1` for a future slab.
    pub fn release_slab_slot(&mut self, handle: SlabWeightHandle, slot_idx: usize) -> Result<()> {
        if handle.tier == SlabTier::Vram {
            return Ok(());
        }
        let cuda = self.engine.cuda_inner()?;
        let slot = &mut self.staging[slot_idx & 1];
        slot.compute_done.record(cuda.compute_stream())?;
        slot.compute_pending = true;
        Ok(())
    }

    /// Flush accumulated disk/H2D/residency telemetry into `metrics` and reset bank delta counters.
    pub fn flush_metrics(&mut self, metrics: &mut DitStepMetrics) {
        metrics.disk_read_bytes = metrics.disk_read_bytes.saturating_add(self.disk_read_bytes);
        metrics.disk_wait_ms += self.disk_wait_ms;
        metrics.h2d_bytes = metrics.h2d_bytes.saturating_add(self.h2d_bytes);
        metrics.h2d_ms += self.h2d_ms;
        metrics.vram_resident_slabs = self.vram_slabs.len();
        metrics.ram_resident_slabs = self.pinned_ram_slabs.len();
        metrics.disk_streamed_slabs = metrics
            .disk_streamed_slabs
            .saturating_add(self.disk_streamed_slabs);
        self.disk_read_bytes = 0;
        self.disk_wait_ms = 0.0;
        self.h2d_bytes = 0;
        self.h2d_ms = 0.0;
        self.disk_streamed_slabs = 0;
    }
}

#[cfg(feature = "cuda")]
impl Drop for ThreeTierWeightBank {
    fn drop(&mut self) {
        // Drain both streams BEFORE dropping pinned host buffers or device staging buffers so
        // no in-flight async H2D DMA can ever touch freed host/device memory.
        let _ = self.engine.sync_compute();
        let _ = self.engine.sync_copy();
    }
}

#[cfg(feature = "cuda")]
fn ensure_scratch_buf(
    slot: &mut Option<DeviceBuf>,
    cuda: &CudaEngineInner,
    need_bytes: usize,
) -> Result<CuDevicePtr> {
    let need = need_bytes.max(256);
    if slot.as_ref().is_none_or(|b| b.bytes() < need) {
        *slot = None;
        *slot = Some(DeviceBuf::alloc_on_stream(
            cuda.driver_arc(),
            cuda.device(),
            need,
            cuda.compute_stream(),
        )?);
    }
    Ok(slot.as_ref().expect("scratch allocated above").ptr())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn expand_gqa_kv_into(
    k_scratch: &mut Option<DeviceBuf>,
    v_scratch: &mut Option<DeviceBuf>,
    cuda: &CudaEngineInner,
    k_in: CuDevicePtr,
    v_in: CuDevicePtr,
    batch: usize,
    seq_k: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
) -> Result<(CuDevicePtr, CuDevicePtr)> {
    if heads_q == heads_kv {
        return Ok((k_in, v_in));
    }
    let stream = cuda.compute_stream();
    let ops = cuda.ops();
    let group = heads_q / heads_kv;
    let out_bytes = batch * seq_k * heads_q * head_dim * 2;
    let k_out = ensure_scratch_buf(k_scratch, cuda, out_bytes)?;
    let v_out = ensure_scratch_buf(v_scratch, cuda, out_bytes)?;

    // Vectorize along `head_dim` in 8-byte chunks whenever possible.
    let (elem_bytes, d_units) = if (head_dim * 2).is_multiple_of(8)
        && k_in.is_multiple_of(8)
        && v_in.is_multiple_of(8)
        && k_out.is_multiple_of(8)
        && v_out.is_multiple_of(8)
    {
        (8i32, head_dim / 4)
    } else {
        (2i32, head_dim)
    };
    let shape = [
        batch as i64,
        seq_k as i64,
        heads_kv as i64,
        group as i64,
        d_units as i64,
    ];
    let strides = [
        (seq_k * heads_kv * d_units) as i64,
        (heads_kv * d_units) as i64,
        d_units as i64,
        0i64,
        1i64,
    ];
    ops.copy_strided(k_in, k_out, &shape, &strides, elem_bytes, stream)?;
    ops.copy_strided(v_in, v_out, &shape, &strides, elem_bytes, stream)?;
    Ok((k_out, v_out))
}

/// Production `#![forbid(unsafe_code)]` CUDA GPU executor for MAGI-2 / DiT MoE models.
#[cfg(feature = "cuda")]
pub struct DitMoeGpuExecutor {
    nccl_comm: Option<Arc<NcclProcessRankComm>>,
    /// Cached Ulysses workspaces keyed by `(seq_q, seq_k, num_heads, head_dim, elem_bytes)`.
    ulysses_workspaces: HashMap<(usize, usize, usize, usize, usize), UlyssesRankWorkspace>,

    // Reusable scratch buffers for `linear_quantized` / `linear_int8_prequantized`:
    act_scratch: Option<DeviceBuf>,
    unpack_scratch: Option<DeviceBuf>,
    nvfp4_scale_scratch: Option<DeviceBuf>,
    pad_x_scratch: Option<DeviceBuf>,
    pad_y_scratch: Option<DeviceBuf>,
    f32_x_scratch: Option<DeviceBuf>,
    f32_y_scratch: Option<DeviceBuf>,
    swiglu_deinterleave_scratch: Option<DeviceBuf>,
    host_xfer_scratch: Option<DeviceBuf>,
    outlier_q2_scratch: Option<DeviceBuf>,
    outlier_y_tmp_scratch: Option<DeviceBuf>,

    // Reusable scratch buffers for `attention_with_sinks_gate` & block-window attention:
    lse_scratch: Option<DeviceBuf>,
    attn_ws_scratch: Option<DeviceBuf>,
    kv_exp_k_scratch: Option<DeviceBuf>,
    kv_exp_v_scratch: Option<DeviceBuf>,
    win_k_scratch: Option<DeviceBuf>,
    win_v_scratch: Option<DeviceBuf>,

    // Reusable scratch buffers for `moe_head_forward` (strictly disjoint from linear scratch):
    moe_logits_scratch: Option<DeviceBuf>,
    moe_router_bf16_scratch: Option<DeviceBuf>,
    moe_topk_idx_scratch: Option<DeviceBuf>,
    moe_topk_w_scratch: Option<DeviceBuf>,
    moe_counts_scratch: Option<DeviceBuf>,
    moe_offsets_scratch: Option<DeviceBuf>,
    moe_sorted_idx_scratch: Option<DeviceBuf>,
    moe_sorted_w_scratch: Option<DeviceBuf>,
    moe_inv_pos_scratch: Option<DeviceBuf>,
    moe_x_sorted_scratch: Option<DeviceBuf>,
    moe_y_sorted_scratch: Option<DeviceBuf>,
    moe_gate_up_scratch: Option<DeviceBuf>,
    moe_act_bf16_scratch: Option<DeviceBuf>,
    moe_act_i8_scratch: Option<DeviceBuf>,
    moe_offsets_pinned: Option<PinnedHostBuf>,

    metrics: DitStepMetrics,
    /// Last, so that it goes last: buffers are freed on its streams.
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl DitMoeGpuExecutor {
    /// Construct a single-GPU (default `rank = 0, world_size = 1`) executor over a live CUDA [`Engine`].
    pub fn new(engine: Arc<Engine>) -> Result<Self> {
        if !engine.is_cuda() {
            return Err(Error::CudaUnavailable(
                "DitMoeGpuExecutor requires a CUDA Engine".into(),
            ));
        }
        engine.bind_current_thread_context()?;
        Ok(Self {
            engine,
            nccl_comm: None,
            ulysses_workspaces: HashMap::new(),
            act_scratch: None,
            unpack_scratch: None,
            nvfp4_scale_scratch: None,
            pad_x_scratch: None,
            pad_y_scratch: None,
            f32_x_scratch: None,
            f32_y_scratch: None,
            swiglu_deinterleave_scratch: None,
            host_xfer_scratch: None,
            outlier_q2_scratch: None,
            outlier_y_tmp_scratch: None,
            lse_scratch: None,
            attn_ws_scratch: None,
            kv_exp_k_scratch: None,
            kv_exp_v_scratch: None,
            win_k_scratch: None,
            win_v_scratch: None,
            moe_logits_scratch: None,
            moe_router_bf16_scratch: None,
            moe_topk_idx_scratch: None,
            moe_topk_w_scratch: None,
            moe_counts_scratch: None,
            moe_offsets_scratch: None,
            moe_sorted_idx_scratch: None,
            moe_sorted_w_scratch: None,
            moe_inv_pos_scratch: None,
            moe_x_sorted_scratch: None,
            moe_y_sorted_scratch: None,
            moe_gate_up_scratch: None,
            moe_act_bf16_scratch: None,
            moe_act_i8_scratch: None,
            moe_offsets_pinned: None,
            metrics: DitStepMetrics::default(),
        })
    }

    /// Attach a multi-GPU [`NcclProcessRankComm`] for Ulysses SP and Head-EP All-to-All.
    pub fn with_nccl_comm(mut self, comm: Arc<NcclProcessRankComm>) -> Self {
        self.nccl_comm = Some(comm);
        self.ulysses_workspaces.clear();
        self
    }

    /// Attach or replace the multi-GPU [`NcclProcessRankComm`] on an existing executor.
    pub fn attach_nccl_comm(&mut self, comm: Option<Arc<NcclProcessRankComm>>) {
        self.nccl_comm = comm;
        self.ulysses_workspaces.clear();
    }

    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.nccl_comm.as_ref().map_or(0, |c| c.rank())
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.nccl_comm.as_ref().map_or(1, |c| c.world_size())
    }

    #[inline]
    pub fn metrics(&self) -> &DitStepMetrics {
        &self.metrics
    }

    #[inline]
    pub fn metrics_mut(&mut self) -> &mut DitStepMetrics {
        &mut self.metrics
    }

    /// Snapshot current metrics (including live VRAM high-water mark) and reset internal counters.
    pub fn take_metrics(&mut self) -> DitStepMetrics {
        self.sample_vram_peak();
        let out = self.metrics;
        self.metrics.reset();
        out
    }

    /// Synchronize the engine's compute stream.
    #[inline]
    pub fn sync_compute(&self) -> Result<()> {
        self.engine.sync_compute()
    }

    /// Sample live VRAM usage into `self.metrics.peak_vram_bytes`.
    pub fn sample_vram_peak(&mut self) {
        if let Some((used, _total)) = self.engine.mem_info() {
            self.metrics.update_peak_vram(used);
        }
    }

    // ------------------------------------------------------------------------
    // Safe Device Buffer & General DiT-MoE Tensor Operations
    // ------------------------------------------------------------------------

    /// Allocate a GPU buffer of at least `bytes` on this executor's compute stream.
    pub fn alloc_buf(&self, bytes: usize) -> Result<DitGpuBuf> {
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let buf = DeviceBuf::alloc_on_stream(
            cuda.driver_arc(),
            cuda.device(),
            bytes.max(256),
            cuda.compute_stream(),
        )?;
        Ok(DitGpuBuf(buf))
    }

    /// Allocate a zero-initialized GPU buffer of at least `bytes` on `compute_stream`.
    pub fn alloc_zero_buf(&self, bytes: usize) -> Result<DitGpuBuf> {
        let buf = self.alloc_buf(bytes)?;
        let cuda = self.engine.cuda_inner()?;
        buf.0.zero_async(cuda.compute_stream())?;
        Ok(buf)
    }

    /// Allocate a GPU buffer and synchronously upload `bytes` to it.
    pub fn upload_buf(&self, bytes: &[u8]) -> Result<DitGpuBuf> {
        let buf = self.alloc_buf(bytes.len())?;
        if !bytes.is_empty() {
            let cuda = self.engine.cuda_inner()?;
            buf.0.upload_at_sync(0, bytes, cuda.compute_stream())?;
        }
        Ok(buf)
    }

    /// Synchronously upload `bytes` into `dst` at `byte_offset`.
    pub fn upload_into(&self, dst: &DitGpuBuf, byte_offset: usize, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        dst.0.upload_at_sync(byte_offset, bytes, cuda.compute_stream())
    }

    /// Synchronously download `out.len()` bytes from `src` at `byte_offset`.
    pub fn download_from(
        &self,
        src: &DitGpuBuf,
        byte_offset: usize,
        out: &mut [u8],
    ) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        src.0.download_at_sync(byte_offset, out, cuda.compute_stream())
    }

    /// The experts [`Self::moe_head_forward`] last chose: `count` little-endian `i32`, `top_k` for each token.
    pub fn moe_last_experts(&self, count: usize) -> Result<Vec<u8>> {
        let buf = self.moe_topk_idx_scratch.as_ref().ok_or_else(|| Error::Config("no experts chosen yet".into()))?;
        let mut raw = vec![0u8; count * 4];
        self.engine.bind_current_thread_context()?;
        buf.download_at_sync(0, &mut raw, self.engine.cuda_inner()?.compute_stream())?;
        Ok(raw)
    }

    /// Async device-to-device byte copy on `compute_stream`.
    pub fn dtod_copy(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize) -> Result<()> {
        if bytes == 0 || dst == src {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        self.engine.cuda_inner()?.dtod_async(dst, src, bytes)
    }

    /// Async 2D strided device-to-device copy on `compute_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn memcpy_2d_dtod(
        &self,
        dst: CuDevicePtr,
        dst_pitch: usize,
        src: CuDevicePtr,
        src_pitch: usize,
        width_bytes: usize,
        height: usize,
    ) -> Result<()> {
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        self.engine.cuda_inner()?.memcpy_2d_dtod_async(
            dst,
            dst_pitch,
            0,
            src,
            src_pitch,
            0,
            width_bytes,
            height,
        )
    }

    /// Async zero-fill of `bytes` starting at `dst` on `compute_stream`.
    pub fn memset_zero(&self, dst: CuDevicePtr, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.driver_arc()
            .memset_d8_on_stream(dst, 0, bytes, cuda.compute_stream())
    }

    /// Warm the attached multi-GPU NCCL communicator on this executor's compute stream.
    pub fn warm_connect_nccl(&self) -> Result<()> {
        if let Some(comm) = &self.nccl_comm {
            self.engine.bind_current_thread_context()?;
            let stream = self.engine.cuda_inner()?.compute_stream();
            comm.warm_connect(Some(stream))?;
        }
        Ok(())
    }

    /// BF16 RMSNorm (standard `w * rms_norm(x)` or zero-centered `(1 + w) * rms_norm(x)`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_bf16(
        &self,
        x: CuDevicePtr,
        weight_bf16: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: usize,
        dim: usize,
        eps: f32,
        zero_centered: bool,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let stream = cuda.compute_stream();
        if zero_centered {
            cuda.ops()
                .zero_center_rms_norm_bf16(x, weight_bf16, out, rows as i64, dim as i32, eps, stream)
        } else {
            cuda.ops()
                .rms_norm_bf16(x, weight_bf16, out, rows as i64, dim as i32, eps, stream)
        }
    }

    /// Strict-FP32 RMSNorm (standard `w * rms_norm(x)` or zero-centered `(1 + w) * rms_norm(x)`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_f32(
        &self,
        x: CuDevicePtr,
        weight_f32: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: usize,
        dim: usize,
        eps: f32,
        zero_centered: bool,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let stream = cuda.compute_stream();
        if zero_centered {
            cuda.ops()
                .zero_center_rms_norm_f32(x, weight_f32, out, rows as i64, dim as i32, eps, stream)
        } else {
            cuda.ops()
                .rmsnorm_fp32(x, weight_f32, out, rows as i64, dim as i32, eps, stream)
        }
    }

    /// In-place partial BF16 RoPE (`rot_dim <= head_dim`, non-interleaved `(i, i + rot_dim/2)`
    /// leaving channels `rot_dim..head_dim` untouched, matching MAGI-2 `FourierRope`).
    #[allow(clippy::too_many_arguments)]
    pub fn partial_rope_bf16(
        &self,
        x: CuDevicePtr,
        cos_f32: CuDevicePtr,
        sin_f32: CuDevicePtr,
        batch: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
    ) -> Result<()> {
        if batch == 0 || seq == 0 || heads == 0 || rot_dim == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops().vit_rope_nd_f32_bf16(
            x,
            None,
            cos_f32,
            sin_f32,
            batch as i32,
            seq as i32,
            0,
            heads as i32,
            head_dim as i32,
            rot_dim as i32,
            0,
            0,
            false,
            false,
            cuda.compute_stream(),
        )
    }

    /// Clamped SwiGLU7 over BF16 `[rows, 2 * inner_dim]` -> `[rows, inner_dim]`, supporting both
    /// `SplitHalves` (`interleaved = false`, Flagship / MoE slabs) and `Interleaved`
    /// (`interleaved = true`, Preview / Refiner dense, shared, and modality MLPs).
    pub fn swiglu7_bf16(
        &mut self,
        gate_up: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        inner_dim: usize,
        interleaved: bool,
    ) -> Result<()> {
        if rows == 0 || inner_dim == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let stream = cuda.compute_stream();
        let src_split = if interleaved {
            let tmp = ensure_scratch_buf(
                &mut self.swiglu_deinterleave_scratch,
                cuda,
                rows * 2 * inner_dim * 2,
            )?;
            let shape = [rows as i64, 2i64, inner_dim as i64];
            let strides = [(2 * inner_dim) as i64, 1i64, 2i64];
            cuda.ops().copy_strided(gate_up, tmp, &shape, &strides, 2, stream)?;
            tmp
        } else {
            gate_up
        };
        cuda.ops().swiglu7_bf16(
            src_split,
            None,
            out,
            rows as i64,
            inner_dim as i32,
            (2 * inner_dim) as i64,
            inner_dim as i64,
            true,
            stream,
        )
    }

    /// In-place BF16 residual addition `x[rows, dim] += sub[rows, dim]`.
    pub fn add_residual_bf16(
        &self,
        x_inplace: CuDevicePtr,
        sub: CuDevicePtr,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops().gated_residual_bf16(
            x_inplace,
            sub,
            None,
            rows as i64,
            dim as i32,
            rows as i64,
            cuda.compute_stream(),
        )
    }

    /// In-place BF16 row-broadcast bias add `y[r, c] += bias[c]`.
    pub fn add_bias_bf16(
        &self,
        y_inplace: CuDevicePtr,
        bias: CuDevicePtr,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops()
            .add_bias_bf16(y_inplace, bias, rows as i64, dim as i32, cuda.compute_stream())
    }

    /// In-place FP32 row-broadcast bias add `y[r, c] += bias[c]`.
    pub fn add_bias_f32(
        &self,
        y_inplace: CuDevicePtr,
        bias: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops()
            .add_bias_f32(y_inplace, bias, rows as i64, cols as i32, cuda.compute_stream())
    }

    /// In-place FP32 scalar multiply `x[0..count] *= scale`.
    pub fn scale_f32_inplace(
        &self,
        x_inplace: CuDevicePtr,
        scale: f32,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops()
            .scale_f32_inplace(x_inplace, scale, count as i64, cuda.compute_stream())
    }

    /// Cast `count` elements from BF16 to FP32.
    pub fn cast_bf16_to_f32(
        &self,
        src_bf16: CuDevicePtr,
        dst_f32: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops()
            .cast_dtype(src_bf16, dst_f32, count as i64, 1, 0, cuda.compute_stream())
    }

    /// Cast `count` elements from FP32 to BF16.
    pub fn cast_f32_to_bf16(
        &self,
        src_f32: CuDevicePtr,
        dst_bf16: CuDevicePtr,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops()
            .cast_dtype(src_f32, dst_bf16, count as i64, 0, 1, cuda.compute_stream())
    }

    /// General ND strided-to-contiguous copy on GPU (`elem_bytes` in `{1, 2, 4, 8}`).
    pub fn copy_strided(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        shape: &[i64],
        strides: &[i64],
        elem_bytes: i32,
    ) -> Result<()> {
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops()
            .copy_strided(src, dst, shape, strides, elem_bytes, cuda.compute_stream())
    }

    /// Single-launch BF16 row gather `out[i] = src[indices_i32[i]]`.
    pub fn gather_rows_bf16(
        &self,
        src: CuDevicePtr,
        indices_i32: CuDevicePtr,
        out: CuDevicePtr,
        num_out_rows: usize,
        cols: usize,
    ) -> Result<()> {
        if num_out_rows == 0 || cols == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops().gather_rows_bf16(
            src,
            indices_i32,
            out,
            num_out_rows as i64,
            cols as i32,
            cuda.compute_stream(),
        )
    }

    /// BF16 inputs -> FP32 output linear `Y_f32[m, n] = X_bf16[m, k] @ W_bf16[n, k]^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_to_f32(
        &self,
        x_bf16: CuDevicePtr,
        w_bf16: CuDevicePtr,
        out_f32: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.cublas().linear_bf16_to_f32(
            x_bf16,
            w_bf16,
            out_f32,
            m,
            n,
            k,
            cuda.cublas_workspace(),
            cuda.compute_stream(),
        )
    }

    /// Strict IEEE FP32 linear `Y_f32[m, n] = X_f32[m, k] @ W_f32[n, k]^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32(
        &self,
        x_f32: CuDevicePtr,
        w_f32: CuDevicePtr,
        out_f32: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.cublas().linear_f32(
            x_f32,
            w_f32,
            out_f32,
            m,
            n,
            k,
            cuda.cublas_workspace(),
            cuda.compute_stream(),
        )
    }

    /// FP32 `sigmoid(x)` (or `2 * sigmoid(x)` when `scale_by_two == true`) on `count` elements.
    /// Uses `conv_vae_ops.unary` on GPU when exported by the sidecar, with an exact safe host
    /// fallback if `conv_vae_ops` is absent.
    pub fn sigmoid_f32(
        &mut self,
        src_f32: CuDevicePtr,
        dst_f32: CuDevicePtr,
        count: usize,
        scale_by_two: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let stream = cuda.compute_stream();
        let op = if scale_by_two { 3 } else { 2 };
        if let Some(cv) = cuda.conv_vae_ops()
            && cv
                .unary(crate::DType::F32, src_f32, dst_f32, op, 0.0, count, stream)
                .is_ok()
        {
            return Ok(());
        }
        // Safe host fallback for small `[S, 4]` mHC gate buffers when `conv_vae` unary is absent.
        let bytes = count * 4;
        let xfer_ptr = ensure_scratch_buf(&mut self.host_xfer_scratch, cuda, bytes)?;
        cuda.dtod_async(xfer_ptr, src_f32, bytes)?;
        let mut raw = vec![0u8; bytes];
        self.host_xfer_scratch
            .as_ref()
            .expect("host_xfer_scratch allocated")
            .download_at_sync(0, &mut raw, stream)?;
        let mult = if scale_by_two { 2.0_f32 } else { 1.0_f32 };
        for chunk in raw.chunks_exact_mut(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let y = mult * exact_sigmoid_f32(v);
            chunk.copy_from_slice(&y.to_le_bytes());
        }
        self.host_xfer_scratch
            .as_ref()
            .expect("host_xfer_scratch allocated")
            .upload_at_sync(0, &raw, stream)?;
        cuda.dtod_async(dst_f32, xfer_ptr, bytes)
    }

    /// Outlier-protected linear projection for tiny Audio/Text slices (`< 0.5%` of tokens):
    /// - For `Bf16`, `F32`, and block-16 microscaled `NvFp4`: delegates directly to [`Self::linear_quantized`].
    /// - For ConvRot-INT8 family (`Int8ConvRot`, `W4a8ConvRot`, `Int4ConvRot`): decomposes the
    ///   exact `H_256`-rotated FP32 activations into two residual INT8 planes (`q1 * s1 + q2 * s2`,
    ///   16-bit effective dynamic range, `max_err <= amax / 64,516` — 250x better than BF16) and
    ///   sums both Tensor Core GEMMs so audio activation outliers never clip, with zero extra
    ///   weight VRAM.
    pub fn linear_quantized_outlier_protected(
        &mut self,
        x_bf16: CuDevicePtr,
        weight: &QuantLinearWeight,
        y_bf16: CuDevicePtr,
        m: usize,
    ) -> Result<()> {
        let n = weight.out_features;
        let k = weight.in_features;
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if !weight.format.is_convrot_int8_family() || !k.is_multiple_of(256) {
            return self.linear_quantized(x_bf16, weight, y_bf16, m);
        }

        self.engine.bind_current_thread_context()?;
        let x_bytes = m * k * 2;
        let mut raw_x = vec![0u8; x_bytes];
        {
            let cuda = self.engine.cuda_inner()?;
            let xfer_ptr = ensure_scratch_buf(&mut self.host_xfer_scratch, cuda, x_bytes)?;
            cuda.dtod_async(xfer_ptr, x_bf16, x_bytes)?;
            self.host_xfer_scratch
                .as_ref()
                .expect("host_xfer_scratch allocated")
                .download_at_sync(0, &mut raw_x, cuda.compute_stream())?;
        }

        let mut x_rot: Vec<f32> = raw_x
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        kron_regular_h4_256_f32(&mut x_rot)?;

        let (scales_off, total_bytes) = act_quant_layout(WeightEncoding::Int8, m, k)
            .ok_or_else(|| Error::Config(format!("Int8 act_quant_layout overflow ({m}, {k})")))?;
        let total = total_bytes as usize;
        let s_off = scales_off as usize;
        let mut plane1 = vec![0u8; total];
        let mut plane2 = vec![0u8; total];

        for row in 0..m {
            let src = &x_rot[row * k..(row + 1) * k];
            let amax1 = src.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let s1 = (amax1 / 127.0_f32).max(1e-12_f32);
            let inv1 = 1.0_f32 / s1;

            let mut resid = vec![0.0_f32; k];
            let mut amax2 = 0.0_f32;
            let dst1 = &mut plane1[row * k..(row + 1) * k];
            for j in 0..k {
                let q1 = (src[j] * inv1).clamp(-127.0_f32, 127.0_f32).round_ties_even() as i8;
                dst1[j] = q1 as u8;
                let r = src[j] - (q1 as f32) * s1;
                resid[j] = r;
                amax2 = amax2.max(r.abs());
            }
            plane1[s_off + row * 4..s_off + (row + 1) * 4].copy_from_slice(&s1.to_le_bytes());

            let s2 = (amax2 / 127.0_f32).max(1e-12_f32);
            let inv2 = 1.0_f32 / s2;
            let dst2 = &mut plane2[row * k..(row + 1) * k];
            for j in 0..k {
                let q2 = (resid[j] * inv2).clamp(-127.0_f32, 127.0_f32).round_ties_even() as i8;
                dst2[j] = q2 as u8;
            }
            plane2[s_off + row * 4..s_off + (row + 1) * 4].copy_from_slice(&s2.to_le_bytes());
        }

        let (q1_ptr, q2_ptr, y_tmp_ptr, w_i8, w_scale) = {
            let cuda = self.engine.cuda_inner()?;
            let stream = cuda.compute_stream();
            let q1_p = ensure_scratch_buf(&mut self.act_scratch, cuda, total)?;
            let q2_p = ensure_scratch_buf(&mut self.outlier_q2_scratch, cuda, total)?;
            let y_tmp_p = ensure_scratch_buf(&mut self.outlier_y_tmp_scratch, cuda, m * n * 2)?;
            self.act_scratch
                .as_ref()
                .expect("act_scratch allocated")
                .upload_at_sync(0, &plane1, stream)?;
            self.outlier_q2_scratch
                .as_ref()
                .expect("outlier_q2_scratch allocated")
                .upload_at_sync(0, &plane2, stream)?;

            let w_scale = weight.scale_ptr.ok_or_else(|| {
                Error::Config(format!(
                    "{:?} linear requires scale_ptr (per-row F32 w_scale)",
                    weight.format
                ))
            })?;
            let sms = self.engine.sm_count();
            let ops = cuda.ops();
            let w_i8 = match weight.format {
                DitQuantFormat::Int8ConvRot => weight.weight_ptr,
                DitQuantFormat::W4a8ConvRot => {
                    let group_scales = weight.aux_ptr.ok_or_else(|| {
                        Error::Config("W4a8ConvRot linear requires aux_ptr (group_scales)".into())
                    })?;
                    let codebook = weight.codebook_ptr.ok_or_else(|| {
                        Error::Config("W4a8ConvRot linear requires codebook_ptr".into())
                    })?;
                    let unpack_ptr = ensure_scratch_buf(&mut self.unpack_scratch, cuda, n * k)?;
                    ops.w4a8_unpack(
                        weight.weight_ptr,
                        group_scales,
                        codebook,
                        unpack_ptr,
                        n as i32,
                        k as i32,
                        1,
                        sms,
                        stream,
                    )?;
                    unpack_ptr
                }
                DitQuantFormat::Int4ConvRot => {
                    let unpack_ptr = ensure_scratch_buf(&mut self.unpack_scratch, cuda, n * k)?;
                    ops.int4_convrot_unpack_to_int8(
                        weight.weight_ptr,
                        unpack_ptr,
                        n as i32,
                        k as i32,
                        sms,
                        stream,
                    )?;
                    unpack_ptr
                }
                _ => unreachable!("checked is_convrot_int8_family above"),
            };
            (q1_p, q2_p, y_tmp_p, w_i8, w_scale)
        };

        let cuda = self.engine.cuda_inner()?;
        let stream = cuda.compute_stream();
        let ops = cuda.ops();
        let sms = self.engine.sm_count();
        let ws = cuda.cublas_workspace();

        ops.int8_mma_sync_gemm_with_bias(
            q1_ptr,
            w_i8,
            q1_ptr + scales_off,
            w_scale,
            weight.bias_ptr,
            y_bf16,
            n as i64,
            false,
            m as i32,
            n as i32,
            k as i32,
            sms,
            -1,
            ws,
            stream,
        )?;
        ops.int8_mma_sync_gemm_with_bias(
            q2_ptr,
            w_i8,
            q2_ptr + scales_off,
            w_scale,
            None,
            y_tmp_ptr,
            n as i64,
            false,
            m as i32,
            n as i32,
            k as i32,
            sms,
            -1,
            ws,
            stream,
        )?;
        ops.gated_residual_bf16(
            y_bf16,
            y_tmp_ptr,
            None,
            m as i64,
            n as i32,
            m as i64,
            stream,
        )
    }

    /// Execute Refiner-7B 3D local block-window FlashAttention (+ optional global text queries and
    /// sigmoid output gate), supporting both single-GPU (`P = 1`) and multi-GPU Ulysses SP (`P > 1`).
    ///
    /// Expects `q`/`k`/`v` with video tokens already grouped in 3D-block order (`0..video_tokens`)
    /// followed by global text tokens (`text_q_start..text_q_start + text_q_count`), and
    /// precomputed GPU `i32` neighbor index lists per block.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_block_window_bf16(
        &mut self,
        q_bf16: CuDevicePtr,
        k_bf16: CuDevicePtr,
        v_bf16: CuDevicePtr,
        out_bf16: CuDevicePtr,
        gate: Option<CuDevicePtr>,
        cfg: DitAttentionConfig,
        block_q_starts: &[usize],
        block_q_counts: &[usize],
        block_kv_indices_i32: &[CuDevicePtr],
        block_kv_counts: &[usize],
        text_q_start: usize,
        text_q_count: usize,
    ) -> Result<()> {
        self.engine.bind_current_thread_context()?;
        let t0 = Instant::now();
        let distributed = cfg.use_ulysses_sp && self.world_size() > 1;

        let (q_full, k_full, v_full, o_full, eff_hq, eff_hkv, ws_key_opt) = if !distributed {
            (
                q_bf16,
                k_bf16,
                v_bf16,
                out_bf16,
                cfg.heads_q,
                cfg.heads_kv,
                None,
            )
        } else {
            let comm = self
                .nccl_comm
                .as_ref()
                .cloned()
                .ok_or_else(|| Error::Config("Ulysses SP requires attached NcclProcessRankComm".into()))?;
            let rank = comm.rank();
            self.ensure_ulysses_workspace(cfg.seq_q, cfg.seq_k, cfg.heads_q, cfg.head_dim, 2)?;
            let ws_key = (cfg.seq_q, cfg.seq_k, cfg.heads_q, cfg.head_dim, 2usize);
            let (s_k_local, h_cnt, qh, kh, vh, oh) = {
                let ws = self
                    .ulysses_workspaces
                    .get(&ws_key)
                    .ok_or_else(|| Error::Kernel("Ulysses workspace missing".into()))?;
                (
                    ws.cross_plan().kv_seq_count(rank),
                    ws.cross_plan().head_count(rank),
                    ws.q_heads().ptr(),
                    ws.k_heads().ptr(),
                    ws.v_heads().ptr(),
                    ws.o_heads().ptr(),
                )
            };
            let (k_seq_eff, v_seq_eff) = if cfg.heads_kv < cfg.heads_q && s_k_local > 0 {
                let cuda = self.engine.cuda_inner()?;
                expand_gqa_kv_into(
                    &mut self.kv_exp_k_scratch,
                    &mut self.kv_exp_v_scratch,
                    cuda,
                    k_bf16,
                    v_bf16,
                    1,
                    s_k_local,
                    cfg.heads_q,
                    cfg.heads_kv,
                    cfg.head_dim,
                )?
            } else {
                (k_bf16, v_bf16)
            };
            let t_comm = Instant::now();
            {
                let cuda = self.engine.cuda_inner()?;
                let rank_comm = comm.as_rank_comm()?;
                let ws = self
                    .ulysses_workspaces
                    .get(&ws_key)
                    .ok_or_else(|| Error::Kernel("Ulysses workspace missing".into()))?;
                cuda.with_runtime(|rt| {
                    ws.all_to_all_qkv_seq_to_heads(rt, Some(&rank_comm), q_bf16, k_seq_eff, v_seq_eff)
                })?;
            }
            self.metrics.comm_ms += t_comm.elapsed().as_secs_f64() * 1e3;
            (qh, kh, vh, oh, h_cnt, h_cnt, Some((ws_key, comm)))
        };

        if eff_hq > 0 {
            let max_kv = block_kv_counts.iter().copied().max().unwrap_or(0);
            let kv_cols = eff_hkv * cfg.head_dim;
            let q_row_bytes = eff_hq * cfg.head_dim * 2;
            let (k_win_ptr, v_win_ptr) = if max_kv > 0 {
                let cuda = self.engine.cuda_inner()?;
                let bytes = max_kv * kv_cols * 2;
                (
                    ensure_scratch_buf(&mut self.win_k_scratch, cuda, bytes)?,
                    ensure_scratch_buf(&mut self.win_v_scratch, cuda, bytes)?,
                )
            } else {
                (0, 0)
            };

            let cuda = self.engine.cuda_inner()?;
            let stream = cuda.compute_stream();
            let ops = cuda.ops();

            for i in 0..block_q_starts.len() {
                let q_cnt = block_q_counts[i];
                let kv_cnt = block_kv_counts[i];
                if q_cnt == 0 || kv_cnt == 0 {
                    continue;
                }
                let q_off = (block_q_starts[i] * q_row_bytes) as u64;
                ops.gather_rows_bf16(
                    k_full,
                    block_kv_indices_i32[i],
                    k_win_ptr,
                    kv_cnt as i64,
                    kv_cols as i32,
                    stream,
                )?;
                ops.gather_rows_bf16(
                    v_full,
                    block_kv_indices_i32[i],
                    v_win_ptr,
                    kv_cnt as i64,
                    kv_cols as i32,
                    stream,
                )?;
                ops.flash_sdpa_bf16_lse(
                    q_full + q_off,
                    k_win_ptr,
                    v_win_ptr,
                    o_full + q_off,
                    None,
                    1,
                    eff_hq as i32,
                    eff_hkv as i32,
                    q_cnt as i32,
                    kv_cnt as i32,
                    cfg.head_dim as i32,
                    0,
                    0,
                    0,
                    0,
                    cfg.scale,
                    false,
                    stream,
                )?;
            }

            if text_q_count > 0 {
                let q_off = (text_q_start * q_row_bytes) as u64;
                ops.flash_sdpa_bf16_lse(
                    q_full + q_off,
                    k_full,
                    v_full,
                    o_full + q_off,
                    None,
                    1,
                    eff_hq as i32,
                    eff_hkv as i32,
                    text_q_count as i32,
                    cfg.seq_k as i32,
                    cfg.head_dim as i32,
                    0,
                    0,
                    0,
                    0,
                    cfg.scale,
                    false,
                    stream,
                )?;
            }
        }

        let s_q_local = if let Some((ws_key, comm)) = ws_key_opt {
            let t_comm = Instant::now();
            let sq_r = {
                let cuda = self.engine.cuda_inner()?;
                let rank_comm = comm.as_rank_comm()?;
                let ws = self
                    .ulysses_workspaces
                    .get(&ws_key)
                    .ok_or_else(|| Error::Kernel("Ulysses workspace missing".into()))?;
                let sq = ws.cross_plan().q_seq_count(comm.rank());
                cuda.with_runtime(|rt| {
                    ws.all_to_all_heads_to_seq(rt, Some(&rank_comm), o_full, out_bf16)
                })?;
                sq
            };
            self.metrics.comm_ms += t_comm.elapsed().as_secs_f64() * 1e3;
            sq_r
        } else {
            cfg.seq_q
        };

        if let Some(gate_ptr) = gate
            && s_q_local > 0
        {
            let cuda = self.engine.cuda_inner()?;
            cuda.ops().attention_apply_sinks_gate(
                out_bf16,
                None,
                None,
                Some(gate_ptr),
                cfg.gate_is_f32,
                cfg.gate_per_head,
                true,
                1,
                s_q_local as i32,
                cfg.heads_q as i32,
                cfg.head_dim as i32,
                0,
                cuda.compute_stream(),
            )?;
        }

        self.metrics.attn_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Quantized & Dense Linear Projections
    // ------------------------------------------------------------------------

    /// Execute `Y_bf16[m, n] = X_bf16[m, k] @ W[n, k]^T (+ bias)` across all 6 [`DitQuantFormat`]
    /// lanes:
    /// - `Bf16`: cuBLASLt BF16 (with fused bias epilogue when aligned & supported).
    /// - `F32`: cast -> strict IEEE cuBLASLt F32 -> cast (+ bias).
    /// - `NvFp4`: `nvfp4_quantize` + `cublas.linear_nvfp4`, automatically zero-padding `m` up to a
    ///   multiple of 16 when `m % 16 != 0` and slicing exact `m` output rows back cleanly.
    /// - `Int8ConvRot`: `int8_rotate_quantize` + `int8_mma_sync_gemm_with_bias`.
    /// - `W4a8ConvRot`: `int8_rotate_quantize` + `w4a8_unpack` into reusable scratch + `int8_mma_sync_gemm_with_bias`.
    /// - `Int4ConvRot`: `int8_rotate_quantize` + `int4_convrot_unpack_to_int8` into reusable scratch + `int8_mma_sync_gemm_with_bias`.
    pub fn linear_quantized(
        &mut self,
        x_bf16: CuDevicePtr,
        weight: &QuantLinearWeight,
        y_bf16: CuDevicePtr,
        m: usize,
    ) -> Result<()> {
        let n = weight.out_features;
        let k = weight.in_features;
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let stream = cuda.compute_stream();
        let ops = cuda.ops();
        let cublas = cuda.cublas();
        let ws = cuda.cublas_workspace();

        match weight.format {
            DitQuantFormat::Bf16 => {
                if let Some(bias) = weight.bias_ptr {
                    if !cublas.try_linear_bf16_with_bias(
                        x_bf16,
                        weight.weight_ptr,
                        bias,
                        y_bf16,
                        m,
                        n,
                        k,
                        ws,
                        stream,
                    )? {
                        cublas.linear_bf16(x_bf16, weight.weight_ptr, y_bf16, m, n, k, ws, stream)?;
                        ops.add_bias_bf16(y_bf16, bias, m as i64, n as i32, stream)?;
                    }
                } else {
                    cublas.linear_bf16(x_bf16, weight.weight_ptr, y_bf16, m, n, k, ws, stream)?;
                }
            }
            DitQuantFormat::F32 => {
                let f32_x = ensure_scratch_buf(&mut self.f32_x_scratch, cuda, m * k * 4)?;
                let f32_y = ensure_scratch_buf(&mut self.f32_y_scratch, cuda, m * n * 4)?;
                ops.cast_dtype(x_bf16, f32_x, (m * k) as i64, 1, 0, stream)?;
                cublas.linear_f32(f32_x, weight.weight_ptr, f32_y, m, n, k, ws, stream)?;
                ops.cast_dtype(f32_y, y_bf16, (m * n) as i64, 0, 1, stream)?;
                if let Some(bias) = weight.bias_ptr {
                    ops.add_bias_bf16(y_bf16, bias, m as i64, n as i32, stream)?;
                }
            }
            DitQuantFormat::NvFp4 => {
                let w_scales_raw = weight.scale_ptr.ok_or_else(|| {
                    Error::Config("NvFp4 linear requires scale_ptr (w_scales)".into())
                })?;
                let alpha = weight.aux_ptr.ok_or_else(|| {
                    Error::Config("NvFp4 linear requires aux_ptr (device F32 alpha / scale_2)".into())
                })?;
                // Canonical `cozytensors/2` stores NVFP4 scales in `row_major`; cuBLASLt requires
                // `cublas_128x4` tile order. Tile on GPU via 4D `copy_strided` when streaming raw
                // `DirectDisk` slabs (`n % 128 == 0 && (k / 16) % 4 == 0`).
                let w_scales = if weight.scale_is_row_major {
                    let blocks = k / 16;
                    if !n.is_multiple_of(128) || !blocks.is_multiple_of(4) {
                        return Err(Error::Config(format!(
                            "NvFp4 GPU row_major->cublas_128x4 tiling requires n ({n}) % 128 == 0 \
                             and (k/16) ({blocks}) % 4 == 0; pre-tile scales on host instead"
                        )));
                    }
                    let tiled = ensure_scratch_buf(&mut self.nvfp4_scale_scratch, cuda, n * blocks)?;
                    let w4 = (blocks / 4) as i64;
                    let shape = [(n / 128) as i64, w4, 32, 4];
                    let strides = [128 * w4, 1, w4, 32 * w4];
                    ops.copy_strided(w_scales_raw, tiled, &shape, &strides, 4, stream)?;
                    tiled
                } else {
                    w_scales_raw
                };
                let m_pad = m.next_multiple_of(16);
                let (x_eff, y_eff) = if m == m_pad {
                    (x_bf16, y_bf16)
                } else {
                    let x_bytes = m * k * 2;
                    let pad_x_bytes = m_pad * k * 2;
                    let pad_y_bytes = m_pad * n * 2;
                    let px = ensure_scratch_buf(&mut self.pad_x_scratch, cuda, pad_x_bytes)?;
                    let py = ensure_scratch_buf(&mut self.pad_y_scratch, cuda, pad_y_bytes)?;
                    cuda.dtod_async(px, x_bf16, x_bytes)?;
                    cuda.driver_arc().memset_d8_on_stream(
                        px + x_bytes as u64,
                        0,
                        pad_x_bytes - x_bytes,
                        stream,
                    )?;
                    (px, py)
                };

                let (scales_off, total_bytes) = act_quant_layout(WeightEncoding::NvFp4, m_pad, k)
                    .ok_or_else(|| Error::Config(format!("NvFp4 act_quant_layout overflow ({m_pad}, {k})")))?;
                let q_base = ensure_scratch_buf(&mut self.act_scratch, cuda, total_bytes as usize)?;
                let q_scales = q_base + scales_off;
                let [one, zero] = cuda.one_zero();
                ops.nvfp4_quantize(x_eff, one, q_base, q_scales, m_pad as i32, k as i32, stream)?;

                // cuBLASLt NVFP4 bias epilogue requires 16-byte aligned bias pointer.
                let (fused_bias, deferred_bias) = match weight.bias_ptr {
                    Some(b) if b.is_multiple_of(16) => (Some(b), None),
                    Some(b) => (None, Some(b)),
                    None => (None, None),
                };
                cublas.linear_nvfp4(
                    [q_base, q_scales],
                    [weight.weight_ptr, w_scales, alpha],
                    zero,
                    fused_bias,
                    y_eff,
                    [m_pad, n, k],
                    ws,
                    stream,
                )?;

                if m != m_pad {
                    cuda.dtod_async(y_bf16, y_eff, m * n * 2)?;
                }
                if let Some(bias) = deferred_bias {
                    ops.add_bias_bf16(y_bf16, bias, m as i64, n as i32, stream)?;
                }
            }
            DitQuantFormat::Int8ConvRot | DitQuantFormat::W4a8ConvRot | DitQuantFormat::Int4ConvRot => {
                let (scales_off, total_bytes) = act_quant_layout(WeightEncoding::Int8, m, k)
                    .ok_or_else(|| Error::Config(format!("Int8 act_quant_layout overflow ({m}, {k})")))?;
                let q_base = ensure_scratch_buf(&mut self.act_scratch, cuda, total_bytes as usize)?;
                let q_scales = q_base + scales_off;
                ops.int8_rotate_quantize(x_bf16, q_base, q_scales, m as i32, k as i32, None, stream)?;
                self.linear_int8_prequantized(q_base, q_scales, weight, y_bf16, m)?;
            }
        }
        Ok(())
    }

    /// Execute an `Int8ConvRot` / `W4a8ConvRot` / `Int4ConvRot` linear projection from already
    /// ConvRot-256 rotated & quantized INT8 activations `(q_i8, q_scales_f32)` (e.g., produced
    /// directly by `swiglu7_convrot256_quantize_int8` in MoE FFN `down_proj`).
    pub fn linear_int8_prequantized(
        &mut self,
        q_i8: CuDevicePtr,
        q_scales_f32: CuDevicePtr,
        weight: &QuantLinearWeight,
        y_bf16: CuDevicePtr,
        m: usize,
    ) -> Result<()> {
        let n = weight.out_features;
        let k = weight.in_features;
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        let stream = cuda.compute_stream();
        let ops = cuda.ops();
        let sms = self.engine.sm_count();
        let ws = cuda.cublas_workspace();

        let w_scale = weight.scale_ptr.ok_or_else(|| {
            Error::Config(format!("{:?} linear requires scale_ptr (per-row F32 w_scale)", weight.format))
        })?;
        let w_i8 = match weight.format {
            DitQuantFormat::Int8ConvRot => weight.weight_ptr,
            DitQuantFormat::W4a8ConvRot => {
                let group_scales = weight.aux_ptr.ok_or_else(|| {
                    Error::Config("W4a8ConvRot linear requires aux_ptr (E4M3 group_scales)".into())
                })?;
                let codebook = weight.codebook_ptr.ok_or_else(|| {
                    Error::Config("W4a8ConvRot linear requires codebook_ptr (F32[16])".into())
                })?;
                let unpack_ptr = ensure_scratch_buf(&mut self.unpack_scratch, cuda, n * k)?;
                ops.w4a8_unpack(
                    weight.weight_ptr,
                    group_scales,
                    codebook,
                    unpack_ptr,
                    n as i32,
                    k as i32,
                    1,
                    sms,
                    stream,
                )?;
                unpack_ptr
            }
            DitQuantFormat::Int4ConvRot => {
                let unpack_ptr = ensure_scratch_buf(&mut self.unpack_scratch, cuda, n * k)?;
                ops.int4_convrot_unpack_to_int8(
                    weight.weight_ptr,
                    unpack_ptr,
                    n as i32,
                    k as i32,
                    sms,
                    stream,
                )?;
                unpack_ptr
            }
            other => {
                return Err(Error::Config(format!(
                    "linear_int8_prequantized only supports ConvRot INT8/W4A8/INT4 weights (got {other:?})"
                )));
            }
        };

        ops.int8_mma_sync_gemm_with_bias(
            q_i8,
            w_i8,
            q_scales_f32,
            w_scale,
            weight.bias_ptr,
            y_bf16,
            n as i64,
            false,
            m as i32,
            n as i32,
            k as i32,
            sms,
            -1,
            ws,
            stream,
        )
    }

    // ------------------------------------------------------------------------
    // Manifold-Constrained Hyper-Connections (mHC, 4 streams)
    // ------------------------------------------------------------------------

    /// 20-iteration Sinkhorn-Knopp doubly-stochastic projection `[num_tokens, 4, 4]` FP32.
    pub fn mhc_sinkhorn20_4x4(
        &self,
        logits_f32: CuDevicePtr,
        out_f32: CuDevicePtr,
        num_tokens: usize,
        row_softmax_init: bool,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops().mhc_sinkhorn20_4x4(
            logits_f32,
            out_f32,
            num_tokens as i64,
            row_softmax_init,
            cuda.compute_stream(),
        )
    }

    /// 4-stream pre-mix `out[t, c] = sum_{s=0..4} h_pre[t, s] * x[t, s, c]` (BF16 I/O, FP32 weights).
    pub fn mhc_pre_mix4(
        &self,
        x_bf16: CuDevicePtr,
        h_pre_f32: CuDevicePtr,
        out_bf16: CuDevicePtr,
        num_tokens: usize,
        channels: usize,
    ) -> Result<()> {
        if num_tokens == 0 || channels == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops().mhc_pre_mix4(
            x_bf16,
            h_pre_f32,
            out_bf16,
            num_tokens as i64,
            channels as i32,
            cuda.compute_stream(),
        )
    }

    /// 4-stream post-update `out[t, i, c] = sum_j h_res[t, i, j] * x[t, j, c] + h_post[t, i] * branch[t, c]`
    /// (BF16 I/O, safe in-place when `out_bf16 == x_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_post_update4(
        &self,
        x_bf16: CuDevicePtr,
        branch_out_bf16: CuDevicePtr,
        h_res_f32: CuDevicePtr,
        h_post_f32: CuDevicePtr,
        out_bf16: CuDevicePtr,
        num_tokens: usize,
        channels: usize,
    ) -> Result<()> {
        if num_tokens == 0 || channels == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        let cuda = self.engine.cuda_inner()?;
        cuda.ops().mhc_post_update4(
            x_bf16,
            branch_out_bf16,
            h_res_f32,
            h_post_f32,
            out_bf16,
            num_tokens as i64,
            channels as i32,
            cuda.compute_stream(),
        )
    }

    // ------------------------------------------------------------------------
    // Attention with Learned Zero-Value Softmax Sinks + Sigmoid Output Gate
    // + Optional Multi-GPU Ulysses Sequence Parallelism
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn run_local_attention_core(
        &mut self,
        backend: DitAttentionBackend,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        sinks: Option<CuDevicePtr>,
        gate: Option<CuDevicePtr>,
        gate_is_f32: bool,
        gate_per_head: bool,
        batch: usize,
        heads_q: usize,
        heads_kv: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        scale: f32,
        causal: bool,
    ) -> Result<()> {
        let cuda = self.engine.cuda_inner()?;
        let stream = cuda.compute_stream();
        let ops = cuda.ops();

        let lse_opt = if sinks.is_some() {
            let lse_bytes = batch * heads_q * seq_q * 4;
            Some(ensure_scratch_buf(&mut self.lse_scratch, cuda, lse_bytes)?)
        } else {
            None
        };

        let lse_layout_bhs = match backend {
            DitAttentionBackend::FlashBf16Lse => {
                ops.flash_sdpa_bf16_lse(
                    q,
                    k,
                    v,
                    out,
                    lse_opt,
                    batch as i32,
                    heads_q as i32,
                    heads_kv as i32,
                    seq_q as i32,
                    seq_k as i32,
                    head_dim as i32,
                    0,
                    0,
                    0,
                    0,
                    scale,
                    causal,
                    stream,
                )?;
                true
            }
            DitAttentionBackend::SageInt8Dense | DitAttentionBackend::SageFp8Dense => {
                if causal {
                    return Err(Error::Unsupported(format!(
                        "{backend:?} does not support causal masking; use DitAttentionBackend::FlashBf16Lse"
                    )));
                }
                let mode = match backend {
                    DitAttentionBackend::SageInt8Dense => StrassenAttnDesc::MODE_INT8_DENSE,
                    DitAttentionBackend::SageFp8Dense => StrassenAttnDesc::MODE_FP8_DENSE,
                    DitAttentionBackend::FlashBf16Lse => unreachable!(),
                };
                let (k_eff, v_eff) = expand_gqa_kv_into(
                    &mut self.kv_exp_k_scratch,
                    &mut self.kv_exp_v_scratch,
                    cuda,
                    k,
                    v,
                    batch,
                    seq_k,
                    heads_q,
                    heads_kv,
                    head_dim,
                )?;
                let ws_bytes = ops.attn_workspace_bytes(
                    batch as i32,
                    heads_q as i32,
                    seq_q as i32,
                    seq_k as i32,
                    head_dim as i32,
                    mode,
                )?;
                let ws_ptr = ensure_scratch_buf(&mut self.attn_ws_scratch, cuda, ws_bytes)?;
                ops.attn_fwd(
                    q,
                    k_eff,
                    v_eff,
                    out,
                    lse_opt,
                    None,
                    None,
                    ws_ptr,
                    ws_bytes,
                    batch as i32,
                    heads_q as i32,
                    seq_q as i32,
                    seq_k as i32,
                    head_dim as i32,
                    mode,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    scale,
                    0.0,
                    stream,
                )?;
                false
            }
        };

        if sinks.is_some() || gate.is_some() {
            ops.attention_apply_sinks_gate(
                out,
                lse_opt,
                sinks,
                gate,
                gate_is_f32,
                gate_per_head,
                lse_layout_bhs,
                batch as i32,
                seq_q as i32,
                heads_q as i32,
                head_dim as i32,
                0,
                stream,
            )?;
        }
        Ok(())
    }

    fn ensure_ulysses_workspace(
        &mut self,
        seq_q: usize,
        seq_k: usize,
        num_heads: usize,
        head_dim: usize,
        elem_bytes: usize,
    ) -> Result<()> {
        let key = (seq_q, seq_k, num_heads, head_dim, elem_bytes);
        if self.ulysses_workspaces.contains_key(&key) {
            return Ok(());
        }
        let world_size = self.world_size();
        let rank = self.rank();
        let cross_plan = UlyssesCrossPlan::new(world_size, seq_q, seq_k, num_heads, head_dim)?;
        let cuda = self.engine.cuda_inner()?;
        let ws = cuda.with_runtime(|rt| {
            UlyssesRankWorkspace::new_cross(rt, cross_plan, rank, elem_bytes)
        })?;
        self.ulysses_workspaces.insert(key, ws);
        Ok(())
    }

    /// Execute BF16 FlashAttention (with native GQA + exact natural-log LSE) OR Sage INT8 / FP8
    /// dense attention, followed by fused learned softmax sinks (`sigmoid(lse - sinks[h])`) +
    /// sigmoid output gate (`sigmoid(g)`).
    ///
    /// When `cfg.use_ulysses_sp` is `true` and an `NcclProcessRankComm` with `world_size > 1` is
    /// attached (`cfg.batch == 1`):
    /// 1. Expands local GQA `K`/`V` shards to `[S_k_r, H_q, D]` if `heads_kv < heads_q`.
    /// 2. Runs `all_to_all_qkv_seq_to_heads` -> `[S_q, H_r, D]`, `[S_k, H_r, D]`.
    /// 3. Executes local `H_r` attention + applies local `sinks[h_off..h_off + h_cnt]` BEFORE return.
    /// 4. Runs `all_to_all_heads_to_seq` -> `[S_q_r, H_q, D]`.
    /// 5. Applies sequence-sharded `gate` directly on `out` (zero extra NCCL traffic for `lse`/`gate`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_with_sinks_gate(
        &mut self,
        q_bf16: CuDevicePtr,
        k_bf16: CuDevicePtr,
        v_bf16: CuDevicePtr,
        out_bf16: CuDevicePtr,
        sinks_f32: Option<CuDevicePtr>,
        gate: Option<CuDevicePtr>,
        cfg: DitAttentionConfig,
    ) -> Result<()> {
        if cfg.batch == 0
            || cfg.heads_q == 0
            || cfg.heads_kv == 0
            || !cfg.heads_q.is_multiple_of(cfg.heads_kv)
            || cfg.seq_q == 0
            || cfg.seq_k == 0
            || cfg.head_dim == 0
        {
            return Err(Error::Config(format!(
                "attention_with_sinks_gate invalid config: {cfg:?}"
            )));
        }
        self.engine.bind_current_thread_context()?;
        let t0 = Instant::now();

        let distributed = cfg.use_ulysses_sp && self.world_size() > 1;
        if !distributed {
            self.run_local_attention_core(
                cfg.backend,
                q_bf16,
                k_bf16,
                v_bf16,
                out_bf16,
                sinks_f32,
                gate,
                cfg.gate_is_f32,
                cfg.gate_per_head,
                cfg.batch,
                cfg.heads_q,
                cfg.heads_kv,
                cfg.seq_q,
                cfg.seq_k,
                cfg.head_dim,
                cfg.scale,
                cfg.causal,
            )?;
            self.metrics.attn_ms += t0.elapsed().as_secs_f64() * 1e3;
            return Ok(());
        }

        if cfg.batch != 1 {
            return Err(Error::Unsupported(format!(
                "Ulysses SP attention_with_sinks_gate currently requires batch == 1 (got {})",
                cfg.batch
            )));
        }
        let comm = self
            .nccl_comm
            .as_ref()
            .cloned()
            .ok_or_else(|| Error::Config("Ulysses SP requires an attached NcclProcessRankComm".into()))?;
        let rank = comm.rank();

        self.ensure_ulysses_workspace(cfg.seq_q, cfg.seq_k, cfg.heads_q, cfg.head_dim, 2)?;
        let ws_key = (cfg.seq_q, cfg.seq_k, cfg.heads_q, cfg.head_dim, 2usize);
        let (s_k_local, h_off, h_cnt, q_heads_ptr, k_heads_ptr, v_heads_ptr, o_heads_ptr) = {
            let ws = self
                .ulysses_workspaces
                .get(&ws_key)
                .ok_or_else(|| Error::Kernel("Ulysses workspace missing after ensure".into()))?;
            (
                ws.cross_plan().kv_seq_count(rank),
                ws.cross_plan().head_offset(rank),
                ws.cross_plan().head_count(rank),
                ws.q_heads().ptr(),
                ws.k_heads().ptr(),
                ws.v_heads().ptr(),
                ws.o_heads().ptr(),
            )
        };

        // Expand local sequence-sharded GQA K/V to `heads_q` before head-sharded All-to-All so
        // arbitrary `heads_kv` (even `heads_kv < world_size`) partitions cleanly across all ranks.
        let (k_seq_eff, v_seq_eff) = if cfg.heads_kv < cfg.heads_q && s_k_local > 0 {
            let cuda = self.engine.cuda_inner()?;
            expand_gqa_kv_into(
                &mut self.kv_exp_k_scratch,
                &mut self.kv_exp_v_scratch,
                cuda,
                k_bf16,
                v_bf16,
                1,
                s_k_local,
                cfg.heads_q,
                cfg.heads_kv,
                cfg.head_dim,
            )?
        } else {
            (k_bf16, v_bf16)
        };

        let t_comm_fwd = Instant::now();
        {
            let cuda = self.engine.cuda_inner()?;
            let rank_comm = comm.as_rank_comm()?;
            let ws = self
                .ulysses_workspaces
                .get(&ws_key)
                .ok_or_else(|| Error::Kernel("Ulysses workspace missing".into()))?;
            cuda.with_runtime(|rt| {
                ws.all_to_all_qkv_seq_to_heads(rt, Some(&rank_comm), q_bf16, k_seq_eff, v_seq_eff)
            })?;
        }
        self.metrics.comm_ms += t_comm_fwd.elapsed().as_secs_f64() * 1e3;

        if h_cnt > 0 {
            let local_sinks = sinks_f32.map(|p| p + (h_off * 4) as u64);
            self.run_local_attention_core(
                cfg.backend,
                q_heads_ptr,
                k_heads_ptr,
                v_heads_ptr,
                o_heads_ptr,
                local_sinks,
                None,
                cfg.gate_is_f32,
                cfg.gate_per_head,
                1,
                h_cnt,
                h_cnt,
                cfg.seq_q,
                cfg.seq_k,
                cfg.head_dim,
                cfg.scale,
                cfg.causal,
            )?;
        }

        let t_comm_bwd = Instant::now();
        let s_q_local = {
            let cuda = self.engine.cuda_inner()?;
            let rank_comm = comm.as_rank_comm()?;
            let ws = self
                .ulysses_workspaces
                .get(&ws_key)
                .ok_or_else(|| Error::Kernel("Ulysses workspace missing".into()))?;
            let sq_r = ws.cross_plan().q_seq_count(rank);
            cuda.with_runtime(|rt| {
                ws.all_to_all_heads_to_seq(rt, Some(&rank_comm), o_heads_ptr, out_bf16)
            })?;
            sq_r
        };
        self.metrics.comm_ms += t_comm_bwd.elapsed().as_secs_f64() * 1e3;

        if let Some(gate_ptr) = gate
            && s_q_local > 0
        {
            let cuda = self.engine.cuda_inner()?;
            cuda.ops().attention_apply_sinks_gate(
                out_bf16,
                None,
                None,
                Some(gate_ptr),
                cfg.gate_is_f32,
                cfg.gate_per_head,
                true,
                1,
                s_q_local as i32,
                cfg.heads_q as i32,
                cfg.head_dim as i32,
                0,
                cuda.compute_stream(),
            )?;
        }

        self.metrics.attn_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    // ------------------------------------------------------------------------
    // GPU-Native MoE Head Forward + Double-Buffered Staged Slab Streaming
    // ------------------------------------------------------------------------

    /// The same head by Strassen's product for all experts: each slab is unpacked to its place in the head's INT8 weights as it arrives, then
    /// all rows are multiplied at once.
    #[allow(clippy::too_many_arguments)]
    fn moe_head_in_one(
        &mut self,
        x_bf16: CuDevicePtr,
        router_weight: &QuantLinearWeight,
        pick_bias: Option<CuDevicePtr>,
        slab_batches: &[MoeExpertSlabBatch],
        weight_bank: &mut ThreeTierWeightBank,
        out_bf16: CuDevicePtr,
        cfg: MoeHeadConfig,
    ) -> Result<()> {
        use crate::exec::cuda_backend::moe_int8::{Rooms, Shape, Weights, multiply};
        use crate::exec::graph::{CanonicalF32, Router, RouterScore};
        let t0 = Instant::now();
        self.engine.bind_current_thread_context()?;
        let (e, d, n) = (cfg.num_experts, cfg.d_head, cfg.inter_dim);
        let shape = Shape { tokens: cfg.num_tokens, experts: e, top_k: cfg.top_k, dim: d, hidden: n };
        let rooms = Rooms::of(&shape, true).ok_or_else(|| Error::Config("the head's workspace overflows".into()))?;
        let scales = (e * n * 4).next_multiple_of(256) as u64;
        let sms = self.engine.sm_count();
        let base = {
            let cuda = self.engine.cuda_inner()?;
            ensure_scratch_buf(&mut self.moe_y_sorted_scratch, cuda, rooms.bytes as usize + 3 * scales as usize)?
        };
        let (gate_up, down) = (base + rooms.gate_up, base + rooms.down);
        let gate_scales = base + rooms.bytes;
        let (up_scales, down_scales) = (gate_scales + scales, gate_scales + 2 * scales);
        if router_weight.format != DitQuantFormat::F32 || !cfg.gate_first {
            return Err(Error::Config("the head in one product takes a router in F32 and the gate first".into()));
        }
        if let Some(first) = slab_batches.first() {
            weight_bank.prefetch_slab(first.slab, 0)?;
        }
        for (pos, batch) in slab_batches.iter().enumerate() {
            if let Some(next) = slab_batches.get(pos + 1) {
                weight_bank.prefetch_slab(next.slab, (pos + 1) & 1)?;
            }
            let slab = weight_bank.acquire_slab_device_ptr(batch.slab, pos & 1)?;
            let cuda = self.engine.cuda_inner()?;
            let (ops, stream) = (cuda.ops(), cuda.compute_stream());
            for expert in &batch.experts {
                let at = expert.expert_index as u64;
                let (gu, dn) = (expert.gate_up.resolve(slab), expert.down.resolve(slab));
                let part = |p: Option<CuDevicePtr>| p.ok_or_else(|| Error::Config("the head in one product takes experts in W4A8".into()));
                if [gu.format, dn.format] != [DitQuantFormat::W4a8ConvRot; 2] {
                    return Err(Error::Config("the head in one product takes experts in W4A8".into()));
                }
                let (groups, book, scale) = (part(gu.aux_ptr)?, part(gu.codebook_ptr)?, part(gu.scale_ptr)?);
                let to = gate_up + at * (2 * n * d) as u64;
                for half in 0..2_u64 {
                    let rows = half * n as u64;
                    ops.w4a8_unpack(
                        gu.weight_ptr + rows * (d / 2) as u64, groups + rows * (d / 16) as u64, book, to + half * d as u64, n as i32, d as i32, 2, sms, stream,
                    )?;
                }
                cuda.dtod_async(gate_scales + at * (n * 4) as u64, scale, n * 4)?;
                cuda.dtod_async(up_scales + at * (n * 4) as u64, scale + (n * 4) as u64, n * 4)?;
                ops.w4a8_unpack(dn.weight_ptr, part(dn.aux_ptr)?, part(dn.codebook_ptr)?, down + at * (d * n) as u64, d as i32, n as i32, 1, sms, stream)?;
                cuda.dtod_async(down_scales + at * (d * 4) as u64, part(dn.scale_ptr)?, d * 4)?;
            }
            weight_bank.release_slab_slot(batch.slab, pos & 1)?;
        }
        let weights = Weights {
            gate_up, gate_scales, up_scales, down, down_scales, router: router_weight.weight_ptr, router_bias: None, pick_bias,
        };
        let router = Router { score: RouterScore::Sigmoid, scale: CanonicalF32::new(cfg.route_scale), ..Router::default() };
        let cuda = self.engine.cuda_inner()?;
        multiply(cuda, &shape, &rooms, base, &weights, &router, (x_bf16, out_bf16), sms, cuda.compute_stream())?;
        weight_bank.flush_metrics(&mut self.metrics);
        self.metrics.moe_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Execute ONE MAGI-2 MoE head (`E` experts, `top_k`, `route_scale`, optional `expert_bias`)
    /// 100% on GPU with zero activation host copies:
    /// 1. Router linear `[S, d_head] @ [E, d_head]^T -> logits_f32[S, E]`
    /// 2. `moe_topk_sigmoid_biased` -> `topk_indices`, `topk_weights`, `expert_counts`
    /// 3. `moe_permute` -> `expert_offsets[E + 1]`, `sorted_token_indices`, `sorted_weights`, `inv_pos`
    /// 4. `moe_gather_bf16` -> `x_sorted[S * top_k, d_head]`
    /// 5. Sync tiny `expert_offsets[E + 1]` (`1028 B` for `E = 256`) D2H, then execute active
    ///    expert slab batches with double-buffered async prefetch (`copy_stream` overlapping slab
    ///    `k + 1` with slab `k` compute): `gate_up` -> `swiglu7_convrot256_quantize_int8` (for
    ///    ConvRot INT8/W4A8/INT4 when `inter_dim % 256 == 0`) or `swiglu7_bf16` -> `down`
    /// 6. `moe_combine_bf16` -> `out_bf16[S, d_head]`
    #[allow(clippy::too_many_arguments)]
    pub fn moe_head_forward(
        &mut self,
        x_bf16: CuDevicePtr,
        router_weight: &QuantLinearWeight,
        expert_bias_f32: Option<CuDevicePtr>,
        slab_batches: &[MoeExpertSlabBatch],
        weight_bank: &mut ThreeTierWeightBank,
        out_bf16: CuDevicePtr,
        cfg: MoeHeadConfig,
    ) -> Result<()> {
        let s = cfg.num_tokens;
        let d = cfg.d_head;
        let inter = cfg.inter_dim;
        let num_experts = cfg.num_experts;
        let top_k = cfg.top_k;
        if s == 0 || d == 0 || inter == 0 {
            return Ok(());
        }
        if num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(Error::Config(format!("moe_head_forward invalid config: {cfg:?}")));
        }
        if router_weight.out_features != num_experts || router_weight.in_features != d {
            return Err(Error::Config(format!(
                "moe_head_forward router weight shape [{}, {}] != [{num_experts}, {d}]",
                router_weight.out_features, router_weight.in_features
            )));
        }

        // This branch only, to make one film both ways with one program.
        if std::env::var_os("MAGI2_EXPERTS_IN_ONE").is_some() {
            return self.moe_head_in_one(x_bf16, router_weight, expert_bias_f32, slab_batches, weight_bank, out_bf16, cfg);
        }
        self.engine.bind_current_thread_context()?;
        let t0 = Instant::now();
        let total_tokens = s
            .checked_mul(top_k)
            .ok_or_else(|| Error::Config("moe_head_forward S * top_k overflow".into()))?;

        // Allocate/ensure all MoE routing & sorted-token scratch buffers once.
        let (
            logits_ptr,
            topk_idx_ptr,
            topk_w_ptr,
            counts_ptr,
            offsets_ptr,
            sorted_idx_ptr,
            sorted_w_ptr,
            inv_pos_ptr,
            x_sorted_ptr,
            y_sorted_ptr,
        ) = {
            let cuda = self.engine.cuda_inner()?;
            (
                ensure_scratch_buf(&mut self.moe_logits_scratch, cuda, s * num_experts * 4)?,
                ensure_scratch_buf(&mut self.moe_topk_idx_scratch, cuda, total_tokens * 4)?,
                ensure_scratch_buf(&mut self.moe_topk_w_scratch, cuda, total_tokens * 4)?,
                ensure_scratch_buf(&mut self.moe_counts_scratch, cuda, num_experts * 4)?,
                ensure_scratch_buf(&mut self.moe_offsets_scratch, cuda, (num_experts + 1) * 4)?,
                ensure_scratch_buf(&mut self.moe_sorted_idx_scratch, cuda, total_tokens * 4)?,
                ensure_scratch_buf(&mut self.moe_sorted_w_scratch, cuda, total_tokens * 4)?,
                ensure_scratch_buf(&mut self.moe_inv_pos_scratch, cuda, total_tokens * 4)?,
                ensure_scratch_buf(&mut self.moe_x_sorted_scratch, cuda, total_tokens * d * 2)?,
                ensure_scratch_buf(&mut self.moe_y_sorted_scratch, cuda, total_tokens * d * 2)?,
            )
        };

        // 1. Router linear -> FP32 logits `[S, E]`.
        match router_weight.format {
            DitQuantFormat::Bf16 => {
                let cuda = self.engine.cuda_inner()?;
                let stream = cuda.compute_stream();
                cuda.cublas().linear_bf16_to_f32(
                    x_bf16,
                    router_weight.weight_ptr,
                    logits_ptr,
                    s,
                    num_experts,
                    d,
                    cuda.cublas_workspace(),
                    stream,
                )?;
            }
            DitQuantFormat::F32 => {
                let cuda = self.engine.cuda_inner()?;
                let stream = cuda.compute_stream();
                let f32_x = ensure_scratch_buf(&mut self.f32_x_scratch, cuda, s * d * 4)?;
                cuda.ops().cast_dtype(x_bf16, f32_x, (s * d) as i64, 1, 0, stream)?;
                cuda.cublas().linear_f32(
                    f32_x,
                    router_weight.weight_ptr,
                    logits_ptr,
                    s,
                    num_experts,
                    d,
                    cuda.cublas_workspace(),
                    stream,
                )?;
            }
            _ => {
                let cuda = self.engine.cuda_inner()?;
                let tmp_bf16 =
                    ensure_scratch_buf(&mut self.moe_router_bf16_scratch, cuda, s * num_experts * 2)?;
                self.linear_quantized(x_bf16, router_weight, tmp_bf16, s)?;
                let cuda = self.engine.cuda_inner()?;
                cuda.ops().cast_dtype(
                    tmp_bf16,
                    logits_ptr,
                    (s * num_experts) as i64,
                    1,
                    0,
                    cuda.compute_stream(),
                )?;
            }
        }

        // 2-4. Sigmoid + bias top-K -> deterministic permute -> GPU BF16 gather.
        {
            let cuda = self.engine.cuda_inner()?;
            let stream = cuda.compute_stream();
            let ops = cuda.ops();
            ops.moe_topk_sigmoid_biased(
                logits_ptr,
                expert_bias_f32,
                topk_idx_ptr,
                topk_w_ptr,
                Some(counts_ptr),
                s as i32,
                num_experts as i32,
                top_k as i32,
                cfg.route_scale,
                stream,
            )?;
            ops.moe_permute(
                topk_idx_ptr,
                topk_w_ptr,
                counts_ptr,
                offsets_ptr,
                sorted_idx_ptr,
                sorted_w_ptr,
                inv_pos_ptr,
                s as i32,
                num_experts as i32,
                top_k as i32,
                stream,
            )?;
            ops.moe_gather_bf16(
                x_bf16,
                sorted_idx_ptr,
                x_sorted_ptr,
                total_tokens as i64,
                s as i32,
                d as i32,
                stream,
            )?;
        }

        // 5. Sync tiny `expert_offsets[E + 1]` (e.g., 1028 B for E = 256) into pinned host buffer.
        let offsets_bytes = (num_experts + 1) * 4;
        let offsets_host: Vec<i32> = {
            let cuda = self.engine.cuda_inner()?;
            if self.moe_offsets_pinned.as_ref().is_none_or(|b| b.len() < offsets_bytes) {
                self.moe_offsets_pinned = Some(PinnedHostBuf::alloc_zeroed(
                    cuda.driver_arc(),
                    offsets_bytes.max(256),
                )?);
            }
            let offsets_dev = self
                .moe_offsets_scratch
                .as_ref()
                .ok_or_else(|| Error::Kernel("moe_offsets_scratch missing".into()))?;
            let pinned = self
                .moe_offsets_pinned
                .as_mut()
                .ok_or_else(|| Error::Kernel("moe_offsets_pinned missing".into()))?;
            offsets_dev.download_at_to_pinned_sync(0, pinned, offsets_bytes, cuda.compute_stream())?;
            pinned.as_slice()[..offsets_bytes]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        // Filter to active slab batches (`m_e > 0` for at least one expert in batch) and compute max `m_e`.
        let mut active_batches: Vec<usize> = Vec::with_capacity(slab_batches.len());
        let mut max_m_e = 0usize;
        for (b_idx, batch) in slab_batches.iter().enumerate() {
            let mut batch_active = false;
            for exp in &batch.experts {
                if exp.expert_index >= num_experts {
                    return Err(Error::Config(format!(
                        "MoeExpertSlabLayout expert_index {} >= num_experts {num_experts}",
                        exp.expert_index
                    )));
                }
                let start = offsets_host[exp.expert_index];
                let end = offsets_host[exp.expert_index + 1];
                if start < 0 || end < start || (end as usize) > total_tokens {
                    return Err(Error::Kernel(format!(
                        "invalid expert_offsets[{}] = [{start}, {end}) for total_tokens={total_tokens}",
                        exp.expert_index
                    )));
                }
                let m_e = (end - start) as usize;
                if m_e > 0 {
                    batch_active = true;
                    max_m_e = max_m_e.max(m_e);
                }
            }
            if batch_active {
                active_batches.push(b_idx);
            }
        }

        // Pre-size per-expert intermediate buffers for `max_m_e` and execute active slab batches
        // with double-buffered async prefetch (`slot = idx & 1`, prefetch `idx + 1` on `copy_stream`).
        if !active_batches.is_empty() {
            let (gate_up_out_ptr, act_bf16_ptr) = {
                let cuda = self.engine.cuda_inner()?;
                (
                    ensure_scratch_buf(&mut self.moe_gate_up_scratch, cuda, max_m_e * 2 * inter * 2)?,
                    ensure_scratch_buf(&mut self.moe_act_bf16_scratch, cuda, max_m_e * inter * 2)?,
                )
            };

            weight_bank.prefetch_slab(slab_batches[active_batches[0]].slab, 0)?;

            for (pos, &batch_idx) in active_batches.iter().enumerate() {
                let slot = pos & 1;
                if pos + 1 < active_batches.len() {
                    let next_slab = slab_batches[active_batches[pos + 1]].slab;
                    weight_bank.prefetch_slab(next_slab, (pos + 1) & 1)?;
                }

                let batch = &slab_batches[batch_idx];
                let slab_ptr = weight_bank.acquire_slab_device_ptr(batch.slab, slot)?;

                for exp in &batch.experts {
                    let start = offsets_host[exp.expert_index] as usize;
                    let end = offsets_host[exp.expert_index + 1] as usize;
                    let m_e = end - start;
                    if m_e == 0 {
                        continue;
                    }
                    let x_e = x_sorted_ptr + (start * d * 2) as u64;
                    let y_e = y_sorted_ptr + (start * d * 2) as u64;
                    let gate_up_w = exp.gate_up.resolve(slab_ptr);
                    let down_w = exp.down.resolve(slab_ptr);

                    self.linear_quantized(x_e, &gate_up_w, gate_up_out_ptr, m_e)?;

                    if down_w.format.uses_swiglu7_convrot256()
                        && inter.is_multiple_of(256)
                        && down_w.in_features == inter
                    {
                        let (scales_off, total_i8_bytes) =
                            act_quant_layout(WeightEncoding::Int8, m_e, inter).ok_or_else(|| {
                                Error::Config(format!("MoE Int8 act layout overflow ({m_e}, {inter})"))
                            })?;
                        let (q_ptr, s_ptr) = {
                            let cuda = self.engine.cuda_inner()?;
                            let base = ensure_scratch_buf(
                                &mut self.moe_act_i8_scratch,
                                cuda,
                                total_i8_bytes as usize,
                            )?;
                            cuda.ops().swiglu7_convrot256_quantize_int8(
                                gate_up_out_ptr,
                                None,
                                false,
                                base,
                                base + scales_off,
                                m_e as i32,
                                inter as i32,
                                cfg.gate_first,
                                cuda.compute_stream(),
                            )?;
                            (base, base + scales_off)
                        };
                        self.linear_int8_prequantized(q_ptr, s_ptr, &down_w, y_e, m_e)?;
                    } else {
                        let cuda = self.engine.cuda_inner()?;
                        cuda.ops().swiglu7_bf16(
                            gate_up_out_ptr,
                            None,
                            act_bf16_ptr,
                            m_e as i64,
                            inter as i32,
                            (2 * inter) as i64,
                            inter as i64,
                            cfg.gate_first,
                            cuda.compute_stream(),
                        )?;
                        self.linear_quantized(act_bf16_ptr, &down_w, y_e, m_e)?;
                    }
                }

                weight_bank.release_slab_slot(batch.slab, slot)?;
            }
        } else {
            let cuda = self.engine.cuda_inner()?;
            cuda.driver_arc().memset_d8_on_stream(
                y_sorted_ptr,
                0,
                total_tokens * d * 2,
                cuda.compute_stream(),
            )?;
        }

        // 6. Weighted scatter-combine `[S * top_k, d_head] -> [S, d_head]` BF16.
        {
            let cuda = self.engine.cuda_inner()?;
            cuda.ops().moe_combine_bf16(
                y_sorted_ptr,
                inv_pos_ptr,
                topk_w_ptr,
                out_bf16,
                s as i64,
                top_k as i32,
                d as i32,
                cuda.compute_stream(),
            )?;
        }

        weight_bank.flush_metrics(&mut self.metrics);
        self.metrics.moe_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Multi-GPU Head-EP All-to-All (`[S/P, H_moe, d_head] <-> [S, H_moe/P, d_head]`)
    // ------------------------------------------------------------------------

    /// Forward Head-EP All-to-All: `[S_r, H_moe, d_head]` (BF16) -> `[S_total, H_moe_r, d_head]`.
    /// Zero-cost no-op when `world_size == 1` and `in_seq_shard == out_head_shard`.
    pub fn moe_head_ep_all_to_all_fwd(
        &mut self,
        in_seq_shard: CuDevicePtr,
        out_head_shard: CuDevicePtr,
        seq_len_total: usize,
        num_moe_heads: usize,
        d_head: usize,
    ) -> Result<()> {
        if seq_len_total == 0 || num_moe_heads == 0 || d_head == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        if self.world_size() <= 1 {
            if in_seq_shard != out_head_shard {
                let cuda = self.engine.cuda_inner()?;
                cuda.dtod_async(
                    out_head_shard,
                    in_seq_shard,
                    seq_len_total * num_moe_heads * d_head * 2,
                )?;
            }
            return Ok(());
        }

        let comm = self
            .nccl_comm
            .as_ref()
            .cloned()
            .ok_or_else(|| Error::Config("Head-EP requires attached NcclProcessRankComm".into()))?;
        let t0 = Instant::now();
        self.ensure_ulysses_workspace(seq_len_total, seq_len_total, num_moe_heads, d_head, 2)?;
        let ws_key = (seq_len_total, seq_len_total, num_moe_heads, d_head, 2usize);
        let cuda = self.engine.cuda_inner()?;
        let rank_comm = comm.as_rank_comm()?;
        let ws = self
            .ulysses_workspaces
            .get(&ws_key)
            .ok_or_else(|| Error::Kernel("Head-EP Ulysses workspace missing".into()))?;
        cuda.with_runtime(|rt| {
            ws.all_to_all_seq_to_heads(rt, Some(&rank_comm), in_seq_shard, out_head_shard)
        })?;
        self.metrics.comm_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Inverse Head-EP All-to-All: `[S_total, H_moe_r, d_head]` (BF16) -> `[S_r, H_moe, d_head]`.
    /// Zero-cost no-op when `world_size == 1` and `in_head_shard == out_seq_shard`.
    pub fn moe_head_ep_all_to_all_bwd(
        &mut self,
        in_head_shard: CuDevicePtr,
        out_seq_shard: CuDevicePtr,
        seq_len_total: usize,
        num_moe_heads: usize,
        d_head: usize,
    ) -> Result<()> {
        if seq_len_total == 0 || num_moe_heads == 0 || d_head == 0 {
            return Ok(());
        }
        self.engine.bind_current_thread_context()?;
        if self.world_size() <= 1 {
            if in_head_shard != out_seq_shard {
                let cuda = self.engine.cuda_inner()?;
                cuda.dtod_async(
                    out_seq_shard,
                    in_head_shard,
                    seq_len_total * num_moe_heads * d_head * 2,
                )?;
            }
            return Ok(());
        }

        let comm = self
            .nccl_comm
            .as_ref()
            .cloned()
            .ok_or_else(|| Error::Config("Head-EP requires attached NcclProcessRankComm".into()))?;
        let t0 = Instant::now();
        self.ensure_ulysses_workspace(seq_len_total, seq_len_total, num_moe_heads, d_head, 2)?;
        let ws_key = (seq_len_total, seq_len_total, num_moe_heads, d_head, 2usize);
        let cuda = self.engine.cuda_inner()?;
        let rank_comm = comm.as_rank_comm()?;
        let ws = self
            .ulysses_workspaces
            .get(&ws_key)
            .ok_or_else(|| Error::Kernel("Head-EP Ulysses workspace missing".into()))?;
        cuda.with_runtime(|rt| {
            ws.all_to_all_heads_to_seq(rt, Some(&rank_comm), in_head_shard, out_seq_shard)
        })?;
        self.metrics.comm_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    // ------------------------------------------------------------------------
    // All-10 MAGI-2 Kernel Parity + CUDA Graph Capture & Replay Verification
    // ------------------------------------------------------------------------

    /// Execute ALL 10 MAGI-2 CUDA kernels on GPU against their exact Rust CPU references in
    /// [`crate::exec::dit_moe_kernels`] AND verify CUDA Graph capture & replay bit-equivalence.
    pub fn run_kernel_parity_suite(&mut self) -> Result<KernelParityReport> {
        self.engine.bind_current_thread_context()?;
        let report = {
            let cuda = self.engine.cuda_inner()?;
            let driver = cuda.driver_arc();
            let device = cuda.device();
            let stream = cuda.compute_stream();
            let ops = cuda.ops();
            let sms = self.engine.sm_count();

        let alloc_u8 = |bytes: &[u8]| -> Result<DeviceBuf> {
            let buf = DeviceBuf::alloc_on_stream(
                Arc::clone(&driver),
                device,
                bytes.len().max(256),
                stream,
            )?;
            if !bytes.is_empty() {
                buf.upload_at_sync(0, bytes, stream)?;
            }
            Ok(buf)
        };
        let alloc_zero = |len: usize| -> Result<DeviceBuf> {
            let buf = DeviceBuf::alloc_on_stream(
                Arc::clone(&driver),
                device,
                len.max(256),
                stream,
            )?;
            buf.zero_async(stream)?;
            Ok(buf)
        };
        let f32_to_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let u16_to_bytes = |vals: &[u16]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let bytes_to_f32 = |raw: &[u8]| -> Vec<f32> {
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let bytes_to_i32 = |raw: &[u8]| -> Vec<i32> {
            raw.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let bytes_to_u16 = |raw: &[u8]| -> Vec<u16> {
            raw.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };

        let mut seed = 0x51a7_8052_u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        let mut entries = Vec::with_capacity(10);

        // --------------------------------------------------------------------
        // 1. moe_topk_sigmoid_biased
        // --------------------------------------------------------------------
        let (moe_s, moe_e, moe_k, route_scale) = (32usize, 64usize, 6usize, 5.16_f32);
        let moe_logits: Vec<f32> = (0..moe_s * moe_e).map(|_| next_f32() * 2.5).collect();
        let moe_bias: Vec<f32> = (0..moe_e).map(|_| next_f32() * 0.4).collect();
        let ref_moe = moe_topk_sigmoid_biased_f32(
            &moe_logits,
            Some(&moe_bias),
            moe_s,
            moe_e,
            moe_k,
            route_scale,
        )?;
        let d_moe_logits = alloc_u8(&f32_to_bytes(&moe_logits))?;
        let d_moe_bias = alloc_u8(&f32_to_bytes(&moe_bias))?;
        let d_topk_idx = alloc_zero(moe_s * moe_k * 4)?;
        let d_topk_w = alloc_zero(moe_s * moe_k * 4)?;
        let d_counts = alloc_zero(moe_e * 4)?;
        ops.moe_topk_sigmoid_biased(
            d_moe_logits.ptr(),
            Some(d_moe_bias.ptr()),
            d_topk_idx.ptr(),
            d_topk_w.ptr(),
            Some(d_counts.ptr()),
            moe_s as i32,
            moe_e as i32,
            moe_k as i32,
            route_scale,
            stream,
        )?;
        let mut raw_idx = vec![0u8; moe_s * moe_k * 4];
        let mut raw_w = vec![0u8; moe_s * moe_k * 4];
        let mut raw_cnt = vec![0u8; moe_e * 4];
        d_topk_idx.download_at_sync(0, &mut raw_idx, stream)?;
        d_topk_w.download_at_sync(0, &mut raw_w, stream)?;
        d_counts.download_at_sync(0, &mut raw_cnt, stream)?;
        let got_idx = bytes_to_i32(&raw_idx);
        let got_w = bytes_to_f32(&raw_w);
        let got_cnt = bytes_to_i32(&raw_cnt);
        let w_err = got_w
            .iter()
            .zip(ref_moe.topk_weights.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let idx_match = got_idx == ref_moe.topk_indices && got_cnt == ref_moe.expert_counts;
        entries.push(KernelParityEntry {
            kernel_name: "moe_topk_sigmoid_biased".to_owned(),
            passed: idx_match && w_err <= 1e-5,
            max_abs_err: w_err,
            tolerance: 1e-5,
            detail: format!("indices_and_counts_exact={idx_match}, weight_max_err={w_err:.3e}"),
        });

        // --------------------------------------------------------------------
        // 2. moe_gather_bf16 (also exercises moe_permute + moe_combine roundtrip)
        // --------------------------------------------------------------------
        let gather_cols = 128usize;
        let gather_total = moe_s * moe_k;
        let d_offsets = alloc_zero((moe_e + 1) * 4)?;
        let d_sorted_idx = alloc_zero(gather_total * 4)?;
        let d_sorted_w = alloc_zero(gather_total * 4)?;
        let d_inv_pos = alloc_zero(gather_total * 4)?;
        ops.moe_permute(
            d_topk_idx.ptr(),
            d_topk_w.ptr(),
            d_counts.ptr(),
            d_offsets.ptr(),
            d_sorted_idx.ptr(),
            d_sorted_w.ptr(),
            d_inv_pos.ptr(),
            moe_s as i32,
            moe_e as i32,
            moe_k as i32,
            stream,
        )?;
        let mut raw_sorted_idx = vec![0u8; gather_total * 4];
        d_sorted_idx.download_at_sync(0, &mut raw_sorted_idx, stream)?;
        let sorted_idx_host = bytes_to_i32(&raw_sorted_idx);

        let x_gather_host: Vec<u16> = (0..moe_s * gather_cols)
            .map(|_| f32_to_bf16_rn(next_f32() * 3.0))
            .collect();
        let ref_gathered =
            moe_gather_bf16_ref(&x_gather_host, &sorted_idx_host, moe_s, gather_cols)?;
        let d_x_gather = alloc_u8(&u16_to_bytes(&x_gather_host))?;
        let d_x_sorted = alloc_zero(gather_total * gather_cols * 2)?;
        ops.moe_gather_bf16(
            d_x_gather.ptr(),
            d_sorted_idx.ptr(),
            d_x_sorted.ptr(),
            gather_total as i64,
            moe_s as i32,
            gather_cols as i32,
            stream,
        )?;
        let mut raw_gathered = vec![0u8; gather_total * gather_cols * 2];
        d_x_sorted.download_at_sync(0, &mut raw_gathered, stream)?;
        let got_gathered = bytes_to_u16(&raw_gathered);
        let gather_exact = got_gathered == ref_gathered;

        // Identity combine check: combine(gather(x), inv_pos, topk_w) == route_scale * x.
        let d_combined = alloc_zero(moe_s * gather_cols * 2)?;
        ops.moe_combine_bf16(
            d_x_sorted.ptr(),
            d_inv_pos.ptr(),
            d_topk_w.ptr(),
            d_combined.ptr(),
            moe_s as i64,
            moe_k as i32,
            gather_cols as i32,
            stream,
        )?;
        let mut raw_combined = vec![0u8; moe_s * gather_cols * 2];
        d_combined.download_at_sync(0, &mut raw_combined, stream)?;
        let got_combined = bytes_to_u16(&raw_combined);
        let combine_err = got_combined
            .iter()
            .zip(x_gather_host.iter())
            .map(|(&g, &x)| (bf16_to_f32(g) - bf16_to_f32(x) * route_scale).abs())
            .fold(0.0_f32, f32::max);
        entries.push(KernelParityEntry {
            kernel_name: "moe_gather_bf16".to_owned(),
            passed: gather_exact && combine_err <= 0.15,
            max_abs_err: if gather_exact { 0.0 } else { 1.0 },
            tolerance: 0.0,
            detail: format!("gather_bit_exact={gather_exact}, permute_combine_err={combine_err:.3e}"),
        });

        // --------------------------------------------------------------------
        // 3. mhc_sinkhorn20_4x4 (both Preview global-max exp & Flagship row-softmax+eps modes)
        // --------------------------------------------------------------------
        let (mhc_s, mhc_c) = (24usize, 128usize);
        let sink_logits: Vec<f32> = (0..mhc_s * 16).map(|_| next_f32() * 2.5).collect();
        let ref_h_res = mhc_sinkhorn20_4x4_f32(&sink_logits, mhc_s)?;
        let ref_h_res_flagship = mhc_sinkhorn20_4x4_with_mode_f32(&sink_logits, mhc_s, true)?;
        let d_sink_logits = alloc_u8(&f32_to_bytes(&sink_logits))?;
        let d_h_res = alloc_zero(mhc_s * 16 * 4)?;
        ops.mhc_sinkhorn20_4x4(d_sink_logits.ptr(), d_h_res.ptr(), mhc_s as i64, true, stream)?;
        let mut raw_h_res_flagship = vec![0u8; mhc_s * 16 * 4];
        d_h_res.download_at_sync(0, &mut raw_h_res_flagship, stream)?;
        let got_h_res_flagship = bytes_to_f32(&raw_h_res_flagship);
        let flagship_err = got_h_res_flagship
            .iter()
            .zip(ref_h_res_flagship.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        ops.mhc_sinkhorn20_4x4(d_sink_logits.ptr(), d_h_res.ptr(), mhc_s as i64, false, stream)?;
        let mut raw_h_res = vec![0u8; mhc_s * 16 * 4];
        d_h_res.download_at_sync(0, &mut raw_h_res, stream)?;
        let got_h_res = bytes_to_f32(&raw_h_res);
        let h_res_err = got_h_res
            .iter()
            .zip(ref_h_res.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max)
            .max(flagship_err);
        entries.push(KernelParityEntry {
            kernel_name: "mhc_sinkhorn20_4x4".to_owned(),
            passed: h_res_err <= 1e-5,
            max_abs_err: h_res_err,
            tolerance: 1e-5,
            detail: format!("tokens={mhc_s}, preview_and_flagship_max_abs_err={h_res_err:.3e}"),
        });

        // --------------------------------------------------------------------
        // 4. mhc_pre_mix4
        // --------------------------------------------------------------------
        let mhc_x: Vec<u16> = (0..mhc_s * 4 * mhc_c)
            .map(|_| f32_to_bf16_rn(next_f32() * 2.0))
            .collect();
        let mhc_h_pre: Vec<f32> = (0..mhc_s * 4).map(|_| 0.1 + next_f32().abs() * 0.5).collect();
        let ref_pre = mhc_pre_mix4_bf16(&mhc_x, &mhc_h_pre, mhc_s, mhc_c)?;
        let d_mhc_x = alloc_u8(&u16_to_bytes(&mhc_x))?;
        let d_mhc_h_pre = alloc_u8(&f32_to_bytes(&mhc_h_pre))?;
        let d_mhc_pre = alloc_zero(mhc_s * mhc_c * 2)?;
        ops.mhc_pre_mix4(
            d_mhc_x.ptr(),
            d_mhc_h_pre.ptr(),
            d_mhc_pre.ptr(),
            mhc_s as i64,
            mhc_c as i32,
            stream,
        )?;
        let mut raw_pre = vec![0u8; mhc_s * mhc_c * 2];
        d_mhc_pre.download_at_sync(0, &mut raw_pre, stream)?;
        let got_pre = bytes_to_u16(&raw_pre);
        let pre_err = got_pre
            .iter()
            .zip(ref_pre.iter())
            .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
            .fold(0.0_f32, f32::max);
        entries.push(KernelParityEntry {
            kernel_name: "mhc_pre_mix4".to_owned(),
            passed: pre_err <= 2e-2,
            max_abs_err: pre_err,
            tolerance: 2e-2,
            detail: format!("exact_u16_match={}, max_abs_err={pre_err:.3e}", got_pre == ref_pre),
        });

        // --------------------------------------------------------------------
        // 5. mhc_post_update4
        // --------------------------------------------------------------------
        let mhc_h_post: Vec<f32> = (0..mhc_s * 4).map(|_| 0.25 + next_f32().abs() * 0.5).collect();
        let ref_post = mhc_post_update4_bf16(&mhc_x, &ref_pre, &ref_h_res, &mhc_h_post, mhc_s, mhc_c)?;
        let d_mhc_h_post = alloc_u8(&f32_to_bytes(&mhc_h_post))?;
        let d_mhc_post = alloc_zero(mhc_s * 4 * mhc_c * 2)?;
        ops.mhc_post_update4(
            d_mhc_x.ptr(),
            d_mhc_pre.ptr(),
            d_h_res.ptr(),
            d_mhc_h_post.ptr(),
            d_mhc_post.ptr(),
            mhc_s as i64,
            mhc_c as i32,
            stream,
        )?;
        let mut raw_post = vec![0u8; mhc_s * 4 * mhc_c * 2];
        d_mhc_post.download_at_sync(0, &mut raw_post, stream)?;
        let got_post = bytes_to_u16(&raw_post);
        let post_err = got_post
            .iter()
            .zip(ref_post.iter())
            .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
            .fold(0.0_f32, f32::max);
        entries.push(KernelParityEntry {
            kernel_name: "mhc_post_update4".to_owned(),
            passed: post_err <= 3e-2,
            max_abs_err: post_err,
            tolerance: 3e-2,
            detail: format!("max_abs_err={post_err:.3e}"),
        });

        // --------------------------------------------------------------------
        // 6. swiglu7_bf16
        // --------------------------------------------------------------------
        let (sw_m, sw_k) = (16usize, 256usize);
        let sw_in: Vec<u16> = (0..sw_m * 2 * sw_k)
            .map(|_| f32_to_bf16_rn(next_f32() * 9.0))
            .collect();
        let ref_sw = swiglu7_bf16(&sw_in, None, sw_m, sw_k, true)?;
        let d_sw_in = alloc_u8(&u16_to_bytes(&sw_in))?;
        let d_sw_out = alloc_zero(sw_m * sw_k * 2)?;
        ops.swiglu7_bf16(
            d_sw_in.ptr(),
            None,
            d_sw_out.ptr(),
            sw_m as i64,
            sw_k as i32,
            (2 * sw_k) as i64,
            sw_k as i64,
            true,
            stream,
        )?;
        let mut raw_sw = vec![0u8; sw_m * sw_k * 2];
        d_sw_out.download_at_sync(0, &mut raw_sw, stream)?;
        let got_sw = bytes_to_u16(&raw_sw);
        let sw_err = got_sw
            .iter()
            .zip(ref_sw.iter())
            .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
            .fold(0.0_f32, f32::max);
        entries.push(KernelParityEntry {
            kernel_name: "swiglu7_bf16".to_owned(),
            passed: sw_err <= 0.15,
            max_abs_err: sw_err,
            tolerance: 0.15,
            detail: format!("exact_u16_match={}, max_abs_err={sw_err:.3e}", got_sw == ref_sw),
        });

        // --------------------------------------------------------------------
        // 7. swiglu7_convrot256_quantize_int8
        // --------------------------------------------------------------------
        let ref_sw_q = swiglu7_convrot256_quantize_int8_bf16(&sw_in, None, sw_m, sw_k, true)?;
        let d_sw_q = alloc_zero(sw_m * sw_k)?;
        let d_sw_s = alloc_zero(sw_m * 4)?;
        ops.swiglu7_convrot256_quantize_int8(
            d_sw_in.ptr(),
            None,
            false,
            d_sw_q.ptr(),
            d_sw_s.ptr(),
            sw_m as i32,
            sw_k as i32,
            true,
            stream,
        )?;
        let mut raw_sw_q = vec![0u8; sw_m * sw_k];
        let mut raw_sw_s = vec![0u8; sw_m * 4];
        d_sw_q.download_at_sync(0, &mut raw_sw_q, stream)?;
        d_sw_s.download_at_sync(0, &mut raw_sw_s, stream)?;
        let got_sw_s = bytes_to_f32(&raw_sw_s);
        let q_max_diff: i32 = raw_sw_q
            .iter()
            .zip(ref_sw_q.q.iter())
            .map(|(&g, &r)| (i32::from(g as i8) - i32::from(r)).abs())
            .max()
            .unwrap_or(0);
        let s_max_err = got_sw_s
            .iter()
            .zip(ref_sw_q.scales.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        entries.push(KernelParityEntry {
            kernel_name: "swiglu7_convrot256_quantize_int8".to_owned(),
            passed: q_max_diff <= 1 && s_max_err <= 1e-4,
            max_abs_err: s_max_err.max(q_max_diff as f32),
            tolerance: 1.0,
            detail: format!("q_max_diff={q_max_diff}, scale_max_err={s_max_err:.3e}"),
        });

        // --------------------------------------------------------------------
        // 8. flash_attention_bf16_lse (GQA Hq=8, Hkv=2, D=128 + exact natural-log LSE)
        // --------------------------------------------------------------------
        let (fa_b, fa_hq, fa_hkv, fa_sq, fa_sk, fa_d) = (1usize, 8usize, 2usize, 32usize, 48usize, 128usize);
        let fa_scale = 1.0_f32 / (fa_d as f32).sqrt();
        let fa_q: Vec<u16> = (0..fa_b * fa_sq * fa_hq * fa_d)
            .map(|_| f32_to_bf16_rn(next_f32() * 0.5))
            .collect();
        let fa_k: Vec<u16> = (0..fa_b * fa_sk * fa_hkv * fa_d)
            .map(|_| f32_to_bf16_rn(next_f32() * 0.5))
            .collect();
        let fa_v: Vec<u16> = (0..fa_b * fa_sk * fa_hkv * fa_d)
            .map(|_| f32_to_bf16_rn(next_f32() * 0.5))
            .collect();
        let (ref_fa_out, ref_fa_lse) = flash_attention_bf16_lse_ref(
            &fa_q, &fa_k, &fa_v, fa_b, fa_hq, fa_hkv, fa_sq, fa_sk, fa_d, fa_scale, false,
        )?;
        let d_fa_q = alloc_u8(&u16_to_bytes(&fa_q))?;
        let d_fa_k = alloc_u8(&u16_to_bytes(&fa_k))?;
        let d_fa_v = alloc_u8(&u16_to_bytes(&fa_v))?;
        let d_fa_out = alloc_zero(fa_q.len() * 2)?;
        let d_fa_lse = alloc_zero(fa_b * fa_hq * fa_sq * 4)?;
        ops.flash_sdpa_bf16_lse(
            d_fa_q.ptr(),
            d_fa_k.ptr(),
            d_fa_v.ptr(),
            d_fa_out.ptr(),
            Some(d_fa_lse.ptr()),
            fa_b as i32,
            fa_hq as i32,
            fa_hkv as i32,
            fa_sq as i32,
            fa_sk as i32,
            fa_d as i32,
            0,
            0,
            0,
            0,
            fa_scale,
            false,
            stream,
        )?;
        let mut raw_fa_out = vec![0u8; fa_q.len() * 2];
        let mut raw_fa_lse = vec![0u8; fa_b * fa_hq * fa_sq * 4];
        d_fa_out.download_at_sync(0, &mut raw_fa_out, stream)?;
        d_fa_lse.download_at_sync(0, &mut raw_fa_lse, stream)?;
        let got_fa_out = bytes_to_u16(&raw_fa_out);
        let got_fa_lse = bytes_to_f32(&raw_fa_lse);
        let fa_out_err = got_fa_out
            .iter()
            .zip(ref_fa_out.iter())
            .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
            .fold(0.0_f32, f32::max);
        let fa_lse_err = got_fa_lse
            .iter()
            .zip(ref_fa_lse.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        entries.push(KernelParityEntry {
            kernel_name: "flash_attention_bf16_lse".to_owned(),
            passed: fa_out_err <= 2e-2 && fa_lse_err <= 1e-3,
            max_abs_err: fa_out_err.max(fa_lse_err),
            tolerance: 2e-2,
            detail: format!("gqa=8/2 d=128 out_err={fa_out_err:.3e}, lse_err={fa_lse_err:.3e}"),
        });

        // --------------------------------------------------------------------
        // 9. attention_apply_sinks_gate (consumes live flash_attention_bf16_lse BHS LSE)
        // --------------------------------------------------------------------
        let sinks_host: Vec<f32> = (0..fa_hq).map(|h| (h as f32) * 0.75 - 2.0).collect();
        let gate_host: Vec<f32> = (0..fa_b * fa_sq * fa_hq).map(|_| next_f32() * 2.0).collect();
        let mut ref_gated = got_fa_out.clone();
        attention_apply_sinks_gate_bf16(
            &mut ref_gated,
            Some(&got_fa_lse),
            Some(&sinks_host),
            Some(&gate_host),
            true,
            true,
            fa_b,
            fa_sq,
            fa_hq,
            fa_d,
            0,
        )?;
        let d_sinks = alloc_u8(&f32_to_bytes(&sinks_host))?;
        let d_gate = alloc_u8(&f32_to_bytes(&gate_host))?;
        ops.attention_apply_sinks_gate(
            d_fa_out.ptr(),
            Some(d_fa_lse.ptr()),
            Some(d_sinks.ptr()),
            Some(d_gate.ptr()),
            true,
            true,
            true,
            fa_b as i32,
            fa_sq as i32,
            fa_hq as i32,
            fa_d as i32,
            0,
            stream,
        )?;
        let mut raw_gated = vec![0u8; fa_q.len() * 2];
        d_fa_out.download_at_sync(0, &mut raw_gated, stream)?;
        let got_gated = bytes_to_u16(&raw_gated);
        let gate_err = got_gated
            .iter()
            .zip(ref_gated.iter())
            .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
            .fold(0.0_f32, f32::max);
        entries.push(KernelParityEntry {
            kernel_name: "attention_apply_sinks_gate".to_owned(),
            passed: gate_err <= 2e-2,
            max_abs_err: gate_err,
            tolerance: 2e-2,
            detail: format!("exact_u16_match={}, max_abs_err={gate_err:.3e}", got_gated == ref_gated),
        });

        // --------------------------------------------------------------------
        // 10. int4_convrot_unpack_to_int8 (all 256 byte values / all 16 signed nibbles [-8, +7])
        // --------------------------------------------------------------------
        let (u_n, u_k) = (16usize, 32usize);
        let packed_s4: Vec<u8> = (0u8..=255u8).collect();
        let ref_i8 = int4_convrot_unpack_to_int8_ref(&packed_s4, u_n, u_k)?;
        let d_packed_s4 = alloc_u8(&packed_s4)?;
        let d_unpacked_i8 = alloc_zero(u_n * u_k)?;
        let has_int4_unpack = ops.has_int4_convrot_unpack();
        if has_int4_unpack {
            ops.int4_convrot_unpack_to_int8(
                d_packed_s4.ptr(),
                d_unpacked_i8.ptr(),
                u_n as i32,
                u_k as i32,
                sms,
                stream,
            )?;
            let mut raw_i8 = vec![0u8; u_n * u_k];
            d_unpacked_i8.download_at_sync(0, &mut raw_i8, stream)?;
            let got_i8: Vec<i8> = raw_i8.into_iter().map(|b| b as i8).collect();
            let exact = got_i8 == ref_i8;
            entries.push(KernelParityEntry {
                kernel_name: "int4_convrot_unpack_to_int8".to_owned(),
                passed: exact,
                max_abs_err: if exact { 0.0 } else { 1.0 },
                tolerance: 0.0,
                detail: format!("all_256_bytes_bit_exact={exact}"),
            });
        } else {
            entries.push(KernelParityEntry {
                kernel_name: "int4_convrot_unpack_to_int8".to_owned(),
                passed: false,
                max_abs_err: 1.0,
                tolerance: 0.0,
                detail: "sidecar does not export int4_convrot_unpack_to_int8 on this SM".to_owned(),
            });
        }

        // --------------------------------------------------------------------
        // CUDA Graph Capture & Replay Bit-Equivalence across the MAGI-2 chain
        // --------------------------------------------------------------------
        let launch_chain = || -> Result<()> {
            ops.mhc_sinkhorn20_4x4(d_sink_logits.ptr(), d_h_res.ptr(), mhc_s as i64, false, stream)?;
            ops.mhc_pre_mix4(
                d_mhc_x.ptr(),
                d_mhc_h_pre.ptr(),
                d_mhc_pre.ptr(),
                mhc_s as i64,
                mhc_c as i32,
                stream,
            )?;
            ops.mhc_post_update4(
                d_mhc_x.ptr(),
                d_mhc_pre.ptr(),
                d_h_res.ptr(),
                d_mhc_h_post.ptr(),
                d_mhc_post.ptr(),
                mhc_s as i64,
                mhc_c as i32,
                stream,
            )?;
            ops.swiglu7_bf16(
                d_sw_in.ptr(),
                None,
                d_sw_out.ptr(),
                sw_m as i64,
                sw_k as i32,
                (2 * sw_k) as i64,
                sw_k as i64,
                true,
                stream,
            )?;
            ops.swiglu7_convrot256_quantize_int8(
                d_sw_in.ptr(),
                None,
                false,
                d_sw_q.ptr(),
                d_sw_s.ptr(),
                sw_m as i32,
                sw_k as i32,
                true,
                stream,
            )?;
            ops.flash_sdpa_bf16_lse(
                d_fa_q.ptr(),
                d_fa_k.ptr(),
                d_fa_v.ptr(),
                d_fa_out.ptr(),
                Some(d_fa_lse.ptr()),
                fa_b as i32,
                fa_hq as i32,
                fa_hkv as i32,
                fa_sq as i32,
                fa_sk as i32,
                fa_d as i32,
                0,
                0,
                0,
                0,
                fa_scale,
                false,
                stream,
            )?;
            ops.attention_apply_sinks_gate(
                d_fa_out.ptr(),
                Some(d_fa_lse.ptr()),
                Some(d_sinks.ptr()),
                Some(d_gate.ptr()),
                true,
                true,
                true,
                fa_b as i32,
                fa_sq as i32,
                fa_hq as i32,
                fa_d as i32,
                0,
                stream,
            )?;
            ops.moe_topk_sigmoid_biased(
                d_moe_logits.ptr(),
                Some(d_moe_bias.ptr()),
                d_topk_idx.ptr(),
                d_topk_w.ptr(),
                Some(d_counts.ptr()),
                moe_s as i32,
                moe_e as i32,
                moe_k as i32,
                route_scale,
                stream,
            )?;
            ops.moe_permute(
                d_topk_idx.ptr(),
                d_topk_w.ptr(),
                d_counts.ptr(),
                d_offsets.ptr(),
                d_sorted_idx.ptr(),
                d_sorted_w.ptr(),
                d_inv_pos.ptr(),
                moe_s as i32,
                moe_e as i32,
                moe_k as i32,
                stream,
            )?;
            ops.moe_gather_bf16(
                d_x_gather.ptr(),
                d_sorted_idx.ptr(),
                d_x_sorted.ptr(),
                gather_total as i64,
                moe_s as i32,
                gather_cols as i32,
                stream,
            )?;
            if has_int4_unpack {
                ops.int4_convrot_unpack_to_int8(
                    d_packed_s4.ptr(),
                    d_unpacked_i8.ptr(),
                    u_n as i32,
                    u_k as i32,
                    sms,
                    stream,
                )?;
            }
            Ok(())
        };

        let zero_outputs = || -> Result<()> {
            d_h_res.zero_async(stream)?;
            d_mhc_pre.zero_async(stream)?;
            d_mhc_post.zero_async(stream)?;
            d_sw_out.zero_async(stream)?;
            d_sw_q.zero_async(stream)?;
            d_sw_s.zero_async(stream)?;
            d_fa_out.zero_async(stream)?;
            d_fa_lse.zero_async(stream)?;
            d_x_sorted.zero_async(stream)?;
            d_unpacked_i8.zero_async(stream)?;
            Ok(())
        };

        let snapshot_outputs = || -> Result<Vec<u8>> {
            let mut snap = Vec::new();
            for (buf, len) in [
                (&d_h_res, mhc_s * 16 * 4),
                (&d_mhc_post, mhc_s * 4 * mhc_c * 2),
                (&d_sw_out, sw_m * sw_k * 2),
                (&d_sw_q, sw_m * sw_k),
                (&d_sw_s, sw_m * 4),
                (&d_fa_out, fa_q.len() * 2),
                (&d_fa_lse, fa_b * fa_hq * fa_sq * 4),
                (&d_x_sorted, gather_total * gather_cols * 2),
                (&d_unpacked_i8, u_n * u_k),
            ] {
                let mut tmp = vec![0u8; len];
                buf.download_at_sync(0, &mut tmp, stream)?;
                snap.extend_from_slice(&tmp);
            }
            Ok(snap)
        };

        // Eager baseline run.
        zero_outputs()?;
        launch_chain()?;
        let eager_bytes = snapshot_outputs()?;

        // Capture + replay run in a dedicated ephemeral graph slot.
        let owner_token = Arc::new(());
        let owner_weak: Weak<()> = Arc::downgrade(&owner_token);
        let slot_key: GraphSlotKey = (0xFE05, 0, 0, 0, 0x0000_0000_0000_805B);
        let map_cap_err = |e: CaptureSegmentError| match e {
            CaptureSegmentError::RecoverableCapture(err) | CaptureSegmentError::Fatal(err) => err,
        };

        zero_outputs()?;
        cuda.sync_compute_stream()?;
        let lease = cuda
            .graph_slot_for(slot_key, &owner_weak, &[], &[])
            .map_err(map_cap_err)?;
        let cap_guard = cuda.begin_capture().map_err(map_cap_err)?;
        if let Err(err) = launch_chain() {
            cuda.abort_capture_segment(cap_guard);
            self.engine.destroy_graph_slots(&[lease]);
            return Err(err);
        }
        let end_res = cuda
            .end_and_launch_capture_segment(lease.slot_idx, cap_guard)
            .map_err(map_cap_err);
        if let Err(err) = end_res {
            self.engine.destroy_graph_slots(&[lease]);
            return Err(err);
        }
        let first_graph_bytes = snapshot_outputs()?;

        // Clear all outputs and replay the instantiated CUgraphExec a second time.
        zero_outputs()?;
        let t_start = TimingEvent::new(Arc::clone(&driver))?;
        let t_end = TimingEvent::new(Arc::clone(&driver))?;
        t_start.record(stream)?;
        let replay_res = cuda.launch_graph(lease.slot_idx);
        t_end.record(stream)?;
        t_end.synchronize()?;
        let replay_ms = t_end.elapsed_ms_since(&t_start).unwrap_or(0.0);
        let replay_bytes = snapshot_outputs()?;
        self.engine.destroy_graph_slots(&[lease]);
        replay_res?;

        let cuda_graph_bit_exact =
            eager_bytes == first_graph_bytes && eager_bytes == replay_bytes;
        let cuda_graph_detail = format!(
            "captured_bytes={}, launch1_exact={}, replay_exact={}, replay_ms={replay_ms:.3}",
            eager_bytes.len(),
            eager_bytes == first_graph_bytes,
            eager_bytes == replay_bytes,
        );

        KernelParityReport {
            entries,
            cuda_graph_bit_exact,
            cuda_graph_detail,
        }
        };

        self.sample_vram_peak();
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dit_quant_format_properties_and_slab_handles_are_consistent() {
        assert!(!DitQuantFormat::Bf16.is_convrot_int8_family());
        assert!(!DitQuantFormat::F32.is_convrot_int8_family());
        assert!(!DitQuantFormat::NvFp4.is_convrot_int8_family());
        assert!(DitQuantFormat::Int8ConvRot.is_convrot_int8_family());
        assert!(DitQuantFormat::W4a8ConvRot.is_convrot_int8_family());
        assert!(DitQuantFormat::Int4ConvRot.is_convrot_int8_family());

        assert_eq!(DitQuantFormat::Int4ConvRot.unpack_bytes(2048, 512), 2048 * 512);
        assert_eq!(DitQuantFormat::W4a8ConvRot.unpack_bytes(2048, 512), 2048 * 512);
        assert_eq!(DitQuantFormat::Int8ConvRot.unpack_bytes(2048, 512), 0);
        assert_eq!(DitQuantFormat::NvFp4.to_weight_encoding(), WeightEncoding::NvFp4);
        assert_eq!(DitQuantFormat::Int4ConvRot.to_weight_encoding(), WeightEncoding::Int8);

        let h_vram = SlabWeightHandle::vram(1, 4096);
        let h_ram = SlabWeightHandle::pinned_ram(2, 8192);
        let h_disk = SlabWeightHandle::direct_disk(3, 4096 * 16, 16384);
        assert_eq!(h_vram.tier, SlabTier::Vram);
        assert_eq!(h_ram.tier, SlabTier::PinnedHostRam);
        assert_eq!(h_disk.tier, SlabTier::DirectDisk);
        assert_eq!(h_disk.disk_offset, 65536);
    }

    #[test]
    fn dit_step_metrics_accumulate_and_reset_accurately() {
        let mut a = DitStepMetrics {
            step_ms: 10.0,
            attn_ms: 3.0,
            moe_ms: 5.0,
            comm_ms: 2.0,
            disk_read_bytes: 1024,
            disk_wait_ms: 1.5,
            h2d_bytes: 2048,
            h2d_ms: 0.5,
            peak_vram_bytes: 10_000,
            vram_resident_slabs: 4,
            ram_resident_slabs: 2,
            disk_streamed_slabs: 1,
        };
        let b = DitStepMetrics {
            step_ms: 12.0,
            attn_ms: 4.0,
            moe_ms: 6.0,
            comm_ms: 2.0,
            disk_read_bytes: 512,
            disk_wait_ms: 0.5,
            h2d_bytes: 1024,
            h2d_ms: 0.25,
            peak_vram_bytes: 15_000,
            vram_resident_slabs: 4,
            ram_resident_slabs: 3,
            disk_streamed_slabs: 2,
        };
        a.accumulate(&b);
        assert_eq!(a.step_ms, 22.0);
        assert_eq!(a.disk_read_bytes, 1536);
        assert_eq!(a.h2d_bytes, 3072);
        assert_eq!(a.peak_vram_bytes, 15_000);
        assert_eq!(a.ram_resident_slabs, 3);
        assert_eq!(a.disk_streamed_slabs, 3);

        a.reset();
        assert_eq!(a, DitStepMetrics::default());
    }

    #[test]
    fn kernel_parity_report_all_passed_requires_all_kernels_and_graph_exact() {
        let mut report = KernelParityReport {
            entries: vec![KernelParityEntry {
                kernel_name: "moe_gather_bf16".to_owned(),
                passed: true,
                max_abs_err: 0.0,
                tolerance: 0.0,
                detail: "ok".to_owned(),
            }],
            cuda_graph_bit_exact: true,
            cuda_graph_detail: "exact".to_owned(),
        };
        assert!(report.all_passed());
        report.cuda_graph_bit_exact = false;
        assert!(!report.all_passed());
    }
}

#[cfg(all(test, feature = "cuda"))]
mod slab_tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn a_slab_is_filled_in_place_with_zeros_in_its_gaps() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&(0..=255).collect::<Vec<u8>>()).unwrap();
        let file = Arc::new(file.reopen().unwrap());
        let parts = vec![
            SlabPart::made(0, vec![1, 2, 3]),
            SlabPart::in_file(256, &file, 10, 20),
            SlabPart::in_file(276, &file, 200, 5),
            SlabPart::made(512, vec![9; 8]),
        ];
        let slab = Slab { id: 0, bytes: 768, parts };
        let mut whole = vec![0; 768];
        whole[..3].copy_from_slice(&[1, 2, 3]);
        whole[256..276].copy_from_slice(&(10..30).collect::<Vec<u8>>());
        whole[276..281].copy_from_slice(&(200..205).collect::<Vec<u8>>());
        whole[512..520].fill(9);

        let mut ram = RamToLock::counted_elsewhere(768).unwrap();
        let filled = slab.fill(ram.as_uninit()).unwrap();
        assert!(ram.unlocked(filled) == whole && slab.to_vec().unwrap() == whole);

        let short = Slab { id: 0, bytes: 256, parts: vec![SlabPart::in_file(0, &file, 250, 20)] };
        let mut ram = RamToLock::counted_elsewhere(256).unwrap();
        assert!(short.fill(ram.as_uninit()).is_err());
    }
}
