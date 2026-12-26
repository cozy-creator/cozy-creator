//! General-purpose KV cache on the card and in RAM, with native OCP FP8 E4M3FN storage and double-buffered rotating
//! staging prefetch (`strassen::exec::kv_cache`, `cr-577`). It writes no files (`cr-595`): where neither has room for a
//! layer, the model computes it anew.
//!
//! Single-authority invariants:
//! - **Tier 0 (`Vram`):** Backed directly by [`DeviceTensorStore`] (and `varena::GpuMemoryManager`
//!   on CUDA). Native `Bf16` layers retain device-resident handles zero-copy (`DeviceDirect`
//!   eligible, requiring `0` additional VRAM bytes against live headroom). `Fp8E4m3` (and
//!   non-BF16 casts) quantize/dequantize directly on GPU (`compute_stream`) with zero D2H/H2D
//!   bounce and zero CPU codec overhead.
//! - **Tier 1 (`PinnedHost`):** Strictly governed by [`varena::PinnedHostBudget`] + cross-process
//!   host ledger (`RS-10`) + `host_ram_reclaim`, ALWAYS backed by real page-locked `PinnedHostBuf`
//!   on CUDA (never silently falling back to pageable `Vec<u8>`). On CUDA, `Fp8E4m3` quantizes on
//!   GPU before DMAing the half-size FP8+scale slab D2H/H2D asynchronously on `copy_stream` into
//!   double-buffered rotating VRAM staging slots (`>= 2`), fenced with `SyncEvent` (`ready_event`
//!   + `free_event`) and `record_stream(compute_stream)` with zero redundant D2D copies.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::adapter::{f16_bits_to_f32, f32_to_f16_bits};
use crate::engine::Engine;
use crate::exec::adapter_cache::{decode_e4m3_f32, encode_e4m3_nearest};
use crate::exec::executor::ExecError;
#[cfg(feature = "cuda")]
use crate::exec::executor::map_strassen_err;
use crate::exec::graph::{DType, TensorDesc};
use crate::exec::tensor_store::{DeviceTensorId, DeviceTensorStore};
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::{Memory, ShortAt, Shortage};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{CuDevicePtr, DeviceBuf, PinnedHostBuf, SyncEvent};
#[cfg(feature = "cuda")]
use crate::engine::CudaEngineInner;

/// OCP FP8 E4M3FN finite representable maximum (`448.0`).
const FP8_E4M3_MAX: f32 = 448.0;
/// Safe positive scale floor preventing `1.0 / scale` overflow to infinity on tiny/zero tensors.
const FP8_SCALE_FLOOR: f32 = 1e-30;
static NEXT_KV_CACHE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_kv_cache_id() -> u64 {
    NEXT_KV_CACHE_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
const fn align_up_16(n: usize) -> usize {
    (n + 15) & !15
}

const fn default_seq_axis() -> usize {
    1
}

/// Storage precision for cached K/V tensors inside a KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvStorageDType {
    /// Store K/V in `BF16` (`2 B/elem`; zero conversion and `DeviceDirect` eligible when compute
    /// tensors are `BF16` and resident in Tier 0 VRAM).
    Bf16,
    /// Store K/V quantized to OCP FP8 E4M3FN (`1 B/elem` + `f32` scales), halving VRAM, pinned
    /// host RAM, and PCIe traffic.
    Fp8E4m3,
}

/// Quantization scale granularity used when `storage_dtype == KvStorageDType::Fp8E4m3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvScaleGranularity {
    /// One `f32` scale per `(batch, head)` slice respecting [`KvCacheConfig::seq_axis`]
    /// (`[B, S, H, D]` for `seq_axis == 1`, `[B, H, S, D]` for `seq_axis == 2`, `[S, H, D]` for
    /// `seq_axis == 0`, `[H, S, D]` for `seq_axis == 1`; falls back to 1 per-tensor scale for
    /// other ranks).
    PerHead,
    /// Single `f32` scale shared across the entire K or V tensor.
    PerTensor,
}

/// Physical storage tier currently holding a cached layer's `(K, V)` slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvTier {
    /// Tier 0: GPU VRAM backed by [`DeviceTensorStore`].
    Vram,
    /// Tier 1: Pinned host RAM governed by `varena::PinnedHostBudget` + `RS-10` host ledger,
    /// streamed via double-buffered async `copy_stream` prefetch.
    PinnedHost,
}

/// Residency placement policy for a KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvResidencyPolicy {
    /// The card within `vram_budget_bytes`, then RAM, then the card within `vram_budget_without_ram`. A layer that fits
    /// nowhere fails with `OutOfMemory`, and those written stay.
    Auto,
    /// Require Tier 0 (`Vram`) residency for every layer; fail loudly with `OutOfMemory` on exhaustion.
    ForceVram,
    /// Require Tier 1 (`PinnedHost`) residency for every layer; fail loudly with `OutOfMemory` on exhaustion.
    ForceHost,
}

/// Configuration for creating a request-scoped KV cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheConfig {
    /// Number of transformer layers (`0..num_layers`).
    pub num_layers: usize,
    /// Storage precision (`Bf16` or `Fp8E4m3`).
    pub storage_dtype: KvStorageDType,
    /// Scale granularity for `Fp8E4m3` quantization.
    pub scale_granularity: KvScaleGranularity,
    /// Sequence axis of cached K/V tensors (defaults to `1` for `[B, S, H, D]`; set `2` for
    /// `[B, H, S, D]` so `PerHead` FP8 scaling selects the true head dimension).
    #[serde(default = "default_seq_axis")]
    pub seq_axis: usize,
    /// Residency placement policy (`Auto`, `ForceVram`, `ForceHost`).
    pub policy: KvResidencyPolicy,
    /// Optional explicit VRAM cap in bytes for Tier 0 slabs (applied in addition to live `varena` headroom).
    pub vram_budget_bytes: Option<u64>,
    /// Optional explicit host-RAM cap in bytes for Tier 1 slabs + pinned staging buffers (applied
    /// in addition to `varena::PinnedHostBudget`).
    pub host_budget_bytes: Option<u64>,
    /// What the cache may take of the card where RAM has no room: weights make way for it, as they can be read again.
    pub vram_budget_without_ram: Option<u64>,
    /// Number of rotating VRAM staging slots for double-buffered async prefetch (minimum `2`).
    pub staging_slots: usize,
}

impl KvCacheConfig {
    /// Default configuration for `num_layers` (`Bf16`, `PerHead`, `seq_axis = 1`, `Auto`, 2
    /// rotating staging slots).
    pub fn new(num_layers: usize) -> Self {
        Self {
            num_layers,
            storage_dtype: KvStorageDType::Bf16,
            scale_granularity: KvScaleGranularity::PerHead,
            seq_axis: 1,
            policy: KvResidencyPolicy::Auto,
            vram_budget_bytes: None,
            host_budget_bytes: None,
            vram_budget_without_ram: None,
            staging_slots: 2,
        }
    }

    /// Convenience constructor for 8-bit (`Fp8E4m3`, `PerHead`) storage with `Auto`.
    pub fn fp8(num_layers: usize) -> Self {
        Self::new(num_layers).with_storage_dtype(KvStorageDType::Fp8E4m3)
    }

    /// Standard diffusion prefix KV cache configuration (`PerHead`, `seq_axis = 1`, 2 rotating
    /// staging slots) paired with [`crate::author::Request::place_kv_cache`]
    /// (`cr-595` / `cr-612`).
    pub fn for_diffusion_prefix(
        num_layers: usize,
        storage_dtype: KvStorageDType,
        policy: KvResidencyPolicy,
    ) -> Self {
        Self::new(num_layers)
            .with_storage_dtype(storage_dtype)
            .with_scale_granularity(KvScaleGranularity::PerHead)
            .with_seq_axis(1)
            .with_policy(policy)
            .with_staging_slots(2)
    }

    #[inline]
    pub fn with_storage_dtype(mut self, storage_dtype: KvStorageDType) -> Self {
        self.storage_dtype = storage_dtype;
        self
    }

    #[inline]
    pub fn with_scale_granularity(mut self, scale_granularity: KvScaleGranularity) -> Self {
        self.scale_granularity = scale_granularity;
        self
    }

    #[inline]
    pub fn with_seq_axis(mut self, seq_axis: usize) -> Self {
        self.seq_axis = seq_axis;
        self
    }

    #[inline]
    pub fn with_policy(mut self, policy: KvResidencyPolicy) -> Self {
        self.policy = policy;
        self
    }

    #[inline]
    pub fn with_vram_budget(mut self, bytes: u64) -> Self {
        self.vram_budget_bytes = Some(bytes);
        self
    }

    #[inline]
    pub fn with_host_budget(mut self, bytes: u64) -> Self {
        self.host_budget_bytes = Some(bytes);
        self
    }

    #[inline]
    pub fn with_vram_budget_without_ram(mut self, bytes: u64) -> Self {
        self.vram_budget_without_ram = Some(bytes);
        self
    }

    #[inline]
    pub fn with_staging_slots(mut self, slots: usize) -> Self {
        self.staging_slots = slots.max(2);
        self
    }
}

/// Snapshot of one populated layer's metadata inside a KV cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvLayerInfo {
    pub layer: usize,
    pub tier: KvTier,
    pub storage_dtype: KvStorageDType,
    pub k_desc: TensorDesc,
    pub v_desc: TensorDesc,
    /// Actual stored payload bytes across K + V (including FP8 scales + alignment).
    pub stored_bytes: u64,
    /// Logical uncompressed K + V compute bytes (`k_desc.byte_len() + v_desc.byte_len()`).
    pub logical_bytes: u64,
    /// Monotonic per-layer write sequence incremented on every write/append.
    pub write_seq: u64,
    /// `true` when the layer is Tier 0 VRAM-resident with native `Bf16` handles usable directly
    /// via `ExecInput::DeviceDirect` with zero copy.
    pub device_direct_eligible: bool,
}

/// Aggregate occupancy and transfer telemetry of a KV cache.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheStats {
    pub num_layers: usize,
    pub populated_layers: usize,
    pub vram_layers: usize,
    pub host_layers: usize,
    pub vram_bytes: u64,
    /// Total pinned host RAM bytes held across Tier 1 layers AND active pinned staging buffers.
    pub host_bytes: u64,
    pub prefetch_hits: u64,
    pub prefetch_misses: u64,
    pub host_to_device_bytes: u64,
    pub staging_slot_count: usize,
}

/// Observable state of one rotating double-buffered prefetch staging slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagingSlotState {
    Empty,
    Prefetching {
        layer: usize,
        write_seq: u64,
        generation: u64,
    },
    Ready {
        layer: usize,
        write_seq: u64,
        generation: u64,
    },
    Consumed {
        layer: usize,
        write_seq: u64,
        generation: u64,
    },
}

// ============================================================================
// Pure BF16 / OCP FP8 E4M3FN K/V Codec + Unified 16-Byte Aligned Packed Layout
// ============================================================================

/// Encoded single-tensor (`K` or `V`) payload.
#[derive(Debug, Clone)]
pub struct KvEncodedTensor {
    pub desc: TensorDesc,
    pub storage_dtype: KvStorageDType,
    pub scale_granularity: KvScaleGranularity,
    pub seq_axis: usize,
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
}

impl KvEncodedTensor {
    /// Total stored bytes (`data` + `scales` `f32` bytes).
    #[inline]
    pub fn stored_bytes(&self) -> usize {
        self.data
            .len()
            .saturating_add(self.scales.len().saturating_mul(4))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Fp8ScaleLayout {
    num_scales: usize,
    outer_count: usize,
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    /// `false`: `[outer, seq, heads, head_dim]` (`BSHD`); `true`: `[outer, heads, seq, head_dim]` (`BHSD`).
    layout_bhsd: bool,
}

/// 16-byte-aligned single-slab layout for a `(K, V)` pair shared identically across Tier 0
/// `EncodedCuda`, Tier 1 `PinnedHost`, and CUDA async staging slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackedKvLayout {
    k_data_off: usize,
    k_data_len: usize,
    v_data_off: usize,
    v_data_len: usize,
    k_scales_off: usize,
    k_scales_len: usize,
    v_scales_off: usize,
    v_scales_len: usize,
    total_bytes: usize,
}

impl PackedKvLayout {
    fn compute(
        k_desc: &TensorDesc,
        v_desc: &TensorDesc,
        storage_dtype: KvStorageDType,
        granularity: KvScaleGranularity,
        seq_axis: usize,
    ) -> Result<Self, ExecError> {
        let (k_numel, _) = validate_float_kv_desc(k_desc, "PackedKvLayout(k)")?;
        let (v_numel, _) = validate_float_kv_desc(v_desc, "PackedKvLayout(v)")?;
        let (k_data_len, v_data_len, k_scales_len, v_scales_len) = match storage_dtype {
            KvStorageDType::Bf16 => (k_numel.saturating_mul(2), v_numel.saturating_mul(2), 0, 0),
            KvStorageDType::Fp8E4m3 => {
                let ks = if k_numel == 0 {
                    0
                } else {
                    fp8_scale_layout(&k_desc.shape, granularity, seq_axis)
                        .num_scales
                        .saturating_mul(4)
                };
                let vs = if v_numel == 0 {
                    0
                } else {
                    fp8_scale_layout(&v_desc.shape, granularity, seq_axis)
                        .num_scales
                        .saturating_mul(4)
                };
                (k_numel, v_numel, ks, vs)
            }
        };
        let k_data_off = 0usize;
        let v_data_off = align_up_16(k_data_off.saturating_add(k_data_len));
        let k_scales_off = align_up_16(v_data_off.saturating_add(v_data_len));
        let v_scales_off = align_up_16(k_scales_off.saturating_add(k_scales_len));
        let total_bytes = v_scales_off.saturating_add(v_scales_len);
        Ok(Self {
            k_data_off,
            k_data_len,
            v_data_off,
            v_data_len,
            k_scales_off,
            k_scales_len,
            v_scales_off,
            v_scales_len,
            total_bytes,
        })
    }

    fn pack_encoded(&self, k: &KvEncodedTensor, v: &KvEncodedTensor) -> Vec<u8> {
        let mut out = vec![0u8; self.total_bytes];
        self.write_encoded_into(&mut out, k, v);
        out
    }

    fn write_encoded_into(&self, dst: &mut [u8], k: &KvEncodedTensor, v: &KvEncodedTensor) {
        debug_assert!(dst.len() >= self.total_bytes);
        dst[self.k_data_off..self.k_data_off + self.k_data_len].copy_from_slice(&k.data);
        dst[self.v_data_off..self.v_data_off + self.v_data_len].copy_from_slice(&v.data);
        for (i, &s) in k.scales.iter().enumerate() {
            let off = self.k_scales_off + i * 4;
            dst[off..off + 4].copy_from_slice(&s.to_le_bytes());
        }
        for (i, &s) in v.scales.iter().enumerate() {
            let off = self.v_scales_off + i * 4;
            dst[off..off + 4].copy_from_slice(&s.to_le_bytes());
        }
    }

    fn decode_pair(
        &self,
        packed: &[u8],
        storage_dtype: KvStorageDType,
        granularity: KvScaleGranularity,
        seq_axis: usize,
        k_desc: &TensorDesc,
        v_desc: &TensorDesc,
    ) -> Result<(Vec<u8>, Vec<u8>), ExecError> {
        if packed.len() < self.total_bytes {
            return Err(ExecError::ByteLengthMismatch {
                context: "PackedKvLayout::decode_pair".to_owned(),
                expected: self.total_bytes,
                actual: packed.len(),
            });
        }
        let k_data = &packed[self.k_data_off..self.k_data_off + self.k_data_len];
        let v_data = &packed[self.v_data_off..self.v_data_off + self.v_data_len];
        let k_scales = read_f32_le_slice(&packed[self.k_scales_off..self.k_scales_off + self.k_scales_len]);
        let v_scales = read_f32_le_slice(&packed[self.v_scales_off..self.v_scales_off + self.v_scales_len]);
        let k = decode_kv_payload(storage_dtype, granularity, seq_axis, k_data, &k_scales, k_desc)?;
        let v = decode_kv_payload(storage_dtype, granularity, seq_axis, v_data, &v_scales, v_desc)?;
        Ok((k, v))
    }
}

fn read_f32_le_slice(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[inline]
fn validate_float_kv_desc(desc: &TensorDesc, context: &str) -> Result<(usize, usize), ExecError> {
    if !matches!(desc.dtype, DType::Bf16 | DType::F32 | DType::Fp16) {
        return Err(ExecError::InvalidTensorBinding {
            context: context.to_owned(),
            detail: format!(
                "KV cache requires float dtype (Bf16, F32, or Fp16), got {}",
                desc.dtype
            ),
        });
    }
    let numel = desc.numel().map_err(|e| ExecError::InvalidTensorBinding {
        context: context.to_owned(),
        detail: e.to_string(),
    })?;
    let byte_len =
        usize::try_from(desc.byte_len().map_err(|e| ExecError::InvalidTensorBinding {
            context: context.to_owned(),
            detail: e.to_string(),
        })?)
        .map_err(|_| ExecError::InvalidTensorBinding {
            context: context.to_owned(),
            detail: "tensor byte length overflows usize".to_owned(),
        })?;
    Ok((numel, byte_len))
}

#[cfg(feature = "cuda")]
#[inline]
fn dtype_to_cuda_code(dtype: DType, context: &str) -> Result<i32, ExecError> {
    match dtype {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::Fp16 => Ok(2),
        other => Err(ExecError::InvalidTensorBinding {
            context: context.to_owned(),
            detail: format!("unsupported KV float dtype {other}"),
        }),
    }
}

/// Compute scale-group layout for `granularity` over `shape` respecting `seq_axis`.
///
/// - `PerTensor`: 1 scale over all elements.
/// - `PerHead`:
///   - 4D `[B, S, H, D]` (`seq_axis == 1`): `B * H` scales (`layout_bhsd = false`)
///   - 4D `[B, H, S, D]` (`seq_axis == 2`): `B * H` scales (`layout_bhsd = true`)
///   - 3D `[S, H, D]` (`seq_axis == 0`): `H` scales (`layout_bhsd = false`)
///   - 3D `[H, S, D]` (`seq_axis == 1`): `H` scales (`layout_bhsd = true`)
///   - Any other rank or axis: falls back cleanly to 1 per-tensor scale.
#[inline]
fn fp8_scale_layout(
    shape: &[usize],
    granularity: KvScaleGranularity,
    seq_axis: usize,
) -> Fp8ScaleLayout {
    let total: usize = shape.iter().copied().product();
    let per_tensor = Fp8ScaleLayout {
        num_scales: 1,
        outer_count: 1,
        seq_len: total,
        heads: 1,
        head_dim: 1,
        layout_bhsd: true,
    };
    match granularity {
        KvScaleGranularity::PerTensor => per_tensor,
        KvScaleGranularity::PerHead => match *shape {
            [b, s, h, d] if seq_axis == 1 && b > 0 && s > 0 && h > 0 && d > 0 => Fp8ScaleLayout {
                num_scales: b * h,
                outer_count: b,
                seq_len: s,
                heads: h,
                head_dim: d,
                layout_bhsd: false,
            },
            [b, h, s, d] if seq_axis == 2 && b > 0 && s > 0 && h > 0 && d > 0 => Fp8ScaleLayout {
                num_scales: b * h,
                outer_count: b,
                seq_len: s,
                heads: h,
                head_dim: d,
                layout_bhsd: true,
            },
            [s, h, d] if seq_axis == 0 && s > 0 && h > 0 && d > 0 => Fp8ScaleLayout {
                num_scales: h,
                outer_count: 1,
                seq_len: s,
                heads: h,
                head_dim: d,
                layout_bhsd: false,
            },
            [h, s, d] if seq_axis == 1 && s > 0 && h > 0 && d > 0 => Fp8ScaleLayout {
                num_scales: h,
                outer_count: 1,
                seq_len: s,
                heads: h,
                head_dim: d,
                layout_bhsd: true,
            },
            _ => per_tensor,
        },
    }
}

#[inline]
fn scale_group_index(layout: Fp8ScaleLayout, flat_idx: usize) -> usize {
    if layout.num_scales == 1 {
        0
    } else if layout.layout_bhsd {
        let group_elems = layout.seq_len * layout.head_dim;
        flat_idx / group_elems
    } else {
        let shd = layout.seq_len * layout.heads * layout.head_dim;
        let hd = layout.heads * layout.head_dim;
        let b = flat_idx / shd;
        let rem = flat_idx - b * shd;
        let h = (rem % hd) / layout.head_dim;
        b * layout.heads + h
    }
}

#[inline]
fn read_elem_f32(bytes: &[u8], dtype: DType, idx: usize) -> f32 {
    match dtype {
        DType::Bf16 => {
            let off = idx * 2;
            bf16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
        }
        DType::F32 => {
            let off = idx * 4;
            f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ])
        }
        DType::Fp16 => {
            let off = idx * 2;
            f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
        }
        _ => unreachable!("validated float dtype"),
    }
}

#[inline]
fn write_elem_f32(out: &mut [u8], dtype: DType, idx: usize, val: f32) {
    match dtype {
        DType::Bf16 => {
            let off = idx * 2;
            out[off..off + 2].copy_from_slice(&f32_to_bf16_bits(val).to_le_bytes());
        }
        DType::F32 => {
            let off = idx * 4;
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        DType::Fp16 => {
            let off = idx * 2;
            out[off..off + 2].copy_from_slice(&f32_to_f16_bits(val).to_le_bytes());
        }
        _ => unreachable!("validated float dtype"),
    }
}

/// Quantize a contiguous `Bf16` / `F32` / `Fp16` K or V tensor into OCP FP8 E4M3FN bytes
/// paired with per-head (`seq_axis = 1`, `[B, S, H, D]`) or per-tensor `f32` scales.
pub fn quantize_kv_to_fp8_e4m3(
    bytes: &[u8],
    desc: &TensorDesc,
    granularity: KvScaleGranularity,
) -> Result<KvEncodedTensor, ExecError> {
    quantize_kv_to_fp8_e4m3_with_seq_axis(bytes, desc, granularity, 1)
}

/// Quantize a contiguous `Bf16` / `F32` / `Fp16` K or V tensor into OCP FP8 E4M3FN bytes
/// paired with per-head or per-tensor `f32` scales respecting an explicit `seq_axis`
/// (`1` for `[B, S, H, D]`, `2` for `[B, H, S, D]`, etc.).
pub fn quantize_kv_to_fp8_e4m3_with_seq_axis(
    bytes: &[u8],
    desc: &TensorDesc,
    granularity: KvScaleGranularity,
    seq_axis: usize,
) -> Result<KvEncodedTensor, ExecError> {
    let (numel, expected_bytes) = validate_float_kv_desc(desc, "quantize_kv_to_fp8_e4m3")?;
    if bytes.len() != expected_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: "quantize_kv_to_fp8_e4m3".to_owned(),
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }
    let layout = fp8_scale_layout(&desc.shape, granularity, seq_axis);
    let dtype = desc.dtype;
    let num_scales = layout.num_scales;
    const PAR_MIN_ELEMS: usize = 131_072;

    let n_threads = if numel >= PAR_MIN_ELEMS {
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(16)
    } else {
        1
    };

    let amax = if n_threads > 1 {
        let chunk = numel.div_ceil(n_threads);
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..n_threads)
                .filter_map(|t| {
                    let start = t * chunk;
                    if start >= numel {
                        return None;
                    }
                    let end = (start + chunk).min(numel);
                    Some(s.spawn(move || {
                        let mut local = vec![0.0_f32; num_scales];
                        for i in start..end {
                            let g = scale_group_index(layout, i);
                            let v = read_elem_f32(bytes, dtype, i).abs();
                            if v.is_finite() && v > local[g] {
                                local[g] = v;
                            }
                        }
                        local
                    }))
                })
                .collect();
            let mut merged = vec![0.0_f32; num_scales];
            for h in handles {
                let local = h.join().expect("fp8 amax worker thread panicked");
                for (dst, src) in merged.iter_mut().zip(local.iter()) {
                    if *src > *dst {
                        *dst = *src;
                    }
                }
            }
            merged
        })
    } else {
        let mut amax = vec![0.0_f32; num_scales];
        for i in 0..numel {
            let g = scale_group_index(layout, i);
            let v = read_elem_f32(bytes, dtype, i).abs();
            if v.is_finite() && v > amax[g] {
                amax[g] = v;
            }
        }
        amax
    };

    let mut scales = Vec::with_capacity(num_scales);
    let mut inv_scales = Vec::with_capacity(num_scales);
    for &m in &amax {
        let s = if m == 0.0 || !m.is_finite() {
            1.0_f32
        } else {
            (m / FP8_E4M3_MAX).max(FP8_SCALE_FLOOR)
        };
        scales.push(s);
        inv_scales.push(1.0_f32 / s);
    }

    let mut data = vec![0u8; numel];
    if n_threads > 1 {
        let chunk = numel.div_ceil(n_threads);
        let inv_ref = inv_scales.as_slice();
        std::thread::scope(|s| {
            for (t, dst_chunk) in data.chunks_mut(chunk).enumerate() {
                let base = t * chunk;
                s.spawn(move || {
                    for (j, dst) in dst_chunk.iter_mut().enumerate() {
                        let i = base + j;
                        let inv = inv_ref[scale_group_index(layout, i)];
                        let v = read_elem_f32(bytes, dtype, i);
                        *dst = encode_e4m3_nearest(v * inv);
                    }
                });
            }
        });
    } else {
        for (i, dst) in data.iter_mut().enumerate() {
            let inv = inv_scales[scale_group_index(layout, i)];
            let v = read_elem_f32(bytes, dtype, i);
            *dst = encode_e4m3_nearest(v * inv);
        }
    }

    Ok(KvEncodedTensor {
        desc: desc.clone(),
        storage_dtype: KvStorageDType::Fp8E4m3,
        scale_granularity: granularity,
        seq_axis,
        data,
        scales,
    })
}

/// Dequantize an OCP FP8 E4M3FN [`KvEncodedTensor`] back into contiguous bytes matching
/// `encoded.desc`.
pub fn dequantize_kv_from_fp8_e4m3(encoded: &KvEncodedTensor) -> Result<Vec<u8>, ExecError> {
    if encoded.storage_dtype != KvStorageDType::Fp8E4m3 {
        return Err(ExecError::InvalidTensorBinding {
            context: "dequantize_kv_from_fp8_e4m3".to_owned(),
            detail: format!("expected Fp8E4m3 storage, got {:?}", encoded.storage_dtype),
        });
    }
    dequantize_fp8_raw(
        &encoded.data,
        &encoded.scales,
        &encoded.desc,
        encoded.scale_granularity,
        encoded.seq_axis,
    )
}

fn dequantize_fp8_raw(
    data: &[u8],
    scales: &[f32],
    desc: &TensorDesc,
    granularity: KvScaleGranularity,
    seq_axis: usize,
) -> Result<Vec<u8>, ExecError> {
    let (numel, out_bytes) = validate_float_kv_desc(desc, "dequantize_fp8_raw")?;
    if data.len() != numel {
        return Err(ExecError::ByteLengthMismatch {
            context: "dequantize_fp8_raw".to_owned(),
            expected: numel,
            actual: data.len(),
        });
    }
    let layout = fp8_scale_layout(&desc.shape, granularity, seq_axis);
    if scales.len() != layout.num_scales {
        return Err(ExecError::InvalidTensorBinding {
            context: "dequantize_fp8_raw".to_owned(),
            detail: format!(
                "FP8 scale count {} != expected {} for shape {:?} ({granularity:?}, seq_axis={seq_axis})",
                scales.len(),
                layout.num_scales,
                desc.shape
            ),
        });
    }
    for (idx, &s) in scales.iter().enumerate() {
        if !s.is_finite() || s <= 0.0 {
            return Err(ExecError::InvalidTensorBinding {
                context: "dequantize_fp8_raw".to_owned(),
                detail: format!("non-positive or non-finite FP8 scale[{idx}]={s}"),
            });
        }
    }

    let mut out = vec![0u8; out_bytes];
    let dtype = desc.dtype;
    let elem_bytes = match dtype {
        DType::Bf16 | DType::Fp16 => 2usize,
        DType::F32 => 4usize,
        _ => unreachable!("validated float dtype"),
    };
    const PAR_MIN_ELEMS: usize = 131_072;
    let n_threads = if numel >= PAR_MIN_ELEMS {
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(16)
    } else {
        1
    };
    if n_threads > 1 {
        let chunk_elems = numel.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (t, out_chunk) in out.chunks_mut(chunk_elems * elem_bytes).enumerate() {
                let base = t * chunk_elems;
                let count = out_chunk.len() / elem_bytes;
                s.spawn(move || {
                    for j in 0..count {
                        let i = base + j;
                        let sc = scales[scale_group_index(layout, i)];
                        write_elem_f32(out_chunk, dtype, j, decode_e4m3_f32(data[i]) * sc);
                    }
                });
            }
        });
    } else {
        for (i, &code) in data.iter().enumerate() {
            let s = scales[scale_group_index(layout, i)];
            write_elem_f32(&mut out, dtype, i, decode_e4m3_f32(code) * s);
        }
    }
    Ok(out)
}

/// Encode a contiguous `Bf16` / `F32` / `Fp16` K or V tensor into compact `Bf16` bytes.
pub fn encode_kv_to_bf16(bytes: &[u8], desc: &TensorDesc) -> Result<KvEncodedTensor, ExecError> {
    let (numel, expected_bytes) = validate_float_kv_desc(desc, "encode_kv_to_bf16")?;
    if bytes.len() != expected_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: "encode_kv_to_bf16".to_owned(),
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }
    let data = if desc.dtype == DType::Bf16 {
        bytes.to_vec()
    } else {
        let mut out = vec![0u8; numel * 2];
        for i in 0..numel {
            let bits = f32_to_bf16_bits(read_elem_f32(bytes, desc.dtype, i));
            out[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        out
    };
    Ok(KvEncodedTensor {
        desc: desc.clone(),
        storage_dtype: KvStorageDType::Bf16,
        scale_granularity: KvScaleGranularity::PerTensor,
        seq_axis: 1,
        data,
        scales: Vec::new(),
    })
}

/// Decode compact `Bf16` bytes back into contiguous bytes matching `encoded.desc`.
pub fn decode_kv_from_bf16(encoded: &KvEncodedTensor) -> Result<Vec<u8>, ExecError> {
    if encoded.storage_dtype != KvStorageDType::Bf16 {
        return Err(ExecError::InvalidTensorBinding {
            context: "decode_kv_from_bf16".to_owned(),
            detail: format!("expected Bf16 storage, got {:?}", encoded.storage_dtype),
        });
    }
    decode_bf16_raw(&encoded.data, &encoded.desc)
}

fn decode_bf16_raw(data: &[u8], desc: &TensorDesc) -> Result<Vec<u8>, ExecError> {
    let (numel, out_bytes) = validate_float_kv_desc(desc, "decode_bf16_raw")?;
    if data.len() != numel * 2 {
        return Err(ExecError::ByteLengthMismatch {
            context: "decode_bf16_raw".to_owned(),
            expected: numel * 2,
            actual: data.len(),
        });
    }
    if desc.dtype == DType::Bf16 {
        return Ok(data.to_vec());
    }
    let mut out = vec![0u8; out_bytes];
    for i in 0..numel {
        let v = bf16_bits_to_f32(u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]));
        write_elem_f32(&mut out, desc.dtype, i, v);
    }
    Ok(out)
}

fn encode_kv_pair_packed(
    k_bytes: &[u8],
    k_desc: &TensorDesc,
    v_bytes: &[u8],
    v_desc: &TensorDesc,
    storage_dtype: KvStorageDType,
    granularity: KvScaleGranularity,
    seq_axis: usize,
) -> Result<(PackedKvLayout, Vec<u8>), ExecError> {
    let layout = PackedKvLayout::compute(k_desc, v_desc, storage_dtype, granularity, seq_axis)?;
    let (k_enc, v_enc) = match storage_dtype {
        KvStorageDType::Bf16 => (
            encode_kv_to_bf16(k_bytes, k_desc)?,
            encode_kv_to_bf16(v_bytes, v_desc)?,
        ),
        KvStorageDType::Fp8E4m3 => (
            quantize_kv_to_fp8_e4m3_with_seq_axis(k_bytes, k_desc, granularity, seq_axis)?,
            quantize_kv_to_fp8_e4m3_with_seq_axis(v_bytes, v_desc, granularity, seq_axis)?,
        ),
    };
    let packed = layout.pack_encoded(&k_enc, &v_enc);
    Ok((layout, packed))
}

fn decode_kv_payload(
    storage_dtype: KvStorageDType,
    granularity: KvScaleGranularity,
    seq_axis: usize,
    data: &[u8],
    scales: &[f32],
    desc: &TensorDesc,
) -> Result<Vec<u8>, ExecError> {
    match storage_dtype {
        KvStorageDType::Bf16 => decode_bf16_raw(data, desc),
        KvStorageDType::Fp8E4m3 => dequantize_fp8_raw(data, scales, desc, granularity, seq_axis),
    }
}

fn validate_concat_descs(
    a_desc: &TensorDesc,
    b_desc: &TensorDesc,
    axis: usize,
) -> Result<(TensorDesc, usize, usize, usize), ExecError> {
    if a_desc.dtype != b_desc.dtype {
        return Err(ExecError::InvalidTensorBinding {
            context: "kv_append_concat".to_owned(),
            detail: format!("dtype mismatch: existing {} != new {}", a_desc.dtype, b_desc.dtype),
        });
    }
    if a_desc.shape.len() != b_desc.shape.len() || axis >= a_desc.shape.len() {
        return Err(ExecError::InvalidTensorBinding {
            context: "kv_append_concat".to_owned(),
            detail: format!(
                "invalid append axis {axis} for shapes {:?} and {:?}",
                a_desc.shape, b_desc.shape
            ),
        });
    }
    for (ax, (&da, &db)) in a_desc.shape.iter().zip(b_desc.shape.iter()).enumerate() {
        if ax != axis && da != db {
            return Err(ExecError::InvalidTensorBinding {
                context: "kv_append_concat".to_owned(),
                detail: format!(
                    "axis {ax} mismatch: existing {da} != new {db} (shapes {:?} vs {:?})",
                    a_desc.shape, b_desc.shape
                ),
            });
        }
    }
    let mut out_shape = a_desc.shape.clone();
    out_shape[axis] = out_shape[axis]
        .checked_add(b_desc.shape[axis])
        .ok_or_else(|| ExecError::InvalidTensorBinding {
            context: "kv_append_concat".to_owned(),
            detail: "concatenated axis length overflow".to_owned(),
        })?;
    let out_desc = TensorDesc::contiguous(out_shape, a_desc.dtype);
    let elem_bytes = a_desc.dtype.byte_size();
    let outer: usize = a_desc.shape[..axis].iter().product();
    let inner_elems: usize = a_desc.shape[axis + 1..].iter().product();
    let a_chunk = a_desc.shape[axis] * inner_elems * elem_bytes;
    let b_chunk = b_desc.shape[axis] * inner_elems * elem_bytes;
    Ok((out_desc, outer, a_chunk, b_chunk))
}

/// Concatenate two contiguous tensors `a` and `b` along `axis` on host.
fn concat_contiguous_bytes(
    a_bytes: &[u8],
    a_desc: &TensorDesc,
    b_bytes: &[u8],
    b_desc: &TensorDesc,
    axis: usize,
) -> Result<(TensorDesc, Vec<u8>), ExecError> {
    let (out_desc, outer, a_chunk, b_chunk) = validate_concat_descs(a_desc, b_desc, axis)?;
    let mut out = Vec::with_capacity(a_bytes.len().saturating_add(b_bytes.len()));
    for o in 0..outer {
        let a_off = o * a_chunk;
        let b_off = o * b_chunk;
        out.extend_from_slice(&a_bytes[a_off..a_off + a_chunk]);
        out.extend_from_slice(&b_bytes[b_off..b_off + b_chunk]);
    }
    Ok((out_desc, out))
}

// ============================================================================
// CUDA On-Device FP8 Quant/Dequant, Cast, & Concat Helpers (Zero CPU Bounce)
// ============================================================================

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_encode_packed_on_gpu(
    cuda: &CudaEngineInner,
    k_buf: &DeviceBuf,
    k_desc: &TensorDesc,
    v_buf: &DeviceBuf,
    v_desc: &TensorDesc,
    storage_dtype: KvStorageDType,
    granularity: KvScaleGranularity,
    seq_axis: usize,
    layout: PackedKvLayout,
) -> Result<DeviceBuf, ExecError> {
    let stream = cuda.compute_stream();
    let alloc_len = if layout.total_bytes == 0 {
        0
    } else {
        layout.total_bytes.max(256)
    };
    let dst = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), alloc_len, stream)
        .map_err(|e| map_strassen_err("kv_gpu_encode_alloc", alloc_len as u64, e))?;
    if layout.total_bytes == 0 {
        return Ok(dst);
    }

    match storage_dtype {
        KvStorageDType::Fp8E4m3 => {
            if !cuda.ops().has_kv_fp8() {
                return Err(ExecError::Backend {
                    context: "kv_gpu_fp8_quantize".to_owned(),
                    detail: "loaded CUDA sidecar lacks kv_quantize_fp8_e4m3; rebuild strassen-kernels sidecar"
                        .to_owned(),
                });
            }
            let k_code = dtype_to_cuda_code(k_desc.dtype, "kv_gpu_fp8_quantize(k)")?;
            let v_code = dtype_to_cuda_code(v_desc.dtype, "kv_gpu_fp8_quantize(v)")?;
            let kl = fp8_scale_layout(&k_desc.shape, granularity, seq_axis);
            let vl = fp8_scale_layout(&v_desc.shape, granularity, seq_axis);
            cuda.ops()
                .kv_quantize_fp8_e4m3(
                    k_buf.ptr(),
                    dst.ptr() + layout.k_data_off as u64,
                    dst.ptr() + layout.k_scales_off as u64,
                    k_code,
                    kl.outer_count as i64,
                    kl.seq_len as i64,
                    kl.heads as i64,
                    kl.head_dim as i64,
                    kl.layout_bhsd,
                    stream,
                )
                .map_err(|e| map_strassen_err("kv_gpu_fp8_quantize_k", layout.k_data_len as u64, e))?;
            cuda.ops()
                .kv_quantize_fp8_e4m3(
                    v_buf.ptr(),
                    dst.ptr() + layout.v_data_off as u64,
                    dst.ptr() + layout.v_scales_off as u64,
                    v_code,
                    vl.outer_count as i64,
                    vl.seq_len as i64,
                    vl.heads as i64,
                    vl.head_dim as i64,
                    vl.layout_bhsd,
                    stream,
                )
                .map_err(|e| map_strassen_err("kv_gpu_fp8_quantize_v", layout.v_data_len as u64, e))?;
        }
        KvStorageDType::Bf16 => {
            if k_desc.dtype == DType::Bf16 {
                if layout.k_data_len > 0 {
                    cuda.dtod_async(dst.ptr() + layout.k_data_off as u64, k_buf.ptr(), layout.k_data_len)
                        .map_err(|e| map_strassen_err("kv_gpu_pack_bf16_k", layout.k_data_len as u64, e))?;
                }
                if layout.v_data_len > 0 {
                    cuda.dtod_async(dst.ptr() + layout.v_data_off as u64, v_buf.ptr(), layout.v_data_len)
                        .map_err(|e| map_strassen_err("kv_gpu_pack_bf16_v", layout.v_data_len as u64, e))?;
                }
            } else {
                let k_code = dtype_to_cuda_code(k_desc.dtype, "kv_gpu_cast_to_bf16(k)")?;
                let v_code = dtype_to_cuda_code(v_desc.dtype, "kv_gpu_cast_to_bf16(v)")?;
                let k_numel = k_desc.numel().unwrap_or(0) as i64;
                let v_numel = v_desc.numel().unwrap_or(0) as i64;
                cuda.ops()
                    .cast_dtype(k_buf.ptr(), dst.ptr() + layout.k_data_off as u64, k_numel, k_code, 1, stream)
                    .map_err(|e| map_strassen_err("kv_gpu_cast_to_bf16_k", layout.k_data_len as u64, e))?;
                cuda.ops()
                    .cast_dtype(v_buf.ptr(), dst.ptr() + layout.v_data_off as u64, v_numel, v_code, 1, stream)
                    .map_err(|e| map_strassen_err("kv_gpu_cast_to_bf16_v", layout.v_data_len as u64, e))?;
            }
        }
    }
    Ok(dst)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_decode_packed_on_gpu(
    cuda: &CudaEngineInner,
    src_ptr: CuDevicePtr,
    k_desc: &TensorDesc,
    v_desc: &TensorDesc,
    storage_dtype: KvStorageDType,
    granularity: KvScaleGranularity,
    seq_axis: usize,
    layout: PackedKvLayout,
) -> Result<(DeviceBuf, DeviceBuf), ExecError> {
    let stream = cuda.compute_stream();
    let (k_numel, k_byte_len) = validate_float_kv_desc(k_desc, "kv_gpu_decode(k)")?;
    let (v_numel, v_byte_len) = validate_float_kv_desc(v_desc, "kv_gpu_decode(v)")?;
    let k_alloc = if k_byte_len == 0 { 0 } else { k_byte_len.max(256) };
    let v_alloc = if v_byte_len == 0 { 0 } else { v_byte_len.max(256) };
    let k_out = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), k_alloc, stream)
        .map_err(|e| map_strassen_err("kv_gpu_decode_alloc_k", k_alloc as u64, e))?;
    let v_out = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), v_alloc, stream)
        .map_err(|e| map_strassen_err("kv_gpu_decode_alloc_v", v_alloc as u64, e))?;
    if k_byte_len == 0 && v_byte_len == 0 {
        return Ok((k_out, v_out));
    }

    match storage_dtype {
        KvStorageDType::Fp8E4m3 => {
            if !cuda.ops().has_kv_fp8() {
                return Err(ExecError::Backend {
                    context: "kv_gpu_fp8_dequantize".to_owned(),
                    detail: "loaded CUDA sidecar lacks kv_dequantize_fp8_e4m3; rebuild strassen-kernels sidecar"
                        .to_owned(),
                });
            }
            let k_code = dtype_to_cuda_code(k_desc.dtype, "kv_gpu_fp8_dequantize(k)")?;
            let v_code = dtype_to_cuda_code(v_desc.dtype, "kv_gpu_fp8_dequantize(v)")?;
            let kl = fp8_scale_layout(&k_desc.shape, granularity, seq_axis);
            let vl = fp8_scale_layout(&v_desc.shape, granularity, seq_axis);
            cuda.ops()
                .kv_dequantize_fp8_e4m3(
                    src_ptr + layout.k_data_off as u64,
                    src_ptr + layout.k_scales_off as u64,
                    k_out.ptr(),
                    k_code,
                    kl.outer_count as i64,
                    kl.seq_len as i64,
                    kl.heads as i64,
                    kl.head_dim as i64,
                    kl.layout_bhsd,
                    stream,
                )
                .map_err(|e| map_strassen_err("kv_gpu_fp8_dequantize_k", k_byte_len as u64, e))?;
            cuda.ops()
                .kv_dequantize_fp8_e4m3(
                    src_ptr + layout.v_data_off as u64,
                    src_ptr + layout.v_scales_off as u64,
                    v_out.ptr(),
                    v_code,
                    vl.outer_count as i64,
                    vl.seq_len as i64,
                    vl.heads as i64,
                    vl.head_dim as i64,
                    vl.layout_bhsd,
                    stream,
                )
                .map_err(|e| map_strassen_err("kv_gpu_fp8_dequantize_v", v_byte_len as u64, e))?;
        }
        KvStorageDType::Bf16 => {
            if k_desc.dtype == DType::Bf16 {
                if k_byte_len > 0 {
                    cuda.dtod_async(k_out.ptr(), src_ptr + layout.k_data_off as u64, k_byte_len)
                        .map_err(|e| map_strassen_err("kv_gpu_unpack_bf16_k", k_byte_len as u64, e))?;
                }
                if v_byte_len > 0 {
                    cuda.dtod_async(v_out.ptr(), src_ptr + layout.v_data_off as u64, v_byte_len)
                        .map_err(|e| map_strassen_err("kv_gpu_unpack_bf16_v", v_byte_len as u64, e))?;
                }
            } else {
                let k_code = dtype_to_cuda_code(k_desc.dtype, "kv_gpu_cast_from_bf16(k)")?;
                let v_code = dtype_to_cuda_code(v_desc.dtype, "kv_gpu_cast_from_bf16(v)")?;
                cuda.ops()
                    .cast_dtype(src_ptr + layout.k_data_off as u64, k_out.ptr(), k_numel as i64, 1, k_code, stream)
                    .map_err(|e| map_strassen_err("kv_gpu_cast_from_bf16_k", k_byte_len as u64, e))?;
                cuda.ops()
                    .cast_dtype(src_ptr + layout.v_data_off as u64, v_out.ptr(), v_numel as i64, 1, v_code, stream)
                    .map_err(|e| map_strassen_err("kv_gpu_cast_from_bf16_v", v_byte_len as u64, e))?;
            }
        }
    }
    Ok((k_out, v_out))
}

#[cfg(feature = "cuda")]
fn cuda_concat_on_gpu(
    cuda: &CudaEngineInner,
    a_ptr: CuDevicePtr,
    a_desc: &TensorDesc,
    b_ptr: CuDevicePtr,
    b_desc: &TensorDesc,
    axis: usize,
) -> Result<(TensorDesc, DeviceBuf, usize), ExecError> {
    let (out_desc, outer, a_chunk, b_chunk) = validate_concat_descs(a_desc, b_desc, axis)?;
    let out_row = a_chunk.saturating_add(b_chunk);
    let out_bytes = outer.saturating_mul(out_row);
    let alloc_len = if out_bytes == 0 { 0 } else { out_bytes.max(256) };
    let out = DeviceBuf::alloc_on_stream(
        cuda.driver_arc(),
        cuda.device(),
        alloc_len,
        cuda.compute_stream(),
    )
    .map_err(|e| map_strassen_err("kv_gpu_concat_alloc", alloc_len as u64, e))?;
    if out_bytes == 0 {
        return Ok((out_desc, out, 0));
    }
    if outer == 1 {
        if a_chunk > 0 {
            cuda.dtod_async(out.ptr(), a_ptr, a_chunk)
                .map_err(|e| map_strassen_err("kv_gpu_concat_a", a_chunk as u64, e))?;
        }
        if b_chunk > 0 {
            cuda.dtod_async(out.ptr() + a_chunk as u64, b_ptr, b_chunk)
                .map_err(|e| map_strassen_err("kv_gpu_concat_b", b_chunk as u64, e))?;
        }
    } else {
        if a_chunk > 0 {
            cuda.memcpy_2d_dtod_async(out.ptr(), out_row, 0, a_ptr, a_chunk, 0, a_chunk, outer)
                .map_err(|e| map_strassen_err("kv_gpu_concat_2d_a", (a_chunk * outer) as u64, e))?;
        }
        if b_chunk > 0 {
            cuda.memcpy_2d_dtod_async(out.ptr(), out_row, a_chunk, b_ptr, b_chunk, 0, b_chunk, outer)
                .map_err(|e| map_strassen_err("kv_gpu_concat_2d_b", (b_chunk * outer) as u64, e))?;
        }
    }
    Ok((out_desc, out, out_bytes))
}

// ============================================================================
// Per-Layer Backing & Rotating Double-Buffered Staging Ring
// ============================================================================

enum VramBacking {
    /// Native `Bf16` handles retained zero-copy in [`DeviceTensorStore`] (`DeviceDirect` eligible).
    Direct {
        k: DeviceTensorId,
        v: DeviceTensorId,
    },
    /// On-device compact packed (`Fp8E4m3` or cast `Bf16`) single `DeviceTensorId` quantized and
    /// dequantized strictly on GPU (`compute_stream`, zero CPU bounce).
    #[cfg(feature = "cuda")]
    EncodedCuda {
        packed: DeviceTensorId,
        layout: PackedKvLayout,
    },
    /// CPU-engine compact packed encoded handle in [`DeviceTensorStore`].
    EncodedCpu {
        packed: DeviceTensorId,
        layout: PackedKvLayout,
    },
}

enum PinnedHostPayload {
    #[cfg(feature = "cuda")]
    CudaPinned(PinnedHostBuf),
    BudgetedHost {
        bytes: Vec<u8>,
        _reservation: varena::PinnedHostReservation,
    },
    Empty,
}

impl PinnedHostPayload {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(feature = "cuda")]
            Self::CudaPinned(buf) => buf.as_slice(),
            Self::BudgetedHost { bytes, .. } => bytes.as_slice(),
            Self::Empty => &[],
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            #[cfg(feature = "cuda")]
            Self::CudaPinned(buf) => buf.as_mut_slice(),
            Self::BudgetedHost { bytes, .. } => bytes.as_mut_slice(),
            Self::Empty => &mut [],
        }
    }
}

struct HostBacking {
    payload: PinnedHostPayload,
    layout: PackedKvLayout,
}

enum LayerBacking {
    Vram(VramBacking),
    PinnedHost(HostBacking),
}

struct LayerEntry {
    k_desc: TensorDesc,
    v_desc: TensorDesc,
    storage_dtype: KvStorageDType,
    scale_granularity: KvScaleGranularity,
    seq_axis: usize,
    stored_bytes: u64,
    logical_bytes: u64,
    write_seq: u64,
    backing: LayerBacking,
}

impl LayerEntry {
    #[inline]
    fn tier(&self) -> KvTier {
        match &self.backing {
            LayerBacking::Vram(_) => KvTier::Vram,
            LayerBacking::PinnedHost(_) => KvTier::PinnedHost,
        }
    }

    #[inline]
    fn device_direct_eligible(&self) -> bool {
        matches!(self.backing, LayerBacking::Vram(VramBacking::Direct { .. }))
    }

    fn info(&self, layer: usize) -> KvLayerInfo {
        KvLayerInfo {
            layer,
            tier: self.tier(),
            storage_dtype: self.storage_dtype,
            k_desc: self.k_desc.clone(),
            v_desc: self.v_desc.clone(),
            stored_bytes: self.stored_bytes,
            logical_bytes: self.logical_bytes,
            write_seq: self.write_seq,
            device_direct_eligible: self.device_direct_eligible(),
        }
    }
}

enum SlotPayload {
    Empty,
    StagedCpu {
        layer: usize,
        write_seq: u64,
        k_desc: TensorDesc,
        v_desc: TensorDesc,
        /// Moved out zero-copy on `consume_staged_slot` (`None` once consumed).
        buffers: Option<(Vec<u8>, Vec<u8>)>,
        consumed_seq: Option<u64>,
    },
    /// Native `Bf16` async H2D directly into `(slot.cuda_k_buf, slot.cuda_v_buf)` which are
    /// moved zero-copy into `DeviceTensorStore` on `read_layer` (zero D2D copy!).
    #[cfg(feature = "cuda")]
    StagedCudaDirect {
        layer: usize,
        write_seq: u64,
        k_desc: TensorDesc,
        v_desc: TensorDesc,
        k_len: usize,
        v_len: usize,
        consumed_seq: Option<u64>,
    },
    /// Compact `Fp8E4m3` (or cast `Bf16`) async H2D into `slot.cuda_packed_buf`, decoded on GPU
    /// (`compute_stream`) straight into returned `(k_out, v_out)` behind `ready_event`/`free_event`.
    #[cfg(feature = "cuda")]
    StagedCudaPacked {
        layer: usize,
        write_seq: u64,
        k_desc: TensorDesc,
        v_desc: TensorDesc,
        storage_dtype: KvStorageDType,
        granularity: KvScaleGranularity,
        seq_axis: usize,
        layout: PackedKvLayout,
        consumed_seq: Option<u64>,
    },
}

struct StagingSlot {
    generation: u64,
    payload: SlotPayload,
    #[cfg(feature = "cuda")]
    cuda_packed_buf: Option<DeviceBuf>,
    #[cfg(feature = "cuda")]
    cuda_k_buf: Option<DeviceBuf>,
    #[cfg(feature = "cuda")]
    cuda_v_buf: Option<DeviceBuf>,
    #[cfg(feature = "cuda")]
    ready_event: Option<SyncEvent>,
    #[cfg(feature = "cuda")]
    free_event: Option<SyncEvent>,
    #[cfg(feature = "cuda")]
    free_event_recorded: bool,
}

impl StagingSlot {
    fn new() -> Self {
        Self {
            generation: 0,
            payload: SlotPayload::Empty,
            #[cfg(feature = "cuda")]
            cuda_packed_buf: None,
            #[cfg(feature = "cuda")]
            cuda_k_buf: None,
            #[cfg(feature = "cuda")]
            cuda_v_buf: None,
            #[cfg(feature = "cuda")]
            ready_event: None,
            #[cfg(feature = "cuda")]
            free_event: None,
            #[cfg(feature = "cuda")]
            free_event_recorded: false,
        }
    }

    fn observable_state(&self) -> StagingSlotState {
        match &self.payload {
            SlotPayload::Empty => StagingSlotState::Empty,
            SlotPayload::StagedCpu {
                layer,
                write_seq,
                consumed_seq,
                ..
            } => match consumed_seq {
                Some(_) => StagingSlotState::Consumed {
                    layer: *layer,
                    write_seq: *write_seq,
                    generation: self.generation,
                },
                None => StagingSlotState::Ready {
                    layer: *layer,
                    write_seq: *write_seq,
                    generation: self.generation,
                },
            },
            #[cfg(feature = "cuda")]
            SlotPayload::StagedCudaDirect {
                layer,
                write_seq,
                consumed_seq,
                ..
            }
            | SlotPayload::StagedCudaPacked {
                layer,
                write_seq,
                consumed_seq,
                ..
            } => match consumed_seq {
                Some(_) => StagingSlotState::Consumed {
                    layer: *layer,
                    write_seq: *write_seq,
                    generation: self.generation,
                },
                None => StagingSlotState::Prefetching {
                    layer: *layer,
                    write_seq: *write_seq,
                    generation: self.generation,
                },
            },
        }
    }

    fn matches_live(&self, layer: usize, write_seq: u64) -> bool {
        match &self.payload {
            SlotPayload::Empty => false,
            SlotPayload::StagedCpu {
                layer: l,
                write_seq: s,
                buffers,
                ..
            } => *l == layer && *s == write_seq && buffers.is_some(),
            #[cfg(feature = "cuda")]
            SlotPayload::StagedCudaDirect {
                layer: l,
                write_seq: s,
                consumed_seq,
                ..
            } => *l == layer && *s == write_seq && consumed_seq.is_none(),
            #[cfg(feature = "cuda")]
            SlotPayload::StagedCudaPacked {
                layer: l,
                write_seq: s,
                ..
            } => *l == layer && *s == write_seq && self.cuda_packed_buf.is_some(),
        }
    }

    fn cached_layer(&self) -> Option<usize> {
        match &self.payload {
            SlotPayload::Empty => None,
            SlotPayload::StagedCpu { layer, .. } => Some(*layer),
            #[cfg(feature = "cuda")]
            SlotPayload::StagedCudaDirect { layer, .. }
            | SlotPayload::StagedCudaPacked { layer, .. } => Some(*layer),
        }
    }

    /// Synchronize any in-flight CUDA `copy_stream`/`compute_stream` work and clear
    /// this slot's payload (retaining reusable staging buffers for subsequent layers).
    fn drain_and_clear(&mut self) {
        self.payload = SlotPayload::Empty;
        #[cfg(feature = "cuda")]
        {
            if let Some(ev) = &self.ready_event {
                let _ = ev.synchronize();
            }
            if self.free_event_recorded
                && let Some(ev) = &self.free_event
            {
                let _ = ev.synchronize();
            }
            self.free_event_recorded = false;
            self.cuda_k_buf = None;
            self.cuda_v_buf = None;
        }
    }

    /// Drain all in-flight async work AND free every CUDA device & pinned host staging buffer
    /// immediately (B5 + B11).
    fn release_buffers(&mut self) {
        self.drain_and_clear();
        #[cfg(feature = "cuda")]
        {
            self.cuda_packed_buf = None;
            self.cuda_k_buf = None;
            self.cuda_v_buf = None;
        }
    }
}

struct StagingSlotRing {
    slots: Vec<StagingSlot>,
    consumed_clock: u64,
    next_rr: usize,
}

impl StagingSlotRing {
    fn new(count: usize) -> Self {
        let n = count.max(2);
        Self {
            slots: (0..n).map(|_| StagingSlot::new()).collect(),
            consumed_clock: 0,
            next_rr: 0,
        }
    }

    fn find_matching(&self, layer: usize, write_seq: u64) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.matches_live(layer, write_seq))
    }

    /// Pick a rotating slot without clobbering an unconsumed prefetched layer when an `Empty` or
    /// already-`Consumed` slot exists.
    fn pick_victim_slot(&mut self) -> usize {
        let n = self.slots.len();
        for offset in 0..n {
            let idx = (self.next_rr + offset) % n;
            if matches!(self.slots[idx].payload, SlotPayload::Empty) {
                self.next_rr = (idx + 1) % n;
                return idx;
            }
        }
        let mut best_consumed: Option<(u64, usize)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            let seq = match &slot.payload {
                SlotPayload::StagedCpu {
                    consumed_seq: Some(seq),
                    ..
                } => Some(*seq),
                #[cfg(feature = "cuda")]
                SlotPayload::StagedCudaDirect {
                    consumed_seq: Some(seq),
                    ..
                }
                | SlotPayload::StagedCudaPacked {
                    consumed_seq: Some(seq),
                    ..
                } => Some(*seq),
                _ => None,
            };
            if let Some(seq) = seq
                && best_consumed.is_none_or(|(best, _)| seq < best)
            {
                best_consumed = Some((seq, idx));
            }
        }
        if let Some((_, idx)) = best_consumed {
            self.next_rr = (idx + 1) % n;
            return idx;
        }
        let idx = self.next_rr;
        self.next_rr = (idx + 1) % n;
        idx
    }

    fn invalidate_layer(&mut self, layer: usize) {
        for slot in &mut self.slots {
            if slot.cached_layer() == Some(layer) {
                slot.drain_and_clear();
            }
        }
    }

    fn release_all_buffers(&mut self) {
        for slot in &mut self.slots {
            slot.release_buffers();
        }
    }

    fn next_consumed_seq(&mut self) -> u64 {
        self.consumed_clock = self.consumed_clock.saturating_add(1);
        self.consumed_clock
    }

    fn states(&self) -> Vec<StagingSlotState> {
        self.slots.iter().map(StagingSlot::observable_state).collect()
    }
}

impl Drop for StagingSlotRing {
    fn drop(&mut self) {
        self.release_all_buffers();
    }
}

// ============================================================================
// Execution Context & `TieredKvStore`
// ============================================================================

/// Execution context borrowing the single authoritative [`DeviceTensorStore`] (and CUDA engine
/// when running on GPU) for one [`TieredKvStore`] operation.
pub struct KvExecContext<'a> {
    pub(crate) store: &'a mut DeviceTensorStore,
    #[cfg(feature = "cuda")]
    pub(crate) cuda: Option<&'a CudaEngineInner>,
    pub(crate) vram_headroom_bytes: Option<u64>,
}

impl<'a> KvExecContext<'a> {
    /// Construct a CPU-only execution context backed by `store`.
    pub fn cpu(store: &'a mut DeviceTensorStore) -> Self {
        Self {
            store,
            #[cfg(feature = "cuda")]
            cuda: None,
            vram_headroom_bytes: None,
        }
    }

    /// Construct a CPU-only execution context with an explicit simulated VRAM headroom (bytes).
    pub fn cpu_with_vram_headroom(
        store: &'a mut DeviceTensorStore,
        vram_headroom_bytes: u64,
    ) -> Self {
        Self {
            store,
            #[cfg(feature = "cuda")]
            cuda: None,
            vram_headroom_bytes: Some(vram_headroom_bytes),
        }
    }

    /// Construct an execution context directly from Strassen's runtime `DeviceTensorStore` + `Engine`.
    pub fn from_engine(
        store: &'a mut DeviceTensorStore,
        engine: &'a Engine,
        vram_headroom_bytes: Option<u64>,
    ) -> Self {
        #[cfg(not(feature = "cuda"))]
        let _ = engine;
        Self {
            store,
            #[cfg(feature = "cuda")]
            cuda: engine.cuda_inner().ok().map(|cuda| &**cuda),
            vram_headroom_bytes,
        }
    }

    fn is_on_a_card(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.cuda.is_some();
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// Query live VRAM headroom from `varena::GpuMemoryManager` (on CUDA) or caller-supplied hint.
    fn live_vram_headroom(&self) -> Option<u64> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.cuda
            && let Ok(mgr) = varena::GpuMemoryManager::open(cuda.device())
        {
            let varena_free = mgr.free_bytes() as u64;
            return Some(match self.vram_headroom_bytes {
                Some(hint) => varena_free.min(hint),
                None => varena_free,
            });
        }
        self.vram_headroom_bytes
    }

    /// True when `handle` is currently resident in device VRAM (on CUDA: `CudaDevice`, NOT
    /// `HostRamTier` or `CpuResident`; on CPU: `CpuResident`, NOT `HostRamTier`).
    fn is_vram_resident(&self, handle: &DeviceTensorId) -> bool {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            return self.store.is_cuda_device(handle);
        }
        !self.store.is_in_host_ram_tier(handle).unwrap_or(true)
    }

    fn readback_bytes(&self, handle: &DeviceTensorId) -> Result<Vec<u8>, ExecError> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.cuda
            && self.store.is_cuda_device(handle)
        {
            let (bytes, _) = self.store.readback_cuda(cuda, handle)?;
            return Ok(bytes);
        }
        let (bytes, _) = self.store.readback_cpu(handle)?;
        Ok(bytes)
    }

    fn insert_bytes(
        &mut self,
        desc: TensorDesc,
        bytes: Vec<u8>,
    ) -> Result<DeviceTensorId, ExecError> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let buf = self.upload(&bytes)?;
            return self.store.insert_cuda_device(desc, buf, bytes.len() as u64);
        }
        self.store.insert_cpu_resident(desc, bytes)
    }

    #[cfg(feature = "cuda")]
    fn upload(&self, bytes: &[u8]) -> Result<DeviceBuf, ExecError> {
        let cuda = self.cuda.expect("CUDA engine checked by caller");
        let len = bytes.len();
        let alloc_len = if len == 0 { 0 } else { len.max(256) };
        let buf = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), alloc_len, cuda.compute_stream())
            .map_err(|e| map_strassen_err("kv_insert_cuda_alloc", alloc_len as u64, e))?;
        if len > 0 {
            buf.upload_sync(bytes, cuda.compute_stream())
                .map_err(|e| map_strassen_err("kv_insert_cuda_h2d", len as u64, e))?;
        }
        Ok(buf)
    }
}

/// `memory` has only `free` bytes for a layer's `bytes`.
fn no_room(memory: Memory, location: String, bytes: u64, free: u64) -> ExecError {
    let at = if memory == Memory::Gpu { ShortAt::Step } else { ShortAt::HostRamTier };
    let short = Shortage { asked: Some(bytes), free: Some(free), ..Shortage::of(memory, at) };
    ExecError::OutOfMemory { location, requested_bytes: bytes, available_bytes: free, short }
}

/// General-purpose per-layer KV cache engine (`VRAM`, `PinnedHost`).
pub struct TieredKvStore {
    // CRITICAL (B5): `staging` is declared FIRST (before `layers`) AND explicitly drained in `Drop::drop` so every
    // in-flight CUDA `copy_stream` event completes BEFORE any `PinnedHostBuf` in `layers` is freed!
    staging: StagingSlotRing,
    cache_id: u64,
    config: KvCacheConfig,
    layers: Vec<Option<LayerEntry>>,
    layer_write_seqs: Vec<u64>,
    vram_bytes: u64,
    host_bytes: u64,
    prefetch_hits: u64,
    prefetch_misses: u64,
    host_to_device_bytes: u64,
}

impl Drop for TieredKvStore {
    fn drop(&mut self) {
        // B5: Guarantee every in-flight `copy_stream` DMA event finishes BEFORE `self.layers` (`PinnedHostBuf`s) drop!
        self.staging.release_all_buffers();
    }
}

impl TieredKvStore {
    /// Create a new KV cache store governed by `config`.
    pub fn new(mut config: KvCacheConfig) -> Result<Self, ExecError> {
        if config.num_layers == 0 {
            return Err(ExecError::InvalidTensorBinding {
                context: "TieredKvStore::new".to_owned(),
                detail: "num_layers must be >= 1".to_owned(),
            });
        }
        config.staging_slots = config.staging_slots.max(2);
        let cache_id = next_kv_cache_id();
        let num_layers = config.num_layers;
        let staging_slots = config.staging_slots;
        Ok(Self {
            staging: StagingSlotRing::new(staging_slots),
            cache_id,
            config,
            layers: (0..num_layers).map(|_| None).collect(),
            layer_write_seqs: vec![0; num_layers],
            vram_bytes: 0,
            host_bytes: 0,
            prefetch_hits: 0,
            prefetch_misses: 0,
            host_to_device_bytes: 0,
        })
    }

    #[inline]
    pub fn cache_id(&self) -> u64 {
        self.cache_id
    }

    #[inline]
    pub fn config(&self) -> &KvCacheConfig {
        &self.config
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.config.num_layers
    }

    #[inline]
    pub fn staging_slot_states(&self) -> Vec<StagingSlotState> {
        self.staging.states()
    }

    fn check_layer(&self, layer: usize, context: &str) -> Result<(), ExecError> {
        if layer >= self.layers.len() {
            return Err(ExecError::InvalidTensorBinding {
                context: context.to_owned(),
                detail: format!("layer {layer} out of bounds (num_layers={})", self.layers.len()),
            });
        }
        Ok(())
    }

    fn validate_kv_pair(
        store: &DeviceTensorStore,
        k: &DeviceTensorId,
        v: &DeviceTensorId,
        context: &str,
    ) -> Result<(TensorDesc, TensorDesc, u64), ExecError> {
        store.validate_handle(k, None, None, context)?;
        store.validate_handle(v, None, None, context)?;
        let k_desc = k.desc().clone();
        let v_desc = v.desc().clone();
        if k_desc.shape != v_desc.shape || k_desc.dtype != v_desc.dtype {
            return Err(ExecError::InvalidTensorBinding {
                context: context.to_owned(),
                detail: format!("K and V descriptors must match: K={k_desc:?}, V={v_desc:?}"),
            });
        }
        let (_, k_len) = validate_float_kv_desc(&k_desc, context)?;
        let (_, v_len) = validate_float_kv_desc(&v_desc, context)?;
        Ok((k_desc, v_desc, (k_len + v_len) as u64))
    }

    fn old_layer_tier_bytes(&self, layer: usize, tier: KvTier) -> u64 {
        self.layers[layer]
            .as_ref()
            .filter(|e| e.tier() == tier)
            .map_or(0, |e| e.stored_bytes)
    }

    /// Check Tier 0 VRAM budget and live headroom (B10):
    /// - `accounted_bytes`: logical/encoded VRAM bytes charged against `config.vram_budget_bytes`.
    /// - `additional_alloc_bytes`: NEW VRAM bytes required from `varena::GpuMemoryManager` (`0`
    ///   for zero-copy `Direct` retention of already-VRAM-resident handles!).
    fn vram_room_allows(
        &self,
        ctx: &KvExecContext<'_>,
        layer: usize,
        accounted_bytes: u64,
        additional_alloc_bytes: u64,
    ) -> (bool, u64) {
        let existing_vram = self.old_layer_tier_bytes(layer, KvTier::Vram);
        let projected_vram = self
            .vram_bytes
            .saturating_sub(existing_vram)
            .saturating_add(accounted_bytes);

        let mut avail = u64::MAX;
        if let Some(cap) = self.config.vram_budget_bytes {
            let cap_avail = cap.saturating_sub(self.vram_bytes.saturating_sub(existing_vram));
            avail = avail.min(cap_avail);
            if projected_vram > cap {
                return (false, avail);
            }
        }
        // One that has to be on the card isn't measured against what is free there now: the allocation itself makes room or fails.
        let asks_the_card = self.config.policy == KvResidencyPolicy::ForceVram && ctx.is_on_a_card();
        if additional_alloc_bytes > 0
            && !asks_the_card
            && let Some(live) = ctx.live_vram_headroom()
        {
            let effective_live = live.saturating_add(existing_vram);
            avail = avail.min(effective_live);
            if additional_alloc_bytes > effective_live {
                return (false, avail);
            }
        }
        (true, avail)
    }

    /// Check ONLY `config.host_budget_bytes` and
    /// `PinnedHostBudget::limit_bytes()`. Intentionally does NOT short-circuit on
    /// `remaining_bytes()` so `reserve_kv_host_budget` always gets a chance to run
    /// `host_ram_reclaim` (B8)!
    fn host_config_cap_allows(
        &self,
        store: &DeviceTensorStore,
        layer: usize,
        needed: u64,
    ) -> (bool, u64) {
        let existing_host = self.old_layer_tier_bytes(layer, KvTier::PinnedHost);
        let total_host_without_layer = self
            .host_bytes
            .saturating_sub(existing_host);
        let limit = store.host_ram_budget().limit_bytes() as u64;
        let mut avail = limit;
        if let Some(cap) = self.config.host_budget_bytes {
            let cap_avail = cap.saturating_sub(total_host_without_layer);
            avail = avail.min(cap_avail);
            if total_host_without_layer.saturating_add(needed) > cap {
                return (false, avail);
            }
        }
        if needed > limit {
            return (false, avail);
        }
        (true, avail)
    }

    fn release_layer_entry(&mut self, store: &mut DeviceTensorStore, entry: LayerEntry) {
        match entry.backing {
            LayerBacking::Vram(vram) => {
                self.vram_bytes = self.vram_bytes.saturating_sub(entry.stored_bytes);
                match vram {
                    VramBacking::Direct { k, v } => {
                        let _ = store.release_tensor(&k);
                        let _ = store.release_tensor(&v);
                    }
                    #[cfg(feature = "cuda")]
                    VramBacking::EncodedCuda { packed, .. } => {
                        let _ = store.release_tensor(&packed);
                    }
                    VramBacking::EncodedCpu { packed, .. } => {
                        let _ = store.release_tensor(&packed);
                    }
                }
            }
            LayerBacking::PinnedHost(_) => {
                self.host_bytes = self.host_bytes.saturating_sub(entry.stored_bytes);
            }
        }
    }

    /// Write (or overwrite) `(k, v)` into `layer`, placing the slab in Tier 0 (`Vram`) or Tier 1
    /// (`PinnedHost`) according to `config.policy` and live `varena` budgets.
    pub fn write_layer(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
        k: &DeviceTensorId,
        v: &DeviceTensorId,
    ) -> Result<KvTier, ExecError> {
        let placed = self.place_layer(ctx, layer, k, v);
        let Err(ExecError::OutOfMemory { requested_bytes, .. }) = &placed else { return placed };
        if self.config.policy != KvResidencyPolicy::Auto || !self.may_take_the_card(layer, *requested_bytes) {
            return placed;
        }
        let budget = std::mem::replace(&mut self.config.vram_budget_bytes, self.config.vram_budget_without_ram);
        self.config.policy = KvResidencyPolicy::ForceVram;
        let placed = self.place_layer(ctx, layer, k, v);
        (self.config.policy, self.config.vram_budget_bytes) = (KvResidencyPolicy::Auto, budget);
        placed
    }

    /// Whether weights make way for `bytes` of a layer that RAM has no room for.
    fn may_take_the_card(&self, layer: usize, bytes: u64) -> bool {
        let others = self.vram_bytes - self.old_layer_tier_bytes(layer, KvTier::Vram);
        self.config.vram_budget_without_ram.is_some_and(|budget| others.saturating_add(bytes) <= budget)
    }

    fn place_layer(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
        k: &DeviceTensorId,
        v: &DeviceTensorId,
    ) -> Result<KvTier, ExecError> {
        self.check_layer(layer, "kv_write_layer")?;
        let (k_desc, v_desc, logical_bytes) =
            Self::validate_kv_pair(ctx.store, k, v, "kv_write_layer")?;

        let storage_dtype = self.config.storage_dtype;
        let granularity = self.config.scale_granularity;
        let seq_axis = self.config.seq_axis;
        let next_seq = self.layer_write_seqs[layer].saturating_add(1);
        let layout = PackedKvLayout::compute(&k_desc, &v_desc, storage_dtype, granularity, seq_axis)?;

        // B10: Only handles truly resident in VRAM are eligible for zero-copy `Direct` retention
        // (and retaining them requires 0 additional VRAM allocation from `varena`).
        let handles_are_vram_resident = ctx.is_vram_resident(k) && ctx.is_vram_resident(v);
        let is_direct_vram_candidate = storage_dtype == KvStorageDType::Bf16
            && k_desc.dtype == DType::Bf16
            && handles_are_vram_resident;

        let (vram_accounted_bytes, vram_additional_alloc) = if is_direct_vram_candidate {
            (logical_bytes, 0u64)
        } else if storage_dtype == KvStorageDType::Bf16 && k_desc.dtype == DType::Bf16 {
            // Input was in HostRamTier; promoting into VRAM requires fresh device allocation.
            (logical_bytes, logical_bytes)
        } else {
            (layout.total_bytes as u64, layout.total_bytes as u64)
        };

        let (vram_ok, vram_avail) =
            self.vram_room_allows(ctx, layer, vram_accounted_bytes, vram_additional_alloc);
        let try_vram = match self.config.policy {
            KvResidencyPolicy::ForceVram => {
                if !vram_ok {
                    return Err(no_room(Memory::Gpu, format!("kv_cache_vram_tier(layer={layer})"), vram_accounted_bytes, vram_avail));
                }
                true
            }
            KvResidencyPolicy::Auto => vram_ok,
            KvResidencyPolicy::ForceHost => false,
        };

        if try_vram {
            let result = if is_direct_vram_candidate {
                self.try_build_direct_vram_entry(
                    ctx,
                    k,
                    v,
                    &k_desc,
                    &v_desc,
                    logical_bytes,
                    next_seq,
                )
            } else if storage_dtype == KvStorageDType::Bf16 && k_desc.dtype == DType::Bf16 {
                // Promote HostRamTier BF16 handles into fresh VRAM-resident Direct handles.
                let k_raw = ctx.readback_bytes(k)?;
                let v_raw = ctx.readback_bytes(v)?;
                let k_dev = ctx.insert_bytes(k_desc.clone(), k_raw)?;
                let v_dev = match ctx.insert_bytes(v_desc.clone(), v_raw) {
                    Ok(id) => id,
                    Err(err) => {
                        let _ = ctx.store.release_tensor(&k_dev);
                        return Err(err);
                    }
                };
                Ok(LayerEntry {
                    k_desc: k_desc.clone(),
                    v_desc: v_desc.clone(),
                    storage_dtype,
                    scale_granularity: granularity,
                    seq_axis,
                    stored_bytes: logical_bytes,
                    logical_bytes,
                    write_seq: next_seq,
                    backing: LayerBacking::Vram(VramBacking::Direct { k: k_dev, v: v_dev }),
                })
            } else {
                // B1: On CUDA with device-resident inputs, quantize/cast directly ON GPU!
                #[cfg(feature = "cuda")]
                let cuda_res = if let Some(cuda) = ctx.cuda
                    && handles_are_vram_resident
                {
                    let k_buf = ctx.store.cuda_device_buf(k, "kv_write_vram_encoded(k)")?;
                    let v_buf = ctx.store.cuda_device_buf(v, "kv_write_vram_encoded(v)")?;
                    let packed_buf = cuda_encode_packed_on_gpu(
                        cuda,
                        k_buf,
                        &k_desc,
                        v_buf,
                        &v_desc,
                        storage_dtype,
                        granularity,
                        seq_axis,
                        layout,
                    )?;
                    let packed_desc =
                        TensorDesc::contiguous(vec![layout.total_bytes], DType::U8);
                    let packed_id = ctx.store.insert_cuda_device(
                        packed_desc,
                        packed_buf,
                        layout.total_bytes as u64,
                    )?;
                    Some(Ok(LayerEntry {
                        k_desc: k_desc.clone(),
                        v_desc: v_desc.clone(),
                        storage_dtype,
                        scale_granularity: granularity,
                        seq_axis,
                        stored_bytes: layout.total_bytes as u64,
                        logical_bytes,
                        write_seq: next_seq,
                        backing: LayerBacking::Vram(VramBacking::EncodedCuda {
                            packed: packed_id,
                            layout,
                        }),
                    }))
                } else {
                    None
                };
                #[cfg(not(feature = "cuda"))]
                let cuda_res: Option<Result<LayerEntry, ExecError>> = None;

                if let Some(r) = cuda_res {
                    r
                } else {
                    let k_raw = ctx.readback_bytes(k)?;
                    let v_raw = ctx.readback_bytes(v)?;
                    let (_, packed_bytes) = encode_kv_pair_packed(
                        &k_raw,
                        &k_desc,
                        &v_raw,
                        &v_desc,
                        storage_dtype,
                        granularity,
                        seq_axis,
                    )?;
                    let packed_desc =
                        TensorDesc::contiguous(vec![layout.total_bytes], DType::U8);
                    let packed_id = ctx.insert_bytes(packed_desc, packed_bytes)?;
                    #[cfg(feature = "cuda")]
                    let backing = if ctx.cuda.is_some() {
                        VramBacking::EncodedCuda {
                            packed: packed_id,
                            layout,
                        }
                    } else {
                        VramBacking::EncodedCpu {
                            packed: packed_id,
                            layout,
                        }
                    };
                    #[cfg(not(feature = "cuda"))]
                    let backing = VramBacking::EncodedCpu {
                        packed: packed_id,
                        layout,
                    };
                    Ok(LayerEntry {
                        k_desc: k_desc.clone(),
                        v_desc: v_desc.clone(),
                        storage_dtype,
                        scale_granularity: granularity,
                        seq_axis,
                        stored_bytes: layout.total_bytes as u64,
                        logical_bytes,
                        write_seq: next_seq,
                        backing: LayerBacking::Vram(backing),
                    })
                }
            };
            match result {
                Ok(entry) => {
                    self.commit_layer_entry(ctx.store, layer, next_seq, entry);
                    return Ok(KvTier::Vram);
                }
                Err(err)
                    if matches!(err, ExecError::OutOfMemory { .. })
                        && self.config.policy == KvResidencyPolicy::Auto =>
                {
                    // Live VRAM allocator refused despite estimate; fall through cleanly to Tier 1!
                }
                Err(err) => return Err(err),
            }
        }

        // Tier 1 (`PinnedHost`).
        // On CUDA with device-resident inputs, Tier 1 quantizes on GPU and DMAs compact payload
        // directly into `PinnedHostBuf` with ZERO CPU `Vec<u8>` or CPU FP8 quant (B1 + B2)!
        // If GPU scratch allocation OOMs under tight VRAM (e.g. 20+ GiB model weights or 6 GiB
        // cap), fall through cleanly to the zero-extra-VRAM host readback + encode path below.
        #[cfg(feature = "cuda")]
        if ctx.cuda.is_some() && handles_are_vram_resident {
            let mut gpu_encode_oom = false;
            if self.should_try_host_tier(ctx.store, layer, layout.total_bytes as u64)? {
                let mut host_res = self.try_write_host_cuda_from_handles_atomic(
                    ctx,
                    layer,
                    k,
                    v,
                    &k_desc,
                    &v_desc,
                    layout,
                    logical_bytes,
                    next_seq,
                );
                if matches!(host_res, Err(ExecError::OutOfMemory { .. })) {
                    self.staging.release_all_buffers();
                    host_res = self.try_write_host_cuda_from_handles_atomic(
                        ctx,
                        layer,
                        k,
                        v,
                        &k_desc,
                        &v_desc,
                        layout,
                        logical_bytes,
                        next_seq,
                    );
                }
                match host_res {
                    Ok(Some(entry)) => {
                        self.commit_layer_entry(ctx.store, layer, next_seq, entry);
                        return Ok(KvTier::PinnedHost);
                    }
                    Ok(None) => {}
                    Err(ExecError::OutOfMemory { .. }) => {
                        gpu_encode_oom = true;
                    }
                    Err(err) => return Err(err),
                }
            }

            if !gpu_encode_oom {
                return Err(ExecError::out_of_ram(ShortAt::HostRamTier, format!("kv_cache_pinned_host_tier(layer={layer})"), layout.total_bytes, ctx.store.host_ram_budget()));
            }
        }

        // Host/CPU path (or CUDA inputs already in HostRamTier): encode once into packed bytes.
        let k_raw = ctx.readback_bytes(k)?;
        let v_raw = ctx.readback_bytes(v)?;
        let (_, packed_bytes) = encode_kv_pair_packed(
            &k_raw,
            &k_desc,
            &v_raw,
            &v_desc,
            storage_dtype,
            granularity,
            seq_axis,
        )?;
        self.write_packed_to_host(
            ctx,
            layer,
            next_seq,
            &k_desc,
            &v_desc,
            layout,
            &packed_bytes,
            logical_bytes,
        )
    }

    /// Append `(k_new, v_new)` along `seq_axis` onto `layer` (or initialize `layer` if empty).
    ///
    /// **B4 invariant:** Never pushes a full merged tensor into CUDA VRAM when the target tier is
    /// Tier 1 (`PinnedHost`). When staying in Tier 0 (`Vram`) on CUDA,
    /// concatenates and quantizes strictly on GPU with zero D2H/H2D round-trips!
    pub fn append_layer(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
        k_new: &DeviceTensorId,
        v_new: &DeviceTensorId,
        seq_axis: usize,
    ) -> Result<KvTier, ExecError> {
        self.check_layer(layer, "kv_append_layer")?;
        if self.layers[layer].is_none() {
            return self.write_layer(ctx, layer, k_new, v_new);
        }
        let (k_new_desc, v_new_desc, _) =
            Self::validate_kv_pair(ctx.store, k_new, v_new, "kv_append_layer")?;

        let (k_prev_desc, v_prev_desc, prev_is_vram) = {
            let entry = self.layers[layer].as_ref().expect("checked above");
            (
                entry.k_desc.clone(),
                entry.v_desc.clone(),
                matches!(entry.backing, LayerBacking::Vram(_)),
            )
        };
        let (k_merged_desc, _, _, _) = validate_concat_descs(&k_prev_desc, &k_new_desc, seq_axis)?;
        let (v_merged_desc, _, _, _) = validate_concat_descs(&v_prev_desc, &v_new_desc, seq_axis)?;

        let storage_dtype = self.config.storage_dtype;
        let granularity = self.config.scale_granularity;
        let cfg_seq_axis = self.config.seq_axis;
        let merged_layout = PackedKvLayout::compute(
            &k_merged_desc,
            &v_merged_desc,
            storage_dtype,
            granularity,
            cfg_seq_axis,
        )?;
        let merged_logical_bytes =
            k_merged_desc.byte_len().unwrap_or(0) + v_merged_desc.byte_len().unwrap_or(0);
        let merged_vram_bytes =
            if storage_dtype == KvStorageDType::Bf16 && k_merged_desc.dtype == DType::Bf16 {
                merged_logical_bytes
            } else {
                merged_layout.total_bytes as u64
            };
        let next_seq = self.layer_write_seqs[layer].saturating_add(1);

        let (vram_ok, vram_avail) =
            self.vram_room_allows(ctx, layer, merged_vram_bytes, merged_vram_bytes);
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut try_vram = match self.config.policy {
            KvResidencyPolicy::ForceVram => {
                if !vram_ok {
                    return Err(no_room(Memory::Gpu, format!("kv_cache_vram_tier_append(layer={layer})"), merged_vram_bytes, vram_avail));
                }
                true
            }
            KvResidencyPolicy::Auto => vram_ok,
            KvResidencyPolicy::ForceHost => false,
        };

        // Fast GPU-native append when old layer AND new delta are both on CUDA and merged fits in VRAM!
        #[cfg(feature = "cuda")]
        if try_vram
            && prev_is_vram
            && let Some(cuda) = ctx.cuda
            && ctx.store.is_cuda_device(k_new)
            && ctx.store.is_cuda_device(v_new)
        {
            let gpu_append_res: Result<LayerEntry, ExecError> = (|| {
                let (k_prev_id, v_prev_id) = self.read_layer(ctx, layer)?;
                let res = (|| {
                    let k_prev_buf = ctx.store.cuda_device_buf(&k_prev_id, "kv_append_gpu(k_prev)")?;
                    let v_prev_buf = ctx.store.cuda_device_buf(&v_prev_id, "kv_append_gpu(v_prev)")?;
                    let k_new_buf = ctx.store.cuda_device_buf(k_new, "kv_append_gpu(k_new)")?;
                    let v_new_buf = ctx.store.cuda_device_buf(v_new, "kv_append_gpu(v_new)")?;
                    let (km_desc, km_buf, km_len) = cuda_concat_on_gpu(
                        cuda,
                        k_prev_buf.ptr(),
                        &k_prev_desc,
                        k_new_buf.ptr(),
                        &k_new_desc,
                        seq_axis,
                    )?;
                    let (vm_desc, vm_buf, vm_len) = cuda_concat_on_gpu(
                        cuda,
                        v_prev_buf.ptr(),
                        &v_prev_desc,
                        v_new_buf.ptr(),
                        &v_new_desc,
                        seq_axis,
                    )?;
                    if storage_dtype == KvStorageDType::Bf16 && km_desc.dtype == DType::Bf16 {
                        let km_id = ctx.store.insert_cuda_device(km_desc.clone(), km_buf, km_len as u64)?;
                        let vm_id = match ctx.store.insert_cuda_device(vm_desc.clone(), vm_buf, vm_len as u64) {
                            Ok(id) => id,
                            Err(err) => {
                                let _ = ctx.store.release_tensor(&km_id);
                                return Err(err);
                            }
                        };
                        Ok(LayerEntry {
                            k_desc: km_desc,
                            v_desc: vm_desc,
                            storage_dtype,
                            scale_granularity: granularity,
                            seq_axis: cfg_seq_axis,
                            stored_bytes: merged_logical_bytes,
                            logical_bytes: merged_logical_bytes,
                            write_seq: next_seq,
                            backing: LayerBacking::Vram(VramBacking::Direct { k: km_id, v: vm_id }),
                        })
                    } else {
                        let packed_buf = cuda_encode_packed_on_gpu(
                            cuda,
                            &km_buf,
                            &km_desc,
                            &vm_buf,
                            &vm_desc,
                            storage_dtype,
                            granularity,
                            cfg_seq_axis,
                            merged_layout,
                        )?;
                        let packed_desc =
                            TensorDesc::contiguous(vec![merged_layout.total_bytes], DType::U8);
                        let packed_id = ctx.store.insert_cuda_device(
                            packed_desc,
                            packed_buf,
                            merged_layout.total_bytes as u64,
                        )?;
                        Ok(LayerEntry {
                            k_desc: km_desc,
                            v_desc: vm_desc,
                            storage_dtype,
                            scale_granularity: granularity,
                            seq_axis: cfg_seq_axis,
                            stored_bytes: merged_layout.total_bytes as u64,
                            logical_bytes: merged_logical_bytes,
                            write_seq: next_seq,
                            backing: LayerBacking::Vram(VramBacking::EncodedCuda {
                                packed: packed_id,
                                layout: merged_layout,
                            }),
                        })
                    }
                })();
                let _ = ctx.store.release_tensor(&k_prev_id);
                let _ = ctx.store.release_tensor(&v_prev_id);
                res
            })();

            match gpu_append_res {
                Ok(entry) => {
                    self.commit_layer_entry(ctx.store, layer, next_seq, entry);
                    return Ok(KvTier::Vram);
                }
                Err(err)
                    if matches!(err, ExecError::OutOfMemory { .. })
                        && self.config.policy == KvResidencyPolicy::Auto =>
                {
                    // Live VRAM allocator refused; skip redundant VRAM retry on host-merge fallback
                    // and go to RAM!
                    try_vram = false;
                }
                Err(err) => return Err(err),
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = prev_is_vram;

        // Host-side merge (B4: NEVER pushes full merged K/V into VRAM when target is Tier 1/2!).
        let (k_prev_bytes, v_prev_bytes, _, _) = self.materialize_layer_bytes(ctx, layer)?;
        let k_new_bytes = ctx.readback_bytes(k_new)?;
        let v_new_bytes = ctx.readback_bytes(v_new)?;
        let (k_merged_desc, k_merged_bytes) = concat_contiguous_bytes(
            &k_prev_bytes,
            &k_prev_desc,
            &k_new_bytes,
            &k_new_desc,
            seq_axis,
        )?;
        let (v_merged_desc, v_merged_bytes) = concat_contiguous_bytes(
            &v_prev_bytes,
            &v_prev_desc,
            &v_new_bytes,
            &v_new_desc,
            seq_axis,
        )?;

        if try_vram {
            let vram_entry_res: Result<LayerEntry, ExecError> =
                if storage_dtype == KvStorageDType::Bf16 && k_merged_desc.dtype == DType::Bf16 {
                    let k_id = ctx.insert_bytes(k_merged_desc.clone(), k_merged_bytes.clone())?;
                    let v_id = match ctx.insert_bytes(v_merged_desc.clone(), v_merged_bytes.clone())
                    {
                        Ok(id) => id,
                        Err(err) => {
                            let _ = ctx.store.release_tensor(&k_id);
                            return Err(err);
                        }
                    };
                    Ok(LayerEntry {
                        k_desc: k_merged_desc.clone(),
                        v_desc: v_merged_desc.clone(),
                        storage_dtype,
                        scale_granularity: granularity,
                        seq_axis: cfg_seq_axis,
                        stored_bytes: merged_logical_bytes,
                        logical_bytes: merged_logical_bytes,
                        write_seq: next_seq,
                        backing: LayerBacking::Vram(VramBacking::Direct { k: k_id, v: v_id }),
                    })
                } else {
                    let (_, packed_bytes) = encode_kv_pair_packed(
                        &k_merged_bytes,
                        &k_merged_desc,
                        &v_merged_bytes,
                        &v_merged_desc,
                        storage_dtype,
                        granularity,
                        cfg_seq_axis,
                    )?;
                    let packed_desc =
                        TensorDesc::contiguous(vec![merged_layout.total_bytes], DType::U8);
                    let packed_id = ctx.insert_bytes(packed_desc, packed_bytes)?;
                    #[cfg(feature = "cuda")]
                    let backing = if ctx.cuda.is_some() {
                        VramBacking::EncodedCuda {
                            packed: packed_id,
                            layout: merged_layout,
                        }
                    } else {
                        VramBacking::EncodedCpu {
                            packed: packed_id,
                            layout: merged_layout,
                        }
                    };
                    #[cfg(not(feature = "cuda"))]
                    let backing = VramBacking::EncodedCpu {
                        packed: packed_id,
                        layout: merged_layout,
                    };
                    Ok(LayerEntry {
                        k_desc: k_merged_desc.clone(),
                        v_desc: v_merged_desc.clone(),
                        storage_dtype,
                        scale_granularity: granularity,
                        seq_axis: cfg_seq_axis,
                        stored_bytes: merged_layout.total_bytes as u64,
                        logical_bytes: merged_logical_bytes,
                        write_seq: next_seq,
                        backing: LayerBacking::Vram(backing),
                    })
                };
            match vram_entry_res {
                Ok(entry) => {
                    self.commit_layer_entry(ctx.store, layer, next_seq, entry);
                    return Ok(KvTier::Vram);
                }
                Err(err)
                    if matches!(err, ExecError::OutOfMemory { .. })
                        && self.config.policy == KvResidencyPolicy::Auto => {}
                Err(err) => return Err(err),
            }
        }

        // Write directly into Tier 1 (`PinnedHost`) with ZERO merged VRAM alloc!
        let (_, packed_bytes) = encode_kv_pair_packed(
            &k_merged_bytes,
            &k_merged_desc,
            &v_merged_bytes,
            &v_merged_desc,
            storage_dtype,
            granularity,
            cfg_seq_axis,
        )?;
        self.write_packed_to_host(
            ctx,
            layer,
            next_seq,
            &k_merged_desc,
            &v_merged_desc,
            merged_layout,
            &packed_bytes,
            merged_logical_bytes,
        )
    }

    /// Asynchronously prefetch `layer` into the next rotating VRAM staging slot (`>= 2` slots).
    ///
    /// - Tier 0 (`Vram`): instant no-op.
    /// - Tier 1 (`PinnedHost`): launches async `copy_stream` H2D of the compact (`Fp8E4m3` or
    ///   `Bf16`) slab directly from `PinnedHostBuf` into a rotating staging `DeviceBuf` (zero CPU
    ///   decode, zero host stall).
    pub fn prefetch_layer(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
    ) -> Result<(), ExecError> {
        self.check_layer(layer, "kv_prefetch_layer")?;
        let Some(entry) = self.layers[layer].as_ref() else {
            return Err(ExecError::ValueLost {
                tensor_id: layer as u64,
                handle_generation: 0,
                live_generation: self.layer_write_seqs[layer],
                reason: format!("kv_prefetch_layer: layer {layer} has not been written"),
            });
        };
        if matches!(entry.backing, LayerBacking::Vram(_)) {
            return Ok(());
        }
        let write_seq = entry.write_seq;
        if self.staging.find_matching(layer, write_seq).is_some() {
            return Ok(());
        }

        let slot_idx = self.staging.pick_victim_slot();
        match self.stage_layer_into_slot(ctx, layer, slot_idx) {
            Ok(()) => Ok(()),
            Err(ExecError::OutOfMemory { .. }) => {
                // Best-effort prefetch: under tight VRAM (e.g. 6 GiB cap or while the current
                // block's decoded `(K, V)` are still live), skip speculative overlap instead of
                // aborting the run; `read_layer` will stage on demand once VRAM frees up.
                self.staging.slots[slot_idx].release_buffers();
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    /// Read `(K, V)` handles for `layer` in [`DeviceTensorStore`].
    ///
    /// - Tier 0 (`Vram` native `Bf16`): zero-copy handle retention (`DeviceDirect` compatible).
    /// - Tier 0 (`Vram` `Fp8E4m3` / cast): on-GPU dequantize/cast (`compute_stream`, zero PCIe).
    /// - Tier 1 (`PinnedHost`): consumes any matching prefetched staging slot
    ///   (fencing `compute_stream` behind `copy_stream` on CUDA with zero host stall and zero
    ///   redundant D2D copy) or stages on demand on a prefetch miss.
    ///
    /// Where the card has no room, the CPU decodes them into RAM, except with `ForceVram`: that its values are exactly the
    /// card's isn't shown (the test allows 1%). The same request could then give a third result, beside those with and
    /// without the cache. As a lack of memory it leads the model to the one without.
    pub fn read_layer(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), ExecError> {
        match self.read_on_card(ctx, layer) {
            Err(ExecError::OutOfMemory { .. }) if self.config.policy != KvResidencyPolicy::ForceVram => {
                self.read_into_host_ram(ctx, layer)
            }
            read => read,
        }
    }

    /// [`Self::read_layer`] that fails where the card has no room.
    pub(crate) fn read_on_card(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), ExecError> {
        self.check_layer(layer, "kv_read_layer")?;
        let Some(entry) = self.layers[layer].as_ref() else {
            return Err(ExecError::ValueLost {
                tensor_id: layer as u64,
                handle_generation: 0,
                live_generation: self.layer_write_seqs[layer],
                reason: format!("kv_read_layer: layer {layer} has not been written"),
            });
        };

        // Fast path: Tier 0 (`Vram`).
        if let LayerBacking::Vram(vram) = &entry.backing {
            match vram {
                VramBacking::Direct { k, v } => {
                    let k_id = k.clone();
                    let v_id = v.clone();
                    ctx.store.retain_tensor(&k_id)?;
                    if let Err(err) = ctx.store.retain_tensor(&v_id) {
                        let _ = ctx.store.release_tensor(&k_id);
                        return Err(err);
                    }
                    return Ok((k_id, v_id));
                }
                #[cfg(feature = "cuda")]
                VramBacking::EncodedCuda { packed, layout } => {
                    if self.config.policy == KvResidencyPolicy::ForceVram && !ctx.store.is_cuda_device(packed) {
                        let left = format!("kv_read_layer: layer {layer} has left the card");
                        return Err(no_room(Memory::Gpu, left, layout.total_bytes as u64, 0));
                    }
                    let mut read = Self::expand_on_card(ctx, entry, packed, *layout);
                    if matches!(read, Err(ExecError::OutOfMemory { .. })) {
                        self.staging.release_all_buffers();
                        read = Self::expand_on_card(ctx, entry, packed, *layout);
                    }
                    return read;
                }
                VramBacking::EncodedCpu { packed, layout } => {
                    let packed_bytes = ctx.readback_bytes(packed)?;
                    let (k_bytes, v_bytes) = layout.decode_pair(
                        &packed_bytes,
                        entry.storage_dtype,
                        entry.scale_granularity,
                        entry.seq_axis,
                        &entry.k_desc,
                        &entry.v_desc,
                    )?;
                    let k_id = ctx.insert_bytes(entry.k_desc.clone(), k_bytes)?;
                    let v_id = match ctx.insert_bytes(entry.v_desc.clone(), v_bytes) {
                        Ok(id) => id,
                        Err(err) => {
                            let _ = ctx.store.release_tensor(&k_id);
                            return Err(err);
                        }
                    };
                    return Ok((k_id, v_id));
                }
            }
        }

        // Tier 1 (`PinnedHost`): check double-buffered rotating staging ring.
        let write_seq = entry.write_seq;
        let first_attempt = if let Some(hit_idx) = self.staging.find_matching(layer, write_seq) {
            self.prefetch_hits = self.prefetch_hits.saturating_add(1);
            self.consume_staged_slot(ctx, hit_idx)
        } else {
            self.prefetch_misses = self.prefetch_misses.saturating_add(1);
            let victim = self.staging.pick_victim_slot();
            self.stage_layer_into_slot(ctx, layer, victim)
                .and_then(|()| self.consume_staged_slot(ctx, victim))
        };
        match first_attempt {
            Ok(pair) => Ok(pair),
            Err(ExecError::OutOfMemory { .. }) => {
                // Reclaim all other rotating staging buffers and retry single-slot on-demand
                // staging once.
                self.staging.release_all_buffers();
                let victim = self.staging.pick_victim_slot();
                let read = self
                    .stage_layer_into_slot(ctx, layer, victim)
                    .and_then(|()| self.consume_staged_slot(ctx, victim));
                if matches!(read, Err(ExecError::OutOfMemory { .. })) {
                    self.staging.release_all_buffers();
                }
                read
            }
            Err(err) => Err(err),
        }
    }

    /// `(K, V)` of a compact layer, from the card or, if a step without room has moved the layer away, from RAM. It
    /// stays where it is.
    #[cfg(feature = "cuda")]
    fn expand_on_card(
        ctx: &mut KvExecContext<'_>,
        entry: &LayerEntry,
        packed: &DeviceTensorId,
        layout: PackedKvLayout,
    ) -> Result<(DeviceTensorId, DeviceTensorId), ExecError> {
        let cuda = ctx.cuda.ok_or_else(|| ExecError::Backend {
            context: "kv_read_vram_encoded_cuda".to_owned(),
            detail: "EncodedCuda layer read without active CUDA engine".to_owned(),
        })?;
        let copy = if ctx.store.is_cuda_device(packed) { None } else { Some(ctx.upload(&ctx.readback_bytes(packed)?)?) };
        let packed = match &copy {
            Some(copy) => copy,
            None => ctx.store.cuda_device_buf(packed, "kv_read_vram_encoded_cuda")?,
        };
        let (k_buf, v_buf) = cuda_decode_packed_on_gpu(
            cuda,
            packed.ptr(),
            &entry.k_desc,
            &entry.v_desc,
            entry.storage_dtype,
            entry.scale_granularity,
            entry.seq_axis,
            layout,
        )?;
        let k_len = entry.k_desc.byte_len().unwrap_or(0);
        let v_len = entry.v_desc.byte_len().unwrap_or(0);
        let k_id = ctx.store.insert_cuda_device(entry.k_desc.clone(), k_buf, k_len)?;
        match ctx.store.insert_cuda_device(entry.v_desc.clone(), v_buf, v_len) {
            Ok(v_id) => Ok((k_id, v_id)),
            Err(err) => {
                let _ = ctx.store.release_tensor(&k_id);
                Err(err)
            }
        }
    }

    /// `(K, V)` in RAM, for a card without room for them: the graph executor streams them from there.
    fn read_into_host_ram(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), ExecError> {
        let (k_bytes, v_bytes, k_desc, v_desc) = self.materialize_layer_bytes(ctx, layer)?;
        let k_id = ctx.store.insert_host_ram_tier(k_desc, k_bytes)?;
        match ctx.store.insert_host_ram_tier(v_desc, v_bytes) {
            Ok(v_id) => Ok((k_id, v_id)),
            Err(err) => {
                let _ = ctx.store.release_tensor(&k_id);
                Err(err)
            }
        }
    }

    /// Return zero-copy `DeviceDirect`-eligible handles `(K, V)` for `layer` if `layer` is
    /// currently Tier 0 (`Vram`) native `Bf16` resident; `Ok(None)` otherwise.
    pub fn layer_device_direct_handles(
        &self,
        layer: usize,
    ) -> Result<Option<(DeviceTensorId, DeviceTensorId)>, ExecError> {
        self.check_layer(layer, "kv_layer_device_direct_handles")?;
        let Some(entry) = self.layers[layer].as_ref() else {
            return Ok(None);
        };
        match &entry.backing {
            LayerBacking::Vram(VramBacking::Direct { k, v }) => Ok(Some((k.clone(), v.clone()))),
            _ => Ok(None),
        }
    }

    /// Clear a single layer, freeing its VRAM or pinned host RAM immediately.
    pub fn clear_layer(
        &mut self,
        store: &mut DeviceTensorStore,
        layer: usize,
    ) -> Result<(), ExecError> {
        self.check_layer(layer, "kv_clear_layer")?;
        self.staging.invalidate_layer(layer);
        if let Some(old) = self.layers[layer].take() {
            self.release_layer_entry(store, old);
        }
        Ok(())
    }

    /// Asked before a layer is read. If other programs have to have RAM back, the last layers there go, and all behind them, and
    /// the step learns of it as of a lack of room: it begins again, and from then on the model computes them anew.
    pub(crate) fn give_back(&mut self, store: &mut DeviceTensorStore) -> Result<(), ExecError> {
        let (needed, before) = (store.host_ram_budget().owed_bytes().1 as u64, self.host_bytes);
        let in_ram = |entry: &Option<LayerEntry>| entry.as_ref().is_some_and(|entry| entry.tier() == KvTier::PinnedHost);
        while before - self.host_bytes < needed
            && let Some(last) = self.layers.iter().rposition(in_ram)
        {
            (last..self.layers.len()).try_for_each(|layer| self.clear_layer(store, layer))?;
        }
        let given = before - self.host_bytes;
        if given == 0 {
            return Ok(());
        }
        store.host_ram_budget().gave_back(given as usize);
        varena::runs_slow_down();
        Err(no_room(Memory::Ram, "keys and values, as other programs need the RAM".into(), needed, 0))
    }

    /// Clear every layer AND free all CUDA staging buffers (B11), reclaiming all VRAM and host RAM
    /// immediately.
    pub fn clear(&mut self, store: &mut DeviceTensorStore) {
        self.staging.release_all_buffers();
        for slot in 0..self.layers.len() {
            if let Some(old) = self.layers[slot].take() {
                self.release_layer_entry(store, old);
            }
        }
    }

    /// Query metadata for `layer`, or `None` if unpopulated.
    pub fn layer_info(&self, layer: usize) -> Result<Option<KvLayerInfo>, ExecError> {
        self.check_layer(layer, "kv_layer_info")?;
        Ok(self.layers[layer].as_ref().map(|e| e.info(layer)))
    }

    /// Current residency tier of `layer`, or `None` if unpopulated.
    pub fn layer_tier(&self, layer: usize) -> Result<Option<KvTier>, ExecError> {
        self.check_layer(layer, "kv_layer_tier")?;
        Ok(self.layers[layer].as_ref().map(LayerEntry::tier))
    }

    /// Aggregate tier occupancy and prefetch telemetry.
    pub fn stats(&self) -> KvCacheStats {
        let mut s = KvCacheStats {
            num_layers: self.layers.len(),
            vram_bytes: self.vram_bytes,
            host_bytes: self.host_bytes,
            prefetch_hits: self.prefetch_hits,
            prefetch_misses: self.prefetch_misses,
            host_to_device_bytes: self.host_to_device_bytes,
            staging_slot_count: self.staging.slots.len(),
            ..KvCacheStats::default()
        };
        for entry in self.layers.iter().flatten() {
            s.populated_layers += 1;
            match entry.tier() {
                KvTier::Vram => s.vram_layers += 1,
                KvTier::PinnedHost => s.host_layers += 1,
            }
        }
        s
    }

    // ------------------------------------------------------------------------
    // Internal Tier Helpers
    // ------------------------------------------------------------------------

    fn should_try_host_tier(
        &self,
        store: &DeviceTensorStore,
        layer: usize,
        needed: u64,
    ) -> Result<bool, ExecError> {
        match self.config.policy {
            KvResidencyPolicy::ForceHost => {
                let (ok, avail) = self.host_config_cap_allows(store, layer, needed);
                if !ok {
                    return Err(no_room(Memory::Ram, format!("kv_cache_pinned_host_tier(layer={layer})"), needed, avail));
                }
                Ok(true)
            }
            KvResidencyPolicy::Auto => Ok(self.host_config_cap_allows(store, layer, needed).0),
            KvResidencyPolicy::ForceVram => unreachable!("handled before host tier"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_build_direct_vram_entry(
        &self,
        ctx: &mut KvExecContext<'_>,
        k: &DeviceTensorId,
        v: &DeviceTensorId,
        k_desc: &TensorDesc,
        v_desc: &TensorDesc,
        logical_bytes: u64,
        write_seq: u64,
    ) -> Result<LayerEntry, ExecError> {
        ctx.store.retain_tensor(k)?;
        if let Err(err) = ctx.store.retain_tensor(v) {
            let _ = ctx.store.release_tensor(k);
            return Err(err);
        }
        Ok(LayerEntry {
            k_desc: k_desc.clone(),
            v_desc: v_desc.clone(),
            storage_dtype: self.config.storage_dtype,
            scale_granularity: self.config.scale_granularity,
            seq_axis: self.config.seq_axis,
            stored_bytes: logical_bytes,
            logical_bytes,
            write_seq,
            backing: LayerBacking::Vram(VramBacking::Direct {
                k: k.clone(),
                v: v.clone(),
            }),
        })
    }

    /// Allocate a Tier 1 `PinnedHostPayload` from packed bytes (on CUDA: ALWAYS real
    /// `PinnedHostBuf` via `reserve_kv_host_budget` + `try_alloc_with_reservation`, NEVER pageable
    /// `Vec<u8>`; on CPU: budgeted `Vec<u8>` charged to `PinnedHostBudget`).
    fn try_alloc_host_payload_from_packed(
        &self,
        ctx: &KvExecContext<'_>,
        packed: &[u8],
    ) -> Result<Option<PinnedHostPayload>, ExecError> {
        let len = packed.len();
        if len == 0 {
            return Ok(Some(PinnedHostPayload::Empty));
        }
        // N1: `_host_pin` guards ONLY in-flight `pending_pin_total()` during page allocation/touch
        // (`crates/varena/src/ledger/host.rs`) and MUST drop here once pages are committed so
        // `RS-10` never double-charges `pending_pin_total() + now.held` for Tier 1 residency.
        let Some((reservation, _host_pin)) = ctx.store.reserve_kv_host_budget(len) else {
            return Ok(None);
        };
        #[cfg(feature = "cuda")]
        if let Some(cuda) = ctx.cuda {
            let Some(mut pinned) =
                PinnedHostBuf::try_alloc_with_reservation(cuda.driver_arc(), len, reservation)
                    .map_err(|e| map_strassen_err("kv_host_pinned_alloc", len as u64, e))?
            else {
                return Ok(None);
            };
            pinned.as_mut_slice().copy_from_slice(packed);
            return Ok(Some(PinnedHostPayload::CudaPinned(pinned)));
        }
        Ok(Some(PinnedHostPayload::BudgetedHost {
            bytes: packed.to_vec(),
            _reservation: reservation,
        }))
    }

    /// B1 + B2: On CUDA, allocate real `PinnedHostBuf` (via `reserve_kv_host_budget` invoking
    /// `host_ram_reclaim`), quantize/cast on GPU if needed, and DMA compact bytes straight D2H
    /// into `PinnedHostBuf` with ZERO CPU `Vec<u8>` or CPU FP8 quant.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn try_build_host_entry_cuda_from_handles(
        &self,
        ctx: &KvExecContext<'_>,
        k: &DeviceTensorId,
        v: &DeviceTensorId,
        k_desc: &TensorDesc,
        v_desc: &TensorDesc,
        layout: PackedKvLayout,
        logical_bytes: u64,
        write_seq: u64,
    ) -> Result<Option<LayerEntry>, ExecError> {
        let cuda = ctx.cuda.expect("CUDA engine checked by caller");
        let payload = if layout.total_bytes == 0 {
            PinnedHostPayload::Empty
        } else {
            // N1: `_host_pin` guards ONLY `cuMemHostAlloc` + zero-touch in `RS-10` and drops
            // immediately once pages are committed into `now.held`!
            let Some((reservation, _host_pin)) =
                ctx.store.reserve_kv_host_budget(layout.total_bytes)
            else {
                return Ok(None);
            };
            let Some(mut pinned) = PinnedHostBuf::try_alloc_with_reservation(
                cuda.driver_arc(),
                layout.total_bytes,
                reservation,
            )
            .map_err(|e| map_strassen_err("kv_host_pinned_alloc", layout.total_bytes as u64, e))?
            else {
                return Ok(None);
            };
            drop(_host_pin);

            let k_buf = ctx.store.cuda_device_buf(k, "kv_write_host_cuda(k)")?;
            let v_buf = ctx.store.cuda_device_buf(v, "kv_write_host_cuda(v)")?;
            let stream = cuda.compute_stream();
            if self.config.storage_dtype == KvStorageDType::Bf16 && k_desc.dtype == DType::Bf16 {
                // Native BF16: DMA directly from `(k_buf, v_buf)` into `PinnedHostBuf` (0 temp VRAM).
                if layout.k_data_len > 0 {
                    k_buf
                        .download_at_to_pinned_offset_async(
                            0,
                            &mut pinned,
                            layout.k_data_off,
                            layout.k_data_len,
                            stream,
                        )
                        .map_err(|e| map_strassen_err("kv_host_d2h_bf16_k", layout.k_data_len as u64, e))?;
                }
                if layout.v_data_len > 0 {
                    v_buf
                        .download_at_to_pinned_offset_async(
                            0,
                            &mut pinned,
                            layout.v_data_off,
                            layout.v_data_len,
                            stream,
                        )
                        .map_err(|e| map_strassen_err("kv_host_d2h_bf16_v", layout.v_data_len as u64, e))?;
                }
                cuda.sync_compute_stream()
                    .map_err(|e| map_strassen_err("kv_host_d2h_bf16_sync", 0, e))?;
            } else {
                // FP8 E4M3FN or cast BF16: quantize/cast ON GPU first, then ONE half-size D2H DMA!
                let tmp_packed = cuda_encode_packed_on_gpu(
                    cuda,
                    k_buf,
                    k_desc,
                    v_buf,
                    v_desc,
                    self.config.storage_dtype,
                    self.config.scale_granularity,
                    self.config.seq_axis,
                    layout,
                )?;
                tmp_packed
                    .download_at_to_pinned_sync(0, &mut pinned, layout.total_bytes, stream)
                    .map_err(|e| map_strassen_err("kv_host_d2h_packed", layout.total_bytes as u64, e))?;
            }
            PinnedHostPayload::CudaPinned(pinned)
        };

        Ok(Some(LayerEntry {
            k_desc: k_desc.clone(),
            v_desc: v_desc.clone(),
            storage_dtype: self.config.storage_dtype,
            scale_granularity: self.config.scale_granularity,
            seq_axis: self.config.seq_axis,
            stored_bytes: layout.total_bytes as u64,
            logical_bytes,
            write_seq,
            backing: LayerBacking::PinnedHost(HostBacking { payload, layout }),
        }))
    }

    /// B9: Atomic CUDA Tier 1 write/overwrite — reuses an existing same-size `PinnedHostBuf`
    /// in-place on mid-loop refreshes (zero `cuMemHostAlloc` + page-fault zero-touch churn!),
    /// otherwise attempts fresh reservation before freeing old layer, snapshots old bytes if
    /// exact-fit replacement requires freeing old first, and restores old layer cleanly on failure
    /// so a failed overwrite NEVER destroys a valid layer!
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn try_write_host_cuda_from_handles_atomic(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
        k: &DeviceTensorId,
        v: &DeviceTensorId,
        k_desc: &TensorDesc,
        v_desc: &TensorDesc,
        layout: PackedKvLayout,
        logical_bytes: u64,
        write_seq: u64,
    ) -> Result<Option<LayerEntry>, ExecError> {
        // Fast in-place overwrite when `layer` is ALREADY `PinnedHost` backed by a `PinnedHostBuf`
        // of the exact same `layout.total_bytes`: encode on GPU FIRST (so GPU OOM leaves the old
        // layer 100% untouched for retry/rollback), synchronize & invalidate any staging slot
        // reading `layer`, then DMA straight into the existing `PinnedHostBuf` with ZERO
        // `cuMemHostAlloc` / zero-touch / `PinnedHostBudget` churn!
        let can_reuse_in_place = layout.total_bytes > 0
            && matches!(
                self.layers[layer].as_ref().map(|e| &e.backing),
                Some(LayerBacking::PinnedHost(HostBacking {
                    payload: PinnedHostPayload::CudaPinned(buf),
                    ..
                })) if buf.len() == layout.total_bytes
            );
        if can_reuse_in_place {
            let cuda = ctx.cuda.expect("CUDA engine checked by caller");
            let k_buf = ctx.store.cuda_device_buf(k, "kv_write_host_cuda(k)")?;
            let v_buf = ctx.store.cuda_device_buf(v, "kv_write_host_cuda(v)")?;
            let stream = cuda.compute_stream();
            let native_bf16 =
                self.config.storage_dtype == KvStorageDType::Bf16 && k_desc.dtype == DType::Bf16;
            // Perform GPU-side FP8/cast encoding BEFORE touching `self.layers[layer]` so any GPU
            // OOM preserves the existing valid Tier 1 layer atomically.
            let tmp_packed = if native_bf16 {
                None
            } else {
                Some(cuda_encode_packed_on_gpu(
                    cuda,
                    k_buf,
                    k_desc,
                    v_buf,
                    v_desc,
                    self.config.storage_dtype,
                    self.config.scale_granularity,
                    self.config.seq_axis,
                    layout,
                )?)
            };

            // Sync any in-flight `copy_stream` H2D prefetch reading from `pinned` before writing.
            self.staging.invalidate_layer(layer);
            let mut entry = self.layers[layer].take().expect("checked above");
            self.host_bytes = self.host_bytes.saturating_sub(entry.stored_bytes);

            let dma_res = match &mut entry.backing {
                LayerBacking::PinnedHost(HostBacking {
                    payload: PinnedHostPayload::CudaPinned(pinned),
                    ..
                }) => {
                    if let Some(ref packed) = tmp_packed {
                        packed
                            .download_at_to_pinned_sync(0, pinned, layout.total_bytes, stream)
                            .map_err(|e| {
                                map_strassen_err(
                                    "kv_host_d2h_packed_reuse",
                                    layout.total_bytes as u64,
                                    e,
                                )
                            })
                    } else {
                        let k_res = if layout.k_data_len > 0 {
                            k_buf
                                .download_at_to_pinned_offset_async(
                                    0,
                                    pinned,
                                    layout.k_data_off,
                                    layout.k_data_len,
                                    stream,
                                )
                                .map_err(|e| {
                                    map_strassen_err(
                                        "kv_host_d2h_bf16_k_reuse",
                                        layout.k_data_len as u64,
                                        e,
                                    )
                                })
                        } else {
                            Ok(())
                        };
                        k_res
                            .and_then(|()| {
                                if layout.v_data_len > 0 {
                                    v_buf
                                        .download_at_to_pinned_offset_async(
                                            0,
                                            pinned,
                                            layout.v_data_off,
                                            layout.v_data_len,
                                            stream,
                                        )
                                        .map_err(|e| {
                                            map_strassen_err(
                                                "kv_host_d2h_bf16_v_reuse",
                                                layout.v_data_len as u64,
                                                e,
                                            )
                                        })
                                } else {
                                    Ok(())
                                }
                            })
                            .and_then(|()| {
                                cuda.sync_compute_stream().map_err(|e| {
                                    map_strassen_err("kv_host_d2h_bf16_sync_reuse", 0, e)
                                })
                            })
                    }
                }
                _ => unreachable!("checked above"),
            };

            match dma_res {
                Ok(()) => {
                    entry.k_desc = k_desc.clone();
                    entry.v_desc = v_desc.clone();
                    entry.storage_dtype = self.config.storage_dtype;
                    entry.scale_granularity = self.config.scale_granularity;
                    entry.seq_axis = self.config.seq_axis;
                    entry.stored_bytes = layout.total_bytes as u64;
                    entry.logical_bytes = logical_bytes;
                    entry.write_seq = write_seq;
                    if let LayerBacking::PinnedHost(host) = &mut entry.backing {
                        host.layout = layout;
                    }
                    return Ok(Some(entry));
                }
                Err(err) => {
                    self.host_bytes = self.host_bytes.saturating_add(entry.stored_bytes);
                    self.layers[layer] = Some(entry);
                    return Err(err);
                }
            }
        }

        if let Some(entry) = self.try_build_host_entry_cuda_from_handles(
            ctx,
            k,
            v,
            k_desc,
            v_desc,
            layout,
            logical_bytes,
            write_seq,
        )? {
            return Ok(Some(entry));
        }

        // Exact-fit overwrite fallback: only release the old Tier 1 layer if its bytes + free
        // budget could plausibly satisfy `layout.total_bytes`, saving a rollback snapshot first!
        let old_is_host = self.layers[layer]
            .as_ref()
            .is_some_and(|e| e.tier() == KvTier::PinnedHost);
        if !old_is_host {
            return Ok(None);
        }
        let old_bytes_u64 = self.old_layer_tier_bytes(layer, KvTier::PinnedHost);
        let avail_with_old = (ctx.store.host_ram_budget().remaining_bytes() as u64)
            .saturating_add(old_bytes_u64);
        if (layout.total_bytes as u64) > avail_with_old {
            return Ok(None);
        }

        let snapshot = self.snapshot_host_layer_for_rollback(layer);
        self.staging.invalidate_layer(layer);
        if let Some(old) = self.layers[layer].take() {
            self.release_layer_entry(ctx.store, old);
        }

        let attempt = self.try_build_host_entry_cuda_from_handles(
            ctx,
            k,
            v,
            k_desc,
            v_desc,
            layout,
            logical_bytes,
            write_seq,
        );
        match attempt {
            Ok(Some(entry)) => Ok(Some(entry)),
            other => {
                if let Some(snap) = snapshot {
                    self.restore_host_layer_snapshot(ctx, layer, snap);
                }
                other
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_packed_to_host(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
        next_seq: u64,
        k_desc: &TensorDesc,
        v_desc: &TensorDesc,
        layout: PackedKvLayout,
        packed_bytes: &[u8],
        logical_bytes: u64,
    ) -> Result<KvTier, ExecError> {
        let needed = layout.total_bytes as u64;
        if self.should_try_host_tier(ctx.store, layer, needed)? {
            if let Some(entry) = self.try_write_host_from_packed_atomic(
                ctx,
                layer,
                k_desc,
                v_desc,
                layout,
                packed_bytes,
                logical_bytes,
                next_seq,
            )? {
                self.commit_layer_entry(ctx.store, layer, next_seq, entry);
                return Ok(KvTier::PinnedHost);
            }
        }
        Err(ExecError::out_of_ram(ShortAt::HostRamTier, format!("kv_cache_pinned_host_tier(layer={layer})"), needed as usize, ctx.store.host_ram_budget()))
    }

    /// B9: Atomic Tier 1 overwrite from packed bytes — reuses an existing same-size host buffer
    /// in-place on mid-loop refreshes (zero realloc / `cuMemHostAlloc` / budget churn).
    #[allow(clippy::too_many_arguments)]
    fn try_write_host_from_packed_atomic(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        layer: usize,
        k_desc: &TensorDesc,
        v_desc: &TensorDesc,
        layout: PackedKvLayout,
        packed_bytes: &[u8],
        logical_bytes: u64,
        write_seq: u64,
    ) -> Result<Option<LayerEntry>, ExecError> {
        let can_reuse_in_place = !packed_bytes.is_empty()
            && matches!(
                self.layers[layer].as_ref().map(|e| &e.backing),
                Some(LayerBacking::PinnedHost(HostBacking { payload, .. }))
                    if payload.as_slice().len() == packed_bytes.len()
            );
        if can_reuse_in_place {
            self.staging.invalidate_layer(layer);
            let mut entry = self.layers[layer].take().expect("checked above");
            self.host_bytes = self.host_bytes.saturating_sub(entry.stored_bytes);
            if let LayerBacking::PinnedHost(host) = &mut entry.backing {
                host.payload.as_mut_slice().copy_from_slice(packed_bytes);
                host.layout = layout;
            }
            entry.k_desc = k_desc.clone();
            entry.v_desc = v_desc.clone();
            entry.storage_dtype = self.config.storage_dtype;
            entry.scale_granularity = self.config.scale_granularity;
            entry.seq_axis = self.config.seq_axis;
            entry.stored_bytes = layout.total_bytes as u64;
            entry.logical_bytes = logical_bytes;
            entry.write_seq = write_seq;
            return Ok(Some(entry));
        }

        if let Some(payload) = self.try_alloc_host_payload_from_packed(ctx, packed_bytes)? {
            return Ok(Some(LayerEntry {
                k_desc: k_desc.clone(),
                v_desc: v_desc.clone(),
                storage_dtype: self.config.storage_dtype,
                scale_granularity: self.config.scale_granularity,
                seq_axis: self.config.seq_axis,
                stored_bytes: layout.total_bytes as u64,
                logical_bytes,
                write_seq,
                backing: LayerBacking::PinnedHost(HostBacking { payload, layout }),
            }));
        }

        let old_is_host = self.layers[layer]
            .as_ref()
            .is_some_and(|e| e.tier() == KvTier::PinnedHost);
        if !old_is_host {
            return Ok(None);
        }
        let old_bytes_u64 = self.old_layer_tier_bytes(layer, KvTier::PinnedHost);
        let avail_with_old = (ctx.store.host_ram_budget().remaining_bytes() as u64)
            .saturating_add(old_bytes_u64);
        if (layout.total_bytes as u64) > avail_with_old {
            return Ok(None);
        }

        let snapshot = self.snapshot_host_layer_for_rollback(layer);
        self.staging.invalidate_layer(layer);
        if let Some(old) = self.layers[layer].take() {
            self.release_layer_entry(ctx.store, old);
        }

        let attempt = self.try_alloc_host_payload_from_packed(ctx, packed_bytes);
        match attempt {
            Ok(Some(payload)) => Ok(Some(LayerEntry {
                k_desc: k_desc.clone(),
                v_desc: v_desc.clone(),
                storage_dtype: self.config.storage_dtype,
                scale_granularity: self.config.scale_granularity,
                seq_axis: self.config.seq_axis,
                stored_bytes: layout.total_bytes as u64,
                logical_bytes,
                write_seq,
                backing: LayerBacking::PinnedHost(HostBacking { payload, layout }),
            })),
            other => {
                if let Some(snap) = snapshot {
                    self.restore_host_layer_snapshot(ctx, layer, snap);
                }
                match other {
                    Ok(None) => Ok(None),
                    Err(e) => Err(e),
                    Ok(Some(_)) => unreachable!(),
                }
            }
        }
    }

    fn snapshot_host_layer_for_rollback(&self, layer: usize) -> Option<HostLayerRollbackSnapshot> {
        let entry = self.layers[layer].as_ref()?;
        let LayerBacking::PinnedHost(host) = &entry.backing else {
            return None;
        };
        Some(HostLayerRollbackSnapshot {
            k_desc: entry.k_desc.clone(),
            v_desc: entry.v_desc.clone(),
            storage_dtype: entry.storage_dtype,
            scale_granularity: entry.scale_granularity,
            seq_axis: entry.seq_axis,
            layout: host.layout,
            logical_bytes: entry.logical_bytes,
            write_seq: entry.write_seq,
            packed_bytes: host.payload.as_slice().to_vec(),
        })
    }

    fn restore_host_layer_snapshot(
        &mut self,
        ctx: &KvExecContext<'_>,
        layer: usize,
        snap: HostLayerRollbackSnapshot,
    ) {
        if let Ok(Some(payload)) =
            self.try_alloc_host_payload_from_packed(ctx, &snap.packed_bytes)
        {
            let stored_bytes = snap.layout.total_bytes as u64;
            self.host_bytes = self.host_bytes.saturating_add(stored_bytes);
            self.layers[layer] = Some(LayerEntry {
                k_desc: snap.k_desc,
                v_desc: snap.v_desc,
                storage_dtype: snap.storage_dtype,
                scale_granularity: snap.scale_granularity,
                seq_axis: snap.seq_axis,
                stored_bytes,
                logical_bytes: snap.logical_bytes,
                write_seq: snap.write_seq,
                backing: LayerBacking::PinnedHost(HostBacking {
                    payload,
                    layout: snap.layout,
                }),
            });
        }
    }

    fn commit_layer_entry(
        &mut self,
        store: &mut DeviceTensorStore,
        layer: usize,
        next_seq: u64,
        entry: LayerEntry,
    ) {
        self.staging.invalidate_layer(layer);
        if let Some(old) = self.layers[layer].take() {
            self.release_layer_entry(store, old);
        }
        // Weights that a step doesn't read leave the card for it, not a cache that has to be there.
        if self.config.policy == KvResidencyPolicy::ForceVram {
            match &entry.backing {
                LayerBacking::Vram(VramBacking::Direct { k, v }) => {
                    store.stays_on_device(k);
                    store.stays_on_device(v);
                }
                #[cfg(feature = "cuda")]
                LayerBacking::Vram(VramBacking::EncodedCuda { packed, .. }) => store.stays_on_device(packed),
                LayerBacking::Vram(VramBacking::EncodedCpu { packed, .. }) => store.stays_on_device(packed),
                _ => {}
            }
        }
        match entry.tier() {
            KvTier::Vram => self.vram_bytes = self.vram_bytes.saturating_add(entry.stored_bytes),
            KvTier::PinnedHost => {
                self.host_bytes = self.host_bytes.saturating_add(entry.stored_bytes)
            }
        }
        self.layer_write_seqs[layer] = next_seq;
        self.layers[layer] = Some(entry);
    }

    fn materialize_layer_bytes(
        &mut self,
        ctx: &KvExecContext<'_>,
        layer: usize,
    ) -> Result<(Vec<u8>, Vec<u8>, TensorDesc, TensorDesc), ExecError> {
        let entry = self.layers[layer].as_ref().ok_or_else(|| ExecError::ValueLost {
            tensor_id: layer as u64,
            handle_generation: 0,
            live_generation: self.layer_write_seqs[layer],
            reason: format!("layer {layer} has not been written"),
        })?;
        let k_desc = entry.k_desc.clone();
        let v_desc = entry.v_desc.clone();
        match &entry.backing {
            LayerBacking::Vram(VramBacking::Direct { k, v }) => {
                Ok((ctx.readback_bytes(k)?, ctx.readback_bytes(v)?, k_desc, v_desc))
            }
            #[cfg(feature = "cuda")]
            LayerBacking::Vram(VramBacking::EncodedCuda { packed, layout }) => {
                let raw = ctx.readback_bytes(packed)?;
                let (k, v) = layout.decode_pair(
                    &raw,
                    entry.storage_dtype,
                    entry.scale_granularity,
                    entry.seq_axis,
                    &k_desc,
                    &v_desc,
                )?;
                Ok((k, v, k_desc, v_desc))
            }
            LayerBacking::Vram(VramBacking::EncodedCpu { packed, layout }) => {
                let raw = ctx.readback_bytes(packed)?;
                let (k, v) = layout.decode_pair(
                    &raw,
                    entry.storage_dtype,
                    entry.scale_granularity,
                    entry.seq_axis,
                    &k_desc,
                    &v_desc,
                )?;
                Ok((k, v, k_desc, v_desc))
            }
            LayerBacking::PinnedHost(host) => {
                let (k, v) = host.layout.decode_pair(
                    host.payload.as_slice(),
                    entry.storage_dtype,
                    entry.scale_granularity,
                    entry.seq_axis,
                    &k_desc,
                    &v_desc,
                )?;
                Ok((k, v, k_desc, v_desc))
            }
        }
    }

    fn stage_layer_into_slot(
        &mut self,
        ctx: &KvExecContext<'_>,
        layer: usize,
        slot_idx: usize,
    ) -> Result<(), ExecError> {
        #[cfg(not(feature = "cuda"))]
        let _ = ctx;
        let entry = self.layers[layer].as_ref().ok_or_else(|| ExecError::ValueLost {
            tensor_id: layer as u64,
            handle_generation: 0,
            live_generation: self.layer_write_seqs[layer],
            reason: format!("layer {layer} has not been written"),
        })?;
        let write_seq = entry.write_seq;
        let k_desc = entry.k_desc.clone();
        let v_desc = entry.v_desc.clone();
        let storage_dtype = entry.storage_dtype;
        let granularity = entry.scale_granularity;
        let seq_axis = entry.seq_axis;

        // On CUDA, `free_event` stays, so `copy_stream` can wait on it without host-stalling.
        {
            let slot = &mut self.staging.slots[slot_idx];
            slot.payload = SlotPayload::Empty;
            slot.generation = slot.generation.saturating_add(1);
        }

        match &self.layers[layer].as_ref().expect("checked above").backing {
            LayerBacking::PinnedHost(host) => {
                let layout = host.layout;
                #[cfg(feature = "cuda")]
                if let Some(cuda) = ctx.cuda {
                    let src = match &host.payload {
                        PinnedHostPayload::CudaPinned(buf) => CudaH2dSource::Pinned(buf),
                        PinnedHostPayload::BudgetedHost { bytes, .. } => {
                            CudaH2dSource::Fallback(bytes.as_slice())
                        }
                        PinnedHostPayload::Empty => CudaH2dSource::Empty,
                    };
                    return launch_cuda_slot_h2d_inner(
                        cuda,
                        &mut self.staging.slots[slot_idx],
                        &mut self.host_to_device_bytes,
                        layer,
                        write_seq,
                        k_desc,
                        v_desc,
                        storage_dtype,
                        granularity,
                        seq_axis,
                        layout,
                        src,
                    );
                }

                // CPU path: decode K and V into rotating staging slot.
                let (k_bytes, v_bytes) = layout.decode_pair(
                    host.payload.as_slice(),
                    storage_dtype,
                    granularity,
                    seq_axis,
                    &k_desc,
                    &v_desc,
                )?;
                self.host_to_device_bytes = self
                    .host_to_device_bytes
                    .saturating_add((k_bytes.len() + v_bytes.len()) as u64);
                self.staging.slots[slot_idx].payload = SlotPayload::StagedCpu {
                    layer,
                    write_seq,
                    k_desc,
                    v_desc,
                    buffers: Some((k_bytes, v_bytes)),
                    consumed_seq: None,
                };
                Ok(())
            }
            LayerBacking::Vram(_) => Ok(()),
        }
    }

    fn consume_staged_slot(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        slot_idx: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), ExecError> {
        let cseq = self.staging.next_consumed_seq();
        let slot = &mut self.staging.slots[slot_idx];
        match &mut slot.payload {
            SlotPayload::StagedCpu {
                k_desc,
                v_desc,
                buffers,
                consumed_seq,
                ..
            } => {
                *consumed_seq = Some(cseq);
                let kd = k_desc.clone();
                let vd = v_desc.clone();
                // Zero-copy move out of staging slot (no 670 MB `.clone()`!).
                let (kb, vb) = buffers.take().ok_or_else(|| ExecError::Backend {
                    context: "kv_consume_staged_cpu".to_owned(),
                    detail: "CPU staging slot buffers already consumed".to_owned(),
                })?;
                let k_id = ctx.insert_bytes(kd, kb)?;
                let v_id = match ctx.insert_bytes(vd, vb) {
                    Ok(id) => id,
                    Err(err) => {
                        let _ = ctx.store.release_tensor(&k_id);
                        return Err(err);
                    }
                };
                Ok((k_id, v_id))
            }
            #[cfg(feature = "cuda")]
            SlotPayload::StagedCudaDirect {
                k_desc,
                v_desc,
                k_len,
                v_len,
                consumed_seq,
                ..
            } => {
                *consumed_seq = Some(cseq);
                let kd = k_desc.clone();
                let vd = v_desc.clone();
                let kl = *k_len;
                let vl = *v_len;
                let cuda = ctx.cuda.ok_or_else(|| ExecError::Backend {
                    context: "kv_consume_staged_cuda_direct".to_owned(),
                    detail: "CUDA staging slot consumed without active CUDA engine".to_owned(),
                })?;
                if let Some(ready_ev) = &slot.ready_event {
                    ready_ev
                        .wait_on(cuda.compute_stream())
                        .map_err(|e| map_strassen_err("kv_consume_wait_ready", 0, e))?;
                }
                // B6: Move `(k_buf, v_buf)` zero-copy into `DeviceTensorStore` (ZERO D2D copy!).
                let k_buf = slot.cuda_k_buf.take().ok_or_else(|| ExecError::Backend {
                    context: "kv_consume_staged_cuda_direct".to_owned(),
                    detail: "direct CUDA staging K buffer already moved".to_owned(),
                })?;
                let v_buf = slot.cuda_v_buf.take().ok_or_else(|| ExecError::Backend {
                    context: "kv_consume_staged_cuda_direct".to_owned(),
                    detail: "direct CUDA staging V buffer already moved".to_owned(),
                })?;
                let k_id = ctx.store.insert_cuda_device(kd, k_buf, kl as u64)?;
                let v_id = match ctx.store.insert_cuda_device(vd, v_buf, vl as u64) {
                    Ok(id) => id,
                    Err(err) => {
                        let _ = ctx.store.release_tensor(&k_id);
                        return Err(err);
                    }
                };
                Ok((k_id, v_id))
            }
            #[cfg(feature = "cuda")]
            SlotPayload::StagedCudaPacked {
                k_desc,
                v_desc,
                storage_dtype,
                granularity,
                seq_axis,
                layout,
                consumed_seq,
                ..
            } => {
                *consumed_seq = Some(cseq);
                let kd = k_desc.clone();
                let vd = v_desc.clone();
                let sd = *storage_dtype;
                let gran = *granularity;
                let sa = *seq_axis;
                let lay = *layout;
                let cuda = ctx.cuda.ok_or_else(|| ExecError::Backend {
                    context: "kv_consume_staged_cuda_packed".to_owned(),
                    detail: "CUDA packed staging slot consumed without active CUDA engine"
                        .to_owned(),
                })?;
                let compute_stream = cuda.compute_stream();
                if let Some(ready_ev) = &slot.ready_event {
                    ready_ev
                        .wait_on(compute_stream)
                        .map_err(|e| map_strassen_err("kv_consume_packed_wait_ready", 0, e))?;
                }
                let src_ptr = slot
                    .cuda_packed_buf
                    .as_ref()
                    .map_or(0, DeviceBuf::ptr);
                // B1 + B2 + B6: Run GPU FP8 dequant (or BF16 cast) directly from `slot.cuda_packed_buf`
                // into returned `(k_out, v_out)` on `compute_stream` with ZERO redundant D2D copy!
                let (k_buf, v_buf) =
                    cuda_decode_packed_on_gpu(cuda, src_ptr, &kd, &vd, sd, gran, sa, lay)?;
                if let Some(free_ev) = &slot.free_event {
                    free_ev
                        .record(compute_stream)
                        .map_err(|e| map_strassen_err("kv_consume_packed_record_free", 0, e))?;
                    slot.free_event_recorded = true;
                }
                let k_len = kd.byte_len().unwrap_or(0);
                let v_len = vd.byte_len().unwrap_or(0);
                let k_id = ctx.store.insert_cuda_device(kd, k_buf, k_len)?;
                let v_id = match ctx.store.insert_cuda_device(vd, v_buf, v_len) {
                    Ok(id) => id,
                    Err(err) => {
                        let _ = ctx.store.release_tensor(&k_id);
                        return Err(err);
                    }
                };
                Ok((k_id, v_id))
            }
            SlotPayload::Empty => Err(ExecError::Backend {
                context: "kv_consume_staged_slot".to_owned(),
                detail: "staging slot was unexpectedly empty".to_owned(),
            }),
        }
    }
}

#[cfg(feature = "cuda")]
enum CudaH2dSource<'a> {
    Pinned(&'a PinnedHostBuf),
    Fallback(&'a [u8]),
    Empty,
}

/// Single shared async `copy_stream` H2D staging routine (B1 + B2 + B3 + B6):
/// - Native `Bf16`: DMAs directly into `(slot.cuda_k_buf, slot.cuda_v_buf)` with
///   `record_stream(compute_stream)` so `consume_staged_slot` moves them zero-copy into
///   `DeviceTensorStore` (zero D2D copy!).
/// - `Fp8E4m3` / cast `Bf16`: DMAs the compact half-size payload into `slot.cuda_packed_buf`
///   with `record_stream(compute_stream)` so `consume_staged_slot` runs GPU dequant/cast directly
///   into `(k_out, v_out)` on `compute_stream` behind `ready_event`/`free_event`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_cuda_slot_h2d_inner(
    cuda: &CudaEngineInner,
    slot: &mut StagingSlot,
    host_to_device_bytes: &mut u64,
    layer: usize,
    write_seq: u64,
    k_desc: TensorDesc,
    v_desc: TensorDesc,
    storage_dtype: KvStorageDType,
    granularity: KvScaleGranularity,
    seq_axis: usize,
    layout: PackedKvLayout,
    src: CudaH2dSource<'_>,
) -> Result<(), ExecError> {
    let copy_stream = cuda.copy_stream();
    let compute_stream = cuda.compute_stream();
    if slot.ready_event.is_none() {
        slot.ready_event = Some(
            SyncEvent::new(cuda.driver_arc(), cuda.context_handle())
                .map_err(|e| map_strassen_err("kv_stage_ready_event", 0, e))?,
        );
    }
    if slot.free_event.is_none() {
        slot.free_event = Some(
            SyncEvent::new(cuda.driver_arc(), cuda.context_handle())
                .map_err(|e| map_strassen_err("kv_stage_free_event", 0, e))?,
        );
    }
    if slot.free_event_recorded
        && let Some(free_ev) = &slot.free_event
    {
        free_ev
            .wait_on(copy_stream)
            .map_err(|e| map_strassen_err("kv_stage_wait_free", 0, e))?;
        slot.free_event_recorded = false;
    }

    let is_native_bf16 = storage_dtype == KvStorageDType::Bf16 && k_desc.dtype == DType::Bf16;
    if is_native_bf16 {
        let k_alloc = if layout.k_data_len == 0 {
            0
        } else {
            layout.k_data_len.max(256)
        };
        let v_alloc = if layout.v_data_len == 0 {
            0
        } else {
            layout.v_data_len.max(256)
        };
        let k_buf = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), k_alloc, copy_stream)
            .map_err(|e| map_strassen_err("kv_stage_direct_k_alloc", k_alloc as u64, e))?;
        let v_buf = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), v_alloc, copy_stream)
            .map_err(|e| map_strassen_err("kv_stage_direct_v_alloc", v_alloc as u64, e))?;
        k_buf
            .record_stream(compute_stream)
            .map_err(|e| map_strassen_err("kv_stage_direct_k_rec_stream", 0, e))?;
        v_buf
            .record_stream(compute_stream)
            .map_err(|e| map_strassen_err("kv_stage_direct_v_rec_stream", 0, e))?;

        let pinned_opt = match src {
            CudaH2dSource::Pinned(p) => Some(p),
            CudaH2dSource::Fallback(_) | CudaH2dSource::Empty => None,
        };
        if let Some(pinned) = pinned_opt {
            if layout.k_data_len > 0 {
                k_buf
                    .upload_at_from_pinned_async(
                        0,
                        pinned,
                        layout.k_data_off,
                        layout.k_data_len,
                        copy_stream,
                    )
                    .map_err(|e| {
                        map_strassen_err("kv_stage_direct_h2d_k", layout.k_data_len as u64, e)
                    })?;
            }
            if layout.v_data_len > 0 {
                v_buf
                    .upload_at_from_pinned_async(
                        0,
                        pinned,
                        layout.v_data_off,
                        layout.v_data_len,
                        copy_stream,
                    )
                    .map_err(|e| {
                        map_strassen_err("kv_stage_direct_h2d_v", layout.v_data_len as u64, e)
                    })?;
            }
        } else if let CudaH2dSource::Fallback(raw) = src {
            if layout.k_data_len > 0 {
                k_buf
                    .upload_at_sync(
                        0,
                        &raw[layout.k_data_off..layout.k_data_off + layout.k_data_len],
                        copy_stream,
                    )
                    .map_err(|e| {
                        map_strassen_err("kv_stage_direct_sync_k", layout.k_data_len as u64, e)
                    })?;
            }
            if layout.v_data_len > 0 {
                v_buf
                    .upload_at_sync(
                        0,
                        &raw[layout.v_data_off..layout.v_data_off + layout.v_data_len],
                        copy_stream,
                    )
                    .map_err(|e| {
                        map_strassen_err("kv_stage_direct_sync_v", layout.v_data_len as u64, e)
                    })?;
            }
        }
        if let Some(ready_ev) = &slot.ready_event {
            ready_ev
                .record(copy_stream)
                .map_err(|e| map_strassen_err("kv_stage_ready_rec", 0, e))?;
        }
        slot.cuda_k_buf = Some(k_buf);
        slot.cuda_v_buf = Some(v_buf);
        *host_to_device_bytes = host_to_device_bytes
            .saturating_add((layout.k_data_len + layout.v_data_len) as u64);
        slot.payload = SlotPayload::StagedCudaDirect {
            layer,
            write_seq,
            k_desc,
            v_desc,
            k_len: layout.k_data_len,
            v_len: layout.v_data_len,
            consumed_seq: None,
        };
        return Ok(());
    }

    let need_alloc = slot
        .cuda_packed_buf
        .as_ref()
        .is_none_or(|b| b.bytes() < layout.total_bytes);
    if need_alloc && layout.total_bytes > 0 {
        if let Some(ev) = &slot.ready_event {
            let _ = ev.synchronize();
        }
        if let Some(ev) = &slot.free_event {
            let _ = ev.synchronize();
        }
        slot.cuda_packed_buf = Some(
            DeviceBuf::alloc_on_stream(
                cuda.driver_arc(),
                cuda.device(),
                layout.total_bytes.max(256),
                copy_stream,
            )
            .map_err(|e| map_strassen_err("kv_stage_packed_alloc", layout.total_bytes as u64, e))?,
        );
    }
    if let Some(dst_buf) = slot.cuda_packed_buf.as_ref()
        && layout.total_bytes > 0
    {
        dst_buf
            .record_stream(compute_stream)
            .map_err(|e| map_strassen_err("kv_stage_packed_rec_stream", 0, e))?;
        let pinned_opt = match src {
            CudaH2dSource::Pinned(p) => Some(p),
            CudaH2dSource::Fallback(_) | CudaH2dSource::Empty => None,
        };
        if let Some(pinned) = pinned_opt {
            dst_buf
                .upload_at_from_pinned_async(0, pinned, 0, layout.total_bytes, copy_stream)
                .map_err(|e| {
                    map_strassen_err("kv_stage_packed_h2d_async", layout.total_bytes as u64, e)
                })?;
        } else if let CudaH2dSource::Fallback(raw) = src {
            dst_buf
                .upload_at_sync(0, &raw[..layout.total_bytes], copy_stream)
                .map_err(|e| {
                    map_strassen_err("kv_stage_packed_h2d_sync", layout.total_bytes as u64, e)
                })?;
        }
        if let Some(ready_ev) = &slot.ready_event {
            ready_ev
                .record(copy_stream)
                .map_err(|e| map_strassen_err("kv_stage_ready_rec", 0, e))?;
        }
    }
    *host_to_device_bytes = host_to_device_bytes.saturating_add(layout.total_bytes as u64);
    slot.payload = SlotPayload::StagedCudaPacked {
        layer,
        write_seq,
        k_desc,
        v_desc,
        storage_dtype,
        granularity,
        seq_axis,
        layout,
        consumed_seq: None,
    };
    Ok(())
}

struct HostLayerRollbackSnapshot {
    k_desc: TensorDesc,
    v_desc: TensorDesc,
    storage_dtype: KvStorageDType,
    scale_granularity: KvScaleGranularity,
    seq_axis: usize,
    layout: PackedKvLayout,
    logical_bytes: u64,
    write_seq: u64,
    packed_bytes: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::pipeline::{decode_f32_slice, encode_f32_slice};
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Mutex};

    fn make_tensor_bf16(
        store: &mut DeviceTensorStore,
        shape: &[usize],
        seed: usize,
        scale: f32,
    ) -> (DeviceTensorId, Vec<f32>) {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel)
            .map(|i| {
                let raw = (((i * 73 + seed * 197 + 13) % 200) as f32 - 100.0) / 50.0;
                bf16_bits_to_f32(f32_to_bf16_bits(raw * scale))
            })
            .collect();
        let bytes = encode_f32_slice(&vals, DType::Bf16).unwrap();
        let id = store
            .insert_cpu_resident(TensorDesc::contiguous(shape.to_vec(), DType::Bf16), bytes)
            .unwrap();
        (id, vals)
    }

    fn read_bf16_f32(store: &DeviceTensorStore, id: &DeviceTensorId) -> Vec<f32> {
        let (bytes, _) = store.readback_cpu(id).unwrap();
        decode_f32_slice(&bytes, DType::Bf16).unwrap()
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_layer_that_left_the_card_is_read_from_ram() {
        const MIB: usize = 1 << 20;
        let Ok(engine) = Engine::cuda(crate::EngineConfig::default().with_vram_budget_bytes(1 << 30)) else {
            eprintln!("[skip] a_layer_that_left_the_card_is_read_from_ram: no CUDA GPU");
            return;
        };
        let cuda = engine.cuda_inner().unwrap();
        let mut store = DeviceTensorStore::with_host_ram_budget(None, varena::PinnedHostBudget::with_limit(256 * MIB));
        let budget = Some(1 << 30);
        // 8 MiB each.
        let desc = TensorDesc::contiguous([1, 2048, 8, 256], DType::Bf16);
        let mut ctx = KvExecContext::from_engine(&mut store, &engine, budget);
        let [k, v] = [1.0, -0.5].map(|scale: f32| {
            let values: Vec<f32> = (0..desc.numel().unwrap()).map(|i| scale * (i % 100) as f32).collect();
            ctx.insert_bytes(desc.clone(), encode_f32_slice(&values, DType::Bf16).unwrap()).unwrap()
        });
        let config = KvCacheConfig::new(1).with_storage_dtype(KvStorageDType::Fp8E4m3);
        let mut cache = TieredKvStore::new(config).unwrap();
        assert_eq!(cache.write_layer(&mut ctx, 0, &k, &v).unwrap(), KvTier::Vram);
        let mut read = |store: &mut DeviceTensorStore| {
            let mut ctx = KvExecContext::from_engine(store, &engine, budget);
            let (k, v) = cache.read_layer(&mut ctx, 0).unwrap();
            let got = [&k, &v].map(|id| (ctx.is_vram_resident(id), ctx.readback_bytes(id).unwrap()));
            for id in [&k, &v] {
                store.release_tensor(id).unwrap();
            }
            got
        };
        let before = read(&mut store);
        assert!(before.iter().all(|(on_card, _)| *on_card));
        // As a step that lacks room does it, with the tensors nobody has used for longest.
        let none = std::collections::BTreeSet::new();
        for idle in store.evict_lru_to_host_ram_candidates_excluding(u64::MAX, &none, &none) {
            assert!(store.evict_to_host_ram_cuda(cuda, &idle).unwrap() > 0);
        }
        assert_eq!(store.resident_tensor_bytes(), 0);
        assert_eq!(read(&mut store), before);
        // And while the card has no room for keys and values either.
        let (mut full, mut piece) = (Vec::new(), varena::GpuMemoryManager::open(cuda.device()).unwrap().free_bytes());
        while piece >= MIB {
            match DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), piece, cuda.compute_stream()) {
                Ok(buf) => full.push(buf),
                Err(_) => piece /= 2,
            }
        }
        let in_ram = read(&mut store);
        drop(full);
        for ((on_card, got), (_, want)) in in_ram.iter().zip(&before) {
            let [got, want] = [got, want].map(|bytes| decode_f32_slice(bytes, DType::Bf16).unwrap());
            assert!(!on_card && got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= b.abs() / 100.0));
        }
    }

    #[test]
    fn a_cache_that_has_to_be_on_the_card_stays_when_tensors_leave() {
        let engine = Engine::cpu(crate::SmArch::Sm120);
        for (dtype, leave) in [(KvStorageDType::Fp8E4m3, 3), (KvStorageDType::Bf16, 1)] {
            let mut store = DeviceTensorStore::with_host_ram_budget(None, varena::PinnedHostBudget::with_limit(16 << 20));
            let [k, v, _other] = [1, 2, 3].map(|seed| make_tensor_bf16(&mut store, &[1, 16, 4, 8], seed, 1.0).0);
            let config = KvCacheConfig::new(2).with_storage_dtype(dtype).with_policy(KvResidencyPolicy::ForceVram);
            let mut cache = TieredKvStore::new(config).unwrap();
            for layer in 0..2 {
                cache.write_layer(&mut KvExecContext::from_engine(&mut store, &engine, None), layer, &k, &v).unwrap();
            }
            // In BF16 the cache keeps K and V as they are.
            let none = std::collections::BTreeSet::new();
            let leaving = store.evict_lru_to_host_ram_candidates_excluding(u64::MAX, &none, &none);
            assert_eq!(leaving.len(), leave, "{dtype:?}");
            let leaving = leaving.iter().map(DeviceTensorId::byte_len).sum::<u64>();
            assert_eq!(store.bytes_kept_with(&none), store.resident_tensor_bytes() - leaving, "{dtype:?}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_cache_that_has_to_be_on_the_card_makes_its_room_there() {
        const MIB: usize = 1 << 20;
        let config = crate::EngineConfig::default().with_vram_budget_bytes(4 << 30);
        let Ok(engine) = Engine::cuda(config) else {
            eprintln!("[skip] a_cache_that_has_to_be_on_the_card_makes_its_room_there: no CUDA GPU");
            return;
        };
        let cuda = engine.cuda_inner().unwrap();
        let buf = |bytes: usize| DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), bytes, cuda.compute_stream()).unwrap();
        // A model that nobody uses leaves room for K, V and two of the four layers.
        let model = varena::GpuMemoryManager::open(cuda.device()).unwrap().free_bytes().checked_sub(144 * MIB).unwrap();
        let idle = Arc::new(std::sync::Mutex::new(vec![buf(model)]));
        let (held, holds) = (Arc::clone(&idle), Arc::clone(&idle));
        let left = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let leaves = Arc::clone(&left);
        let _hook = engine.register_warm_cache_reclaim_hook(
            "idle",
            move || holds.lock().unwrap().len() * model,
            move |_| {
                leaves.fetch_add(held.lock().unwrap().drain(..).count(), std::sync::atomic::Ordering::Relaxed);
                0
            },
        );
        let mut store = DeviceTensorStore::new();
        // 32 MiB each.
        let desc = TensorDesc::contiguous([1, 4096, 8, 512], DType::Bf16);
        let mut on_the_card = || {
            store.insert_cuda_device(desc.clone(), buf(32 * MIB), 32 * MIB as u64).unwrap()
        };
        let (k, v) = (on_the_card(), on_the_card());
        let config = KvCacheConfig::new(4).with_storage_dtype(KvStorageDType::Fp8E4m3).with_policy(KvResidencyPolicy::ForceVram);
        let mut cache = TieredKvStore::new(config).unwrap();
        for layer in 0..4 {
            let tier = cache.write_layer(&mut KvExecContext::from_engine(&mut store, &engine, None), layer, &k, &v);
            assert_eq!(tier.unwrap(), KvTier::Vram, "layer {layer}");
        }
        assert_eq!(left.load(std::sync::atomic::Ordering::Relaxed), 1, "the idle model leaves once");
        // Without room for a layer the reader hears of it, whatever took the layer off the card.
        let Some(LayerBacking::Vram(VramBacking::EncodedCuda { packed, .. })) = cache.layers[0].as_ref().map(|layer| &layer.backing) else {
            panic!("the first layer is on the card")
        };
        assert!(store.evict_to_host_ram_cuda(cuda, packed).unwrap() > 0);
        let read = cache.read_layer(&mut KvExecContext::from_engine(&mut store, &engine, None), 0);
        assert!(matches!(read, Err(ExecError::OutOfMemory { .. })), "{read:?}");
        cache.clear(&mut store);
        assert_eq!(cache.vram_bytes, 0);
    }

    #[test]
    fn what_is_written_is_read_back_exactly_from_the_card_and_from_ram() {
        let policies = [
            (KvResidencyPolicy::ForceVram, KvTier::Vram),
            (KvResidencyPolicy::ForceHost, KvTier::PinnedHost),
        ];

        for (policy, expected_tier) in policies {
            let budget = varena::PinnedHostBudget::with_limit(16 * 1024 * 1024);
            let mut store = DeviceTensorStore::with_host_ram_budget(None, Arc::clone(&budget));
            let cfg = KvCacheConfig::new(4).with_policy(policy);
            let mut kv = TieredKvStore::new(cfg).unwrap();

            let mut expected = Vec::new();
            for l in 0..4 {
                let (k_id, k_vals) = make_tensor_bf16(&mut store, &[1, 16, 4, 8], l * 2 + 1, 1.0);
                let (v_id, v_vals) = make_tensor_bf16(&mut store, &[1, 16, 4, 8], l * 2 + 2, 1.0);
                let tier = kv
                    .write_layer(&mut KvExecContext::cpu(&mut store), l, &k_id, &v_id)
                    .unwrap();
                assert_eq!(tier, expected_tier);
                assert_eq!(kv.layer_tier(l).unwrap(), Some(expected_tier));
                let info = kv.layer_info(l).unwrap().unwrap();
                assert_eq!(info.device_direct_eligible, expected_tier == KvTier::Vram);
                if expected_tier == KvTier::Vram {
                    assert!(kv.layer_device_direct_handles(l).unwrap().is_some());
                }
                store.release_tensor(&k_id).unwrap();
                store.release_tensor(&v_id).unwrap();
                expected.push((k_vals, v_vals));
            }

            for (l, (k_exp, v_exp)) in expected.iter().enumerate() {
                let (k_got_id, v_got_id) = kv
                    .read_layer(&mut KvExecContext::cpu(&mut store), l)
                    .unwrap();
                assert_eq!(read_bf16_f32(&store, &k_got_id), *k_exp);
                assert_eq!(read_bf16_f32(&store, &v_got_id), *v_exp);
                store.release_tensor(&k_got_id).unwrap();
                store.release_tensor(&v_got_id).unwrap();
            }

            // Dropping the store releases host budget.
            kv.clear(&mut store);
            drop(kv);
            assert_eq!(budget.used_bytes(), 0);
        }
    }

    #[test]
    fn fp8_e4m3_quantization_halves_footprint_and_supports_bshd_and_bhsd_seq_axis() {
        // Test both BSHD (`seq_axis = 1`) and BHSD (`seq_axis = 2`) with extreme per-head outlier!
        for &(shape, seq_axis) in &[([1usize, 32, 4, 16], 1usize), ([1usize, 4, 32, 16], 2usize)] {
            let desc = TensorDesc::contiguous(shape.to_vec(), DType::Bf16);
            let numel = desc.numel().unwrap();
            let mut vals = vec![0.0_f32; numel];
            for s in 0..32 {
                for h in 0..4 {
                    let amp = if h == 0 { 5000.0_f32 } else { 0.01_f32 };
                    for d in 0..16 {
                        let phase = ((s * 17 + h * 31 + d * 7) as f32 * 0.13).sin();
                        let idx = if seq_axis == 1 {
                            (s * 4 + h) * 16 + d
                        } else {
                            (h * 32 + s) * 16 + d
                        };
                        vals[idx] = bf16_bits_to_f32(f32_to_bf16_bits(phase * amp));
                    }
                }
            }
            let bf16_bytes = encode_f32_slice(&vals, DType::Bf16).unwrap();

            let enc_head = quantize_kv_to_fp8_e4m3_with_seq_axis(
                &bf16_bytes,
                &desc,
                KvScaleGranularity::PerHead,
                seq_axis,
            )
            .unwrap();
            let enc_tensor = quantize_kv_to_fp8_e4m3_with_seq_axis(
                &bf16_bytes,
                &desc,
                KvScaleGranularity::PerTensor,
                seq_axis,
            )
            .unwrap();

            assert_eq!(enc_head.data.len() * 2, bf16_bytes.len());
            assert_eq!(enc_head.scales.len(), 4);
            assert_eq!(enc_tensor.scales.len(), 1);

            let dec_head =
                decode_f32_slice(&dequantize_kv_from_fp8_e4m3(&enc_head).unwrap(), DType::Bf16)
                    .unwrap();
            let dec_tensor =
                decode_f32_slice(&dequantize_kv_from_fp8_e4m3(&enc_tensor).unwrap(), DType::Bf16)
                    .unwrap();

            let head_of = |i: usize| {
                if seq_axis == 1 {
                    (i / 16) % 4
                } else {
                    i / (32 * 16)
                }
            };
            let rel_rmse = |pred: &[f32], only_small: bool| -> f64 {
                let mut err_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                for (i, (&p, &r)) in pred.iter().zip(vals.iter()).enumerate() {
                    if !only_small || head_of(i) > 0 {
                        let d = f64::from(p) - f64::from(r);
                        err_sq += d * d;
                        ref_sq += f64::from(r) * f64::from(r);
                    }
                }
                (err_sq / ref_sq).sqrt()
            };

            let head_rmse_all = rel_rmse(&dec_head, false);
            let head_rmse_small = rel_rmse(&dec_head, true);
            let tensor_rmse_small = rel_rmse(&dec_tensor, true);
            assert!(
                head_rmse_all < 0.04,
                "seq_axis={seq_axis}: PerHead overall rel RMSE too high: {head_rmse_all}"
            );
            assert!(
                head_rmse_small < 0.04,
                "seq_axis={seq_axis}: PerHead small-head rel RMSE too high: {head_rmse_small}"
            );
            assert!(
                head_rmse_small * 5.0 < tensor_rmse_small,
                "seq_axis={seq_axis}: PerHead ({head_rmse_small}) should isolate outlier head vs PerTensor ({tensor_rmse_small})"
            );

            // All-zero tensor round-trips cleanly to exact zeros with unit scale.
            let zeros = vec![0u8; bf16_bytes.len()];
            let enc_z = quantize_kv_to_fp8_e4m3_with_seq_axis(
                &zeros,
                &desc,
                KvScaleGranularity::PerHead,
                seq_axis,
            )
            .unwrap();
            assert!(enc_z.scales.iter().all(|&s| s == 1.0));
            assert_eq!(dequantize_kv_from_fp8_e4m3(&enc_z).unwrap(), zeros);
        }
    }

    #[test]
    fn double_buffered_prefetch_ring_rotates_slots_and_invalidates_on_overwrite() {
        let budget = varena::PinnedHostBudget::with_limit(8 * 1024 * 1024);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, budget);
        let cfg = KvCacheConfig::fp8(6)
            .with_policy(KvResidencyPolicy::ForceHost)
            .with_staging_slots(2);
        let mut kv = TieredKvStore::new(cfg).unwrap();

        for l in 0..6 {
            let (k, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], l * 10 + 1, 1.0);
            let (v, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], l * 10 + 2, 1.0);
            kv.write_layer(&mut KvExecContext::cpu(&mut store), l, &k, &v)
                .unwrap();
            store.release_tensor(&k).unwrap();
            store.release_tensor(&v).unwrap();
        }

        // Order A: prefetch(0), then loop { prefetch(l+1); read(l); } -> 100% prefetch hits!
        kv.prefetch_layer(&mut KvExecContext::cpu(&mut store), 0)
            .unwrap();
        for l in 0..6 {
            if l + 1 < 6 {
                kv.prefetch_layer(&mut KvExecContext::cpu(&mut store), l + 1)
                    .unwrap();
            }
            let (k, v) = kv
                .read_layer(&mut KvExecContext::cpu(&mut store), l)
                .unwrap();
            store.release_tensor(&k).unwrap();
            store.release_tensor(&v).unwrap();
        }
        let st = kv.stats();
        assert_eq!(st.prefetch_hits, 6);
        assert_eq!(st.prefetch_misses, 0);
        assert_eq!(st.staging_slot_count, 2);

        // Verify slot generations advanced monotonically across the 2 rotating slots (3 fills each!).
        let slot_states = kv.staging_slot_states();
        assert_eq!(slot_states.len(), 2);
        for state in slot_states {
            match state {
                StagingSlotState::Consumed { generation, .. } => assert_eq!(generation, 3),
                other => panic!("expected Consumed slot with generation 3, got {other:?}"),
            }
        }

        // Overwriting layer 5 must invalidate its cached staging slot so stale data is never served!
        let (k_new, k_new_vals) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 999, 2.0);
        let (v_new, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 998, 2.0);
        kv.write_layer(&mut KvExecContext::cpu(&mut store), 5, &k_new, &v_new)
            .unwrap();
        store.release_tensor(&k_new).unwrap();
        store.release_tensor(&v_new).unwrap();

        let (k_read, v_read) = kv
            .read_layer(&mut KvExecContext::cpu(&mut store), 5)
            .unwrap();
        assert_eq!(kv.stats().prefetch_misses, 1, "invalidated slot must miss");
        let got = read_bf16_f32(&store, &k_read);
        let max_err = got
            .iter()
            .zip(k_new_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 0.25,
            "overwritten layer must reflect new values, max_err={max_err}"
        );
        store.release_tensor(&k_read).unwrap();
        store.release_tensor(&v_read).unwrap();
    }

    #[test]
    fn auto_waterfall_and_budget_exhaustion_fail_loudly() {
        // Each layer [1, 8, 2, 8] BF16 = 256 B per tensor -> 512 B per (K, V) pair (already 16B aligned).
        let host_budget = varena::PinnedHostBudget::with_limit(512);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, Arc::clone(&host_budget));

        // 1. Auto: 1 layer fits in VRAM (512 B), 1 fits in PinnedHost (512 B), and weights make way for a 3rd on the
        //    card. The 4th has no room, and those written stay.
        let cfg = KvCacheConfig::new(4)
            .with_policy(KvResidencyPolicy::Auto)
            .with_vram_budget(512)
            .with_vram_budget_without_ram(1024);
        let mut kv = TieredKvStore::new(cfg).unwrap();

        let mut tiers = Vec::new();
        for l in 0..4 {
            let (k, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], l + 1, 1.0);
            let (v, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], l + 10, 1.0);
            tiers.push(kv.write_layer(&mut KvExecContext::cpu(&mut store), l, &k, &v).ok());
            store.release_tensor(&k).unwrap();
            store.release_tensor(&v).unwrap();
        }
        assert_eq!(tiers, [Some(KvTier::Vram), Some(KvTier::PinnedHost), Some(KvTier::Vram), None]);
        let st = kv.stats();
        assert_eq!((st.vram_layers, st.host_layers, st.populated_layers), (2, 1, 3));
        assert_eq!(host_budget.used_bytes(), 512);

        kv.clear(&mut store);
        assert_eq!(host_budget.used_bytes(), 0);

        // 2. ForceHost fails loudly with OutOfMemory when varena::PinnedHostBudget is exhausted!
        let mut kv_host = TieredKvStore::new(
            KvCacheConfig::new(2).with_policy(KvResidencyPolicy::ForceHost),
        )
        .unwrap();
        let (k0, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 1, 1.0);
        let (v0, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 2, 1.0);
        kv_host
            .write_layer(&mut KvExecContext::cpu(&mut store), 0, &k0, &v0)
            .unwrap();
        let err = kv_host
            .write_layer(&mut KvExecContext::cpu(&mut store), 1, &k0, &v0)
            .unwrap_err();
        assert!(
            matches!(err, ExecError::OutOfMemory { .. }),
            "exhausted PinnedHostBudget must fail loudly with OutOfMemory, got {err:?}"
        );

        // 3. Reading an unwritten layer fails loudly with ValueLost!
        let read_err = kv_host
            .read_layer(&mut KvExecContext::cpu(&mut store), 1)
            .unwrap_err();
        assert!(
            matches!(read_err, ExecError::ValueLost { .. }),
            "unwritten layer must fail loudly with ValueLost, got {read_err:?}"
        );

        // 4. Auto without a budget for weights to make way fails loudly when both VRAM and Host are full!
        kv_host.clear(&mut store);
        let mut kv_full = TieredKvStore::new(
            KvCacheConfig::new(3)
                .with_policy(KvResidencyPolicy::Auto)
                .with_vram_budget(512),
        )
        .unwrap();
        kv_full
            .write_layer(&mut KvExecContext::cpu(&mut store), 0, &k0, &v0)
            .unwrap();
        kv_full
            .write_layer(&mut KvExecContext::cpu(&mut store), 1, &k0, &v0)
            .unwrap();
        let err_full = kv_full
            .write_layer(&mut KvExecContext::cpu(&mut store), 2, &k0, &v0)
            .unwrap_err();
        assert!(matches!(err_full, ExecError::OutOfMemory { .. }));

        kv_full.clear(&mut store);
        store.release_tensor(&k0).unwrap();
        store.release_tensor(&v0).unwrap();
    }

    #[test]
    fn host_ram_reclaim_is_invoked_before_failing_and_overwrites_are_atomic_b8_b9() {
        // B8: Register an external reservation occupying the entire 512 B host budget + a reclaim
        // callback that frees it on demand. `write_layer` MUST invoke `host_ram_reclaim` instead
        // of short-circuiting to OutOfMemory!
        let budget = varena::PinnedHostBudget::with_limit(512);
        let external_pin = Arc::new(Mutex::new(budget.try_reserve(512)));
        assert_eq!(budget.remaining_bytes(), 0);

        let reclaim_calls = Arc::new(AtomicUsize::new(0));
        let ext_clone = Arc::clone(&external_pin);
        let calls_clone = Arc::clone(&reclaim_calls);

        let mut store = DeviceTensorStore::with_host_ram_budget(None, Arc::clone(&budget));
        store.set_host_ram_reclaim(Arc::new(move |_need| {
            calls_clone.fetch_add(1, Ordering::Relaxed);
            if let Some(pin) = ext_clone.lock().unwrap().take() {
                drop(pin);
                512
            } else {
                0
            }
        }));

        let mut kv = TieredKvStore::new(
            KvCacheConfig::new(1).with_policy(KvResidencyPolicy::ForceHost),
        )
        .unwrap();
        let (k0, k0_vals) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 1, 1.0);
        let (v0, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 2, 1.0);

        let tier = kv
            .write_layer(&mut KvExecContext::cpu(&mut store), 0, &k0, &v0)
            .unwrap();
        assert_eq!(tier, KvTier::PinnedHost);
        assert_eq!(reclaim_calls.load(Ordering::Relaxed), 1);

        // B9: Attempt an oversized overwrite (1024 B > 512 B budget) of layer 0 -> MUST fail with
        // OutOfMemory AND leave layer 0's previous valid data completely intact!
        let (k_big, _) = make_tensor_bf16(&mut store, &[1, 16, 2, 8], 3, 1.0);
        let (v_big, _) = make_tensor_bf16(&mut store, &[1, 16, 2, 8], 4, 1.0);
        let err = kv
            .write_layer(&mut KvExecContext::cpu(&mut store), 0, &k_big, &v_big)
            .unwrap_err();
        assert!(matches!(err, ExecError::OutOfMemory { .. }));

        // Verify previous layer 0 is STILL present and exact!
        assert_eq!(kv.layer_tier(0).unwrap(), Some(KvTier::PinnedHost));
        let (k_after, v_after) = kv
            .read_layer(&mut KvExecContext::cpu(&mut store), 0)
            .unwrap();
        assert_eq!(read_bf16_f32(&store, &k_after), k0_vals);

        kv.clear(&mut store);
        assert_eq!(budget.used_bytes(), 0);
        store.release_tensor(&k0).unwrap();
        store.release_tensor(&v0).unwrap();
        store.release_tensor(&k_big).unwrap();
        store.release_tensor(&v_big).unwrap();
        store.release_tensor(&k_after).unwrap();
        store.release_tensor(&v_after).unwrap();
    }

    #[test]
    fn the_last_layers_go_when_other_programs_have_to_have_their_ram() {
        let budget = varena::PinnedHostBudget::with_limit(1 << 20);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, Arc::clone(&budget));
        let mut cache = TieredKvStore::new(KvCacheConfig::new(4).with_vram_budget(0)).unwrap();
        let [(k, values), (v, _)] = [1, 2].map(|seed| make_tensor_bf16(&mut store, &[1, 8, 2, 8], seed, 1.0));
        for layer in 0..4 {
            cache.write_layer(&mut KvExecContext::cpu(&mut store), layer, &k, &v).unwrap();
        }
        let layer = budget.used_bytes() / 4;
        budget.owe(4 * layer, 0);
        cache.give_back(&mut store).unwrap();
        assert_eq!(budget.used_bytes(), 4 * layer, "not for what other programs only should have");
        budget.owe(4 * layer, layer + 1);
        let short = cache.give_back(&mut store).unwrap_err();
        assert!(matches!(short, ExecError::OutOfMemory { .. }), "a model knows it as a lack of room: {short}");
        assert_eq!((budget.used_bytes(), budget.owed_bytes()), (2 * layer, (2 * layer, 0)));
        assert_eq!([0, 1, 2, 3].map(|layer| cache.layer_tier(layer).unwrap().is_some()), [true, true, false, false]);
        cache.give_back(&mut store).unwrap();
        let (k, _) = cache.read_layer(&mut KvExecContext::cpu(&mut store), 1).unwrap();
        assert_eq!(read_bf16_f32(&store, &k), values);
    }

    #[test]
    fn direct_vram_retention_requires_zero_extra_headroom_and_rejects_host_ram_tier_handles_b10() {
        let budget = varena::PinnedHostBudget::with_limit(4096);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, budget);

        // 1. Already VRAM-resident BF16 handles require 0 additional VRAM allocation, so they stay
        //    Tier 0 Direct even when live_vram_headroom == 0 (within config.vram_budget_bytes).
        let (k_res, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 5, 1.0);
        let (v_res, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 6, 1.0);
        let mut kv = TieredKvStore::new(
            KvCacheConfig::new(2)
                .with_policy(KvResidencyPolicy::Auto)
                .with_vram_budget(1024),
        )
        .unwrap();
        let tier_res = kv
            .write_layer(
                &mut KvExecContext::cpu_with_vram_headroom(&mut store, 0),
                0,
                &k_res,
                &v_res,
            )
            .unwrap();
        assert_eq!(tier_res, KvTier::Vram);
        assert!(kv.layer_info(0).unwrap().unwrap().device_direct_eligible);

        // 2. HostRamTier-spilled handles in DeviceTensorStore MUST NOT be misclassified as Direct
        //    Vram when live_vram_headroom == 0 — they must spill cleanly to PinnedHost instead!
        let desc = TensorDesc::contiguous(vec![1, 8, 2, 8], DType::Bf16);
        let k_host_handle = store.insert_host_ram_tier(desc.clone(), vec![0u8; 256]).unwrap();
        let v_host_handle = store.insert_host_ram_tier(desc, vec![0u8; 256]).unwrap();
        let tier_spilled = kv
            .write_layer(
                &mut KvExecContext::cpu_with_vram_headroom(&mut store, 0),
                1,
                &k_host_handle,
                &v_host_handle,
            )
            .unwrap();
        assert_eq!(
            tier_spilled,
            KvTier::PinnedHost,
            "HostRamTier handle must NOT be misclassified as Tier 0 Vram Direct"
        );
        assert!(!kv.layer_info(1).unwrap().unwrap().device_direct_eligible);

        kv.clear(&mut store);
        store.release_tensor(&k_res).unwrap();
        store.release_tensor(&v_res).unwrap();
        store.release_tensor(&k_host_handle).unwrap();
        store.release_tensor(&v_host_handle).unwrap();
    }

    #[test]
    fn fp8_host_budget_accounting_includes_scales_and_append_spills_without_vram_headroom_b4_b11() {
        // Shape [1, 8, 2, 8] FP8 PerHead: k_data = 128 B, v_data = 128 B, k_scales = 8 B (padded to 16 B),
        // v_scales = 8 B -> layout.total_bytes = 280 B! Verify PinnedHostBudget charges exact 280 B
        // matching `stats().host_bytes` and `layer_info().stored_bytes`.
        let host_budget = varena::PinnedHostBudget::with_limit(4096);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, Arc::clone(&host_budget));
        let mut kv = TieredKvStore::new(
            KvCacheConfig::fp8(2).with_policy(KvResidencyPolicy::ForceHost),
        )
        .unwrap();

        let (k1, k1_vals) = make_tensor_bf16(&mut store, &[1, 4, 2, 8], 1, 1.0);
        let (v1, v1_vals) = make_tensor_bf16(&mut store, &[1, 4, 2, 8], 2, 1.0);
        let (k2, k2_vals) = make_tensor_bf16(&mut store, &[1, 4, 2, 8], 3, 1.0);
        let (v2, v2_vals) = make_tensor_bf16(&mut store, &[1, 4, 2, 8], 4, 1.0);

        kv.write_layer(&mut KvExecContext::cpu(&mut store), 0, &k1, &v1)
            .unwrap();
        let info0 = kv.layer_info(0).unwrap().unwrap();
        assert_eq!(
            host_budget.used_bytes() as u64,
            info0.stored_bytes,
            "PinnedHostBudget reservation must match stored_bytes (including FP8 scales!)"
        );
        assert_eq!(kv.stats().host_bytes, info0.stored_bytes);

        // B4: Append with live_vram_headroom == 0 directly into Tier 1 PinnedHost succeeds without
        // ever needing merged VRAM headroom!
        let t_app = kv
            .append_layer(
                &mut KvExecContext::cpu_with_vram_headroom(&mut store, 0),
                0,
                &k2,
                &v2,
                1,
            )
            .unwrap();
        assert_eq!(t_app, KvTier::PinnedHost);
        let (k_out, v_out) = kv
            .read_layer(&mut KvExecContext::cpu(&mut store), 0)
            .unwrap();
        assert_eq!(k_out.desc().shape, vec![1, 8, 2, 8]);
        let mut exp_k = k1_vals;
        exp_k.extend_from_slice(&k2_vals);
        let mut exp_v = v1_vals;
        exp_v.extend_from_slice(&v2_vals);
        let k_err = read_bf16_f32(&store, &k_out)
            .iter()
            .zip(exp_k.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let v_err = read_bf16_f32(&store, &v_out)
            .iter()
            .zip(exp_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(k_err < 0.25 && v_err < 0.25, "k_err={k_err}, v_err={v_err}");

        kv.clear(&mut store);
        assert_eq!(host_budget.used_bytes(), 0);
        store.release_tensor(&k1).unwrap();
        store.release_tensor(&v1).unwrap();
        store.release_tensor(&k2).unwrap();
        store.release_tensor(&v2).unwrap();
        store.release_tensor(&k_out).unwrap();
        store.release_tensor(&v_out).unwrap();
    }

    #[test]
    fn append_layer_grows_sequence_and_spills_automatically_when_vram_fills() {
        // Each [1, 4, 2, 8] BF16 K/V pair = 256 B. VRAM cap = 300 B -> initial 4 tokens fit in
        // VRAM, appending 4 more tokens (512 B total) spills automatically to PinnedHost!
        let host_budget = varena::PinnedHostBudget::with_limit(4096);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, host_budget);
        let cfg = KvCacheConfig::new(1)
            .with_policy(KvResidencyPolicy::Auto)
            .with_vram_budget(300);
        let mut kv = TieredKvStore::new(cfg).unwrap();

        let (k1, k1_vals) = make_tensor_bf16(&mut store, &[1, 4, 2, 8], 1, 1.0);
        let (v1, v1_vals) = make_tensor_bf16(&mut store, &[1, 4, 2, 8], 2, 1.0);
        let (k2, k2_vals) = make_tensor_bf16(&mut store, &[1, 4, 2, 8], 3, 1.0);
        let (v2, v2_vals) = make_tensor_bf16(&mut store, &[1, 4, 2, 8], 4, 1.0);

        let t1 = kv
            .append_layer(&mut KvExecContext::cpu(&mut store), 0, &k1, &v1, 1)
            .unwrap();
        assert_eq!(t1, KvTier::Vram);

        let t2 = kv
            .append_layer(&mut KvExecContext::cpu(&mut store), 0, &k2, &v2, 1)
            .unwrap();
        assert_eq!(t2, KvTier::PinnedHost);

        let (k_out, v_out) = kv
            .read_layer(&mut KvExecContext::cpu(&mut store), 0)
            .unwrap();
        assert_eq!(k_out.desc().shape, vec![1, 8, 2, 8]);
        assert_eq!(v_out.desc().shape, vec![1, 8, 2, 8]);

        let mut expected_k = k1_vals;
        expected_k.extend_from_slice(&k2_vals);
        let mut expected_v = v1_vals;
        expected_v.extend_from_slice(&v2_vals);
        assert_eq!(read_bf16_f32(&store, &k_out), expected_k);
        assert_eq!(read_bf16_f32(&store, &v_out), expected_v);

        kv.clear(&mut store);
        store.release_tensor(&k1).unwrap();
        store.release_tensor(&v1).unwrap();
        store.release_tensor(&k2).unwrap();
        store.release_tensor(&v2).unwrap();
        store.release_tensor(&k_out).unwrap();
        store.release_tensor(&v_out).unwrap();
    }

    #[test]
    fn host_tier_same_size_overwrite_reuses_existing_buffer_in_place_under_exact_fit_budget() {
        // Exact-fit pinned host budget: enough for ONE [1, 8, 2, 8] BF16 layer (512 B) with 0 B
        // headroom left. Mid-loop refresh overwrite MUST reuse the existing allocation in-place
        // (identical pointer, zero realloc, exact updated payload, exact host_bytes accounting).
        let host_budget = varena::PinnedHostBudget::with_limit(512);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, host_budget);
        let cfg = KvCacheConfig::new(1)
            .with_storage_dtype(KvStorageDType::Bf16)
            .with_policy(KvResidencyPolicy::ForceHost);
        let mut kv = TieredKvStore::new(cfg).unwrap();

        let (k1, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 11, 1.0);
        let (v1, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 12, 1.0);
        let (k2, k2_vals) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 21, 1.0);
        let (v2, v2_vals) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 22, 1.0);

        assert_eq!(
            kv.write_layer(&mut KvExecContext::cpu(&mut store), 0, &k1, &v1)
                .unwrap(),
            KvTier::PinnedHost
        );
        let ptr_before = match &kv.layers[0].as_ref().unwrap().backing {
            LayerBacking::PinnedHost(h) => h.payload.as_slice().as_ptr() as usize,
            _ => panic!("expected PinnedHost"),
        };
        assert_eq!(kv.stats().host_bytes, 512);
        assert_eq!(store.host_ram_budget().remaining_bytes(), 0);

        // Overwrite with new values of identical size -> MUST reuse buffer in-place!
        assert_eq!(
            kv.write_layer(&mut KvExecContext::cpu(&mut store), 0, &k2, &v2)
                .unwrap(),
            KvTier::PinnedHost
        );
        let ptr_after = match &kv.layers[0].as_ref().unwrap().backing {
            LayerBacking::PinnedHost(h) => h.payload.as_slice().as_ptr() as usize,
            _ => panic!("expected PinnedHost"),
        };
        assert_eq!(
            ptr_before, ptr_after,
            "same-size Tier 1 refresh must reuse the existing host buffer in-place"
        );
        assert_eq!(kv.stats().host_bytes, 512);
        let (k_out, v_out) = kv
            .read_layer(&mut KvExecContext::cpu(&mut store), 0)
            .unwrap();
        assert_eq!(read_bf16_f32(&store, &k_out), k2_vals);
        assert_eq!(read_bf16_f32(&store, &v_out), v2_vals);

        kv.clear(&mut store);
        store.release_tensor(&k1).unwrap();
        store.release_tensor(&v1).unwrap();
        store.release_tensor(&k2).unwrap();
        store.release_tensor(&v2).unwrap();
        store.release_tensor(&k_out).unwrap();
        store.release_tensor(&v_out).unwrap();
    }
}
