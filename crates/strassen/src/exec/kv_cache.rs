//! General-purpose 3-tier KV cache (`VRAM` → pinned `HostRamTier` → ephemeral `DiskTier`)
//! with native OCP FP8 E4M3FN storage, AES-256-GCM encrypted disk spill (`aws-lc-rs`), and
//! double-buffered rotating staging prefetch (`strassen::exec::kv_cache`, `cr-577`).
//!
//! Single-authority invariants:
//! - **Tier 0 (`Vram`):** Backed directly by [`DeviceTensorStore`] (and `varena::GpuMemoryManager`
//!   on CUDA). Native `Bf16` layers retain handles zero-copy and are `ExecInput::DeviceDirect`
//!   compatible for CUDA Graph decode.
//! - **Tier 1 (`PinnedHost`):** Strictly governed by [`varena::PinnedHostBudget`] + cross-process
//!   host ledger (`RS-10`), using real page-locked `PinnedHostBuf` on CUDA and double-buffered
//!   rotating VRAM staging slots (`>= 2`) with async `copy_stream` H2D + `SyncEvent` cross-stream
//!   fencing (`ready_event`: `copy -> compute`, `free_event`: `compute -> copy`).
//! - **Tier 2 (`Disk`):** Request-scoped ephemeral scratch files in a private per-cache directory
//!   deleted unconditionally on [`Drop`] (including on error or panic unwind). When
//!   `encrypt_disk == true`, every layer slab is sealed with **AES-256-GCM via `aws-lc-rs`** using
//!   an ephemeral CSPRNG 256-bit key, strictly unique 96-bit nonces per layer write, and
//!   domain-separated AAD `(cache_id, layer, write_seq)`. Any tampering, truncation, or layer
//!   swapping fails loudly with [`ExecError::ValueLost`].
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

use aws_lc_rs::aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey};
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};

use crate::adapter::{f16_bits_to_f32, f32_to_f16_bits};
use crate::engine::Engine;
use crate::exec::adapter_cache::{decode_e4m3_f32, encode_e4m3_nearest};
use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, TensorDesc};
use crate::exec::tensor_store::{DeviceTensorId, DeviceTensorStore};
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{DeviceBuf, PinnedHostBuf, SyncEvent};
#[cfg(feature = "cuda")]
use crate::engine::CudaEngineInner;

/// OCP FP8 E4M3FN finite representable maximum (`448.0`).
const FP8_E4M3_MAX: f32 = 448.0;
/// Safe positive scale floor preventing `1.0 / scale` overflow to infinity on tiny/zero tensors.
const FP8_SCALE_FLOOR: f32 = 1e-30;
/// Plaintext KV disk slab magic (`SKV1`).
const DISK_PLAIN_MAGIC: [u8; 4] = *b"SKV1";
/// Plaintext KV disk slab format version.
const DISK_PLAIN_VERSION: u8 = 1;
/// Encrypted KV disk slab envelope magic (`SKVE`).
const DISK_ENC_MAGIC: [u8; 4] = *b"SKVE";
/// AES-256-GCM nonce length (96 bits).
const GCM_NONCE_LEN: usize = 12;
/// AES-256-GCM authentication tag length (128 bits).
const GCM_TAG_LEN: usize = 16;
/// Domain separation prefix bound as AAD for every encrypted Tier 2 slab.
const DISK_AAD_DOMAIN: &[u8; 24] = b"strassen.kv_cache.diskv1";
/// Bounded background worker count for async Tier 2 disk prefetch & decryption.
const DISK_PREFETCH_WORKERS: usize = 4;

static NEXT_KV_CACHE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_kv_cache_id() -> u64 {
    NEXT_KV_CACHE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Storage precision for cached K/V tensors inside a 3-tier KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvStorageDType {
    /// Store K/V in `BF16` (`2 B/elem`; zero conversion and `DeviceDirect` eligible when compute
    /// tensors are `BF16` and resident in Tier 0 VRAM).
    Bf16,
    /// Store K/V quantized to OCP FP8 E4M3FN (`1 B/elem` + `f32` scales), halving VRAM, pinned
    /// host RAM, disk, and PCIe traffic.
    Fp8E4m3,
}

/// Quantization scale granularity used when `storage_dtype == KvStorageDType::Fp8E4m3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvScaleGranularity {
    /// One `f32` scale per `(batch, head)` slice for 4D `[B, S, H_kv, D]` tensors (or per head
    /// for 3D `[S, H_kv, D]`; falls back to 1 per-tensor scale for other ranks).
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
    /// Tier 2: Request-scoped ephemeral scratch files on disk (auto-deleted on `Drop`, optional
    /// AES-256-GCM encryption via `aws-lc-rs`).
    Disk,
}

/// Residency placement policy for a 3-tier KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvResidencyPolicy {
    /// Automatic 3-tier waterfall (`Vram` → `PinnedHost` → `Disk` if `allow_disk_spill`).
    Auto,
    /// Require Tier 0 (`Vram`) residency for every layer; fail loudly with `OutOfMemory` on exhaustion.
    ForceVram,
    /// Require Tier 1 (`PinnedHost`) residency for every layer; fail loudly with `OutOfMemory` on exhaustion.
    ForceHost,
    /// Require Tier 2 (`Disk`) residency for every layer (deterministic spill testing & ultra-low RAM/VRAM).
    ForceDisk,
}

/// Configuration for creating a request-scoped 3-tier KV cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheConfig {
    /// Number of transformer layers (`0..num_layers`).
    pub num_layers: usize,
    /// Storage precision (`Bf16` or `Fp8E4m3`).
    pub storage_dtype: KvStorageDType,
    /// Scale granularity for `Fp8E4m3` quantization.
    pub scale_granularity: KvScaleGranularity,
    /// Residency placement policy (`Auto`, `ForceVram`, `ForceHost`, `ForceDisk`).
    pub policy: KvResidencyPolicy,
    /// Optional explicit VRAM cap in bytes for Tier 0 slabs (applied in addition to live `varena` headroom).
    pub vram_budget_bytes: Option<u64>,
    /// Optional explicit host-RAM cap in bytes for Tier 1 slabs (applied in addition to `varena::PinnedHostBudget`).
    pub host_budget_bytes: Option<u64>,
    /// Whether `KvResidencyPolicy::Auto` may spill cold slabs to Tier 2 ephemeral disk when Tier 0
    /// and Tier 1 are full. When `false`, exhaustion fails loudly with [`ExecError::OutOfMemory`].
    pub allow_disk_spill: bool,
    /// Encrypt every Tier 2 disk slab with AES-256-GCM via `aws-lc-rs` (ephemeral CSPRNG key +
    /// unique nonce per layer write).
    pub encrypt_disk: bool,
    /// Optional base directory for Tier 2 ephemeral scratch files (defaults to host `work_dir` or
    /// `std::env::temp_dir()`).
    pub disk_dir: Option<PathBuf>,
    /// Number of rotating VRAM staging slots for double-buffered async prefetch (minimum `2`).
    pub staging_slots: usize,
}

impl KvCacheConfig {
    /// Default configuration for `num_layers` (`Bf16`, `PerHead`, `Auto`, disk spill enabled,
    /// 2 rotating staging slots).
    pub fn new(num_layers: usize) -> Self {
        Self {
            num_layers,
            storage_dtype: KvStorageDType::Bf16,
            scale_granularity: KvScaleGranularity::PerHead,
            policy: KvResidencyPolicy::Auto,
            vram_budget_bytes: None,
            host_budget_bytes: None,
            allow_disk_spill: true,
            encrypt_disk: false,
            disk_dir: None,
            staging_slots: 2,
        }
    }

    /// Convenience constructor for 8-bit (`Fp8E4m3`, `PerHead`) storage with `Auto` 3-tier waterfall.
    pub fn fp8(num_layers: usize) -> Self {
        Self::new(num_layers).with_storage_dtype(KvStorageDType::Fp8E4m3)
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
    pub fn with_disk_spill(mut self, allow: bool) -> Self {
        self.allow_disk_spill = allow;
        self
    }

    #[inline]
    pub fn with_encrypt_disk(mut self, encrypt: bool) -> Self {
        self.encrypt_disk = encrypt;
        self
    }

    #[inline]
    pub fn with_disk_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.disk_dir = Some(dir.into());
        self
    }

    #[inline]
    pub fn with_staging_slots(mut self, slots: usize) -> Self {
        self.staging_slots = slots.max(2);
        self
    }
}

/// Snapshot of one populated layer's metadata inside a 3-tier KV cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvLayerInfo {
    pub layer: usize,
    pub tier: KvTier,
    pub storage_dtype: KvStorageDType,
    pub k_desc: TensorDesc,
    pub v_desc: TensorDesc,
    /// Actual stored payload bytes across K + V (including FP8 scales or disk AEAD overhead).
    pub stored_bytes: u64,
    /// Logical uncompressed K + V compute bytes (`k_desc.byte_len() + v_desc.byte_len()`).
    pub logical_bytes: u64,
    /// Monotonic per-layer write sequence incremented on every write/append.
    pub write_seq: u64,
    /// `true` when the layer is Tier 0 VRAM-resident with native `Bf16` handles usable directly
    /// via `ExecInput::DeviceDirect` with zero copy.
    pub device_direct_eligible: bool,
}

/// Aggregate occupancy and transfer telemetry across all 3 tiers of a KV cache.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheStats {
    pub num_layers: usize,
    pub populated_layers: usize,
    pub vram_layers: usize,
    pub host_layers: usize,
    pub disk_layers: usize,
    pub vram_bytes: u64,
    pub host_bytes: u64,
    pub disk_bytes: u64,
    pub prefetch_hits: u64,
    pub prefetch_misses: u64,
    pub host_to_device_bytes: u64,
    pub disk_read_bytes: u64,
    pub disk_write_bytes: u64,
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
// Pure BF16 / OCP FP8 E4M3FN K/V Codec (Zero Intermediate Vec<f32> Allocations)
// ============================================================================

/// Encoded single-tensor (`K` or `V`) payload for Tier 0/1/2 storage.
#[derive(Debug, Clone)]
pub struct KvEncodedTensor {
    pub desc: TensorDesc,
    pub storage_dtype: KvStorageDType,
    pub scale_granularity: KvScaleGranularity,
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

/// Compute `(num_scales, head_count, head_dim, seq_len)` mapping for `granularity` over `shape`.
///
/// - `PerTensor`: `(1, 1, numel, 1)`
/// - `PerHead`:
///   - 4D `[B, S, H, D]`: `num_scales = B * H`, scale index for flat element `i` is `b * H + h`
///   - 3D `[S, H, D]`: `num_scales = H`, scale index for flat element `i` is `h`
///   - Any other rank: falls back cleanly to 1 per-tensor scale.
#[inline]
fn fp8_scale_layout(shape: &[usize], granularity: KvScaleGranularity) -> (usize, usize, usize, usize) {
    match granularity {
        KvScaleGranularity::PerTensor => (1, 1, 1, 1),
        KvScaleGranularity::PerHead => match *shape {
            [b, s, h, d] if b > 0 && s > 0 && h > 0 && d > 0 => (b * h, s, h, d),
            [s, h, d] if s > 0 && h > 0 && d > 0 => (h, s, h, d),
            _ => (1, 1, 1, 1),
        },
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
/// paired with per-head or per-tensor `f32` dequantization scales.
pub fn quantize_kv_to_fp8_e4m3(
    bytes: &[u8],
    desc: &TensorDesc,
    granularity: KvScaleGranularity,
) -> Result<KvEncodedTensor, ExecError> {
    let (numel, expected_bytes) = validate_float_kv_desc(desc, "quantize_kv_to_fp8_e4m3")?;
    if bytes.len() != expected_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: "quantize_kv_to_fp8_e4m3".to_owned(),
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }
    let (num_scales, seq_len, heads, head_dim) = fp8_scale_layout(&desc.shape, granularity);
    let mut amax = vec![0.0_f32; num_scales];

    if num_scales == 1 {
        let mut m = 0.0_f32;
        for i in 0..numel {
            let v = read_elem_f32(bytes, desc.dtype, i).abs();
            if v.is_finite() && v > m {
                m = v;
            }
        }
        amax[0] = m;
    } else {
        let shd = seq_len * heads * head_dim;
        let hd = heads * head_dim;
        for i in 0..numel {
            let b = i / shd;
            let rem = i - b * shd;
            let h = (rem % hd) / head_dim;
            let g = b * heads + h;
            let v = read_elem_f32(bytes, desc.dtype, i).abs();
            if v.is_finite() && v > amax[g] {
                amax[g] = v;
            }
        }
    }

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
    if num_scales == 1 {
        let inv = inv_scales[0];
        for (i, dst) in data.iter_mut().enumerate() {
            let v = read_elem_f32(bytes, desc.dtype, i);
            *dst = encode_e4m3_nearest(v * inv);
        }
    } else {
        let shd = seq_len * heads * head_dim;
        let hd = heads * head_dim;
        for (i, dst) in data.iter_mut().enumerate() {
            let b = i / shd;
            let rem = i - b * shd;
            let h = (rem % hd) / head_dim;
            let inv = inv_scales[b * heads + h];
            let v = read_elem_f32(bytes, desc.dtype, i);
            *dst = encode_e4m3_nearest(v * inv);
        }
    }

    Ok(KvEncodedTensor {
        desc: desc.clone(),
        storage_dtype: KvStorageDType::Fp8E4m3,
        scale_granularity: granularity,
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
    )
}

fn dequantize_fp8_raw(
    data: &[u8],
    scales: &[f32],
    desc: &TensorDesc,
    granularity: KvScaleGranularity,
) -> Result<Vec<u8>, ExecError> {
    let (numel, out_bytes) = validate_float_kv_desc(desc, "dequantize_fp8_raw")?;
    if data.len() != numel {
        return Err(ExecError::ByteLengthMismatch {
            context: "dequantize_fp8_raw".to_owned(),
            expected: numel,
            actual: data.len(),
        });
    }
    let (num_scales, seq_len, heads, head_dim) = fp8_scale_layout(&desc.shape, granularity);
    if scales.len() != num_scales {
        return Err(ExecError::InvalidTensorBinding {
            context: "dequantize_fp8_raw".to_owned(),
            detail: format!(
                "FP8 scale count {} != expected {num_scales} for shape {:?} ({granularity:?})",
                scales.len(),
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
    if num_scales == 1 {
        let s = scales[0];
        for (i, &code) in data.iter().enumerate() {
            write_elem_f32(&mut out, desc.dtype, i, decode_e4m3_f32(code) * s);
        }
    } else {
        let shd = seq_len * heads * head_dim;
        let hd = heads * head_dim;
        for (i, &code) in data.iter().enumerate() {
            let b = i / shd;
            let rem = i - b * shd;
            let h = (rem % hd) / head_dim;
            let s = scales[b * heads + h];
            write_elem_f32(&mut out, desc.dtype, i, decode_e4m3_f32(code) * s);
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

fn encode_kv_pair(
    k_bytes: &[u8],
    k_desc: &TensorDesc,
    v_bytes: &[u8],
    v_desc: &TensorDesc,
    storage_dtype: KvStorageDType,
    granularity: KvScaleGranularity,
) -> Result<(KvEncodedTensor, KvEncodedTensor), ExecError> {
    match storage_dtype {
        KvStorageDType::Bf16 => Ok((
            encode_kv_to_bf16(k_bytes, k_desc)?,
            encode_kv_to_bf16(v_bytes, v_desc)?,
        )),
        KvStorageDType::Fp8E4m3 => Ok((
            quantize_kv_to_fp8_e4m3(k_bytes, k_desc, granularity)?,
            quantize_kv_to_fp8_e4m3(v_bytes, v_desc, granularity)?,
        )),
    }
}

fn decode_kv_payload(
    storage_dtype: KvStorageDType,
    granularity: KvScaleGranularity,
    data: &[u8],
    scales: &[f32],
    desc: &TensorDesc,
) -> Result<Vec<u8>, ExecError> {
    match storage_dtype {
        KvStorageDType::Bf16 => decode_bf16_raw(data, desc),
        KvStorageDType::Fp8E4m3 => dequantize_fp8_raw(data, scales, desc, granularity),
    }
}

/// Concatenate two contiguous tensors `a` and `b` along `axis` (same rank, dtype, and all
/// non-`axis` dimensions).
fn concat_contiguous_bytes(
    a_bytes: &[u8],
    a_desc: &TensorDesc,
    b_bytes: &[u8],
    b_desc: &TensorDesc,
    axis: usize,
) -> Result<(TensorDesc, Vec<u8>), ExecError> {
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
// Tier 2 Ephemeral Disk Spill + `aws-lc-rs` AES-256-GCM AEAD
// ============================================================================

struct DiskEncryptionState {
    key: Arc<LessSafeKey>,
    cache_id: u64,
    nonce_salt: [u8; 4],
    next_counter: u64,
}

impl DiskEncryptionState {
    fn new(cache_id: u64) -> Result<Self, ExecError> {
        let rng = SystemRandom::new();
        let mut raw_key = [0u8; 32];
        rng.fill(&mut raw_key).map_err(|_| ExecError::Backend {
            context: "kv_disk_keygen".to_owned(),
            detail: "OS CSPRNG failed while generating ephemeral AES-256-GCM key".to_owned(),
        })?;
        let mut nonce_salt = [0u8; 4];
        rng.fill(&mut nonce_salt).map_err(|_| ExecError::Backend {
            context: "kv_disk_keygen".to_owned(),
            detail: "OS CSPRNG failed while generating nonce salt".to_owned(),
        })?;
        let unbound = UnboundKey::new(&AES_256_GCM, &raw_key).map_err(|_| ExecError::Backend {
            context: "kv_disk_keygen".to_owned(),
            detail: "failed to construct AES-256-GCM key".to_owned(),
        })?;
        // Scrub ephemeral stack key bytes immediately after wrapping in BoringSSL/AWS-LC key.
        raw_key.fill(0);
        Ok(Self {
            key: Arc::new(LessSafeKey::new(unbound)),
            cache_id,
            nonce_salt,
            next_counter: 0,
        })
    }

    fn next_nonce(&mut self) -> Result<[u8; GCM_NONCE_LEN], ExecError> {
        self.next_counter = self.next_counter.checked_add(1).ok_or_else(|| ExecError::Backend {
            context: "kv_disk_nonce".to_owned(),
            detail: "AES-256-GCM nonce counter exhausted".to_owned(),
        })?;
        let mut nonce = [0u8; GCM_NONCE_LEN];
        nonce[..4].copy_from_slice(&self.nonce_salt);
        nonce[4..].copy_from_slice(&self.next_counter.to_le_bytes());
        Ok(nonce)
    }
}

#[inline]
fn build_disk_aad(cache_id: u64, layer: usize, write_seq: u64) -> [u8; 48] {
    let mut aad = [0u8; 48];
    aad[..24].copy_from_slice(DISK_AAD_DOMAIN);
    aad[24..32].copy_from_slice(&cache_id.to_le_bytes());
    aad[32..40].copy_from_slice(&(layer as u64).to_le_bytes());
    aad[40..48].copy_from_slice(&write_seq.to_le_bytes());
    aad
}

fn serialize_plain_slab(
    storage_dtype: KvStorageDType,
    granularity: KvScaleGranularity,
    k: &KvEncodedTensor,
    v: &KvEncodedTensor,
) -> Vec<u8> {
    let header_len = 4 + 4 + 8 + 8 + 4 + 4;
    let scales_bytes = (k.scales.len() + v.scales.len()) * 4;
    let total = header_len + scales_bytes + k.data.len() + v.data.len();
    let mut buf = Vec::with_capacity(total + GCM_TAG_LEN);
    buf.extend_from_slice(&DISK_PLAIN_MAGIC);
    buf.push(DISK_PLAIN_VERSION);
    buf.push(match storage_dtype {
        KvStorageDType::Bf16 => 0,
        KvStorageDType::Fp8E4m3 => 1,
    });
    buf.push(match granularity {
        KvScaleGranularity::PerHead => 0,
        KvScaleGranularity::PerTensor => 1,
    });
    buf.push(0u8);
    buf.extend_from_slice(&(k.data.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(v.data.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(k.scales.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(v.scales.len() as u32).to_le_bytes());
    for &s in &k.scales {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    for &s in &v.scales {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf.extend_from_slice(&k.data);
    buf.extend_from_slice(&v.data);
    buf
}

#[allow(clippy::too_many_arguments)]
fn deserialize_plain_slab(
    raw: &[u8],
    layer: usize,
    write_seq: u64,
    expected_storage: KvStorageDType,
    expected_granularity: KvScaleGranularity,
    k_desc: &TensorDesc,
    v_desc: &TensorDesc,
) -> Result<(Vec<u8>, Vec<u8>), ExecError> {
    let lost = |reason: String| ExecError::ValueLost {
        tensor_id: layer as u64,
        handle_generation: write_seq,
        live_generation: write_seq,
        reason,
    };
    const HEADER_LEN: usize = 32;
    if raw.len() < HEADER_LEN {
        return Err(lost(format!(
            "disk KV slab for layer {layer} truncated: {} B < {HEADER_LEN} B header",
            raw.len()
        )));
    }
    if raw[0..4] != DISK_PLAIN_MAGIC || raw[4] != DISK_PLAIN_VERSION {
        return Err(lost(format!(
            "disk KV slab for layer {layer} has invalid magic/version"
        )));
    }
    let storage = match raw[5] {
        0 => KvStorageDType::Bf16,
        1 => KvStorageDType::Fp8E4m3,
        other => {
            return Err(lost(format!(
                "disk KV slab for layer {layer} has unknown storage tag {other}"
            )));
        }
    };
    let granularity = match raw[6] {
        0 => KvScaleGranularity::PerHead,
        1 => KvScaleGranularity::PerTensor,
        other => {
            return Err(lost(format!(
                "disk KV slab for layer {layer} has unknown scale granularity tag {other}"
            )));
        }
    };
    if storage != expected_storage || granularity != expected_granularity {
        return Err(lost(format!(
            "disk KV slab for layer {layer} metadata mismatch"
        )));
    }
    let k_data_len = usize::try_from(u64::from_le_bytes(raw[8..16].try_into().unwrap()))
        .map_err(|_| lost("k_data_len overflow".into()))?;
    let v_data_len = usize::try_from(u64::from_le_bytes(raw[16..24].try_into().unwrap()))
        .map_err(|_| lost("v_data_len overflow".into()))?;
    let k_scales_len = u32::from_le_bytes(raw[24..28].try_into().unwrap()) as usize;
    let v_scales_len = u32::from_le_bytes(raw[28..32].try_into().unwrap()) as usize;

    let scales_bytes = k_scales_len
        .checked_add(v_scales_len)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| lost("scales length overflow".into()))?;
    let expected_total = HEADER_LEN
        .checked_add(scales_bytes)
        .and_then(|n| n.checked_add(k_data_len))
        .and_then(|n| n.checked_add(v_data_len))
        .ok_or_else(|| lost("slab length overflow".into()))?;
    if raw.len() != expected_total {
        return Err(lost(format!(
            "disk KV slab for layer {layer} length mismatch: expected {expected_total} B, got {} B",
            raw.len()
        )));
    }

    let mut pos = HEADER_LEN;
    let mut k_scales = Vec::with_capacity(k_scales_len);
    for _ in 0..k_scales_len {
        k_scales.push(f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let mut v_scales = Vec::with_capacity(v_scales_len);
    for _ in 0..v_scales_len {
        v_scales.push(f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let k_data = &raw[pos..pos + k_data_len];
    pos += k_data_len;
    let v_data = &raw[pos..pos + v_data_len];

    let k_out = decode_kv_payload(storage, granularity, k_data, &k_scales, k_desc)
        .map_err(|e| lost(format!("layer {layer} K decode failed: {e}")))?;
    let v_out = decode_kv_payload(storage, granularity, v_data, &v_scales, v_desc)
        .map_err(|e| lost(format!("layer {layer} V decode failed: {e}")))?;
    Ok((k_out, v_out))
}

#[allow(clippy::too_many_arguments)]
fn read_and_decode_disk_slab(
    path: &Path,
    cache_id: u64,
    layer: usize,
    write_seq: u64,
    storage_dtype: KvStorageDType,
    granularity: KvScaleGranularity,
    k_desc: &TensorDesc,
    v_desc: &TensorDesc,
    encryption: Option<(Arc<LessSafeKey>, [u8; GCM_NONCE_LEN])>,
) -> Result<(Vec<u8>, Vec<u8>, u64), ExecError> {
    let lost = |reason: String| ExecError::ValueLost {
        tensor_id: layer as u64,
        handle_generation: write_seq,
        live_generation: write_seq,
        reason,
    };
    let mut file = File::open(path)
        .map_err(|e| lost(format!("failed to open disk KV slab for layer {layer}: {e}")))?;
    let mut on_disk = Vec::new();
    file.read_to_end(&mut on_disk)
        .map_err(|e| lost(format!("failed to read disk KV slab for layer {layer}: {e}")))?;
    let read_bytes = on_disk.len() as u64;

    let plaintext: &[u8] = if let Some((key, expected_nonce)) = encryption {
        let min_len = DISK_ENC_MAGIC.len() + GCM_NONCE_LEN + GCM_TAG_LEN;
        if on_disk.len() < min_len {
            return Err(lost(format!(
                "encrypted disk KV slab for layer {layer} truncated ({} B < {min_len} B)",
                on_disk.len()
            )));
        }
        if on_disk[..4] != DISK_ENC_MAGIC {
            return Err(lost(format!(
                "encrypted disk KV slab for layer {layer} has invalid envelope magic"
            )));
        }
        let stored_nonce: [u8; GCM_NONCE_LEN] = on_disk[4..4 + GCM_NONCE_LEN]
            .try_into()
            .expect("12-byte slice");
        if stored_nonce != expected_nonce {
            return Err(lost(format!(
                "encrypted disk KV slab for layer {layer} nonce mismatch (possible replay or swap)"
            )));
        }
        let aad = build_disk_aad(cache_id, layer, write_seq);
        key.open_in_place(
            Nonce::assume_unique_for_key(stored_nonce),
            Aad::from(&aad),
            &mut on_disk[4 + GCM_NONCE_LEN..],
        )
        .map_err(|_| {
            lost(format!(
                "encrypted disk KV slab for layer {layer} failed AES-256-GCM authentication (corrupted or tampered)"
            ))
        })?
    } else {
        &on_disk
    };

    let (k_bytes, v_bytes) = deserialize_plain_slab(
        plaintext,
        layer,
        write_seq,
        storage_dtype,
        granularity,
        k_desc,
        v_desc,
    )?;
    Ok((k_bytes, v_bytes, read_bytes))
}

/// RAII owner of a request-scoped private ephemeral directory for Tier 2 KV disk spills.
/// Deletes every created slab file AND the directory unconditionally on [`Drop`].
struct EphemeralDiskDir {
    dir: PathBuf,
    files: BTreeSet<PathBuf>,
}

impl EphemeralDiskDir {
    fn create(base_dir: Option<&Path>, cache_id: u64) -> Result<Self, ExecError> {
        let parent = base_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(std::env::temp_dir);
        fs::create_dir_all(&parent).map_err(|e| ExecError::Backend {
            context: "kv_disk_dir".to_owned(),
            detail: format!("failed to ensure base dir '{}': {e}", parent.display()),
        })?;

        let rng = SystemRandom::new();
        let mut suffix_bytes = [0u8; 8];
        rng.fill(&mut suffix_bytes).map_err(|_| ExecError::Backend {
            context: "kv_disk_dir".to_owned(),
            detail: "OS CSPRNG failed while creating ephemeral KV scratch dir".to_owned(),
        })?;
        let suffix = u64::from_le_bytes(suffix_bytes);
        let dir_name = format!(
            "strassen-kv-{}-{cache_id}-{suffix:016x}",
            std::process::id()
        );
        let dir = parent.join(dir_name);
        fs::create_dir(&dir).map_err(|e| ExecError::Backend {
            context: "kv_disk_dir".to_owned(),
            detail: format!("failed to create scratch dir '{}': {e}", dir.display()),
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        }
        Ok(Self {
            dir,
            files: BTreeSet::new(),
        })
    }

    fn write_slab_file(&mut self, layer: usize, write_seq: u64, bytes: &[u8]) -> Result<PathBuf, ExecError> {
        let path = self.dir.join(format!("layer_{layer:04}_seq_{write_seq}.kv"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&path).map_err(|e| ExecError::Backend {
            context: "kv_disk_write".to_owned(),
            detail: format!("failed to create slab '{}': {e}", path.display()),
        })?;
        if let Err(e) = file.write_all(bytes) {
            let _ = fs::remove_file(&path);
            return Err(ExecError::Backend {
                context: "kv_disk_write".to_owned(),
                detail: format!("failed to write slab '{}': {e}", path.display()),
            });
        }
        self.files.insert(path.clone());
        Ok(path)
    }

    fn remove_slab_file(&mut self, path: &Path) {
        self.files.remove(path);
        let _ = fs::remove_file(path);
    }

    #[inline]
    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for EphemeralDiskDir {
    fn drop(&mut self) {
        for path in &self.files {
            let _ = fs::remove_file(path);
        }
        self.files.clear();
        let _ = fs::remove_dir_all(&self.dir);
    }
}

type DiskPrefetchJob = Box<dyn FnOnce() + Send>;

fn spawn_disk_prefetch(job: DiskPrefetchJob) {
    static JOBS: OnceLock<Option<mpsc::Sender<DiskPrefetchJob>>> = OnceLock::new();
    let sender = JOBS.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<DiskPrefetchJob>();
        let rx = Arc::new(Mutex::new(rx));
        let started = (0..DISK_PREFETCH_WORKERS)
            .filter(|i| {
                let rx = Arc::clone(&rx);
                std::thread::Builder::new()
                    .name(format!("kv-disk-prefetch-{i}"))
                    .spawn(move || loop {
                        let Ok(job) = rx.lock().unwrap_or_else(|e| e.into_inner()).recv() else {
                            return;
                        };
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    })
                    .is_ok()
            })
            .count();
        (started > 0).then_some(tx)
    });
    match sender {
        Some(tx) => {
            if let Err(mpsc::SendError(job)) = tx.send(job) {
                job();
            }
        }
        None => job(),
    }
}

// ============================================================================
// Per-Layer 3-Tier Backing & Rotating Double-Buffered Staging Ring
// ============================================================================

enum VramBacking {
    /// Native `Bf16` handles retained zero-copy in [`DeviceTensorStore`] (`DeviceDirect` eligible).
    Direct {
        k: DeviceTensorId,
        v: DeviceTensorId,
    },
    /// Compact encoded (`Fp8E4m3` or converted `Bf16`) handles in [`DeviceTensorStore`].
    Encoded {
        k_data: DeviceTensorId,
        v_data: DeviceTensorId,
        k_scales: Vec<f32>,
        v_scales: Vec<f32>,
    },
}

enum PinnedHostPayload {
    #[cfg(feature = "cuda")]
    CudaPinned(PinnedHostBuf),
    BudgetedHost {
        bytes: Vec<u8>,
        _reservation: varena::PinnedHostReservation,
    },
}

impl PinnedHostPayload {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(feature = "cuda")]
            Self::CudaPinned(buf) => buf.as_slice(),
            Self::BudgetedHost { bytes, .. } => bytes.as_slice(),
        }
    }
}

struct HostBacking {
    payload: PinnedHostPayload,
    k_len: usize,
    v_len: usize,
    k_scales: Vec<f32>,
    v_scales: Vec<f32>,
}

struct DiskBacking {
    path: PathBuf,
    expected_nonce: Option<[u8; GCM_NONCE_LEN]>,
}

enum LayerBacking {
    Vram(VramBacking),
    PinnedHost(HostBacking),
    Disk(DiskBacking),
}

struct LayerEntry {
    k_desc: TensorDesc,
    v_desc: TensorDesc,
    storage_dtype: KvStorageDType,
    scale_granularity: KvScaleGranularity,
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
            LayerBacking::Disk(_) => KvTier::Disk,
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

type DiskPrefetchResult = Result<(Vec<u8>, Vec<u8>, u64), ExecError>;

enum SlotPayload {
    Empty,
    PendingDisk {
        layer: usize,
        write_seq: u64,
        k_desc: TensorDesc,
        v_desc: TensorDesc,
        rx: mpsc::Receiver<DiskPrefetchResult>,
    },
    StagedCpu {
        layer: usize,
        write_seq: u64,
        k_desc: TensorDesc,
        v_desc: TensorDesc,
        k_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
        consumed_seq: Option<u64>,
    },
    #[cfg(feature = "cuda")]
    StagedCuda {
        layer: usize,
        write_seq: u64,
        k_desc: TensorDesc,
        v_desc: TensorDesc,
        k_len: usize,
        v_len: usize,
        consumed_seq: Option<u64>,
    },
}

struct StagingSlot {
    generation: u64,
    payload: SlotPayload,
    #[cfg(feature = "cuda")]
    cuda_buf: Option<DeviceBuf>,
    #[cfg(feature = "cuda")]
    cuda_pinned_stage: Option<PinnedHostBuf>,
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
            cuda_buf: None,
            #[cfg(feature = "cuda")]
            cuda_pinned_stage: None,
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
            SlotPayload::PendingDisk {
                layer, write_seq, ..
            } => StagingSlotState::Prefetching {
                layer: *layer,
                write_seq: *write_seq,
                generation: self.generation,
            },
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
            SlotPayload::StagedCuda {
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

    fn matches(&self, layer: usize, write_seq: u64) -> bool {
        match &self.payload {
            SlotPayload::Empty => false,
            SlotPayload::PendingDisk {
                layer: l,
                write_seq: s,
                ..
            }
            | SlotPayload::StagedCpu {
                layer: l,
                write_seq: s,
                ..
            } => *l == layer && *s == write_seq,
            #[cfg(feature = "cuda")]
            SlotPayload::StagedCuda {
                layer: l,
                write_seq: s,
                ..
            } => *l == layer && *s == write_seq,
        }
    }

    fn cached_layer(&self) -> Option<usize> {
        match &self.payload {
            SlotPayload::Empty => None,
            SlotPayload::PendingDisk { layer, .. } | SlotPayload::StagedCpu { layer, .. } => {
                Some(*layer)
            }
            #[cfg(feature = "cuda")]
            SlotPayload::StagedCuda { layer, .. } => Some(*layer),
        }
    }

    /// Synchronize any in-flight async I/O or CUDA `copy_stream` transfer and clear this slot.
    fn drain_and_clear(&mut self) {
        let prev = std::mem::replace(&mut self.payload, SlotPayload::Empty);
        if let SlotPayload::PendingDisk { rx, .. } = prev {
            let _ = rx.recv();
        }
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
            .position(|s| s.matches(layer, write_seq))
    }

    /// Pick a rotating slot without clobbering an unconsumed prefetched layer when an `Empty` or
    /// already-`Consumed` slot exists.
    fn pick_victim_slot(&mut self) -> usize {
        let n = self.slots.len();
        // 1. Prefer an Empty slot in round-robin order.
        for offset in 0..n {
            let idx = (self.next_rr + offset) % n;
            if matches!(self.slots[idx].payload, SlotPayload::Empty) {
                self.next_rr = (idx + 1) % n;
                return idx;
            }
        }
        // 2. Prefer the oldest already-Consumed slot (already handed to compute_stream behind `free_event`).
        let mut best_consumed: Option<(u64, usize)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            let seq = match &slot.payload {
                SlotPayload::StagedCpu {
                    consumed_seq: Some(seq),
                    ..
                } => Some(*seq),
                #[cfg(feature = "cuda")]
                SlotPayload::StagedCuda {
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
        // 3. Fallback (caller prefetched > staging_slots layers without reading): evict oldest round-robin slot.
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

    fn drain_all(&mut self) {
        for slot in &mut self.slots {
            slot.drain_and_clear();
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
        self.drain_all();
    }
}

// ============================================================================
// Execution Context & 3-Tier `TieredKvStore`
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
            cuda: engine.cuda_inner().ok(),
            vram_headroom_bytes,
        }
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
        if let Some(cuda) = self.cuda {
            let len = bytes.len();
            let alloc_len = if len == 0 { 0 } else { len.max(256) };
            let buf = DeviceBuf::alloc_on_stream(
                cuda.driver_arc(),
                cuda.device(),
                alloc_len,
                cuda.compute_stream(),
            )
            .map_err(|e| map_cuda_kv_err("kv_insert_cuda_alloc", alloc_len as u64, e))?;
            if len > 0 {
                buf.upload_sync(&bytes, cuda.compute_stream())
                    .map_err(|e| map_cuda_kv_err("kv_insert_cuda_h2d", len as u64, e))?;
            }
            return self.store.insert_cuda_device(desc, buf, len as u64);
        }
        self.store.insert_cpu_resident(desc, bytes)
    }
}

#[cfg(feature = "cuda")]
fn map_cuda_kv_err(location: &str, requested_bytes: u64, err: crate::Error) -> ExecError {
    match err {
        crate::Error::Cancelled => ExecError::Cancelled,
        crate::Error::OutOfMemory(msg) => ExecError::OutOfMemory {
            location: format!("{location}: {msg}"),
            requested_bytes,
            available_bytes: 0,
        },
        crate::Error::ForeignMemoryPressure {
            requested_bytes: req,
            available_driver_bytes,
            ..
        } => ExecError::OutOfMemory {
            location: location.to_owned(),
            requested_bytes: req as u64,
            available_bytes: available_driver_bytes as u64,
        },
        other => ExecError::Backend {
            context: location.to_owned(),
            detail: other.to_string(),
        },
    }
}

/// General-purpose 3-tier per-layer KV cache engine (`VRAM` → `PinnedHost` → ephemeral `Disk`).
pub struct TieredKvStore {
    cache_id: u64,
    config: KvCacheConfig,
    layers: Vec<Option<LayerEntry>>,
    layer_write_seqs: Vec<u64>,
    // Field drop order matters: drain `staging` (in-flight disk threads & CUDA events) BEFORE
    // dropping `layers` (`PinnedHostBuf`s) and BEFORE dropping `disk_dir` (`EphemeralDiskDir`)!
    staging: StagingSlotRing,
    disk_crypto: Option<DiskEncryptionState>,
    disk_dir: Option<EphemeralDiskDir>,
    vram_bytes: u64,
    host_bytes: u64,
    disk_bytes: u64,
    prefetch_hits: u64,
    prefetch_misses: u64,
    host_to_device_bytes: u64,
    disk_read_bytes: u64,
    disk_write_bytes: u64,
}

impl TieredKvStore {
    /// Create a new 3-tier KV cache store governed by `config`.
    pub fn new(mut config: KvCacheConfig) -> Result<Self, ExecError> {
        if config.num_layers == 0 {
            return Err(ExecError::InvalidTensorBinding {
                context: "TieredKvStore::new".to_owned(),
                detail: "num_layers must be >= 1".to_owned(),
            });
        }
        config.staging_slots = config.staging_slots.max(2);
        let cache_id = next_kv_cache_id();
        let disk_crypto = if config.encrypt_disk {
            Some(DiskEncryptionState::new(cache_id)?)
        } else {
            None
        };
        let num_layers = config.num_layers;
        let staging_slots = config.staging_slots;
        Ok(Self {
            cache_id,
            config,
            layers: (0..num_layers).map(|_| None).collect(),
            layer_write_seqs: vec![0; num_layers],
            staging: StagingSlotRing::new(staging_slots),
            disk_crypto,
            disk_dir: None,
            vram_bytes: 0,
            host_bytes: 0,
            disk_bytes: 0,
            prefetch_hits: 0,
            prefetch_misses: 0,
            host_to_device_bytes: 0,
            disk_read_bytes: 0,
            disk_write_bytes: 0,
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

    /// Active ephemeral disk directory path if any layer has spilled to Tier 2 `Disk`.
    #[inline]
    pub fn disk_dir_path(&self) -> Option<&Path> {
        self.disk_dir.as_ref().map(EphemeralDiskDir::path)
    }

    /// Disk file path for `layer` if `layer` currently resides in Tier 2 `Disk`.
    pub fn disk_layer_path(&self, layer: usize) -> Option<&Path> {
        let entry = self.layers.get(layer)?.as_ref()?;
        match &entry.backing {
            LayerBacking::Disk(d) => Some(d.path.as_path()),
            _ => None,
        }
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
                detail: format!(
                    "K and V descriptors must match: K={k_desc:?}, V={v_desc:?}"
                ),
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

    fn vram_room_allows(&self, ctx: &KvExecContext<'_>, layer: usize, needed: u64) -> (bool, u64) {
        let existing_vram = self.old_layer_tier_bytes(layer, KvTier::Vram);
        let projected_vram = self
            .vram_bytes
            .saturating_sub(existing_vram)
            .saturating_add(needed);

        let mut avail = u64::MAX;
        if let Some(cap) = self.config.vram_budget_bytes {
            let cap_avail = cap.saturating_sub(self.vram_bytes.saturating_sub(existing_vram));
            avail = avail.min(cap_avail);
            if projected_vram > cap {
                return (false, avail);
            }
        }
        if let Some(live) = ctx.live_vram_headroom() {
            let effective_live = live.saturating_add(existing_vram);
            avail = avail.min(effective_live);
            if needed > effective_live {
                return (false, avail);
            }
        }
        (true, avail)
    }

    fn host_budget_allows(&self, store: &DeviceTensorStore, layer: usize, needed: u64) -> (bool, u64) {
        let existing_host = self.old_layer_tier_bytes(layer, KvTier::PinnedHost);
        let projected_host = self
            .host_bytes
            .saturating_sub(existing_host)
            .saturating_add(needed);

        let mut avail = (store.host_ram_budget().remaining_bytes() as u64).saturating_add(existing_host);
        if let Some(cap) = self.config.host_budget_bytes {
            let cap_avail = cap.saturating_sub(self.host_bytes.saturating_sub(existing_host));
            avail = avail.min(cap_avail);
            if projected_host > cap {
                return (false, avail);
            }
        }
        (needed <= avail, avail)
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
                    VramBacking::Encoded { k_data, v_data, .. } => {
                        let _ = store.release_tensor(&k_data);
                        let _ = store.release_tensor(&v_data);
                    }
                }
            }
            LayerBacking::PinnedHost(_) => {
                self.host_bytes = self.host_bytes.saturating_sub(entry.stored_bytes);
            }
            LayerBacking::Disk(disk) => {
                self.disk_bytes = self.disk_bytes.saturating_sub(entry.stored_bytes);
                if let Some(dir) = &mut self.disk_dir {
                    dir.remove_slab_file(&disk.path);
                }
            }
        }
    }

    fn ensure_disk_dir(&mut self) -> Result<&mut EphemeralDiskDir, ExecError> {
        if self.disk_dir.is_none() {
            let created = EphemeralDiskDir::create(self.config.disk_dir.as_deref(), self.cache_id)?;
            self.disk_dir = Some(created);
        }
        Ok(self.disk_dir.as_mut().expect("initialized above"))
    }

    /// Write (or overwrite) `(k, v)` into `layer`, placing the slab in Tier 0 (`Vram`), Tier 1
    /// (`PinnedHost`), or Tier 2 (`Disk`) according to `config.policy` and live `varena` budgets.
    pub fn write_layer(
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
        let next_seq = self.layer_write_seqs[layer].saturating_add(1);

        // Compute exact stored byte requirement before touching any existing layer backing so
        // an impossible forced-tier allocation fails cleanly leaving the previous layer intact.
        let is_direct_vram_candidate =
            storage_dtype == KvStorageDType::Bf16 && k_desc.dtype == DType::Bf16;

        // Pre-encode only when needed (skipped on zero-copy Tier 0 native BF16 fast path!).
        let encoded_needed_for_vram = !is_direct_vram_candidate;
        let expected_vram_bytes = if is_direct_vram_candidate {
            logical_bytes
        } else {
            self.estimate_encoded_pair_bytes(&k_desc, &v_desc)
        };

        let (vram_ok, vram_avail) = self.vram_room_allows(ctx, layer, expected_vram_bytes);
        let try_vram = match self.config.policy {
            KvResidencyPolicy::ForceVram => {
                if !vram_ok {
                    return Err(ExecError::OutOfMemory {
                        location: format!("kv_cache_vram_tier(layer={layer})"),
                        requested_bytes: expected_vram_bytes,
                        available_bytes: vram_avail,
                    });
                }
                true
            }
            KvResidencyPolicy::Auto => vram_ok,
            KvResidencyPolicy::ForceHost | KvResidencyPolicy::ForceDisk => false,
        };

        if try_vram {
            let result = if !encoded_needed_for_vram {
                self.try_build_direct_vram_entry(
                    ctx,
                    k,
                    v,
                    &k_desc,
                    &v_desc,
                    logical_bytes,
                    next_seq,
                )
            } else {
                let k_raw = ctx.readback_bytes(k)?;
                let v_raw = ctx.readback_bytes(v)?;
                let (k_enc, v_enc) =
                    encode_kv_pair(&k_raw, &k_desc, &v_raw, &v_desc, storage_dtype, granularity)?;
                self.try_build_encoded_vram_entry(
                    ctx,
                    k_enc,
                    v_enc,
                    logical_bytes,
                    next_seq,
                )
            };
            match result {
                Ok(entry) => {
                    self.commit_layer_entry(ctx.store, layer, next_seq, entry);
                    return Ok(KvTier::Vram);
                }
                Err(err) if matches!(err, ExecError::OutOfMemory { .. })
                    && self.config.policy == KvResidencyPolicy::Auto =>
                {
                    // Live VRAM allocator refused despite estimate; fall through cleanly to Tier 1!
                }
                Err(err) => return Err(err),
            }
        }

        // Tier 1 (`PinnedHost`) or Tier 2 (`Disk`): materialize encoded K/V pair once.
        let k_raw = ctx.readback_bytes(k)?;
        let v_raw = ctx.readback_bytes(v)?;
        let (k_enc, v_enc) =
            encode_kv_pair(&k_raw, &k_desc, &v_raw, &v_desc, storage_dtype, granularity)?;
        let encoded_payload_bytes = k_enc.data.len().saturating_add(v_enc.data.len());
        let encoded_total_bytes = k_enc.stored_bytes().saturating_add(v_enc.stored_bytes()) as u64;

        let try_host = match self.config.policy {
            KvResidencyPolicy::ForceHost => {
                let (ok, avail) = self.host_budget_allows(ctx.store, layer, encoded_total_bytes);
                if !ok {
                    return Err(ExecError::OutOfMemory {
                        location: format!("kv_cache_pinned_host_tier(layer={layer})"),
                        requested_bytes: encoded_total_bytes,
                        available_bytes: avail,
                    });
                }
                true
            }
            KvResidencyPolicy::Auto => {
                let (ok, _) = self.host_budget_allows(ctx.store, layer, encoded_total_bytes);
                ok
            }
            KvResidencyPolicy::ForceDisk => false,
            KvResidencyPolicy::ForceVram => unreachable!("handled above"),
        };

        if try_host {
            // If overwriting an existing Tier 1 layer whose reservation occupies the headroom we
            // need for the replacement, verify the replacement fits and release old Tier 1 slot
            // right before reserving so overwriting a full-budget layer succeeds cleanly.
            let old_same_tier = self.layers[layer]
                .as_ref()
                .is_some_and(|e| e.tier() == KvTier::PinnedHost);
            if old_same_tier
                && ctx.store.host_ram_budget().remaining_bytes() < encoded_payload_bytes
            {
                self.staging.invalidate_layer(layer);
                if let Some(old) = self.layers[layer].take() {
                    self.release_layer_entry(ctx.store, old);
                }
            }

            if let Some(entry) = self.try_build_host_entry(
                ctx,
                &k_enc,
                &v_enc,
                logical_bytes,
                next_seq,
            )? {
                self.commit_layer_entry(ctx.store, layer, next_seq, entry);
                return Ok(KvTier::PinnedHost);
            }

            if self.config.policy == KvResidencyPolicy::ForceHost {
                return Err(ExecError::OutOfMemory {
                    location: format!("kv_cache_pinned_host_tier(layer={layer})"),
                    requested_bytes: encoded_total_bytes,
                    available_bytes: ctx.store.host_ram_budget().remaining_bytes() as u64,
                });
            }
        }

        // Tier 2 (`Disk`): ephemeral scratch file (+ optional AES-256-GCM encryption).
        if self.config.policy == KvResidencyPolicy::Auto && !self.config.allow_disk_spill {
            return Err(ExecError::OutOfMemory {
                location: format!("kv_cache_spill_disabled(layer={layer})"),
                requested_bytes: encoded_total_bytes,
                available_bytes: ctx.store.host_ram_budget().remaining_bytes() as u64,
            });
        }

        let entry = self.build_disk_entry(layer, next_seq, &k_enc, &v_enc, logical_bytes)?;
        self.commit_layer_entry(ctx.store, layer, next_seq, entry);
        Ok(KvTier::Disk)
    }

    /// Append `(k_new, v_new)` along `seq_axis` onto `layer` (or initialize `layer` if empty).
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
        let (k_prev_bytes, v_prev_bytes, k_prev_desc, v_prev_desc) =
            self.materialize_layer_bytes(ctx, layer)?;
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

        let k_merged_id = ctx.insert_bytes(k_merged_desc, k_merged_bytes)?;
        let v_merged_id = match ctx.insert_bytes(v_merged_desc, v_merged_bytes) {
            Ok(id) => id,
            Err(err) => {
                let _ = ctx.store.release_tensor(&k_merged_id);
                return Err(err);
            }
        };
        let write_res = self.write_layer(ctx, layer, &k_merged_id, &v_merged_id);
        let _ = ctx.store.release_tensor(&k_merged_id);
        let _ = ctx.store.release_tensor(&v_merged_id);
        write_res
    }

    /// Asynchronously prefetch `layer` into the next rotating VRAM staging slot (`>= 2` slots).
    ///
    /// - Tier 0 (`Vram`): instant no-op.
    /// - Tier 1 (`PinnedHost`): launches async `copy_stream` H2D into a rotating staging `DeviceBuf`
    ///   (or stages decoded bytes on CPU).
    /// - Tier 2 (`Disk`): dispatches background disk read + AES-256-GCM decrypt + FP8 dequant
    ///   onto the bounded prefetch worker pool.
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
        self.stage_layer_into_slot(ctx, layer, slot_idx, true)
    }

    /// Read `(K, V)` handles for `layer` in [`DeviceTensorStore`].
    ///
    /// - Tier 0 (`Vram` native `Bf16`): zero-copy handle retention (`DeviceDirect` compatible).
    /// - Tier 1 (`PinnedHost`) / Tier 2 (`Disk`): consumes any matching prefetched staging slot
    ///   (fencing `compute_stream` behind `copy_stream` on CUDA with zero host stall) or stages on
    ///   demand on a prefetch miss.
    pub fn read_layer(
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
                VramBacking::Encoded {
                    k_data,
                    v_data,
                    k_scales,
                    v_scales,
                } => {
                    let k_enc_bytes = ctx.readback_bytes(k_data)?;
                    let v_enc_bytes = ctx.readback_bytes(v_data)?;
                    let k_bytes = decode_kv_payload(
                        entry.storage_dtype,
                        entry.scale_granularity,
                        &k_enc_bytes,
                        k_scales,
                        &entry.k_desc,
                    )?;
                    let v_bytes = decode_kv_payload(
                        entry.storage_dtype,
                        entry.scale_granularity,
                        &v_enc_bytes,
                        v_scales,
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

        // Tier 1 (`PinnedHost`) or Tier 2 (`Disk`): check double-buffered rotating staging ring.
        let write_seq = entry.write_seq;
        let slot_idx = if let Some(hit_idx) = self.staging.find_matching(layer, write_seq) {
            self.prefetch_hits = self.prefetch_hits.saturating_add(1);
            hit_idx
        } else {
            self.prefetch_misses = self.prefetch_misses.saturating_add(1);
            let victim = self.staging.pick_victim_slot();
            self.stage_layer_into_slot(ctx, layer, victim, false)?;
            victim
        };

        self.consume_staged_slot(ctx, slot_idx)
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

    /// Clear a single layer, freeing its VRAM, pinned host RAM, or ephemeral disk slab immediately.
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

    /// Clear every layer and drain all staging slots, reclaiming all VRAM, host RAM, and disk files.
    pub fn clear(&mut self, store: &mut DeviceTensorStore) {
        self.staging.drain_all();
        for slot in 0..self.layers.len() {
            if let Some(old) = self.layers[slot].take() {
                self.release_layer_entry(store, old);
            }
        }
    }

    /// Release all handles, drain all async prefetch state, and delete ephemeral disk files.
    pub fn release_all(&mut self, store: &mut DeviceTensorStore) {
        self.clear(store);
        self.disk_dir = None;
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
            disk_bytes: self.disk_bytes,
            prefetch_hits: self.prefetch_hits,
            prefetch_misses: self.prefetch_misses,
            host_to_device_bytes: self.host_to_device_bytes,
            disk_read_bytes: self.disk_read_bytes,
            disk_write_bytes: self.disk_write_bytes,
            staging_slot_count: self.staging.slots.len(),
            ..KvCacheStats::default()
        };
        for entry in self.layers.iter().flatten() {
            s.populated_layers += 1;
            match entry.tier() {
                KvTier::Vram => s.vram_layers += 1,
                KvTier::PinnedHost => s.host_layers += 1,
                KvTier::Disk => s.disk_layers += 1,
            }
        }
        s
    }

    // ------------------------------------------------------------------------
    // Internal Tier Helpers
    // ------------------------------------------------------------------------

    fn estimate_encoded_pair_bytes(&self, k_desc: &TensorDesc, v_desc: &TensorDesc) -> u64 {
        let k_elems = k_desc.numel().unwrap_or(0) as u64;
        let v_elems = v_desc.numel().unwrap_or(0) as u64;
        match self.config.storage_dtype {
            KvStorageDType::Bf16 => (k_elems + v_elems).saturating_mul(2),
            KvStorageDType::Fp8E4m3 => {
                let (ks, _, _, _) = fp8_scale_layout(&k_desc.shape, self.config.scale_granularity);
                let (vs, _, _, _) = fp8_scale_layout(&v_desc.shape, self.config.scale_granularity);
                k_elems
                    .saturating_add(v_elems)
                    .saturating_add(((ks + vs) as u64).saturating_mul(4))
            }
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
            stored_bytes: logical_bytes,
            logical_bytes,
            write_seq,
            backing: LayerBacking::Vram(VramBacking::Direct {
                k: k.clone(),
                v: v.clone(),
            }),
        })
    }

    fn try_build_encoded_vram_entry(
        &self,
        ctx: &mut KvExecContext<'_>,
        k_enc: KvEncodedTensor,
        v_enc: KvEncodedTensor,
        logical_bytes: u64,
        write_seq: u64,
    ) -> Result<LayerEntry, ExecError> {
        let stored_dtype = match self.config.storage_dtype {
            KvStorageDType::Bf16 => DType::Bf16,
            KvStorageDType::Fp8E4m3 => DType::Fp8E4m3,
        };
        let k_stored_desc = TensorDesc::contiguous(k_enc.desc.shape.clone(), stored_dtype);
        let v_stored_desc = TensorDesc::contiguous(v_enc.desc.shape.clone(), stored_dtype);
        let stored_bytes = k_enc.stored_bytes().saturating_add(v_enc.stored_bytes()) as u64;
        let k_id = ctx.insert_bytes(k_stored_desc, k_enc.data)?;
        let v_id = match ctx.insert_bytes(v_stored_desc, v_enc.data) {
            Ok(id) => id,
            Err(err) => {
                let _ = ctx.store.release_tensor(&k_id);
                return Err(err);
            }
        };
        Ok(LayerEntry {
            k_desc: k_enc.desc,
            v_desc: v_enc.desc,
            storage_dtype: self.config.storage_dtype,
            scale_granularity: self.config.scale_granularity,
            stored_bytes,
            logical_bytes,
            write_seq,
            backing: LayerBacking::Vram(VramBacking::Encoded {
                k_data: k_id,
                v_data: v_id,
                k_scales: k_enc.scales,
                v_scales: v_enc.scales,
            }),
        })
    }

    fn try_build_host_entry(
        &self,
        ctx: &KvExecContext<'_>,
        k_enc: &KvEncodedTensor,
        v_enc: &KvEncodedTensor,
        logical_bytes: u64,
        write_seq: u64,
    ) -> Result<Option<LayerEntry>, ExecError> {
        let k_len = k_enc.data.len();
        let v_len = v_enc.data.len();
        let packed_len = k_len.saturating_add(v_len);
        let stored_bytes = k_enc.stored_bytes().saturating_add(v_enc.stored_bytes()) as u64;

        let payload = {
            #[cfg(feature = "cuda")]
            let cuda_pinned = if let Some(cuda) = ctx.cuda
                && ctx.store.uses_live_host_admission()
                && packed_len > 0
            {
                if let Ok(Some(mut pinned)) = PinnedHostBuf::try_alloc_zeroed_budgeted(
                    cuda.driver_arc(),
                    packed_len,
                    ctx.store.host_ram_budget(),
                ) {
                    let slice = pinned.as_mut_slice();
                    slice[..k_len].copy_from_slice(&k_enc.data);
                    slice[k_len..packed_len].copy_from_slice(&v_enc.data);
                    Some(PinnedHostPayload::CudaPinned(pinned))
                } else {
                    None
                }
            } else {
                None
            };
            #[cfg(not(feature = "cuda"))]
            let cuda_pinned: Option<PinnedHostPayload> = None;

            if let Some(p) = cuda_pinned {
                p
            } else {
                let Some((reservation, _host_pin)) = ctx.store.reserve_kv_host_budget(packed_len)
                else {
                    return Ok(None);
                };
                let mut bytes = Vec::with_capacity(packed_len);
                bytes.extend_from_slice(&k_enc.data);
                bytes.extend_from_slice(&v_enc.data);
                PinnedHostPayload::BudgetedHost {
                    bytes,
                    _reservation: reservation,
                }
            }
        };

        Ok(Some(LayerEntry {
            k_desc: k_enc.desc.clone(),
            v_desc: v_enc.desc.clone(),
            storage_dtype: self.config.storage_dtype,
            scale_granularity: self.config.scale_granularity,
            stored_bytes,
            logical_bytes,
            write_seq,
            backing: LayerBacking::PinnedHost(HostBacking {
                payload,
                k_len,
                v_len,
                k_scales: k_enc.scales.clone(),
                v_scales: v_enc.scales.clone(),
            }),
        }))
    }

    fn build_disk_entry(
        &mut self,
        layer: usize,
        write_seq: u64,
        k_enc: &KvEncodedTensor,
        v_enc: &KvEncodedTensor,
        logical_bytes: u64,
    ) -> Result<LayerEntry, ExecError> {
        let mut buf = serialize_plain_slab(
            self.config.storage_dtype,
            self.config.scale_granularity,
            k_enc,
            v_enc,
        );
        let (on_disk_bytes, expected_nonce) = if let Some(crypto) = self.disk_crypto.as_mut() {
            let nonce = crypto.next_nonce()?;
            let aad = build_disk_aad(crypto.cache_id, layer, write_seq);
            crypto
                .key
                .seal_in_place_append_tag(
                    Nonce::assume_unique_for_key(nonce),
                    Aad::from(&aad),
                    &mut buf,
                )
                .map_err(|_| ExecError::Backend {
                    context: "kv_disk_encrypt".to_owned(),
                    detail: format!("AES-256-GCM seal failed for layer {layer}"),
                })?;
            let mut env = Vec::with_capacity(DISK_ENC_MAGIC.len() + GCM_NONCE_LEN + buf.len());
            env.extend_from_slice(&DISK_ENC_MAGIC);
            env.extend_from_slice(&nonce);
            env.extend_from_slice(&buf);
            (env, Some(nonce))
        } else {
            (buf, None)
        };

        let file_bytes = on_disk_bytes.len() as u64;
        let path = self
            .ensure_disk_dir()?
            .write_slab_file(layer, write_seq, &on_disk_bytes)?;
        self.disk_write_bytes = self.disk_write_bytes.saturating_add(file_bytes);

        Ok(LayerEntry {
            k_desc: k_enc.desc.clone(),
            v_desc: v_enc.desc.clone(),
            storage_dtype: self.config.storage_dtype,
            scale_granularity: self.config.scale_granularity,
            stored_bytes: file_bytes,
            logical_bytes,
            write_seq,
            backing: LayerBacking::Disk(DiskBacking {
                path,
                expected_nonce,
            }),
        })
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
        match entry.tier() {
            KvTier::Vram => self.vram_bytes = self.vram_bytes.saturating_add(entry.stored_bytes),
            KvTier::PinnedHost => {
                self.host_bytes = self.host_bytes.saturating_add(entry.stored_bytes)
            }
            KvTier::Disk => self.disk_bytes = self.disk_bytes.saturating_add(entry.stored_bytes),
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
            LayerBacking::Vram(VramBacking::Encoded {
                k_data,
                v_data,
                k_scales,
                v_scales,
            }) => {
                let k_raw = ctx.readback_bytes(k_data)?;
                let v_raw = ctx.readback_bytes(v_data)?;
                let k = decode_kv_payload(
                    entry.storage_dtype,
                    entry.scale_granularity,
                    &k_raw,
                    k_scales,
                    &k_desc,
                )?;
                let v = decode_kv_payload(
                    entry.storage_dtype,
                    entry.scale_granularity,
                    &v_raw,
                    v_scales,
                    &v_desc,
                )?;
                Ok((k, v, k_desc, v_desc))
            }
            LayerBacking::PinnedHost(host) => {
                let packed = host.payload.as_slice();
                let k = decode_kv_payload(
                    entry.storage_dtype,
                    entry.scale_granularity,
                    &packed[..host.k_len],
                    &host.k_scales,
                    &k_desc,
                )?;
                let v = decode_kv_payload(
                    entry.storage_dtype,
                    entry.scale_granularity,
                    &packed[host.k_len..host.k_len + host.v_len],
                    &host.v_scales,
                    &v_desc,
                )?;
                Ok((k, v, k_desc, v_desc))
            }
            LayerBacking::Disk(disk) => {
                let encryption = match (&self.disk_crypto, disk.expected_nonce) {
                    (Some(c), Some(n)) => Some((Arc::clone(&c.key), n)),
                    _ => None,
                };
                let (k, v, read_bytes) = read_and_decode_disk_slab(
                    &disk.path,
                    self.cache_id,
                    layer,
                    entry.write_seq,
                    entry.storage_dtype,
                    entry.scale_granularity,
                    &k_desc,
                    &v_desc,
                    encryption,
                )?;
                self.disk_read_bytes = self.disk_read_bytes.saturating_add(read_bytes);
                Ok((k, v, k_desc, v_desc))
            }
        }
    }

    fn stage_layer_into_slot(
        &mut self,
        ctx: &KvExecContext<'_>,
        layer: usize,
        slot_idx: usize,
        allow_async_disk: bool,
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

        // Drain any prior in-flight disk prefetch on this slot (on CUDA, keep `free_event` intact
        // so `copy_stream` can wait on it without host-stalling!).
        {
            let slot = &mut self.staging.slots[slot_idx];
            let prev = std::mem::replace(&mut slot.payload, SlotPayload::Empty);
            if let SlotPayload::PendingDisk { rx, .. } = prev {
                let _ = rx.recv();
            }
            slot.generation = slot.generation.saturating_add(1);
        }

        match &entry.backing {
            LayerBacking::PinnedHost(host) => {
                #[cfg(feature = "cuda")]
                if let Some(cuda) = ctx.cuda {
                    let k_len = k_desc.byte_len().unwrap_or(0) as usize;
                    let v_len = v_desc.byte_len().unwrap_or(0) as usize;
                    let total_len = k_len.saturating_add(v_len);
                    let slot = &mut self.staging.slots[slot_idx];
                    let copy_stream = cuda.copy_stream();
                    if slot.ready_event.is_none() {
                        slot.ready_event = Some(
                            SyncEvent::new(cuda.driver_arc(), cuda.context_handle())
                                .map_err(|e| map_cuda_kv_err("kv_stage_ready_event", 0, e))?,
                        );
                    }
                    if slot.free_event.is_none() {
                        slot.free_event = Some(
                            SyncEvent::new(cuda.driver_arc(), cuda.context_handle())
                                .map_err(|e| map_cuda_kv_err("kv_stage_free_event", 0, e))?,
                        );
                    }
                    // Order copy_stream behind compute_stream's prior read of this slot (zero host stall).
                    if slot.free_event_recorded
                        && let Some(free_ev) = &slot.free_event
                    {
                        free_ev
                            .wait_on(copy_stream)
                            .map_err(|e| map_cuda_kv_err("kv_stage_wait_free", 0, e))?;
                        slot.free_event_recorded = false;
                    }
                    // Ensure rotating staging DeviceBuf is sized to hold `[K | V]`.
                    let need_alloc = slot
                        .cuda_buf
                        .as_ref()
                        .is_none_or(|b| b.bytes() < total_len);
                    if need_alloc && total_len > 0 {
                        // Drain previous slot DMA before dropping old DeviceBuf.
                        if let Some(ev) = &slot.ready_event {
                            let _ = ev.synchronize();
                        }
                        slot.cuda_buf = Some(
                            DeviceBuf::alloc_on_stream(
                                cuda.driver_arc(),
                                cuda.device(),
                                total_len.max(256),
                                copy_stream,
                            )
                            .map_err(|e| {
                                map_cuda_kv_err("kv_stage_device_alloc", total_len as u64, e)
                            })?,
                        );
                    }

                    // Fast path: native BF16 directly in `CudaPinned` -> ONE zero-copy async H2D!
                    let direct_pinned = storage_dtype == KvStorageDType::Bf16
                        && k_desc.dtype == DType::Bf16
                        && matches!(host.payload, PinnedHostPayload::CudaPinned(_));
                    if direct_pinned
                        && let (Some(dst_buf), PinnedHostPayload::CudaPinned(src_pinned)) =
                            (slot.cuda_buf.as_ref(), &host.payload)
                    {
                        dst_buf
                            .upload_at_from_pinned_async(0, src_pinned, 0, total_len, copy_stream)
                            .map_err(|e| {
                                map_cuda_kv_err("kv_stage_h2d_async", total_len as u64, e)
                            })?;
                        if let Some(ready_ev) = &slot.ready_event {
                            ready_ev
                                .record(copy_stream)
                                .map_err(|e| map_cuda_kv_err("kv_stage_ready_rec", 0, e))?;
                        }
                        self.host_to_device_bytes =
                            self.host_to_device_bytes.saturating_add(total_len as u64);
                        slot.payload = SlotPayload::StagedCuda {
                            layer,
                            write_seq,
                            k_desc,
                            v_desc,
                            k_len,
                            v_len,
                            consumed_seq: None,
                        };
                        return Ok(());
                    }

                    // Decoded path (FP8 dequant or non-pinned host backing): decode into pinned
                    // staging buffer and launch async H2D on copy_stream!
                    let packed = host.payload.as_slice();
                    let k_bytes = decode_kv_payload(
                        storage_dtype,
                        granularity,
                        &packed[..host.k_len],
                        &host.k_scales,
                        &k_desc,
                    )?;
                    let v_bytes = decode_kv_payload(
                        storage_dtype,
                        granularity,
                        &packed[host.k_len..host.k_len + host.v_len],
                        &host.v_scales,
                        &v_desc,
                    )?;
                    if let Some(dst_buf) = slot.cuda_buf.as_ref() {
                        // Reuse or allocate slot-local pinned staging buf when budget allows.
                        if slot
                            .cuda_pinned_stage
                            .as_ref()
                            .is_none_or(|b| b.len() < total_len)
                            && total_len > 0
                        {
                            if let Some(ev) = &slot.ready_event {
                                let _ = ev.synchronize();
                            }
                            slot.cuda_pinned_stage = PinnedHostBuf::try_alloc_zeroed_budgeted(
                                cuda.driver_arc(),
                                total_len,
                                ctx.store.host_ram_budget(),
                            )
                            .ok()
                            .flatten();
                        }
                        if let Some(pinned_stage) = slot.cuda_pinned_stage.as_mut() {
                            // Synchronize previous copy on this slot before overwriting its pinned stage.
                            if let Some(ev) = &slot.ready_event {
                                ev.synchronize()
                                    .map_err(|e| map_cuda_kv_err("kv_stage_sync_pinned", 0, e))?;
                            }
                            let dst_slice = pinned_stage.as_mut_slice();
                            dst_slice[..k_len].copy_from_slice(&k_bytes);
                            dst_slice[k_len..total_len].copy_from_slice(&v_bytes);
                            dst_buf
                                .upload_at_from_pinned_async(
                                    0,
                                    pinned_stage,
                                    0,
                                    total_len,
                                    copy_stream,
                                )
                                .map_err(|e| {
                                    map_cuda_kv_err("kv_stage_h2d_decoded", total_len as u64, e)
                                })?;
                        } else {
                            dst_buf
                                .upload_at_sync(0, &k_bytes, copy_stream)
                                .map_err(|e| {
                                    map_cuda_kv_err("kv_stage_h2d_k_sync", k_len as u64, e)
                                })?;
                            dst_buf
                                .upload_at_sync(k_len, &v_bytes, copy_stream)
                                .map_err(|e| {
                                    map_cuda_kv_err("kv_stage_h2d_v_sync", v_len as u64, e)
                                })?;
                        }
                        if let Some(ready_ev) = &slot.ready_event {
                            ready_ev
                                .record(copy_stream)
                                .map_err(|e| map_cuda_kv_err("kv_stage_ready_rec", 0, e))?;
                        }
                    }
                    self.host_to_device_bytes =
                        self.host_to_device_bytes.saturating_add(total_len as u64);
                    slot.payload = SlotPayload::StagedCuda {
                        layer,
                        write_seq,
                        k_desc,
                        v_desc,
                        k_len,
                        v_len,
                        consumed_seq: None,
                    };
                    return Ok(());
                }

                // CPU path: decode K and V into rotating staging slot.
                let packed = host.payload.as_slice();
                let k_bytes = decode_kv_payload(
                    storage_dtype,
                    granularity,
                    &packed[..host.k_len],
                    &host.k_scales,
                    &k_desc,
                )?;
                let v_bytes = decode_kv_payload(
                    storage_dtype,
                    granularity,
                    &packed[host.k_len..host.k_len + host.v_len],
                    &host.v_scales,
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
                    k_bytes,
                    v_bytes,
                    consumed_seq: None,
                };
                Ok(())
            }
            LayerBacking::Disk(disk) => {
                let path = disk.path.clone();
                let cache_id = self.cache_id;
                let encryption = match (&self.disk_crypto, disk.expected_nonce) {
                    (Some(c), Some(n)) => Some((Arc::clone(&c.key), n)),
                    _ => None,
                };
                if allow_async_disk {
                    let (tx, rx) = mpsc::sync_channel(1);
                    let k_desc_bg = k_desc.clone();
                    let v_desc_bg = v_desc.clone();
                    spawn_disk_prefetch(Box::new(move || {
                        let res = read_and_decode_disk_slab(
                            &path,
                            cache_id,
                            layer,
                            write_seq,
                            storage_dtype,
                            granularity,
                            &k_desc_bg,
                            &v_desc_bg,
                            encryption,
                        );
                        let _ = tx.send(res);
                    }));
                    self.staging.slots[slot_idx].payload = SlotPayload::PendingDisk {
                        layer,
                        write_seq,
                        k_desc,
                        v_desc,
                        rx,
                    };
                    Ok(())
                } else {
                    let (k_bytes, v_bytes, read_bytes) = read_and_decode_disk_slab(
                        &path,
                        cache_id,
                        layer,
                        write_seq,
                        storage_dtype,
                        granularity,
                        &k_desc,
                        &v_desc,
                        encryption,
                    )?;
                    self.disk_read_bytes = self.disk_read_bytes.saturating_add(read_bytes);
                    self.host_to_device_bytes = self
                        .host_to_device_bytes
                        .saturating_add((k_bytes.len() + v_bytes.len()) as u64);
                    self.staging.slots[slot_idx].payload = SlotPayload::StagedCpu {
                        layer,
                        write_seq,
                        k_desc,
                        v_desc,
                        k_bytes,
                        v_bytes,
                        consumed_seq: None,
                    };
                    Ok(())
                }
            }
            LayerBacking::Vram(_) => Ok(()),
        }
    }

    fn consume_staged_slot(
        &mut self,
        ctx: &mut KvExecContext<'_>,
        slot_idx: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), ExecError> {
        // Resolve any in-flight background disk read first.
        let pending_disk = matches!(
            self.staging.slots[slot_idx].payload,
            SlotPayload::PendingDisk { .. }
        );
        if pending_disk {
            let SlotPayload::PendingDisk {
                layer,
                write_seq,
                k_desc,
                v_desc,
                rx,
            } = std::mem::replace(&mut self.staging.slots[slot_idx].payload, SlotPayload::Empty)
            else {
                unreachable!()
            };
            let (k_bytes, v_bytes, read_bytes) = rx.recv().map_err(|_| ExecError::ValueLost {
                tensor_id: layer as u64,
                handle_generation: write_seq,
                live_generation: write_seq,
                reason: "disk KV prefetch worker disconnected unexpectedly".to_owned(),
            })??;
            self.disk_read_bytes = self.disk_read_bytes.saturating_add(read_bytes);
            self.host_to_device_bytes = self
                .host_to_device_bytes
                .saturating_add((k_bytes.len() + v_bytes.len()) as u64);
            self.staging.slots[slot_idx].payload = SlotPayload::StagedCpu {
                layer,
                write_seq,
                k_desc,
                v_desc,
                k_bytes,
                v_bytes,
                consumed_seq: None,
            };
        }

        let cseq = self.staging.next_consumed_seq();
        let slot = &mut self.staging.slots[slot_idx];
        match &mut slot.payload {
            SlotPayload::StagedCpu {
                k_desc,
                v_desc,
                k_bytes,
                v_bytes,
                consumed_seq,
                ..
            } => {
                *consumed_seq = Some(cseq);
                let kd = k_desc.clone();
                let vd = v_desc.clone();
                let kb = k_bytes.clone();
                let vb = v_bytes.clone();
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
            SlotPayload::StagedCuda {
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
                    context: "kv_consume_staged_cuda".to_owned(),
                    detail: "CUDA staging slot consumed without active CUDA engine".to_owned(),
                })?;
                let compute_stream = cuda.compute_stream();
                if let Some(ready_ev) = &slot.ready_event {
                    ready_ev
                        .wait_on(compute_stream)
                        .map_err(|e| map_cuda_kv_err("kv_consume_wait_ready", 0, e))?;
                }
                let k_alloc = if kl == 0 { 0 } else { kl.max(256) };
                let v_alloc = if vl == 0 { 0 } else { vl.max(256) };
                let k_buf = DeviceBuf::alloc_on_stream(
                    cuda.driver_arc(),
                    cuda.device(),
                    k_alloc,
                    compute_stream,
                )
                .map_err(|e| map_cuda_kv_err("kv_consume_alloc_k", k_alloc as u64, e))?;
                let v_buf = DeviceBuf::alloc_on_stream(
                    cuda.driver_arc(),
                    cuda.device(),
                    v_alloc,
                    compute_stream,
                )
                .map_err(|e| map_cuda_kv_err("kv_consume_alloc_v", v_alloc as u64, e))?;
                if let Some(src_buf) = &slot.cuda_buf {
                    if kl > 0 {
                        cuda.dtod_async(k_buf.ptr(), src_buf.ptr(), kl)
                            .map_err(|e| map_cuda_kv_err("kv_consume_dtod_k", kl as u64, e))?;
                    }
                    if vl > 0 {
                        cuda.dtod_async(v_buf.ptr(), src_buf.ptr() + (kl as u64), vl)
                            .map_err(|e| map_cuda_kv_err("kv_consume_dtod_v", vl as u64, e))?;
                    }
                }
                if let Some(free_ev) = &slot.free_event {
                    free_ev
                        .record(compute_stream)
                        .map_err(|e| map_cuda_kv_err("kv_consume_record_free", 0, e))?;
                    slot.free_event_recorded = true;
                }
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
            SlotPayload::Empty | SlotPayload::PendingDisk { .. } => Err(ExecError::Backend {
                context: "kv_consume_staged_slot".to_owned(),
                detail: "staging slot was unexpectedly empty".to_owned(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::pipeline::{decode_f32_slice, encode_f32_slice};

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

    #[test]
    fn all_three_tiers_round_trip_bf16_exact_and_encrypted_disk_cleanup() {
        let policies = [
            (KvResidencyPolicy::ForceVram, false, KvTier::Vram),
            (KvResidencyPolicy::ForceHost, false, KvTier::PinnedHost),
            (KvResidencyPolicy::ForceDisk, false, KvTier::Disk),
            (KvResidencyPolicy::ForceDisk, true, KvTier::Disk),
        ];

        for (policy, encrypt_disk, expected_tier) in policies {
            let tmp = tempfile::tempdir().unwrap();
            let budget = varena::PinnedHostBudget::with_limit(16 * 1024 * 1024);
            let mut store = DeviceTensorStore::with_host_ram_budget(None, Arc::clone(&budget));
            let cfg = KvCacheConfig::new(4)
                .with_policy(policy)
                .with_encrypt_disk(encrypt_disk)
                .with_disk_dir(tmp.path());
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

            let disk_dir_snapshot = kv.disk_dir_path().map(Path::to_path_buf);
            if expected_tier == KvTier::Disk {
                let d = disk_dir_snapshot.as_ref().expect("disk dir created");
                assert!(d.exists());
            } else {
                assert!(disk_dir_snapshot.is_none());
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

            // Dropping the store releases host budget & deletes ephemeral disk scratch directory.
            kv.release_all(&mut store);
            drop(kv);
            assert_eq!(budget.used_bytes(), 0);
            if let Some(d) = disk_dir_snapshot {
                assert!(!d.exists(), "ephemeral disk dir must be deleted on Drop");
            }
        }
    }

    #[test]
    fn encrypted_disk_tamper_detection_and_panic_drop_cleanup() {
        let tmp = tempfile::tempdir().unwrap();
        let mut store = DeviceTensorStore::new();
        let cfg = KvCacheConfig::new(2)
            .with_policy(KvResidencyPolicy::ForceDisk)
            .with_encrypt_disk(true)
            .with_disk_dir(tmp.path());
        let mut kv = TieredKvStore::new(cfg).unwrap();

        let (k0, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 10, 1.0);
        let (v0, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 11, 1.0);
        let (k1, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 12, 1.0);
        let (v1, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], 13, 1.0);
        kv.write_layer(&mut KvExecContext::cpu(&mut store), 0, &k0, &v0)
            .unwrap();
        kv.write_layer(&mut KvExecContext::cpu(&mut store), 1, &k1, &v1)
            .unwrap();

        let p0 = kv.disk_layer_path(0).unwrap().to_path_buf();
        let p1 = kv.disk_layer_path(1).unwrap().to_path_buf();
        let orig0 = fs::read(&p0).unwrap();
        let orig1 = fs::read(&p1).unwrap();

        // 1. Flip a byte inside the ciphertext -> AES-256-GCM tag must fail loudly with ValueLost!
        let mut flipped = orig0.clone();
        let mid = flipped.len() / 2;
        flipped[mid] ^= 0x01;
        fs::write(&p0, &flipped).unwrap();
        let err = kv
            .read_layer(&mut KvExecContext::cpu(&mut store), 0)
            .unwrap_err();
        assert!(
            matches!(err, ExecError::ValueLost { .. }),
            "ciphertext bitflip must fail loudly with ValueLost, got {err:?}"
        );

        // 2. Flip a byte in the auth tag -> ValueLost!
        let mut flipped_tag = orig0.clone();
        let last = flipped_tag.len() - 1;
        flipped_tag[last] ^= 0x80;
        fs::write(&p0, &flipped_tag).unwrap();
        assert!(matches!(
            kv.read_layer(&mut KvExecContext::cpu(&mut store), 0),
            Err(ExecError::ValueLost { .. })
        ));

        // 3. Swap layer 1's valid ciphertext into layer 0's file -> nonce + AAD mismatch -> ValueLost!
        fs::write(&p0, &orig1).unwrap();
        assert!(matches!(
            kv.read_layer(&mut KvExecContext::cpu(&mut store), 0),
            Err(ExecError::ValueLost { .. })
        ));

        // 4. Truncate file -> ValueLost!
        fs::write(&p0, &orig0[..10]).unwrap();
        assert!(matches!(
            kv.read_layer(&mut KvExecContext::cpu(&mut store), 0),
            Err(ExecError::ValueLost { .. })
        ));

        // Restore valid layer 0 and verify Drop during a panic unwind still deletes the directory!
        fs::write(&p0, &orig0).unwrap();
        let dir_path = kv.disk_dir_path().unwrap().to_path_buf();
        assert!(dir_path.exists());

        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = kv;
            panic!("simulated request crash");
        }));
        assert!(unwind.is_err());
        assert!(
            !dir_path.exists(),
            "ephemeral disk dir MUST be cleaned up even on panic unwind"
        );
    }

    #[test]
    fn fp8_e4m3_quantization_halves_footprint_and_preserves_per_head_accuracy() {
        let desc = TensorDesc::contiguous(vec![1, 32, 4, 16], DType::Bf16);
        let numel = desc.numel().unwrap();
        // Give head 0 an extreme dynamic-range outlier (5000.0 vs 0.01 = 500,000x, exceeding
        // E4M3FN's 230,000x single-scale normal+subnormal span) to prove PerHead isolates
        // outlier heads from subnormal underflow!
        let mut vals = Vec::with_capacity(numel);
        for s in 0..32 {
            for h in 0..4 {
                let amp = if h == 0 { 5000.0_f32 } else { 0.01_f32 };
                for d in 0..16 {
                    let phase = ((s * 17 + h * 31 + d * 7) as f32 * 0.13).sin();
                    vals.push(bf16_bits_to_f32(f32_to_bf16_bits(phase * amp)));
                }
            }
        }
        let bf16_bytes = encode_f32_slice(&vals, DType::Bf16).unwrap();

        let enc_head =
            quantize_kv_to_fp8_e4m3(&bf16_bytes, &desc, KvScaleGranularity::PerHead).unwrap();
        let enc_tensor =
            quantize_kv_to_fp8_e4m3(&bf16_bytes, &desc, KvScaleGranularity::PerTensor).unwrap();

        // Data footprint is literally 50% of BF16 (1 B/elem vs 2 B/elem).
        assert_eq!(enc_head.data.len() * 2, bf16_bytes.len());
        assert_eq!(enc_head.scales.len(), 4);
        assert_eq!(enc_tensor.scales.len(), 1);

        let dec_head =
            decode_f32_slice(&dequantize_kv_from_fp8_e4m3(&enc_head).unwrap(), DType::Bf16)
                .unwrap();
        let dec_tensor =
            decode_f32_slice(&dequantize_kv_from_fp8_e4m3(&enc_tensor).unwrap(), DType::Bf16)
                .unwrap();

        // Check relative RMSE on small heads (1..3): PerHead must stay < 3% while PerTensor suffers.
        fn rel_rmse(vals: &[f32], pred: &[f32], head_filter: impl Fn(usize) -> bool) -> f64 {
            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for (i, (&p, &r)) in pred.iter().zip(vals.iter()).enumerate() {
                let h = (i / 16) % 4;
                if head_filter(h) {
                    let d = f64::from(p) - f64::from(r);
                    err_sq += d * d;
                    ref_sq += f64::from(r) * f64::from(r);
                }
            }
            (err_sq / ref_sq).sqrt()
        }

        let head_rmse_all = rel_rmse(&vals, &dec_head, |_| true);
        let head_rmse_small = rel_rmse(&vals, &dec_head, |h| h > 0);
        let tensor_rmse_small = rel_rmse(&vals, &dec_tensor, |h| h > 0);
        assert!(
            head_rmse_all < 0.04,
            "PerHead FP8 E4M3 overall rel RMSE too high: {head_rmse_all}"
        );
        assert!(
            head_rmse_small < 0.04,
            "PerHead FP8 E4M3 small-head rel RMSE too high: {head_rmse_small}"
        );
        assert!(
            head_rmse_small * 5.0 < tensor_rmse_small,
            "PerHead ({head_rmse_small}) should isolate 100x outlier head far better than PerTensor ({tensor_rmse_small})"
        );

        // Edge case: all-zero tensor round-trips cleanly to exact zeros with unit scale.
        let zeros = vec![0u8; bf16_bytes.len()];
        let enc_z = quantize_kv_to_fp8_e4m3(&zeros, &desc, KvScaleGranularity::PerHead).unwrap();
        assert!(enc_z.scales.iter().all(|&s| s == 1.0));
        let dec_z = dequantize_kv_from_fp8_e4m3(&enc_z).unwrap();
        assert_eq!(dec_z, zeros);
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
        assert!(max_err < 0.25, "overwritten layer must reflect new values, max_err={max_err}");
        store.release_tensor(&k_read).unwrap();
        store.release_tensor(&v_read).unwrap();
    }

    #[test]
    fn auto_waterfall_and_budget_exhaustion_fail_loudly() {
        let tmp = tempfile::tempdir().unwrap();
        // Each layer [1, 8, 2, 8] BF16 = 256 B per tensor -> 512 B per (K, V) pair!
        let host_budget = varena::PinnedHostBudget::with_limit(512);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, Arc::clone(&host_budget));

        // 1. Auto 3-tier waterfall: 1 layer fits in VRAM (512 B), 1 fits in PinnedHost (512 B),
        //    3rd automatically spills to encrypted Disk!
        let cfg = KvCacheConfig::new(3)
            .with_policy(KvResidencyPolicy::Auto)
            .with_vram_budget(512)
            .with_disk_spill(true)
            .with_encrypt_disk(true)
            .with_disk_dir(tmp.path());
        let mut kv = TieredKvStore::new(cfg).unwrap();

        let mut tiers = Vec::new();
        for l in 0..3 {
            let (k, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], l + 1, 1.0);
            let (v, _) = make_tensor_bf16(&mut store, &[1, 8, 2, 8], l + 10, 1.0);
            tiers.push(
                kv.write_layer(&mut KvExecContext::cpu(&mut store), l, &k, &v)
                    .unwrap(),
            );
            store.release_tensor(&k).unwrap();
            store.release_tensor(&v).unwrap();
        }
        assert_eq!(tiers, vec![KvTier::Vram, KvTier::PinnedHost, KvTier::Disk]);
        let st = kv.stats();
        assert_eq!((st.vram_layers, st.host_layers, st.disk_layers), (1, 1, 1));
        assert_eq!(host_budget.used_bytes(), 512);

        // Clean up before budget exhaustion tests.
        kv.release_all(&mut store);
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

        // 4. Auto with allow_disk_spill=false fails loudly when both VRAM and Host are full!
        kv_host.release_all(&mut store);
        let mut kv_no_disk = TieredKvStore::new(
            KvCacheConfig::new(3)
                .with_policy(KvResidencyPolicy::Auto)
                .with_vram_budget(512)
                .with_disk_spill(false),
        )
        .unwrap();
        kv_no_disk
            .write_layer(&mut KvExecContext::cpu(&mut store), 0, &k0, &v0)
            .unwrap();
        kv_no_disk
            .write_layer(&mut KvExecContext::cpu(&mut store), 1, &k0, &v0)
            .unwrap();
        let err_no_disk = kv_no_disk
            .write_layer(&mut KvExecContext::cpu(&mut store), 2, &k0, &v0)
            .unwrap_err();
        assert!(matches!(err_no_disk, ExecError::OutOfMemory { .. }));

        kv_no_disk.release_all(&mut store);
        store.release_tensor(&k0).unwrap();
        store.release_tensor(&v0).unwrap();
    }

    #[test]
    fn append_layer_grows_sequence_and_spills_automatically_when_vram_fills() {
        let tmp = tempfile::tempdir().unwrap();
        // Each [1, 4, 2, 8] BF16 K/V pair = 256 B. VRAM cap = 300 B -> initial 4 tokens fit in
        // VRAM, appending 4 more tokens (512 B total) spills automatically to PinnedHost!
        let host_budget = varena::PinnedHostBudget::with_limit(4096);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, host_budget);
        let cfg = KvCacheConfig::new(1)
            .with_policy(KvResidencyPolicy::Auto)
            .with_vram_budget(300)
            .with_disk_dir(tmp.path());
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

        kv.release_all(&mut store);
        store.release_tensor(&k1).unwrap();
        store.release_tensor(&v1).unwrap();
        store.release_tensor(&k2).unwrap();
        store.release_tensor(&v2).unwrap();
        store.release_tensor(&k_out).unwrap();
        store.release_tensor(&v_out).unwrap();
    }
}
