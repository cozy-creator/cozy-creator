//! Device-resident fixed-VA VMM KV cache for native Strassen LLM decode (`cr-401` M2B).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - Allocates per-owned-KV-layer K and V tensors plus `d_seq_len`, `d_kv_max`, and `d_mask_f16`
//!   exclusively through Strassen persistent buffers (`StepCtx::alloc_persistent`, backed by
//!   Strassen's 2 MiB VMM pool on CUDA) so base virtual addresses NEVER move across decode steps
//!   (zero CUDA Graph re-capture as sequence length grows!).
//! - Supports all five vendored `ggml-cuda` `fattn-vec` KV cache formats: `F16`, `BF16`, `Q8_0`,
//!   `Q4_0`, and `FP8 E4M3`.
//! - Supports Gemma4 shared-KV aliasing (`shared_kv_source_layer` -> zero extra VRAM, direct slot
//!   reuse) and Mistral3 / Gemma4 sliding-window ring indexing (`abs_pos % physical_capacity`).
//! - Updates `KV_max[]` and causal FP16 mask on-device via [`strassen::nn::ggml_set_kv_max`] inside
//!   the whole-token CUDA graph using a 4-byte in-place H2D update to `d_seq_len`.

#![forbid(unsafe_code)]

use std::ops::Range;

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    GGML_MMVQ_MAX_BATCH_SIZE, GgmlType, copy_into, ggml_set_kv_max, has_ggml_ops,
};
use strassen::tensor::{DType, StorageRef, Tensor};
use strassen::{Error, Result};

use crate::config::{LayerAttentionKind, QwenLmConfig};
use crate::state_machine::KvCacheState;

/// CUDA VMM physical page granularity (`2 MiB`, matching Strassen's VMM slab granularity).
pub const KV_VMM_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Mandatory KV capacity alignment for vendored `ggml_fattn_vec_graph` and `ggml_set_kv_max`.
pub const KV_CAPACITY_ALIGN: usize = 128;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_mix_u64(mut h: u64, val: u64) -> u64 {
    for b in val.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Align `n` up to a positive multiple of `align` (power-of-two or arbitrary positive alignment).
#[inline]
pub const fn align_up(n: usize, align: usize) -> usize {
    if n == 0 {
        return align;
    }
    n.div_ceil(align) * align
}

/// Supported device KV cache storage formats (matching `GgmlType::is_fattn_kv()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvDType {
    F16,
    Bf16,
    Q8_0,
    Q4_0,
    Fp8E4m3,
}

impl KvDType {
    /// Matching vendored `ggml-cuda` [`GgmlType`].
    #[inline]
    pub const fn ggml_type(self) -> GgmlType {
        match self {
            Self::F16 => GgmlType::F16,
            Self::Bf16 => GgmlType::Bf16,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4_0 => GgmlType::Q4_0,
            Self::Fp8E4m3 => GgmlType::F8E4m3,
        }
    }

    /// Backing Strassen [`DType`] used for persistent tensor allocation.
    #[inline]
    pub const fn storage_dtype(self) -> DType {
        match self {
            Self::F16 => DType::Fp16,
            Self::Bf16 => DType::Bf16,
            Self::Q8_0 | Self::Q4_0 => DType::U8,
            Self::Fp8E4m3 => DType::Fp8E4m3,
        }
    }

    /// True if stored as GGML packed block structs (`Q8_0` / `Q4_0`) in a `U8` buffer.
    #[inline]
    pub const fn is_block_quantized(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q4_0)
    }

    /// Canonical string tag for graph keys and telemetry.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Fp8E4m3 => "fp8_e4m3",
        }
    }

    /// Exact byte size of one head-vector row of length `head_dim`.
    pub fn row_bytes(self, head_dim: usize) -> Result<usize> {
        self.ggml_type().row_bytes(head_dim)
    }

    /// Last tensor axis dimension when storing rows of `head_dim` in [`Self::storage_dtype`].
    pub fn row_storage_elems(self, head_dim: usize) -> Result<usize> {
        let rb = self.row_bytes(head_dim)?;
        let eb = self.storage_dtype().byte_size();
        Ok(rb / eb)
    }

    /// Encode one `f32` head vector (`len == head_dim`) into raw KV storage bytes.
    pub fn encode_f32_row(self, src: &[f32]) -> Result<Vec<u8>> {
        let _ = self.row_bytes(src.len())?;
        match self {
            Self::F16 => {
                let mut out = Vec::with_capacity(src.len() * 2);
                for &v in src {
                    out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
                Ok(out)
            }
            Self::Bf16 => {
                let mut out = Vec::with_capacity(src.len() * 2);
                for &v in src {
                    out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                Ok(out)
            }
            Self::Fp8E4m3 => Ok(src.iter().map(|&v| f32_to_fp8_e4m3fn(v)).collect()),
            Self::Q8_0 => {
                let n_blocks = src.len() / 32;
                let mut out = Vec::with_capacity(n_blocks * 34);
                for b in 0..n_blocks {
                    let block = &src[b * 32..(b + 1) * 32];
                    let amax = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                    let d = amax / 127.0_f32;
                    let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0_f32 };
                    out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                    for &v in block {
                        let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                        out.push(q as u8);
                    }
                }
                Ok(out)
            }
            Self::Q4_0 => {
                let n_blocks = src.len() / 32;
                let mut out = Vec::with_capacity(n_blocks * 18);
                for b in 0..n_blocks {
                    let block = &src[b * 32..(b + 1) * 32];
                    let mut max_abs = 0.0_f32;
                    let mut signed_max = 0.0_f32;
                    for &v in block {
                        if v.abs() > max_abs {
                            max_abs = v.abs();
                            signed_max = v;
                        }
                    }
                    let d = signed_max / -8.0_f32;
                    let inv_d = if d != 0.0 { 1.0_f32 / d } else { 0.0_f32 };
                    out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                    for j in 0..16 {
                        let q0 = ((block[j] * inv_d + 8.5_f32).floor() as i32).clamp(0, 15) as u8;
                        let q1 =
                            ((block[j + 16] * inv_d + 8.5_f32).floor() as i32).clamp(0, 15) as u8;
                        out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                    }
                }
                Ok(out)
            }
        }
    }

    /// Decode raw KV storage bytes for one head vector (`head_dim` elements) back to `Vec<f32>`.
    pub fn decode_row_to_f32(self, bytes: &[u8], head_dim: usize) -> Result<Vec<f32>> {
        let need = self.row_bytes(head_dim)?;
        if bytes.len() != need {
            return Err(Error::Config(format!(
                "KvDType::{self:?} decode_row_to_f32 got {} bytes, expected {need} for head_dim={head_dim}",
                bytes.len()
            )));
        }
        match self {
            Self::F16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect()),
            Self::Bf16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect()),
            Self::Fp8E4m3 => Ok(bytes.iter().map(|&b| fp8_e4m3fn_to_f32(b)).collect()),
            Self::Q8_0 => {
                let mut out = Vec::with_capacity(head_dim);
                for blk in bytes.as_chunks::<34>().0 {
                    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for &qb in &blk[2..34] {
                        out.push(f32::from(qb as i8) * d);
                    }
                }
                Ok(out)
            }
            Self::Q4_0 => {
                let mut out = Vec::with_capacity(head_dim);
                for blk in bytes.as_chunks::<18>().0 {
                    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let mut tmp = [0.0_f32; 32];
                    for j in 0..16 {
                        let packed = blk[2 + j];
                        let lo = i32::from(packed & 0x0F) - 8;
                        let hi = i32::from(packed >> 4) - 8;
                        tmp[j] = (lo as f32) * d;
                        tmp[j + 16] = (hi as f32) * d;
                    }
                    out.extend_from_slice(&tmp);
                }
                Ok(out)
            }
        }
    }
}

/// Role of one decoder layer inside [`KvCachePlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvLayerRole {
    /// Owns a dedicated physical K/V pair at `kv_slot_idx`.
    Owned {
        kv_slot_idx: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        /// Physical token slots reserved in K and V (`align_up(window, 128)` for SWA,
        /// `kv_capacity` for full attention).
        physical_capacity: usize,
        row_bytes: usize,
        /// Exact byte size of K (or V) tensor: `n_seqs * num_kv_heads * physical_capacity * row_bytes`.
        single_tensor_bytes: usize,
        /// 2 MiB VMM-aligned virtual reservation for K + V combined.
        vmm_reserved_bytes: usize,
    },
    /// Gemma4 shared-KV consumer reusing an earlier layer's K/V backing (0 extra bytes!).
    Aliased {
        source_layer: usize,
        kv_slot_idx: usize,
    },
    /// Recurrent Gated DeltaNet layer (stores state in GDN recurrent buffers, not KV cache).
    Recurrent,
}

/// Per-layer KV cache metadata inside [`KvCachePlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvLayerPlan {
    pub layer_idx: usize,
    pub role: KvLayerRole,
}

impl KvLayerPlan {
    /// Physical KV slot index for Owned or Aliased layers (`None` for Recurrent GDN layers).
    #[inline]
    pub const fn kv_slot_idx(&self) -> Option<usize> {
        match self.role {
            KvLayerRole::Owned { kv_slot_idx, .. } | KvLayerRole::Aliased { kv_slot_idx, .. } => {
                Some(kv_slot_idx)
            }
            KvLayerRole::Recurrent => None,
        }
    }
}

/// Per-slot physical geometry stored in [`KvCachePlan::slots`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSlotSpec {
    pub slot_idx: usize,
    pub owner_layer: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: Option<usize>,
    pub physical_capacity: usize,
    pub row_bytes: usize,
    pub row_storage_elems: usize,
    pub single_tensor_bytes: usize,
    pub vmm_reserved_bytes: usize,
}

impl KvSlotSpec {
    /// Resolve logical token position `abs_pos` to its physical slot index in `[0, physical_capacity)`.
    ///
    /// For sliding-window layers (`sliding_window.is_some()`), wraps via ring indexing
    /// `abs_pos % physical_capacity`. For full-attention layers, checks `abs_pos < physical_capacity`.
    pub fn physical_slot_for(&self, abs_pos: usize) -> Result<usize> {
        if self.sliding_window.is_some() {
            Ok(abs_pos % self.physical_capacity)
        } else if abs_pos < self.physical_capacity {
            Ok(abs_pos)
        } else {
            Err(Error::Config(format!(
                "KV slot {} (layer {}): abs_pos={abs_pos} >= physical_capacity={}",
                self.slot_idx, self.owner_layer, self.physical_capacity
            )))
        }
    }

    /// Logical token position range visible to causal attention when sequence length is `seq_len`.
    #[inline]
    pub fn visible_range(&self, seq_len: usize) -> Range<usize> {
        match self.sliding_window {
            Some(w) => seq_len.saturating_sub(w.max(1))..seq_len,
            None => 0..seq_len,
        }
    }

    /// Number of 2 MiB VMM physical backing chunks needed for active `seq_len` tokens (K + V).
    pub fn active_vmm_chunks_2m(&self, seq_len: usize, n_seqs: usize) -> usize {
        if seq_len == 0 {
            return 0;
        }
        let active_tokens = seq_len.min(self.physical_capacity);
        let active_kv_bytes = 2 * n_seqs * self.num_kv_heads * active_tokens * self.row_bytes;
        active_kv_bytes.div_ceil(KV_VMM_CHUNK_BYTES)
    }
}

/// 2 MiB VMM physical chunk growth snapshot for a given logical `seq_len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvVmmGrowthPlan {
    pub seq_len: usize,
    pub active_chunks_2m: usize,
    pub active_physical_bytes: usize,
    pub total_reserved_chunks_2m: usize,
    pub total_reserved_va_bytes: usize,
}

/// Complete fixed-VA VMM KV cache layout plan for a [`QwenLmConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCachePlan {
    pub kv_dtype: KvDType,
    pub kv_capacity: usize,
    pub max_batch_m: usize,
    pub n_seqs: usize,
    pub ntiles_x: usize,
    pub layers: Vec<KvLayerPlan>,
    pub slots: Vec<KvSlotSpec>,
    /// Total exact K+V payload bytes across owned slots.
    pub total_payload_bytes: usize,
    /// Total 2 MiB VMM-aligned VA reservation across all owned K+V slots.
    pub total_vmm_reserved_bytes: usize,
    /// Bytes saved by Gemma4 shared-KV aliasing (aliased layers allocate 0 bytes).
    pub saved_by_shared_kv_bytes: usize,
    /// Bytes saved by sliding-window ring buffers relative to full `kv_capacity`.
    pub saved_by_sliding_window_bytes: usize,
}

impl KvCachePlan {
    /// Build and validate a fixed-VA VMM KV cache plan from `cfg`.
    pub fn from_config(
        cfg: &QwenLmConfig,
        kv_dtype: KvDType,
        max_seq_len: usize,
        max_batch_m: usize,
        n_seqs: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        if !kv_dtype.ggml_type().is_fattn_kv() {
            return Err(Error::Unsupported(format!(
                "KvCachePlan: unsupported kv_dtype {kv_dtype:?}"
            )));
        }
        if max_seq_len == 0 {
            return Err(Error::Config(
                "KvCachePlan: max_seq_len must be > 0".into(),
            ));
        }
        if max_batch_m == 0 || max_batch_m > GGML_MMVQ_MAX_BATCH_SIZE {
            return Err(Error::Config(format!(
                "KvCachePlan: max_batch_m={max_batch_m} must be in 1..={GGML_MMVQ_MAX_BATCH_SIZE}"
            )));
        }
        if n_seqs == 0 {
            return Err(Error::Config("KvCachePlan: n_seqs must be > 0".into()));
        }

        let kv_capacity = align_up(max_seq_len, KV_CAPACITY_ALIGN);
        let ncols = if max_batch_m == 1 { 1 } else { 2 };
        let ntiles_x = max_batch_m.div_ceil(ncols);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut slots: Vec<KvSlotSpec> = Vec::new();
        let mut total_payload_bytes = 0usize;
        let mut total_vmm_reserved_bytes = 0usize;
        let mut saved_by_shared_kv_bytes = 0usize;
        let mut saved_by_sliding_window_bytes = 0usize;

        for (layer_idx, attn) in cfg.layer_attention.iter().enumerate() {
            match attn {
                LayerAttentionKind::GatedDeltaNet { .. } => {
                    layers.push(KvLayerPlan {
                        layer_idx,
                        role: KvLayerRole::Recurrent,
                    });
                }
                LayerAttentionKind::FullAttention {
                    head_dim,
                    num_kv_heads,
                    sliding_window,
                    shared_kv_source_layer: Some(src_layer),
                    ..
                } => {
                    // Resolve Gemma4 shared-KV aliasing directly to its owned physical slot.
                    let src_plan = layers.get(*src_layer).ok_or_else(|| {
                        Error::Config(format!(
                            "KvCachePlan layer {layer_idx}: shared_kv_source_layer {src_layer} out of range"
                        ))
                    })?;
                    let src_slot_idx = src_plan.kv_slot_idx().ok_or_else(|| {
                        Error::Config(format!(
                            "KvCachePlan layer {layer_idx}: shared_kv_source_layer {src_layer} is not a KV layer"
                        ))
                    })?;
                    let src_slot = &slots[src_slot_idx];
                    if src_slot.num_kv_heads != *num_kv_heads
                        || src_slot.head_dim != *head_dim
                        || src_slot.sliding_window != *sliding_window
                    {
                        return Err(Error::Config(format!(
                            "KvCachePlan layer {layer_idx}: shared_kv_source_layer {src_layer} geometry mismatch ({}x{} sw={sliding_window:?} vs {}x{} sw={:?})",
                            num_kv_heads,
                            head_dim,
                            src_slot.num_kv_heads,
                            src_slot.head_dim,
                            src_slot.sliding_window
                        )));
                    }
                    saved_by_shared_kv_bytes =
                        saved_by_shared_kv_bytes.saturating_add(2 * src_slot.single_tensor_bytes);
                    layers.push(KvLayerPlan {
                        layer_idx,
                        role: KvLayerRole::Aliased {
                            source_layer: *src_layer,
                            kv_slot_idx: src_slot_idx,
                        },
                    });
                }
                LayerAttentionKind::FullAttention {
                    head_dim,
                    num_kv_heads,
                    sliding_window,
                    shared_kv_source_layer: None,
                    ..
                } => {
                    let physical_capacity = match sliding_window {
                        // Even if no draft commits, all W previous rows must survive M scatters.
                        Some(w) if *w < kv_capacity => align_up(
                            (*w).max(1).saturating_add(max_batch_m).min(kv_capacity),
                            KV_CAPACITY_ALIGN,
                        ),
                        _ => kv_capacity,
                    };
                    let row_bytes = kv_dtype.row_bytes(*head_dim)?;
                    let row_storage_elems = kv_dtype.row_storage_elems(*head_dim)?;
                    let single_tensor_bytes = n_seqs
                        .checked_mul(*num_kv_heads)
                        .and_then(|v| v.checked_mul(physical_capacity))
                        .and_then(|v| v.checked_mul(row_bytes))
                        .ok_or_else(|| Error::Config("KvCachePlan byte size overflow".into()))?;
                    let full_unwindowed_bytes = 2 * n_seqs * num_kv_heads * kv_capacity * row_bytes;
                    let pair_bytes = 2 * single_tensor_bytes;
                    saved_by_sliding_window_bytes = saved_by_sliding_window_bytes
                        .saturating_add(full_unwindowed_bytes.saturating_sub(pair_bytes));

                    let vmm_reserved_bytes = 2 * align_up(single_tensor_bytes, KV_VMM_CHUNK_BYTES);
                    let kv_slot_idx = slots.len();
                    slots.push(KvSlotSpec {
                        slot_idx: kv_slot_idx,
                        owner_layer: layer_idx,
                        num_kv_heads: *num_kv_heads,
                        head_dim: *head_dim,
                        sliding_window: *sliding_window,
                        physical_capacity,
                        row_bytes,
                        row_storage_elems,
                        single_tensor_bytes,
                        vmm_reserved_bytes,
                    });
                    total_payload_bytes = total_payload_bytes.saturating_add(pair_bytes);
                    total_vmm_reserved_bytes =
                        total_vmm_reserved_bytes.saturating_add(vmm_reserved_bytes);
                    layers.push(KvLayerPlan {
                        layer_idx,
                        role: KvLayerRole::Owned {
                            kv_slot_idx,
                            num_kv_heads: *num_kv_heads,
                            head_dim: *head_dim,
                            sliding_window: *sliding_window,
                            physical_capacity,
                            row_bytes,
                            single_tensor_bytes,
                            vmm_reserved_bytes,
                        },
                    });
                }
                LayerAttentionKind::QsaSparseAttention {
                    head_dim,
                    num_kv_heads,
                    ..
                } => {
                    let physical_capacity = kv_capacity;
                    let row_bytes = kv_dtype.row_bytes(*head_dim)?;
                    let row_storage_elems = kv_dtype.row_storage_elems(*head_dim)?;
                    let single_tensor_bytes = n_seqs
                        .checked_mul(*num_kv_heads)
                        .and_then(|v| v.checked_mul(physical_capacity))
                        .and_then(|v| v.checked_mul(row_bytes))
                        .ok_or_else(|| Error::Config("KvCachePlan byte size overflow".into()))?;
                    let pair_bytes = 2 * single_tensor_bytes;
                    let vmm_reserved_bytes = 2 * align_up(single_tensor_bytes, KV_VMM_CHUNK_BYTES);
                    let kv_slot_idx = slots.len();
                    slots.push(KvSlotSpec {
                        slot_idx: kv_slot_idx,
                        owner_layer: layer_idx,
                        num_kv_heads: *num_kv_heads,
                        head_dim: *head_dim,
                        sliding_window: None,
                        physical_capacity,
                        row_bytes,
                        row_storage_elems,
                        single_tensor_bytes,
                        vmm_reserved_bytes,
                    });
                    total_payload_bytes = total_payload_bytes.saturating_add(pair_bytes);
                    total_vmm_reserved_bytes =
                        total_vmm_reserved_bytes.saturating_add(vmm_reserved_bytes);
                    layers.push(KvLayerPlan {
                        layer_idx,
                        role: KvLayerRole::Owned {
                            kv_slot_idx,
                            num_kv_heads: *num_kv_heads,
                            head_dim: *head_dim,
                            sliding_window: None,
                            physical_capacity,
                            row_bytes,
                            single_tensor_bytes,
                            vmm_reserved_bytes,
                        },
                    });
                }
            }
        }

        Ok(Self {
            kv_dtype,
            kv_capacity,
            max_batch_m,
            n_seqs,
            ntiles_x,
            layers,
            slots,
            total_payload_bytes,
            total_vmm_reserved_bytes,
            saved_by_shared_kv_bytes,
            saved_by_sliding_window_bytes,
        })
    }

    /// Compute 2 MiB VMM physical backing chunk demand at `seq_len` inside the fixed-VA reservation.
    pub fn vmm_growth_plan(&self, seq_len: usize) -> KvVmmGrowthPlan {
        let active_chunks_2m: usize = self
            .slots
            .iter()
            .map(|s| s.active_vmm_chunks_2m(seq_len, self.n_seqs))
            .sum();
        let total_reserved_chunks_2m = self.total_vmm_reserved_bytes / KV_VMM_CHUNK_BYTES;
        KvVmmGrowthPlan {
            seq_len,
            active_chunks_2m,
            active_physical_bytes: active_chunks_2m * KV_VMM_CHUNK_BYTES,
            total_reserved_chunks_2m,
            total_reserved_va_bytes: self.total_vmm_reserved_bytes,
        }
    }

    /// Number of physical owned KV slots (strictly less than KV attention layers when Gemma4
    /// shared-KV aliasing is present).
    #[inline]
    pub fn owned_slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Resolve a decoder layer index to its backing [`KvSlotSpec`] (handling Gemma4 aliases).
    pub fn slot_for_layer(&self, layer_idx: usize) -> Option<&KvSlotSpec> {
        let idx = self.layers.get(layer_idx)?.kv_slot_idx()?;
        self.slots.get(idx)
    }
}

#[derive(Debug, Clone)]
struct KvSlotStorage {
    spec: KvSlotSpec,
    k: Tensor,
    v: Tensor,
    k_handle_id: u64,
    v_handle_id: u64,
}

/// Live device-resident fixed-VA VMM KV cache backed by persistent Strassen tensors.
///
/// Once allocated, the base persistent handles (and CUDA VMM virtual addresses) for every K/V
/// tensor, `d_seq_len`, `d_kv_max`, and `d_mask_f16` remain 100% immutable across token growth
/// and speculative rollback, eliminating CUDA Graph re-capture on every decode step.
#[derive(Debug, Clone)]
pub struct DeviceKvCache {
    plan: KvCachePlan,
    slots: Vec<KvSlotStorage>,
    /// Device-resident sequence lengths (`I32 [n_seqs]`), updated via 4-byte in-place H2D copy.
    pub d_seq_len: Tensor,
    /// Device-resident `KV_max[]` (`I32 [n_seqs, ntiles_x]`), updated inside graph by `ggml_set_kv_max`.
    pub d_kv_max: Tensor,
    /// Device-resident causal FP16 mask (`Fp16 [n_seqs, max_batch_m, kv_capacity]`), updated by `ggml_set_kv_max`.
    pub d_mask_f16: Tensor,
    seq_len: usize,
    dirty_rows: usize,
    stale_end: usize,
    last_scrubbed_rows: usize,
    high_water_chunks_2m: usize,
    va_fingerprint: u64,
}

fn persistent_id_of(t: &Tensor) -> Result<u64> {
    match t.storage() {
        StorageRef::Persistent(h) => Ok(h.id()),
        _ => Err(Error::Config(
            "DeviceKvCache requires Persistent fixed-VA tensors".into(),
        )),
    }
}

impl DeviceKvCache {
    /// Allocate a fixed-VA VMM KV cache for `plan` on `ctx`'s engine.
    ///
    /// Must be called outside CUDA Graph capture (all backing allocations are persistent).
    pub fn allocate(ctx: &StepCtx, plan: KvCachePlan) -> Result<Self> {
        let storage_dt = plan.kv_dtype.storage_dtype();
        let mut slots = Vec::with_capacity(plan.slots.len());
        let mut fp = FNV_OFFSET;
        fp = fnv_mix_u64(fp, plan.kv_capacity as u64);
        fp = fnv_mix_u64(fp, plan.kv_dtype.ggml_type().as_raw() as u64);

        for spec in &plan.slots {
            let shape = [
                plan.n_seqs,
                spec.num_kv_heads,
                spec.physical_capacity,
                spec.row_storage_elems,
            ];
            // Flash attention reads whole 128-row tiles. A zero probability
            // multiplied by a NaN in an unwritten, recycled V row is still NaN.
            let k = ctx.alloc_persistent_zeroed(shape, storage_dt)?;
            let v = ctx.alloc_persistent_zeroed(shape, storage_dt)?;
            let k_id = persistent_id_of(&k)?;
            let v_id = persistent_id_of(&v)?;
            fp = fnv_mix_u64(fp, k_id);
            fp = fnv_mix_u64(fp, v_id);
            slots.push(KvSlotStorage {
                spec: spec.clone(),
                k,
                v,
                k_handle_id: k_id,
                v_handle_id: v_id,
            });
        }

        let d_seq_len = ctx.alloc_persistent([plan.n_seqs], DType::I32)?;
        let d_kv_max = ctx.alloc_persistent([plan.n_seqs, plan.ntiles_x], DType::I32)?;
        let d_mask_f16 = ctx.alloc_persistent(
            [plan.n_seqs, plan.max_batch_m, plan.kv_capacity],
            DType::Fp16,
        )?;
        fp = fnv_mix_u64(fp, persistent_id_of(&d_seq_len)?);
        fp = fnv_mix_u64(fp, persistent_id_of(&d_kv_max)?);
        fp = fnv_mix_u64(fp, persistent_id_of(&d_mask_f16)?);

        Ok(Self {
            plan,
            slots,
            d_seq_len,
            d_kv_max,
            d_mask_f16,
            seq_len: 0,
            dirty_rows: 0,
            stale_end: 0,
            last_scrubbed_rows: 0,
            high_water_chunks_2m: 0,
            va_fingerprint: fp,
        })
    }

    #[inline]
    pub(crate) fn draft_view(&self, slot_layer: usize) -> Result<Self> {
        let mut draft = self.clone();
        let mut layer = draft.plan.layers.get(slot_layer).cloned()
            .ok_or_else(|| Error::Config("missing NextN KV allocation".into()))?;
        layer.layer_idx = 0;
        draft.plan.layers = vec![layer];
        Ok(draft)
    }

    #[inline]
    pub fn plan(&self) -> &KvCachePlan {
        &self.plan
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn kv_capacity(&self) -> usize {
        self.plan.kv_capacity
    }

    #[inline]
    pub fn kv_dtype(&self) -> KvDType {
        self.plan.kv_dtype
    }

    /// Immutable fingerprint over all persistent K/V + control buffer handle IDs.
    ///
    /// Remains constant across `seq_len` growth and rollback, proving fixed-VA stability.
    #[inline]
    pub fn va_fingerprint(&self) -> u64 {
        self.va_fingerprint
    }

    /// Monotonic high-water count of 2 MiB VMM physical backing chunks touched so far.
    #[inline]
    pub fn high_water_chunks_2m(&self) -> usize {
        self.high_water_chunks_2m
    }

    /// High-water rows written in the active generation (`<= kv_capacity`).
    #[inline]
    pub fn dirty_rows(&self) -> usize { self.dirty_rows }

    /// Prior-turn written rows awaiting lazy scrubbing of `[written_end..stale_rows)` after [`Self::reset`].
    #[inline]
    pub fn stale_rows(&self) -> usize { self.stale_end }

    /// Maximum rows scrubbed across owned slots by the latest [`Self::scrub_stale_from`].
    #[inline]
    pub fn last_scrubbed_rows(&self) -> usize { self.last_scrubbed_rows }

    /// Inspect immutable `(k_handle_id, v_handle_id)` anchor pair for `layer_idx`
    /// (resolving Gemma4 shared-KV aliases to the exact same handle IDs as their source layer!).
    pub fn layer_va_anchors(&self, layer_idx: usize) -> Option<(u64, u64)> {
        let slot_idx = self.plan.layers.get(layer_idx)?.kv_slot_idx()?;
        let slot = self.slots.get(slot_idx)?;
        Some((slot.k_handle_id, slot.v_handle_id))
    }

    /// Borrow device `(K, V)` tensors for `layer_idx` (resolving Gemma4 shared-KV aliases).
    pub fn layer_kv(&self, layer_idx: usize) -> Result<(&Tensor, &Tensor)> {
        let slot_idx = self
            .plan
            .layers
            .get(layer_idx)
            .and_then(KvLayerPlan::kv_slot_idx)
            .ok_or_else(|| {
                Error::Config(format!(
                    "DeviceKvCache: layer {layer_idx} has no KV cache slot"
                ))
            })?;
        let slot = &self.slots[slot_idx];
        Ok((&slot.k, &slot.v))
    }

    /// Mutably borrow device `(K, V)` tensors for `layer_idx` (resolving Gemma4 shared-KV aliases).
    pub fn layer_kv_mut(&mut self, layer_idx: usize) -> Result<(&mut Tensor, &mut Tensor)> {
        let slot_idx = self
            .plan
            .layers
            .get(layer_idx)
            .and_then(KvLayerPlan::kv_slot_idx)
            .ok_or_else(|| {
                Error::Config(format!(
                    "DeviceKvCache: layer {layer_idx} has no KV cache slot"
                ))
            })?;
        let slot = &mut self.slots[slot_idx];
        Ok((&mut slot.k, &mut slot.v))
    }

    /// Update host `seq_len` and 2 MiB VMM chunk high-water accounting without issuing an H2D
    /// copy (used when the caller coalesces `d_seq_len` into a single step-input upload buffer).
    pub fn set_seq_len_host_only(&mut self, new_seq_len: usize) -> Result<()> {
        if new_seq_len > self.plan.kv_capacity {
            return Err(Error::Config(format!(
                "DeviceKvCache::set_seq_len_host_only {new_seq_len} exceeds kv_capacity {}",
                self.plan.kv_capacity
            )));
        }
        self.seq_len = new_seq_len;
        if new_seq_len > self.dirty_rows {
            self.dirty_rows = new_seq_len;
        }
        let chunks = self.plan.vmm_growth_plan(new_seq_len).active_chunks_2m;
        if chunks > self.high_water_chunks_2m {
            self.high_water_chunks_2m = chunks;
        }
        Ok(())
    }

    /// O(1) reset to position `0` without reallocating K/V buffers or re-zeroing unused future
    /// pages; preserves `#5046` finite-KV safety via lazy scrubbing of `[written_end..stale_rows)`.
    pub fn reset(&mut self, ctx: &StepCtx) -> Result<()> {
        self.stale_end = self.stale_end.max(self.dirty_rows);
        self.dirty_rows = 0;
        self.last_scrubbed_rows = 0;
        self.update_seq_len(ctx, 0)
    }

    /// Lazily zero only the previously written overhang `[written_end..stale_rows)` per owned
    /// slot, never touching overwritten `[0..written_end)` or unused future pages `[stale_rows..cap)`.
    pub fn scrub_stale_from(&mut self, ctx: &StepCtx, written_end: usize) -> Result<usize> {
        if written_end > self.plan.kv_capacity {
            return Err(Error::Config(format!(
                "DeviceKvCache::scrub_stale_from written_end={written_end} exceeds kv_capacity {}",
                self.plan.kv_capacity
            )));
        }
        if ctx.is_capturing() {
            return Err(Error::Schedule("DeviceKvCache::scrub_stale_from forbidden during capture".into()));
        }
        let storage_dt = self.plan.kv_dtype.storage_dtype();
        let mut max_scrubbed = 0usize;
        if self.stale_end > 0 {
            for slot in &mut self.slots {
                let (start, end) = (written_end.min(slot.spec.physical_capacity), self.stale_end.min(slot.spec.physical_capacity));
                if start < end {
                    let count = end - start;
                    max_scrubbed = max_scrubbed.max(count);
                    let zeros = Tensor::from_host_bytes(
                        vec![0u8; count * slot.spec.row_bytes],
                        [1, 1, count, slot.spec.row_storage_elems], storage_dt,
                    )?;
                    for seq in 0..self.plan.n_seqs {
                        for h in 0..slot.spec.num_kv_heads {
                            let mut k_dst = slot.k.narrow(0, seq, 1)?.narrow(1, h, 1)?.narrow(2, start, count)?;
                            let mut v_dst = slot.v.narrow(0, seq, 1)?.narrow(1, h, 1)?.narrow(2, start, count)?;
                            copy_into(ctx, &zeros, &mut k_dst)?;
                            copy_into(ctx, &zeros, &mut v_dst)?;
                        }
                    }
                }
            }
        }
        self.stale_end = 0;
        self.dirty_rows = self.dirty_rows.max(written_end);
        self.last_scrubbed_rows = max_scrubbed;
        Ok(max_scrubbed)
    }

    /// Update `d_seq_len` in-place via a tiny H2D copy (`4 * n_seqs` bytes) without reallocating
    /// or moving any persistent buffer VA, and update 2 MiB VMM chunk high-water accounting.
    pub fn update_seq_len(&mut self, ctx: &StepCtx, new_seq_len: usize) -> Result<()> {
        if new_seq_len > 0 && self.stale_end > 0 && !ctx.is_capturing() {
            self.scrub_stale_from(ctx, new_seq_len)?;
        }
        self.set_seq_len_host_only(new_seq_len)?;
        let seq_i32 = i32::try_from(new_seq_len)
            .map_err(|_| Error::Config("DeviceKvCache seq_len overflows i32".into()))?;
        let mut bytes = Vec::with_capacity(self.plan.n_seqs * 4);
        for _ in 0..self.plan.n_seqs {
            bytes.extend_from_slice(&seq_i32.to_le_bytes());
        }
        let host = Tensor::from_host_bytes(bytes, [self.plan.n_seqs], DType::I32)?;
        copy_into(ctx, &host, &mut self.d_seq_len)
    }

    /// Update `d_kv_max` and `d_mask_f16` from this cache's own `d_seq_len` for batch width `n_q`.
    pub fn refresh_kv_max_on_device(&mut self, ctx: &StepCtx, n_q: usize) -> Result<()> {
        let seq = self.d_seq_len.clone();
        self.refresh_kv_max_from_seq_len(ctx, &seq, n_q)
    }

    /// Update `d_kv_max` and `d_mask_f16` from an arbitrary fixed-VA `I32 [n_seqs]` device
    /// `d_seq_len` tensor (e.g. a sub-view of `DecodeGraphBuffers::d_step_meta`) for batch width
    /// `n_q` (`1..=max_batch_m`).
    ///
    /// On CUDA with vendored ggml ops, executes [`ggml_set_kv_max`] directly on device (100%
    /// CUDA-graph-capturable with zero host sync!). On CPU, writes the bit-identical `KV_max[]`
    /// and causal FP16 mask matching `strassen_ggml_set_kv_max_kernel`.
    pub fn refresh_kv_max_from_seq_len(
        &mut self,
        ctx: &StepCtx,
        d_seq_len: &Tensor,
        n_q: usize,
    ) -> Result<()> {
        if n_q == 0 || n_q > self.plan.max_batch_m {
            return Err(Error::Config(format!(
                "DeviceKvCache::refresh_kv_max_from_seq_len n_q={n_q} outside 1..={}",
                self.plan.max_batch_m
            )));
        }
        let mask_view = self
            .d_mask_f16
            .narrow(1, 0, n_q)?;
        let mut mask_mut = mask_view;
        let ncols = if n_q == 1 { 1 } else { 2 };
        let ntiles_x = n_q.div_ceil(ncols);
        let mut kv_max_mut = self.d_kv_max.narrow(1, 0, ntiles_x)?;

        if ctx.engine().is_cuda() && has_ggml_ops(ctx) {
            return ggml_set_kv_max(
                ctx,
                d_seq_len,
                &mut kv_max_mut,
                Some(&mut mask_mut),
                n_q,
                self.plan.kv_capacity,
            );
        }

        // Exact CPU mirror of `strassen_ggml_set_kv_max_kernel` (skipped when capturing dry-run).
        if ctx.is_capturing() {
            return Ok(());
        }
        let raw_seq = ctx.to_host_bytes(d_seq_len)?;
        let mut seqs = Vec::with_capacity(self.plan.n_seqs);
        for chunk in raw_seq.as_chunks::<4>().0 {
            let s = i32::from_le_bytes(*chunk).clamp(0, self.plan.kv_capacity as i32);
            seqs.push(s);
        }
        let mut kv_max_bytes = Vec::with_capacity(self.plan.n_seqs * ntiles_x * 4);
        for &s in &seqs {
            let aligned = if s == 0 {
                0
            } else {
                (((s + 127) / 128) * 128).min(self.plan.kv_capacity as i32)
            };
            for _ in 0..ntiles_x {
                kv_max_bytes.extend_from_slice(&aligned.to_le_bytes());
            }
        }
        let kv_max_host =
            Tensor::from_host_bytes(kv_max_bytes, [self.plan.n_seqs, ntiles_x], DType::I32)?;
        copy_into(ctx, &kv_max_host, &mut kv_max_mut)?;

        let cap = self.plan.kv_capacity;
        let zero_h = 0x0000u16.to_le_bytes();
        let neg_inf_h = 0xFC00u16.to_le_bytes();
        let mut mask_bytes = Vec::with_capacity(self.plan.n_seqs * n_q * cap * 2);
        for &s in &seqs {
            for q_col in 0..n_q {
                let max_valid_k = s - (n_q as i32) + (q_col as i32);
                for k in 0..cap {
                    if (k as i32) <= max_valid_k {
                        mask_bytes.extend_from_slice(&zero_h);
                    } else {
                        mask_bytes.extend_from_slice(&neg_inf_h);
                    }
                }
            }
        }
        let mask_host =
            Tensor::from_host_bytes(mask_bytes, [self.plan.n_seqs, n_q, cap], DType::Fp16)?;
        copy_into(ctx, &mask_host, &mut mask_mut)
    }

    /// Scatter one token's K and V vectors (`[num_kv_heads * head_dim]`, FP32) at `abs_pos` into
    /// `layer_idx`'s persistent KV slot (applying sliding-window ring modulo and [`KvDType`] encoding).
    ///
    /// Aliased Gemma4 consumer layers are no-ops because their source layer already wrote the slot.
    pub fn scatter_kv_token(
        &mut self,
        ctx: &StepCtx,
        layer_idx: usize,
        abs_pos: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) -> Result<()> {
        let role = self
            .plan
            .layers
            .get(layer_idx)
            .ok_or_else(|| Error::Config(format!("DeviceKvCache: layer {layer_idx} out of range")))?
            .role
            .clone();
        let KvLayerRole::Owned { kv_slot_idx, .. } = role else {
            return Ok(());
        };
        let slot = &mut self.slots[kv_slot_idx];
        let phys_pos = slot.spec.physical_slot_for(abs_pos)?;
        let n_kv = slot.spec.num_kv_heads;
        let hd = slot.spec.head_dim;
        if k_f32.len() != n_kv * hd || v_f32.len() != n_kv * hd {
            return Err(Error::Config(format!(
                "DeviceKvCache::scatter_kv_token layer {layer_idx}: expected len {}, got ({}, {})",
                n_kv * hd,
                k_f32.len(),
                v_f32.len()
            )));
        }

        let kv_dtype = self.plan.kv_dtype;
        let storage_dt = kv_dtype.storage_dtype();
        let row_elems = slot.spec.row_storage_elems;
        for h in 0..n_kv {
            let k_enc = kv_dtype.encode_f32_row(&k_f32[h * hd..(h + 1) * hd])?;
            let v_enc = kv_dtype.encode_f32_row(&v_f32[h * hd..(h + 1) * hd])?;
            let k_host = Tensor::from_host_bytes(k_enc, [1, 1, 1, row_elems], storage_dt)?;
            let v_host = Tensor::from_host_bytes(v_enc, [1, 1, 1, row_elems], storage_dt)?;
            let mut k_dst = slot.k.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
            let mut v_dst = slot.v.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
            copy_into(ctx, &k_host, &mut k_dst)?;
            copy_into(ctx, &v_host, &mut v_dst)?;
        }
        let written = abs_pos.saturating_add(1).min(self.plan.kv_capacity);
        if written > self.dirty_rows {
            self.dirty_rows = written;
        }
        Ok(())
    }

    /// Scatter device-resident K/V tensors `[1, n_tokens, num_kv_heads, head_dim]` (in matching
    /// non-block-quantized [`KvDType`]) into `layer_idx`'s persistent `[1, H_kv, cap, D]` slot
    /// starting at `start_pos` using 100% async D2D `copy_into` (CUDA-graph-safe!).
    pub fn scatter_kv_device_dense(
        &mut self,
        ctx: &StepCtx,
        layer_idx: usize,
        start_pos: usize,
        k_src: &Tensor,
        v_src: &Tensor,
    ) -> Result<()> {
        let role = self
            .plan
            .layers
            .get(layer_idx)
            .ok_or_else(|| Error::Config(format!("DeviceKvCache: layer {layer_idx} out of range")))?
            .role
            .clone();
        let KvLayerRole::Owned { kv_slot_idx, .. } = role else {
            return Ok(());
        };
        if self.plan.kv_dtype.is_block_quantized() {
            return Err(Error::Unsupported(format!(
                "scatter_kv_device_dense does not accept block-quantized {:?}; use scatter_kv_token",
                self.plan.kv_dtype
            )));
        }
        let n_tokens = k_src.dim(1)?;
        let slot = &mut self.slots[kv_slot_idx];
        let n_kv = slot.spec.num_kv_heads;
        let hd = slot.spec.head_dim;
        for t in 0..n_tokens {
            let phys_pos = slot.spec.physical_slot_for(start_pos + t)?;
            for h in 0..n_kv {
                let k_tok = k_src.narrow(1, t, 1)?.narrow(2, h, 1)?.view([1, 1, 1, hd])?;
                let v_tok = v_src.narrow(1, t, 1)?.narrow(2, h, 1)?.view([1, 1, 1, hd])?;
                let mut k_dst = slot.k.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
                let mut v_dst = slot.v.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
                copy_into(ctx, &k_tok, &mut k_dst)?;
                copy_into(ctx, &v_tok, &mut v_dst)?;
            }
        }
        let written = start_pos.saturating_add(n_tokens).min(self.plan.kv_capacity);
        if written > self.dirty_rows {
            self.dirty_rows = written;
        }
        Ok(())
    }

    /// Read back and decode `(K, V)` at logical position `abs_pos` for `layer_idx` into FP32
    /// `[num_kv_heads * head_dim]` (resolving Gemma4 aliases and sliding-window ring indexing).
    pub fn read_kv_f32(
        &self,
        ctx: &StepCtx,
        layer_idx: usize,
        abs_pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let slot_idx = self
            .plan
            .layers
            .get(layer_idx)
            .and_then(KvLayerPlan::kv_slot_idx)
            .ok_or_else(|| {
                Error::Config(format!(
                    "DeviceKvCache::read_kv_f32: layer {layer_idx} has no KV slot"
                ))
            })?;
        let slot = &self.slots[slot_idx];
        let phys_pos = slot.spec.physical_slot_for(abs_pos)?;
        let n_kv = slot.spec.num_kv_heads;
        let hd = slot.spec.head_dim;
        let kv_dtype = self.plan.kv_dtype;

        let mut k_out = Vec::with_capacity(n_kv * hd);
        let mut v_out = Vec::with_capacity(n_kv * hd);
        for h in 0..n_kv {
            let k_slice = slot.k.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
            let v_slice = slot.v.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
            let kb = ctx.to_host_bytes(&k_slice)?;
            let vb = ctx.to_host_bytes(&v_slice)?;
            k_out.extend(kv_dtype.decode_row_to_f32(&kb, hd)?);
            v_out.extend(kv_dtype.decode_row_to_f32(&vb, hd)?);
        }
        Ok((k_out, v_out))
    }

    /// O(1) sequence rollback for `cr-417` rejected drafts: updates `seq_len` and `d_seq_len`
    /// in-place without freeing or moving any KV buffer VA!
    pub fn truncate(&mut self, ctx: &StepCtx, new_seq_len: usize) -> Result<()> {
        if new_seq_len > self.seq_len {
            return Err(Error::Config(format!(
                "DeviceKvCache::truncate new_seq_len={new_seq_len} > current seq_len={}",
                self.seq_len
            )));
        }
        self.update_seq_len(ctx, new_seq_len)
    }

    pub(crate) fn validate_host_prefix(&self, kv_state: &KvCacheState) -> Result<()> {
        if kv_state.num_layers != self.slots.len() {
            return Err(Error::Config(format!(
                "DeviceKvCache::sync_from_state_machine slot count {} != kv_state layers {}",
                self.slots.len(),
                kv_state.num_layers
            )));
        }
        let seq_len = kv_state.kv_seq_len;
        if seq_len > self.plan.kv_capacity || [ &kv_state.k_cache, &kv_state.v_cache ]
            .into_iter().any(|layers| layers.len() != self.slots.len()
                || layers.iter().zip(&self.slots).any(|(rows, slot)| {
                    rows.len() < seq_len || slot.spec.visible_range(seq_len)
                        .any(|i| rows[i].len() != slot.spec.num_kv_heads * slot.spec.head_dim)
                }))
        {
            return Err(Error::Config("incomplete or incompatible host KV snapshot".into()));
        }
        Ok(())
    }

    /// Materialize a validated snapshot without changing any persistent buffer VA.
    pub fn sync_from_state_machine(&mut self, ctx: &StepCtx, kv_state: &KvCacheState) -> Result<()> {
        self.validate_host_prefix(kv_state)?;
        let seq_len = kv_state.kv_seq_len;
        if seq_len == 0 {
            return self.reset(ctx);
        }
        if self.dirty_rows > seq_len {
            self.stale_end = self.stale_end.max(self.dirty_rows);
        }
        for slot_idx in 0..self.slots.len() {
            let owner_layer = self.slots[slot_idx].spec.owner_layer;
            let visible = self.slots[slot_idx].spec.visible_range(seq_len);
            for pos in visible {
                let k = &kv_state.k_cache[slot_idx][pos];
                let v = &kv_state.v_cache[slot_idx][pos];
                self.scatter_kv_token(ctx, owner_layer, pos, k, v)?;
            }
        }
        self.update_seq_len(ctx, seq_len)
    }
}

// --------------------------------------------------------------------------- Scalar Format Codecs

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return 0x7FC0;
    }
    // Round-to-nearest-even.
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let half_m = (m + 0x0000_1000) >> 13;
        return sign | (half_m as u16);
    }
    let rounded_mant = mant + 0x0000_1000;
    if rounded_mant >= 0x0080_0000 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (mant << 13))
}

use strassen::nn::ggml::f32_to_fp8_e4m3fn_cpu as f32_to_fp8_e4m3fn;

#[inline]
fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        return sign * (f32::from(mant) / 512.0_f32);
    }
    let scale = 2.0_f32.powi(i32::from(exp) - 7);
    sign * (1.0_f32 + f32::from(mant) / 8.0_f32) * scale
}

#[cfg(test)]
mod e4m3_tests {
    use super::*;

    // An independent codebook, constructed from the E4M3FN definition. No f32 bit
    // manipulation and no round trip through the encoder under test.
    fn magnitude(code: u8) -> f32 {
        let exponent = code >> 3;
        let fraction = f32::from(code & 7) / 8.0;
        match (exponent, code & 7) {
            (0, _) => fraction / 64.0,
            (15, 7) => f32::NAN,
            _ => (1.0 + fraction) * 2.0_f32.powi(i32::from(exponent) - 7),
        }
    }

    #[test]
    fn e4m3_all_codes_and_rounding_boundaries() {
        let check = |x: f32, expected: u8| {
            assert_eq!(f32_to_fp8_e4m3fn(x), expected, "input {x:?}");
        };
        check(250.0, 0x78);
        check(0.015, 0x08);
        for sign in [0, 0x80] {
            let signed = |v: f32| if sign == 0 { v } else { -v };
            for code in 0..=127 {
                let value = magnitude(code);
                check(signed(value), if code == 127 { 0x7f } else { code | sign });
                if code < 126 {
                    let halfway = (value + magnitude(code + 1)) / 2.0;
                    check(signed(halfway.next_down()), code | sign);
                    check(signed(halfway), (code + (code & 1)) | sign);
                    check(signed(halfway.next_up()), (code + 1) | sign);
                }
            }
            for x in [448.0, 449.0, 480.0, f32::MAX, f32::INFINITY] {
                check(signed(x), sign | 0x7e);
            }
        }
    }

    #[test]
    fn kv_reset_preserves_finite_invariant_without_realloc_or_touching_future_pages() {
        use crate::config::QwenArch;
        use strassen::{SmArch, engine::Engine};

        let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 1 << 20).unwrap();
        let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3);
        cfg.head_dim = 32;
        for attn in &mut cfg.layer_attention {
            if let LayerAttentionKind::FullAttention { head_dim, .. } = attn { *head_dim = 32; }
        }
        let owner = 0;

        for kv_dtype in [KvDType::F16, KvDType::Bf16, KvDType::Q8_0, KvDType::Q4_0, KvDType::Fp8E4m3] {
            let mut kv = DeviceKvCache::allocate(&ctx, KvCachePlan::from_config(&cfg, kv_dtype, 512, 2, 1).unwrap()).unwrap();
            let (fp_before, anchors_before) = (kv.va_fingerprint(), kv.layer_va_anchors(owner));
            let slot = kv.plan().slot_for_layer(owner).unwrap().clone();
            let kv_dim = slot.num_kv_heads * slot.head_dim;

            for pos in 0..20 {
                let row = vec![(pos as f32 + 1.0) * 0.25; kv_dim];
                kv.scatter_kv_token(&ctx, owner, pos, &row, &row).unwrap();
            }
            kv.update_seq_len(&ctx, 20).unwrap();

            // Inject raw NaN bit patterns into row 15 (simulating dirty/recycled NaN rows, #5046).
            let nan_bytes: Vec<u8> = match kv_dtype {
                KvDType::F16 => (0..slot.head_dim).flat_map(|_| 0x7E00u16.to_le_bytes()).collect(),
                KvDType::Bf16 => (0..slot.head_dim).flat_map(|_| 0x7FC0u16.to_le_bytes()).collect(),
                KvDType::Fp8E4m3 => vec![0x7Fu8; slot.head_dim],
                KvDType::Q8_0 => (0..slot.head_dim / 32).flat_map(|_| { let mut b = [1u8; 34]; b[..2].copy_from_slice(&0x7E00u16.to_le_bytes()); b }).collect(),
                KvDType::Q4_0 => (0..slot.head_dim / 32).flat_map(|_| { let mut b = [0x99u8; 18]; b[..2].copy_from_slice(&0x7E00u16.to_le_bytes()); b }).collect(),
            };
            let nan_host = Tensor::from_host_bytes(nan_bytes, [1, 1, 1, slot.row_storage_elems], kv_dtype.storage_dtype()).unwrap();
            let sentinel_host = Tensor::from_host_bytes(
                kv_dtype.encode_f32_row(&vec![1.5_f32; slot.head_dim]).unwrap(),
                [1, 1, 1, slot.row_storage_elems], kv_dtype.storage_dtype(),
            ).unwrap();
            {
                let (k_buf, v_buf) = kv.layer_kv_mut(owner).unwrap();
                for h in 0..slot.num_kv_heads {
                    copy_into(&ctx, &nan_host, &mut k_buf.narrow(0, 0, 1).unwrap().narrow(1, h, 1).unwrap().narrow(2, 15, 1).unwrap()).unwrap();
                    copy_into(&ctx, &nan_host, &mut v_buf.narrow(0, 0, 1).unwrap().narrow(1, h, 1).unwrap().narrow(2, 15, 1).unwrap()).unwrap();
                }
                // Sentinel in unused future page (row 300 >= dirty_rows=20) proves reset/scrub never touches future pages.
                copy_into(&ctx, &sentinel_host, &mut k_buf.narrow(0, 0, 1).unwrap().narrow(1, 0, 1).unwrap().narrow(2, 300, 1).unwrap()).unwrap();
                copy_into(&ctx, &sentinel_host, &mut v_buf.narrow(0, 0, 1).unwrap().narrow(1, 0, 1).unwrap().narrow(2, 300, 1).unwrap()).unwrap();
            }
            assert!(kv.read_kv_f32(&ctx, owner, 15).unwrap().1.iter().any(|v| v.is_nan()));

            kv.reset(&ctx).unwrap();
            assert_eq!((kv.va_fingerprint(), kv.layer_va_anchors(owner), kv.seq_len(), kv.stale_rows(), kv.last_scrubbed_rows()),
                (fp_before, anchors_before, 0, 20, 0));

            // Next turn writes 5 rows -> lazily zeros ONLY [5..20), clearing NaN at row 15 while preserving future row 300.
            for pos in 0..5 {
                let row = vec![-0.5_f32 * (pos as f32 + 1.0); kv_dim];
                kv.scatter_kv_token(&ctx, owner, pos, &row, &row).unwrap();
            }
            kv.update_seq_len(&ctx, 5).unwrap();
            assert_eq!((kv.va_fingerprint(), kv.stale_rows(), kv.last_scrubbed_rows()), (fp_before, 0, 15));
            for pos in 5..KV_CAPACITY_ALIGN {
                let (k, v) = kv.read_kv_f32(&ctx, owner, pos).unwrap();
                assert!(k.iter().chain(&v).all(|&x| x == 0.0 && x.is_finite()), "{kv_dtype:?} row {pos} non-zero/non-finite");
            }
            let (k300, v300) = kv.read_kv_f32(&ctx, owner, 300).unwrap();
            assert!(k300[..slot.head_dim].iter().all(|&x| x != 0.0) && v300[..slot.head_dim].iter().all(|&x| x != 0.0));

            // Overwriting >= stale_rows scrubs 0 rows.
            kv.reset(&ctx).unwrap();
            kv.update_seq_len(&ctx, 30).unwrap();
            assert_eq!((kv.stale_rows(), kv.last_scrubbed_rows()), (0, 0));
        }

        // Sliding-window ring slot clamps stale_rows cleanly to physical_capacity.
        let mut swa_cfg = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
        for attn in &mut swa_cfg.layer_attention {
            if let LayerAttentionKind::FullAttention { sliding_window: Some(w), .. } = attn { *w = 128; }
        }
        let mut swa_kv = DeviceKvCache::allocate(&ctx, KvCachePlan::from_config(&swa_cfg, KvDType::F16, 512, 2, 1).unwrap()).unwrap();
        let swa_cap = swa_kv.plan().slot_for_layer(0).unwrap().physical_capacity;
        swa_kv.update_seq_len(&ctx, swa_cap + 16).unwrap();
        swa_kv.reset(&ctx).unwrap();
        swa_kv.update_seq_len(&ctx, 8).unwrap();
        assert_eq!(swa_kv.stale_rows(), 0);
        for pos in 8..swa_cap {
            let (k, v) = swa_kv.read_kv_f32(&ctx, 0, pos).unwrap();
            assert!(k.iter().chain(&v).all(|&x| x == 0.0 && x.is_finite()));
        }
    }
}
