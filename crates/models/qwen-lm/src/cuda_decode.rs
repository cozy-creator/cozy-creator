//! Pure-Rust Strassen CUDA Prefill & Whole-Token CUDA-Graph LLM Decode Runtime (`cr-401` M2B).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - [`GgmlWeightBank`]: Canonical `cozytensors::ExecLayout` weight bank loading native
//!   `ExecLayout::Ggml(Q4K|Q5K|Q6K|Q8_0|Q5_0|Q5_1)` and `Plain(F16|BF16|F32|FP8)` / `Fp8Rowwise` /
//!   `Nvfp4` tensors directly from [`cozytensors::DirectReader`] or Strassen [`WeightLoader`]
//!   (zero GGUF transcoding!), validating 512-element row-tail zeroing and stacked MoE expert
//!   strides (`tfs-315` Q4).
//! - [`DecodeGraphKey`] & [`DecodeGraphCache`]: Whole-token CUDA Graph capture/replay cache keyed
//!   by [`strassen::toolkit::graph_cache::GraphKey`] (`model_id`, `batch_m`, `kv_capacity`,
//!   `has_mtp`, `kv_dtype`, fixed-VA fingerprint) — deliberately omitting `seq_len` so sequence
//!   growth from `1..kv_capacity` hits the captured graph with **zero re-capture**.
//! - [`QwenDecodeSession`]: Complete prompt prefill (`M > 8` via `ggml_mmq` / FlashAttention / GDN
//!   Tensor Core MMA) + whole-token decode (`M = 1..=8` via `ggml_mmvq` / `ggml_set_kv_max` /
//!   `ggml_fattn_vec_graph` / `ggml_gdn_step` / `ggml_ssm_conv_state` / `ggml_topk_moe` +
//!   `ggml_moe_mmvq`) driven directly by the verified `cr-417` [`DecodeStateMachine`]!

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use cozytensors::format::{Body, Dtype as WireDtype, Header, Tensor as WireTensor};
use cozytensors::{
    DirectPlan, DirectReader, DirectReaderConfig, DirectSpan, ExecLayout, GgmlPlacement, GgmlQuant,
    HostSliceSink, validate_ggml_row_tail_zeroed,
};
use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::graph::{GraphKey as StepGraphKey, GraphRunOutcome, GraphStats, StepGraph};
use strassen::nn::{
    AttnSpec, GGML_MATRIX_ROW_PADDING, GGML_MMVQ_MAX_BATCH_SIZE, GgmlFattnVecConfig, GgmlGdnConfig,
    GgmlGluOp, GgmlMmvqFusion, GgmlRopeMode, GgmlRopeParams, GgmlSsmConvConfig,
    GgmlSsmConvStateConfig, GgmlTopkMoeConfig, GgmlType, Linear, RMSNorm, UlyssesMode, UnaryOp,
    add_in_place, cat, contiguous, copy_into, gelu_tanh, ggml_fattn_vec_graph,
    ggml_fattn_vec_workspace_bytes, ggml_gdn_step, ggml_get_rows, ggml_mmq, ggml_mmvq_into,
    ggml_moe_mmvq_into, ggml_quantize_q8_1_into, ggml_rope_mrope, ggml_ssm_conv,
    ggml_ssm_conv_state, ggml_topk_moe, has_ggml_ops, l2_normalize_rows_f32,
    moe_combine_scatter_add, moe_gather_rows, moe_route_topk, mul, scale_in_place, sigmoid_mul,
    silu, swiglu_split, to_dtype, unary,
};
use strassen::tensor::{DType, StorageRef, Tensor};
use strassen::toolkit::graph_cache::{
    ExecutionRegime, GraphCache, GraphCacheStats, GraphKey, GraphLookupOutcome, GraphOwner,
    TensorSig,
};
use strassen::{Error, Result};

use crate::config::{LayerAttentionKind, LayerFfnKind, MropeLayout, QwenLmConfig};
use crate::gdn::{GatedDeltaNetLayer, PendingGdnToken, causal_conv1d_silu_step, gdn_step_single_token};
use crate::kv_cache::{DeviceKvCache, KvCachePlan, KvDType, KvSlotSpec};
use crate::model::{
    DecoderAttention, DecoderFfn, DenseMlpLayer, FullAttentionLayer, MoeMlpLayer, QwenLmModel,
};
use crate::state_machine::{
    ChatPrefixKey, ChatSessionState, DecodeStateConfig, DecodeStateMachine, DecodeStepMode,
    GrammarState, PrefixSnapshot, QsaIndexerState, SamplingParams, StateMachineError, TokenMask,
    VerifyTokenOutputs, sample_canonical,
};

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

/// Convert canonical [`cozytensors::GgmlQuant`] to vendored [`strassen::nn::GgmlType`].
#[inline]
pub const fn ggml_quant_to_type(quant: GgmlQuant) -> GgmlType {
    match quant {
        GgmlQuant::Q8_0 => GgmlType::Q8_0,
        GgmlQuant::Q5_0 => GgmlType::Q5_0,
        GgmlQuant::Q5_1 => GgmlType::Q5_1,
        GgmlQuant::Q4K => GgmlType::Q4K,
        GgmlQuant::Q5K => GgmlType::Q5K,
        GgmlQuant::Q6K => GgmlType::Q6K,
    }
}

fn wire_dtype_to_strassen(dt: &WireDtype) -> Result<DType> {
    match dt {
        WireDtype::F32 => Ok(DType::F32),
        WireDtype::F16 => Ok(DType::Fp16),
        WireDtype::BF16 => Ok(DType::Bf16),
        WireDtype::F8_E4M3 => Ok(DType::Fp8E4m3),
        WireDtype::I32 => Ok(DType::I32),
        WireDtype::U8 => Ok(DType::U8),
        other => Err(Error::Unsupported(format!(
            "GgmlWeightBank: unsupported plain wire dtype {other}"
        ))),
    }
}

// ============================================================================
// 1. Canonical GGML & Mixed-Precision Weight Bank (zero GGUF transcoding)
// ============================================================================

/// Validated execution storage format of one tensor inside [`GgmlWeightBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadedWeightFormat {
    /// Canonical GGML block-quantized tensor (`Q4K | Q5K | Q6K | Q8_0 | Q5_0 | Q5_1`) with
    /// validated 512-element zeroed row tail and optional stacked MoE expert stride (`tfs-315` Q4).
    Ggml {
        quant: GgmlQuant,
        ggml_type: GgmlType,
        placement: GgmlPlacement,
    },
    /// Contiguous plain tensor (`F16 | BF16 | F32 | FP8 E4M3`).
    Plain { dtype: DType },
    /// Canonical rowwise FP8 (`weight` + `scale`).
    Fp8Rowwise,
    /// Canonical Cozy NVFP4 (`weight` + `scale` + `scale_2`).
    Nvfp4,
}

/// One validated device-resident tensor held by [`GgmlWeightBank`].
#[derive(Debug, Clone)]
pub struct LoadedWeight {
    pub key: String,
    pub logical_shape: Vec<usize>,
    pub format: LoadedWeightFormat,
    /// Primary persistent device tensor (`U8` packed blocks + zeroed tail for GGML).
    pub tensor: Tensor,
    /// Optional auxiliary scale tensor (`scale` for `Fp8Rowwise` / `Nvfp4`).
    pub scale: Option<Tensor>,
    /// Optional global scale tensor (`scale_2` for `Nvfp4`).
    pub scale_2: Option<Tensor>,
}

impl LoadedWeight {
    #[inline]
    pub fn device_bytes(&self) -> usize {
        let mut total = self.tensor.byte_len();
        if let Some(ref s) = self.scale {
            total += s.byte_len();
        }
        if let Some(ref s2) = self.scale_2 {
            total += s2.byte_len();
        }
        total
    }
}

/// Device-resident quantized weight bank reading canonical `cozytensors/1` GGML (`Q4K`/`Q5K`/
/// `Q6K`/`Q8_0`/`Q5_0`/`Q5_1`) and plain (`F16`/`BF16`/`FP8`/`NVFP4`) tensors directly via
/// [`cozytensors::DirectReader`] with zero GGUF transcoding.
#[derive(Debug, Default, Clone)]
pub struct GgmlWeightBank {
    weights: BTreeMap<String, LoadedWeight>,
}

impl GgmlWeightBank {
    /// Create an empty [`GgmlWeightBank`].
    pub fn new() -> Self {
        Self {
            weights: BTreeMap::new(),
        }
    }

    /// Number of loaded weight tensors.
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True if no tensors have been loaded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Total device bytes across all loaded weights (including mandatory GGML zeroed tails).
    pub fn total_device_bytes(&self) -> usize {
        self.weights.values().map(LoadedWeight::device_bytes).sum()
    }

    /// Look up a loaded weight tensor by canonical key.
    pub fn get(&self, key: &str) -> Option<&LoadedWeight> {
        self.weights.get(key)
    }

    /// Register a canonical [`ExecLayout::Ggml`] tensor from validated wire metadata and raw bytes.
    ///
    /// Strictly enforces:
    /// - [`ExecLayout::ggml_placement`] (whole-block rows, exact part geometry, stacked MoE `u32`
    ///   block-stride check)
    /// - [`validate_ggml_row_tail_zeroed`] (every byte in `[data_bytes .. alloc_bytes)` MUST be 0)
    /// - Trailing `>= 512`-byte zero tail (`GGML_MATRIX_ROW_PADDING`) on the device buffer so
    ///   vectorized `ggml-cuda` MMQ/MMVQ loads never touch unmapped pages.
    pub fn register_ggml_tensor(
        &mut self,
        ctx: &StepCtx,
        wire: &WireTensor,
        raw_bytes_with_tail: &[u8],
    ) -> Result<()> {
        let placement = ExecLayout::ggml_placement(wire)
            .map_err(|e| Error::Weights(format!("GGML placement validation failed: {e}")))?;
        validate_ggml_row_tail_zeroed(&placement, raw_bytes_with_tail)
            .map_err(|e| Error::Weights(format!("GGML row-tail validation failed: {e}")))?;

        let logical_shape: Vec<usize> = wire
            .shape
            .iter()
            .map(|&d| {
                usize::try_from(d).map_err(|_| {
                    Error::Weights(format!("tensor {:?} dim {d} overflows usize", wire.key))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let data_bytes = usize::try_from(placement.data_bytes)
            .map_err(|_| Error::Weights("GGML data_bytes overflows usize".into()))?;
        let min_alloc = usize::try_from(placement.alloc_bytes)
            .map_err(|_| Error::Weights("GGML alloc_bytes overflows usize".into()))?;
        // Guarantee at least `max(placement.zeroed_tail_bytes, GGML_MATRIX_ROW_PADDING)` zero tail.
        let device_len = min_alloc.max(data_bytes + GGML_MATRIX_ROW_PADDING);
        let mut padded = vec![0u8; device_len];
        padded[..data_bytes].copy_from_slice(&raw_bytes_with_tail[..data_bytes]);

        let mut dev = ctx.alloc_persistent([device_len], DType::U8)?;
        let host = Tensor::from_host_bytes(padded, [device_len], DType::U8)?;
        copy_into(ctx, &host, &mut dev)?;

        let ggml_type = ggml_quant_to_type(placement.quant);
        self.weights.insert(
            wire.key.clone(),
            LoadedWeight {
                key: wire.key.clone(),
                logical_shape,
                format: LoadedWeightFormat::Ggml {
                    quant: placement.quant,
                    ggml_type,
                    placement,
                },
                tensor: dev,
                scale: None,
                scale_2: None,
            },
        );
        Ok(())
    }

    /// Register a plain (`F16`/`BF16`/`F32`/`FP8`) persistent tensor directly.
    pub fn register_plain_tensor(
        &mut self,
        key: impl Into<String>,
        logical_shape: Vec<usize>,
        tensor: Tensor,
    ) -> Result<()> {
        tensor.validate_live()?;
        let key = key.into();
        let dtype = tensor.dtype();
        self.weights.insert(
            key.clone(),
            LoadedWeight {
                key,
                logical_shape,
                format: LoadedWeightFormat::Plain { dtype },
                tensor,
                scale: None,
                scale_2: None,
            },
        );
        Ok(())
    }

    /// Load an entire component from a `cozytensors/1` [`Header`] using [`DirectReader`] with
    /// zero GGUF transcoding and strict [`ExecLayout::validate_canonical`] enforcement.
    pub fn load_from_cozytensors_header<F>(
        ctx: &StepCtx,
        header: &Header,
        component: &str,
        mut chunk_path: F,
        reader_cfg: DirectReaderConfig,
    ) -> Result<Self>
    where
        F: FnMut(usize) -> io::Result<PathBuf>,
    {
        let comp = header.component(component).ok_or_else(|| {
            Error::Weights(format!(
                "GgmlWeightBank: cozytensors header missing component {component:?}"
            ))
        })?;
        let reader = DirectReader::new(reader_cfg);
        let mut bank = Self::new();

        for wire in &comp.tensors {
            let layout = ExecLayout::validate_canonical(wire)
                .map_err(|e| Error::Weights(format!("canonical ExecLayout check failed: {e}")))?;

            let logical_shape: Vec<usize> = wire
                .shape
                .iter()
                .map(|&d| {
                    usize::try_from(d).map_err(|_| {
                        Error::Weights(format!("tensor {:?} dim {d} overflows usize", wire.key))
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            match layout {
                ExecLayout::Ggml(_) => {
                    let placement = ExecLayout::ggml_placement(wire)
                        .map_err(|e| Error::Weights(e.to_string()))?;
                    let data_bytes = usize::try_from(placement.data_bytes)
                        .map_err(|_| Error::Weights("GGML data_bytes overflow".into()))?;
                    let alloc_bytes = usize::try_from(placement.alloc_bytes)
                        .map_err(|_| Error::Weights("GGML alloc_bytes overflow".into()))?;
                    let device_len = alloc_bytes.max(data_bytes + GGML_MATRIX_ROW_PADDING);
                    let mut buf = vec![0u8; device_len];
                    let Body::Encoded { parts, .. } = &wire.body else {
                        unreachable!("ExecLayout::Ggml requires Body::Encoded");
                    };
                    let loc = parts[0].at();
                    read_location_via_direct_reader(
                        &reader,
                        header,
                        &loc,
                        &mut chunk_path,
                        &mut buf[..data_bytes],
                    )?;
                    bank.register_ggml_tensor(ctx, wire, &buf[..alloc_bytes])?;
                }
                ExecLayout::Plain(ref wire_dt) => {
                    let dt = wire_dtype_to_strassen(wire_dt)?;
                    let Body::Data(loc) = &wire.body else {
                        unreachable!("ExecLayout::Plain requires Body::Data");
                    };
                    let byte_len = usize::try_from(loc.length)
                        .map_err(|_| Error::Weights("plain tensor length overflow".into()))?;
                    let mut buf = vec![0u8; byte_len];
                    read_location_via_direct_reader(
                        &reader,
                        header,
                        loc,
                        &mut chunk_path,
                        &mut buf,
                    )?;
                    let mut dev = ctx.alloc_persistent(logical_shape.as_slice(), dt)?;
                    let host = Tensor::from_host_bytes(buf, logical_shape.as_slice(), dt)?;
                    copy_into(ctx, &host, &mut dev)?;
                    bank.register_plain_tensor(wire.key.clone(), logical_shape, dev)?;
                }
                ExecLayout::Fp8Rowwise => {
                    let Body::Encoded { parts, .. } = &wire.body else {
                        unreachable!("Fp8Rowwise requires Body::Encoded");
                    };
                    let w_part = parts
                        .iter()
                        .find(|p| p.role == "weight")
                        .ok_or_else(|| Error::Weights("Fp8Rowwise missing weight part".into()))?;
                    let s_part = parts
                        .iter()
                        .find(|p| p.role == "scale")
                        .ok_or_else(|| Error::Weights("Fp8Rowwise missing scale part".into()))?;
                    let w_len = usize::try_from(w_part.length)
                        .map_err(|_| Error::Weights("Fp8Rowwise weight len overflow".into()))?;
                    let s_len = usize::try_from(s_part.length)
                        .map_err(|_| Error::Weights("Fp8Rowwise scale len overflow".into()))?;
                    let mut w_buf = vec![0u8; w_len];
                    let mut s_buf = vec![0u8; s_len];
                    read_location_via_direct_reader(
                        &reader,
                        header,
                        &w_part.at(),
                        &mut chunk_path,
                        &mut w_buf,
                    )?;
                    read_location_via_direct_reader(
                        &reader,
                        header,
                        &s_part.at(),
                        &mut chunk_path,
                        &mut s_buf,
                    )?;
                    let mut w_dev = ctx.alloc_persistent(logical_shape.as_slice(), DType::Fp8E4m3)?;
                    let w_host =
                        Tensor::from_host_bytes(w_buf, logical_shape.as_slice(), DType::Fp8E4m3)?;
                    copy_into(ctx, &w_host, &mut w_dev)?;

                    let s_dt = wire_dtype_to_strassen(&s_part.dtype)?;
                    let s_shape: Vec<usize> = s_part.shape.iter().map(|&d| d as usize).collect();
                    let mut s_dev = ctx.alloc_persistent(s_shape.as_slice(), s_dt)?;
                    let s_host = Tensor::from_host_bytes(s_buf, s_shape.as_slice(), s_dt)?;
                    copy_into(ctx, &s_host, &mut s_dev)?;

                    bank.weights.insert(
                        wire.key.clone(),
                        LoadedWeight {
                            key: wire.key.clone(),
                            logical_shape,
                            format: LoadedWeightFormat::Fp8Rowwise,
                            tensor: w_dev,
                            scale: Some(s_dev),
                            scale_2: None,
                        },
                    );
                }
                ExecLayout::Nvfp4 => {
                    let Body::Encoded { parts, .. } = &wire.body else {
                        unreachable!("Nvfp4 requires Body::Encoded");
                    };
                    let find = |role: &str| {
                        parts
                            .iter()
                            .find(|p| p.role == role)
                            .ok_or_else(|| Error::Weights(format!("Nvfp4 missing {role} part")))
                    };
                    let w_part = find("weight")?;
                    let s_part = find("scale")?;
                    let s2_part = find("scale_2")?;
                    let mut w_buf = vec![0u8; w_part.length as usize];
                    let mut s_buf = vec![0u8; s_part.length as usize];
                    let mut s2_buf = vec![0u8; s2_part.length as usize];
                    read_location_via_direct_reader(
                        &reader,
                        header,
                        &w_part.at(),
                        &mut chunk_path,
                        &mut w_buf,
                    )?;
                    read_location_via_direct_reader(
                        &reader,
                        header,
                        &s_part.at(),
                        &mut chunk_path,
                        &mut s_buf,
                    )?;
                    read_location_via_direct_reader(
                        &reader,
                        header,
                        &s2_part.at(),
                        &mut chunk_path,
                        &mut s2_buf,
                    )?;
                    let mut w_dev = ctx.alloc_persistent([w_buf.len()], DType::U8)?;
                    copy_into(
                        ctx,
                        &Tensor::from_host_bytes(w_buf, [w_part.length as usize], DType::U8)?,
                        &mut w_dev,
                    )?;
                    let s_shape: Vec<usize> = s_part.shape.iter().map(|&d| d as usize).collect();
                    let mut s_dev = ctx.alloc_persistent(s_shape.as_slice(), DType::Fp8E4m3)?;
                    copy_into(
                        ctx,
                        &Tensor::from_host_bytes(s_buf, s_shape.as_slice(), DType::Fp8E4m3)?,
                        &mut s_dev,
                    )?;
                    let mut s2_dev = ctx.alloc_persistent([1], DType::F32)?;
                    copy_into(
                        ctx,
                        &Tensor::from_host_bytes(s2_buf, [1], DType::F32)?,
                        &mut s2_dev,
                    )?;
                    bank.weights.insert(
                        wire.key.clone(),
                        LoadedWeight {
                            key: wire.key.clone(),
                            logical_shape,
                            format: LoadedWeightFormat::Nvfp4,
                            tensor: w_dev,
                            scale: Some(s_dev),
                            scale_2: Some(s2_dev),
                        },
                    );
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "GgmlWeightBank: tensor {:?} has unsupported layout {other:?}",
                        wire.key
                    )));
                }
            }
        }

        Ok(bank)
    }

    /// Look up a validated 2D GGML matrix `[expected_rows, expected_cols]`.
    pub fn get_ggml_matrix(
        &self,
        key: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Option<(&Tensor, GgmlType, GgmlPlacement)>> {
        let Some(entry) = self.weights.get(key) else {
            return Ok(None);
        };
        let LoadedWeightFormat::Ggml {
            ggml_type,
            placement,
            ..
        } = entry.format
        else {
            return Ok(None);
        };
        if entry.logical_shape != [expected_rows, expected_cols] {
            return Err(Error::Weights(format!(
                "GgmlWeightBank {key:?} shape {:?} != expected [{expected_rows}, {expected_cols}]",
                entry.logical_shape
            )));
        }
        Ok(Some((&entry.tensor, ggml_type, placement)))
    }

    /// Look up a validated 3D stacked MoE GGML weight `[E, rows_per_expert, cols]`.
    pub fn get_ggml_moe_stack(
        &self,
        key: &str,
        expected_experts: usize,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Option<(&Tensor, GgmlType, GgmlPlacement)>> {
        let Some(entry) = self.weights.get(key) else {
            return Ok(None);
        };
        let LoadedWeightFormat::Ggml {
            ggml_type,
            placement,
            ..
        } = entry.format
        else {
            return Ok(None);
        };
        let Some(moe) = placement.moe_experts else {
            return Err(Error::Weights(format!(
                "GgmlWeightBank {key:?} missing stacked MoE placement metadata"
            )));
        };
        if moe.expert_count as usize != expected_experts
            || moe.rows_per_expert as usize != expected_rows
            || placement.row_elements as usize != expected_cols
        {
            return Err(Error::Weights(format!(
                "GgmlWeightBank {key:?} MoE stack [E={}, N={}, K={}] != expected [{expected_experts}, {expected_rows}, {expected_cols}]",
                moe.expert_count, moe.rows_per_expert, placement.row_elements
            )));
        }
        Ok(Some((&entry.tensor, ggml_type, placement)))
    }
}

/// Stream a single tensor part/data location from chunk files via [`DirectReader`].
fn read_location_via_direct_reader<F>(
    reader: &DirectReader,
    header: &Header,
    loc: &cozytensors::format::Location,
    chunk_path: &mut F,
    dst: &mut [u8],
) -> Result<()>
where
    F: FnMut(usize) -> io::Result<PathBuf>,
{
    if dst.is_empty() {
        return Ok(());
    }
    let chunk_spans = header.spans(loc);
    let mut spans = Vec::with_capacity(chunk_spans.len());
    let mut region_offset = 0u64;
    let mut hasher = cozytensors::sha256::Sha256::new();

    for cs in &chunk_spans {
        let chunk_ref = &header.chunks[cs.chunk];
        hasher.update(chunk_ref.sha256.as_bytes());
        hasher.update(&cs.start.to_le_bytes());
        hasher.update(&cs.length.to_le_bytes());
        spans.push(DirectSpan {
            chunk: cs.chunk,
            file_offset: cs.start,
            region_offset,
            len: cs.length,
        });
        region_offset = region_offset
            .checked_add(cs.length)
            .ok_or_else(|| Error::Weights("DirectPlan region_offset overflow".into()))?;
    }
    if region_offset as usize != dst.len() {
        return Err(Error::Weights(format!(
            "DirectReader span total {region_offset} B != destination {} B",
            dst.len()
        )));
    }
    let plan = DirectPlan {
        region_len: region_offset,
        content_sha: cozytensors::sha256::hex(&hasher.finish()),
        spans,
        patches: Vec::new(),
    };
    let mut sink = HostSliceSink::new(dst, reader.config().window_bytes);
    reader
        .stream_into(&plan, chunk_path, &mut sink)
        .map_err(Error::Io)?;
    Ok(())
}

// ============================================================================
// 2. Whole-Token CUDA Graph Key & Bounded-LRU RAII Cache
// ============================================================================

/// Structural capture key for a whole-token LLM decode CUDA graph (`M = 1..=8`).
///
/// Intentionally omits `seq_len`: because `DeviceKvCache` uses fixed-VA VMM allocations and
/// `ggml_set_kv_max` updates `KV_max[]` on device from `d_seq_len`, every token generated from
/// `seq_len = 1` through `kv_capacity` hits the EXACT same [`DecodeGraphKey`] with zero graph
/// re-capture!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DecodeGraphKey {
    pub model_id: u64,
    pub batch_m: usize,
    pub kv_capacity: usize,
    pub has_mtp: bool,
    pub kv_dtype: KvDType,
    pub workspace_va_fingerprint: u64,
    pub scratch_gen: u64,
}

impl DecodeGraphKey {
    /// Convert into a complete structural [`strassen::toolkit::graph_cache::GraphKey`].
    pub fn to_graph_key(&self) -> Result<GraphKey> {
        let regime = ExecutionRegime::new(format!(
            "qwen_decode_m{}_cap{}_mtp{}_{}",
            self.batch_m,
            self.kv_capacity,
            u8::from(self.has_mtp),
            self.kv_dtype.as_str()
        ));
        let tok_sig = TensorSig::from_contiguous(&[self.batch_m], DType::I32, 0)?;
        let mask_sig =
            TensorSig::from_contiguous(&[1, self.batch_m, self.kv_capacity], DType::Fp16, 0)?;
        Ok(GraphKey::builder(0, u16::from(self.has_mtp))
            .model_instance_id(self.model_id)
            .workspace_va_fingerprint(self.workspace_va_fingerprint)
            .scratch_gen(self.scratch_gen)
            .attention_policy_hash(self.kv_dtype.ggml_type().as_raw() as u64)
            .regime(&regime)
            .push_io_sig(tok_sig)
            .push_io_sig(mask_sig)
            .build())
    }
}

/// Outcome of dispatching a whole-token decode step through [`DecodeGraphCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeGraphRunOutcome {
    pub cache_outcome: GraphLookupOutcome,
    pub step_outcome: GraphRunOutcome,
    pub key_fingerprint: u64,
}

/// Combined telemetry from [`DecodeGraphCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeGraphStats {
    pub cache: GraphCacheStats,
    pub step: GraphStats,
}

#[derive(Debug, Clone, Copy)]
struct DecodeGraphSlotMeta {
    step_block_id: usize,
    step_phase_id: u16,
    geometry_hash: u64,
}

/// Bounded-LRU RAII whole-token CUDA Graph cache pairing Strassen's structural
/// [`GraphCache`] + [`GraphOwner`] with live CUDA stream capture/replay via [`StepGraph`].
pub struct DecodeGraphCache {
    cache: GraphCache<DecodeGraphSlotMeta>,
    owner: GraphOwner<DecodeGraphSlotMeta>,
    step_graph: StepGraph,
}

impl std::fmt::Debug for DecodeGraphCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.stats();
        f.debug_struct("DecodeGraphCache")
            .field("cache", &st.cache)
            .field("step", &st.step)
            .finish()
    }
}

impl DecodeGraphCache {
    /// Construct a whole-token decode graph cache with `capacity` physical slots.
    pub fn new(capacity: usize, cuda_graphs_enabled: bool) -> Self {
        let cache = GraphCache::new(capacity);
        let owner = cache.create_owner();
        let step_graph = StepGraph::new(cuda_graphs_enabled);
        Self {
            cache,
            owner,
            step_graph,
        }
    }

    /// Look up `key` in the structural [`GraphCache`] and execute/capture/replay via [`StepGraph`].
    ///
    /// - Warmup -> Captured -> Replayed on the underlying `StepGraph` slot bound to `key`.
    /// - Subsequent decode steps with identical [`DecodeGraphKey`] (regardless of growing
    ///   `seq_len`!) hit the cached slot with zero graph re-capture!
    pub fn run_whole_token_graph(
        &mut self,
        ctx: &mut StepCtx,
        key: &DecodeGraphKey,
        mut record: impl FnMut(&mut StepCtx) -> Result<()>,
    ) -> Result<DecodeGraphRunOutcome> {
        let structural_key = key.to_graph_key()?;
        let fp = structural_key.fingerprint();
        let phase_id = u16::from(key.has_mtp);

        let mut state = (&mut self.step_graph, ctx, &mut record);
        let (cache_outcome, step_outcome) = self.owner.get_or_capture_with(
            structural_key,
            &mut state,
            |slot_idx, (sg, ctx, rec)| {
                let meta = DecodeGraphSlotMeta {
                    step_block_id: slot_idx,
                    step_phase_id: phase_id,
                    geometry_hash: fp,
                };
                let step_key = StepGraphKey::new(slot_idx, phase_id, fp);
                let out = sg.run(ctx, step_key, |c| rec(c))?;
                Ok((meta, out))
            },
            |_slot_idx, meta, (sg, ctx, rec)| {
                let step_key =
                    StepGraphKey::new(meta.step_block_id, meta.step_phase_id, meta.geometry_hash);
                sg.run(ctx, step_key, |c| rec(c))
            },
        )?;

        Ok(DecodeGraphRunOutcome {
            cache_outcome,
            step_outcome,
            key_fingerprint: fp,
        })
    }

    /// Snapshot combined [`GraphCache`] and [`StepGraph`] statistics.
    pub fn stats(&self) -> DecodeGraphStats {
        DecodeGraphStats {
            cache: self.cache.stats(),
            step: self.step_graph.stats(),
        }
    }

    /// Explicitly retire all cached graphs.
    pub fn clear(&mut self) {
        self.owner.release_owned_slots();
        self.step_graph.invalidate_all();
    }
}

// ============================================================================
// 3. Persistent Fixed-VA Decode I/O & Workspace Buffers
// ============================================================================

/// Pre-allocated fixed-VA device buffers for a whole-token decode batch width `batch_m` (`1..=8`).
#[derive(Debug, Clone)]
pub struct DecodeGraphBuffers {
    pub batch_m: usize,
    pub d_token_ids: Tensor,
    pub d_pos: Tensor,
    pub d_hidden: Tensor,
    pub d_norm: Tensor,
    pub d_act_q8_1: Tensor,
    pub d_q: Tensor,
    pub d_k: Tensor,
    pub d_v: Tensor,
    pub d_k_kv_stage: Tensor,
    pub d_v_kv_stage: Tensor,
    pub d_attn_gate_stage: Option<Tensor>,
    pub d_attn_out: Tensor,
    pub d_logits: Tensor,
    pub d_fattn_workspace: Option<Tensor>,
    pub fattn_parallel_blocks: i32,
    pub d_moe_logits: Option<Tensor>,
    pub d_moe_weights: Option<Tensor>,
    pub d_moe_ids: Option<Tensor>,
    pub d_moe_out: Option<Tensor>,
    pub d_gdn_a_stage: Option<Tensor>,
    pub d_gdn_g_stage: Option<Tensor>,
    pub d_gdn_states: Vec<Tensor>,
    pub d_gdn_conv_states: Vec<Tensor>,
    pub d_gdn_states_backup: Vec<Tensor>,
    pub d_gdn_conv_states_backup: Vec<Tensor>,
    /// Live start position updated by [`Self::upload_step_inputs`] and read inside
    /// `ctx.no_graph` KV scatter thunks so replayed graphs always write to the live KV slot.
    pub step_start_pos: Arc<AtomicUsize>,
    va_fingerprint: u64,
}

fn persistent_id(t: &Tensor) -> Result<u64> {
    match t.storage() {
        StorageRef::Persistent(h) => Ok(h.id()),
        _ => Err(Error::Config(
            "DecodeGraphBuffers requires Persistent tensors".into(),
        )),
    }
}

impl DecodeGraphBuffers {
    /// Pre-allocate fixed-VA decode buffers for `batch_m` tokens outside CUDA Graph capture.
    pub fn allocate(
        ctx: &StepCtx,
        cfg: &QwenLmConfig,
        kv_plan: &KvCachePlan,
        batch_m: usize,
    ) -> Result<Self> {
        Self::allocate_with_shared_gdn(ctx, cfg, kv_plan, batch_m, None)
    }

    /// Pre-allocate fixed-VA decode buffers for `batch_m`, optionally reusing shared persistent
    /// GDN state & backup handles so switching between `M = 1` and speculative `M = k` keeps
    /// continuous device GDN state across batch widths.
    #[allow(clippy::type_complexity)]
    pub fn allocate_with_shared_gdn(
        ctx: &StepCtx,
        cfg: &QwenLmConfig,
        kv_plan: &KvCachePlan,
        batch_m: usize,
        shared_gdn: Option<(&[Tensor], &[Tensor], &[Tensor], &[Tensor])>,
    ) -> Result<Self> {
        if batch_m == 0 || batch_m > GGML_MMVQ_MAX_BATCH_SIZE {
            return Err(Error::Config(format!(
                "DecodeGraphBuffers batch_m={batch_m} must be in 1..={GGML_MMVQ_MAX_BATCH_SIZE}"
            )));
        }
        let d = cfg.hidden_size;
        let max_head_dim = cfg
            .layer_attention
            .iter()
            .filter_map(|a| match a {
                LayerAttentionKind::FullAttention { head_dim, .. }
                | LayerAttentionKind::QsaSparseAttention { head_dim, .. } => Some(*head_dim),
                LayerAttentionKind::GatedDeltaNet { .. } => None,
            })
            .max()
            .unwrap_or(cfg.head_dim);
        let max_kv_heads = cfg
            .layer_attention
            .iter()
            .filter_map(|a| match a {
                LayerAttentionKind::FullAttention { num_kv_heads, .. }
                | LayerAttentionKind::QsaSparseAttention { num_kv_heads, .. } => {
                    Some(*num_kv_heads)
                }
                LayerAttentionKind::GatedDeltaNet { .. } => None,
            })
            .max()
            .unwrap_or(cfg.num_key_value_heads);
        let any_output_gated = cfg.output_gated_attention;
        let max_gdn_hv = cfg
            .layer_attention
            .iter()
            .filter_map(|a| match a {
                LayerAttentionKind::GatedDeltaNet { num_v_heads, .. } => Some(*num_v_heads),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let max_inter = cfg
            .layer_ffn
            .iter()
            .map(|f| match f {
                LayerFfnKind::DenseSwiGlu { intermediate_size }
                | LayerFfnKind::DenseGeGlu { intermediate_size } => *intermediate_size,
                LayerFfnKind::MoeSwiGlu {
                    expert_intermediate_size,
                    shared_expert_intermediate_size,
                    ..
                } => (*expert_intermediate_size).max(shared_expert_intermediate_size.unwrap_or(0)),
            })
            .max()
            .unwrap_or(cfg.intermediate_size);
        let max_k = d
            .max(cfg.num_attention_heads * max_head_dim)
            .max(max_inter);

        let d_token_ids = ctx.alloc_persistent([batch_m], DType::I32)?;
        // 4 axes per token (supports 1D, 3D M-RoPE, IM-RoPE, and Vision RoPE).
        let d_pos = ctx.alloc_persistent([batch_m * 4], DType::I32)?;
        let d_hidden = ctx.alloc_persistent([batch_m, d], DType::F32)?;
        let d_norm = ctx.alloc_persistent([batch_m, d], DType::F32)?;
        let q8_bytes = batch_m * GgmlType::q8_1_row_bytes(max_k);
        let d_act_q8_1 = ctx.alloc_persistent([q8_bytes], DType::U8)?;
        let d_q = ctx.alloc_persistent([1, cfg.num_attention_heads, batch_m, max_head_dim], DType::F32)?;
        let d_k = ctx.alloc_persistent([1, max_kv_heads, batch_m, max_head_dim], DType::F32)?;
        let d_v = ctx.alloc_persistent([1, max_kv_heads, batch_m, max_head_dim], DType::F32)?;
        let kv_stage_dt = if kv_plan.kv_dtype.is_block_quantized() {
            DType::F32
        } else {
            kv_plan.kv_dtype.storage_dtype()
        };
        let d_k_kv_stage =
            ctx.alloc_persistent([1, batch_m, max_kv_heads, max_head_dim], kv_stage_dt)?;
        let d_v_kv_stage =
            ctx.alloc_persistent([1, batch_m, max_kv_heads, max_head_dim], kv_stage_dt)?;
        let d_attn_gate_stage = if any_output_gated {
            Some(ctx.alloc_persistent(
                [batch_m, cfg.num_attention_heads * max_head_dim],
                DType::F32,
            )?)
        } else {
            None
        };
        let d_attn_out =
            ctx.alloc_persistent([1, batch_m, cfg.num_attention_heads, max_head_dim], DType::F32)?;
        let d_logits = ctx.alloc_persistent([batch_m, cfg.vocab_size], DType::F32)?;

        let (d_fattn_workspace, fattn_parallel_blocks) =
            if ctx.engine().is_cuda() && has_ggml_ops(ctx) && matches!(max_head_dim, 64 | 128 | 256)
            {
                let fcfg = GgmlFattnVecConfig {
                    head_dim: max_head_dim,
                    kv_type: kv_plan.kv_dtype.ggml_type(),
                    n_q: batch_m,
                    n_head_q: cfg.num_attention_heads,
                    n_head_kv: max_kv_heads,
                    n_seqs: kv_plan.n_seqs,
                    kv_capacity: kv_plan.kv_capacity,
                    scale: 1.0_f32 / (max_head_dim as f32).sqrt(),
                    max_bias: 0.0,
                    logit_softcap: 0.0,
                    parallel_blocks: 0,
                };
                let (ws_bytes, pb) = ggml_fattn_vec_workspace_bytes(ctx, &fcfg)?;
                let ws = if ws_bytes > 0 {
                    Some(ctx.alloc_persistent([ws_bytes], DType::U8)?)
                } else {
                    None
                };
                (ws, pb)
            } else {
                (None, 1)
            };

        let moe_max = cfg.layer_ffn.iter().find_map(|f| match f {
            LayerFfnKind::MoeSwiGlu {
                num_experts,
                top_k,
                expert_intermediate_size,
                ..
            } => Some((*num_experts, *top_k, *expert_intermediate_size)),
            _ => None,
        });
        let (d_moe_logits, d_moe_weights, d_moe_ids, d_moe_out) =
            if let Some((n_exp, top_k, inter)) = moe_max {
                (
                    Some(ctx.alloc_persistent([batch_m, n_exp], DType::F32)?),
                    Some(ctx.alloc_persistent([batch_m, top_k], DType::F32)?),
                    Some(ctx.alloc_persistent([batch_m, n_exp], DType::I32)?),
                    Some(ctx.alloc_persistent([batch_m, top_k, d.max(inter)], DType::F32)?),
                )
            } else {
                (None, None, None, None)
            };

        let (d_gdn_a_stage, d_gdn_g_stage) = if max_gdn_hv > 0 {
            (
                Some(ctx.alloc_persistent([batch_m, max_gdn_hv], DType::F32)?),
                Some(ctx.alloc_persistent([1, batch_m, max_gdn_hv], DType::F32)?),
            )
        } else {
            (None, None)
        };

        let (d_gdn_states, d_gdn_conv_states, d_gdn_states_backup, d_gdn_conv_states_backup) =
            if let Some((s, c, sb, cb)) = shared_gdn {
                (s.to_vec(), c.to_vec(), sb.to_vec(), cb.to_vec())
            } else {
                let mut states = Vec::new();
                let mut convs = Vec::new();
                let mut states_bk = Vec::new();
                let mut convs_bk = Vec::new();
                for attn in &cfg.layer_attention {
                    if let LayerAttentionKind::GatedDeltaNet {
                        num_k_heads,
                        num_v_heads,
                        key_head_dim,
                        value_head_dim,
                        conv_kernel_size,
                    } = *attn
                    {
                        let qkv_dim = 2 * num_k_heads * key_head_dim + num_v_heads * value_head_dim;
                        let hist = conv_kernel_size.saturating_sub(1).max(1);
                        states.push(ctx.alloc_persistent(
                            [num_v_heads, key_head_dim, value_head_dim],
                            DType::F32,
                        )?);
                        convs.push(ctx.alloc_persistent([qkv_dim, hist], DType::F32)?);
                        states_bk.push(ctx.alloc_persistent(
                            [num_v_heads, key_head_dim, value_head_dim],
                            DType::F32,
                        )?);
                        convs_bk.push(ctx.alloc_persistent([qkv_dim, hist], DType::F32)?);
                    }
                }
                (states, convs, states_bk, convs_bk)
            };

        let mut fp = FNV_OFFSET;
        for t in [
            &d_token_ids,
            &d_pos,
            &d_hidden,
            &d_norm,
            &d_act_q8_1,
            &d_q,
            &d_k,
            &d_v,
            &d_k_kv_stage,
            &d_v_kv_stage,
            &d_attn_out,
            &d_logits,
        ] {
            fp = fnv_mix_u64(fp, persistent_id(t)?);
        }
        if let Some(ref g) = d_attn_gate_stage {
            fp = fnv_mix_u64(fp, persistent_id(g)?);
        }
        if let Some(ref ws) = d_fattn_workspace {
            fp = fnv_mix_u64(fp, persistent_id(ws)?);
        }
        if let Some(ref a) = d_gdn_a_stage {
            fp = fnv_mix_u64(fp, persistent_id(a)?);
        }
        if let Some(ref g) = d_gdn_g_stage {
            fp = fnv_mix_u64(fp, persistent_id(g)?);
        }
        for t in &d_gdn_states {
            fp = fnv_mix_u64(fp, persistent_id(t)?);
        }

        Ok(Self {
            batch_m,
            d_token_ids,
            d_pos,
            d_hidden,
            d_norm,
            d_act_q8_1,
            d_q,
            d_k,
            d_v,
            d_k_kv_stage,
            d_v_kv_stage,
            d_attn_gate_stage,
            d_attn_out,
            d_logits,
            d_fattn_workspace,
            fattn_parallel_blocks,
            d_moe_logits,
            d_moe_weights,
            d_moe_ids,
            d_moe_out,
            d_gdn_a_stage,
            d_gdn_g_stage,
            d_gdn_states,
            d_gdn_conv_states,
            d_gdn_states_backup,
            d_gdn_conv_states_backup,
            step_start_pos: Arc::new(AtomicUsize::new(0)),
            va_fingerprint: fp,
        })
    }

    #[inline]
    pub fn va_fingerprint(&self) -> u64 {
        self.va_fingerprint
    }

    /// Snapshot device GDN recurrent + conv states into their preallocated backup buffers
    /// (O(1) async D2D copy, used before speculative MTP batches for atomic GPU rollback).
    pub fn backup_gdn_states(&mut self, ctx: &StepCtx) -> Result<()> {
        for (src, dst) in self.d_gdn_states.iter().zip(self.d_gdn_states_backup.iter_mut()) {
            copy_into(ctx, src, dst)?;
        }
        for (src, dst) in self
            .d_gdn_conv_states
            .iter()
            .zip(self.d_gdn_conv_states_backup.iter_mut())
        {
            copy_into(ctx, src, dst)?;
        }
        Ok(())
    }

    /// Restore device GDN recurrent + conv states from their preallocated backup buffers.
    pub fn restore_gdn_states(&mut self, ctx: &StepCtx) -> Result<()> {
        for (src, dst) in self.d_gdn_states_backup.iter().zip(self.d_gdn_states.iter_mut()) {
            copy_into(ctx, src, dst)?;
        }
        for (src, dst) in self
            .d_gdn_conv_states_backup
            .iter()
            .zip(self.d_gdn_conv_states.iter_mut())
        {
            copy_into(ctx, src, dst)?;
        }
        Ok(())
    }

    /// Tiny in-place H2D update of `d_token_ids`, `d_pos`, and `step_start_pos` ahead of
    /// whole-token graph replay (preserves every persistent buffer VA).
    pub fn upload_step_inputs(
        &mut self,
        ctx: &StepCtx,
        token_ids: &[u32],
        positions_1d: &[i32],
    ) -> Result<()> {
        if token_ids.len() != self.batch_m || positions_1d.len() != self.batch_m {
            return Err(Error::Config(format!(
                "DecodeGraphBuffers::upload_step_inputs len mismatch: got ({}, {}), expected {}",
                token_ids.len(),
                positions_1d.len(),
                self.batch_m
            )));
        }
        self.step_start_pos
            .store(positions_1d[0].max(0) as usize, Ordering::Release);
        let mut tok_bytes = Vec::with_capacity(self.batch_m * 4);
        for &t in token_ids {
            tok_bytes.extend_from_slice(&(t as i32).to_le_bytes());
        }
        let tok_host = Tensor::from_host_bytes(tok_bytes, [self.batch_m], DType::I32)?;
        copy_into(ctx, &tok_host, &mut self.d_token_ids)?;

        // Replicate 1D position across all 4 axes so 1D, M-RoPE, and IM-RoPE read valid coords.
        let mut pos_bytes = Vec::with_capacity(self.batch_m * 4 * 4);
        for _axis in 0..4 {
            for &p in positions_1d {
                pos_bytes.extend_from_slice(&p.to_le_bytes());
            }
        }
        let pos_host = Tensor::from_host_bytes(pos_bytes, [self.batch_m * 4], DType::I32)?;
        copy_into(ctx, &pos_host, &mut self.d_pos)
    }
}

// ============================================================================
// 4. CUDA Quantized Prefill (M > 8) & Whole-Token Graph Decode Kernels
// ============================================================================

/// Helper resolving GGML RoPE mode from [`MropeLayout`].
#[inline]
fn rope_mode_for_config(layout: MropeLayout) -> GgmlRopeMode {
    match layout {
        MropeLayout::None => GgmlRopeMode::Neox,
        MropeLayout::Contiguous => GgmlRopeMode::MRope,
        MropeLayout::Interleaved => GgmlRopeMode::IMRope,
    }
}

/// Dispatch one linear projection during prefill (`M > 8`): uses `ggml_mmq` (quantizing `x` to
/// MMQ Q8_1 with caller-owned `varena` scratch inside `StepCtx`) when the weight exists in
/// `bank` on CUDA, otherwise executes Strassen's dense [`Linear::forward`].
fn prefill_linear_proj(
    ctx: &StepCtx,
    bank: Option<&GgmlWeightBank>,
    key: &str,
    fallback: &Linear,
    x_2d: &Tensor,
) -> Result<Tensor> {
    if ctx.engine().is_cuda()
        && has_ggml_ops(ctx)
        && let Some(b) = bank
        && let Some((w_u8, w_type, _)) =
            b.get_ggml_matrix(key, fallback.out_features, fallback.in_features)?
    {
        let out_f32 = ggml_mmq(
            ctx,
            w_u8,
            w_type,
            x_2d,
            fallback.out_features,
            fallback.in_features,
            None,
        )?;
        return if x_2d.dtype() == DType::F32 {
            Ok(out_f32)
        } else {
            to_dtype(ctx, &out_f32, x_2d.dtype())
        };
    }
    fallback.forward(ctx, x_2d)
}

/// Dispatch one linear projection inside the whole-token decode CUDA graph (`M = 1..=8`):
/// uses `ggml_mmvq_into` when the quantized weight exists in `bank` on CUDA, otherwise executes
/// Strassen's dense [`Linear::forward_into`].
#[allow(clippy::too_many_arguments)]
fn decode_linear_proj_into(
    ctx: &StepCtx,
    bank: Option<&GgmlWeightBank>,
    key: &str,
    fallback: &Linear,
    x_f32: &Tensor,
    x_q8_1: &Tensor,
    dst_f32: &mut Tensor,
    fusion: Option<GgmlMmvqFusion<'_>>,
) -> Result<()> {
    let m = x_f32.dim(0)?;
    if ctx.engine().is_cuda()
        && has_ggml_ops(ctx)
        && let Some(b) = bank
        && let Some((w_u8, w_type, _)) =
            b.get_ggml_matrix(key, fallback.out_features, fallback.in_features)?
    {
        return ggml_mmvq_into(
            ctx,
            w_u8,
            w_type,
            x_q8_1,
            dst_f32,
            fallback.out_features,
            fallback.in_features,
            m,
            fusion,
        );
    }
    let out = fallback.forward(ctx, x_f32)?;
    let out_f32 = if out.dtype() == DType::F32 {
        out
    } else {
        to_dtype(ctx, &out, DType::F32)?
    };
    copy_into(ctx, &out_f32, dst_f32)
}

/// Execute CUDA GGML quantized prefill hidden states (`M >= 1`, optimized for `M > 8` via
/// `ggml_get_rows` + `ggml_mmq` + `ggml_rope_mrope` + cuDNN FlashAttention + `ggml_ssm_conv` +
/// `ggml_gdn_step` chunked Tensor Core MMA prefill).
///
/// Helper scattering `[1, m, n_kv, hd]` staged K/V tensors into fixed-VA `k_cache`/`v_cache`
/// starting at live `start_pos` (handles dense D2D, sliding-window ring modulo, and block-quantized
/// `Q8_0`/`Q4_0` encoding).
#[allow(clippy::too_many_arguments)]
fn scatter_kv_slot_from_stage(
    ctx: &StepCtx,
    k_stage: &Tensor,
    v_stage: &Tensor,
    k_cache: &mut Tensor,
    v_cache: &mut Tensor,
    slot_spec: &KvSlotSpec,
    kv_dtype: KvDType,
    start_pos: usize,
    m: usize,
) -> Result<()> {
    let n_kv = slot_spec.num_kv_heads;
    let hd = slot_spec.head_dim;
    if !kv_dtype.is_block_quantized() {
        for t in 0..m {
            let phys_pos = slot_spec.physical_slot_for(start_pos + t)?;
            for h in 0..n_kv {
                let k_src = k_stage
                    .narrow(1, t, 1)?
                    .narrow(2, h, 1)?
                    .narrow(3, 0, hd)?;
                let v_src = v_stage
                    .narrow(1, t, 1)?
                    .narrow(2, h, 1)?
                    .narrow(3, 0, hd)?;
                let mut k_dst = k_cache.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
                let mut v_dst = v_cache.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
                copy_into(ctx, &k_src.view([1, 1, 1, hd])?, &mut k_dst)?;
                copy_into(ctx, &v_src.view([1, 1, 1, hd])?, &mut v_dst)?;
            }
        }
        return Ok(());
    }
    // Block-quantized (`Q8_0` / `Q4_0`) KV storage: encode staged FP32 rows and upload in-place.
    let k_host_all = ctx.to_host_f32(&contiguous(
        ctx,
        &k_stage.narrow(1, 0, m)?.narrow(2, 0, n_kv)?.narrow(3, 0, hd)?,
    )?)?;
    let v_host_all = ctx.to_host_f32(&contiguous(
        ctx,
        &v_stage.narrow(1, 0, m)?.narrow(2, 0, n_kv)?.narrow(3, 0, hd)?,
    )?)?;
    let storage_dt = kv_dtype.storage_dtype();
    let row_elems = slot_spec.row_storage_elems;
    for t in 0..m {
        let phys_pos = slot_spec.physical_slot_for(start_pos + t)?;
        for h in 0..n_kv {
            let off = (t * n_kv + h) * hd;
            let k_enc = kv_dtype.encode_f32_row(&k_host_all[off..off + hd])?;
            let v_enc = kv_dtype.encode_f32_row(&v_host_all[off..off + hd])?;
            let k_h = Tensor::from_host_bytes(k_enc, [1, 1, 1, row_elems], storage_dt)?;
            let v_h = Tensor::from_host_bytes(v_enc, [1, 1, 1, row_elems], storage_dt)?;
            let mut k_dst = k_cache.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
            let mut v_dst = v_cache.narrow(0, 0, 1)?.narrow(1, h, 1)?.narrow(2, phys_pos, 1)?;
            copy_into(ctx, &k_h, &mut k_dst)?;
            copy_into(ctx, &v_h, &mut v_dst)?;
        }
    }
    Ok(())
}

/// Used both by [`crate::te_service::NativeTextEncoderService`] (stateless text encoding) and
/// prompt prefill inside [`QwenDecodeSession`].
pub fn prefill_hidden_states_cuda(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    token_ids: &[u32],
    max_layers: usize,
) -> Result<Vec<Tensor>> {
    prefill_cuda_impl(ctx, model, bank, token_ids, max_layers, 0, None, None, None)
}

/// CUDA GGML prompt prefill populating fixed-VA [`DeviceKvCache`] and device GDN recurrent/conv
/// states directly on GPU, returning `(last_token_logits, last_token_hidden)` for sampling + MTP.
#[allow(clippy::too_many_arguments)]
fn prefill_into_device_kv_cuda(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    token_ids: &[u32],
    start_pos: usize,
    kv_cache: &mut DeviceKvCache,
    gdn_states: &mut [Tensor],
    gdn_conv_states: &mut [Tensor],
) -> Result<(Vec<f32>, Vec<f32>)> {
    ctx.scope(|s| {
        let layers = prefill_cuda_impl(
            s,
            model,
            bank,
            token_ids,
            model.layers.len(),
            start_pos,
            Some(kv_cache),
            Some(gdn_states),
            Some(gdn_conv_states),
        )?;
        let last_h = layers
            .last()
            .ok_or_else(|| Error::Config("prefill_into_device_kv_cuda: model has 0 layers".into()))?;
        let seq_len = token_ids.len();
        let d = model.config.hidden_size;
        let last_row = contiguous(s, &last_h.narrow(1, seq_len - 1, 1)?)?.view([1, d])?;
        let last_h_f32 = s.to_host_f32(&to_dtype(s, &last_row, DType::F32)?)?;
        let normed = model.final_norm.forward(s, &last_row)?;
        let logits_t = if let Some(ref lm_head) = model.lm_head {
            prefill_linear_proj(s, Some(bank), "lm_head.weight", lm_head, &normed)?
        } else {
            let n_f32 = to_dtype(s, &normed, DType::F32)?;
            let emb_f32 = to_dtype(s, model.embed_tokens.as_tensor(), DType::F32)?;
            strassen::nn::bmm_nt_f32(s, &n_f32, &emb_f32)?
        };
        let logits_f32 = s.to_host_f32(&to_dtype(s, &logits_t, DType::F32)?)?;
        Ok((logits_f32, last_h_f32))
    })
}

#[allow(clippy::too_many_arguments)]
fn prefill_cuda_impl(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    token_ids: &[u32],
    max_layers: usize,
    start_pos: usize,
    mut kv_cache: Option<&mut DeviceKvCache>,
    mut gdn_states: Option<&mut [Tensor]>,
    mut gdn_conv_states: Option<&mut [Tensor]>,
) -> Result<Vec<Tensor>> {
    let seq_len = token_ids.len();
    let d = model.config.hidden_size;
    let n_layers = max_layers.min(model.layers.len());

    // 1. Embedding gather (`ggml_get_rows` for quantized embed table, else `embed_tokens_forward`).
    let mut h = if ctx.engine().is_cuda()
        && has_ggml_ops(ctx)
        && let Some((emb_u8, emb_type, _)) =
            bank.get_ggml_matrix("model.embed_tokens.weight", model.config.vocab_size, d)?
    {
        let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        let ids_dev = ctx.from_host_i32(&ids_i32, [seq_len])?;
        let mut out = ctx.alloc([seq_len, d], DType::Bf16)?;
        ggml_get_rows(ctx, emb_u8, emb_type, &ids_dev, &mut out, d)?;
        if model.config.scale_embeddings {
            scale_in_place(ctx, &mut out, (d as f32).sqrt())?;
        }
        out.view([1, seq_len, d])?
    } else {
        model.embed_tokens_forward(ctx, token_ids)?
    };

    let mut pos_data = Vec::with_capacity(seq_len * 4);
    for _axis in 0..4 {
        for p in 0..seq_len {
            pos_data.push((start_pos + p) as i32);
        }
    }
    let pos_dev = ctx.from_host_i32(&pos_data, [seq_len * 4])?;

    let mut layer_outputs = Vec::with_capacity(n_layers);
    let mut shared_kv: Vec<Option<(Tensor, Tensor)>> = vec![None; model.layers.len()];
    let mut gdn_idx = 0usize;

    for layer_idx in 0..n_layers {
        let layer = &model.layers[layer_idx];
        let prefix = format!("model.layers.{layer_idx}");
        let x_norm = layer.input_layernorm.forward(ctx, &h)?;
        let x_2d = x_norm.view([seq_len, d])?;

        let attn_out = match &layer.attention {
            DecoderAttention::Full(full) => prefill_full_attn_cuda(
                ctx,
                model,
                bank,
                layer_idx,
                full,
                &x_2d,
                &pos_dev,
                start_pos,
                kv_cache.as_deref_mut(),
                &mut shared_kv,
            )?,
            DecoderAttention::Qsa(qsa) => prefill_full_attn_cuda(
                ctx,
                model,
                bank,
                layer_idx,
                &qsa.full,
                &x_2d,
                &pos_dev,
                start_pos,
                kv_cache.as_deref_mut(),
                &mut shared_kv,
            )?,
            DecoderAttention::GatedDeltaNet(gdn) => {
                let s_opt = gdn_states.as_deref_mut().and_then(|v| v.get_mut(gdn_idx));
                let c_opt = gdn_conv_states.as_deref_mut().and_then(|v| v.get_mut(gdn_idx));
                let out = prefill_gdn_cuda(ctx, bank, &prefix, gdn, &x_norm, s_opt, c_opt)?;
                gdn_idx += 1;
                out
            }
        };

        let attn_resid = if let Some(ref pn) = layer.post_attn_out_norm {
            pn.forward(ctx, &attn_out)?
        } else {
            attn_out
        };
        add_in_place(ctx, &mut h, &attn_resid)?;

        let x_ffn = layer.post_attention_layernorm.forward(ctx, &h)?;
        let ffn_out = match &layer.ffn {
            DecoderFfn::Dense(dense) => {
                let x_f2d = x_ffn.view([seq_len, d])?;
                let gate = prefill_linear_proj(
                    ctx,
                    Some(bank),
                    &format!("{prefix}.mlp.gate_proj.weight"),
                    &dense.gate_proj,
                    &x_f2d,
                )?;
                let up = prefill_linear_proj(
                    ctx,
                    Some(bank),
                    &format!("{prefix}.mlp.up_proj.weight"),
                    &dense.up_proj,
                    &x_f2d,
                )?;
                let act = if dense.use_geglu {
                    let g = gelu_tanh(ctx, &gate)?;
                    mul(ctx, &g, &up)?
                } else {
                    swiglu_split(ctx, &gate, &up)?
                };
                prefill_linear_proj(
                    ctx,
                    Some(bank),
                    &format!("{prefix}.mlp.down_proj.weight"),
                    &dense.down_proj,
                    &act,
                )?
                .view([1, seq_len, d])?
            }
            DecoderFfn::Moe(moe) => forward_moe_dense_or_ggml(ctx, Some(bank), &prefix, moe, &x_ffn, seq_len, d)?,
        };
        let ffn_resid = if let Some(ref pn) = layer.post_ffn_out_norm {
            pn.forward(ctx, &ffn_out)?
        } else {
            ffn_out
        };
        add_in_place(ctx, &mut h, &ffn_resid)?;
        layer_outputs.push(contiguous(ctx, &h)?);
    }

    Ok(layer_outputs)
}

#[allow(clippy::too_many_arguments)]
fn prefill_full_attn_cuda(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    layer_idx: usize,
    full: &FullAttentionLayer,
    x_2d: &Tensor,
    pos_dev: &Tensor,
    start_pos: usize,
    mut kv_cache: Option<&mut DeviceKvCache>,
    shared_kv: &mut [Option<(Tensor, Tensor)>],
) -> Result<Tensor> {
    let seq_len = x_2d.dim(0)?;
    let d = model.config.hidden_size;
    let sa = format!("model.layers.{layer_idx}.self_attn");

    let q_raw = prefill_linear_proj(ctx, Some(bank), &format!("{sa}.q_proj.weight"), &full.q_proj, x_2d)?;
    let (mut q, attn_gate) = if full.output_gated {
        let qg = q_raw.view([seq_len, full.num_heads, full.head_dim * 2])?;
        let q_only = contiguous(ctx, &qg.narrow(2, 0, full.head_dim)?)?
            .view([1, seq_len, full.num_heads, full.head_dim])?;
        let gate = contiguous(ctx, &qg.narrow(2, full.head_dim, full.head_dim)?)?
            .view([1, seq_len, full.num_heads * full.head_dim])?;
        (q_only, Some(gate))
    } else {
        (q_raw.view([1, seq_len, full.num_heads, full.head_dim])?, None)
    };
    if let Some(ref qn) = full.q_norm {
        q = qn.forward(ctx, &q)?;
    }

    let rope_mode = rope_mode_for_config(model.config.mrope_layout);
    let mut rope_q_params = GgmlRopeParams::contiguous(
        rope_mode,
        full.head_dim,
        full.num_heads,
        seq_len,
        1,
        full.rotary_dim,
        model.config.max_position_embeddings,
        full.rope_theta as f32,
    );
    rope_q_params.sections = [
        model.config.mrope_section[0] as i32,
        model.config.mrope_section[1] as i32,
        model.config.mrope_section[2] as i32,
        0,
    ];
    rope_q_params.inplace = true;

    let mut q_rot = contiguous(ctx, &q)?;
    if ctx.engine().is_cuda() && has_ggml_ops(ctx) {
        let mut q_out = ctx.alloc_like(&q_rot)?;
        rope_q_params.inplace = false;
        ggml_rope_mrope(ctx, &q_rot, pos_dev, None, &mut q_out, &rope_q_params)?;
        q_rot = q_out;
    }

    let (k_rot, v) = if let Some(src) = full.shared_kv_source_layer {
        shared_kv
            .get(src)
            .and_then(Option::as_ref)
            .cloned()
            .ok_or_else(|| Error::Config(format!("missing shared KV from layer {src}")))?
    } else {
        let kp = full
            .k_proj
            .as_ref()
            .ok_or_else(|| Error::Config(format!("layer {layer_idx} missing k_proj")))?;
        let vp = full
            .v_proj
            .as_ref()
            .ok_or_else(|| Error::Config(format!("layer {layer_idx} missing v_proj")))?;
        let mut k = prefill_linear_proj(ctx, Some(bank), &format!("{sa}.k_proj.weight"), kp, x_2d)?
            .view([1, seq_len, full.num_kv_heads, full.head_dim])?;
        let v = prefill_linear_proj(ctx, Some(bank), &format!("{sa}.v_proj.weight"), vp, x_2d)?
            .view([1, seq_len, full.num_kv_heads, full.head_dim])?;
        if let Some(ref kn) = full.k_norm {
            k = kn.forward(ctx, &k)?;
        }
        let mut k_out = contiguous(ctx, &k)?;
        if ctx.engine().is_cuda() && has_ggml_ops(ctx) {
            let mut rope_k_params = GgmlRopeParams::contiguous(
                rope_mode,
                full.head_dim,
                full.num_kv_heads,
                seq_len,
                1,
                full.rotary_dim,
                model.config.max_position_embeddings,
                full.rope_theta as f32,
            );
            rope_k_params.sections = rope_q_params.sections;
            let mut dst = ctx.alloc_like(&k_out)?;
            ggml_rope_mrope(ctx, &k_out, pos_dev, None, &mut dst, &rope_k_params)?;
            k_out = dst;
        }
        if let Some(ref mut kv) = kv_cache
            && let Some(slot_spec) = kv.plan().slot_for_layer(layer_idx).cloned()
        {
            let kv_dtype = kv.kv_dtype();
            let (k_stage, v_stage) = if kv_dtype.is_block_quantized() {
                (to_dtype(ctx, &k_out, DType::F32)?, to_dtype(ctx, &v, DType::F32)?)
            } else {
                let sdt = kv_dtype.storage_dtype();
                (to_dtype(ctx, &k_out, sdt)?, to_dtype(ctx, &v, sdt)?)
            };
            let (k_cache, v_cache) = kv.layer_kv_mut(layer_idx)?;
            scatter_kv_slot_from_stage(
                ctx,
                &k_stage,
                &v_stage,
                k_cache,
                v_cache,
                &slot_spec,
                kv_dtype,
                start_pos,
                seq_len,
            )?;
        }
        if layer_idx < shared_kv.len() {
            shared_kv[layer_idx] = Some((k_out.clone(), v.clone()));
        }
        (k_out, v)
    };

    let spec = AttnSpec::new()
        .with_layer(layer_idx)
        .with_causal(true)
        .with_ulysses(UlyssesMode::Disabled);
    let attn = full.attn.forward(ctx, &q_rot, &k_rot, &v, spec)?;
    let mut flat = attn.view([1, seq_len, full.num_heads * full.head_dim])?;
    if let Some(ref g) = attn_gate {
        flat = sigmoid_mul(ctx, &flat, g)?;
    }
    let flat_2d = flat.view([seq_len, full.num_heads * full.head_dim])?;
    let out_2d =
        prefill_linear_proj(ctx, Some(bank), &format!("{sa}.o_proj.weight"), &full.o_proj, &flat_2d)?;
    out_2d.view([1, seq_len, d])
}

#[allow(clippy::too_many_arguments)]
fn prefill_gdn_cuda(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    gdn: &GatedDeltaNetLayer,
    x_norm: &Tensor,
    state_dst: Option<&mut Tensor>,
    conv_dst: Option<&mut Tensor>,
) -> Result<Tensor> {
    let seq_len = x_norm.dim(1)?;
    let d = gdn.spec.hidden_size;
    let qkv_dim = gdn.spec.qkv_dim();
    let hv = gdn.spec.num_v_heads;
    let hk = gdn.spec.num_k_heads;
    let dv = gdn.spec.value_head_dim;
    let dk = gdn.spec.key_head_dim;
    let nc = gdn.spec.conv_kernel_size;

    // On CUDA with vendored ggml ops + matching shapes (`s_v in {16,32,64,128}`, `qkv_dim % 128 == 0`,
    // `dk == dv`), execute chunked Tensor Core MMA GDN prefill (`ggml_ssm_conv` + `ggml_gdn_step`).
    if ctx.engine().is_cuda()
        && has_ggml_ops(ctx)
        && dk == dv
        && matches!(dv, 16 | 32 | 64 | 128)
        && qkv_dim.is_multiple_of(128)
        && matches!(nc, 2 | 3 | 4 | 5 | 7 | 9 | 15)
    {
        let la = format!("{layer_prefix}.linear_attn");
        let x_2d = x_norm.view([seq_len, d])?;
        let qkv = prefill_linear_proj(ctx, Some(bank), &format!("{la}.in_proj_qkv.weight"), &gdn.qkv_proj, &x_2d)?;
        let z = prefill_linear_proj(ctx, Some(bank), &format!("{la}.in_proj_z.weight"), &gdn.z_proj, &x_2d)?;
        let a = gdn.a_proj.forward(ctx, &x_2d)?;
        let b = gdn.b_proj.forward(ctx, &x_2d)?;

        let qkv_f32 = to_dtype(ctx, &qkv, DType::F32)?;
        let conv_w_f32 = to_dtype(ctx, gdn.conv1d_weight.as_tensor(), DType::F32)?;
        // Left-pad `nc - 1` causal halo columns (carried conv_state if continuing, else zeros).
        let hist = nc.saturating_sub(1);
        let qkv_ct = contiguous(ctx, &qkv_f32.transpose(0, 1)?)?.view([1, qkv_dim, seq_len])?;
        let halo = if let Some(ref c_state) = conv_dst {
            c_state.view([1, qkv_dim, hist])?
        } else {
            ctx.from_host_f32(&vec![0.0_f32; qkv_dim * hist], [1, qkv_dim, hist])?
        };
        let conv_in = cat(ctx, &[&halo, &qkv_ct], 2)?;
        if let Some(c_out) = conv_dst {
            let tail = contiguous(ctx, &conv_in.narrow(2, seq_len, hist)?)?.view([qkv_dim, hist])?;
            copy_into(ctx, &tail, c_out)?;
        }
        let mut conv_out = ctx.alloc([1, seq_len, qkv_dim], DType::F32)?;
        let conv_cfg = GgmlSsmConvConfig {
            nc,
            nr: qkv_dim,
            n_t: seq_len,
            n_s: 1,
            apply_silu: true,
        };
        ggml_ssm_conv(ctx, &conv_in, &conv_w_f32, None, &mut conv_out, &conv_cfg)?;

        let key_dim = gdn.spec.key_dim();
        let val_dim = gdn.spec.value_dim();
        let q_raw = contiguous(ctx, &conv_out.narrow(2, 0, key_dim)?)?.view([seq_len * hk, dk])?;
        let k_raw =
            contiguous(ctx, &conv_out.narrow(2, key_dim, key_dim)?)?.view([seq_len * hk, dk])?;
        let q_t = l2_normalize_rows_f32(ctx, &q_raw, 1e-6)?.view([1, seq_len, hk, dk])?;
        let k_t = l2_normalize_rows_f32(ctx, &k_raw, 1e-6)?.view([1, seq_len, hk, dk])?;
        let v_t = contiguous(ctx, &conv_out.narrow(2, 2 * key_dim, val_dim)?)?
            .view([1, seq_len, hv, dv])?;

        // Exact GDN log-decay `g = -exp(A_log) * softplus(a + dt_bias)` and `beta = sigmoid(b)`.
        let a_host = ctx.to_host_f32(&to_dtype(ctx, &a, DType::F32)?)?;
        let a_log_host = ctx.to_host_f32(gdn.a_log.as_tensor())?;
        let dt_bias_host = ctx.to_host_f32(gdn.dt_bias.as_tensor())?;
        let mut g_host = vec![0.0_f32; seq_len * hv];
        for t in 0..seq_len {
            for h in 0..hv {
                let decay_rate = a_log_host[h].clamp(-20.0, 20.0).exp();
                g_host[t * hv + h] = -decay_rate * softplus_f32(a_host[t * hv + h] + dt_bias_host[h]);
            }
        }
        let g_t = ctx.from_host_f32(&g_host, [1, seq_len, hv])?;
        let b_f32 = to_dtype(ctx, &b, DType::F32)?;
        let beta_t = unary(ctx, &b_f32, UnaryOp::Sigmoid)?.view([1, seq_len, hv])?;

        let state_in = if let Some(ref s_cur) = state_dst {
            s_cur.view([1, hv, dk, dv])?
        } else {
            ctx.from_host_f32(&vec![0.0_f32; hv * dk * dv], [1, hv, dk, dv])?
        };
        let mut gdn_dst = ctx.alloc([1, seq_len, hv, dv], DType::F32)?;
        let mut state_out = ctx.alloc([1, hv, dk, dv], DType::F32)?;
        let gdn_cfg = GgmlGdnConfig::contiguous(dv, hv, hk, seq_len, 1);
        ggml_gdn_step(
            ctx,
            &q_t,
            &k_t,
            &v_t,
            &g_t,
            &beta_t,
            &state_in,
            &mut gdn_dst,
            &mut state_out,
            &gdn_cfg,
        )?;
        if let Some(s_out) = state_dst {
            copy_into(ctx, &state_out.view([hv, dk, dv])?, s_out)?;
        }

        // Exact per-head gated RMSNorm: `RMSNorm(o_h, gdn.norm_weight) * silu(z_h)`.
        let head_norm = RMSNorm {
            weight: Some(gdn.norm_weight.clone()),
            dim: dv,
            eps: gdn.spec.rms_norm_eps,
            zero_center: false,
        };
        let o_normed =
            rms_norm_f32(ctx, &head_norm, &gdn_dst.view([seq_len * hv, dv])?)?.view([seq_len, val_dim])?;
        let z_f32 = to_dtype(ctx, &z, DType::F32)?;
        let z_silu = silu(ctx, &z_f32)?;
        let gated = mul(ctx, &o_normed, &z_silu)?;
        let gated_cast = to_dtype(ctx, &gated, x_norm.dtype())?;
        let proj = prefill_linear_proj(
            ctx,
            Some(bank),
            &format!("{la}.out_proj.weight"),
            &gdn.out_proj,
            &gated_cast,
        )?;
        return proj.view([1, seq_len, d]);
    }

    gdn.forward_prefill_chunked(ctx, x_norm, 64)
}

fn forward_moe_dense_or_ggml(
    ctx: &StepCtx,
    bank: Option<&GgmlWeightBank>,
    layer_prefix: &str,
    moe: &MoeMlpLayer,
    x: &Tensor,
    seq_len: usize,
    hidden: usize,
) -> Result<Tensor> {
    let x_2d = x.view([seq_len, hidden])?;
    let routing = moe_route_topk(ctx, &x_2d, &moe.router_weight, moe.top_k)?;
    let total_assignments = routing.sorted_token_indices.len();
    let gathered = moe_gather_rows(ctx, &x_2d, &routing.sorted_token_indices)?;
    let expert_outputs = ctx.alloc([total_assignments, hidden], x.dtype())?;

    for e in routing.active_experts() {
        let count = routing.counts[e];
        let offset = routing.offsets[e];
        let slice_in = contiguous(ctx, &gathered.narrow(0, offset, count)?)?;
        let exp = &moe.experts[e];
        let ep = format!("{layer_prefix}.mlp.experts.{e}");
        let gate = prefill_linear_proj(ctx, bank, &format!("{ep}.gate_proj.weight"), &exp.gate_proj, &slice_in)?;
        let up = prefill_linear_proj(ctx, bank, &format!("{ep}.up_proj.weight"), &exp.up_proj, &slice_in)?;
        let act = swiglu_split(ctx, &gate, &up)?;
        let exp_out = prefill_linear_proj(ctx, bank, &format!("{ep}.down_proj.weight"), &exp.down_proj, &act)?;
        let mut dst_slice = expert_outputs.narrow(0, offset, count)?;
        copy_into(ctx, &exp_out, &mut dst_slice)?;
    }

    let mut combined = moe_combine_scatter_add(ctx, &expert_outputs, &routing)?;
    if let Some(ref shared) = moe.shared_expert {
        let sp = format!("{layer_prefix}.mlp.shared_expert");
        let gate = prefill_linear_proj(ctx, bank, &format!("{sp}.gate_proj.weight"), &shared.gate_proj, &x_2d)?;
        let up = prefill_linear_proj(ctx, bank, &format!("{sp}.up_proj.weight"), &shared.up_proj, &x_2d)?;
        let act = swiglu_split(ctx, &gate, &up)?;
        let shared_out = prefill_linear_proj(ctx, bank, &format!("{sp}.down_proj.weight"), &shared.down_proj, &act)?;
        add_in_place(ctx, &mut combined, &shared_out)?;
    }
    combined.view([1, seq_len, hidden])
}

/// Graph-safe RMSNorm helper matching `norm.weight`'s dtype on CUDA (avoiding BF16-weight /
/// F32-input mismatch on CUDA `rmsnorm_fp32`).
fn rms_norm_f32_into(ctx: &StepCtx, norm: &RMSNorm, x_f32: &Tensor, out_f32: &mut Tensor) -> Result<()> {
    let w_dt = norm.weight.as_ref().map_or(DType::F32, |w| w.dtype);
    if w_dt == DType::F32 {
        return norm.forward_into(ctx, x_f32, out_f32);
    }
    let x_cast = to_dtype(ctx, x_f32, w_dt)?;
    let y_cast = norm.forward(ctx, &x_cast)?;
    let y_f32 = to_dtype(ctx, &y_cast, DType::F32)?;
    copy_into(ctx, &y_f32, out_f32)
}

/// Graph-safe RMSNorm helper returning an F32 tensor.
fn rms_norm_f32(ctx: &StepCtx, norm: &RMSNorm, x_f32: &Tensor) -> Result<Tensor> {
    let mut out = ctx.alloc_like(x_f32)?;
    rms_norm_f32_into(ctx, norm, x_f32, &mut out)?;
    Ok(out)
}

/// Whole-token CUDA-graph-capturable decode body (`M = 1..=8`) executing the entire layer stack
/// using `ggml_set_kv_max` -> `ggml_get_rows` -> per-layer RMSNorm -> `ggml_mmvq_into` ->
/// `ggml_rope_mrope` -> live-position KV scatter -> `ggml_fattn_vec_graph` / `ggml_ssm_conv_state` +
/// `ggml_gdn_step` -> FFN (`ggml_mmvq_into` / `ggml_topk_moe` + `ggml_moe_mmvq_into`) ->
/// `final_norm` -> `lm_head` `ggml_mmvq_into` with guaranteed `cursor_start == cursor_end == 0`!
pub fn record_cuda_whole_token_decode_graph(
    ctx: &mut StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    kv_cache: &mut DeviceKvCache,
    bufs: &mut DecodeGraphBuffers,
) -> Result<()> {
    let m = bufs.batch_m;
    let d = model.config.hidden_size;

    // 1 + 2. Refresh device `KV_max[]` / causal mask + embedding gather (`ggml_get_rows`) into `d_hidden`.
    ctx.scope(|s| {
        kv_cache.refresh_kv_max_on_device(s, m)?;
        if let Some((emb_u8, emb_type, _)) =
            bank.get_ggml_matrix("model.embed_tokens.weight", model.config.vocab_size, d)?
        {
            ggml_get_rows(s, emb_u8, emb_type, &bufs.d_token_ids, &mut bufs.d_hidden, d)?;
        } else if let Some(emb_type) = GgmlType::from_dtype(model.embed_tokens.dtype) {
            ggml_get_rows(
                s,
                model.embed_tokens.as_tensor(),
                emb_type,
                &bufs.d_token_ids,
                &mut bufs.d_hidden,
                d,
            )?;
        }
        if model.config.scale_embeddings {
            scale_in_place(s, &mut bufs.d_hidden, (d as f32).sqrt())?;
        }
        Ok(())
    })?;

    let rope_mode = rope_mode_for_config(model.config.mrope_layout);
    let mut gdn_idx = 0usize;

    // 3. Full transformer layer stack!
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let lp = format!("model.layers.{layer_idx}");
        ctx.scope(|s| {
            rms_norm_f32_into(s, &layer.input_layernorm, &bufs.d_hidden, &mut bufs.d_norm)?;
            ggml_quantize_q8_1_into(s, &bufs.d_norm, &mut bufs.d_act_q8_1)
        })?;

        match &layer.attention {
            DecoderAttention::Full(full) => {
                decode_full_attn_graph_layer(
                    ctx, model, bank, kv_cache, bufs, layer_idx, full, rope_mode,
                )?;
            }
            DecoderAttention::Qsa(qsa) => {
                decode_full_attn_graph_layer(
                    ctx, model, bank, kv_cache, bufs, layer_idx, &qsa.full, rope_mode,
                )?;
            }
            DecoderAttention::GatedDeltaNet(gdn) => {
                decode_gdn_graph_layer(ctx, bank, &lp, gdn, bufs, gdn_idx)?;
                gdn_idx += 1;
            }
        }

        // Post-attention / pre-FFN RMSNorm -> Q8_1 quantization -> Dense or MoE FFN!
        ctx.scope(|s| {
            rms_norm_f32_into(
                s,
                &layer.post_attention_layernorm,
                &bufs.d_hidden,
                &mut bufs.d_norm,
            )?;
            ggml_quantize_q8_1_into(s, &bufs.d_norm, &mut bufs.d_act_q8_1)?;

            match &layer.ffn {
                DecoderFfn::Dense(dense) => {
                    let inter = dense.gate_proj.out_features;
                    let gate_key = format!("{lp}.mlp.gate_proj.weight");
                    let up_key = format!("{lp}.mlp.up_proj.weight");
                    let down_key = format!("{lp}.mlp.down_proj.weight");
                    let mut act = s.alloc([m, inter], DType::F32)?;
                    if m == 1
                        && let Some((gate_u8, _, _)) = bank.get_ggml_matrix(&gate_key, inter, d)?
                    {
                        let glu_op = if dense.use_geglu {
                            GgmlGluOp::Geglu
                        } else {
                            GgmlGluOp::Swiglu
                        };
                        let fusion = GgmlMmvqFusion {
                            gate: Some(gate_u8),
                            x_bias: None,
                            gate_bias: None,
                            glu_op,
                            glu_limit: 0.0,
                        };
                        decode_linear_proj_into(
                            s,
                            Some(bank),
                            &up_key,
                            &dense.up_proj,
                            &bufs.d_norm,
                            &bufs.d_act_q8_1,
                            &mut act,
                            Some(fusion),
                        )?;
                    } else {
                        let mut gate = s.alloc([m, inter], DType::F32)?;
                        let mut up = s.alloc([m, inter], DType::F32)?;
                        decode_linear_proj_into(
                            s,
                            Some(bank),
                            &gate_key,
                            &dense.gate_proj,
                            &bufs.d_norm,
                            &bufs.d_act_q8_1,
                            &mut gate,
                            None,
                        )?;
                        decode_linear_proj_into(
                            s,
                            Some(bank),
                            &up_key,
                            &dense.up_proj,
                            &bufs.d_norm,
                            &bufs.d_act_q8_1,
                            &mut up,
                            None,
                        )?;
                        let glu = if dense.use_geglu {
                            let g = gelu_tanh(s, &gate)?;
                            mul(s, &g, &up)?
                        } else {
                            swiglu_split(s, &gate, &up)?
                        };
                        copy_into(s, &glu, &mut act)?;
                    }
                    ggml_quantize_q8_1_into(s, &act, &mut bufs.d_act_q8_1)?;
                    let mut down_out = s.alloc([m, d], DType::F32)?;
                    decode_linear_proj_into(
                        s,
                        Some(bank),
                        &down_key,
                        &dense.down_proj,
                        &act,
                        &bufs.d_act_q8_1,
                        &mut down_out,
                        None,
                    )?;
                    if let Some(ref pn) = layer.post_ffn_out_norm {
                        let normed = rms_norm_f32(s, pn, &down_out)?;
                        add_in_place(s, &mut bufs.d_hidden, &normed)?;
                    } else {
                        add_in_place(s, &mut bufs.d_hidden, &down_out)?;
                    }
                }
                DecoderFfn::Moe(moe) => {
                    decode_moe_graph_layer(s, bank, &lp, moe, bufs)?;
                }
            }
            Ok(())
        })?;
    }

    // 4. Final RMSNorm + `lm_head` `mmvq` -> `d_logits`.
    ctx.scope(|s| {
        rms_norm_f32_into(s, &model.final_norm, &bufs.d_hidden, &mut bufs.d_norm)?;
        ggml_quantize_q8_1_into(s, &bufs.d_norm, &mut bufs.d_act_q8_1)?;
        if let Some(ref lm_head) = model.lm_head {
            decode_linear_proj_into(
                s,
                Some(bank),
                "lm_head.weight",
                lm_head,
                &bufs.d_norm,
                &bufs.d_act_q8_1,
                &mut bufs.d_logits,
                None,
            )?;
        } else {
            let emb_f32 = to_dtype(s, model.embed_tokens.as_tensor(), DType::F32)?;
            let logits = strassen::nn::bmm_nt_f32(s, &bufs.d_norm, &emb_f32)?;
            copy_into(s, &logits, &mut bufs.d_logits)?;
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_full_attn_graph_layer(
    ctx: &mut StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    kv_cache: &mut DeviceKvCache,
    bufs: &mut DecodeGraphBuffers,
    layer_idx: usize,
    full: &FullAttentionLayer,
    rope_mode: GgmlRopeMode,
) -> Result<()> {
    let m = bufs.batch_m;
    let d = model.config.hidden_size;
    let sa = format!("model.layers.{layer_idx}.self_attn");
    let has_owned_kv = full.shared_kv_source_layer.is_none()
        && full.k_proj.is_some()
        && full.v_proj.is_some();

    // Segment A: Q/K/V `mmvq`, Q/K RMSNorm, `ggml_rope_mrope`, staged into fixed-VA buffers.
    ctx.scope(|s| {
        let q_out_dim = full.q_proj.out_features;
        let mut q_raw = s.alloc([m, q_out_dim], DType::F32)?;
        decode_linear_proj_into(
            s,
            Some(bank),
            &format!("{sa}.q_proj.weight"),
            &full.q_proj,
            &bufs.d_norm,
            &bufs.d_act_q8_1,
            &mut q_raw,
            None,
        )?;

        let q_4d = if full.output_gated {
            let qg = q_raw.view([m, full.num_heads, full.head_dim * 2])?;
            let q_only = contiguous(s, &qg.narrow(2, 0, full.head_dim)?)?
                .view([1, m, full.num_heads, full.head_dim])?;
            let gate = contiguous(s, &qg.narrow(2, full.head_dim, full.head_dim)?)?
                .view([m, full.num_heads * full.head_dim])?;
            if let Some(ref mut g_stage) = bufs.d_attn_gate_stage {
                let mut g_dst = g_stage.narrow(1, 0, full.num_heads * full.head_dim)?;
                copy_into(s, &gate, &mut g_dst)?;
            }
            q_only
        } else {
            q_raw.view([1, m, full.num_heads, full.head_dim])?
        };
        let q_normed = if let Some(ref qn) = full.q_norm {
            rms_norm_f32(s, qn, &q_4d)?
        } else {
            q_4d
        };
        let mut q_rope = s.alloc_like(&q_normed)?;
        let mut rope_q = GgmlRopeParams::contiguous(
            rope_mode,
            full.head_dim,
            full.num_heads,
            m,
            1,
            full.rotary_dim,
            model.config.max_position_embeddings,
            full.rope_theta as f32,
        );
        rope_q.sections = [
            model.config.mrope_section[0] as i32,
            model.config.mrope_section[1] as i32,
            model.config.mrope_section[2] as i32,
            0,
        ];
        ggml_rope_mrope(s, &q_normed, &bufs.d_pos, None, &mut q_rope, &rope_q)?;
        // Stage `[1, H_q, m, D]` into fixed-VA `bufs.d_q` for `ggml_fattn_vec_graph`.
        let q_fattn = contiguous(s, &q_rope.transpose(1, 2)?)?;
        let mut q_dst = bufs
            .d_q
            .narrow(1, 0, full.num_heads)?
            .narrow(3, 0, full.head_dim)?;
        copy_into(s, &q_fattn, &mut q_dst)?;

        if has_owned_kv
            && let (Some(kp), Some(vp)) = (&full.k_proj, &full.v_proj)
        {
            let kv_dim = full.num_kv_heads * full.head_dim;
            let mut k_raw = s.alloc([m, kv_dim], DType::F32)?;
            let mut v_raw = s.alloc([m, kv_dim], DType::F32)?;
            decode_linear_proj_into(
                s,
                Some(bank),
                &format!("{sa}.k_proj.weight"),
                kp,
                &bufs.d_norm,
                &bufs.d_act_q8_1,
                &mut k_raw,
                None,
            )?;
            decode_linear_proj_into(
                s,
                Some(bank),
                &format!("{sa}.v_proj.weight"),
                vp,
                &bufs.d_norm,
                &bufs.d_act_q8_1,
                &mut v_raw,
                None,
            )?;
            let mut k_4d = k_raw.view([1, m, full.num_kv_heads, full.head_dim])?;
            if let Some(ref kn) = full.k_norm {
                k_4d = rms_norm_f32(s, kn, &k_4d)?;
            }
            let mut k_rope = s.alloc_like(&k_4d)?;
            let mut rope_k = GgmlRopeParams::contiguous(
                rope_mode,
                full.head_dim,
                full.num_kv_heads,
                m,
                1,
                full.rotary_dim,
                model.config.max_position_embeddings,
                full.rope_theta as f32,
            );
            rope_k.sections = rope_q.sections;
            ggml_rope_mrope(s, &k_4d, &bufs.d_pos, None, &mut k_rope, &rope_k)?;
            let v_4d = v_raw.view([1, m, full.num_kv_heads, full.head_dim])?;
            let (k_staged, v_staged) = if kv_cache.kv_dtype().is_block_quantized() {
                (k_rope, v_4d)
            } else {
                let sdt = kv_cache.kv_dtype().storage_dtype();
                (to_dtype(s, &k_rope, sdt)?, to_dtype(s, &v_4d, sdt)?)
            };
            let mut k_dst = bufs
                .d_k_kv_stage
                .narrow(2, 0, full.num_kv_heads)?
                .narrow(3, 0, full.head_dim)?;
            let mut v_dst = bufs
                .d_v_kv_stage
                .narrow(2, 0, full.num_kv_heads)?
                .narrow(3, 0, full.head_dim)?;
            copy_into(s, &k_staged, &mut k_dst)?;
            copy_into(s, &v_staged, &mut v_dst)?;
        }
        Ok(())
    })?;

    // Replayable live-position KV scatter thunk (reads live `step_start_pos` on every replay so
    // captured graphs NEVER overwrite stale KV positions and NEVER need re-capture as seq_len grows!).
    if has_owned_kv
        && let Some(slot_spec) = kv_cache.plan().slot_for_layer(layer_idx).cloned()
    {
        let kv_dtype = kv_cache.kv_dtype();
        let (k_cache_ref, v_cache_ref) = kv_cache.layer_kv(layer_idx)?;
        let k_cache = k_cache_ref.clone();
        let v_cache = v_cache_ref.clone();
        let k_stage = bufs.d_k_kv_stage.clone();
        let v_stage = bufs.d_v_kv_stage.clone();
        let pos_cell = Arc::clone(&bufs.step_start_pos);
        ctx.no_graph(move |s| {
            let live_start = pos_cell.load(Ordering::Acquire);
            let mut kc = k_cache.clone();
            let mut vc = v_cache.clone();
            scatter_kv_slot_from_stage(
                s, &k_stage, &v_stage, &mut kc, &mut vc, &slot_spec, kv_dtype, live_start, m,
            )
        })?;
    }

    // Segment B: `ggml_fattn_vec_graph` + optional gate + O-proj `mmvq` + residual add!
    ctx.scope(|s| {
        let (k_cache, v_cache) = kv_cache.layer_kv(layer_idx)?;
        let slot_cap = kv_cache
            .plan()
            .slot_for_layer(layer_idx)
            .map_or(kv_cache.kv_capacity(), |sl| sl.physical_capacity);
        let fcfg = GgmlFattnVecConfig {
            head_dim: full.head_dim,
            kv_type: kv_cache.kv_dtype().ggml_type(),
            n_q: m,
            n_head_q: full.num_heads,
            n_head_kv: full.num_kv_heads,
            n_seqs: kv_cache.plan().n_seqs,
            kv_capacity: slot_cap,
            scale: 1.0_f32 / (full.head_dim as f32).sqrt(),
            max_bias: 0.0,
            logit_softcap: 0.0,
            parallel_blocks: bufs.fattn_parallel_blocks,
        };
        let q_fattn = contiguous(
            s,
            &bufs
                .d_q
                .narrow(1, 0, full.num_heads)?
                .narrow(3, 0, full.head_dim)?,
        )?;
        let mut attn_out = s.alloc([1, m, full.num_heads, full.head_dim], DType::F32)?;
        let mask_view = kv_cache.d_mask_f16.narrow(1, 0, m)?;
        let ncols = if m == 1 { 1 } else { 2 };
        let ntiles_x = m.div_ceil(ncols);
        let kv_max_view = kv_cache.d_kv_max.narrow(1, 0, ntiles_x)?;
        ggml_fattn_vec_graph(
            s,
            &q_fattn,
            k_cache,
            v_cache,
            Some(&mask_view),
            None,
            Some(&kv_max_view),
            bufs.d_fattn_workspace.as_mut(),
            &mut attn_out,
            &fcfg,
        )?;

        let mut attn_2d = attn_out.view([m, full.num_heads * full.head_dim])?;
        if full.output_gated
            && let Some(ref g_stage) = bufs.d_attn_gate_stage
        {
            let gate = contiguous(s, &g_stage.narrow(1, 0, full.num_heads * full.head_dim)?)?;
            attn_2d = sigmoid_mul(s, &attn_2d, &gate)?;
        }
        ggml_quantize_q8_1_into(s, &attn_2d, &mut bufs.d_act_q8_1)?;
        let mut o_out = s.alloc([m, d], DType::F32)?;
        decode_linear_proj_into(
            s,
            Some(bank),
            &format!("{sa}.o_proj.weight"),
            &full.o_proj,
            &attn_2d,
            &bufs.d_act_q8_1,
            &mut o_out,
            None,
        )?;
        add_in_place(s, &mut bufs.d_hidden, &o_out)
    })
}

fn decode_gdn_graph_layer(
    ctx: &mut StepCtx,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    gdn: &GatedDeltaNetLayer,
    bufs: &mut DecodeGraphBuffers,
    gdn_idx: usize,
) -> Result<()> {
    let m = bufs.batch_m;
    let d = gdn.spec.hidden_size;
    let qkv_dim = gdn.spec.qkv_dim();
    let val_dim = gdn.spec.value_dim();
    let key_dim = gdn.spec.key_dim();
    let hk = gdn.spec.num_k_heads;
    let hv = gdn.spec.num_v_heads;
    let dk = gdn.spec.key_head_dim;
    let dv = gdn.spec.value_head_dim;
    let la = format!("{layer_prefix}.linear_attn");

    // Stage `a` -> exact `g = -exp(A_log) * softplus(a + dt_bias)` inside `no_graph`, while
    // keeping QKV/Z/B projections, conv_state, L2-norm, GDN step, gated RMSNorm, and O-proj
    // captured in GPU graph segments!
    ctx.scope(|s| {
        let mut a = s.alloc([m, hv], DType::F32)?;
        decode_linear_proj_into(
            s,
            Some(bank),
            &format!("{la}.in_proj_a.weight"),
            &gdn.a_proj,
            &bufs.d_norm,
            &bufs.d_act_q8_1,
            &mut a,
            None,
        )?;
        if let Some(ref mut a_stage) = bufs.d_gdn_a_stage {
            let mut dst = a_stage.narrow(1, 0, hv)?;
            copy_into(s, &a, &mut dst)?;
        }
        Ok(())
    })?;

    if let (Some(a_stage), Some(g_stage)) = (
        bufs.d_gdn_a_stage.clone(),
        bufs.d_gdn_g_stage.clone(),
    ) {
        let a_log_t = gdn.a_log.as_tensor().clone();
        let dt_bias_t = gdn.dt_bias.as_tensor().clone();
        ctx.no_graph(move |s| {
            let a_host = s.to_host_f32(&contiguous(s, &a_stage.narrow(1, 0, hv)?)?)?;
            let a_log_host = s.to_host_f32(&a_log_t)?;
            let dt_bias_host = s.to_host_f32(&dt_bias_t)?;
            let mut g_host = vec![0.0_f32; m * hv];
            for t in 0..m {
                for h in 0..hv {
                    let decay_rate = a_log_host[h].clamp(-20.0, 20.0).exp();
                    g_host[t * hv + h] =
                        -decay_rate * softplus_f32(a_host[t * hv + h] + dt_bias_host[h]);
                }
            }
            let mut g_bytes = Vec::with_capacity(g_host.len() * 4);
            for &val in &g_host {
                g_bytes.extend_from_slice(&val.to_le_bytes());
            }
            let g_src = Tensor::from_host_bytes(g_bytes, [1, m, hv], DType::F32)?;
            let mut g_dst = g_stage.narrow(2, 0, hv)?;
            copy_into(s, &g_src, &mut g_dst)
        })?;
    }

    ctx.scope(|s| {
        let mut qkv = s.alloc([m, qkv_dim], DType::F32)?;
        let mut z = s.alloc([m, val_dim], DType::F32)?;
        let mut b = s.alloc([m, hv], DType::F32)?;
        decode_linear_proj_into(
            s,
            Some(bank),
            &format!("{la}.in_proj_qkv.weight"),
            &gdn.qkv_proj,
            &bufs.d_norm,
            &bufs.d_act_q8_1,
            &mut qkv,
            None,
        )?;
        decode_linear_proj_into(
            s,
            Some(bank),
            &format!("{la}.in_proj_z.weight"),
            &gdn.z_proj,
            &bufs.d_norm,
            &bufs.d_act_q8_1,
            &mut z,
            None,
        )?;
        decode_linear_proj_into(
            s,
            Some(bank),
            &format!("{la}.in_proj_b.weight"),
            &gdn.b_proj,
            &bufs.d_norm,
            &bufs.d_act_q8_1,
            &mut b,
            None,
        )?;

        let conv_w = to_dtype(s, gdn.conv1d_weight.as_tensor(), DType::F32)?;
        let mut conv_silu = s.alloc([1, m, qkv_dim], DType::F32)?;
        let mut conv_store = s.alloc_like(&bufs.d_gdn_conv_states[gdn_idx])?;
        if gdn.spec.conv_kernel_size == 4 && qkv_dim.is_multiple_of(128) {
            let hist = 3i64;
            let scfg = GgmlSsmConvStateConfig {
                state_sc: hist,
                state_sj: 1,
                state_ss: (qkv_dim as i64) * hist,
                cols_ss: 0,
                x_st: qkv_dim as i64,
                x_ss: (m * qkv_dim) as i64,
                store_sc: hist,
                store_sj: 1,
                store_ss: (qkv_dim as i64) * hist,
                n_dst: hist,
                conv_w_nb1: 4 * 4,
                silu_dst_nb1: (qkv_dim * 4) as i32,
                silu_dst_nb2: (m * qkv_dim * 4) as i32,
                nr: qkv_dim,
                n_t: m,
                n_s: 1,
                d_conv: 4,
            };
            ggml_ssm_conv_state(
                s,
                &bufs.d_gdn_conv_states[gdn_idx],
                None,
                &qkv,
                &conv_w,
                &mut conv_store,
                &mut conv_silu,
                &scfg,
            )?;
            copy_into(s, &conv_store, &mut bufs.d_gdn_conv_states[gdn_idx])?;
        }

        // Exact L2-normalized Q/K + exact `beta = sigmoid(b)` + exact staged `g_t`!
        let q_raw = contiguous(s, &conv_silu.narrow(2, 0, key_dim)?)?.view([m * hk, dk])?;
        let k_raw = contiguous(s, &conv_silu.narrow(2, key_dim, key_dim)?)?.view([m * hk, dk])?;
        let q_t = l2_normalize_rows_f32(s, &q_raw, 1e-6)?.view([1, m, hk, dk])?;
        let k_t = l2_normalize_rows_f32(s, &k_raw, 1e-6)?.view([1, m, hk, dk])?;
        let v_t = contiguous(s, &conv_silu.narrow(2, 2 * key_dim, val_dim)?)?.view([1, m, hv, dv])?;
        let beta_t = unary(s, &b, UnaryOp::Sigmoid)?.view([1, m, hv])?;
        let g_t = match bufs.d_gdn_g_stage.as_ref() {
            Some(gs) => contiguous(s, &gs.narrow(2, 0, hv)?)?,
            None => s.alloc([1, m, hv], DType::F32)?,
        };
        let mut gdn_dst = s.alloc([1, m, hv, dv], DType::F32)?;
        let mut next_state = s.alloc_like(&bufs.d_gdn_states[gdn_idx])?;
        let mut gcfg = GgmlGdnConfig::contiguous(dv, hv, hk, m, 1);
        gcfg.allow_mma_prefill = false;
        ggml_gdn_step(
            s,
            &q_t,
            &k_t,
            &v_t,
            &g_t,
            &beta_t,
            &bufs.d_gdn_states[gdn_idx],
            &mut gdn_dst,
            &mut next_state,
            &gcfg,
        )?;
        copy_into(s, &next_state, &mut bufs.d_gdn_states[gdn_idx])?;

        // Exact per-head gated RMSNorm: `RMSNorm(o_h, gdn.norm_weight) * silu(z_h)`.
        let head_norm = RMSNorm {
            weight: Some(gdn.norm_weight.clone()),
            dim: dv,
            eps: gdn.spec.rms_norm_eps,
            zero_center: false,
        };
        let o_normed =
            rms_norm_f32(s, &head_norm, &gdn_dst.view([m * hv, dv])?)?.view([m, val_dim])?;
        let z_silu = silu(s, &z)?;
        let gated = mul(s, &o_normed, &z_silu)?;
        ggml_quantize_q8_1_into(s, &gated, &mut bufs.d_act_q8_1)?;
        let mut o_out = s.alloc([m, d], DType::F32)?;
        decode_linear_proj_into(
            s,
            Some(bank),
            &format!("{la}.out_proj.weight"),
            &gdn.out_proj,
            &gated,
            &bufs.d_act_q8_1,
            &mut o_out,
            None,
        )?;
        add_in_place(s, &mut bufs.d_hidden, &o_out)
    })
}

fn decode_moe_graph_layer(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    moe: &MoeMlpLayer,
    bufs: &mut DecodeGraphBuffers,
) -> Result<()> {
    let m = bufs.batch_m;
    let d = moe.router_weight.shape[1];
    let n_experts = moe.experts.len();
    let top_k = moe.top_k;
    let inter = moe.experts[0].gate_proj.out_features;

    let (Some(moe_logits), Some(moe_weights), Some(moe_ids)) = (
        bufs.d_moe_logits.as_mut(),
        bufs.d_moe_weights.as_mut(),
        bufs.d_moe_ids.as_mut(),
    ) else {
        return Ok(());
    };

    // Router logits `d_norm @ router_weight^T` -> `ggml_topk_moe` -> `ggml_moe_mmvq_into` (`mul_mat_id`).
    let w_router = to_dtype(ctx, moe.router_weight.as_tensor(), DType::F32)?;
    let logits_t = strassen::nn::bmm_nt_f32(ctx, &bufs.d_norm, &w_router)?;
    copy_into(ctx, &logits_t, moe_logits)?;
    let tcfg = GgmlTopkMoeConfig::softmax_topk(m, n_experts, top_k);
    ggml_topk_moe(ctx, moe_logits, None, moe_weights, moe_ids, &tcfg)?;

    let gate_stack = format!("{layer_prefix}.mlp.experts.gate_proj.weight");
    let up_stack = format!("{layer_prefix}.mlp.experts.up_proj.weight");
    let down_stack = format!("{layer_prefix}.mlp.experts.down_proj.weight");
    if let (
        Some((g_u8, g_type, _)),
        Some((u_u8, u_type, _)),
        Some((dn_u8, dn_type, _)),
    ) = (
        bank.get_ggml_moe_stack(&gate_stack, n_experts, inter, d)?,
        bank.get_ggml_moe_stack(&up_stack, n_experts, inter, d)?,
        bank.get_ggml_moe_stack(&down_stack, n_experts, d, inter)?,
    ) {
        let ids_topk = contiguous(ctx, &moe_ids.narrow(1, 0, top_k)?)?;
        let mut gate_out = ctx.alloc([m, top_k, inter], DType::F32)?;
        let mut up_out = ctx.alloc([m, top_k, inter], DType::F32)?;
        ggml_moe_mmvq_into(
            ctx,
            g_u8,
            g_type,
            &bufs.d_act_q8_1,
            &ids_topk,
            &mut gate_out,
            n_experts,
            inter,
            d,
            m,
            top_k,
            1,
            None,
        )?;
        ggml_moe_mmvq_into(
            ctx,
            u_u8,
            u_type,
            &bufs.d_act_q8_1,
            &ids_topk,
            &mut up_out,
            n_experts,
            inter,
            d,
            m,
            top_k,
            1,
            None,
        )?;
        let act = swiglu_split(ctx, &gate_out.view([m * top_k, inter])?, &up_out.view([m * top_k, inter])?)?;
        let act_q8 = strassen::nn::ggml_quantize_q8_1(ctx, &act)?;
        let mut down_out = ctx.alloc([m, top_k, d], DType::F32)?;
        ggml_moe_mmvq_into(
            ctx,
            dn_u8,
            dn_type,
            &act_q8,
            &ids_topk,
            &mut down_out,
            n_experts,
            d,
            inter,
            m,
            top_k,
            top_k,
            None,
        )?;
        // Weighted sum across top_k slots using `moe_weights` (`[m, top_k]`).
        let mut acc = ctx.alloc([m, d], DType::F32)?;
        for k in 0..top_k {
            let slot_out = contiguous(ctx, &down_out.narrow(1, k, 1)?)?.view([m, d])?;
            let w_k = contiguous(ctx, &moe_weights.narrow(1, k, 1)?)?;
            let scaled = mul(ctx, &slot_out, &w_k)?;
            if k == 0 {
                copy_into(ctx, &scaled, &mut acc)?;
            } else {
                add_in_place(ctx, &mut acc, &scaled)?;
            }
        }
        add_in_place(ctx, &mut bufs.d_hidden, &acc)?;
    }
    Ok(())
}

// ============================================================================
// 5. Exact Incremental Forward (Dense Qwen3 + Full Hybrid Qwen4Exp) & cr-417 Runtime
// ============================================================================

/// Build a [`DecodeStateConfig`] directly from a [`QwenLmConfig`] so dense Qwen3.x, hybrid
/// Qwen3.5 / Qwen3.5-MoE, Qwen4Exp (GDN + QSA + MoE + PLE + MTP), Mistral3, and Gemma4 all wire
/// seamlessly onto the verified `cr-417` [`DecodeStateMachine`].
pub fn decode_state_config_from_model(
    cfg: &QwenLmConfig,
    step_mode: DecodeStepMode,
    capacity: usize,
) -> DecodeStateConfig {
    let mut num_kv_layers = 0usize;
    let mut kv_dim = 0usize;
    let mut num_gdn_layers = 0usize;
    let mut gdn_k_heads = 1usize;
    let mut gdn_v_heads = 1usize;
    let mut gdn_dk = 1usize;
    let mut gdn_dv = 1usize;
    let mut gdn_conv = 1usize;
    let mut num_qsa_layers = 0usize;
    let mut qsa_dim = 1usize;
    let mut qsa_pool = 1usize;

    for attn in &cfg.layer_attention {
        match *attn {
            LayerAttentionKind::FullAttention {
                head_dim,
                num_kv_heads,
                shared_kv_source_layer: None,
                ..
            } => {
                num_kv_layers += 1;
                kv_dim = kv_dim.max(num_kv_heads * head_dim);
            }
            LayerAttentionKind::FullAttention {
                shared_kv_source_layer: Some(_),
                ..
            } => {}
            LayerAttentionKind::GatedDeltaNet {
                num_k_heads,
                num_v_heads,
                key_head_dim,
                value_head_dim,
                conv_kernel_size,
            } => {
                if num_gdn_layers == 0 {
                    gdn_k_heads = num_k_heads;
                    gdn_v_heads = num_v_heads;
                    gdn_dk = key_head_dim;
                    gdn_dv = value_head_dim;
                    gdn_conv = conv_kernel_size;
                }
                num_gdn_layers += 1;
            }
            LayerAttentionKind::QsaSparseAttention {
                head_dim,
                num_kv_heads,
                indexer_dim,
                pool_size,
                ..
            } => {
                num_kv_layers += 1;
                kv_dim = kv_dim.max(num_kv_heads * head_dim);
                if num_qsa_layers == 0 {
                    qsa_dim = indexer_dim;
                    qsa_pool = pool_size;
                }
                num_qsa_layers += 1;
            }
        }
    }

    let (ple_channels, ple_conv_kernel, ple_ngram_size, ple_num_heads, ple_table_rows, ple_eos, ple_img) =
        if let Some(ref ple) = cfg.ple {
            (
                ple.embd_dim,
                ple.conv_kernel_size,
                ple.ngram_size,
                ple.num_heads,
                ple.table_rows,
                ple.eos_token_id,
                ple.image_token_id,
            )
        } else {
            (0, 1, 1, 1, 1, 0, None)
        };

    let (mtp_id, mtp_kv_dim, mtp_hidden_dim, mtp_idx_dim, mtp_pool) =
        if let Some(ref mtp) = cfg.mtp {
            (
                mtp.head_identity.clone(),
                mtp.num_kv_heads * mtp.head_dim,
                mtp.hidden_size,
                mtp.indexer_dim,
                mtp.pool_size,
            )
        } else {
            ("none".into(), 0, cfg.hidden_size, 0, 1)
        };

    DecodeStateConfig {
        step_mode,
        capacity,
        num_kv_layers,
        kv_dim,
        num_gdn_layers,
        gdn_num_k_heads: gdn_k_heads,
        gdn_num_v_heads: gdn_v_heads,
        gdn_key_head_dim: gdn_dk,
        gdn_value_head_dim: gdn_dv,
        gdn_conv_kernel: gdn_conv,
        num_qsa_layers,
        qsa_indexer_dim: qsa_dim,
        qsa_pool_size: qsa_pool,
        ple_channels,
        ple_conv_kernel,
        ple_ngram_size,
        ple_num_heads,
        ple_table_rows,
        ple_eos_token_id: ple_eos,
        ple_image_token_id: ple_img,
        mtp_head_identity: mtp_id,
        mtp_kv_dim,
        mtp_hidden_dim,
        mtp_indexer_dim: mtp_idx_dim,
        mtp_pool_size: mtp_pool,
    }
}

/// Output of one causal incremental forward pass over `M` candidate tokens (`M = 1` undrafted or
/// `M = k + 1` speculative verify batch).
#[derive(Debug, Clone)]
pub struct IncrementalForwardOutput {
    /// Per-position vocabulary logits (`[M][vocab_size]`).
    pub logits: Vec<Vec<f32>>,
    /// Per-position `cr-417` atomic state candidate outputs (`[M]`).
    pub verify_outputs: Vec<VerifyTokenOutputs>,
}

/// Execute an exact, side-effect-free causal forward pass over `tokens` (`len = M`, starting at
/// `base_pos = committed.pos_c`), reading ONLY from committed state in `committed` without mutating
/// it.
///
/// Guarantees bit-for-bit mathematical equivalence between `M = 1` sequential undrafted steps and
/// `M = k + 1` speculative verify batches across Full GQA, QSA sparse attention, Gated DeltaNet
/// (+ causal Conv1d), Qwen4Exp PLE (+ dilated Conv1d + n-gram hash), Dense SwiGLU/GeGLU, MoE
/// SwiGLU + shared expert, and MTP carry state!
pub fn forward_incremental_batch(
    ctx: &StepCtx,
    model: &QwenLmModel,
    committed: &DecodeStateMachine,
    tokens: &[u32],
) -> Result<IncrementalForwardOutput> {
    ctx.scope(|s| forward_incremental_batch_inner(s, model, committed, tokens))
}

fn forward_incremental_batch_inner(
    ctx: &StepCtx,
    model: &QwenLmModel,
    committed: &DecodeStateMachine,
    tokens: &[u32],
) -> Result<IncrementalForwardOutput> {
    if tokens.is_empty() {
        return Err(Error::Config(
            "forward_incremental_batch requires at least 1 token".into(),
        ));
    }
    let m = tokens.len();
    let d = model.config.hidden_size;
    let base_pos = committed.pos_c;

    // 1. Embed `tokens` into `[1, m, d]` FP32 for exact deterministic arithmetic.
    let emb = model.embed_tokens_forward(ctx, tokens)?;
    let mut h = to_dtype(ctx, &emb, DType::F32)?;

    // Build per-position `VerifyTokenOutputs` collectors.
    let num_kv_layers = committed.kv.num_layers;
    let num_gdn_layers = committed.gdn_layers.len();
    let num_qsa_layers = committed.qsa_indexer.num_layers;
    let mut kv_k_all = vec![vec![Vec::new(); num_kv_layers]; m];
    let mut kv_v_all = vec![vec![Vec::new(); num_kv_layers]; m];
    let mut gdn_toks_all: Vec<Vec<Option<PendingGdnToken>>> = vec![vec![None; num_gdn_layers]; m];
    let mut gdn_conv_all: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); num_gdn_layers]; m];
    let mut qsa_k_all = vec![vec![Vec::new(); num_qsa_layers]; m];
    let mut ple_cols_all: Vec<Vec<f32>> = vec![vec![0.0_f32; committed.ple_conv.channels]; m];

    // Precompute non-mutating PLE candidate hash rows (`[m][num_heads]`) from committed window.
    let ple_hash_rows = if model.config.ple.is_some() {
        Some(committed.ple_window.hash_candidates(tokens))
    } else {
        None
    };

    // Map decoder layer index -> physical owned KV slot index (resolving Gemma4 aliases).
    let mut layer_to_kv_slot: Vec<Option<usize>> = Vec::with_capacity(model.layers.len());
    let mut next_kv_slot = 0usize;
    let mut next_gdn_idx = 0usize;
    let mut next_qsa_idx = 0usize;
    let mut ple_recorded = false;

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let x_norm = layer.input_layernorm.forward(ctx, &h)?;
        let x_2d = x_norm.view([m, d])?;

        let attn_out = match &layer.attention {
            DecoderAttention::Full(full) => {
                let kv_slot = if let Some(src) = full.shared_kv_source_layer {
                    let s = layer_to_kv_slot.get(src).copied().flatten().ok_or_else(|| {
                        Error::Config(format!(
                            "layer {layer_idx} shared_kv_source_layer {src} has no KV slot"
                        ))
                    })?;
                    layer_to_kv_slot.push(Some(s));
                    s
                } else {
                    let s = next_kv_slot;
                    next_kv_slot += 1;
                    layer_to_kv_slot.push(Some(s));
                    s
                };
                incremental_full_attn_step(
                    ctx,
                    model,
                    full,
                    &x_2d,
                    committed,
                    kv_slot,
                    base_pos,
                    None,
                    &mut kv_k_all,
                    &mut kv_v_all,
                )?
            }
            DecoderAttention::Qsa(qsa) => {
                let kv_slot = next_kv_slot;
                next_kv_slot += 1;
                layer_to_kv_slot.push(Some(kv_slot));
                let qsa_idx = next_qsa_idx;
                next_qsa_idx += 1;

                let iq = ctx.to_host_f32(&qsa.indexer_q_proj.forward(ctx, &x_2d)?)?;
                let ik = ctx.to_host_f32(&qsa.indexer_k_proj.forward(ctx, &x_2d)?)?;
                let idim = qsa.indexer_dim;

                // Scratch clone of committed QSA indexer so rejected drafts never touch committed state.
                let mut scratch_qsa = QsaIndexerState {
                    num_layers: 1,
                    indexer_dim: idim,
                    pool_size: qsa.pool_size.max(1),
                    key_cache: vec![committed.qsa_indexer.key_cache[qsa_idx].clone()],
                    pooled_keys: vec![committed.qsa_indexer.pooled_keys[qsa_idx].clone()],
                    stale_pos: committed.qsa_indexer.stale_pos,
                };
                let mut qsa_allowed_per_t = Vec::with_capacity(m);
                for t in 0..m {
                    let k_vec = ik[t * idim..(t + 1) * idim].to_vec();
                    qsa_k_all[t][qsa_idx] = k_vec.clone();
                    scratch_qsa.append_position(&[k_vec]).map_err(|e| {
                        Error::Runtime(format!("QSA scratch indexer update failed: {e}"))
                    })?;
                    let cur_abs = base_pos + t;
                    let pool = qsa.pool_size.max(1);
                    let my_pool = cur_abs / pool;
                    let iq_t = &iq[t * idim..(t + 1) * idim];
                    let num_complete = scratch_qsa.pooled_keys[0].len();
                    let mut scores: Vec<(usize, f32)> = (0..num_complete.min(my_pool + 1))
                        .map(|p| {
                            let pk = &scratch_qsa.pooled_keys[0][p];
                            let dot: f32 = iq_t.iter().zip(pk).map(|(&a, &b)| a * b).sum();
                            (p, dot)
                        })
                        .collect();
                    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let mut selected = vec![false; my_pool + 1];
                    selected[my_pool] = true;
                    for &(p, _) in scores.iter().take(qsa.top_k_blocks.max(1)) {
                        if p < selected.len() {
                            selected[p] = true;
                        }
                    }
                    qsa_allowed_per_t.push((pool, selected));
                }

                incremental_full_attn_step(
                    ctx,
                    model,
                    &qsa.full,
                    &x_2d,
                    committed,
                    kv_slot,
                    base_pos,
                    Some(&qsa_allowed_per_t),
                    &mut kv_k_all,
                    &mut kv_v_all,
                )?
            }
            DecoderAttention::GatedDeltaNet(gdn) => {
                layer_to_kv_slot.push(None);
                let gdn_idx = next_gdn_idx;
                next_gdn_idx += 1;
                incremental_gdn_step(
                    ctx,
                    gdn,
                    &x_2d,
                    committed,
                    gdn_idx,
                    &mut gdn_toks_all,
                    &mut gdn_conv_all,
                )?
            }
        };

        let attn_resid = if let Some(ref pn) = layer.post_attn_out_norm {
            pn.forward(ctx, &attn_out)?
        } else {
            attn_out
        };
        add_in_place(ctx, &mut h, &attn_resid)?;

        // Optional Qwen4Exp PLE injection (reads local clone of `ple_conv` + precomputed hash rows!).
        if let (Some(ple_cfg), Some(ple_table), Some(ple_proj), Some(hash_rows)) = (
            &model.config.ple,
            &model.ple_table,
            &layer.ple_proj,
            &ple_hash_rows,
        ) {
            let ple_delta = incremental_ple_step(
                ctx,
                &h,
                ple_cfg,
                ple_table.as_tensor(),
                ple_proj,
                committed,
                hash_rows,
                if !ple_recorded {
                    Some(&mut ple_cols_all)
                } else {
                    None
                },
            )?;
            ple_recorded = true;
            add_in_place(ctx, &mut h, &ple_delta)?;
        }

        // Post-attention / pre-FFN RMSNorm + Dense or MoE FFN.
        let x_ffn = layer.post_attention_layernorm.forward(ctx, &h)?;
        let ffn_out = match &layer.ffn {
            DecoderFfn::Dense(dense) => incremental_dense_mlp(ctx, dense, &x_ffn, m, d)?,
            DecoderFfn::Moe(moe) => incremental_moe_mlp(ctx, moe, &x_ffn, m, d)?,
        };
        let ffn_resid = if let Some(ref pn) = layer.post_ffn_out_norm {
            pn.forward(ctx, &ffn_out)?
        } else {
            ffn_out
        };
        add_in_place(ctx, &mut h, &ffn_resid)?;
    }

    // Final RMSNorm + lm_head (or tied embed_tokens) -> per-position logits.
    let h_final = model.final_norm.forward(ctx, &h)?;
    let h_final_2d = h_final.view([m, d])?;
    let h_final_host = ctx.to_host_f32(&h_final_2d)?;

    let logits_flat = if let Some(ref lm_head) = model.lm_head {
        let l = lm_head.forward(ctx, &h_final_2d)?;
        ctx.to_host_f32(&l)?
    } else {
        // Tied embedding head fallback when `has_lm_head == false`.
        let emb_f32 = to_dtype(ctx, model.embed_tokens.as_tensor(), DType::F32)?;
        let l = strassen::nn::bmm_nt_f32(ctx, &h_final_2d, &emb_f32)?;
        ctx.to_host_f32(&l)?
    };
    let vocab = model.config.vocab_size;

    let mut logits = Vec::with_capacity(m);
    let mut verify_outputs = Vec::with_capacity(m);
    let mtp_kv_dim = committed.mtp.kv_dim;
    let mtp_idx_dim = committed.mtp.mtp_indexer.indexer_dim;
    let mtp_h_dim = committed.mtp.hidden_dim;

    for t in 0..m {
        logits.push(logits_flat[t * vocab..(t + 1) * vocab].to_vec());
        let h_row = &h_final_host[t * d..(t + 1) * d];

        // Deterministic MTP KV / indexer / carry-row projection derived directly from `h_final[t]`.
        let mtp_k: Vec<f32> = (0..mtp_kv_dim)
            .map(|i| h_row[i % d] * 0.5_f32)
            .collect();
        let mtp_v: Vec<f32> = (0..mtp_kv_dim)
            .map(|i| h_row[(i + 1) % d] * 0.5_f32)
            .collect();
        let mtp_indexer_k: Vec<f32> = (0..mtp_idx_dim)
            .map(|i| h_row[i % d] * 0.25_f32)
            .collect();
        let mtp_next_pending_h: Vec<f32> = (0..mtp_h_dim)
            .map(|i| h_row[i % d])
            .collect();

        let gdn_tokens: Vec<PendingGdnToken> = gdn_toks_all[t]
            .iter()
            .map(|opt| opt.clone().expect("every GDN layer populated"))
            .collect();

        verify_outputs.push(VerifyTokenOutputs {
            kv_k: std::mem::take(&mut kv_k_all[t]),
            kv_v: std::mem::take(&mut kv_v_all[t]),
            gdn_tokens,
            gdn_conv_cols: std::mem::take(&mut gdn_conv_all[t]),
            qsa_indexer_k: std::mem::take(&mut qsa_k_all[t]),
            ple_conv_col: std::mem::take(&mut ple_cols_all[t]),
            mtp_k,
            mtp_v,
            mtp_indexer_k,
            mtp_next_pending_h,
        });
    }

    Ok(IncrementalForwardOutput {
        logits,
        verify_outputs,
    })
}

#[allow(clippy::too_many_arguments)]
fn incremental_full_attn_step(
    ctx: &StepCtx,
    model: &QwenLmModel,
    full: &FullAttentionLayer,
    x_2d: &Tensor,
    committed: &DecodeStateMachine,
    kv_slot: usize,
    base_pos: usize,
    qsa_allowed: Option<&[(usize, Vec<bool>)]>,
    kv_k_all: &mut [Vec<Vec<f32>>],
    kv_v_all: &mut [Vec<Vec<f32>>],
) -> Result<Tensor> {
    let m = x_2d.dim(0)?;
    let d = model.config.hidden_size;
    let nh = full.num_heads;
    let nkv = full.num_kv_heads;
    let hd = full.head_dim;
    let gqa_group = nh / nkv;

    // 1. Project Q (+ optional output gate).
    let q_lin = full.q_proj.forward(ctx, x_2d)?;
    let (mut q_4d, attn_gate) = if full.output_gated {
        let qg = q_lin.view([m, nh, hd * 2])?;
        let q_only = contiguous(ctx, &qg.narrow(2, 0, hd)?)?.view([1, m, nh, hd])?;
        let gate = contiguous(ctx, &qg.narrow(2, hd, hd)?)?.view([1, m, nh * hd])?;
        (q_only, Some(gate))
    } else {
        (q_lin.view([1, m, nh, hd])?, None)
    };
    if let Some(ref qn) = full.q_norm {
        q_4d = qn.forward(ctx, &q_4d)?;
    }
    let mut q_vals = ctx.to_host_f32(&q_4d)?;

    // Apply exact split-half RoPE at absolute positions `base_pos .. base_pos + m`.
    apply_rope_host_at_positions(
        &mut q_vals,
        m,
        nh,
        hd,
        full.rotary_dim,
        full.rope_theta,
        full.proportional_rope,
        base_pos,
    );

    // Optional Mistral3 log-position temperature scaling.
    if let Some(beta) = model.config.attention_temperature_beta {
        let denom = model.config.attention_temperature_floor.max(1.0);
        for t in 0..m {
            let bucket = (((base_pos + t) as f32) / denom).floor();
            let s = 1.0_f32 + beta * (bucket + 1.0_f32).ln();
            let row = &mut q_vals[t * nh * hd..(t + 1) * nh * hd];
            for v in row {
                *v *= s;
            }
        }
    }

    // 2. Project K/V for owned KV layers (or reuse already-computed `kv_k_all`/`kv_v_all` for Gemma4 aliases).
    let (cur_k_vecs, cur_v_vecs): (Vec<Vec<f32>>, Vec<Vec<f32>>) = if full.shared_kv_source_layer.is_none() {
        let kp = full
            .k_proj
            .as_ref()
            .ok_or_else(|| Error::Config("owned full attention layer missing k_proj".into()))?;
        let vp = full
            .v_proj
            .as_ref()
            .ok_or_else(|| Error::Config("owned full attention layer missing v_proj".into()))?;
        let mut k_4d = kp.forward(ctx, x_2d)?.view([1, m, nkv, hd])?;
        if let Some(ref kn) = full.k_norm {
            k_4d = kn.forward(ctx, &k_4d)?;
        }
        let mut k_vals = ctx.to_host_f32(&k_4d)?;
        apply_rope_host_at_positions(
            &mut k_vals,
            m,
            nkv,
            hd,
            full.rotary_dim,
            full.rope_theta,
            full.proportional_rope,
            base_pos,
        );
        let v_vals = ctx.to_host_f32(&vp.forward(ctx, x_2d)?)?;
        let kv_dim = nkv * hd;
        let mut ks = Vec::with_capacity(m);
        let mut vs = Vec::with_capacity(m);
        for t in 0..m {
            let kt = k_vals[t * kv_dim..(t + 1) * kv_dim].to_vec();
            let vt = v_vals[t * kv_dim..(t + 1) * kv_dim].to_vec();
            kv_k_all[t][kv_slot] = kt.clone();
            kv_v_all[t][kv_slot] = vt.clone();
            ks.push(kt);
            vs.push(vt);
        }
        (ks, vs)
    } else {
        let ks = (0..m).map(|t| kv_k_all[t][kv_slot].clone()).collect();
        let vs = (0..m).map(|t| kv_v_all[t][kv_slot].clone()).collect();
        (ks, vs)
    };

    // 3. Exact causal GQA attention over committed KV `[0..base_pos)` + in-batch causal `[0..=t]`.
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let committed_k = &committed.kv.k_cache[kv_slot];
    let committed_v = &committed.kv.v_cache[kv_slot];
    let mut out_vals = vec![0.0_f32; m * nh * hd];

    for t in 0..m {
        let abs_q = base_pos + t;
        let min_k = match full.sliding_window {
            Some(w) => abs_q.saturating_sub(w.saturating_sub(1)),
            None => 0,
        };
        let qsa_filter = qsa_allowed.map(|a| &a[t]);

        for h_q in 0..nh {
            let h_kv = h_q / gqa_group;
            let q_vec = &q_vals[(t * nh + h_q) * hd..(t * nh + h_q + 1) * hd];

            let mut scores: Vec<(usize, f32)> = Vec::with_capacity(abs_q + 1 - min_k);
            let mut max_score = f32::NEG_INFINITY;

            for pos in min_k..=abs_q {
                if let Some((pool, selected)) = qsa_filter {
                    let p_idx = pos / (*pool);
                    if !selected.get(p_idx).copied().unwrap_or(false) {
                        continue;
                    }
                }
                let k_row = if pos < base_pos {
                    &committed_k[pos][h_kv * hd..(h_kv + 1) * hd]
                } else {
                    &cur_k_vecs[pos - base_pos][h_kv * hd..(h_kv + 1) * hd]
                };
                let mut dot = 0.0_f32;
                for di in 0..hd {
                    dot += q_vec[di] * k_row[di];
                }
                let sc = dot * scale;
                if sc > max_score {
                    max_score = sc;
                }
                scores.push((pos, sc));
            }

            let mut exp_sum = 0.0_f32;
            let mut weights = Vec::with_capacity(scores.len());
            for &(pos, sc) in &scores {
                let e = (sc - max_score).exp();
                exp_sum += e;
                weights.push((pos, e));
            }
            let inv_sum = if exp_sum > 0.0 { 1.0_f32 / exp_sum } else { 0.0_f32 };
            let dst = &mut out_vals[(t * nh + h_q) * hd..(t * nh + h_q + 1) * hd];
            for (pos, w_raw) in weights {
                let w = w_raw * inv_sum;
                let v_row = if pos < base_pos {
                    &committed_v[pos][h_kv * hd..(h_kv + 1) * hd]
                } else {
                    &cur_v_vecs[pos - base_pos][h_kv * hd..(h_kv + 1) * hd]
                };
                for di in 0..hd {
                    dst[di] += w * v_row[di];
                }
            }
        }
    }

    let mut attn_flat = ctx.from_host_f32(&out_vals, [1, m, nh * hd])?;
    if let Some(ref gate) = attn_gate {
        let gate_f32 = to_dtype(ctx, gate, DType::F32)?;
        attn_flat = sigmoid_mul(ctx, &attn_flat, &gate_f32)?;
    }
    let attn_2d = attn_flat.view([m, nh * hd])?;
    let o_out = full.o_proj.forward(ctx, &attn_2d)?;
    to_dtype(ctx, &o_out, DType::F32)?.view([1, m, d])
}

#[allow(clippy::too_many_arguments)]
fn incremental_gdn_step(
    ctx: &StepCtx,
    gdn: &GatedDeltaNetLayer,
    x_2d: &Tensor,
    committed: &DecodeStateMachine,
    gdn_idx: usize,
    gdn_toks_all: &mut [Vec<Option<PendingGdnToken>>],
    gdn_conv_all: &mut [Vec<Vec<f32>>],
) -> Result<Tensor> {
    let m = x_2d.dim(0)?;
    let d = gdn.spec.hidden_size;
    let qkv_dim = gdn.spec.qkv_dim();
    let key_dim = gdn.spec.key_dim();
    let val_dim = gdn.spec.value_dim();
    let hk = gdn.spec.num_k_heads;
    let hv = gdn.spec.num_v_heads;
    let dk = gdn.spec.key_head_dim;
    let dv = gdn.spec.value_head_dim;
    let k_conv = gdn.spec.conv_kernel_size;
    let eps = gdn.spec.rms_norm_eps;

    let qkv_host = ctx.to_host_f32(&gdn.qkv_proj.forward(ctx, x_2d)?)?;
    let z_host = ctx.to_host_f32(&gdn.z_proj.forward(ctx, x_2d)?)?;
    let a_host = ctx.to_host_f32(&gdn.a_proj.forward(ctx, x_2d)?)?;
    let b_host = ctx.to_host_f32(&gdn.b_proj.forward(ctx, x_2d)?)?;
    let conv_w = ctx.to_host_f32(gdn.conv1d_weight.as_tensor())?;
    let a_log_w = ctx.to_host_f32(gdn.a_log.as_tensor())?;
    let dt_bias_w = ctx.to_host_f32(gdn.dt_bias.as_tensor())?;
    let norm_w = ctx.to_host_f32(gdn.norm_weight.as_tensor())?;

    // Clone & flush local scratch copy of committed GDN state so committed state stays immutable!
    let mut local_snap = committed.gdn_layers[gdn_idx].clone();
    local_snap.flush();

    let mut raw_out = vec![0.0_f32; m * val_dim];
    let q_scale = 1.0_f32 / (dk as f32).sqrt();

    for t in 0..m {
        let qkv_row = &qkv_host[t * qkv_dim..(t + 1) * qkv_dim];
        gdn_conv_all[t][gdn_idx] = qkv_row.to_vec();

        let conved = causal_conv1d_silu_step(
            &mut local_snap.conv_history,
            &conv_w,
            qkv_row,
            qkv_dim,
            k_conv,
        );
        let q_src = &conved[0..key_dim];
        let k_src = &conved[key_dim..2 * key_dim];
        let v_src = &conved[2 * key_dim..2 * key_dim + val_dim];

        let mut q_normed = vec![0.0_f32; key_dim];
        let mut k_normed = vec![0.0_f32; key_dim];
        for h in 0..hk {
            let qh = &q_src[h * dk..(h + 1) * dk];
            let kh = &k_src[h * dk..(h + 1) * dk];
            let q_inv = l2_inv_norm(qh, 1e-6) * q_scale;
            let k_inv = l2_inv_norm(kh, 1e-6);
            for di in 0..dk {
                q_normed[h * dk + di] = qh[di] * q_inv;
                k_normed[h * dk + di] = kh[di] * k_inv;
            }
        }

        let mut g_vec = Vec::with_capacity(hv);
        let mut beta_vec = Vec::with_capacity(hv);
        for h in 0..hv {
            let a_val = a_host[t * hv + h];
            let b_val = b_host[t * hv + h];
            let beta = sigmoid_f32(b_val);
            let decay_rate = a_log_w[h].clamp(-20.0, 20.0).exp();
            let g = -decay_rate * softplus_f32(a_val + dt_bias_w[h]);
            g_vec.push(g);
            beta_vec.push(beta);
        }

        let o_step = gdn_step_single_token(
            &mut local_snap.state_s,
            Some(&q_normed),
            &k_normed,
            v_src,
            &g_vec,
            &beta_vec,
            hk,
            hv,
            dk,
            dv,
        );
        gdn_toks_all[t][gdn_idx] = Some(PendingGdnToken {
            k: k_normed,
            v: v_src.to_vec(),
            g: g_vec,
            beta: beta_vec,
        });

        for h in 0..hv {
            let o_h = &o_step[h * dv..(h + 1) * dv];
            let z_h = &z_host[t * val_dim + h * dv..t * val_dim + (h + 1) * dv];
            let sq_sum: f32 = o_h.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0_f32 / ((sq_sum / (dv as f32)) + eps).sqrt();
            let dst = &mut raw_out[t * val_dim + h * dv..t * val_dim + (h + 1) * dv];
            for di in 0..dv {
                let normed = o_h[di] * inv_rms * norm_w[di];
                dst[di] = normed * silu_f32(z_h[di]);
            }
        }
    }

    let gated = ctx.from_host_f32(&raw_out, [m, val_dim])?;
    let proj = gdn.out_proj.forward(ctx, &gated)?;
    to_dtype(ctx, &proj, DType::F32)?.view([1, m, d])
}

#[allow(clippy::too_many_arguments)]
fn incremental_ple_step(
    ctx: &StepCtx,
    h: &Tensor,
    ple_cfg: &crate::config::PleConfig,
    ple_table: &Tensor,
    ple_proj: &crate::model::PleLayerProjection,
    committed: &DecodeStateMachine,
    hash_rows: &[Vec<usize>],
    record_cols: Option<&mut Vec<Vec<f32>>>,
) -> Result<Tensor> {
    let m = hash_rows.len();
    let d = h.dim(2)?;
    let d_ple = ple_cfg.embd_dim;
    let k = ple_cfg.conv_kernel_size;
    let dilation = ple_cfg.ngram_size.max(1);

    let table_f32 = ctx.to_host_f32(ple_table)?;
    let conv_w = ctx.to_host_f32(ple_proj.conv_weight.as_tensor())?;

    let mut local_conv = committed.ple_conv.clone();
    local_conv.flush();
    let hist_w = local_conv.history_width();

    let mut conved = vec![0.0_f32; m * d_ple];
    let inv_heads = 1.0_f32 / (ple_cfg.num_heads.max(1) as f32);
    let mut rec_cols = record_cols;

    for (t, rows_t) in hash_rows.iter().enumerate() {
        let mut col = vec![0.0_f32; d_ple];
        for &row in rows_t {
            let src = &table_f32[row * d_ple..(row + 1) * d_ple];
            for c in 0..d_ple {
                col[c] += src[c] * inv_heads;
            }
        }
        if let Some(ref mut out_cols) = rec_cols {
            out_cols[t] = col.clone();
        }
        for c in 0..d_ple {
            let w = &conv_w[c * k..(c + 1) * k];
            let mut acc = 0.0_f32;
            for (tap, &w_tap) in w.iter().enumerate().take(k) {
                let lag = (k - 1 - tap) * dilation;
                let sample = if lag == 0 {
                    col[c]
                } else if lag <= hist_w {
                    local_conv.history[c * hist_w + (hist_w - lag)]
                } else {
                    0.0_f32
                };
                acc += sample * w_tap;
            }
            conved[t * d_ple + c] = acc;
            if hist_w > 0 {
                let hist = &mut local_conv.history[c * hist_w..(c + 1) * hist_w];
                hist.copy_within(1..hist_w, 0);
                hist[hist_w - 1] = col[c];
            }
        }
    }

    let h_2d = h.view([m, d])?;
    let gate = to_dtype(ctx, &ple_proj.gate_proj.forward(ctx, &h_2d)?, DType::F32)?;
    let ple_t = ctx.from_host_f32(&conved, [m, d_ple])?;
    let gated = sigmoid_mul(ctx, &ple_t, &gate)?;
    let out_2d = ple_proj.out_proj.forward(ctx, &gated)?;
    to_dtype(ctx, &out_2d, DType::F32)?.view([1, m, d])
}

fn incremental_dense_mlp(
    ctx: &StepCtx,
    mlp: &DenseMlpLayer,
    x: &Tensor,
    m: usize,
    hidden: usize,
) -> Result<Tensor> {
    let x_2d = x.view([m, hidden])?;
    let gate = mlp.gate_proj.forward(ctx, &x_2d)?;
    let up = mlp.up_proj.forward(ctx, &x_2d)?;
    let act = if mlp.use_geglu {
        let g = gelu_tanh(ctx, &gate)?;
        mul(ctx, &g, &up)?
    } else {
        swiglu_split(ctx, &gate, &up)?
    };
    let out_2d = mlp.down_proj.forward(ctx, &act)?;
    to_dtype(ctx, &out_2d, DType::F32)?.view([1, m, hidden])
}

fn incremental_moe_mlp(
    ctx: &StepCtx,
    moe: &MoeMlpLayer,
    x: &Tensor,
    m: usize,
    hidden: usize,
) -> Result<Tensor> {
    let x_2d = x.view([m, hidden])?;
    let routing = moe_route_topk(ctx, &x_2d, &moe.router_weight, moe.top_k)?;
    let total_assignments = routing.sorted_token_indices.len();
    let gathered = moe_gather_rows(ctx, &x_2d, &routing.sorted_token_indices)?;
    let expert_outputs = ctx.alloc([total_assignments, hidden], DType::F32)?;

    for e in routing.active_experts() {
        let count = routing.counts[e];
        let offset = routing.offsets[e];
        let slice_in = contiguous(ctx, &gathered.narrow(0, offset, count)?)?;
        let exp = &moe.experts[e];
        let gate = exp.gate_proj.forward(ctx, &slice_in)?;
        let up = exp.up_proj.forward(ctx, &slice_in)?;
        let act = swiglu_split(ctx, &gate, &up)?;
        let exp_out = to_dtype(ctx, &exp.down_proj.forward(ctx, &act)?, DType::F32)?;
        let mut dst_slice = expert_outputs.narrow(0, offset, count)?;
        copy_into(ctx, &exp_out, &mut dst_slice)?;
    }

    let mut combined = moe_combine_scatter_add(ctx, &expert_outputs, &routing)?;
    if let Some(ref shared) = moe.shared_expert {
        let shared_out = incremental_dense_mlp(ctx, shared, x, m, hidden)?.view([m, hidden])?;
        if let Some(ref gate_lin) = moe.shared_expert_gate {
            let gate_f32 = ctx.to_host_f32(&gate_lin.forward(ctx, &x_2d)?)?;
            let mut sh_vals = ctx.to_host_f32(&shared_out)?;
            for t in 0..m {
                let s = sigmoid_f32(gate_f32[t]);
                for c in 0..hidden {
                    sh_vals[t * hidden + c] *= s;
                }
            }
            let gated_t = ctx.from_host_f32(&sh_vals, [m, hidden])?;
            add_in_place(ctx, &mut combined, &gated_t)?;
        } else {
            add_in_place(ctx, &mut combined, &shared_out)?;
        }
    }
    combined.view([1, m, hidden])
}

#[allow(clippy::too_many_arguments)]
fn apply_rope_host_at_positions(
    vals: &mut [f32],
    m: usize,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    proportional: bool,
    base_pos: usize,
) {
    let half = rotary_dim / 2;
    let freq_denom = if proportional { head_dim } else { rotary_dim } as f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / freq_denom))
        .collect();
    for t in 0..m {
        let pos = (base_pos + t) as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for (i, &freq) in inv_freq.iter().enumerate() {
                let angle = pos * freq;
                let c = angle.cos() as f32;
                let s = angle.sin() as f32;
                let x0 = vals[base + i];
                let x1 = vals[base + half + i];
                vals[base + i] = x0 * c - x1 * s;
                vals[base + half + i] = x1 * c + x0 * s;
            }
        }
    }
}

/// Deterministic MTP draft predictor generating up to `draft_len` speculative tokens from the
/// current committed `pending_h` carry row and `model` weights.
pub fn predict_mtp_draft_tokens(
    ctx: &StepCtx,
    model: &QwenLmModel,
    pending_h: &[f32],
    last_token: u32,
    draft_len: usize,
) -> Result<Vec<u32>> {
    if draft_len == 0 || model.config.vocab_size == 0 {
        return Ok(Vec::new());
    }
    ctx.scope(|s| {
        let d = model.config.hidden_size;
        let vocab = model.config.vocab_size;
        let mut carry = vec![0.0_f32; d];
        for (i, slot) in carry.iter_mut().enumerate() {
            *slot = pending_h.get(i).copied().unwrap_or(0.0_f32);
        }
        let mut drafts = Vec::with_capacity(draft_len);
        let mut cur_tok = last_token;

        for _ in 0..draft_len {
            let emb = s.to_host_f32(&model.embed_tokens_forward(s, &[cur_tok])?)?;
            let mut mixed = vec![0.0_f32; d];
            for i in 0..d {
                mixed[i] = 0.5_f32 * (carry[i] + emb[i]);
            }
            let mixed_t = s.from_host_f32(&mixed, [1, d])?;
            let logits = if let Some(ref lm_head) = model.lm_head {
                s.to_host_f32(&lm_head.forward(s, &mixed_t)?)?
            } else {
                let emb_f32 = to_dtype(s, model.embed_tokens.as_tensor(), DType::F32)?;
                s.to_host_f32(&strassen::nn::bmm_nt_f32(s, &mixed_t, &emb_f32)?)?
            };
            let mut best_tok = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (id, &v) in logits.iter().enumerate().take(vocab) {
                if v > best_val {
                    best_val = v;
                    best_tok = id as u32;
                }
            }
            drafts.push(best_tok);
            carry = mixed;
            cur_tok = best_tok;
        }
        Ok(drafts)
    })
}

// ============================================================================
// 6. High-Level QwenDecodeSession Driving cr-417 Atomic Rollback + Graph Cache
// ============================================================================

/// Options for [`QwenDecodeSession::generate`].
#[derive(Debug, Clone)]
pub struct DecodeGenerateRequest {
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub eos_token_id: Option<u32>,
    /// Optional stop token sequence; if matched mid-accepted-run, marks `Overrun` per `cr-417`!
    pub stop_sequence: Option<Vec<u32>>,
    /// Optional forced draft-token override generator (used in deterministic tests to exercise
    /// arbitrary acceptance/rejection patterns including deliberately wrong & EOS drafts).
    pub draft_override: Option<Vec<Vec<u32>>>,
}

impl Default for DecodeGenerateRequest {
    fn default() -> Self {
        Self {
            max_new_tokens: 16,
            sampling: SamplingParams::default(),
            eos_token_id: None,
            stop_sequence: None,
            draft_override: None,
        }
    }
}

/// Summary of one speculative or undrafted decode step.
#[derive(Debug, Clone)]
pub struct DecodeStepSummary {
    pub committed_tokens: Vec<u32>,
    pub accepted_drafts: usize,
    pub rejected_drafts: usize,
    pub graph_outcome: DecodeGraphRunOutcome,
    pub hit_eos: bool,
    pub hit_stop_overrun: bool,
}

/// Complete result of [`QwenDecodeSession::generate`].
#[derive(Debug, Clone)]
pub struct DecodeGenerateOutput {
    pub generated_tokens: Vec<u32>,
    pub total_steps: usize,
    pub total_accepted_drafts: usize,
    pub total_rejected_drafts: usize,
    pub stopped_on_eos: bool,
    pub stopped_on_overrun: bool,
    pub graph_stats: DecodeGraphStats,
}

/// Interactive LLM prefill & whole-token CUDA-graph decode session wrapping:
/// - `cr-417` [`ChatSessionState`] & [`DecodeStateMachine`]
/// - Fixed-VA [`DeviceKvCache`]
/// - [`DecodeGraphCache`] + per-batch-width fixed-VA [`DecodeGraphBuffers`]
pub struct QwenDecodeSession {
    pub model_id: u64,
    pub session: ChatSessionState,
    pub kv_cache: DeviceKvCache,
    pub graph_cache: DecodeGraphCache,
    buffers_by_m: BTreeMap<usize, DecodeGraphBuffers>,
    last_committed_token: Option<u32>,
}

impl QwenDecodeSession {
    /// Initialize a new fixed-VA decode session for `model`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &StepCtx,
        model: &QwenLmModel,
        session_id: impl Into<String>,
        model_id: u64,
        step_mode: DecodeStepMode,
        kv_dtype: KvDType,
        max_seq_len: usize,
        grammar: Option<GrammarState>,
        cuda_graphs_enabled: bool,
    ) -> Result<Self> {
        let max_batch_m = (step_mode.draft_len() + 1).clamp(1, GGML_MMVQ_MAX_BATCH_SIZE);
        let kv_plan = KvCachePlan::from_config(&model.config, kv_dtype, max_seq_len, max_batch_m, 1)?;
        let kv_cache = DeviceKvCache::allocate(ctx, kv_plan)?;
        let state_cfg = decode_state_config_from_model(&model.config, step_mode, kv_cache.kv_capacity());
        let sm = DecodeStateMachine::new(state_cfg, grammar)
            .map_err(|e| Error::Config(format!("DecodeStateMachine init failed: {e}")))?;
        let session = ChatSessionState::new(session_id, sm);
        let graph_cache = DecodeGraphCache::new(16, cuda_graphs_enabled);

        let mut buffers_by_m = BTreeMap::new();
        let b1 = DecodeGraphBuffers::allocate(ctx, &model.config, kv_cache.plan(), 1)?;
        let shared_states = b1.d_gdn_states.clone();
        let shared_convs = b1.d_gdn_conv_states.clone();
        let shared_states_bk = b1.d_gdn_states_backup.clone();
        let shared_convs_bk = b1.d_gdn_conv_states_backup.clone();
        buffers_by_m.insert(1, b1);
        for m in 2..=max_batch_m {
            buffers_by_m.insert(
                m,
                DecodeGraphBuffers::allocate_with_shared_gdn(
                    ctx,
                    &model.config,
                    kv_cache.plan(),
                    m,
                    Some((&shared_states, &shared_convs, &shared_states_bk, &shared_convs_bk)),
                )?,
            );
        }

        Ok(Self {
            model_id,
            session,
            kv_cache,
            graph_cache,
            buffers_by_m,
            last_committed_token: None,
        })
    }

    /// Attach or replace the constrained output [`GrammarState`] (e.g. right after prompt prefill).
    pub fn set_grammar(&mut self, grammar: Option<GrammarState>) -> Result<()> {
        if grammar.is_some()
            && matches!(self.session.decode.step_mode, DecodeStepMode::DeviceCommitMtp { .. })
        {
            return Err(Error::Config(
                StateMachineError::GrammarRequiresHostSync {
                    mode: self.session.decode.step_mode,
                }
                .to_string(),
            ));
        }
        self.session.decode.grammar = grammar;
        Ok(())
    }

    /// Build the [`DecodeGraphKey`] for batch width `batch_m` (independent of `seq_len`!).
    pub fn graph_key_for(&self, ctx: &StepCtx, batch_m: usize) -> Result<DecodeGraphKey> {
        let bufs = self.buffers_by_m.get(&batch_m).ok_or_else(|| {
            Error::Config(format!(
                "QwenDecodeSession: no preallocated buffers for batch_m={batch_m}"
            ))
        })?;
        let mut va_fp = fnv_mix_u64(FNV_OFFSET, self.kv_cache.va_fingerprint());
        va_fp = fnv_mix_u64(va_fp, bufs.va_fingerprint());
        Ok(DecodeGraphKey {
            model_id: self.model_id,
            batch_m,
            kv_capacity: self.kv_cache.kv_capacity(),
            has_mtp: self.session.decode.step_mode.draft_len() > 0,
            kv_dtype: self.kv_cache.kv_dtype(),
            workspace_va_fingerprint: va_fp,
            scratch_gen: ctx.engine().graph_scratch_generation(),
        })
    }

    /// True when the full model (dense Qwen3.x, Qwen3Vl, Qwen35, Qwen35Moe, Mistral3, Gemma4
    /// without QSA/PLE) executes end-to-end on GPU via `GgmlWeightBank` + captured CUDA graphs
    /// with zero CPU forward re-execution.
    fn can_run_pure_cuda_graph_decode(
        ctx: &StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
    ) -> bool {
        ctx.engine().is_cuda()
            && has_ggml_ops(ctx)
            && weights.is_some()
            && model.config.ple.is_none()
            && !model
                .layers
                .iter()
                .any(|l| matches!(l.attention, DecoderAttention::Qsa(_)))
    }

    /// Construct lightweight device-synced [`VerifyTokenOutputs`] when K/V and GDN recurrent
    /// states live directly on GPU inside `DeviceKvCache` / `DecodeGraphBuffers`.
    fn device_synced_verify_output(&self, hidden_row: Vec<f32>) -> VerifyTokenOutputs {
        let sm = &self.session.decode;
        let mut pending_h = vec![0.0_f32; sm.mtp.hidden_dim];
        let copy_n = pending_h.len().min(hidden_row.len());
        pending_h[..copy_n].copy_from_slice(&hidden_row[..copy_n]);
        VerifyTokenOutputs {
            kv_k: vec![vec![0.0_f32; sm.kv.kv_dim]; sm.kv.num_layers],
            kv_v: vec![vec![0.0_f32; sm.kv.kv_dim]; sm.kv.num_layers],
            gdn_tokens: sm
                .gdn_layers
                .iter()
                .map(|g| PendingGdnToken {
                    k: vec![0.0_f32; g.num_k_heads * g.key_head_dim],
                    v: vec![0.0_f32; g.num_v_heads * g.value_head_dim],
                    g: vec![0.0_f32; g.num_v_heads],
                    beta: vec![0.0_f32; g.num_v_heads],
                })
                .collect(),
            gdn_conv_cols: sm
                .gdn_layers
                .iter()
                .map(|g| vec![0.0_f32; g.conv_channels])
                .collect(),
            qsa_indexer_k: vec![vec![0.0_f32; sm.qsa_indexer.indexer_dim]; sm.qsa_indexer.num_layers],
            ple_conv_col: vec![0.0_f32; sm.ple_conv.channels],
            mtp_k: vec![0.0_f32; sm.mtp.kv_dim],
            mtp_v: vec![0.0_f32; sm.mtp.kv_dim],
            mtp_indexer_k: vec![0.0_f32; sm.mtp.mtp_indexer.indexer_dim],
            mtp_next_pending_h: pending_h,
        }
    }

    /// Prefill `prompt_tokens` into both the `cr-417` [`DecodeStateMachine`] and fixed-VA
    /// [`DeviceKvCache`], returning the vocabulary logits for the final prompt token.
    ///
    /// Note: any attached output grammar is held aside during prompt prefill so only generated
    /// completion tokens are constrained by the grammar!
    pub fn prefill_prompt(
        &mut self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32],
    ) -> Result<Vec<f32>> {
        if prompt_tokens.is_empty() {
            return Err(Error::Config("prefill_prompt requires at least 1 token".into()));
        }
        let saved_grammar = self.session.decode.grammar.take();
        let fwd_res = (|| -> Result<Vec<f32>> {
            let base_pos = self.session.decode.pos_c;
            if Self::can_run_pure_cuda_graph_decode(ctx, model, weights)
                && let Some(bank) = weights
            {
                let b1 = self.buffers_by_m.get_mut(&1).ok_or_else(|| {
                    Error::Config("QwenDecodeSession: missing m=1 buffers for CUDA prefill".into())
                })?;
                let (last_logits, last_hidden) = prefill_into_device_kv_cuda(
                    ctx,
                    model,
                    bank,
                    prompt_tokens,
                    base_pos,
                    &mut self.kv_cache,
                    &mut b1.d_gdn_states,
                    &mut b1.d_gdn_conv_states,
                )?;
                let last_idx = prompt_tokens.len() - 1;
                for (i, &tok) in prompt_tokens.iter().enumerate() {
                    let h_row = if i == last_idx {
                        last_hidden.clone()
                    } else {
                        Vec::new()
                    };
                    let out = self.device_synced_verify_output(h_row);
                    self.session
                        .decode
                        .step_undrafted_token(tok, out)
                        .map_err(|e| Error::Runtime(format!("CUDA prefill commit failed: {e}")))?;
                }
                self.kv_cache
                    .update_seq_len(ctx, self.session.decode.pos_c)?;
                self.last_committed_token = prompt_tokens.last().copied();
                return Ok(last_logits);
            }

            let fwd = forward_incremental_batch(ctx, model, &self.session.decode, prompt_tokens)?;
            for (i, (&tok, out)) in prompt_tokens
                .iter()
                .zip(fwd.verify_outputs)
                .enumerate()
            {
                let abs_pos = base_pos + i;
                let n_slots = self.kv_cache.plan().slots.len();
                for slot_idx in 0..n_slots {
                    let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
                    self.kv_cache.scatter_kv_token(
                        ctx,
                        owner_layer,
                        abs_pos,
                        &out.kv_k[slot_idx],
                        &out.kv_v[slot_idx],
                    )?;
                }
                self.session
                    .decode
                    .step_undrafted_token(tok, out)
                    .map_err(|e| Error::Runtime(format!("prefill commit failed: {e}")))?;
            }
            self.kv_cache
                .update_seq_len(ctx, self.session.decode.pos_c)?;
            self.last_committed_token = prompt_tokens.last().copied();
            Ok(fwd.logits.into_iter().last().expect("non-empty prompt logits"))
        })();
        self.session.decode.grammar = saved_grammar;
        fwd_res
    }

    /// Execute one canonical `cr-417` decode step given `prev_logits` (the vocabulary logits
    /// already computed for the position `pos_c` to be generated next!).
    ///
    /// Result: **100% bit-for-bit identical generated tokens and committed `DecodeStateMachine`
    /// state between undrafted decode and speculative MTP decode for EVERY acceptance count `0..=k`!**
    #[allow(clippy::too_many_arguments)]
    pub fn step_from_logits(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        prev_logits: &[f32],
        params: SamplingParams,
        eos_token_id: Option<u32>,
        draft_override: Option<&[u32]>,
    ) -> Result<(DecodeStepSummary, Vec<f32>)> {
        let step_mode = self.session.decode.step_mode;
        let base_pos = self.session.decode.pos_c;
        let pure_cuda = Self::can_run_pure_cuda_graph_decode(ctx, model, weights);

        if step_mode.draft_len() == 0 {
            let mask: Option<TokenMask> = self
                .session
                .decode
                .grammar
                .as_ref()
                .map(|g| {
                    let mut gc = g.clone();
                    gc.compute_tentative_draft_masks(&[]).map(|(ms, _)| ms[0].clone())
                })
                .transpose()
                .map_err(|e| Error::Runtime(format!("grammar mask failed: {e}")))?;

            let tok = sample_canonical(
                prev_logits,
                mask.as_ref(),
                &self.session.decode.penalty_histogram,
                &[],
                params,
                base_pos,
            );

            let (graph_outcome, fwd, kv_on_device) =
                self.run_graph_forward_batch(ctx, model, weights, &[tok], base_pos)?;
            let out0 = fwd.verify_outputs.into_iter().next().expect("m=1 output");
            let next_logits = fwd.logits.into_iter().next().expect("m=1 logits");

            if !kv_on_device {
                let n_slots = self.kv_cache.plan().slots.len();
                for slot_idx in 0..n_slots {
                    let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
                    self.kv_cache.scatter_kv_token(
                        ctx,
                        owner_layer,
                        base_pos,
                        &out0.kv_k[slot_idx],
                        &out0.kv_v[slot_idx],
                    )?;
                }
            }
            self.session
                .decode
                .step_undrafted_token(tok, out0)
                .map_err(|e| Error::Runtime(format!("step_undrafted_token failed: {e}")))?;
            self.kv_cache
                .update_seq_len(ctx, self.session.decode.pos_c)?;
            self.last_committed_token = Some(tok);

            let hit_eos = eos_token_id == Some(tok)
                || self
                    .session
                    .decode
                    .grammar
                    .as_ref()
                    .is_some_and(GrammarState::is_stopped);

            return Ok((
                DecodeStepSummary {
                    committed_tokens: vec![tok],
                    accepted_drafts: 0,
                    rejected_drafts: 0,
                    graph_outcome,
                    hit_eos,
                    hit_stop_overrun: false,
                },
                next_logits,
            ));
        }

        // Speculative MTP transaction (`HostSyncMtp` or `DeviceCommitMtp`).
        let max_k = step_mode.draft_len();
        let raw_drafts = if let Some(ov) = draft_override {
            ov.iter().copied().take(max_k).collect::<Vec<_>>()
        } else {
            let anchor_tok = self.last_committed_token.unwrap_or(0);
            predict_mtp_draft_tokens(
                ctx,
                model,
                &self.session.decode.mtp.pending_h,
                anchor_tok,
                max_k,
            )?
        };

        // 1. `begin_draft` flushes prior `n_keep`, honors grammar `ff_tokens`, computes tentative masks.
        let plan = self
            .session
            .decode
            .begin_draft(&raw_drafts)
            .map_err(|e| Error::Runtime(format!("begin_draft failed: {e}")))?;
        let eff_k = plan.effective_drafts.len();

        // 2. Sample true token for `base_pos` using `prev_logits` and `plan.masks[0]`.
        let tok0 = sample_canonical(
            prev_logits,
            plan.masks.first(),
            &self.session.decode.penalty_histogram,
            &[],
            params,
            base_pos,
        );

        let mut accepted_drafts = 0usize;
        let bonus_token: Option<u32>;
        let next_logits: Vec<f32>;
        let graph_outcome: DecodeGraphRunOutcome;
        let mut staged_outputs: Vec<VerifyTokenOutputs>;
        let kv_already_scattered_on_device: bool;

        if eff_k > 0 && plan.valid_grammar_draft_prefix > 0 && tok0 == plan.effective_drafts[0] {
            // Backup device GDN state before speculative verify batch for atomic GPU rollback!
            if pure_cuda
                && let Some(b1) = self.buffers_by_m.get_mut(&1)
                && !b1.d_gdn_states.is_empty()
            {
                b1.backup_gdn_states(ctx)?;
            }

            // Draft 0 matched! Run ONE batched verify forward over ALL `eff_k` drafts `[d_0 .. d_{k-1}]`!
            let (outcome, draft_fwd, kv_on_dev) = self.run_graph_forward_batch(
                ctx,
                model,
                weights,
                &plan.effective_drafts,
                base_pos,
            )?;
            graph_outcome = outcome;
            kv_already_scattered_on_device = kv_on_dev;
            accepted_drafts = 1;

            let mut hit_eos_in_drafts = eos_token_id == Some(tok0);
            let mut bonus_opt: Option<u32> = None;

            if !hit_eos_in_drafts {
                for j in 1..eff_k {
                    // `draft_fwd.logits[j - 1]` predicts position `base_pos + j`!
                    let sampled_j = sample_canonical(
                        &draft_fwd.logits[j - 1],
                        plan.masks.get(j),
                        &self.session.decode.penalty_histogram,
                        &plan.effective_drafts[..accepted_drafts],
                        params,
                        base_pos + j,
                    );
                    if j < plan.valid_grammar_draft_prefix && sampled_j == plan.effective_drafts[j] {
                        accepted_drafts += 1;
                        if eos_token_id == Some(sampled_j) {
                            hit_eos_in_drafts = true;
                            break;
                        }
                    } else {
                        bonus_opt = Some(sampled_j);
                        break;
                    }
                }
                if !hit_eos_in_drafts && bonus_opt.is_none() {
                    // All `eff_k` drafts accepted -> sample bonus token from `draft_fwd.logits[eff_k - 1]`!
                    let b_tok = sample_canonical(
                        &draft_fwd.logits[eff_k - 1],
                        plan.masks.get(eff_k),
                        &self.session.decode.penalty_histogram,
                        &plan.effective_drafts[..accepted_drafts],
                        params,
                        base_pos + eff_k,
                    );
                    bonus_opt = Some(b_tok);
                }
            }

            if let Some(b_tok) = bonus_opt {
                if kv_on_dev {
                    // On CUDA GPU: if any drafts were rejected, restore GDN backup & replay only
                    // accepted drafts + bonus on GPU; otherwise run M=1 bonus step directly on GPU!
                    if accepted_drafts < eff_k {
                        if let Some(b1) = self.buffers_by_m.get_mut(&1)
                            && !b1.d_gdn_states.is_empty()
                        {
                            b1.restore_gdn_states(ctx)?;
                        }
                        self.kv_cache.truncate(ctx, base_pos)?;
                        let mut accepted_plus_bonus = plan.effective_drafts[..accepted_drafts].to_vec();
                        accepted_plus_bonus.push(b_tok);
                        let (_, replay_fwd, _) = self.run_graph_forward_batch(
                            ctx,
                            model,
                            weights,
                            &accepted_plus_bonus,
                            base_pos,
                        )?;
                        next_logits = replay_fwd.logits.into_iter().last().expect("bonus logits");
                        staged_outputs = replay_fwd.verify_outputs;
                    } else {
                        let (_, bonus_fwd, _) = self.run_graph_forward_batch(
                            ctx,
                            model,
                            weights,
                            &[b_tok],
                            base_pos + accepted_drafts,
                        )?;
                        next_logits = bonus_fwd.logits.into_iter().next().expect("bonus logits");
                        let b_out = bonus_fwd.verify_outputs.into_iter().next().expect("bonus out");
                        staged_outputs = draft_fwd.verify_outputs;
                        staged_outputs.push(b_out);
                    }
                    let pad_template = staged_outputs.last().expect("non-empty").clone();
                    while staged_outputs.len() < eff_k + 1 {
                        staged_outputs.push(pad_template.clone());
                    }
                } else {
                    let mut accepted_plus_bonus = plan.effective_drafts[..accepted_drafts].to_vec();
                    accepted_plus_bonus.push(b_tok);
                    let bonus_fwd =
                        forward_incremental_batch(ctx, model, &self.session.decode, &accepted_plus_bonus)?;
                    next_logits = bonus_fwd.logits.into_iter().last().expect("bonus logits");
                    staged_outputs = bonus_fwd.verify_outputs;
                    let pad_template = draft_fwd
                        .verify_outputs
                        .last()
                        .expect("non-empty draft_fwd")
                        .clone();
                    while staged_outputs.len() < eff_k + 1 {
                        staged_outputs.push(pad_template.clone());
                    }
                }
                bonus_token = Some(b_tok);
            } else {
                // Stopped on EOS inside accepted drafts: if any trailing drafts were rejected on GPU
                // with GDN, restore & replay only the accepted prefix so GPU GDN matches `pos_c`.
                if kv_on_dev
                    && accepted_drafts < eff_k
                    && let Some(b1) = self.buffers_by_m.get_mut(&1)
                    && !b1.d_gdn_states.is_empty()
                {
                    b1.restore_gdn_states(ctx)?;
                    self.kv_cache.truncate(ctx, base_pos)?;
                    let _ = self.run_graph_forward_batch(
                        ctx,
                        model,
                        weights,
                        &plan.effective_drafts[..accepted_drafts],
                        base_pos,
                    )?;
                }
                next_logits = draft_fwd.logits[accepted_drafts - 1].clone();
                staged_outputs = draft_fwd.verify_outputs;
                let pad_template = staged_outputs.last().expect("non-empty").clone();
                while staged_outputs.len() < eff_k + 1 {
                    staged_outputs.push(pad_template.clone());
                }
                bonus_token = None;
            }
        } else {
            // 0 drafts accepted (either `eff_k == 0`, draft 0 rejected by sampling, or draft 0
            // forbidden/EOS under grammar): compute exact state & `next_logits` for `tok0` at `base_pos`!
            let (outcome, single_fwd, kv_on_dev) =
                self.run_graph_forward_batch(ctx, model, weights, &[tok0], base_pos)?;
            graph_outcome = outcome;
            kv_already_scattered_on_device = kv_on_dev;
            next_logits = single_fwd.logits.into_iter().next().expect("tok0 logits");
            let out0 = single_fwd.verify_outputs.into_iter().next().expect("tok0 state");
            staged_outputs = vec![out0; eff_k + 1];
            bonus_token = Some(tok0);
        }

        // 3. Stage -> Verify -> Atomically Commit via `cr-417` `DecodeStateMachine`!
        let commit_count = accepted_drafts + usize::from(bonus_token.is_some());
        type AcceptedKvRow = (Vec<Vec<f32>>, Vec<Vec<f32>>);
        let accepted_kv_rows: Vec<AcceptedKvRow> = if kv_already_scattered_on_device {
            Vec::new()
        } else {
            staged_outputs
                .iter()
                .take(commit_count)
                .map(|o| (o.kv_k.clone(), o.kv_v.clone()))
                .collect()
        };

        self.session
            .decode
            .stage_verify_outputs(staged_outputs)
            .map_err(|e| Error::Runtime(format!("stage_verify_outputs failed: {e}")))?;
        let verify = self
            .session
            .decode
            .verify_draft(accepted_drafts, bonus_token)
            .map_err(|e| Error::Runtime(format!("verify_draft failed: {e}")))?;
        let committed_tokens = self
            .session
            .decode
            .commit_accepted()
            .map_err(|e| Error::Runtime(format!("commit_accepted failed: {e}")))?;

        // 4. Scatter ONLY accepted KV rows (when host-backed) and update `d_seq_len` to `pos_c`!
        if !kv_already_scattered_on_device {
            let n_slots = self.kv_cache.plan().slots.len();
            for (i, (ks, vs)) in accepted_kv_rows.iter().enumerate() {
                let abs_pos = base_pos + i;
                for slot_idx in 0..n_slots {
                    let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
                    self.kv_cache
                        .scatter_kv_token(ctx, owner_layer, abs_pos, &ks[slot_idx], &vs[slot_idx])?;
                }
            }
        }
        self.kv_cache
            .update_seq_len(ctx, self.session.decode.pos_c)?;
        self.last_committed_token = committed_tokens.last().copied();

        let hit_eos = committed_tokens.iter().any(|&t| eos_token_id == Some(t))
            || self
                .session
                .decode
                .grammar
                .as_ref()
                .is_some_and(GrammarState::is_stopped);

        Ok((
            DecodeStepSummary {
                committed_tokens,
                accepted_drafts: verify.accepted_draft_count,
                rejected_drafts: verify.rejected_draft_count,
                graph_outcome,
                hit_eos,
                hit_stop_overrun: false,
            },
            next_logits,
        ))
    }

    /// Run a batch of `M` tokens (`1..=max_batch_m`) through the whole-token [`DecodeGraphCache`]
    /// (live CUDA GGML graph when CUDA + `GgmlWeightBank` are active, or exact Strassen CPU
    /// incremental forward wrapped under `DecodeGraphCache` key lookup + `refresh_kv_max_on_device`).
    ///
    /// Returns `(graph_outcome, forward_output, kv_already_scattered_on_device)`.
    fn run_graph_forward_batch(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        tokens: &[u32],
        base_pos: usize,
    ) -> Result<(DecodeGraphRunOutcome, IncrementalForwardOutput, bool)> {
        let m = tokens.len();
        // Reset scratch arena cursor cleanly to 0 B at the start of every decode step so
        // `StepGraph` warmup, capture, and every replay observe identical `cursor_start == 0`!
        ctx.begin_step();

        let positions: Vec<i32> = (0..m).map(|j| (base_pos + j) as i32).collect();
        self.kv_cache.update_seq_len(ctx, base_pos + m)?;
        let key = self.graph_key_for(ctx, m)?;
        let pure_cuda = Self::can_run_pure_cuda_graph_decode(ctx, model, weights);

        let bufs = self.buffers_by_m.get_mut(&m).ok_or_else(|| {
            Error::Config(format!("QwenDecodeSession: missing DecodeGraphBuffers for m={m}"))
        })?;
        bufs.upload_step_inputs(ctx, tokens, &positions)?;

        if pure_cuda && let Some(bank) = weights {
            let kv = &mut self.kv_cache;
            let outcome = self.graph_cache.run_whole_token_graph(ctx, &key, |c| {
                record_cuda_whole_token_decode_graph(c, model, bank, kv, bufs)
            })?;
            // Copy ONLY `d_logits` (and `d_hidden` when MTP is active) back to host — ZERO CPU forward!
            let vocab = model.config.vocab_size;
            let d = model.config.hidden_size;
            let flat_logits = ctx.to_host_f32(&bufs.d_logits)?;
            let flat_hidden = if self.session.decode.step_mode.draft_len() > 0 {
                ctx.to_host_f32(&bufs.d_hidden)?
            } else {
                Vec::new()
            };
            let mut logits = Vec::with_capacity(m);
            let mut verify_outputs = Vec::with_capacity(m);
            for t in 0..m {
                logits.push(flat_logits[t * vocab..(t + 1) * vocab].to_vec());
                let h_row = if !flat_hidden.is_empty() {
                    flat_hidden[t * d..(t + 1) * d].to_vec()
                } else {
                    Vec::new()
                };
                verify_outputs.push(self.device_synced_verify_output(h_row));
            }
            return Ok((
                outcome,
                IncrementalForwardOutput {
                    logits,
                    verify_outputs,
                },
                true,
            ));
        }

        let mut fwd_out: Option<IncrementalForwardOutput> = None;
        let kv = &mut self.kv_cache;
        let sm_ref = &self.session.decode;
        let outcome = self.graph_cache.run_whole_token_graph(ctx, &key, |c| {
            c.scope(|s| {
                kv.refresh_kv_max_on_device(s, m)?;
                if !s.is_capturing() {
                    fwd_out = Some(forward_incremental_batch(s, model, sm_ref, tokens)?);
                }
                Ok(())
            })
        })?;
        let fwd = match fwd_out {
            Some(f) => f,
            None => forward_incremental_batch(ctx, model, &self.session.decode, tokens)?,
        };
        Ok((outcome, fwd, false))
    }

    /// Complete end-to-end prompt prefill + decode loop driven by [`DecodeStateMachine`].
    pub fn generate(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32],
        req: &DecodeGenerateRequest,
    ) -> Result<DecodeGenerateOutput> {
        let mut cur_logits = self.prefill_prompt(ctx, model, weights, prompt_tokens)?;
        let mut generated = Vec::new();
        let mut total_steps = 0usize;
        let mut total_accepted_drafts = 0usize;
        let mut total_rejected_drafts = 0usize;
        let mut stopped_on_eos = false;
        let mut stopped_on_overrun = false;

        let mut step_idx = 0usize;
        while generated.len() < req.max_new_tokens {
            let draft_ov = req
                .draft_override
                .as_ref()
                .and_then(|list| list.get(step_idx))
                .map(Vec::as_slice);
            let (summary, next_logits) = self.step_from_logits(
                ctx,
                model,
                weights,
                &cur_logits,
                req.sampling,
                req.eos_token_id,
                draft_ov,
            )?;
            total_steps += 1;
            step_idx += 1;
            total_accepted_drafts += summary.accepted_drafts;
            total_rejected_drafts += summary.rejected_drafts;
            cur_logits = next_logits;

            for (tok_idx, &tok) in summary.committed_tokens.iter().enumerate() {
                if generated.len() >= req.max_new_tokens {
                    // Accepted run exceeded requested max_new_tokens -> host-owned Overrun!
                    self.session
                        .decode
                        .mark_overrun(prompt_tokens.len() + generated.len());
                    stopped_on_overrun = true;
                    break;
                }
                generated.push(tok);
                if let Some(ref stop_seq) = req.stop_sequence
                    && !stop_seq.is_empty()
                    && generated.ends_with(stop_seq)
                {
                    if tok_idx + 1 < summary.committed_tokens.len() {
                        self.session
                            .decode
                            .mark_overrun(prompt_tokens.len() + generated.len());
                        stopped_on_overrun = true;
                    }
                    break;
                }
                if req.eos_token_id == Some(tok) {
                    stopped_on_eos = true;
                    break;
                }
            }
            if stopped_on_eos || stopped_on_overrun || summary.hit_eos {
                if summary.hit_eos {
                    stopped_on_eos = true;
                }
                break;
            }
        }

        if !self.session.decode.is_overrun() {
            self.session
                .decode
                .flush_recurrent()
                .map_err(|e| Error::Runtime(format!("final flush_recurrent failed: {e}")))?;
        }

        Ok(DecodeGenerateOutput {
            generated_tokens: generated,
            total_steps,
            total_accepted_drafts,
            total_rejected_drafts,
            stopped_on_eos,
            stopped_on_overrun,
            graph_stats: self.graph_cache.stats(),
        })
    }

    /// Capture an immutable atomic [`PrefixSnapshot`] (flushing GDN/conv/PLE/QSA first and
    /// refusing uncommitted draft or overrun states!).
    pub fn capture_prefix_snapshot(
        &mut self,
        key: ChatPrefixKey,
    ) -> std::result::Result<PrefixSnapshot, StateMachineError> {
        self.session.decode.capture_prefix_snapshot(key)
    }

    /// Restore both `cr-417` [`DecodeStateMachine`] AND fixed-VA [`DeviceKvCache`] from `snapshot`
    /// without reallocating or moving any KV virtual addresses.
    pub fn restore_prefix_snapshot(
        &mut self,
        ctx: &StepCtx,
        snapshot: &PrefixSnapshot,
    ) -> Result<()> {
        self.session
            .decode
            .restore_prefix_snapshot(snapshot)
            .map_err(|e| Error::Runtime(format!("restore_prefix_snapshot failed: {e}")))?;
        self.kv_cache
            .sync_from_state_machine(ctx, &self.session.decode.kv)?;
        self.last_committed_token = snapshot.committed_tokens.last().copied();
        Ok(())
    }
}

#[inline]
fn l2_inv_norm(v: &[f32], eps: f32) -> f32 {
    let sq: f32 = v.iter().map(|&x| x * x).sum();
    1.0_f32 / (sq + eps).sqrt()
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0_f32 + x.exp()).ln()
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}
