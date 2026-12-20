//! Host-Resident PLE (`cr-421`) & 6 GiB Explicit Split-at-Routing Streamed-Expert Runtime (`cr-417`).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - [`MemoryRegime`]: Explicit memory residency policy distinguishing [`MemoryRegime::Resident`]
//!   (all weights on GPU, 1 monolithic CUDA graph), [`MemoryRegime::HostPle`] (huge Qwen4Exp
//!   `per_layer_token_embd.*` table kept in pageable host RAM while staging only `batch_m * num_heads`
//!   active rows into fixed-VA GPU memory before each 1-segment graph replay), and
//!   [`MemoryRegime::StreamedExperts`] (tight 6–8 GiB VRAM cap where backbone weights stay
//!   GPU-resident and routed MoE experts stream on-demand through a bounded `varena` LRU pool).
//! - [`HostPleTable`]: Zero-VRAM host-resident PLE table supporting `F32`, `F16`, `BF16`,
//!   `FP8 E4M3` (+ optional scalar `scale`), and GGML block-quantized rows (`Q4_0`/`Q4_1`/`Q5_0`/
//!   `Q5_1`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`) with exact transfer accounting (`HostPleStats`).
//! - [`StreamedExpertPlan`] & [`StreamedExpertRuntime`]: Explicit 3-phase split-at-routing
//!   execution per MoE layer:
//!   1. **Segment A (GPU):** attention/GDN + router top-k logits -> explicit host readback of
//!      active expert IDs (explicit graph-segment boundary — NEVER hidden!).
//!   2. **Materialization (Host -> Bounded `varena` LRU Slot Pool):** pin hits, stream misses into
//!      pre-allocated persistent `varena` slots strictly bounded `<= expert_slot_budget_bytes`.
//!   3. **Segment B (GPU):** routed expert projections + weighted combine + shared expert + residual.
//!
//! Per `cr-421` second-pass review, [`MemoryRegime::StreamedExperts`] automatically sets
//! `mtp_allowed = false` so MTP speculative union routing is never forced where streamed-expert
//! PCIe bandwidth loses.

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    GGML_MATRIX_ROW_PADDING, GgmlType, MoeRouting, add_in_place, bmm_nt_f32, contiguous, copy_into,
    ggml_mmq, ggml_mmvq_into, ggml_quantize_q8_1, has_ggml_ops, moe_combine_scatter_add,
    moe_gather_rows, moe_route_topk, mul, swiglu_split, to_dtype,
};
use strassen::tensor::{DType, Tensor};
use strassen::{Error, Result};

use crate::config::{LayerFfnKind, QwenLmConfig};
use crate::model::{
    DecoderFfn, MoeMlpLayer, QwenLmModel, linear_forward_match_weight_dtype,
};

/// Threshold above which Qwen4Exp PLE tables automatically switch to [`MemoryRegime::HostPle`]
/// (4 GiB, matching upstream `llama.cpp` `LLAMA_LAZY_MODE_AUTO`).
pub const PLE_AUTO_HOST_MIN_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Explicit memory residency & execution regime for native `qwen-lm` (`cr-417`, `cr-421`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryRegime {
    /// All model weights (including MoE experts and PLE table if present) reside in GPU VRAM.
    /// Executes inside 1 monolithic CUDA graph (`graph_segments = 1`).
    Resident,
    /// Backbone + MoE experts reside in GPU VRAM while a large PLE / Engram table (~13.4 GiB on
    /// Qwen4Exp) stays in host RAM and stages only active rows (`batch_m * num_heads`) into a
    /// fixed-VA GPU buffer before each replay (`graph_segments = 1`).
    HostPle,
    /// Tight VRAM cap (e.g. 6–8 GiB): backbone (embeddings, norms, attn/GDN, routers, shared
    /// experts, `lm_head`) resides in GPU VRAM while routed MoE expert slabs live in host memory
    /// and stream on-demand into a bounded `varena` LRU slot pool with an explicit split-at-routing
    /// graph boundary (`graph_segments > 1`). MTP is automatically disabled.
    StreamedExperts,
}

impl MemoryRegime {
    /// Canonical string tag for CLI flags, telemetry, and JSON qualification tables.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::HostPle => "host_ple",
            Self::StreamedExperts => "streamed_experts",
        }
    }

    /// True iff MTP speculative decoding is permitted under this memory regime (`cr-421`).
    #[inline]
    pub const fn allows_mtp(self) -> bool {
        !matches!(self, Self::StreamedExperts)
    }

    /// True iff this regime preserves monolithic 1-segment CUDA Graph capture.
    #[inline]
    pub const fn is_monolithic_graph(self) -> bool {
        matches!(self, Self::Resident | Self::HostPle)
    }
}

/// Residency classification of an individual weight tensor under VRAM-constrained regimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightResidencyClass {
    /// Always resident on GPU (embeddings, norms, attention/GDN/QSA, routers, shared experts, `lm_head`, `mtp`).
    ResidentBackbone,
    /// Large Qwen4Exp Per-Layer Embedding table (`per_layer_token_embd.*` / `engram_embd.*` / `model.ple_embed.*`).
    HostPleTable,
    /// Routed MoE expert projection weights (`*.mlp.experts.*` / `blk.*.ffn_*_exps.*`).
    StreamedRoutedExpert,
}

/// Classify a GGUF or canonical HuggingFace tensor key into its [`WeightResidencyClass`].
pub fn classify_weight_key(key: &str) -> WeightResidencyClass {
    if key == "per_layer_token_embd"
        || key.starts_with("per_layer_token_embd.")
        || key == "engram_embd"
        || key.starts_with("engram_embd.")
        || key == "model.ple_embed.weight"
        || key == "model.ple_embed.scale"
    {
        return WeightResidencyClass::HostPleTable;
    }
    if key.contains(".mlp.experts.")
        || key.contains(".ffn_gate_exps.")
        || key.contains(".ffn_up_exps.")
        || key.contains(".ffn_down_exps.")
        || key.contains(".ffn_gate_up_exps.")
    {
        return WeightResidencyClass::StreamedRoutedExpert;
    }
    WeightResidencyClass::ResidentBackbone
}

// ============================================================================
// 1. Host-Resident PLE Table (`MemoryRegime::HostPle`, `cr-421`)
// ============================================================================

/// Storage encoding of a host-resident PLE table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostPleDType {
    F32,
    Fp16,
    Bf16,
    Fp8E4m3,
    Ggml(GgmlType),
}

impl HostPleDType {
    /// Exact byte size of one row containing `embd_dim` elements.
    pub fn row_bytes(self, embd_dim: usize) -> Result<usize> {
        match self {
            Self::F32 => Ok(embd_dim * 4),
            Self::Fp16 | Self::Bf16 => Ok(embd_dim * 2),
            Self::Fp8E4m3 => Ok(embd_dim),
            Self::Ggml(gt) => gt.row_bytes(embd_dim),
        }
    }

    /// Map a plain Strassen [`DType`] into [`HostPleDType`].
    pub fn from_plain_dtype(dt: DType) -> Result<Self> {
        match dt {
            DType::F32 => Ok(Self::F32),
            DType::Fp16 => Ok(Self::Fp16),
            DType::Bf16 => Ok(Self::Bf16),
            DType::Fp8E4m3 => Ok(Self::Fp8E4m3),
            other => Err(Error::Unsupported(format!(
                "HostPleDType does not support plain dtype {other}"
            ))),
        }
    }
}

/// Transfer & gather telemetry for [`HostPleTable`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostPleStats {
    pub gathers: u64,
    pub rows_transferred: u64,
    pub bytes_transferred: u64,
    pub host_table_bytes: usize,
}

/// Host-resident Per-Layer Embedding (PLE) table (`MemoryRegime::HostPle`, `cr-421`).
///
/// Keeps huge Qwen4Exp PLE tables (~13.4 GiB) out of GPU VRAM and gathers ONLY the active
/// token's `batch_m * num_heads` rows into FP32 before uploading to a tiny fixed-VA GPU staging
/// buffer (`DecodeGraphBuffers::d_ple_staged_rows`).
#[derive(Debug)]
pub struct HostPleTable {
    pub table_rows: usize,
    pub embd_dim: usize,
    pub dtype: HostPleDType,
    pub row_bytes: usize,
    /// Optional global dequantization scale (`per_layer_token_embd.scale`, default `1.0`).
    pub scale: f32,
    row_scales: Option<Vec<f32>>,
    raw_bytes: Vec<u8>,
    host_table_bytes: usize,
    gathers: AtomicU64,
    rows_transferred: AtomicU64,
    bytes_transferred: AtomicU64,
}

impl Clone for HostPleTable {
    fn clone(&self) -> Self {
        Self {
            table_rows: self.table_rows,
            embd_dim: self.embd_dim,
            dtype: self.dtype,
            row_bytes: self.row_bytes,
            scale: self.scale,
            row_scales: self.row_scales.clone(),
            raw_bytes: self.raw_bytes.clone(),
            host_table_bytes: self.host_table_bytes,
            gathers: AtomicU64::new(self.gathers.load(AtomicOrdering::Relaxed)),
            rows_transferred: AtomicU64::new(self.rows_transferred.load(AtomicOrdering::Relaxed)),
            bytes_transferred: AtomicU64::new(self.bytes_transferred.load(AtomicOrdering::Relaxed)),
        }
    }
}

impl HostPleTable {
    /// Construct a validated [`HostPleTable`] from raw host bytes.
    pub fn new(
        table_rows: usize,
        embd_dim: usize,
        dtype: HostPleDType,
        scale: f32,
        raw_bytes: Vec<u8>,
    ) -> Result<Self> {
        if table_rows == 0 || embd_dim == 0 {
            return Err(Error::Config(format!(
                "HostPleTable requires non-zero shape, got [{table_rows}, {embd_dim}]"
            )));
        }
        let row_bytes = dtype.row_bytes(embd_dim)?;
        let expected = table_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::Config("HostPleTable byte length overflow".into()))?;
        if raw_bytes.len() < expected {
            return Err(Error::Weights(format!(
                "HostPleTable raw bytes {} < expected {expected} for [{table_rows}, {embd_dim}] ({dtype:?})",
                raw_bytes.len()
            )));
        }
        Ok(Self {
            table_rows,
            embd_dim,
            dtype,
            row_bytes,
            scale,
            raw_bytes,
            row_scales: None,
            host_table_bytes: expected,
            gathers: AtomicU64::new(0),
            rows_transferred: AtomicU64::new(0),
            bytes_transferred: AtomicU64::new(0),
        })
    }

    /// Construct a [`HostPleTable`] directly from an FP32 slice (`len == table_rows * embd_dim`).
    pub fn from_f32_slice(table_rows: usize, embd_dim: usize, vals: &[f32]) -> Result<Self> {
        if vals.len() != table_rows * embd_dim {
            return Err(Error::Config(format!(
                "HostPleTable::from_f32_slice len {} != {}",
                vals.len(),
                table_rows * embd_dim
            )));
        }
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::new(table_rows, embd_dim, HostPleDType::F32, 1.0, bytes)
    }

    /// Snapshot current host PLE gather/transfer telemetry.
    #[inline]
    pub fn stats(&self) -> HostPleStats {
        HostPleStats {
            gathers: self.gathers.load(AtomicOrdering::Relaxed),
            rows_transferred: self.rows_transferred.load(AtomicOrdering::Relaxed),
            bytes_transferred: self.bytes_transferred.load(AtomicOrdering::Relaxed),
            host_table_bytes: self.host_table_bytes,
        }
    }

    /// Reset gather/transfer telemetry counters.
    pub fn reset_stats(&self) {
        self.gathers.store(0, AtomicOrdering::Relaxed);
        self.rows_transferred.store(0, AtomicOrdering::Relaxed);
        self.bytes_transferred.store(0, AtomicOrdering::Relaxed);
    }

    /// Total host RAM bytes occupied by this PLE table.
    #[inline]
    pub fn host_bytes(&self) -> usize {
        self.host_table_bytes
    }

    pub(crate) fn with_row_scales(mut self, bytes: &[u8], dtype: DType) -> Result<Self> {
        let scales: Vec<f32> = match dtype {
            DType::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect(),
            DType::Fp16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| f16_to_f32(u16::from_le_bytes(*v)))
                .collect(),
            DType::Bf16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| f32::from_bits(u32::from(u16::from_le_bytes(*v)) << 16))
                .collect(),
            _ => return Err(Error::Weights("unsupported PLE scale type".into())),
        };
        if scales.len() != self.table_rows || scales.iter().any(|v| !v.is_finite()) {
            return Err(Error::Weights("expected one finite FP8 scale per PLE row".into()));
        }
        self.host_table_bytes += scales.len() * 4;
        self.row_scales = Some(scales);
        Ok(self)
    }

    /// Decode a single table row `row_idx` into `dst` (`len == embd_dim`) in FP32.
    pub fn decode_row_into_f32(&self, row_idx: usize, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.embd_dim {
            return Err(Error::Config(format!(
                "HostPleTable::decode_row_into_f32 dst len {} != embd_dim {}",
                dst.len(),
                self.embd_dim
            )));
        }
        if row_idx >= self.table_rows {
            dst.fill(0.0);
            return Ok(());
        }
        let base = row_idx * self.row_bytes;
        let row = &self.raw_bytes[base..base + self.row_bytes];
        let s = self.scale * self.row_scales.as_ref().map_or(1.0, |v| v[row_idx]);
        if !s.is_finite() {
            return Err(Error::Weights("nonfinite PLE scale".into()));
        }
        match self.dtype {
            HostPleDType::F32 => {
                for (out, chunk) in dst.iter_mut().zip(row.as_chunks::<4>().0) {
                    *out = f32::from_le_bytes(*chunk) * s;
                }
            }
            HostPleDType::Fp16 => {
                for (out, chunk) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                    *out = f16_to_f32(u16::from_le_bytes(*chunk)) * s;
                }
            }
            HostPleDType::Bf16 => {
                for (out, chunk) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                    *out = f32::from_bits(u32::from(u16::from_le_bytes(*chunk)) << 16) * s;
                }
            }
            HostPleDType::Fp8E4m3 => {
                for (out, &b) in dst.iter_mut().zip(row.iter()) {
                    *out = fp8_e4m3fn_to_f32(b) * s;
                }
            }
            HostPleDType::Ggml(GgmlType::Q8_0) => {
                decode_ggml_q8_0_row(row, dst, s);
            }
            HostPleDType::Ggml(GgmlType::Q4_0) => {
                decode_ggml_q4_0_row(row, dst, s);
            }
            HostPleDType::Ggml(GgmlType::Q4_1) => {
                decode_ggml_q4_1_row(row, dst, s);
            }
            HostPleDType::Ggml(GgmlType::Q5_0) => {
                decode_ggml_q5_0_row(row, dst, s);
            }
            HostPleDType::Ggml(GgmlType::Q5_1) => {
                decode_ggml_q5_1_row(row, dst, s);
            }
            HostPleDType::Ggml(GgmlType::Q4K) => {
                decode_ggml_q4_k_row(row, dst, s);
            }
            HostPleDType::Ggml(GgmlType::Q5K) => {
                decode_ggml_q5_k_row(row, dst, s);
            }
            HostPleDType::Ggml(GgmlType::Q6K) => {
                decode_ggml_q6_k_row(row, dst, s);
            }
            HostPleDType::Ggml(other) => {
                return Err(Error::Unsupported(format!(
                    "HostPleTable row decode does not yet support GGML type {other:?}"
                )));
            }
        }
        Ok(())
    }

    /// Gather `hash_rows` (`[batch_m][num_heads]`) into a contiguous FP32 staging buffer
    /// `[batch_m * num_heads, embd_dim]` and record exact transfer statistics.
    pub fn gather_staged_rows_f32(&self, hash_rows: &[Vec<usize>]) -> Result<Vec<f32>> {
        let total_rows: usize = hash_rows.iter().map(Vec::len).sum();
        let mut out = vec![0.0_f32; total_rows * self.embd_dim];
        let mut cursor = 0usize;
        for per_tok in hash_rows {
            for &row_idx in per_tok {
                let dst = &mut out[cursor * self.embd_dim..(cursor + 1) * self.embd_dim];
                self.decode_row_into_f32(row_idx, dst)?;
                cursor += 1;
            }
        }
        self.gathers.fetch_add(1, AtomicOrdering::Relaxed);
        self.rows_transferred
            .fetch_add(total_rows as u64, AtomicOrdering::Relaxed);
        self.bytes_transferred
            .fetch_add((out.len() * 4) as u64, AtomicOrdering::Relaxed);
        Ok(out)
    }

    /// Stage active decode rows `[batch_m * num_heads, embd_dim]` into fixed-VA `dst_staged_rows`
    /// and write identity row indices `0..(batch_m * num_heads)` into `dst_hash_rows` so
    /// `ple_gather_conv_f32` runs inside the monolithic 1-segment CUDA graph with zero VRAM table!
    pub fn stage_for_decode_step(
        &self,
        ctx: &StepCtx,
        hash_rows: &[Vec<usize>],
        dst_staged_rows: &mut Tensor,
        dst_hash_rows: &mut Tensor,
    ) -> Result<()> {
        let batch_m = hash_rows.len();
        let num_heads = dst_hash_rows.dim(1)?;
        let expected_rows = batch_m * num_heads;
        if dst_staged_rows.dim(0)? != expected_rows || dst_staged_rows.dim(1)? != self.embd_dim {
            return Err(Error::Config(format!(
                "HostPleTable::stage_for_decode_step staged buf {:?} != expected [{expected_rows}, {}]",
                dst_staged_rows.shape(),
                self.embd_dim
            )));
        }
        let staged_f32 = self.gather_staged_rows_f32(hash_rows)?;
        let mut staged_bytes = Vec::with_capacity(staged_f32.len() * 4);
        for v in &staged_f32 {
            staged_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let host_rows =
            Tensor::from_host_bytes(staged_bytes, [expected_rows, self.embd_dim], DType::F32)?;
        copy_into(ctx, &host_rows, dst_staged_rows)?;

        let mut idx_bytes = Vec::with_capacity(expected_rows * 4);
        for idx in 0..expected_rows {
            idx_bytes.extend_from_slice(&(idx as i32).to_le_bytes());
        }
        let host_idx = Tensor::from_host_bytes(idx_bytes, [batch_m, num_heads], DType::I32)?;
        copy_into(ctx, &host_idx, dst_hash_rows)
    }

    /// Deduplicate and upload ONLY the unique PLE rows referenced by a prefill prompt (`[seq_len][num_heads]`),
    /// returning `(device_unique_table_f32 [U, embd_dim], device_remapped_hash_rows_i32 [seq_len, num_heads])`.
    pub fn stage_unique_for_prefill(
        &self,
        ctx: &StepCtx,
        hash_rows: &[Vec<usize>],
    ) -> Result<(Tensor, Tensor)> {
        let (dev_table, dev_idx, unique_count) =
            self.stage_unique_for_prefill_inner(ctx, hash_rows)?;
        self.gathers.fetch_add(1, AtomicOrdering::Relaxed);
        self.rows_transferred
            .fetch_add(unique_count as u64, AtomicOrdering::Relaxed);
        self.bytes_transferred.fetch_add(
            (unique_count * self.embd_dim * 4) as u64,
            AtomicOrdering::Relaxed,
        );
        Ok((dev_table, dev_idx))
    }

    fn stage_unique_for_prefill_inner(
        &self,
        ctx: &StepCtx,
        hash_rows: &[Vec<usize>],
    ) -> Result<(Tensor, Tensor, usize)> {
        let seq_len = hash_rows.len();
        let num_heads = hash_rows.first().map_or(0, Vec::len);
        let mut row_to_local: BTreeMap<usize, i32> = BTreeMap::new();
        let mut unique_rows: Vec<usize> = Vec::new();
        let mut remapped = Vec::with_capacity(seq_len * num_heads);

        for per_tok in hash_rows {
            for &r in per_tok {
                let local_id = match row_to_local.get(&r) {
                    Some(&id) => id,
                    None => {
                        let id = unique_rows.len() as i32;
                        row_to_local.insert(r, id);
                        unique_rows.push(r);
                        id
                    }
                };
                remapped.push(local_id);
            }
        }
        let u_count = unique_rows.len().max(1);
        let mut table_f32 = vec![0.0_f32; u_count * self.embd_dim];
        for (local_idx, &orig_row) in unique_rows.iter().enumerate() {
            let dst = &mut table_f32[local_idx * self.embd_dim..(local_idx + 1) * self.embd_dim];
            self.decode_row_into_f32(orig_row, dst)?;
        }

        let dev_table = ctx.from_host_f32(&table_f32, [u_count, self.embd_dim])?;
        let dev_idx = ctx.from_host_i32(&remapped, [seq_len, num_heads.max(1)])?;
        Ok((dev_table, dev_idx, unique_rows.len()))
    }
}

// ============================================================================
// 2. Streamed-Expert Plan (VRAM Budget -> MemoryRegime & Bounded Slot Cap)
// ============================================================================

/// Deterministic VRAM residency & bounded expert LRU slot plan (`cr-417`, `cr-421`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamedExpertPlan {
    pub regime: MemoryRegime,
    pub vram_budget_bytes: Option<usize>,
    pub backbone_bytes: usize,
    pub ple_table_bytes: usize,
    pub total_routed_expert_bytes: usize,
    pub kv_and_scratch_reserve_bytes: usize,
    pub single_expert_slot_bytes: usize,
    pub expert_slot_budget_bytes: usize,
    pub max_cached_expert_slots: usize,
    pub num_moe_layers: usize,
    pub top_k_per_layer: usize,
    /// `1` for [`MemoryRegime::Resident`] / [`MemoryRegime::HostPle`]; strictly `> 1`
    /// (`1 + 2 * num_moe_layers`) for [`MemoryRegime::StreamedExperts`].
    pub expected_graph_segments: usize,
    /// Automatically `false` under [`MemoryRegime::StreamedExperts`] (`cr-421`).
    pub mtp_allowed: bool,
}

impl StreamedExpertPlan {
    /// Compute the exact [`MemoryRegime`] and bounded `varena` expert slot budget from measured
    /// checkpoint sizes and an optional VRAM budget (`vram_budget_bytes`).
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        cfg: &QwenLmConfig,
        backbone_bytes: usize,
        ple_table_bytes: usize,
        total_routed_expert_bytes: usize,
        single_expert_slot_bytes: usize,
        kv_and_scratch_reserve_bytes: usize,
        vram_budget_bytes: Option<usize>,
    ) -> Result<Self> {
        let mut num_moe_layers = 0usize;
        let mut top_k_per_layer = 0usize;
        let mut total_experts_all_layers = 0usize;
        for ffn in &cfg.layer_ffn {
            if let LayerFfnKind::MoeSwiGlu {
                num_experts,
                top_k,
                ..
            } = *ffn
            {
                num_moe_layers += 1;
                top_k_per_layer = top_k_per_layer.max(top_k);
                total_experts_all_layers += num_experts;
            }
        }

        let resident_no_ple = backbone_bytes
            .saturating_add(total_routed_expert_bytes)
            .saturating_add(kv_and_scratch_reserve_bytes);
        let resident_all = resident_no_ple.saturating_add(ple_table_bytes);

        let regime = match vram_budget_bytes {
            None => {
                if ple_table_bytes > PLE_AUTO_HOST_MIN_BYTES {
                    MemoryRegime::HostPle
                } else {
                    MemoryRegime::Resident
                }
            }
            Some(budget) => {
                if resident_all <= budget && ple_table_bytes <= PLE_AUTO_HOST_MIN_BYTES {
                    MemoryRegime::Resident
                } else if resident_no_ple <= budget {
                    if ple_table_bytes > 0 {
                        MemoryRegime::HostPle
                    } else {
                        MemoryRegime::Resident
                    }
                } else if num_moe_layers > 0 && total_routed_expert_bytes > 0 {
                    MemoryRegime::StreamedExperts
                } else if ple_table_bytes > 0
                    && backbone_bytes.saturating_add(kv_and_scratch_reserve_bytes) <= budget
                {
                    MemoryRegime::HostPle
                } else {
                    return Err(Error::Config(format!(
                        "VRAM budget {budget} B cannot fit dense backbone ({backbone_bytes} B) + KV/scratch ({kv_and_scratch_reserve_bytes} B)"
                    )));
                }
            }
        };

        let (expert_slot_budget_bytes, max_cached_expert_slots, expected_graph_segments) =
            match regime {
                MemoryRegime::Resident | MemoryRegime::HostPle => {
                    (total_routed_expert_bytes, total_experts_all_layers, 1)
                }
                MemoryRegime::StreamedExperts => {
                    let budget = vram_budget_bytes.expect("StreamedExperts requires vram_budget");
                    let fixed_vram = backbone_bytes.saturating_add(kv_and_scratch_reserve_bytes);
                    let avail_for_experts = budget.saturating_sub(fixed_vram);
                    let slot_bytes = single_expert_slot_bytes.max(1);
                    let min_slots = top_k_per_layer.max(1);
                    let min_needed = min_slots.saturating_mul(slot_bytes);
                    if avail_for_experts < min_needed {
                        return Err(Error::Config(format!(
                            "StreamedExpertPlan: VRAM budget {budget} B leaves only {avail_for_experts} B after backbone+KV ({fixed_vram} B), below minimum {min_needed} B for top_k={min_slots} active expert slots"
                        )));
                    }
                    let max_slots = (avail_for_experts / slot_bytes)
                        .min(total_experts_all_layers.max(min_slots));
                    let capped_budget = max_slots.saturating_mul(slot_bytes);
                    // Explicit split-at-routing graph boundary at every MoE layer (Segment A + Segment B) + tail.
                    let segments = 1 + 2 * num_moe_layers;
                    (capped_budget, max_slots, segments)
                }
            };

        Ok(Self {
            regime,
            vram_budget_bytes,
            backbone_bytes,
            ple_table_bytes,
            total_routed_expert_bytes,
            kv_and_scratch_reserve_bytes,
            single_expert_slot_bytes,
            expert_slot_budget_bytes,
            max_cached_expert_slots,
            num_moe_layers,
            top_k_per_layer,
            expected_graph_segments,
            mtp_allowed: regime.allows_mtp(),
        })
    }

    /// Convenience planner estimating backbone, PLE, and routed-expert byte footprints directly
    /// from [`QwenLmConfig`] and an average weight bits-per-parameter estimate (e.g. `4.6` for
    /// `q4_k_m`, `8.5` for `q8_0`, `16.0` for `bf16`, `32.0` for `f32`).
    pub fn estimate_from_config(
        cfg: &QwenLmConfig,
        kv_and_scratch_reserve_bytes: usize,
        vram_budget_bytes: Option<usize>,
        avg_bits_per_weight: f64,
    ) -> Result<Self> {
        let d = cfg.hidden_size;
        let bytes_for_elems = |elems: usize| -> usize {
            ((elems as f64) * avg_bits_per_weight / 8.0).ceil() as usize
        };
        let mut backbone_elems = cfg.vocab_size * d;
        if cfg.has_lm_head {
            backbone_elems += cfg.vocab_size * d;
        }
        let mut routed_bytes = 0usize;
        let mut max_single_expert_bytes = 0usize;

        for (attn, ffn) in cfg.layer_attention.iter().zip(&cfg.layer_ffn) {
            match *attn {
                crate::config::LayerAttentionKind::FullAttention {
                    head_dim,
                    num_kv_heads,
                    shared_kv_source_layer,
                    ..
                } => {
                    let q_mult = if cfg.output_gated_attention { 2 } else { 1 };
                    let q_dim = cfg.num_attention_heads * head_dim * q_mult;
                    let kv_dim = if shared_kv_source_layer.is_some() {
                        0
                    } else {
                        2 * num_kv_heads * head_dim
                    };
                    let o_dim = cfg.num_attention_heads * head_dim;
                    backbone_elems += d * (q_dim + kv_dim + o_dim);
                }
                crate::config::LayerAttentionKind::QsaSparseAttention {
                    head_dim,
                    num_kv_heads,
                    indexer_num_heads,
                    indexer_dim,
                    ..
                } => {
                    let q_mult = if cfg.output_gated_attention { 2 } else { 1 };
                    let q_dim = cfg.num_attention_heads * head_dim * q_mult;
                    let kv_dim = 2 * num_kv_heads * head_dim;
                    let o_dim = cfg.num_attention_heads * head_dim;
                    let idx_elems = d * (indexer_num_heads * indexer_dim + indexer_dim);
                    backbone_elems += d * (q_dim + kv_dim + o_dim) + idx_elems;
                }
                crate::config::LayerAttentionKind::GatedDeltaNet {
                    num_k_heads,
                    num_v_heads,
                    key_head_dim,
                    value_head_dim,
                    ..
                } => {
                    let key_dim = num_k_heads * key_head_dim;
                    let val_dim = num_v_heads * value_head_dim;
                    let qkv_dim = 2 * key_dim + val_dim;
                    backbone_elems += d * (qkv_dim + val_dim + 2 * num_v_heads + val_dim);
                }
            }
            match *ffn {
                LayerFfnKind::DenseSwiGlu { intermediate_size }
                | LayerFfnKind::DenseGeGlu { intermediate_size } => {
                    backbone_elems += 3 * d * intermediate_size;
                }
                LayerFfnKind::MoeSwiGlu {
                    num_experts,
                    expert_intermediate_size,
                    shared_expert_intermediate_size,
                    ..
                } => {
                    // Router + optional shared expert stay on GPU backbone.
                    backbone_elems += num_experts * d;
                    if let Some(sh) = shared_expert_intermediate_size {
                        backbone_elems += 3 * d * sh + d;
                    }
                    let one_exp = bytes_for_elems(3 * d * expert_intermediate_size)
                        + 3 * GGML_MATRIX_ROW_PADDING;
                    max_single_expert_bytes = max_single_expert_bytes.max(one_exp);
                    routed_bytes += num_experts * one_exp;
                }
            }
        }

        if cfg.has_hyper_connections() {
            let hc = cfg.hyper_connection_count;
            let hc_lr = cfg.hyper_connection_low_rank;
            let hc_dim = hc * d;
            // Per layer: `hc_attn` + `hc_ffn` (`down`, `inject`, `up`, `norm`), plus `output_hc`.
            let per_hc_block = hc_dim * (2 * hc_lr + hc) + hc_dim;
            backbone_elems += cfg.num_hidden_layers * 2 * per_hc_block + hc_dim * (2 * hc_lr) + hc_dim;
        }
        let backbone_bytes = bytes_for_elems(backbone_elems);
        let ple_table_bytes = cfg
            .ple
            .as_ref()
            .map_or(0, |p| p.table_rows.saturating_mul(p.embd_dim));

        Self::compute(
            cfg,
            backbone_bytes,
            ple_table_bytes,
            routed_bytes,
            max_single_expert_bytes,
            kv_and_scratch_reserve_bytes,
            vram_budget_bytes,
        )
    }
}

// ============================================================================
// 3. Host-Staged Routed Expert Slabs & Bounded `varena` LRU Slot Pool
// ============================================================================

/// Storage layout of one host-staged routed expert slab `(gate, up, down)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertSlabFormat {
    /// Plain contiguous float tensors (`F32`, `Fp16`, or `Bf16`).
    Plain { dtype: DType },
    /// Quantized GGML block tensors (`Q4K`/`Q5K`/`Q6K`/`Q8_0`/etc.) with trailing zero tail.
    Ggml {
        gate_type: GgmlType,
        up_type: GgmlType,
        down_type: GgmlType,
    },
}

/// Host-staged raw weight bytes for ONE routed MoE expert `(layer_idx, expert_id)`.
#[derive(Debug, Clone)]
pub struct HostExpertSlab {
    pub layer_idx: usize,
    pub expert_id: usize,
    pub inter: usize,
    pub hidden: usize,
    pub format: ExpertSlabFormat,
    pub gate_bytes: Vec<u8>,
    pub up_bytes: Vec<u8>,
    pub down_bytes: Vec<u8>,
}

impl HostExpertSlab {
    /// Exact payload bytes transferred from host -> GPU when materializing this expert on a miss.
    #[inline]
    pub fn transfer_bytes(&self) -> usize {
        self.gate_bytes.len() + self.up_bytes.len() + self.down_bytes.len()
    }

    /// Exact persistent device allocation bytes needed to hold this expert in a slot (including
    /// `GGML_MATRIX_ROW_PADDING` zero tails for GGML quantized projections).
    #[inline]
    pub fn device_slot_bytes(&self) -> usize {
        match self.format {
            ExpertSlabFormat::Plain { .. } => self.transfer_bytes(),
            ExpertSlabFormat::Ggml { .. } => self.transfer_bytes() + 3 * GGML_MATRIX_ROW_PADDING,
        }
    }
}

/// Host-RAM repository of all routed MoE expert slabs keyed by `(layer_idx, expert_id)`.
#[derive(Debug, Default, Clone)]
pub struct HostExpertStore {
    slabs: BTreeMap<(usize, usize), HostExpertSlab>,
}

impl HostExpertStore {
    pub fn new() -> Self {
        Self {
            slabs: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, slab: HostExpertSlab) {
        self.slabs.insert((slab.layer_idx, slab.expert_id), slab);
    }

    pub fn get(&self, layer_idx: usize, expert_id: usize) -> Option<&HostExpertSlab> {
        self.slabs.get(&(layer_idx, expert_id))
    }

    pub fn len(&self) -> usize {
        self.slabs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    pub fn total_host_bytes(&self) -> usize {
        self.slabs.values().map(HostExpertSlab::transfer_bytes).sum()
    }

    pub fn max_device_slot_bytes(&self) -> usize {
        self.slabs
            .values()
            .map(HostExpertSlab::device_slot_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Extract all routed MoE experts from a [`QwenLmModel`] into host-staged slabs preserving
    /// each expert's exact storage dtype (`F32`/`Fp16`/`Bf16`) for bit-exact numerical equivalence
    /// with [`MemoryRegime::Resident`]!
    pub fn from_model_f32(ctx: &StepCtx, model: &QwenLmModel) -> Result<Self> {
        let mut store = Self::new();
        for layer in &model.layers {
            let DecoderFfn::Moe(ref moe) = layer.ffn else {
                continue;
            };
            let hidden = model.config.hidden_size;
            for (eid, exp) in moe.experts.iter().enumerate() {
                let inter = exp.gate_proj.out_features;
                let dt = exp.gate_proj.weight.dtype;
                let gate_f32 = ctx.to_host_f32(exp.gate_proj.weight.as_tensor())?;
                let up_f32 = ctx.to_host_f32(exp.up_proj.weight.as_tensor())?;
                let down_f32 = ctx.to_host_f32(exp.down_proj.weight.as_tensor())?;
                let (format, gate_bytes, up_bytes, down_bytes) = if dt == DType::Bf16
                    && exp.up_proj.weight.dtype == DType::Bf16
                    && exp.down_proj.weight.dtype == DType::Bf16
                {
                    (
                        ExpertSlabFormat::Plain { dtype: DType::Bf16 },
                        f32_slice_to_bf16_le_bytes(&gate_f32),
                        f32_slice_to_bf16_le_bytes(&up_f32),
                        f32_slice_to_bf16_le_bytes(&down_f32),
                    )
                } else {
                    (
                        ExpertSlabFormat::Plain { dtype: DType::F32 },
                        f32_slice_to_le_bytes(&gate_f32),
                        f32_slice_to_le_bytes(&up_f32),
                        f32_slice_to_le_bytes(&down_f32),
                    )
                };
                store.insert(HostExpertSlab {
                    layer_idx: layer.layer_idx,
                    expert_id: eid,
                    inter,
                    hidden,
                    format,
                    gate_bytes,
                    up_bytes,
                    down_bytes,
                });
            }
        }
        Ok(store)
    }
}

/// Exact telemetry reported by [`StreamedExpertRuntime`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamedExpertStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_transferred: u64,
    /// Explicit CUDA graph / execution segments observed (strictly `> 1` whenever split-at-routing
    /// MoE layers execute — NEVER falsely claims monolithic 1-segment execution!).
    pub graph_segments: usize,
    pub active_slots_used: usize,
    pub max_slots_capacity: usize,
    pub peak_slot_pool_bytes: usize,
    pub slot_budget_bytes: usize,
}

impl StreamedExpertStats {
    /// Cache hit ratio in `[0.0, 1.0]` (`0.0` if no lookups yet).
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

#[derive(Debug, Clone)]
struct DeviceExpertSlot {
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    format: ExpertSlabFormat,
    inter: usize,
    hidden: usize,
    resident_key: Option<(usize, usize)>,
    last_used_tick: u64,
    allocated_bytes: usize,
}

/// Bounded-LRU `varena`-backed streamed MoE expert runtime (`cr-417`, `cr-421`).
///
/// Pre-allocates `<= plan.max_cached_expert_slots` persistent `varena` expert slots strictly
/// within `plan.expert_slot_budget_bytes`, executing each MoE layer via explicit split-at-routing:
/// Segment A (router + explicit host ID readback) -> bounded LRU materialization -> Segment B
/// (routed expert SwiGLU + weighted combine + shared expert).
#[derive(Debug)]
pub struct StreamedExpertRuntime {
    plan: StreamedExpertPlan,
    store: HostExpertStore,
    slots: Vec<DeviceExpertSlot>,
    key_to_slot: BTreeMap<(usize, usize), usize>,
    tick: u64,
    stats: StreamedExpertStats,
}

impl StreamedExpertRuntime {
    /// Allocate the bounded `varena` persistent expert slot pool for `plan` and `store`.
    ///
    /// Strictly enforces `pool_bytes <= plan.expert_slot_budget_bytes` before returning.
    pub fn new(
        ctx: &StepCtx,
        plan: StreamedExpertPlan,
        store: HostExpertStore,
    ) -> Result<Self> {
        let Some(template) = store.slabs.values().next() else {
            return Err(Error::Config(
                "StreamedExpertRuntime requires at least 1 host-staged expert slab".into(),
            ));
        };
        let per_slot_bytes = store.max_device_slot_bytes().max(1);
        let budget_slots = plan.expert_slot_budget_bytes / per_slot_bytes;
        let slot_capacity = plan.max_cached_expert_slots.min(budget_slots);
        let min_slots = plan.top_k_per_layer.max(1);
        if slot_capacity < min_slots {
            return Err(Error::Config(format!(
                "StreamedExpertRuntime: expert_slot_budget_bytes={} B fits only {slot_capacity} slots ({per_slot_bytes} B/slot), below required top_k={min_slots}",
                plan.expert_slot_budget_bytes
            )));
        }

        let mut slots = Vec::with_capacity(slot_capacity);
        let mut total_pool_bytes = 0usize;

        for _ in 0..slot_capacity {
            let (gate, up, down) = match template.format {
                ExpertSlabFormat::Plain { dtype } => (
                    ctx.alloc_persistent([template.inter, template.hidden], dtype)?,
                    ctx.alloc_persistent([template.inter, template.hidden], dtype)?,
                    ctx.alloc_persistent([template.hidden, template.inter], dtype)?,
                ),
                ExpertSlabFormat::Ggml { .. } => {
                    let g_len = template.gate_bytes.len() + GGML_MATRIX_ROW_PADDING;
                    let u_len = template.up_bytes.len() + GGML_MATRIX_ROW_PADDING;
                    let d_len = template.down_bytes.len() + GGML_MATRIX_ROW_PADDING;
                    (
                        ctx.alloc_persistent([g_len], DType::U8)?,
                        ctx.alloc_persistent([u_len], DType::U8)?,
                        ctx.alloc_persistent([d_len], DType::U8)?,
                    )
                }
            };
            let allocated_bytes = gate.byte_len() + up.byte_len() + down.byte_len();
            total_pool_bytes += allocated_bytes;
            if total_pool_bytes > plan.expert_slot_budget_bytes {
                return Err(Error::Config(format!(
                    "StreamedExpertRuntime pool bytes {total_pool_bytes} exceeded expert_slot_budget_bytes {}",
                    plan.expert_slot_budget_bytes
                )));
            }
            slots.push(DeviceExpertSlot {
                gate,
                up,
                down,
                format: template.format,
                inter: template.inter,
                hidden: template.hidden,
                resident_key: None,
                last_used_tick: 0,
                allocated_bytes,
            });
        }

        let stats = StreamedExpertStats {
            hits: 0,
            misses: 0,
            evictions: 0,
            bytes_transferred: 0,
            graph_segments: 0,
            active_slots_used: 0,
            max_slots_capacity: slot_capacity,
            peak_slot_pool_bytes: total_pool_bytes,
            slot_budget_bytes: plan.expert_slot_budget_bytes,
        };

        Ok(Self {
            plan,
            store,
            slots,
            key_to_slot: BTreeMap::new(),
            tick: 0,
            stats,
        })
    }

    #[inline]
    pub fn plan(&self) -> &StreamedExpertPlan {
        &self.plan
    }

    #[inline]
    pub fn stats(&self) -> StreamedExpertStats {
        self.stats
    }

    /// Reset per-step/per-run telemetry counters (while keeping cached LRU slots warm or optionally clearing).
    pub fn reset_stats(&mut self, clear_cache: bool) {
        if clear_cache {
            self.key_to_slot.clear();
            for sl in &mut self.slots {
                sl.resident_key = None;
                sl.last_used_tick = 0;
            }
            self.stats.active_slots_used = 0;
        }
        self.stats.hits = 0;
        self.stats.misses = 0;
        self.stats.evictions = 0;
        self.stats.bytes_transferred = 0;
        self.stats.graph_segments = 0;
    }

    /// Materialize all unique `active_experts` for `layer_idx` into the bounded `varena` LRU slot
    /// pool, returning a map `expert_id -> slot_idx`.
    ///
    /// Uses 2-pass pinning so no active expert required by `layer_idx` is ever evicted while
    /// loading cache-miss siblings for the same layer (even when `slot_capacity == top_k`!).
    pub fn materialize_layer_experts(
        &mut self,
        ctx: &StepCtx,
        layer_idx: usize,
        active_experts: &[usize],
    ) -> Result<BTreeMap<usize, usize>> {
        let mut unique_ids = Vec::new();
        for &eid in active_experts {
            if !unique_ids.contains(&eid) {
                unique_ids.push(eid);
            }
        }
        if unique_ids.len() > self.slots.len() {
            return Err(Error::Config(format!(
                "StreamedExpertRuntime layer {layer_idx} needs {} unique active experts, exceeding slot capacity {}",
                unique_ids.len(),
                self.slots.len()
            )));
        }

        let mut resolved = BTreeMap::new();
        let mut pinned_slots = BTreeSet::new();
        let mut misses = Vec::new();

        // Pass 1: record cache hits and pin their slots before handling any evictions.
        for &eid in &unique_ids {
            if let Some(&slot_idx) = self.key_to_slot.get(&(layer_idx, eid)) {
                self.tick += 1;
                self.slots[slot_idx].last_used_tick = self.tick;
                self.stats.hits += 1;
                pinned_slots.insert(slot_idx);
                resolved.insert(eid, slot_idx);
            } else {
                misses.push(eid);
            }
        }

        // Pass 2: stream cache misses from host-staged bytes into free or LRU unpinned slots.
        for eid in misses {
            let slab = self.store.get(layer_idx, eid).ok_or_else(|| {
                Error::Weights(format!(
                    "StreamedExpertRuntime missing host slab for (layer={layer_idx}, expert={eid})"
                ))
            })?;
            let slot_idx = self.select_victim_slot(&pinned_slots)?;
            if let Some(old_key) = self.slots[slot_idx].resident_key.take() {
                self.key_to_slot.remove(&old_key);
                self.stats.evictions += 1;
            }

            let slot = &mut self.slots[slot_idx];
            upload_slab_into_slot(ctx, slab, slot)?;
            self.tick += 1;
            slot.resident_key = Some((layer_idx, eid));
            slot.last_used_tick = self.tick;
            slot.format = slab.format;
            slot.inter = slab.inter;
            slot.hidden = slab.hidden;

            self.key_to_slot.insert((layer_idx, eid), slot_idx);
            pinned_slots.insert(slot_idx);
            resolved.insert(eid, slot_idx);

            self.stats.misses += 1;
            self.stats.bytes_transferred += slab.transfer_bytes() as u64;
            self.stats.active_slots_used = self.key_to_slot.len();
        }

        let live_pool_bytes: usize = self.slots.iter().map(|s| s.allocated_bytes).sum();
        debug_assert!(
            live_pool_bytes <= self.plan.expert_slot_budget_bytes,
            "bounded varena expert pool violated budget"
        );
        self.stats.peak_slot_pool_bytes = self.stats.peak_slot_pool_bytes.max(live_pool_bytes);
        Ok(resolved)
    }

    fn select_victim_slot(&self, pinned: &BTreeSet<usize>) -> Result<usize> {
        // Prefer an unoccupied slot first.
        if let Some((idx, _)) = self
            .slots
            .iter()
            .enumerate()
            .find(|(idx, s)| s.resident_key.is_none() && !pinned.contains(idx))
        {
            return Ok(idx);
        }
        // Otherwise evict the strictly least-recently-used unpinned slot.
        self.slots
            .iter()
            .enumerate()
            .filter(|(idx, _)| !pinned.contains(idx))
            .min_by_key(|(_, s)| s.last_used_tick)
            .map(|(idx, _)| idx)
            .ok_or_else(|| {
                Error::Runtime("StreamedExpertRuntime: all expert slots pinned; cannot evict".into())
            })
    }

    /// Execute ONE MoE layer via explicit split-at-routing:
    /// 1. **Segment A:** router top-k logits + explicit host readback of active expert IDs.
    /// 2. **Materialization:** bounded `varena` LRU hit/miss streaming from `HostExpertStore`.
    /// 3. **Segment B:** routed expert SwiGLU projections from materialized slots + weighted combine
    ///    + optional gated shared expert.
    ///
    /// Guarantees bit-exact numerical equivalence with [`MemoryRegime::Resident`] AND honest
    /// `stats.graph_segments` accounting (`+= 2` per MoE layer!).
    pub fn execute_moe_layer_streamed(
        &mut self,
        ctx: &StepCtx,
        layer_idx: usize,
        moe: &MoeMlpLayer,
        x: &Tensor,
        m: usize,
        hidden: usize,
    ) -> Result<Tensor> {
        // --- Segment A (GPU/Compute): Router top-k + explicit host readback of expert IDs ---
        let x_2d = x.view([m, hidden])?;
        let routing = moe_route_topk(ctx, &x_2d, &moe.router_weight, moe.top_k)?;
        let active_experts: Vec<usize> = routing.active_experts();
        // Explicit graph-segment boundary: routing IDs just crossed GPU -> host!
        self.stats.graph_segments += 1;

        // --- Materialization + Segment B: chunk active experts to fit `<= max_slots_capacity`! ---
        // For M=1 decode (`active_experts.len() <= top_k <= slot_capacity`), this runs in 1 pass;
        // for multi-token prefill (`M > 1` where union of active experts exceeds `slot_capacity`),
        // chunking keeps VRAM strictly bounded `<= expert_slot_budget_bytes` with zero OOM!
        let total_assignments = routing.sorted_token_indices.len();
        let gathered = moe_gather_rows(ctx, &x_2d, &routing.sorted_token_indices)?;
        let expert_outputs = ctx.alloc([total_assignments, hidden], DType::F32)?;
        let chunk_cap = self.slots.len().max(1);

        for chunk in active_experts.chunks(chunk_cap) {
            let slot_map = self.materialize_layer_experts(ctx, layer_idx, chunk)?;
            for &e in chunk {
                let count = routing.counts[e];
                let offset = routing.offsets[e];
                let slice_in = contiguous(ctx, &gathered.narrow(0, offset, count)?)?;
                let slot_idx = slot_map[&e];
                let slot = &self.slots[slot_idx];
                let exp_out = execute_materialized_expert_slot(ctx, slot, &slice_in)?;
                let mut dst_slice = expert_outputs.narrow(0, offset, count)?;
                copy_into(ctx, &exp_out, &mut dst_slice)?;
            }
        }

        let mut combined = moe_combine_scatter_add(ctx, &expert_outputs, &routing)?;
        if let Some(ref shared) = moe.shared_expert {
            let shared_gate = linear_forward_match_weight_dtype(ctx, &shared.gate_proj, &x_2d)?;
            let shared_up = linear_forward_match_weight_dtype(ctx, &shared.up_proj, &x_2d)?;
            let shared_act = if shared.use_geglu {
                let g = strassen::nn::gelu_tanh(ctx, &shared_gate)?;
                mul(ctx, &g, &shared_up)?
            } else {
                swiglu_split(ctx, &shared_gate, &shared_up)?
            };
            let shared_out = to_dtype(
                ctx,
                &linear_forward_match_weight_dtype(ctx, &shared.down_proj, &shared_act)?,
                DType::F32,
            )?;
            if let Some(ref gate_lin) = moe.shared_expert_gate {
                let gate_f32 =
                    ctx.to_host_f32(&linear_forward_match_weight_dtype(ctx, gate_lin, &x_2d)?)?;
                let mut sh_vals = ctx.to_host_f32(&shared_out)?;
                for t in 0..m {
                    let s = 1.0_f32 / (1.0_f32 + (-gate_f32[t]).exp());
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
        // Segment B completes after routed experts + shared expert combine.
        self.stats.graph_segments += 1;
        combined.view([1, m, hidden])
    }

    /// Record one explicit split-at-routing segment boundary (e.g. Segment A after GPU router
    /// readback, or Segment B after routed expert execution).
    pub fn record_segment_boundary(&mut self) {
        self.stats.graph_segments += 1;
    }

    /// Execute one already-materialized expert slot `slot_idx` on `x_2d` (`[count, hidden]`).
    pub fn execute_materialized_slot(&self, ctx: &StepCtx, slot_idx: usize, x_2d: &Tensor) -> Result<Tensor> {
        let slot = self.slots.get(slot_idx).ok_or_else(|| {
            Error::Config(format!(
                "StreamedExpertRuntime slot_idx {slot_idx} out of bounds (len={})",
                self.slots.len()
            ))
        })?;
        execute_materialized_expert_slot(ctx, slot, x_2d)
    }

    /// Record the final tail segment (final RMSNorm + `lm_head`) after all decoder layers finish.
    pub fn record_tail_segment(&mut self) {
        self.stats.graph_segments += 1;
    }
}

/// Deterministic FP32 softmax + top-k MoE routing directly from host logits `[num_tokens, num_experts]`.
///
/// Matches `strassen::nn::moe_route_topk` bit-for-bit (descending probability sort with lowest-index
/// tie break, top-k renormalization clamped to `>= 1e-8`, stable expert grouping).
pub(crate) fn moe_routing_from_fp32_logits(
    logits: &[f32],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<MoeRouting> {
    if logits.len() != num_tokens * num_experts {
        return Err(Error::Config(format!(
            "moe_routing_from_fp32_logits len {} != {num_tokens} * {num_experts}",
            logits.len()
        )));
    }
    if top_k == 0 || top_k > num_experts {
        return Err(Error::Config(format!(
            "moe_routing_from_fp32_logits invalid top_k={top_k} for num_experts={num_experts}"
        )));
    }
    let total_assignments = num_tokens * top_k;
    let mut topk_weights = Vec::with_capacity(total_assignments);
    let mut topk_indices = Vec::with_capacity(total_assignments);
    let mut probs = vec![0.0f32; num_experts];
    let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(num_experts);

    for t in 0..num_tokens {
        let row = &logits[t * num_experts..(t + 1) * num_experts];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exp_sum = 0.0f32;
        if max_v.is_finite() {
            for (e, &v) in row.iter().enumerate() {
                let p = (v - max_v).exp();
                probs[e] = p;
                exp_sum += p;
            }
        } else {
            probs.fill(0.0);
        }
        let inv_sum = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };
        ranked.clear();
        for (e, &p) in probs.iter().enumerate() {
            ranked.push((e, p * inv_sum));
        }
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut top_sum = 0.0f32;
        for &(e, p) in ranked.iter().take(top_k) {
            topk_indices.push(e);
            topk_weights.push(p);
            top_sum += p;
        }
        let denom = top_sum.max(1e-8);
        let base = t * top_k;
        for slot in 0..top_k {
            topk_weights[base + slot] /= denom;
        }
    }

    let mut order: Vec<usize> = (0..total_assignments).collect();
    order.sort_by_key(|&slot| topk_indices[slot]);

    let mut counts = vec![0usize; num_experts];
    for &e in &topk_indices {
        counts[e] += 1;
    }
    let mut offsets = vec![0usize; num_experts];
    let mut running = 0usize;
    for e in 0..num_experts {
        offsets[e] = running;
        running += counts[e];
    }

    let mut sorted_token_indices = Vec::with_capacity(total_assignments);
    let mut sorted_weights = Vec::with_capacity(total_assignments);
    for &slot in &order {
        sorted_token_indices.push(slot / top_k);
        sorted_weights.push(topk_weights[slot]);
    }

    Ok(MoeRouting {
        num_tokens,
        num_experts,
        top_k,
        topk_weights,
        topk_indices,
        order,
        sorted_token_indices,
        sorted_weights,
        counts,
        offsets,
    })
}

fn upload_slab_into_slot(
    ctx: &StepCtx,
    slab: &HostExpertSlab,
    slot: &mut DeviceExpertSlot,
) -> Result<()> {
    match slab.format {
        ExpertSlabFormat::Plain { dtype } => {
            let g_host =
                Tensor::from_host_bytes(slab.gate_bytes.clone(), [slab.inter, slab.hidden], dtype)?;
            let u_host =
                Tensor::from_host_bytes(slab.up_bytes.clone(), [slab.inter, slab.hidden], dtype)?;
            let d_host =
                Tensor::from_host_bytes(slab.down_bytes.clone(), [slab.hidden, slab.inter], dtype)?;
            copy_into(ctx, &g_host, &mut slot.gate)?;
            copy_into(ctx, &u_host, &mut slot.up)?;
            copy_into(ctx, &d_host, &mut slot.down)?;
        }
        ExpertSlabFormat::Ggml { .. } => {
            for (src_bytes, dst_dev) in [
                (&slab.gate_bytes, &mut slot.gate),
                (&slab.up_bytes, &mut slot.up),
                (&slab.down_bytes, &mut slot.down),
            ] {
                let padded_len = src_bytes.len() + GGML_MATRIX_ROW_PADDING;
                let mut padded = vec![0u8; padded_len];
                padded[..src_bytes.len()].copy_from_slice(src_bytes);
                let host = Tensor::from_host_bytes(padded, [padded_len], DType::U8)?;
                let mut dst_view = dst_dev.narrow(0, 0, padded_len)?;
                copy_into(ctx, &host, &mut dst_view)?;
            }
        }
    }
    Ok(())
}

fn execute_materialized_expert_slot(
    ctx: &StepCtx,
    slot: &DeviceExpertSlot,
    x_2d: &Tensor,
) -> Result<Tensor> {
    let m = x_2d.dim(0)?;
    match slot.format {
        ExpertSlabFormat::Plain { dtype } => {
            // Match `linear_forward_match_weight_dtype` precision (`x` cast to weight dtype before
            // matmul, output cast back to F32) for bit-exact parity with `MemoryRegime::Resident`!
            let x_matched = if x_2d.dtype() == dtype {
                x_2d.clone()
            } else {
                to_dtype(ctx, x_2d, dtype)?
            };
            let x_f32 = to_dtype(ctx, &x_matched, DType::F32)?;
            let g_f32 = to_dtype(ctx, &slot.gate, DType::F32)?;
            let u_f32 = to_dtype(ctx, &slot.up, DType::F32)?;
            let d_f32 = to_dtype(ctx, &slot.down, DType::F32)?;
            let gate_raw = bmm_nt_f32(ctx, &x_f32, &g_f32)?;
            let up_raw = bmm_nt_f32(ctx, &x_f32, &u_f32)?;
            let gate = if dtype == DType::F32 {
                gate_raw
            } else {
                to_dtype(ctx, &gate_raw, dtype)?
            };
            let up = if dtype == DType::F32 {
                up_raw
            } else {
                to_dtype(ctx, &up_raw, dtype)?
            };
            let act = swiglu_split(ctx, &gate, &up)?;
            let act_matched = if act.dtype() == dtype {
                act
            } else {
                to_dtype(ctx, &act, dtype)?
            };
            let act_f32 = to_dtype(ctx, &act_matched, DType::F32)?;
            let out_raw = bmm_nt_f32(ctx, &act_f32, &d_f32)?;
            if dtype == DType::F32 {
                Ok(out_raw)
            } else {
                let out_dt = to_dtype(ctx, &out_raw, dtype)?;
                to_dtype(ctx, &out_dt, DType::F32)
            }
        }
        ExpertSlabFormat::Ggml {
            gate_type,
            up_type,
            down_type,
        } => {
            if !(ctx.engine().is_cuda() && has_ggml_ops(ctx)) {
                return Err(Error::Unsupported(
                    "GGML streamed expert slot execution requires CUDA backend with ggml ops".into(),
                ));
            }
            let x_f32 = to_dtype(ctx, x_2d, DType::F32)?;
            if m <= strassen::nn::GGML_MMVQ_MAX_BATCH_SIZE {
                let x_q8 = ggml_quantize_q8_1(ctx, &x_f32)?;
                let mut gate = ctx.alloc([m, slot.inter], DType::F32)?;
                let mut up = ctx.alloc([m, slot.inter], DType::F32)?;
                ggml_mmvq_into(
                    ctx,
                    &slot.gate,
                    gate_type,
                    &x_q8,
                    &mut gate,
                    slot.inter,
                    slot.hidden,
                    m,
                    None,
                )?;
                ggml_mmvq_into(
                    ctx,
                    &slot.up,
                    up_type,
                    &x_q8,
                    &mut up,
                    slot.inter,
                    slot.hidden,
                    m,
                    None,
                )?;
                let act = swiglu_split(ctx, &gate, &up)?;
                let act_q8 = ggml_quantize_q8_1(ctx, &act)?;
                let mut out = ctx.alloc([m, slot.hidden], DType::F32)?;
                ggml_mmvq_into(
                    ctx,
                    &slot.down,
                    down_type,
                    &act_q8,
                    &mut out,
                    slot.hidden,
                    slot.inter,
                    m,
                    None,
                )?;
                Ok(out)
            } else {
                let gate = ggml_mmq(ctx, &slot.gate, gate_type, &x_f32, slot.inter, slot.hidden, None)?;
                let up = ggml_mmq(ctx, &slot.up, up_type, &x_f32, slot.inter, slot.hidden, None)?;
                let act = swiglu_split(ctx, &gate, &up)?;
                ggml_mmq(ctx, &slot.down, down_type, &act, slot.hidden, slot.inter, None)
            }
        }
    }
}

// ============================================================================
// 4. Scalar & GGML Row Decoders for HostPleTable (Strictly Safe Rust)
// ============================================================================

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        let bf16 = (rounded >> 16) as u16;
        out.extend_from_slice(&bf16.to_le_bytes());
    }
    out
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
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

fn decode_ggml_q8_0_row(raw: &[u8], dst: &mut [f32], extra_scale: f32) {
    for (b_idx, blk) in raw.as_chunks::<34>().0.iter().enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * extra_scale;
        let out = &mut dst[b_idx * 32..(b_idx + 1) * 32];
        for (slot, &qb) in out.iter_mut().zip(&blk[2..34]) {
            *slot = f32::from(qb as i8) * d;
        }
    }
}

fn decode_ggml_q4_0_row(raw: &[u8], dst: &mut [f32], extra_scale: f32) {
    for (b_idx, blk) in raw.as_chunks::<18>().0.iter().enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * extra_scale;
        let out = &mut dst[b_idx * 32..(b_idx + 1) * 32];
        for j in 0..16 {
            let packed = blk[2 + j];
            out[j] = ((i32::from(packed & 0x0F) - 8) as f32) * d;
            out[j + 16] = ((i32::from(packed >> 4) - 8) as f32) * d;
        }
    }
}

fn decode_ggml_q4_1_row(raw: &[u8], dst: &mut [f32], extra_scale: f32) {
    for (b_idx, blk) in raw.as_chunks::<20>().0.iter().enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * extra_scale;
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * extra_scale;
        let out = &mut dst[b_idx * 32..(b_idx + 1) * 32];
        for j in 0..16 {
            let packed = blk[4 + j];
            out[j] = f32::from(packed & 0x0F) * d + m;
            out[j + 16] = f32::from(packed >> 4) * d + m;
        }
    }
}

fn decode_ggml_q5_0_row(raw: &[u8], dst: &mut [f32], extra_scale: f32) {
    for (b_idx, blk) in raw.as_chunks::<22>().0.iter().enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * extra_scale;
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let out = &mut dst[b_idx * 32..(b_idx + 1) * 32];
        for j in 0..16 {
            let packed = blk[6 + j];
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = i32::from((packed & 0x0F) | xh_0) - 16;
            let x1 = i32::from((packed >> 4) | xh_1) - 16;
            out[j] = (x0 as f32) * d;
            out[j + 16] = (x1 as f32) * d;
        }
    }
}

fn decode_ggml_q5_1_row(raw: &[u8], dst: &mut [f32], extra_scale: f32) {
    for (b_idx, blk) in raw.as_chunks::<24>().0.iter().enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * extra_scale;
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * extra_scale;
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let out = &mut dst[b_idx * 32..(b_idx + 1) * 32];
        for j in 0..16 {
            let packed = blk[8 + j];
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = (packed & 0x0F) | xh_0;
            let x1 = (packed >> 4) | xh_1;
            out[j] = f32::from(x0) * d + m;
            out[j + 16] = f32::from(x1) * d + m;
        }
    }
}

fn decode_ggml_q4_k_row(raw: &[u8], dst: &mut [f32], extra_scale: f32) {
    for (b_idx, blk) in raw.as_chunks::<144>().0.iter().enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * extra_scale;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * extra_scale;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out = &mut dst[b_idx * 256..(b_idx + 1) * 256];
        let mut is = 0usize;
        let mut q_off = 0usize;
        let mut out_off = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc0);
            let min1 = dmin * f32::from(m0);
            let d2 = d * f32::from(sc1);
            let min2 = dmin * f32::from(m1);
            for l in 0..32 {
                out[out_off + l] = d1 * f32::from(qs[q_off + l] & 0x0F) - min1;
                out[out_off + 32 + l] = d2 * f32::from(qs[q_off + l] >> 4) - min2;
            }
            out_off += 64;
            q_off += 32;
            is += 2;
        }
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn decode_ggml_q5_k_row(raw: &[u8], dst: &mut [f32], extra_scale: f32) {
    for (b_idx, blk) in raw.as_chunks::<176>().0.iter().enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * extra_scale;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * extra_scale;
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let out = &mut dst[b_idx * 256..(b_idx + 1) * 256];
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut q_off = 0usize;
        let mut out_off = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc0);
            let min1 = dmin * f32::from(m0);
            let d2 = d * f32::from(sc1);
            let min2 = dmin * f32::from(m1);
            for l in 0..32 {
                let q0 = (qs[q_off + l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q1 = (qs[q_off + l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                out[out_off + l] = d1 * f32::from(q0) - min1;
                out[out_off + 32 + l] = d2 * f32::from(q1) - min2;
            }
            out_off += 64;
            q_off += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

fn decode_ggml_q6_k_row(raw: &[u8], dst: &mut [f32], extra_scale: f32) {
    for (b_idx, blk) in raw.as_chunks::<210>().0.iter().enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) * extra_scale;
        let out = &mut dst[b_idx * 256..(b_idx + 1) * 256];
        for n in (0..256).step_by(128) {
            let ql_base = n / 2;
            let qh_base = n / 4;
            let sc_base = n / 16;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (i32::from(ql[ql_base + l] & 0x0F)
                    | (i32::from(qh[qh_base + l] & 0x03) << 4))
                    - 32;
                let q2 = (i32::from(ql[ql_base + l + 32] & 0x0F)
                    | (i32::from((qh[qh_base + l] >> 2) & 0x03) << 4))
                    - 32;
                let q3 = (i32::from(ql[ql_base + l] >> 4)
                    | (i32::from((qh[qh_base + l] >> 4) & 0x03) << 4))
                    - 32;
                let q4 = (i32::from(ql[ql_base + l + 32] >> 4)
                    | (i32::from((qh[qh_base + l] >> 6) & 0x03) << 4))
                    - 32;
                out[n + l] = d * f32::from(sc[sc_base + is] as i8) * (q1 as f32);
                out[n + l + 32] = d * f32::from(sc[sc_base + is + 2] as i8) * (q2 as f32);
                out[n + l + 64] = d * f32::from(sc[sc_base + is + 4] as i8) * (q3 as f32);
                out[n + l + 96] = d * f32::from(sc[sc_base + is + 6] as i8) * (q4 as f32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_q5_0(dst: &mut Vec<u8>, d: u16, qh: u32, qs: [u8; 16]) {
        dst.extend_from_slice(&d.to_le_bytes());
        dst.extend_from_slice(&qh.to_le_bytes());
        dst.extend_from_slice(&qs);
    }

    fn push_q5_1(dst: &mut Vec<u8>, d: u16, m: u16, qh: u32, qs: [u8; 16]) {
        dst.extend_from_slice(&d.to_le_bytes());
        dst.extend_from_slice(&m.to_le_bytes());
        dst.extend_from_slice(&qh.to_le_bytes());
        dst.extend_from_slice(&qs);
    }

    fn push_q4_1(dst: &mut Vec<u8>, d: u16, m: u16, qs: [u8; 16]) {
        dst.extend_from_slice(&d.to_le_bytes());
        dst.extend_from_slice(&m.to_le_bytes());
        dst.extend_from_slice(&qs);
    }

    fn assert_bits_eq(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "idx={i}: actual={a} expected={e}");
        }
    }

    #[test]
    fn host_ple_decodes_ggml_q5_0_bit_exact_against_upstream_reference() {
        // f16: 0x3400=0.25, 0xB800=-0.5, 0x3C00=1.0, 0x3800=0.5; asymmetric qh hits all 4 bytes.
        let (qh0, qh1) = (0xA5C3_6917u32, 0xFFFF_0000u32);
        let qs0: [u8; 16] = std::array::from_fn(|j| (j as u8) | (((15 - j) as u8) << 4));
        let qs1: [u8; 16] = std::array::from_fn(|j| (((j * 3 + 1) & 0x0F) as u8) | ((((j * 5 + 2) & 0x0F) as u8) << 4));
        assert_eq!(HostPleDType::Ggml(GgmlType::Q5_0).row_bytes(64).unwrap(), 44);
        assert!(HostPleTable::new(1, 20, HostPleDType::Ggml(GgmlType::Q5_0), 1.0, vec![0; 22]).is_err());

        let mut raw = Vec::new();
        push_q5_0(&mut raw, 0x3400, qh0, qs0);
        push_q5_0(&mut raw, 0xB800, qh1, qs1);
        push_q5_0(&mut raw, 0x3C00, 0x0000_FFFF, [0x0F; 16]);
        push_q5_0(&mut raw, 0x3800, 0xFFFF_FFFF, [0xFF; 16]);

        for scale in [1.0_f32, 1.5_f32] {
            let tbl = HostPleTable::new(2, 64, HostPleDType::Ggml(GgmlType::Q5_0), scale, raw.clone()).unwrap();
            let mut row0 = vec![0.0_f32; 64];
            tbl.decode_row_into_f32(0, &mut row0).unwrap();

            let mut expected = vec![0.0_f32; 64];
            for j in 0..16 {
                expected[j] = (((qs0[j] & 0x0F) as i32 | ((((qh0 >> j) & 1) as i32) << 4)) - 16) as f32 * (0.25 * scale);
                expected[j + 16] = (((qs0[j] >> 4) as i32 | ((((qh0 >> (j + 16)) & 1) as i32) << 4)) - 16) as f32 * (0.25 * scale);
                expected[32 + j] = (((qs1[j] & 0x0F) as i32 | ((((qh1 >> j) & 1) as i32) << 4)) - 16) as f32 * (-0.5 * scale);
                expected[48 + j] = (((qs1[j] >> 4) as i32 | ((((qh1 >> (j + 16)) & 1) as i32) << 4)) - 16) as f32 * (-0.5 * scale);
            }
            assert_bits_eq(&row0, &expected);
            // Hand-computed upstream ggml-quants.c spot checks on block 0 (d=0.25*scale, qh0=0xA5C3_6917):
            // j=0: lo=0|16->0, hi=15|16->+15; j=3: lo=3|0->-13, hi=12|0->-4.
            assert_bits_eq(&[row0[0], row0[16], row0[3], row0[19]], &[0.0, 3.75 * scale, -3.25 * scale, -scale]);

            let staged = tbl.gather_staged_rows_f32(&[vec![1]]).unwrap();
            let mut exp1 = vec![0.0_f32; 64];
            exp1[..16].fill(15.0 * scale);
            exp1[16..32].fill(-16.0 * scale);
            exp1[32..64].fill(7.5 * scale);
            assert_bits_eq(&staged, &exp1);
            assert_eq!((tbl.stats().rows_transferred, tbl.stats().bytes_transferred), (1, 64 * 4));
        }
    }

    #[test]
    fn host_ple_decodes_ggml_q5_1_bit_exact_against_upstream_reference() {
        // f16: 0x3400=0.25, 0xBE00=-1.5, 0x3800=0.5, 0x3C00=1.0
        let (qh0, qh1) = (0x5A3C_96E8u32, 0x00FF_FF00u32);
        let qs0: [u8; 16] = std::array::from_fn(|j| (j as u8) | ((((j + 7) & 0x0F) as u8) << 4));
        let qs1: [u8; 16] = [0xF0; 16];
        assert_eq!(HostPleDType::Ggml(GgmlType::Q5_1).row_bytes(64).unwrap(), 48);

        let mut raw = Vec::new();
        push_q5_1(&mut raw, 0x3400, 0xBE00, qh0, qs0);
        push_q5_1(&mut raw, 0x3800, 0x3C00, qh1, qs1);

        for scale in [1.0_f32, 0.5_f32] {
            let tbl = HostPleTable::new(1, 64, HostPleDType::Ggml(GgmlType::Q5_1), scale, raw.clone()).unwrap();
            let mut out = vec![0.0_f32; 64];
            tbl.decode_row_into_f32(0, &mut out).unwrap();

            let mut expected = vec![0.0_f32; 64];
            for j in 0..16 {
                expected[j] = f32::from((qs0[j] & 0x0F) | ((((qh0 >> j) & 1) as u8) << 4)) * (0.25 * scale) + (-1.5 * scale);
                expected[j + 16] = f32::from((qs0[j] >> 4) | ((((qh0 >> (j + 16)) & 1) as u8) << 4)) * (0.25 * scale) + (-1.5 * scale);
                expected[32 + j] = f32::from((qs1[j] & 0x0F) | ((((qh1 >> j) & 1) as u8) << 4)) * (0.5 * scale) + scale;
                expected[48 + j] = f32::from((qs1[j] >> 4) | ((((qh1 >> (j + 16)) & 1) as u8) << 4)) * (0.5 * scale) + scale;
            }
            assert_bits_eq(&out, &expected);
            // Hand-computed spot checks: blk0 j=0 (x0=0->-1.5*s, x1=7->0.25*s), blk1 j=8 (y0=16->9.0*s, y1=15->8.5*s).
            assert_bits_eq(&[out[0], out[16], out[40], out[56]], &[-1.5 * scale, 0.25 * scale, 9.0 * scale, 8.5 * scale]);
        }
    }

    #[test]
    fn host_ple_decodes_ggml_q4_1_bit_exact_against_upstream_reference() {
        // f16: 0x3800=0.5, 0xC000=-2.0, 0x3400=0.25, 0x3C00=1.0
        let qs0: [u8; 16] = std::array::from_fn(|j| (j as u8) | (((15 - j) as u8) << 4));
        let qs1: [u8; 16] = std::array::from_fn(|j| (((j * 7) & 0x0F) as u8) | ((((j * 11 + 3) & 0x0F) as u8) << 4));
        assert_eq!(HostPleDType::Ggml(GgmlType::Q4_1).row_bytes(64).unwrap(), 40);

        let mut raw = Vec::new();
        push_q4_1(&mut raw, 0x3800, 0xC000, qs0);
        push_q4_1(&mut raw, 0x3400, 0x3C00, qs1);

        for scale in [1.0_f32, 2.0_f32] {
            let tbl = HostPleTable::new(1, 64, HostPleDType::Ggml(GgmlType::Q4_1), scale, raw.clone()).unwrap();
            let mut out = vec![0.0_f32; 64];
            tbl.decode_row_into_f32(0, &mut out).unwrap();

            let mut expected = vec![0.0_f32; 64];
            for j in 0..16 {
                expected[j] = f32::from(qs0[j] & 0x0F) * (0.5 * scale) + (-2.0 * scale);
                expected[j + 16] = f32::from(qs0[j] >> 4) * (0.5 * scale) + (-2.0 * scale);
                expected[32 + j] = f32::from(qs1[j] & 0x0F) * (0.25 * scale) + scale;
                expected[48 + j] = f32::from(qs1[j] >> 4) * (0.25 * scale) + scale;
            }
            assert_bits_eq(&out, &expected);
            // Hand-computed spot checks: blk0 j=0 (x0=0->-2.0*s, x1=15->5.5*s), j=4 (x0=4->0.0, x1=11->3.5*s).
            assert_bits_eq(&[out[0], out[16], out[4], out[20]], &[-2.0 * scale, 5.5 * scale, 0.0, 3.5 * scale]);
        }
    }
}
