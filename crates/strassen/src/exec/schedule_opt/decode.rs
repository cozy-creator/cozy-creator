//! Planner-owned CUDA decode fusion analysis (`strassen::exec::schedule_opt::decode`,
//! `GEMINI-NEXT-11` §2 #2).
//!
//! Runs inside [`crate::exec::planner`] **before** [`crate::exec::check::verify_schedule`] so
//! every decode-fusion skip, alias, scratch-pointer redirect, and FP32 decode slot is verified
//! statically by `check.rs` before execution. Runtime execution in `cuda_backend.rs` ONLY
//! evaluates explicit runtime preconditions (physical VRAM slab contiguity, allocated optional
//! scratch capacity, optional weight mirrors, and sidecar kernel availability) on the already
//! verified [`DecodeFusionPlan`] — never discovering ad-hoc fusions or mutating `skip_ops`
//! after verification. Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::exec::graph::{
    CanonicalF32, DType, ElementwiseOp, OpGraph, OpKind, OpNode, ValId, WeightEncoding, WeightRef,
};
use crate::exec::ggml_types::{GGML_MMVQ_MAX_BATCH_SIZE, GgmlType};
use crate::exec::kernels::ExecTarget;
use crate::exec::planner::{ArenaLayout, ArenaSlice, ResidencyMode, ScheduleOp, SlotRef};

use super::{ScheduleAnalysis, ScheduleOptPlan, overwrites_unread, ranges_overlap};

/// Estimated `FullResident` optional decode scratch capacities derived purely from `(graph, schedule)`.
///
/// Used identically by `plan_decode_fusions` (at plan time) and `cuda_backend::prepare` (at GPU
/// buffer allocation time) so planner scratch checks and runtime scratch sizing stay in lockstep.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeScratchPlan {
    pub ggml_quant_bytes: u64,
    pub fused_out_bytes: u64,
    pub f32_res_bytes: u64,
    pub f32_lin_bytes: u64,
    pub f32_attn_bytes: u64,
    pub kv_meta_bytes: u64,
    /// [`weight_mirror`]'s copies, all of them.
    pub mirror_bytes: u64,
}

impl DecodeScratchPlan {
    /// What a plan reserves so that every step it merges can run merged.
    pub fn total_bytes(self) -> u64 {
        [self.ggml_quant_bytes, self.fused_out_bytes, self.kv_meta_bytes, self.f32_bytes(), self.mirror_bytes]
            .into_iter()
            .fold(0, u64::saturating_add)
    }

    pub fn f32_bytes(self) -> u64 {
        self.f32_res_bytes.saturating_add(self.f32_lin_bytes).saturating_add(self.f32_attn_bytes)
    }

    #[inline]
    pub fn f32_caps(self) -> (u64, u64, u64) {
        (self.f32_res_bytes, self.f32_lin_bytes, self.f32_attn_bytes)
    }
}

/// A small copy of a weight, in the form a merged decode step reads it, kept and dropped with the weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightMirror {
    /// Only when every element is exact in BF16.
    Bf16Norm,
    F32Norm,
    F32Conv,
    GdnALog,
}

const MAX_NORM_SOURCE_BYTES: u64 = 64 * 1024;
const MAX_CONV_SOURCE_BYTES: u64 = 256 * 1024;

/// The copy `op`'s weight gets under `FullResident`, and its size on the GPU.
pub fn weight_mirror(op: &OpKind) -> Option<(&WeightRef, WeightMirror, u64)> {
    let half = |w: &WeightRef| matches!(w.encoding, WeightEncoding::Bf16 | WeightEncoding::F16);
    let (w, mirror, bytes) = match op {
        OpKind::RmsNorm { weight: Some(w), .. }
            if w.encoding == WeightEncoding::F32 && w.bytes >= 4 && w.bytes <= MAX_NORM_SOURCE_BYTES && w.bytes.is_multiple_of(4) =>
        {
            (w, WeightMirror::Bf16Norm, w.bytes / 2)
        }
        OpKind::RmsNorm { weight: Some(w), .. } if half(w) && w.bytes >= 2 && w.bytes <= MAX_NORM_SOURCE_BYTES && w.bytes.is_multiple_of(2) => {
            (w, WeightMirror::F32Norm, w.bytes * 2)
        }
        OpKind::Conv2d { in_channels, out_channels, kernel: [1, 4], stride: [1, 1], padding: [0, 0], groups, weight: w, bias: None }
            if groups == in_channels
                && groups == out_channels
                && *in_channels >= 128
                && in_channels.is_multiple_of(128)
                && half(w)
                && w.bytes <= MAX_CONV_SOURCE_BYTES =>
        {
            (w, WeightMirror::F32Conv, w.bytes * 2)
        }
        OpKind::WeightConst { weight: w }
            if (w.key.ends_with(".ssm_a") || w.key == "ssm_a")
                && (half(w) || w.encoding == WeightEncoding::F32)
                && w.bytes >= 2
                && w.bytes <= 4096 =>
        {
            (w, WeightMirror::GdnALog, if half(w) { w.bytes * 2 } else { w.bytes })
        }
        OpKind::WeightConst { weight: w }
            if (w.key.ends_with(".ssm_norm.weight") || w.key == "ssm_norm.weight")
                && half(w)
                && w.bytes >= 2
                && w.bytes <= MAX_NORM_SOURCE_BYTES
                && w.bytes.is_multiple_of(2) =>
        {
            (w, WeightMirror::F32Norm, w.bytes * 2)
        }
        _ => return None,
    };
    Some((w, mirror, bytes.max(256)))
}

/// Dense element dtype for an uncompressed weight (`F32`/`Bf16`/`F16`).
#[inline]
pub(crate) fn weight_dense_dtype(w: &WeightRef) -> Option<DType> {
    match w.encoding {
        WeightEncoding::F32 => Some(DType::F32),
        WeightEncoding::Bf16 => Some(DType::Bf16),
        WeightEncoding::F16 => Some(DType::Fp16),
        _ => None,
    }
}

/// Map a supported GGML quantized `WeightEncoding` to its [`GgmlType`].
#[inline]
pub(crate) fn ggml_weight_encoding_type(enc: WeightEncoding) -> Option<GgmlType> {
    match enc {
        WeightEncoding::GgmlQ8_0 => Some(GgmlType::Q8_0),
        WeightEncoding::GgmlQ5_0 => Some(GgmlType::Q5_0),
        WeightEncoding::GgmlQ5_1 => Some(GgmlType::Q5_1),
        WeightEncoding::GgmlQ4K => Some(GgmlType::Q4K),
        WeightEncoding::GgmlQ5K => Some(GgmlType::Q5K),
        WeightEncoding::GgmlQ6K => Some(GgmlType::Q6K),
        _ => None,
    }
}

/// True when `op` reads its input device pointers through `scratch_val_ptrs` in `cuda_backend.rs`.
pub fn is_scratch_in_ptr_consumer(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::RmsNorm { .. }
            | OpKind::Linear { .. }
            | OpKind::SiluMul
            | OpKind::Elementwise(_)
            | OpKind::GatherRows { .. }
            | OpKind::Cast { .. }
            | OpKind::Reshape { .. }
            | OpKind::Slice { .. }
            | OpKind::Concat { .. }
            | OpKind::Expand { .. }
            | OpKind::Permute { .. }
            | OpKind::GdnDecayGate { .. }
            | OpKind::GatedStreamSum { .. }
            | OpKind::GatedStreamAdd { .. }
            | OpKind::RopePos { .. }
            | OpKind::KvAttention { .. }
            | OpKind::Argmax
    )
}

/// Tracked Pass-D zero-copy `Reshape`/`Expand`/`Permute` identity alias families.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ZeroCopyReshapeAliases {
    pub origin: BTreeMap<ValId, ValId>,
    pub children: BTreeMap<ValId, Vec<ValId>>,
    pub ops: BTreeSet<usize>,
}

/// Reconstruct zero-copy `Reshape`/`Expand`/`Permute` alias families produced by planner Pass D.
///
/// Explicitly excludes Pass-D `OpKind::Slice` ops (whose `alias_slice` points into an offset
/// sub-range of the producer's arena buffer) and any other skipped ops (Pass A/B/C/E). Tracking
/// `ops` alongside `origin`/`children` lets Pass F1 and `check.rs` distinguish tracked identity
/// aliases from planner-removed `Slice` or broadcast-eliminated ops whose consumers still read
/// the activation arena.
pub fn collect_zero_copy_reshape_aliases(
    graph: &OpGraph,
    schedule: &[ScheduleOp],
    start_op: usize,
    end_op: usize,
    base: &ScheduleOptPlan,
) -> ZeroCopyReshapeAliases {
    let mut origin: BTreeMap<ValId, ValId> = BTreeMap::new();
    let mut children: BTreeMap<ValId, Vec<ValId>> = BTreeMap::new();
    let mut ops: BTreeSet<usize> = BTreeSet::new();
    for idx in start_op..end_op {
        if !base.skip_ops.contains(&idx) {
            continue;
        }
        let Some(ScheduleOp::ComputeNode {
            node_id,
            input_slices,
            output_slices,
            ..
        }) = schedule.get(idx)
        else {
            continue;
        };
        let Some(node) = graph.node(*node_id) else {
            continue;
        };
        if matches!(
            node.op,
            OpKind::Reshape { .. } | OpKind::Expand { .. } | OpKind::Permute { .. }
        ) && input_slices.len() == 1
            && output_slices.len() == 1
            && base.alias_slice.contains_key(&output_slices[0].0)
        {
            let (in_val, out_val) = (input_slices[0].0, output_slices[0].0);
            let root = origin.get(&in_val).copied().unwrap_or(in_val);
            origin.insert(out_val, root);
            children.entry(root).or_default().push(out_val);
            ops.insert(idx);
        }
    }
    ZeroCopyReshapeAliases {
        origin,
        children,
        ops,
    }
}

/// Verify that every consumer of a sibling-`Linear` output `out_val` (and its Pass-D zero-copy
/// `Reshape`/`Expand`/`Permute` aliases) can safely read from `fused_out_scratch`, returning
/// `(aliases, max_last_use)` or `None` if sibling-`Linear` fusion must be refused.
///
/// Any skipped consumer outside `reshape_aliases.ops` (e.g. a Pass-D removed `OpKind::Slice`,
/// a Pass-E segmented-broadcast `Expand`/`Concat`, or a Pass-A/B/C/F0/F3 skipped op) is NOT
/// re-pointed into `scratch_val_ptrs` and still expects the producer's arena buffer, so fusion
/// is refused rather than letting downstream ops read unwritten arena memory (`#5470`).
#[allow(clippy::too_many_arguments)]
pub fn sibling_linear_output_consumers_max_use(
    graph: &OpGraph,
    schedule: &[ScheduleOp],
    start_op: usize,
    end_op: usize,
    base: &ScheduleOptPlan,
    skip_ops: &BTreeSet<usize>,
    reshape_aliases: &ZeroCopyReshapeAliases,
    consumers: &BTreeMap<ValId, Vec<usize>>,
    last_use: &BTreeMap<ValId, usize>,
    graph_outputs: &BTreeSet<ValId>,
    out_val: ValId,
    initial_max_lu: usize,
) -> Option<(Vec<ValId>, usize)> {
    if graph_outputs.contains(&out_val) {
        return None;
    }
    let aliases = reshape_aliases
        .children
        .get(&out_val)
        .cloned()
        .unwrap_or_default();
    let mut max_lu = initial_max_lu;
    for &v_chk in std::iter::once(&out_val).chain(aliases.iter()) {
        if graph_outputs.contains(&v_chk) {
            return None;
        }
        if let Some(&lu) = last_use.get(&v_chk) {
            max_lu = max_lu.max(lu);
        }
        if let Some(cs) = consumers.get(&v_chk) {
            for &c_op in cs {
                if reshape_aliases.ops.contains(&c_op) {
                    continue;
                }
                if skip_ops.contains(&c_op) {
                    return None;
                }
                if c_op < start_op
                    || c_op >= end_op
                    || base.fused_mod_quant.contains_key(&c_op)
                    || base.fused_act_prologues.contains_key(&c_op)
                    || base.fused_gn_silu.contains_key(&c_op)
                    || base.split_linear_in.contains_key(&c_op)
                    || base.swiglu_linear_out.contains_key(&c_op)
                {
                    return None;
                }
                let Some(ScheduleOp::ComputeNode { node_id, .. }) = schedule.get(c_op) else {
                    return None;
                };
                if !graph
                    .node(*node_id)
                    .is_some_and(|cn| is_scratch_in_ptr_consumer(&cn.op))
                {
                    return None;
                }
            }
        }
    }
    Some((aliases, max_lu))
}

/// Planner-verified Pass F0: GGML `lm_head Linear(M == 1, bias: None) -> Argmax`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedLinearArgmaxPlan {
    pub argmax_op: usize,
    pub argmax_out_slice: ArenaSlice,
    pub argmax_ws_slice: ArenaSlice,
    pub vocab: usize,
    pub required_quant_scratch_bytes: u64,
}

/// Planner-verified Pass F5: BF16 `Add(residual, x) + RmsNorm` via `residual_rms_norm_adaln_bf16`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedAddRmsNormPlan {
    pub op_norm: usize,
    pub norm_out_slice: ArenaSlice,
    pub weight: Option<WeightRef>,
    pub norm_weight_slot: Option<SlotRef>,
    pub eps: CanonicalF32,
    pub zero_centered: bool,
    /// True when `weight` is F32 and runtime execution requires a bit-exact pinned `bf16_norm`
    /// mirror (otherwise this planned fusion cleanly deactivates so exact F32 math runs).
    pub requires_bf16_norm_mirror: bool,
}

/// Whether the merged convolution still reads `raw` once it has begun to write its result: up to 32
/// rows it takes `raw` in one piece first, F32 values straight from their place.
pub(in crate::exec) fn reads_raw_while_writing(rows: usize, dtype: DType) -> bool {
    rows > 32 || dtype == DType::F32
}

/// Planner-verified Pass F_SSM_CONV: `Concat(hist, raw) + Permute + Conv2d(K=4) + Permute + Silu`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedSsmConvPlan {
    pub op_cat: usize,
    pub op_perm_in: usize,
    pub op_conv: usize,
    pub op_slice_next: Option<usize>,
    pub skipped_ops: Vec<usize>,
    pub hist_in_val: ValId,
    pub hist_in_slice: ArenaSlice,
    pub hist_out_slice: Option<ArenaSlice>,
    pub snap_out: Option<(ValId, ArenaSlice)>,
    pub raw_val: ValId,
    pub raw_slice: ArenaSlice,
    pub conv_weight: WeightRef,
    pub conv_weight_slot: Option<SlotRef>,
    pub channels: usize,
    pub seq_len: usize,
    pub dtype: DType,
    pub hist_tmp_attn_off: u64,
    pub required_f32_attn_bytes: u64,
    pub requires_f32_conv_mirror: bool,
    /// Graph inputs whose arena slice overlaps an intervening write in `(op_cat..op_silu)` and
    /// therefore must be bound as `ExecInput::DeviceDirect` for this fusion to activate.
    pub requires_direct_inputs: Vec<ValId>,
    /// Sibling-Linear op index if `raw_val` relied on `fused_out_scratch` to avoid arena clobbering.
    pub depends_on_sibling_op: Option<usize>,
}

/// Planner-verified Pass F_GDN_DECAY: HF `GdnDecayGate` or GGUF `ssm_a` decay + optional `Sigmoid(beta)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedGdnDecayBetaPlan {
    pub skipped_ops: Vec<usize>,
    pub alpha_val: ValId,
    pub alpha_slice: ArenaSlice,
    pub gate_out_val: ValId,
    pub gate_out_slice: ArenaSlice,
    pub beta_in_val: Option<ValId>,
    pub beta_in_slice: Option<ArenaSlice>,
    pub beta_out_val: Option<ValId>,
    pub beta_out_slice: Option<ArenaSlice>,
    pub a_log: WeightRef,
    pub a_log_slot: Option<SlotRef>,
    pub a_log_from_neg_ssm_a: bool,
    pub dt_bias: WeightRef,
    pub dt_bias_slot: Option<SlotRef>,
    pub rows: usize,
    pub num_v_heads: usize,
    pub act_dtype: DType,
    pub required_f32_attn_bytes: u64,
    pub requires_direct_inputs: Vec<ValId>,
    pub depends_on_sibling_ops: Vec<usize>,
}

/// Planner-verified Pass F_GDN_L2: unit-L2 normalization of q and k in F32 in one launch. One token's
/// `[q | k]` in place; several tokens' `[q | k | v]` into `unit_val`, whose v nobody reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedGdnQkL2Plan {
    pub conv_act_val: ValId,
    pub unit_val: ValId,
    pub rows: usize,
    pub head_dim: usize,
    pub eps_l2: CanonicalF32,
}

/// Planner-verified Pass F_GDN_OUT: F32 `rmsnorm(y, ssm_norm) * silu(z)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedGdnOutGatePlan {
    pub y_val: ValId,
    pub z_val: ValId,
    pub norm_weight: WeightRef,
    pub norm_weight_slot: Option<SlotRef>,
    /// Heads of all tokens.
    pub rows: usize,
    pub head_dim: usize,
    pub eps: CanonicalF32,
    /// `Silu` or `Sigmoid` on `z`.
    pub gate: ElementwiseOp,
    pub cast_to_arena_dtype: Option<DType>,
}

/// Planner-verified Pass F_SIGMOID_GATE: `y * sigmoid(gate)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedSigmoidGatePlan {
    pub op_sig: usize,
    pub y_val: ValId,
    pub y_slice: ArenaSlice,
    pub gate_val: ValId,
    pub gate_slice: ArenaSlice,
    pub numel: usize,
}

/// Planner-verified Pass F3 / F3b: GGML `ffn_gate + ffn_up + SiluMul` (+ optional direct F32 into `ffn_down`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedGgmlSwigluPlan {
    pub op_gate: usize,
    pub op_up: usize,
    pub x_val: ValId,
    pub x_slice: ArenaSlice,
    pub x_dtype: DType,
    pub gate_weight: WeightRef,
    pub up_weight: WeightRef,
    pub gate_weight_slot: Option<SlotRef>,
    pub up_weight_slot: Option<SlotRef>,
    pub gate_ws_slice: Option<ArenaSlice>,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub silu_out_is_f32: bool,
    pub direct_f32_to_next_down: bool,
    pub down_op: Option<usize>,
    pub required_fused_scratch_bytes: u64,
    pub required_q8_scratch_bytes: u64,
    pub requires_mmq_fusion: bool,
    pub mmq_ws_requires_quant_scratch_bytes: u64,
}

/// Slot inside `f32_decode_scratch` (`[res | lin | attn]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "slot", rename_all = "snake_case")]
pub enum F32DecodeSlot {
    Res,
    Lin(u64),
    Attn(u64),
}

/// Planner-verified Pass F6b step: F32 `Add(res, sub) + RmsNorm -> Q8_1` (or final `output_norm`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedAddRmsNormQ81Plan {
    pub res_is_input0: bool,
    pub norm_out_val: ValId,
    pub weight: Option<WeightRef>,
    pub norm_weight_slot: Option<SlotRef>,
    pub eps: CanonicalF32,
    pub zero_centered: bool,
    pub write_norm_to_attn: bool,
}

/// Planner-verified Pass F7: parallel Q (`compute_stream`) vs K+V (`copy_stream`) fork-join.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelQkAttnPlan {
    pub op_qn: usize,
    pub op_kn: usize,
    pub op_qr: usize,
    pub op_kr: usize,
    pub inplace_qk_in_scratch: bool,
    pub inplace_sibling_op: Option<usize>,
    pub requires_f32_full_attn_op: Option<usize>,
    pub requires_non_f32_sibling_op: Option<usize>,
    pub requires_direct_inputs_for_disjoint: Vec<ValId>,
}

/// One member `Linear` inside a planner-verified Pass F1 contiguous sibling slab group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedSiblingLinearMember {
    pub op_idx: usize,
    pub out_val: ValId,
    pub aliases: Vec<ValId>,
    pub out_features: usize,
    pub byte_off: u64,
    pub weight: WeightRef,
}

/// Planner-verified Pass F1: `M == 1` contiguous sibling `Linear` slab fusion.
///
/// All graph, alias, liveness, consumer, and scratch-span invariants are verified statically by
/// `check.rs::verify_schedule`. At runtime `cuda_backend.rs` checks ONLY physical VRAM slab
/// contiguity across `members` (plus scratch capacity) before launching the fused GEMV/MMVQ.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedSiblingLinearPlan {
    pub in_val: ValId,
    pub in_features: usize,
    pub total_out: usize,
    pub dtype: DType,
    pub weight_enc: WeightEncoding,
    pub is_ggml: bool,
    pub keep_f32: bool,
    pub act_out_aligned_bytes: u64,
    pub required_fused_scratch_bytes: u64,
    pub max_last_use: usize,
    pub members: Vec<FusedSiblingLinearMember>,
}

/// Planner-verified Pass F2: GGML `RmsNorm -> block_q8_1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedRmsNormQ81Plan {
    pub norm_out_val: ValId,
    pub rows: usize,
    pub dim: usize,
    pub required_quant_scratch_bytes: u64,
    pub active_consumers: Vec<usize>,
}

/// Gated-attention extension for Pass F6a (`Qwen3.5` output-gated Full Attention in F32).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct F32GatedAttnSpec {
    pub op_sq: usize,
    pub op_sg: usize,
    pub op_sig: usize,
    pub op_mul: usize,
    pub gate_plan: FusedSigmoidGatePlan,
}

/// Planner-verified Pass F6a: Full Attention sublayer in F32 (`Qwen3` ungated / `Qwen3.5` gated).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct F32FullAttnPlan {
    pub op_qkv: usize,
    pub op_qn: usize,
    pub op_kn: usize,
    pub op_qr: usize,
    pub op_kr: usize,
    pub op_attn: usize,
    pub op_o: usize,
    pub gated: Option<F32GatedAttnSpec>,
    pub required_f32_lin_bytes: u64,
    pub required_f32_attn_bytes: u64,
    pub required_f32_norm_weights: Vec<WeightRef>,
    pub f32_val_slots: Vec<(ValId, F32DecodeSlot)>,
    pub lin_span: (usize, usize),
}

/// Planner-verified Pass F_GDN_F32: End-to-end F32 GatedDeltaNet sublayer of a step of `rows` tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct F32GdnLayerPlan {
    pub rows: usize,
    /// The launches whose results stay in F32: a slab of `fused_sibling_linear` or a GGML `Linear`.
    pub projections: Vec<usize>,
    pub op_conv_silu: usize,
    pub op_decay: usize,
    pub op_l2_anchor: usize,
    pub op_gdn: usize,
    pub op_ymul: usize,
    pub op_ssm_out: usize,
    pub hist_tmp_attn_off: u64,
    pub qk_l2: FusedGdnQkL2Plan,
    pub out_gate: FusedGdnOutGatePlan,
    pub skipped_ops: Vec<usize>,
    pub f32_val_slots: Vec<(ValId, F32DecodeSlot)>,
    /// Elements from one token to the next, for a value whose tokens don't follow each other.
    pub f32_strides: Vec<(ValId, usize)>,
    pub required_f32_lin_bytes: u64,
    pub required_f32_attn_bytes: u64,
    pub lin_span: (usize, usize),
}

/// Where a gated delta-net layer of `rows` tokens keeps its values in F32: byte offsets into
/// `f32_decode_scratch.lin`, then into `.attn`.
#[derive(Debug, Clone, Copy)]
struct GdnF32Layout {
    /// `[raw | z]` starts at 0 and `[beta | alpha]` here, each as wide as its projection. One token's
    /// parts are read where they lie, those of several are cut out to the places below.
    beta_alpha: u64,
    raw: u64,
    z: u64,
    beta_in: u64,
    alpha: u64,
    lin_bytes: u64,
    /// `[q | k | v]` as the convolution leaves them start at 0.
    gate: u64,
    beta: u64,
    /// The convolution's history, and once that is written, normalized q and k.
    unit: u64,
    k_rep: u64,
    attn_bytes: u64,
}

impl GdnF32Layout {
    fn new(k_heads: usize, v_heads: usize, head_dim: usize, rows: usize) -> Self {
        let val = v_heads * head_dim;
        let qkv = 2 * k_heads * head_dim + val;
        let bytes = |elems: usize| (elems * 4) as u64;
        let after = |at: u64, per_token: usize| at + bytes(rows * per_token).next_multiple_of(256);
        let gate = after(0, qkv);
        let beta = after(gate, v_heads);
        let unit = after(beta, v_heads);
        let one = Self {
            beta_alpha: bytes(qkv + val),
            raw: 0,
            z: bytes(qkv),
            beta_in: bytes(qkv + val),
            alpha: bytes(qkv + val + v_heads),
            lin_bytes: bytes(qkv + val + 2 * v_heads),
            gate,
            beta,
            unit,
            k_rep: after(unit, val),
            attn_bytes: (unit + bytes(3 * qkv)).max(after(after(unit, val), val)),
        };
        if rows == 1 {
            return one;
        }
        let beta_alpha = after(0, qkv + val);
        let raw = after(beta_alpha, 2 * v_heads);
        let z = after(raw, qkv);
        let beta_in = after(z, val);
        let alpha = after(beta_in, v_heads);
        Self {
            beta_alpha,
            raw,
            z,
            beta_in,
            alpha,
            lin_bytes: after(alpha, v_heads),
            attn_bytes: unit + bytes(rows.max(3) * qkv),
            ..one
        }
    }
}

/// One `Add + RmsNorm` step inside Pass F6b (`F32ResidualChainPlan`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct F32ResidualStepPlan {
    pub op_add: usize,
    pub op_norm: usize,
    pub op_sub: usize,
    pub plan: FusedAddRmsNormQ81Plan,
    pub f32_val_slots: Vec<(ValId, F32DecodeSlot)>,
}

/// Planner-verified Pass F6b: Whole residual stream in F32 (`Embedding -> Add+RmsNormQ8_1 -> ...`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct F32ResidualChainPlan {
    pub op_emb: usize,
    pub op_first_norm: usize,
    pub first_norm_out_val: ValId,
    pub hidden_dim: usize,
    pub required_quant_scratch_bytes: u64,
    pub required_f32_bytes: u64,
    pub emb_f32_vals: Vec<ValId>,
    pub steps: Vec<F32ResidualStepPlan>,
}

/// Planner-owned CUDA decode fusion plan (Passes F0–F7, F_SSM_CONV, F_GDN_DECAY, F_GDN_F32,
/// F_SIGMOID_GATE), computed in [`crate::exec::planner`] BEFORE [`crate::exec::check::verify_schedule`].
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeFusionPlan {
    /// Exact union of schedule op indices skipped by the planned decode fusions below (strictly
    /// disjoint from [`ScheduleOptPlan::skip_ops`]). Every entry is owned by at least one verified
    /// fusion in this plan.
    pub skip_ops: BTreeSet<usize>,
    pub fused_linear_argmax: BTreeMap<usize, FusedLinearArgmaxPlan>,
    pub fused_add_rmsnorm_bf16: BTreeMap<usize, FusedAddRmsNormPlan>,
    pub fused_ggml_swiglu: BTreeMap<usize, FusedGgmlSwigluPlan>,
    pub fused_sibling_linear: BTreeMap<usize, FusedSiblingLinearPlan>,
    pub fused_rmsnorm_q8_1: BTreeMap<usize, FusedRmsNormQ81Plan>,
    pub fused_ssm_conv: BTreeMap<usize, FusedSsmConvPlan>,
    pub fused_gdn_decay_beta: BTreeMap<usize, FusedGdnDecayBetaPlan>,
    pub f32_full_attn: BTreeMap<usize, F32FullAttnPlan>,
    pub f32_gdn_layers: BTreeMap<usize, F32GdnLayerPlan>,
    pub fused_sigmoid_gate: BTreeMap<usize, FusedSigmoidGatePlan>,
    pub f32_residual_chain: Option<F32ResidualChainPlan>,
    pub parallel_qk_attn: BTreeMap<usize, ParallelQkAttnPlan>,
}

impl DecodeFusionPlan {
    pub fn is_empty(&self) -> bool {
        self.skip_ops.is_empty()
            && self.fused_linear_argmax.is_empty()
            && self.fused_add_rmsnorm_bf16.is_empty()
            && self.fused_ggml_swiglu.is_empty()
            && self.fused_sibling_linear.is_empty()
            && self.fused_rmsnorm_q8_1.is_empty()
            && self.fused_ssm_conv.is_empty()
            && self.fused_gdn_decay_beta.is_empty()
            && self.f32_full_attn.is_empty()
            && self.f32_gdn_layers.is_empty()
            && self.fused_sigmoid_gate.is_empty()
            && self.f32_residual_chain.is_none()
            && self.parallel_qk_attn.is_empty()
    }

    /// Shift all recorded activation arena offsets by `delta` (matching `ScheduleOptPlan::shift_slices`).
    pub fn shift_slices(&mut self, delta: u64) {
        let shift = |s: &mut ArenaSlice| {
            s.offset = s.offset.saturating_add(delta);
        };
        for p in self.fused_linear_argmax.values_mut() {
            shift(&mut p.argmax_out_slice);
            shift(&mut p.argmax_ws_slice);
        }
        for p in self.fused_add_rmsnorm_bf16.values_mut() {
            shift(&mut p.norm_out_slice);
        }
        for p in self.fused_ggml_swiglu.values_mut() {
            shift(&mut p.x_slice);
            if let Some(ws) = p.gate_ws_slice.as_mut() {
                shift(ws);
            }
        }
        for p in self.fused_ssm_conv.values_mut() {
            shift(&mut p.hist_in_slice);
            if let Some(ho) = p.hist_out_slice.as_mut() {
                shift(ho);
            }
            if let Some((_, sn)) = p.snap_out.as_mut() {
                shift(sn);
            }
            shift(&mut p.raw_slice);
        }
        for p in self.fused_gdn_decay_beta.values_mut() {
            shift(&mut p.alpha_slice);
            shift(&mut p.gate_out_slice);
            if let Some(bs) = p.beta_in_slice.as_mut() {
                shift(bs);
            }
            if let Some(bs) = p.beta_out_slice.as_mut() {
                shift(bs);
            }
        }
        for p in self.f32_full_attn.values_mut() {
            if let Some(g) = p.gated.as_mut() {
                shift(&mut g.gate_plan.y_slice);
                shift(&mut g.gate_plan.gate_slice);
            }
        }
        for p in self.fused_sigmoid_gate.values_mut() {
            shift(&mut p.y_slice);
            shift(&mut p.gate_slice);
        }
    }
}

/// What the merged decode steps of a `FullResident` plan need beside its arena.
pub fn estimate_full_resident_decode_scratch(
    graph: &OpGraph,
    schedule: &[ScheduleOp],
) -> DecodeScratchPlan {
    decode_scratch(graph, schedule.iter().filter_map(|op| {
        let ScheduleOp::ComputeNode { node_id, kernel_id, .. } = op else { return None };
        Some((graph.node(*node_id)?, kernel_id.as_str()))
    }))
}

/// The same before there is a schedule, for the plan's reservation. Zero on the CPU, which merges nothing.
pub fn full_resident_decode_scratch(graph: &OpGraph, arena: &ArenaLayout) -> DecodeScratchPlan {
    if arena.target == ExecTarget::CpuRef {
        return DecodeScratchPlan::default();
    }
    decode_scratch(graph, graph.nodes.iter().zip(&arena.kernel_choices).map(|(node, choice)| (node, choice.kernel_id.as_str())))
}

fn decode_scratch<'a>(
    graph: &OpGraph,
    nodes: impl Iterator<Item = (&'a OpNode, &'a str)>,
) -> DecodeScratchPlan {
    let mut max_kv_meta: u64 = 0;
    let mut mirrors: BTreeMap<_, u64> = BTreeMap::new();
    let mut max_quant: u64 = 0;
    let mut max_fused: u64 = 0;
    let mut max_f32_res: u64 = 0;
    let mut max_f32_lin: u64 = 0;
    let mut max_f32_attn: u64 = 0;
    let mut sibling_out_bytes: BTreeMap<(ValId, WeightEncoding), (u64, u64, usize)> =
        BTreeMap::new();

    for (node, kernel_id) in nodes {
        if let Some((weight, _, bytes)) = weight_mirror(&node.op) {
            mirrors.insert(weight.scoped_cache_key(), bytes);
        }
        match &node.op {
            OpKind::Embedding {
                embed_dim, weight, ..
            } if weight.encoding.is_ggml() => {
                let b = (*embed_dim as u64).saturating_mul(4);
                max_f32_res = max_f32_res.max(b);
                max_f32_lin = max_f32_lin.max(b);
                max_f32_attn = max_f32_attn.max(b);
            }
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                if let Some(in_desc) = node.inputs.first().and_then(|&v| graph.value_desc(v))
                    && let Ok(numel) = in_desc.numel()
                {
                    let rows = numel / (*in_features).max(1);
                    if matches!(
                        kernel_id,
                        "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q5_0_linear" | "cuda_backend::ggml_q5_1_linear" | "cuda_backend::ggml_q4k_linear" | "cuda_backend::ggml_q5k_linear" | "cuda_backend::ggml_q6k_linear"
                    ) {
                        let q8_row = GgmlType::q8_1_row_bytes(*in_features) as u64;
                        let q8_need = (rows as u64).saturating_mul(q8_row).next_multiple_of(256);
                        max_quant = max_quant.max(q8_need);
                        if rows > GGML_MMVQ_MAX_BATCH_SIZE {
                            let padded_m = rows.next_multiple_of(128).max(rows + 32);
                            let q8_est =
                                (padded_m as u64).saturating_mul(q8_row).next_multiple_of(256);
                            if q8_est <= 64 * 1024 * 1024 {
                                max_quant = max_quant.max(q8_est);
                            }
                        }
                        // Only the linears of a one-token step are merged to write there.
                        if rows == 1 {
                            let f32_need = (*out_features as u64 * 4).next_multiple_of(256);
                            max_fused = max_fused.max(f32_need);
                        }
                    }
                    if rows == 1
                        && bias.is_none()
                        && matches!(in_desc.dtype, DType::Bf16 | DType::Fp16)
                        && matches!(
                            weight.encoding,
                            WeightEncoding::Bf16
                                | WeightEncoding::F16
                                | WeightEncoding::GgmlQ8_0
                                | WeightEncoding::GgmlQ5_0
                                | WeightEncoding::GgmlQ5_1
                                | WeightEncoding::GgmlQ4K
                                | WeightEncoding::GgmlQ5K
                                | WeightEncoding::GgmlQ6K
                        )
                    {
                        let entry = sibling_out_bytes
                            .entry((node.inputs[0], weight.encoding))
                            .or_insert((0, 0, 0));
                        entry.0 = entry
                            .0
                            .saturating_add((*out_features * in_desc.dtype.byte_size()) as u64);
                        entry.1 = entry.1.saturating_add((*out_features * 4) as u64);
                        entry.2 += 1;
                    }
                }
            }
            OpKind::RmsNorm {
                weight: Some(w), ..
            } if w.encoding == WeightEncoding::F32 => {
                if let Some(in_desc) = node.inputs.first().and_then(|&v| graph.value_desc(v))
                    && in_desc.dtype == DType::Bf16
                    && let Some(&dim) = in_desc.shape.last()
                    && let Ok(numel) = in_desc.numel()
                {
                    let rows = numel / dim.max(1);
                    if rows > 0 && rows <= GGML_MMVQ_MAX_BATCH_SIZE {
                        let need = ((rows * dim * 4 * 2) as u64).next_multiple_of(256);
                        max_f32_attn = max_f32_attn.max(need);
                    }
                }
            }
            OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel: [1, 4],
                stride: [1, 1],
                padding: [0, 0],
                groups,
                bias: None,
                ..
            } if *groups == *in_channels
                && *groups == *out_channels
                && *in_channels >= 128
                && (*in_channels).is_multiple_of(128) =>
            {
                let c = *in_channels as u64;
                let n_t = node
                    .outputs
                    .first()
                    .and_then(|&v| graph.value_desc(v))
                    .and_then(|d| d.shape.get(3).copied())
                    .unwrap_or(1)
                    .min(32) as u64;
                let need = ((3 * c + 2 * n_t * c + 1024) * 4).next_multiple_of(256);
                max_f32_attn = max_f32_attn.max(need);
            }
            OpKind::DeltaNet {
                num_k_heads,
                num_v_heads,
                head_dim,
                ..
            } => {
                let rows = node
                    .inputs
                    .first()
                    .and_then(|&v| graph.value_desc(v))
                    .and_then(|d| d.shape.get(1).copied())
                    .filter(|rows| (1..=GGML_MMVQ_MAX_BATCH_SIZE).contains(rows));
                let layout =
                    GdnF32Layout::new(*num_k_heads, *num_v_heads, *head_dim, rows.unwrap_or(1));
                max_f32_lin = max_f32_lin.max(layout.lin_bytes);
                max_f32_attn = max_f32_attn.max(layout.attn_bytes);
            }
            OpKind::KvAttention {
                heads,
                head_dim,
                has_prefix: true,
                has_new_kv: true,
                has_kv_len: true,
                scatter_into_prefix: true,
                has_scatter_pos,
                select_block_size,
                ..
            } => {
                if let Some(q_desc) = node.inputs.first().and_then(|&v| graph.value_desc(v))
                    && let Some(kp_desc) = node.inputs.get(3).and_then(|&v| graph.value_desc(v))
                    && q_desc.shape.len() == 4
                    && q_desc.shape[0] == 1
                    && (q_desc.shape[1] == 1
                        || (*has_scatter_pos && (1..=8).contains(&q_desc.shape[1])))
                    && matches!(*head_dim, 64 | 128 | 256)
                    && matches!(q_desc.dtype, DType::Bf16 | DType::Fp16)
                    && kp_desc.shape.len() == 4
                    && (*select_block_size > 0 || kp_desc.shape[1].is_multiple_of(128))
                {
                    max_f32_attn =
                        max_f32_attn.max(((2 * (*heads) * (*head_dim)) as u64).saturating_mul(4));
                    if *select_block_size == 0 {
                        let mask =
                            ((q_desc.shape[1] * kp_desc.shape[1] * 2) as u64).next_multiple_of(256);
                        max_kv_meta = max_kv_meta.max(mask.saturating_add(512));
                    }
                }
            }
            _ => {}
        }
    }

    for ((_, enc), (act_b, f32_b, count)) in sibling_out_bytes {
        if count >= 2 {
            max_f32_lin = max_f32_lin.max(f32_b);
            let need = if enc.is_ggml() {
                act_b
                    .next_multiple_of(256)
                    .saturating_add(f32_b.next_multiple_of(256))
            } else {
                act_b.next_multiple_of(256)
            };
            max_fused = max_fused.max(need);
        }
    }

    let (f32_res_bytes, f32_lin_bytes, f32_attn_bytes) =
        if max_f32_res > 0 || max_f32_lin > 0 || max_f32_attn > 0 {
            (
                max_f32_res.max(256).next_multiple_of(256),
                max_f32_lin.max(256).next_multiple_of(256),
                max_f32_attn.max(256).next_multiple_of(256),
            )
        } else {
            (0, 0, 0)
        };

    DecodeScratchPlan {
        ggml_quant_bytes: max_quant,
        fused_out_bytes: max_fused,
        f32_res_bytes,
        f32_lin_bytes,
        f32_attn_bytes,
        kv_meta_bytes: max_kv_meta,
        mirror_bytes: mirrors.into_values().sum(),
    }
}

/// Plan all CUDA decode fusions (Passes F0–F7, F_SSM_CONV, F_GDN_DECAY, F_GDN_F32, F_SIGMOID_GATE)
/// for the contiguous `ComputeRun` range `[start_op..end_op)` BEFORE `check::verify_schedule`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn plan_decode_fusions(
    graph: &OpGraph,
    schedule: &[ScheduleOp],
    residency_mode: ResidencyMode,
    start_op: usize,
    end_op: usize,
    base: &ScheduleOptPlan,
    planned_quant_scratch_bytes: u64,
    decode_scratch_reserved: bool,
) -> DecodeFusionPlan {
    if start_op >= end_op || end_op > schedule.len() {
        return DecodeFusionPlan::default();
    }
    plan_analyzed_fusions(
        &ScheduleAnalysis::new(graph, schedule),
        residency_mode,
        start_op,
        end_op,
        base,
        planned_quant_scratch_bytes,
        decode_scratch_reserved,
    )
}

#[allow(clippy::type_complexity)]
pub(super) fn plan_analyzed_fusions(
    analysis: &ScheduleAnalysis<'_>,
    residency_mode: ResidencyMode,
    start_op: usize,
    end_op: usize,
    base: &ScheduleOptPlan,
    planned_quant_scratch_bytes: u64,
    decode_scratch_reserved: bool,
) -> DecodeFusionPlan {
    let graph = analysis.graph;
    let schedule = analysis.schedule;
    let ScheduleAnalysis {
        graph_inputs,
        graph_outputs,
        producer,
        consumers,
        last_use,
        silu_mul_inputs,
        ..
    } = analysis;
    let mut opt = DecodeFusionPlan::default();
    let is_full_resident = residency_mode == ResidencyMode::FullResident;
    let has_scratch = is_full_resident && decode_scratch_reserved;
    let scratch_plan = if has_scratch {
        estimate_full_resident_decode_scratch(graph, schedule)
    } else {
        DecodeScratchPlan::default()
    };
    let quant_scratch_bytes = planned_quant_scratch_bytes.max(scratch_plan.ggml_quant_bytes);
    let fused_out_scratch_bytes = scratch_plan.fused_out_bytes;
    let (f32_res_cap, f32_lin_cap, f32_attn_cap) = scratch_plan.f32_caps();

    // Working set of all skipped ops (base Pass A–E skips + decode fusion skips).
    let mut all_skip_ops: BTreeSet<usize> = base.skip_ops.clone();
    let mut f32_val_slot: BTreeMap<ValId, F32DecodeSlot> = BTreeMap::new();
    let mut f32_full_attn_by_val: BTreeMap<ValId, usize> = BTreeMap::new();
    let mut f32_full_attn_by_skip_op: BTreeMap<usize, usize> = BTreeMap::new();

    let in_range = |op_i: usize| op_i >= start_op && op_i < end_op;

    #[allow(clippy::type_complexity)]
    let get_compute = |idx: usize| -> Option<(
        &OpNode,
        &str,
        &[(ValId, ArenaSlice)],
        &[(ValId, ArenaSlice)],
        Option<&ArenaSlice>,
    )> {
        let ScheduleOp::ComputeNode {
            node_id,
            kernel_id,
            input_slices,
            output_slices,
            workspace_slice,
            ..
        } = schedule.get(idx)?
        else {
            return None;
        };
        let node = graph.node(*node_id)?;
        Some((
            node,
            kernel_id.as_str(),
            input_slices.as_slice(),
            output_slices.as_slice(),
            workspace_slice.as_ref(),
        ))
    };

    let get_weight_slot = |idx: usize| -> Option<SlotRef> {
        if let Some(ScheduleOp::ComputeNode { weight_slot, .. }) = schedule.get(idx) {
            *weight_slot
        } else {
            None
        }
    };

    let slice_overlaps_op_writes = |slice: ArenaSlice, op_idx: usize, skip: &BTreeSet<usize>| -> bool {
        if skip.contains(&op_idx)
            || base.fused_mod_quant.contains_key(&op_idx)
            || base.fused_act_prologues.contains_key(&op_idx)
        {
            return false;
        }
        let Some((_, _, _, outs, ws)) = get_compute(op_idx) else {
            return false;
        };
        if let Some(&gn_out) = base.fused_gn_silu.get(&op_idx) {
            return ranges_overlap(slice.offset, slice.len, gn_out.offset, gn_out.len);
        }
        if outs
            .iter()
            .any(|(_, os)| ranges_overlap(slice.offset, slice.len, os.offset, os.len))
        {
            return true;
        }
        ws.is_some_and(|w| ranges_overlap(slice.offset, slice.len, w.offset, w.len))
    };

    // Static mirror eligibility predicates matching `cuda_backend::prepare` under `FullResident`.
    let can_have_bf16_norm_mirror = |w: &WeightRef| -> bool {
        has_scratch
            && w.encoding == WeightEncoding::F32
            && w.bytes >= 4
            && w.bytes <= 65_536
            && w.bytes.is_multiple_of(4)
    };
    let can_have_f32_norm_mirror = |w: &WeightRef| -> bool {
        has_scratch
            && matches!(w.encoding, WeightEncoding::Bf16 | WeightEncoding::F16)
            && w.bytes >= 2
            && w.bytes <= 65_536
            && w.bytes.is_multiple_of(2)
    };
    let can_have_f32_conv_mirror = |w: &WeightRef| -> bool {
        has_scratch
            && matches!(w.encoding, WeightEncoding::Bf16 | WeightEncoding::F16)
            && w.bytes <= MAX_CONV_SOURCE_BYTES
    };
    let can_have_gdn_a_log_mirror = |w: &WeightRef| -> bool {
        has_scratch
            && (w.key.ends_with(".ssm_a") || w.key == "ssm_a")
            && matches!(
                w.encoding,
                WeightEncoding::F32 | WeightEncoding::Bf16 | WeightEncoding::F16
            )
            && w.bytes >= 2
            && w.bytes <= 4096
    };

    // Reconstruct zero-copy Reshape/Expand/Permute alias families produced by planner Pass D.
    let reshape_aliases =
        collect_zero_copy_reshape_aliases(graph, schedule, start_op, end_op, base);
    let reshape_alias_origin = &reshape_aliases.origin;
    let reshape_alias_children = &reshape_aliases.children;

    // Track intervals `[start_op, end_op]` where `fused_out_scratch` is live so Pass F3b and
    // Pass F1 never collide inside `fused_out_scratch`.
    let mut fused_scratch_spans: Vec<(usize, usize)> = Vec::new();
    let scratch_span_free = |spans: &[(usize, usize)], s: usize, e: usize| -> bool {
        spans.iter().all(|&(a, b)| e < a || b < s)
    };

    let record_decode_skip = |opt: &mut DecodeFusionPlan,
                              all_skip: &mut BTreeSet<usize>,
                              op_idx: usize| {
        if !base.skip_ops.contains(&op_idx) {
            opt.skip_ops.insert(op_idx);
        }
        all_skip.insert(op_idx);
    };

    // Pass F0: GGML `lm_head Linear(M == 1, bias: None) -> Argmax` direct F32 logits using
    // disjoint `quant_act_scratch`.
    if quant_scratch_bytes > 0 {
        for idx in start_op..end_op {
            if all_skip_ops.contains(&idx) {
                continue;
            }
            let Some((node_lin, k_lin, ins_lin, outs_lin, _)) = get_compute(idx) else {
                continue;
            };
            let OpKind::Linear {
                in_features,
                out_features,
                bias: None,
                ..
            } = &node_lin.op
            else {
                continue;
            };
            if !matches!(
                k_lin,
                "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q5_0_linear" | "cuda_backend::ggml_q5_1_linear" | "cuda_backend::ggml_q4k_linear" | "cuda_backend::ggml_q5k_linear" | "cuda_backend::ggml_q6k_linear"
            ) {
                continue;
            }
            let Some(in_d) = graph.value_desc(ins_lin[0].0) else {
                continue;
            };
            if !matches!(in_d.dtype, DType::Bf16 | DType::F32) {
                continue;
            }
            let Ok(numel) = in_d.numel() else { continue };
            if numel / (*in_features).max(1) != 1 {
                continue;
            }
            let q8_need = (GgmlType::q8_1_row_bytes(*in_features) as u64).next_multiple_of(256);
            if quant_scratch_bytes < q8_need {
                continue;
            }
            let logits_val = outs_lin[0].0;
            if graph_outputs.contains(&logits_val) {
                continue;
            }
            let Some(&[op_am]) = consumers.get(&logits_val).map(Vec::as_slice) else {
                continue;
            };
            if op_am != idx + 1 || !in_range(op_am) || all_skip_ops.contains(&op_am) {
                continue;
            }
            let Some((node_am, _, _, outs_am, Some(ws_am))) = get_compute(op_am) else {
                continue;
            };
            if !matches!(node_am.op, OpKind::Argmax) {
                continue;
            }
            let vocab = *out_features;
            let max_blocks = vocab.div_ceil(2048).clamp(1, 1024);
            let need_ws = ((vocab * 4) as u64)
                .next_multiple_of(256)
                .saturating_add(
                    ((max_blocks * 4) as u64)
                        .next_multiple_of(256)
                        .saturating_mul(2),
                );
            if ws_am.len < need_ws {
                continue;
            }
            opt.fused_linear_argmax.insert(
                idx,
                FusedLinearArgmaxPlan {
                    argmax_op: op_am,
                    argmax_out_slice: outs_am[0].1,
                    argmax_ws_slice: *ws_am,
                    vocab,
                    required_quant_scratch_bytes: q8_need,
                },
            );
            record_decode_skip(&mut opt, &mut all_skip_ops, op_am);
        }
    }

    // Pass F3 + F3b: GGUF `ffn_gate(mmvq/mmq) + ffn_up(mmvq/mmq) + SiluMul` -> ONE fused SwiGLU
    // (+ optional direct F32 pass-through into immediately following `ffn_down` `mmvq`).
    let mut ggml_swiglu_consumers_of: BTreeMap<ValId, Vec<usize>> = BTreeMap::new();
    for idx in start_op..end_op {
        if all_skip_ops.contains(&idx) {
            continue;
        }
        let Some((node_silu, _, _, outs_silu, _)) = get_compute(idx) else {
            continue;
        };
        if !matches!(node_silu.op, OpKind::SiluMul) || node_silu.inputs.len() != 2 {
            continue;
        }
        let (gate_val, up_val) = (node_silu.inputs[0], node_silu.inputs[1]);
        if graph_outputs.contains(&gate_val)
            || graph_outputs.contains(&up_val)
            || consumers.get(&gate_val).map_or(0, Vec::len) != 1
            || consumers.get(&up_val).map_or(0, Vec::len) != 1
        {
            continue;
        }
        let (Some(&op_gate), Some(&op_up)) = (producer.get(&gate_val), producer.get(&up_val))
        else {
            continue;
        };
        if !in_range(op_gate)
            || !in_range(op_up)
            || all_skip_ops.contains(&op_gate)
            || all_skip_ops.contains(&op_up)
            || opt.fused_linear_argmax.contains_key(&op_gate)
            || opt.fused_linear_argmax.contains_key(&op_up)
        {
            continue;
        }
        let min_op = op_gate.min(op_up);
        let only_pair_between = (min_op..idx)
            .all(|m| m == op_gate || m == op_up || base.skip_ops.contains(&m));
        if !only_pair_between {
            continue;
        }
        let (
            Some((n_gate, k_gate, ins_gate, _, ws_gate)),
            Some((n_up, k_up, ins_up, _, ws_up)),
        ) = (get_compute(op_gate), get_compute(op_up))
        else {
            continue;
        };
        if !matches!(
            k_gate,
            "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q5_0_linear" | "cuda_backend::ggml_q5_1_linear" | "cuda_backend::ggml_q4k_linear" | "cuda_backend::ggml_q5k_linear" | "cuda_backend::ggml_q6k_linear"
        ) || k_gate != k_up
        {
            continue;
        }
        let (
            OpKind::Linear {
                in_features: k_g,
                out_features: n_g,
                weight: w_g,
                bias: None,
            },
            OpKind::Linear {
                in_features: k_u,
                out_features: n_u,
                weight: w_u,
                bias: None,
            },
        ) = (&n_gate.op, &n_up.op)
        else {
            continue;
        };
        if *k_g != *k_u
            || *n_g != *n_u
            || *k_g == 0
            || *n_g == 0
            || w_g.encoding != w_u.encoding
            || ins_gate[0].0 != ins_up[0].0
        {
            continue;
        }
        let Some(wt) = ggml_weight_encoding_type(w_g.encoding) else {
            continue;
        };
        let x_val = ins_gate[0].0;
        let Some(x_d) = graph.value_desc(x_val) else {
            continue;
        };
        if !matches!(x_d.dtype, DType::Bf16 | DType::F32) {
            continue;
        }
        let Ok(x_numel) = x_d.numel() else { continue };
        let m = x_numel / (*k_g).max(1);
        let silu_out_val = outs_silu[0].0;
        let silu_out_sl = base
            .alias_slice
            .get(&silu_out_val)
            .copied()
            .unwrap_or(outs_silu[0].1);
        let x_sl = base.alias_slice.get(&x_val).copied().unwrap_or(ins_gate[0].1);
        let f32_need = ((m * (*n_g) * 4) as u64).next_multiple_of(256);
        let mmq_q8_est = if m > GGML_MMVQ_MAX_BATCH_SIZE {
            let padded_m = m.next_multiple_of(128).max(m + 32);
            ((padded_m * GgmlType::q8_1_row_bytes(*k_g)) as u64).next_multiple_of(256)
        } else {
            0
        };
        let trim_disjoint = |ws: ArenaSlice, forbid: ArenaSlice| -> Option<ArenaSlice> {
            if !ranges_overlap(ws.offset, ws.len, forbid.offset, forbid.len) {
                return Some(ws);
            }
            let ws_end = ws.offset.saturating_add(ws.len);
            let f_end = forbid.offset.saturating_add(forbid.len);
            let before = (forbid.offset > ws.offset).then_some(ArenaSlice {
                offset: ws.offset,
                len: forbid.offset.saturating_sub(ws.offset),
                ..ws
            });
            let after_off = f_end.next_multiple_of(256);
            let after = (ws_end > after_off).then_some(ArenaSlice {
                offset: after_off,
                len: ws_end.saturating_sub(after_off),
                ..ws
            });
            match (before, after) {
                (Some(b), Some(a)) => Some(if b.len >= a.len { b } else { a }),
                (Some(b), None) => Some(b),
                (None, Some(a)) => Some(a),
                (None, None) => None,
            }
        };
        let pick_disjoint_ws = |cand: Option<&ArenaSlice>, min_bytes: u64| -> Option<ArenaSlice> {
            let ws = *cand?;
            let trimmed = trim_disjoint(ws, silu_out_sl)?;
            (trimmed.len >= min_bytes
                && !ranges_overlap(trimmed.offset, trimmed.len, x_sl.offset, x_sl.len))
            .then_some(trimmed)
        };
        let q8_m1_need = (GgmlType::q8_1_row_bytes(*k_g) as u64).next_multiple_of(256);
        let m1_ws_min = f32_need.saturating_add(q8_m1_need);
        let static_mmq_supported = m > GGML_MMVQ_MAX_BATCH_SIZE
            && wt.is_mmq_fusion_supported()
            && (*k_g).is_multiple_of(wt.block_size())
            && (*n_g).is_multiple_of(8);
        let (chosen_ws, mmq_ws_requires_quant_scratch_bytes) = if static_mmq_supported {
            let ws_full = f32_need.saturating_add(mmq_q8_est);
            if let Some(ws) =
                pick_disjoint_ws(ws_gate, ws_full).or_else(|| pick_disjoint_ws(ws_up, ws_full))
            {
                (Some(ws), 0u64)
            } else if quant_scratch_bytes >= mmq_q8_est {
                let ws = pick_disjoint_ws(ws_gate, f32_need)
                    .or_else(|| pick_disjoint_ws(ws_up, f32_need));
                (ws, if ws.is_some() { mmq_q8_est } else { 0 })
            } else {
                (None, 0)
            }
        } else if m == 1 {
            (
                pick_disjoint_ws(ws_gate, m1_ws_min)
                    .or_else(|| pick_disjoint_ws(ws_up, m1_ws_min)),
                0,
            )
        } else {
            (None, 0)
        };
        let can_mmq_fuse = static_mmq_supported && chosen_ws.is_some();
        if m != 1 && !can_mmq_fuse {
            continue;
        }
        let direct_f32_to_next_down = m == 1
            && !graph_outputs.contains(&silu_out_val)
            && fused_out_scratch_bytes >= f32_need
            && matches!(consumers.get(&silu_out_val).map(Vec::as_slice), Some(&[op_dn])
                if op_dn == idx + 1
                && in_range(op_dn)
                && !all_skip_ops.contains(&op_dn)
                && scratch_span_free(&fused_scratch_spans, idx, op_dn)
                && get_compute(op_dn).is_some_and(|(n_dn, k_dn, _, _, _)| {
                    matches!(
                        k_dn,
                        "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q5_0_linear" | "cuda_backend::ggml_q5_1_linear" | "cuda_backend::ggml_q4k_linear" | "cuda_backend::ggml_q5k_linear" | "cuda_backend::ggml_q6k_linear"
                    ) && matches!(&n_dn.op, OpKind::Linear { in_features, .. } if *in_features == *n_g)
                }));
        let silu_out_is_f32 = graph
            .value_desc(silu_out_val)
            .is_some_and(|d| d.dtype == DType::F32);
        if !direct_f32_to_next_down && !silu_out_is_f32 && chosen_ws.is_none() {
            continue;
        }
        if direct_f32_to_next_down {
            fused_scratch_spans.push((idx, idx + 1));
        }
        record_decode_skip(&mut opt, &mut all_skip_ops, op_gate);
        record_decode_skip(&mut opt, &mut all_skip_ops, op_up);
        ggml_swiglu_consumers_of.entry(x_val).or_default().push(idx);
        opt.fused_ggml_swiglu.insert(
            idx,
            FusedGgmlSwigluPlan {
                op_gate,
                op_up,
                x_val,
                x_slice: x_sl,
                x_dtype: x_d.dtype,
                gate_weight: w_g.clone(),
                up_weight: w_u.clone(),
                gate_weight_slot: get_weight_slot(op_gate),
                up_weight_slot: get_weight_slot(op_up),
                gate_ws_slice: chosen_ws,
                m,
                n: *n_g,
                k: *k_g,
                silu_out_is_f32,
                direct_f32_to_next_down,
                down_op: direct_f32_to_next_down.then_some(idx + 1),
                required_fused_scratch_bytes: if direct_f32_to_next_down { f32_need } else { 0 },
                required_q8_scratch_bytes: if m == 1 && chosen_ws.is_none() {
                    q8_m1_need
                } else {
                    0
                },
                requires_mmq_fusion: can_mmq_fuse,
                mmq_ws_requires_quant_scratch_bytes,
            },
        );
    }

    // Pass F1: `FullResident` `M == 1` contiguous sibling `Linear` slab fusion (`[W_q; W_k; W_v]`
    // for BF16/FP16/GGML and `[W_gate; W_up]` for BF16/FP16) writing into `fused_out_scratch`.
    if fused_out_scratch_bytes > 0 {
        let mut by_input: BTreeMap<(ValId, usize, WeightEncoding), Vec<usize>> = BTreeMap::new();
        let mut order: Vec<(ValId, usize, WeightEncoding)> = Vec::new();
        for idx in start_op..end_op {
            if all_skip_ops.contains(&idx) || opt.fused_linear_argmax.contains_key(&idx) {
                continue;
            }
            let Some((node, k_id, ins, outs, _)) = get_compute(idx) else {
                continue;
            };
            let OpKind::Linear {
                in_features,
                weight,
                bias: None,
                ..
            } = &node.op
            else {
                continue;
            };
            if !matches!(
                k_id,
                "cublaslt_matmul_bf16"
                    | "cublaslt_matmul_f16"
                    | "cuda_backend::ggml_q8_0_linear"
                    | "cuda_backend::ggml_q5_0_linear"
                    | "cuda_backend::ggml_q5_1_linear"
                    | "cuda_backend::ggml_q4k_linear"
                    | "cuda_backend::ggml_q5k_linear"
                    | "cuda_backend::ggml_q6k_linear"
            ) {
                continue;
            }
            if !matches!(
                weight.encoding,
                WeightEncoding::Bf16
                    | WeightEncoding::F16
                    | WeightEncoding::GgmlQ8_0
                    | WeightEncoding::GgmlQ5_0
                    | WeightEncoding::GgmlQ5_1
                    | WeightEncoding::GgmlQ4K
                    | WeightEncoding::GgmlQ5K
                    | WeightEncoding::GgmlQ6K
            ) {
                continue;
            }
            if get_weight_slot(idx).is_some()
                || weight.bytes == 0
                || !weight.bytes.is_multiple_of(256)
            {
                continue;
            }
            let (Some(in_d), Some(out_d)) =
                (graph.value_desc(ins[0].0), graph.value_desc(outs[0].0))
            else {
                continue;
            };
            if in_d.dtype != out_d.dtype || !matches!(in_d.dtype, DType::Bf16 | DType::Fp16) {
                continue;
            }
            let Ok(numel) = in_d.numel() else { continue };
            if numel / (*in_features).max(1) != 1 {
                continue;
            }
            let gkey = (ins[0].0, *in_features, weight.encoding);
            let entry = by_input.entry(gkey).or_insert_with(|| {
                order.push(gkey);
                Vec::new()
            });
            entry.push(idx);
        }

        let mut slab_claimed: BTreeSet<(String, String)> = BTreeSet::new();
        for gkey in order {
            let (in_val, in_features, enc) = gkey;
            let ops_grp = &by_input[&gkey];
            let feeds_silu_mul = ops_grp.len() == 2
                && ops_grp.iter().all(|&op_i| {
                    get_compute(op_i)
                        .and_then(|(_, _, _, outs, _)| outs.first())
                        .is_some_and(|(ov, _)| silu_mul_inputs.contains(ov))
                });
            let valid_len = if enc.is_ggml() {
                matches!(ops_grp.len(), 3 | 4) || (ops_grp.len() == 2 && !feeds_silu_mul)
            } else {
                matches!(ops_grp.len(), 2..=4)
            };
            if !valid_len {
                continue;
            }
            let first_op = ops_grp[0];
            let last_op = *ops_grp.last().unwrap();
            let Some(in_d) = graph.value_desc(in_val) else {
                continue;
            };
            let act_dt = in_d.dtype;
            let eb = act_dt.byte_size();

            let mut total_out = 0usize;
            let mut members = Vec::with_capacity(ops_grp.len());
            let mut max_lu = last_op;
            let mut seen_keys = BTreeSet::new();
            let mut all_ok = true;
            for &op_i in ops_grp {
                let Some((node, _, _, outs, _)) = get_compute(op_i) else {
                    all_ok = false;
                    break;
                };
                let OpKind::Linear {
                    out_features,
                    weight,
                    ..
                } = &node.op
                else {
                    all_ok = false;
                    break;
                };
                let wkey = weight.scoped_cache_key();
                if slab_claimed.contains(&wkey) || !seen_keys.insert(wkey) {
                    all_ok = false;
                    break;
                }
                let out_val = outs[0].0;
                let Some((aliases, next_max_lu)) = sibling_linear_output_consumers_max_use(
                    graph,
                    schedule,
                    start_op,
                    end_op,
                    base,
                    &all_skip_ops,
                    &reshape_aliases,
                    consumers,
                    last_use,
                    graph_outputs,
                    out_val,
                    max_lu,
                ) else {
                    all_ok = false;
                    break;
                };
                max_lu = next_max_lu;
                let byte_off = (total_out * eb) as u64;
                total_out = total_out.saturating_add(*out_features);
                members.push(FusedSiblingLinearMember {
                    op_idx: op_i,
                    out_val,
                    aliases,
                    out_features: *out_features,
                    byte_off,
                    weight: weight.clone(),
                });
            }
            if !all_ok || max_lu >= end_op {
                continue;
            }
            let in_slice = {
                let Some((_, _, ins0, _, _)) = get_compute(first_op) else {
                    continue;
                };
                base.alias_slice.get(&in_val).copied().unwrap_or(ins0[0].1)
            };
            let in_clobbered = ((first_op + 1)..last_op).any(|mid| {
                !ops_grp.contains(&mid) && slice_overlaps_op_writes(in_slice, mid, &base.skip_ops)
            });
            if in_clobbered {
                continue;
            }
            let act_out_aligned = ((total_out * eb) as u64).next_multiple_of(256);
            let f32_tmp = if enc.is_ggml() {
                ((total_out * 4) as u64).next_multiple_of(256)
            } else {
                0
            };
            let req_fused = act_out_aligned.saturating_add(f32_tmp);
            if fused_out_scratch_bytes < req_fused {
                continue;
            }
            if !scratch_span_free(&fused_scratch_spans, first_op, max_lu) {
                continue;
            }
            for m in &members {
                slab_claimed.insert(m.weight.scoped_cache_key());
            }
            fused_scratch_spans.push((first_op, max_lu));
            for &skip_i in &ops_grp[1..] {
                record_decode_skip(&mut opt, &mut all_skip_ops, skip_i);
            }
            opt.fused_sibling_linear.insert(
                first_op,
                FusedSiblingLinearPlan {
                    in_val,
                    in_features,
                    total_out,
                    dtype: act_dt,
                    weight_enc: enc,
                    is_ggml: enc.is_ggml(),
                    keep_f32: false,
                    act_out_aligned_bytes: act_out_aligned,
                    required_fused_scratch_bytes: req_fused,
                    max_last_use: max_lu,
                    members,
                },
            );
        }
    }

    // Pass F2: GGUF `M <= 8` fused `RmsNorm -> block_q8_1` via `ggml_grouped_rms_norm_q8_1`.
    if quant_scratch_bytes > 0 {
        for idx in start_op..end_op {
            if all_skip_ops.contains(&idx) {
                continue;
            }
            let Some((node_norm, _, ins_norm, outs_norm, _)) = get_compute(idx) else {
                continue;
            };
            let OpKind::RmsNorm { weight, .. } = &node_norm.op else {
                continue;
            };
            let Some(in_d) = graph.value_desc(ins_norm[0].0) else {
                continue;
            };
            if !matches!(in_d.dtype, DType::Bf16 | DType::F32) {
                continue;
            }
            if let Some(w) = weight {
                if weight_dense_dtype(w).and_then(GgmlType::from_dtype).is_none() {
                    continue;
                }
                // On CUDA, Pass F5 (`residual_rms_norm_adaln_bf16`) / vectorized BF16+F32-scratch
                // `RmsNorm` + `quantize_q8_1` is 2-3x faster than scalar `grouped_rms_norm_q8_1`.
                if in_d.dtype == DType::Bf16
                    && (w.encoding == WeightEncoding::Bf16 || can_have_bf16_norm_mirror(w))
                {
                    continue;
                }
            }
            let Some(&dim) = in_d.shape.last() else {
                continue;
            };
            let Ok(numel) = in_d.numel() else { continue };
            let rows = numel / dim.max(1);
            if dim == 0 || rows == 0 || rows > GGML_MMVQ_MAX_BATCH_SIZE {
                continue;
            }
            let q8_need = ((rows * GgmlType::q8_1_row_bytes(dim)) as u64).next_multiple_of(256);
            if quant_scratch_bytes < q8_need {
                continue;
            }
            let norm_out = outs_norm[0].0;
            if graph_outputs.contains(&norm_out) {
                continue;
            }
            let Some(raw_cons) = consumers.get(&norm_out) else {
                continue;
            };
            if raw_cons.is_empty() {
                continue;
            }
            let mut active_cons: Vec<usize> = Vec::new();
            let mut span_end = idx;
            let mut all_ggml_mmvq = true;
            for &c_op in raw_cons {
                if all_skip_ops.contains(&c_op) {
                    // Only allow skipped consumers that belong to a GGML SwiGLU or GGML
                    // sibling-Linear consuming `norm_out` via `cached_ggml_q8_1`. Refuse any
                    // Pass-D removed Reshape/Slice or unrelated skipped consumer whose downstream
                    // op still expects `norm_out` in the activation arena!
                    let is_swiglu_member = ggml_swiglu_consumers_of
                        .get(&norm_out)
                        .is_some_and(|sws| {
                            sws.iter().any(|sw_op| {
                                opt.fused_ggml_swiglu
                                    .get(sw_op)
                                    .is_some_and(|sw| sw.op_gate == c_op || sw.op_up == c_op)
                            })
                        });
                    let is_sib_ggml_member = opt.fused_sibling_linear.values().any(|s| {
                        s.is_ggml
                            && s.in_features == dim
                            && s.in_val == norm_out
                            && s.members[1..].iter().any(|m| m.op_idx == c_op)
                    });
                    if is_swiglu_member || is_sib_ggml_member {
                        continue;
                    }
                    all_ggml_mmvq = false;
                    break;
                }
                if !in_range(c_op) {
                    all_ggml_mmvq = false;
                    break;
                }
                if let Some(sib) = opt
                    .fused_sibling_linear
                    .get(&c_op)
                    .filter(|s| s.is_ggml && s.in_features == dim)
                {
                    active_cons.push(c_op);
                    if let Some(last_m) = sib.members.last() {
                        span_end = span_end.max(last_m.op_idx);
                    }
                    continue;
                }
                let is_plain_ggml = get_compute(c_op).is_some_and(|(cn, ck, _, _, _)| {
                    matches!(
                        ck,
                        "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q5_0_linear" | "cuda_backend::ggml_q5_1_linear" | "cuda_backend::ggml_q4k_linear" | "cuda_backend::ggml_q5k_linear" | "cuda_backend::ggml_q6k_linear"
                    ) && cn.inputs.first() == Some(&norm_out)
                        && matches!(&cn.op, OpKind::Linear { in_features, .. } if *in_features == dim)
                });
                if is_plain_ggml {
                    active_cons.push(c_op);
                    span_end = span_end.max(c_op);
                } else {
                    all_ggml_mmvq = false;
                    break;
                }
            }
            if let Some(sw_ops) = ggml_swiglu_consumers_of.get(&norm_out) {
                for &sw_op in sw_ops {
                    if !in_range(sw_op) {
                        all_ggml_mmvq = false;
                        break;
                    }
                    active_cons.push(sw_op);
                    span_end = span_end.max(sw_op);
                }
            }
            if !all_ggml_mmvq || active_cons.is_empty() {
                continue;
            }
            active_cons.sort_unstable();
            active_cons.dedup();
            // Collect all member ops of any sibling consumer so the span stays clean even if F1
            // falls back to individual GGML linears at runtime.
            let mut own_ops: BTreeSet<usize> = active_cons.iter().copied().collect();
            for &c_op in &active_cons {
                if let Some(sib) = opt.fused_sibling_linear.get(&c_op) {
                    for m in &sib.members {
                        own_ops.insert(m.op_idx);
                    }
                }
            }
            let scratch_clean = ((idx + 1)..=span_end).all(|mid| {
                if all_skip_ops.contains(&mid) || own_ops.contains(&mid) {
                    return true;
                }
                if base.fused_mod_quant.contains_key(&mid)
                    || base.fused_act_prologues.contains_key(&mid)
                    || base.swiglu_linear_out.contains_key(&mid)
                    || opt.fused_rmsnorm_q8_1.contains_key(&mid)
                    || opt.fused_ggml_swiglu.contains_key(&mid)
                    || opt
                        .fused_sibling_linear
                        .get(&mid)
                        .is_some_and(|s| s.is_ggml)
                {
                    return false;
                }
                !get_compute(mid).is_some_and(|(_, ck, _, _, _)| {
                    matches!(
                        ck,
                        "gemm_int8_mma"
                            | "gemm_fp8_tma"
                            | "cuda_backend::ggml_q8_0_linear"
                            | "cuda_backend::ggml_q5_0_linear"
                            | "cuda_backend::ggml_q5_1_linear"
                            | "cuda_backend::ggml_q4k_linear"
                            | "cuda_backend::ggml_q5k_linear"
                            | "cuda_backend::ggml_q6k_linear"
                    )
                })
            });
            if !scratch_clean {
                continue;
            }
            opt.fused_rmsnorm_q8_1.insert(
                idx,
                FusedRmsNormQ81Plan {
                    norm_out_val: norm_out,
                    rows,
                    dim,
                    required_quant_scratch_bytes: q8_need,
                    active_consumers: active_cons,
                },
            );
        }
    }

    // Helpers for F_SSM_CONV, F_GDN_DECAY, F6a, F_GDN_F32, F_SIGMOID_GATE, F6b.
    let origin_of = |v: ValId| -> ValId { reshape_alias_origin.get(&v).copied().unwrap_or(v) };
    let equiv_vals = |v: ValId| -> Vec<ValId> {
        let root = reshape_alias_origin.get(&v).copied().unwrap_or(v);
        let mut vals = vec![root];
        if let Some(ch) = reshape_alias_children.get(&root) {
            vals.extend_from_slice(ch);
        }
        vals
    };
    let active_consumers_of = |v: ValId, skip: &BTreeSet<usize>| -> Vec<usize> {
        let mut out = Vec::new();
        for vv in equiv_vals(v) {
            if let Some(cs) = consumers.get(&vv) {
                for &c in cs {
                    if !skip.contains(&c) {
                        out.push(c);
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    };
    let is_graph_output_with_aliases =
        |v: ValId| -> bool { equiv_vals(v).into_iter().any(|vv| graph_outputs.contains(&vv)) };
    let unwrap_back_reshapes =
        |start_val: ValId, skip: &BTreeSet<usize>| -> (ValId, Vec<usize>, Vec<ValId>) {
            let mut cur = origin_of(start_val);
            let mut extra_ops = Vec::new();
            let mut extra_vals = vec![cur];
            while let Some(&op_r) = producer.get(&cur) {
                if !in_range(op_r) || skip.contains(&op_r) || is_graph_output_with_aliases(cur) {
                    break;
                }
                let Some((nr, _, ins_r, _, _)) = get_compute(op_r) else {
                    break;
                };
                if !matches!(nr.op, OpKind::Reshape { .. })
                    || active_consumers_of(cur, skip).len() != 1
                {
                    break;
                }
                extra_ops.push(op_r);
                cur = origin_of(ins_r[0].0);
                extra_vals.push(cur);
            }
            (cur, extra_ops, extra_vals)
        };
    let unwrap_fwd_reshapes = |start_val: ValId,
                               skip: &BTreeSet<usize>|
     -> Option<(usize, Vec<usize>, Vec<ValId>)> {
        let mut cur = start_val;
        let mut extra_ops = Vec::new();
        let mut extra_vals = vec![cur];
        loop {
            let cs = active_consumers_of(cur, skip);
            if cs.len() != 1 || !in_range(cs[0]) {
                return None;
            }
            let c0 = cs[0];
            let (nc, _, _, outs_c, _) = get_compute(c0)?;
            if matches!(nc.op, OpKind::Reshape { .. })
                && !is_graph_output_with_aliases(outs_c[0].0)
            {
                extra_ops.push(c0);
                cur = outs_c[0].0;
                extra_vals.push(cur);
            } else {
                return Some((c0, extra_ops, extra_vals));
            }
        }
    };

    // Map each sibling-linear output origin to its owning sibling-linear anchor op index.
    let mut sib_owner_of_origin: BTreeMap<ValId, usize> = BTreeMap::new();
    for (&op_sib, sib) in &opt.fused_sibling_linear {
        for m in &sib.members {
            sib_owner_of_origin.insert(origin_of(m.out_val), op_sib);
        }
    }

    // Pass F_SSM_CONV: Fuse `Concat(hist, raw) [+ Slice(next_keep)] -> Permute([0,2,1]) ->
    // Conv2d(groups=C, K=[1,4], bias=None) -> [Permute([0,2,1])] -> Silu`.
    if f32_attn_cap > 0 {
        for op_conv in start_op..end_op {
            if all_skip_ops.contains(&op_conv) {
                continue;
            }
            let Some((n_conv, _, ins_conv, outs_conv, _)) = get_compute(op_conv) else {
                continue;
            };
            let OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel: [1, 4],
                stride: [1, 1],
                padding: [0, 0],
                groups,
                weight: conv_w,
                bias: None,
            } = &n_conv.op
            else {
                continue;
            };
            let c = *in_channels;
            if *groups != c || *out_channels != c || c < 128 || !c.is_multiple_of(128) {
                continue;
            }
            let requires_f32_conv_mirror = conv_w.encoding != WeightEncoding::F32;
            if requires_f32_conv_mirror && !can_have_f32_conv_mirror(conv_w) {
                continue;
            }
            let Some(cin_d) = graph.value_desc(ins_conv[0].0) else {
                continue;
            };
            if cin_d.shape.len() != 4
                || cin_d.shape[0] != 1
                || cin_d.shape[1] != c
                || cin_d.shape[2] != 1
                || cin_d.shape[3] < 4
                || !matches!(cin_d.dtype, DType::Bf16 | DType::Fp16 | DType::F32)
            {
                continue;
            }
            let seq_len = cin_d.shape[3] - 3;
            let chunk_max = seq_len.min(32);
            let hist_f32_b = ((3 * c * 4) as u64).next_multiple_of(256);
            let chunk_f32_b = ((chunk_max * c * 4) as u64).next_multiple_of(256);
            let req_attn = hist_f32_b.saturating_add(chunk_f32_b.saturating_mul(2));
            if req_attn > f32_attn_cap {
                continue;
            }
            let (conv_in_root, r_before_conv, _) =
                unwrap_back_reshapes(ins_conv[0].0, &all_skip_ops);
            let (pi_out_val, op_cast_in_opt, r_before_cast_in) = if let Some(&op_ci) =
                producer.get(&conv_in_root)
                && in_range(op_ci)
                && !all_skip_ops.contains(&op_ci)
                && !is_graph_output_with_aliases(conv_in_root)
                && let Some((n_ci, _, ins_ci, _, _)) = get_compute(op_ci)
                && matches!(n_ci.op, OpKind::Cast { .. })
                && active_consumers_of(conv_in_root, &all_skip_ops)
                    == [r_before_conv.last().copied().unwrap_or(op_conv)]
            {
                let (pi_r, r_pre, _) = unwrap_back_reshapes(ins_ci[0].0, &all_skip_ops);
                (pi_r, Some(op_ci), r_pre)
            } else {
                (conv_in_root, None, Vec::new())
            };
            let Some(&op_perm_in) = producer.get(&pi_out_val) else {
                continue;
            };
            if !in_range(op_perm_in) || all_skip_ops.contains(&op_perm_in) {
                continue;
            }
            let Some((n_pi, _, ins_pi, outs_pi, _)) = get_compute(op_perm_in) else {
                continue;
            };
            if !matches!(&n_pi.op, OpKind::Permute { dims } if dims.as_slice() == [0, 2, 1])
                || is_graph_output_with_aliases(outs_pi[0].0)
            {
                continue;
            }
            let Some((pi_target, _, _)) = unwrap_fwd_reshapes(outs_pi[0].0, &all_skip_ops) else {
                continue;
            };
            if pi_target != op_cast_in_opt.unwrap_or(op_conv) {
                continue;
            }
            let (cat_out_root, r_before_pi, _) = unwrap_back_reshapes(ins_pi[0].0, &all_skip_ops);
            let Some(&op_cat) = producer.get(&cat_out_root) else {
                continue;
            };
            if !in_range(op_cat) || all_skip_ops.contains(&op_cat) {
                continue;
            }
            let Some((n_cat, _, ins_cat, outs_cat, _)) = get_compute(op_cat) else {
                continue;
            };
            let OpKind::Concat {
                axis: cat_axis,
                update_in0_tail,
                has_snap_out,
            } = &n_cat.op
            else {
                continue;
            };
            let expected_cat_ins = if *has_snap_out { 3 } else { 2 };
            if ins_cat.len() != expected_cat_ins || is_graph_output_with_aliases(outs_cat[0].0) {
                continue;
            }
            let snap_out = if *has_snap_out {
                let (sv, ssl) = ins_cat[2];
                Some((sv, base.alias_slice.get(&sv).copied().unwrap_or(ssl)))
            } else {
                None
            };
            let (hist_in_val, hist_in_sl_raw) = ins_cat[0];
            let (raw_val, raw_sl_raw) = ins_cat[1];
            let (Some(hd), Some(rd)) = (graph.value_desc(hist_in_val), graph.value_desc(raw_val))
            else {
                continue;
            };
            if hd.dtype != rd.dtype
                || !matches!(rd.dtype, DType::Bf16 | DType::Fp16 | DType::F32)
                || hd.numel().ok() != Some(3 * c)
                || rd.numel().ok() != Some(seq_len * c)
            {
                continue;
            }
            let cat_cs = active_consumers_of(outs_cat[0].0, &all_skip_ops);
            let expected_cat_perm_cons = r_before_pi.last().copied().unwrap_or(op_perm_in);
            let (op_slice_next_opt, hist_out_slice) = if *update_in0_tail {
                if cat_cs != [expected_cat_perm_cons] {
                    continue;
                }
                let hist_other = active_consumers_of(hist_in_val, &all_skip_ops)
                    .into_iter()
                    .any(|cop| cop != op_cat);
                if hist_other {
                    continue;
                }
                (None, None)
            } else {
                if cat_cs.len() != 2 || !cat_cs.contains(&expected_cat_perm_cons) {
                    continue;
                }
                let op_sl = if cat_cs[0] == expected_cat_perm_cons {
                    cat_cs[1]
                } else {
                    cat_cs[0]
                };
                if !in_range(op_sl) || all_skip_ops.contains(&op_sl) {
                    continue;
                }
                let Some((n_sl, _, _, outs_sl, _)) = get_compute(op_sl) else {
                    continue;
                };
                let OpKind::Slice { axis, start, len } = &n_sl.op else {
                    continue;
                };
                if *axis != *cat_axis || *start != seq_len || *len != 3 {
                    continue;
                }
                (Some((op_sl, outs_sl[0].0)), Some(outs_sl[0].1))
            };
            let conv_out = outs_conv[0].0;
            if is_graph_output_with_aliases(conv_out) {
                continue;
            }
            let Some((mut c0, mut r_after_conv, _)) = unwrap_fwd_reshapes(conv_out, &all_skip_ops)
            else {
                continue;
            };
            let mut op_cast_out_opt = None;
            if let Some((nc0, _, _, outsc0, _)) = get_compute(c0)
                && matches!(nc0.op, OpKind::Cast { .. })
            {
                if is_graph_output_with_aliases(outsc0[0].0) {
                    continue;
                }
                let Some((next_c0, r_after_co, _)) =
                    unwrap_fwd_reshapes(outsc0[0].0, &all_skip_ops)
                else {
                    continue;
                };
                op_cast_out_opt = Some(c0);
                r_after_conv.extend_from_slice(&r_after_co);
                c0 = next_c0;
            }
            let (op_perm_out_opt, r_after_po, op_silu) = {
                let Some((nc0, _, _, outsc0, _)) = get_compute(c0) else {
                    continue;
                };
                if matches!(&nc0.op, OpKind::Permute { dims } if dims.as_slice() == [0, 2, 1]) {
                    if is_graph_output_with_aliases(outsc0[0].0) {
                        continue;
                    }
                    let Some((silu_i, r_po, _)) = unwrap_fwd_reshapes(outsc0[0].0, &all_skip_ops)
                    else {
                        continue;
                    };
                    (Some(c0), r_po, silu_i)
                } else {
                    (None, Vec::new(), c0)
                }
            };
            if all_skip_ops.contains(&op_silu) || op_silu <= op_conv || op_cat >= op_conv {
                continue;
            }
            let Some((n_silu, _, _, _, _)) = get_compute(op_silu) else {
                continue;
            };
            if !matches!(n_silu.op, OpKind::Elementwise(ElementwiseOp::Silu)) {
                continue;
            }
            let hist_in_sl = base
                .alias_slice
                .get(&hist_in_val)
                .copied()
                .unwrap_or(hist_in_sl_raw);
            let raw_sl = base.alias_slice.get(&raw_val).copied().unwrap_or(raw_sl_raw);
            let raw_sib_owner = sib_owner_of_origin.get(&origin_of(raw_val)).copied();
            let op_sl_idx = op_slice_next_opt.map(|(i, _)| i);
            let raw_read_late = reads_raw_while_writing(seq_len, rd.dtype);
            // The merged step writes the next history at `op_silu`, so its place has to be its own by then.
            if op_sl_idx.is_some_and(|op_sl| op_sl > op_silu)
                || raw_read_late && hist_out_slice.is_some_and(|next| overwrites_unread(next, raw_sl, false))
            {
                continue;
            }
            let mut internal_ops: Vec<usize> = vec![op_cat, op_perm_in, op_conv];
            internal_ops.extend_from_slice(&r_before_pi);
            internal_ops.extend_from_slice(&r_before_cast_in);
            internal_ops.extend_from_slice(&r_before_conv);
            internal_ops.extend_from_slice(&r_after_conv);
            internal_ops.extend_from_slice(&r_after_po);
            if let Some(op_ci) = op_cast_in_opt {
                internal_ops.push(op_ci);
            }
            if let Some(op_co) = op_cast_out_opt {
                internal_ops.push(op_co);
            }
            if let Some(op_po) = op_perm_out_opt {
                internal_ops.push(op_po);
            }
            if let Some(sl_i) = op_sl_idx {
                internal_ops.push(sl_i);
            }
            internal_ops.sort_unstable();
            internal_ops.dedup();
            // Reject if any internal op was already claimed by another decode fusion.
            if internal_ops.iter().any(|op| opt.skip_ops.contains(op)) {
                continue;
            }

            let mut requires_direct_inputs: Vec<ValId> = Vec::new();
            let mut depends_on_sibling_op: Option<usize> = None;
            let mut span_ok = true;
            let raw_until = op_silu + usize::from(raw_read_late);
            for mid in op_cat..raw_until {
                if internal_ops.contains(&mid) || base.skip_ops.contains(&mid) {
                    continue;
                }
                if opt.fused_sibling_linear.contains_key(&mid)
                    || opt.fused_ggml_swiglu.contains_key(&mid)
                {
                    span_ok = false;
                    break;
                }
                if slice_overlaps_op_writes(raw_sl, mid, &base.skip_ops) {
                    if let Some(sib_op) = raw_sib_owner {
                        depends_on_sibling_op = Some(sib_op);
                    } else if graph_inputs.contains(&raw_val) {
                        if !requires_direct_inputs.contains(&raw_val) {
                            requires_direct_inputs.push(raw_val);
                        }
                    } else {
                        span_ok = false;
                        break;
                    }
                }
                if slice_overlaps_op_writes(hist_in_sl, mid, &base.skip_ops) {
                    if graph_inputs.contains(&hist_in_val) {
                        if !requires_direct_inputs.contains(&hist_in_val) {
                            requires_direct_inputs.push(hist_in_val);
                        }
                    } else {
                        span_ok = false;
                        break;
                    }
                }
                if hist_out_slice
                    .is_some_and(|hos| slice_overlaps_op_writes(hos, mid, &base.skip_ops))
                {
                    span_ok = false;
                    break;
                }
            }
            if !span_ok {
                continue;
            }
            if let Some((_, sl_out_val)) = op_slice_next_opt {
                let early_read = active_consumers_of(sl_out_val, &all_skip_ops)
                    .into_iter()
                    .any(|cop| cop <= op_silu);
                if early_read {
                    continue;
                }
            }
            let skipped_ops: Vec<usize> = internal_ops
                .into_iter()
                .filter(|op| !base.skip_ops.contains(op))
                .collect();
            for &sk in &skipped_ops {
                record_decode_skip(&mut opt, &mut all_skip_ops, sk);
            }
            opt.fused_ssm_conv.insert(
                op_silu,
                FusedSsmConvPlan {
                    op_cat,
                    op_perm_in,
                    op_conv,
                    op_slice_next: op_sl_idx,
                    skipped_ops,
                    hist_in_val,
                    hist_in_slice: hist_in_sl,
                    hist_out_slice,
                    snap_out,
                    raw_val,
                    raw_slice: raw_sl,
                    conv_weight: conv_w.clone(),
                    conv_weight_slot: get_weight_slot(op_conv),
                    channels: c,
                    seq_len,
                    dtype: rd.dtype,
                    hist_tmp_attn_off: 0,
                    required_f32_attn_bytes: req_attn,
                    requires_f32_conv_mirror,
                    requires_direct_inputs,
                    depends_on_sibling_op,
                },
            );
        }
    }

    // Pass F_GDN_DECAY: Fuse HF `GdnDecayGate` OR GGUF `WeightConst(dt) + Add + Softplus +
    // WeightConst(ssm_a) + Mul` together with sibling `Sigmoid(beta_raw)`.
    if f32_attn_cap > 0 {
        let find_sibling_beta = |alpha_val: ValId,
                                 anchor_op: usize,
                                 alpha_shape: &[usize],
                                 alpha_dtype: DType,
                                 ignored_ops: &[usize],
                                 opt_ref: &DecodeFusionPlan,
                                 all_skip_ref: &BTreeSet<usize>|
         -> Option<(usize, ValId, ArenaSlice, ValId, ArenaSlice, Option<ValId>, Option<usize>)> {
            let alpha_prod = producer.get(&origin_of(alpha_val)).copied().unwrap_or(start_op);
            let search_start = alpha_prod.saturating_add(1).max(start_op);
            for cand in (search_start..anchor_op).rev() {
                if all_skip_ref.contains(&cand) || ignored_ops.contains(&cand) {
                    continue;
                }
                let Some((nc, _, insc, outsc, _)) = get_compute(cand) else {
                    continue;
                };
                if !matches!(nc.op, OpKind::Elementwise(ElementwiseOp::Sigmoid)) {
                    continue;
                }
                let (b_in, b_in_sl_raw) = insc[0];
                let (b_out, b_out_sl_raw) = outsc[0];
                if is_graph_output_with_aliases(b_out) {
                    continue;
                }
                let Some(bd) = graph.value_desc(b_in) else {
                    continue;
                };
                if bd.shape != alpha_shape || bd.dtype != alpha_dtype {
                    continue;
                }
                let b_cs = active_consumers_of(b_out, all_skip_ref);
                if b_cs.is_empty() || !b_cs.iter().all(|&c| c > anchor_op) {
                    continue;
                }
                let b_in_sl = base.alias_slice.get(&b_in).copied().unwrap_or(b_in_sl_raw);
                let b_out_sl = base.alias_slice.get(&b_out).copied().unwrap_or(b_out_sl_raw);
                let b_in_sib = sib_owner_of_origin.get(&origin_of(b_in)).copied();
                let mut req_dir: Option<ValId> = None;
                let mut dep_sib: Option<usize> = None;
                let mut safe = true;
                let until = anchor_op + usize::from(alpha_dtype == DType::F32);
                for mid in (cand + 1)..until {
                    if base.skip_ops.contains(&mid) || ignored_ops.contains(&mid) {
                        continue;
                    }
                    if opt_ref.fused_sibling_linear.contains_key(&mid)
                        || opt_ref.fused_ggml_swiglu.contains_key(&mid)
                    {
                        safe = false;
                        break;
                    }
                    if slice_overlaps_op_writes(b_in_sl, mid, &base.skip_ops) {
                        if let Some(sop) = b_in_sib {
                            dep_sib = Some(sop);
                        } else if graph_inputs.contains(&b_in) {
                            req_dir = Some(b_in);
                        } else {
                            safe = false;
                            break;
                        }
                    }
                    if slice_overlaps_op_writes(b_out_sl, mid, &base.skip_ops) {
                        safe = false;
                        break;
                    }
                }
                if safe {
                    return Some((cand, b_in, b_in_sl, b_out, b_out_sl, req_dir, dep_sib));
                }
            }
            None
        };

        let unwrap_weight_const = |val: ValId,
                                   expected_consumer: usize,
                                   skip: &BTreeSet<usize>|
         -> Option<(WeightRef, usize, Option<usize>)> {
            let root = origin_of(val);
            let op_p = *producer.get(&root)?;
            if !in_range(op_p) || skip.contains(&op_p) {
                return None;
            }
            let (np, _, insp, _, _) = get_compute(op_p)?;
            match &np.op {
                OpKind::WeightConst { weight } => Some((weight.clone(), op_p, None)),
                OpKind::Expand { .. } => {
                    if is_graph_output_with_aliases(root)
                        || active_consumers_of(root, skip) != [expected_consumer]
                    {
                        return None;
                    }
                    let w_root = origin_of(insp[0].0);
                    let op_w = *producer.get(&w_root)?;
                    if !in_range(op_w) || skip.contains(&op_w) {
                        return None;
                    }
                    let (nw, _, _, _, _) = get_compute(op_w)?;
                    let OpKind::WeightConst { weight } = &nw.op else {
                        return None;
                    };
                    if is_graph_output_with_aliases(w_root)
                        || active_consumers_of(w_root, skip) != [op_p]
                    {
                        return None;
                    }
                    Some((weight.clone(), op_w, Some(op_p)))
                }
                _ => None,
            }
        };

        for idx in start_op..end_op {
            if all_skip_ops.contains(&idx) {
                continue;
            }
            let Some((node, _, ins, outs, _)) = get_compute(idx) else {
                continue;
            };
            match &node.op {
                OpKind::GdnDecayGate {
                    num_v_heads,
                    a_log,
                    dt_bias,
                } => {
                    let (alpha_val, alpha_sl_raw) = ins[0];
                    let (gate_out_val, gate_out_sl_raw) = outs[0];
                    let Some(ad) = graph.value_desc(alpha_val) else {
                        continue;
                    };
                    let Ok(numel) = ad.numel() else { continue };
                    if *num_v_heads == 0 || !numel.is_multiple_of(*num_v_heads) {
                        continue;
                    }
                    let rows = numel / *num_v_heads;
                    let buf_b = ((numel * 4) as u64).next_multiple_of(256);
                    let req_attn = buf_b.saturating_mul(4);
                    if req_attn > f32_attn_cap {
                        continue;
                    }
                    let alpha_sl = base
                        .alias_slice
                        .get(&alpha_val)
                        .copied()
                        .unwrap_or(alpha_sl_raw);
                    let gate_out_sl = base
                        .alias_slice
                        .get(&gate_out_val)
                        .copied()
                        .unwrap_or(gate_out_sl_raw);
                    let beta_hit = find_sibling_beta(
                        alpha_val,
                        idx,
                        &ad.shape,
                        ad.dtype,
                        &[],
                        &opt,
                        &all_skip_ops,
                    );
                    if beta_hit.is_none() && rows != 1 {
                        continue;
                    }
                    let mut skipped_ops = Vec::new();
                    let mut requires_direct_inputs = Vec::new();
                    let mut depends_on_sibling_ops = Vec::new();
                    let (beta_in_val, beta_in_slice, beta_out_val, beta_out_slice) =
                        if let Some((op_b, bi, bisl, bo, bosl, req_dir, dep_sib)) = beta_hit {
                            if !base.skip_ops.contains(&op_b) {
                                skipped_ops.push(op_b);
                            }
                            record_decode_skip(&mut opt, &mut all_skip_ops, op_b);
                            if let Some(dv) = req_dir {
                                requires_direct_inputs.push(dv);
                            }
                            if let Some(sop) = dep_sib {
                                depends_on_sibling_ops.push(sop);
                            }
                            (Some(bi), Some(bisl), Some(bo), Some(bosl))
                        } else {
                            (None, None, None, None)
                        };
                    opt.fused_gdn_decay_beta.insert(
                        idx,
                        FusedGdnDecayBetaPlan {
                            skipped_ops,
                            alpha_val,
                            alpha_slice: alpha_sl,
                            gate_out_val,
                            gate_out_slice: gate_out_sl,
                            beta_in_val,
                            beta_in_slice,
                            beta_out_val,
                            beta_out_slice,
                            a_log: a_log.clone(),
                            a_log_slot: get_weight_slot(idx),
                            a_log_from_neg_ssm_a: false,
                            dt_bias: dt_bias.clone(),
                            dt_bias_slot: get_weight_slot(idx),
                            rows,
                            num_v_heads: *num_v_heads,
                            act_dtype: ad.dtype,
                            required_f32_attn_bytes: req_attn,
                            requires_direct_inputs,
                            depends_on_sibling_ops,
                        },
                    );
                }
                OpKind::Elementwise(ElementwiseOp::Mul) if ins.len() == 2 => {
                    let find_sp_and_a = |sp_cand: ValId,
                                         a_cand: ValId|
                     -> Option<(usize, WeightRef, usize, Option<usize>)> {
                        let sp_root = origin_of(sp_cand);
                        let op_sp = *producer.get(&sp_root)?;
                        if !in_range(op_sp)
                            || all_skip_ops.contains(&op_sp)
                            || is_graph_output_with_aliases(sp_root)
                            || active_consumers_of(sp_root, &all_skip_ops) != [idx]
                        {
                            return None;
                        }
                        let (n_sp, _, _, _, _) = get_compute(op_sp)?;
                        if !matches!(n_sp.op, OpKind::Elementwise(ElementwiseOp::Softplus)) {
                            return None;
                        }
                        let (a_w, op_aw, op_aexp) = unwrap_weight_const(a_cand, idx, &all_skip_ops)?;
                        if !can_have_gdn_a_log_mirror(&a_w) {
                            return None;
                        }
                        Some((op_sp, a_w, op_aw, op_aexp))
                    };
                    let Some((op_sp, ssm_a_w, op_aw, op_aexp)) =
                        find_sp_and_a(ins[1].0, ins[0].0)
                            .or_else(|| find_sp_and_a(ins[0].0, ins[1].0))
                    else {
                        continue;
                    };
                    let Some((_, _, ins_sp, _, _)) = get_compute(op_sp) else {
                        continue;
                    };
                    let add_root = origin_of(ins_sp[0].0);
                    let Some(&op_add) = producer.get(&add_root) else {
                        continue;
                    };
                    if !in_range(op_add)
                        || all_skip_ops.contains(&op_add)
                        || is_graph_output_with_aliases(add_root)
                        || active_consumers_of(add_root, &all_skip_ops) != [op_sp]
                    {
                        continue;
                    }
                    let Some((n_add, _, ins_add, _, _)) = get_compute(op_add) else {
                        continue;
                    };
                    if !matches!(n_add.op, OpKind::Elementwise(ElementwiseOp::Add))
                        || ins_add.len() != 2
                    {
                        continue;
                    }
                    let (alpha_val, alpha_sl_raw, dt_w, op_dtw, op_dtexp) =
                        if let Some((w, ow, oe)) =
                            unwrap_weight_const(ins_add[1].0, op_add, &all_skip_ops)
                        {
                            (ins_add[0].0, ins_add[0].1, w, ow, oe)
                        } else if let Some((w, ow, oe)) =
                            unwrap_weight_const(ins_add[0].0, op_add, &all_skip_ops)
                        {
                            (ins_add[1].0, ins_add[1].1, w, ow, oe)
                        } else {
                            continue;
                        };
                    if !matches!(
                        dt_w.encoding,
                        WeightEncoding::F32 | WeightEncoding::F16 | WeightEncoding::Bf16
                    ) {
                        continue;
                    }
                    let Some(ad) = graph.value_desc(alpha_val) else {
                        continue;
                    };
                    let Some(&hv) = ad.shape.last() else {
                        continue;
                    };
                    let Ok(numel) = ad.numel() else { continue };
                    let dt_eb = match dt_w.encoding {
                        WeightEncoding::F32 => 4u64,
                        WeightEncoding::F16 | WeightEncoding::Bf16 => 2u64,
                        _ => continue,
                    };
                    if hv == 0
                        || dt_w.bytes != (hv as u64) * dt_eb
                        || !matches!(ad.dtype, DType::Bf16 | DType::Fp16 | DType::F32)
                    {
                        continue;
                    }
                    let rows = numel / hv;
                    let buf_b = ((numel * 4) as u64).next_multiple_of(256);
                    let req_attn = buf_b.saturating_mul(4);
                    if req_attn > f32_attn_cap {
                        continue;
                    }
                    let alpha_sl = base
                        .alias_slice
                        .get(&alpha_val)
                        .copied()
                        .unwrap_or(alpha_sl_raw);
                    let gate_out_val = outs[0].0;
                    let gate_out_sl = base
                        .alias_slice
                        .get(&gate_out_val)
                        .copied()
                        .unwrap_or(outs[0].1);
                    let alpha_sib_owner = sib_owner_of_origin.get(&origin_of(alpha_val)).copied();
                    let mut decay_internal = vec![op_add, op_sp, op_aw, op_dtw];
                    if let Some(oe) = op_aexp {
                        decay_internal.push(oe);
                    }
                    if let Some(oe) = op_dtexp {
                        decay_internal.push(oe);
                    }
                    let mut depends_on_sibling_ops: Vec<usize> = Vec::new();
                    let mut requires_direct_inputs: Vec<ValId> = Vec::new();
                    let mut alpha_ok = true;
                    let until = idx + usize::from(ad.dtype == DType::F32);
                    for mid in (op_add + 1)..until {
                        if decay_internal.contains(&mid) || base.skip_ops.contains(&mid) {
                            continue;
                        }
                        if slice_overlaps_op_writes(alpha_sl, mid, &base.skip_ops) {
                            if let Some(sop) = alpha_sib_owner {
                                if !depends_on_sibling_ops.contains(&sop) {
                                    depends_on_sibling_ops.push(sop);
                                }
                            } else if graph_inputs.contains(&alpha_val) {
                                if !requires_direct_inputs.contains(&alpha_val) {
                                    requires_direct_inputs.push(alpha_val);
                                }
                            } else {
                                alpha_ok = false;
                                break;
                            }
                        }
                    }
                    if !alpha_ok {
                        continue;
                    }
                    let beta_hit = find_sibling_beta(
                        alpha_val,
                        idx,
                        &ad.shape,
                        ad.dtype,
                        &decay_internal,
                        &opt,
                        &all_skip_ops,
                    );
                    let mut to_skip: Vec<usize> = vec![op_add, op_sp];
                    if let Some(oe) = op_aexp {
                        to_skip.push(oe);
                    }
                    if let Some(oe) = op_dtexp {
                        to_skip.push(oe);
                    }
                    let (beta_in_val, beta_in_slice, beta_out_val, beta_out_slice) =
                        if let Some((op_b, bi, bisl, bo, bosl, req_dir, dep_sib)) = beta_hit {
                            to_skip.push(op_b);
                            if let Some(dv) = req_dir
                                && !requires_direct_inputs.contains(&dv)
                            {
                                requires_direct_inputs.push(dv);
                            }
                            if let Some(sop) = dep_sib
                                && !depends_on_sibling_ops.contains(&sop)
                            {
                                depends_on_sibling_ops.push(sop);
                            }
                            (Some(bi), Some(bisl), Some(bo), Some(bosl))
                        } else {
                            (None, None, None, None)
                        };
                    for &sk in &to_skip {
                        record_decode_skip(&mut opt, &mut all_skip_ops, sk);
                    }
                    if let Some((_, _, _, out_aw, _)) = get_compute(op_aw)
                        && !is_graph_output_with_aliases(out_aw[0].0)
                        && active_consumers_of(out_aw[0].0, &all_skip_ops)
                            .into_iter()
                            .all(|c| c == idx)
                    {
                        to_skip.push(op_aw);
                        record_decode_skip(&mut opt, &mut all_skip_ops, op_aw);
                    }
                    if let Some((_, _, _, out_dtw, _)) = get_compute(op_dtw)
                        && !is_graph_output_with_aliases(out_dtw[0].0)
                        && active_consumers_of(out_dtw[0].0, &all_skip_ops).is_empty()
                    {
                        to_skip.push(op_dtw);
                        record_decode_skip(&mut opt, &mut all_skip_ops, op_dtw);
                    }
                    to_skip.retain(|op| !base.skip_ops.contains(op));
                    to_skip.sort_unstable();
                    to_skip.dedup();
                    opt.fused_gdn_decay_beta.insert(
                        idx,
                        FusedGdnDecayBetaPlan {
                            skipped_ops: to_skip,
                            alpha_val,
                            alpha_slice: alpha_sl,
                            gate_out_val,
                            gate_out_slice: gate_out_sl,
                            beta_in_val,
                            beta_in_slice,
                            beta_out_val,
                            beta_out_slice,
                            a_log: ssm_a_w,
                            a_log_slot: get_weight_slot(op_aw),
                            a_log_from_neg_ssm_a: true,
                            dt_bias: dt_w,
                            dt_bias_slot: get_weight_slot(op_dtw),
                            rows,
                            num_v_heads: hv,
                            act_dtype: ad.dtype,
                            required_f32_attn_bytes: req_attn,
                            requires_direct_inputs,
                            depends_on_sibling_ops,
                        },
                    );
                }
                _ => {}
            }
        }
    }

    // Track intervals `[start_op, end_op]` where `f32_decode_scratch.lin` is live across sublayers
    // so Pass F6b never collides with F6a Full Attention or F_GDN_F32 GDN pipelines.
    let mut lin_used_spans: Vec<(usize, usize)> = Vec::new();
    let lin_span_free = |spans: &[(usize, usize)], s: usize, e: usize| -> bool {
        spans.iter().all(|&(a, b)| e <= a || s >= b)
    };

    // Pass F6a: Per-layer Full Attention (`Qwen3` standard AND `Qwen3.5` output-gated) in F32.
    if quant_scratch_bytes > 0 && f32_lin_cap > 0 && f32_attn_cap > 0 {
        let sib_ops: Vec<usize> = opt.fused_sibling_linear.keys().copied().collect();
        for op_qkv in sib_ops {
            let (q_lin, q_aliases, k_lin, k_aliases, v_lin, v_aliases, total_out) = {
                let sib = &opt.fused_sibling_linear[&op_qkv];
                if !sib.is_ggml || sib.members.len() != 3 {
                    continue;
                }
                (
                    sib.members[0].out_val,
                    sib.members[0].aliases.clone(),
                    sib.members[1].out_val,
                    sib.members[1].aliases.clone(),
                    sib.members[2].out_val,
                    sib.members[2].aliases.clone(),
                    sib.total_out,
                )
            };
            let req_lin = (total_out * 4) as u64;
            if req_lin > f32_lin_cap {
                continue;
            }
            let (Some(q_d), Some(k_d), Some(v_d)) = (
                graph.value_desc(q_lin),
                graph.value_desc(k_lin),
                graph.value_desc(v_lin),
            ) else {
                continue;
            };
            let (Ok(q_proj_dim), Ok(k_dim), Ok(v_dim)) = (q_d.numel(), k_d.numel(), v_d.numel())
            else {
                continue;
            };
            if q_proj_dim + k_dim + v_dim != total_out
                || !(q_proj_dim * 4).is_multiple_of(16)
                || !(k_dim * 4).is_multiple_of(16)
            {
                continue;
            }
            if is_graph_output_with_aliases(q_lin)
                || is_graph_output_with_aliases(k_lin)
                || is_graph_output_with_aliases(v_lin)
            {
                continue;
            }
            let q_cs = active_consumers_of(q_lin, &all_skip_ops);
            let k_cs = active_consumers_of(k_lin, &all_skip_ops);
            let v_cs = active_consumers_of(v_lin, &all_skip_ops);
            if k_cs.len() != 1 || v_cs.len() != 1 {
                continue;
            }
            let (op_kn, op_attn_v) = (k_cs[0], v_cs[0]);
            if !in_range(op_kn) || !in_range(op_attn_v) {
                continue;
            }
            let Some((n_kn, _, _, outs_kn, _)) = get_compute(op_kn) else {
                continue;
            };
            let OpKind::RmsNorm { weight: kw, .. } = &n_kn.op else {
                continue;
            };
            let mut req_f32_norms: Vec<WeightRef> = Vec::new();
            if let Some(w) = kw
                && weight_dense_dtype(w) != Some(DType::F32)
            {
                if !can_have_f32_norm_mirror(w) {
                    continue;
                }
                req_f32_norms.push(w.clone());
            }
            let kn_out = outs_kn[0].0;
            if is_graph_output_with_aliases(kn_out) {
                continue;
            }
            let kn_cs = active_consumers_of(kn_out, &all_skip_ops);
            if kn_cs.len() != 1 || !in_range(kn_cs[0]) {
                continue;
            }
            let op_kr = kn_cs[0];
            let Some((n_kr, _, _, outs_kr, _)) = get_compute(op_kr) else {
                continue;
            };
            if !matches!(n_kr.op, OpKind::RopePos { .. }) {
                continue;
            }
            let kr_out = outs_kr[0].0;
            if is_graph_output_with_aliases(kr_out)
                || active_consumers_of(kr_out, &all_skip_ops) != [op_attn_v]
            {
                continue;
            }
            let op_attn = op_attn_v;
            let Some((n_attn, _, ins_attn, outs_attn, _)) = get_compute(op_attn) else {
                continue;
            };
            let OpKind::KvAttention {
                heads,
                kv_heads,
                head_dim,
                sliding_window: None,
                has_prefix: true,
                has_new_kv: true,
                has_kv_len: true,
                scatter_into_prefix: true,
                ..
            } = &n_attn.op
            else {
                continue;
            };
            let Some(aq_d) = graph.value_desc(ins_attn[0].0) else {
                continue;
            };
            let Some(kp_d) = ins_attn.get(3).and_then(|(v, _)| graph.value_desc(*v)) else {
                continue;
            };
            let q_dim = *heads * *head_dim;
            if aq_d.shape != [1, 1, *heads, *head_dim]
                || !matches!(*head_dim, 64 | 128 | 256)
                || !matches!(aq_d.dtype, DType::Bf16 | DType::Fp16)
                || kp_d.shape.len() != 4
                || !kp_d.shape[1].is_multiple_of(128)
                || (*kv_heads * *head_dim) != k_dim
            {
                continue;
            }
            let y_val = outs_attn[0].0;
            if is_graph_output_with_aliases(y_val) {
                continue;
            }

            if q_proj_dim == q_dim && q_cs.len() == 1 {
                // Standard (ungated) Full Attention (`Qwen3`).
                let req_attn = (q_dim * 4) as u64;
                if req_attn > f32_attn_cap {
                    continue;
                }
                let op_qn = q_cs[0];
                if !in_range(op_qn) {
                    continue;
                }
                let Some((n_qn, _, _, outs_qn, _)) = get_compute(op_qn) else {
                    continue;
                };
                let OpKind::RmsNorm { weight: qw, .. } = &n_qn.op else {
                    continue;
                };
                if let Some(w) = qw
                    && weight_dense_dtype(w) != Some(DType::F32)
                {
                    if !can_have_f32_norm_mirror(w) {
                        continue;
                    }
                    req_f32_norms.push(w.clone());
                }
                let qn_out = outs_qn[0].0;
                if is_graph_output_with_aliases(qn_out) {
                    continue;
                }
                let qn_cs = active_consumers_of(qn_out, &all_skip_ops);
                if qn_cs.len() != 1 || !in_range(qn_cs[0]) {
                    continue;
                }
                let op_qr = qn_cs[0];
                let Some((n_qr, _, _, outs_qr, _)) = get_compute(op_qr) else {
                    continue;
                };
                if !matches!(n_qr.op, OpKind::RopePos { .. }) {
                    continue;
                }
                let qr_out = outs_qr[0].0;
                if is_graph_output_with_aliases(qr_out)
                    || active_consumers_of(qr_out, &all_skip_ops) != [op_attn]
                {
                    continue;
                }
                let y_cs = active_consumers_of(y_val, &all_skip_ops);
                if y_cs.len() != 1 {
                    continue;
                }
                let op_o = y_cs[0];
                if !in_range(op_o) || op_o <= op_attn {
                    continue;
                }
                let Some((n_o, k_o, _, _, _)) = get_compute(op_o) else {
                    continue;
                };
                if !matches!(
                    k_o,
                    "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q5_0_linear" | "cuda_backend::ggml_q5_1_linear" | "cuda_backend::ggml_q4k_linear" | "cuda_backend::ggml_q5k_linear" | "cuda_backend::ggml_q6k_linear"
                ) || !matches!(&n_o.op, OpKind::Linear { in_features, bias: None, .. } if *in_features == q_dim)
                {
                    continue;
                }
                if !(op_qkv < op_qn
                    && op_qn < op_qr
                    && op_qr < op_attn
                    && op_qkv < op_kn
                    && op_kn < op_kr
                    && op_kr < op_attn)
                {
                    continue;
                }
                if !lin_span_free(&lin_used_spans, op_qkv, op_attn) {
                    continue;
                }
                if let Some(sib) = opt.fused_sibling_linear.get_mut(&op_qkv) {
                    sib.keep_f32 = true;
                }
                let q_slot = F32DecodeSlot::Lin(0);
                let k_slot = F32DecodeSlot::Lin((q_dim * 4) as u64);
                let v_slot = F32DecodeSlot::Lin(((q_dim + k_dim) * 4) as u64);
                let mut slots: Vec<(ValId, F32DecodeSlot)> = Vec::new();
                for v in [q_lin, qn_out, qr_out].into_iter().chain(q_aliases) {
                    slots.push((v, q_slot));
                }
                for v in [k_lin, kn_out, kr_out].into_iter().chain(k_aliases) {
                    slots.push((v, k_slot));
                }
                for v in std::iter::once(v_lin).chain(v_aliases) {
                    slots.push((v, v_slot));
                }
                for v in equiv_vals(y_val) {
                    slots.push((v, F32DecodeSlot::Attn(0)));
                }
                for &(v, sl) in &slots {
                    f32_val_slot.insert(v, sl);
                    f32_full_attn_by_val.insert(v, op_qkv);
                }
                lin_used_spans.push((op_qkv, op_attn));
                opt.f32_full_attn.insert(
                    op_qkv,
                    F32FullAttnPlan {
                        op_qkv,
                        op_qn,
                        op_kn,
                        op_qr,
                        op_kr,
                        op_attn,
                        op_o,
                        gated: None,
                        required_f32_lin_bytes: req_lin,
                        required_f32_attn_bytes: req_attn,
                        required_f32_norm_weights: req_f32_norms,
                        f32_val_slots: slots,
                        lin_span: (op_qkv, op_attn),
                    },
                );
            } else if q_proj_dim == 2 * q_dim && q_cs.len() == 2 {
                // Output-gated Full Attention (`Qwen3.5`).
                let q_aligned = ((q_dim * 4) as u64).next_multiple_of(256);
                let req_attn = q_aligned.saturating_add((q_dim * 4) as u64);
                if req_attn > f32_attn_cap {
                    continue;
                }
                let (mut op_sq_opt, mut op_sg_opt) = (None, None);
                for &c_op in &q_cs {
                    if !in_range(c_op) {
                        continue;
                    }
                    if let Some((nc, _, _, outsc, _)) = get_compute(c_op)
                        && let OpKind::Slice {
                            axis: 3,
                            start,
                            len: 1,
                        } = &nc.op
                    {
                        if *start == 0 {
                            op_sq_opt = Some((c_op, outsc[0].0));
                        } else if *start == 1 {
                            op_sg_opt = Some((c_op, outsc[0].0));
                        }
                    }
                }
                let (Some((op_sq, q_raw)), Some((op_sg, gate_raw))) = (op_sq_opt, op_sg_opt) else {
                    continue;
                };
                if is_graph_output_with_aliases(q_raw) || is_graph_output_with_aliases(gate_raw) {
                    continue;
                }
                let qraw_cs = active_consumers_of(q_raw, &all_skip_ops);
                let graw_cs = active_consumers_of(gate_raw, &all_skip_ops);
                if qraw_cs.len() != 1 || graw_cs.len() != 1 {
                    continue;
                }
                let (op_qn, op_sig) = (qraw_cs[0], graw_cs[0]);
                if !in_range(op_qn) || !in_range(op_sig) || op_sq >= op_qn || op_sg >= op_attn {
                    continue;
                }
                let (Some((n_qn, _, _, outs_qn, _)), Some((n_sig, _, ins_sig, outs_sig, _))) =
                    (get_compute(op_qn), get_compute(op_sig))
                else {
                    continue;
                };
                let OpKind::RmsNorm { weight: qw, .. } = &n_qn.op else {
                    continue;
                };
                if let Some(w) = qw
                    && weight_dense_dtype(w) != Some(DType::F32)
                {
                    if !can_have_f32_norm_mirror(w) {
                        continue;
                    }
                    req_f32_norms.push(w.clone());
                }
                if !matches!(n_sig.op, OpKind::Elementwise(ElementwiseOp::Sigmoid)) {
                    continue;
                }
                let (qn_out, sig_out) = (outs_qn[0].0, outs_sig[0].0);
                if is_graph_output_with_aliases(qn_out) || is_graph_output_with_aliases(sig_out) {
                    continue;
                }
                let qn_cs = active_consumers_of(qn_out, &all_skip_ops);
                if qn_cs.len() != 1 || !in_range(qn_cs[0]) {
                    continue;
                }
                let op_qr = qn_cs[0];
                let Some((n_qr, _, _, outs_qr, _)) = get_compute(op_qr) else {
                    continue;
                };
                if !matches!(n_qr.op, OpKind::RopePos { .. }) {
                    continue;
                }
                let qr_out = outs_qr[0].0;
                if is_graph_output_with_aliases(qr_out)
                    || active_consumers_of(qr_out, &all_skip_ops) != [op_attn]
                {
                    continue;
                }
                let y_cs = active_consumers_of(y_val, &all_skip_ops);
                let sig_cs = active_consumers_of(sig_out, &all_skip_ops);
                if y_cs.len() != 1 || sig_cs != y_cs {
                    continue;
                }
                let op_mul = y_cs[0];
                if !in_range(op_mul) || op_mul <= op_attn || op_sig >= op_mul {
                    continue;
                }
                let Some((n_mul, _, ins_mul, outs_mul, _)) = get_compute(op_mul) else {
                    continue;
                };
                if !matches!(n_mul.op, OpKind::Elementwise(ElementwiseOp::Mul))
                    || ins_mul.len() != 2
                {
                    continue;
                }
                let gated_y = outs_mul[0].0;
                if is_graph_output_with_aliases(gated_y) {
                    continue;
                }
                let gy_cs = active_consumers_of(gated_y, &all_skip_ops);
                if gy_cs.len() != 1 || !in_range(gy_cs[0]) || gy_cs[0] <= op_mul {
                    continue;
                }
                let op_o = gy_cs[0];
                let Some((n_o, k_o, _, _, _)) = get_compute(op_o) else {
                    continue;
                };
                if !matches!(
                    k_o,
                    "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q5_0_linear" | "cuda_backend::ggml_q5_1_linear" | "cuda_backend::ggml_q4k_linear" | "cuda_backend::ggml_q5k_linear" | "cuda_backend::ggml_q6k_linear"
                ) || !matches!(&n_o.op, OpKind::Linear { in_features, bias: None, .. } if *in_features == q_dim)
                {
                    continue;
                }
                if !(op_qkv < op_sq
                    && op_qkv < op_sg
                    && op_sq < op_qn
                    && op_qn < op_qr
                    && op_qr < op_attn
                    && op_qkv < op_kn
                    && op_kn < op_kr
                    && op_kr < op_attn)
                {
                    continue;
                }
                if !lin_span_free(&lin_used_spans, op_qkv, op_o) {
                    continue;
                }
                if let Some(sib) = opt.fused_sibling_linear.get_mut(&op_qkv) {
                    sib.keep_f32 = true;
                }
                let qg_slot = F32DecodeSlot::Lin(0);
                let k_slot = F32DecodeSlot::Lin((2 * q_dim * 4) as u64);
                let v_slot = F32DecodeSlot::Lin(((2 * q_dim + k_dim) * 4) as u64);
                let q_slot = F32DecodeSlot::Attn(0);
                let g_slot = F32DecodeSlot::Attn(q_aligned);
                let mut slots: Vec<(ValId, F32DecodeSlot)> = Vec::new();
                for v in std::iter::once(q_lin).chain(q_aliases) {
                    slots.push((v, qg_slot));
                }
                for v in [k_lin, kn_out, kr_out].into_iter().chain(k_aliases) {
                    slots.push((v, k_slot));
                }
                for v in std::iter::once(v_lin).chain(v_aliases) {
                    slots.push((v, v_slot));
                }
                for v in equiv_vals(q_raw)
                    .into_iter()
                    .chain(equiv_vals(qn_out))
                    .chain(equiv_vals(qr_out))
                {
                    slots.push((v, q_slot));
                }
                for v in equiv_vals(gate_raw) {
                    slots.push((v, g_slot));
                }
                for v in equiv_vals(y_val).into_iter().chain(equiv_vals(gated_y)) {
                    slots.push((v, F32DecodeSlot::Lin(0)));
                }
                for &(v, sl) in &slots {
                    f32_val_slot.insert(v, sl);
                    f32_full_attn_by_val.insert(v, op_qkv);
                }
                record_decode_skip(&mut opt, &mut all_skip_ops, op_sig);
                f32_full_attn_by_skip_op.insert(op_sig, op_qkv);
                lin_used_spans.push((op_qkv, op_o));
                let gate_plan = FusedSigmoidGatePlan {
                    op_sig,
                    y_val,
                    y_slice: outs_attn[0].1,
                    gate_val: ins_sig[0].0,
                    gate_slice: ins_sig[0].1,
                    numel: q_dim,
                };
                opt.f32_full_attn.insert(
                    op_qkv,
                    F32FullAttnPlan {
                        op_qkv,
                        op_qn,
                        op_kn,
                        op_qr,
                        op_kr,
                        op_attn,
                        op_o,
                        gated: Some(F32GatedAttnSpec {
                            op_sq,
                            op_sg,
                            op_sig,
                            op_mul,
                            gate_plan,
                        }),
                        required_f32_lin_bytes: req_lin,
                        required_f32_attn_bytes: req_attn,
                        required_f32_norm_weights: req_f32_norms,
                        f32_val_slots: slots,
                        lin_span: (op_qkv, op_o),
                    },
                );
            }
        }
    }

    // Pass F_GDN_F32: End-to-end F32 GatedDeltaNet pipeline of a step of one to eight tokens.
    if f32_lin_cap > 0 && f32_attn_cap > 0 {
        let unwrap_gdn_weight_const = |val: ValId,
                                       expected_consumer: usize,
                                       skip: &BTreeSet<usize>|
         -> Option<(WeightRef, usize, Vec<usize>, bool)> {
            let (root, mut extra_r, _) = unwrap_back_reshapes(val, skip);
            let op_p = *producer.get(&root)?;
            if !in_range(op_p) || skip.contains(&op_p) {
                return None;
            }
            let (np, _, insp, _, _) = get_compute(op_p)?;
            match &np.op {
                OpKind::WeightConst { weight } => {
                    let wc_cons = extra_r.last().copied().unwrap_or(expected_consumer);
                    let can_skip_wc = !is_graph_output_with_aliases(root)
                        && active_consumers_of(root, skip) == [wc_cons];
                    Some((weight.clone(), op_p, extra_r, can_skip_wc))
                }
                OpKind::Expand { .. } => {
                    let exp_cons = extra_r.last().copied().unwrap_or(expected_consumer);
                    if is_graph_output_with_aliases(root)
                        || active_consumers_of(root, skip) != [exp_cons]
                    {
                        return None;
                    }
                    let (w_root, w_r, _) = unwrap_back_reshapes(insp[0].0, skip);
                    let op_w = *producer.get(&w_root)?;
                    if !in_range(op_w) || skip.contains(&op_w) {
                        return None;
                    }
                    let (nw, _, _, _, _) = get_compute(op_w)?;
                    let OpKind::WeightConst { weight } = &nw.op else {
                        return None;
                    };
                    let w_cons = w_r.last().copied().unwrap_or(op_p);
                    if is_graph_output_with_aliases(w_root)
                        || active_consumers_of(w_root, skip) != [w_cons]
                    {
                        return None;
                    }
                    extra_r.push(op_p);
                    extra_r.extend_from_slice(&w_r);
                    Some((weight.clone(), op_w, extra_r, true))
                }
                _ => None,
            }
        };

        for op_gdn in start_op..end_op {
            if all_skip_ops.contains(&op_gdn) {
                continue;
            }
            let Some((n_gdn, _, ins_gdn, outs_gdn, _)) = get_compute(op_gdn) else {
                continue;
            };
            let OpKind::DeltaNet {
                num_k_heads,
                num_v_heads,
                head_dim,
                has_state_in: true,
                ..
            } = &n_gdn.op
            else {
                continue;
            };
            if ins_gdn.len() < 6 {
                continue;
            }
            let Some(vd) = graph.value_desc(ins_gdn[2].0) else {
                continue;
            };
            let (hv, d) = (*num_v_heads, *head_dim);
            let [1, rows, v_heads, v_dim] = vd.shape[..] else {
                continue;
            };
            if !(1..=GGML_MMVQ_MAX_BATCH_SIZE).contains(&rows)
                || (v_heads, v_dim) != (hv, d)
                || d == 0
                || hv == 0
            {
                continue;
            }
            let infer_rep_hk = |val: ValId| -> Option<usize> {
                let (root, _, _) = unwrap_back_reshapes(val, &all_skip_ops);
                let op_p = *producer.get(&root)?;
                if !in_range(op_p) || all_skip_ops.contains(&op_p) {
                    return None;
                }
                let (np, _, _, _, _) = get_compute(op_p)?;
                if let OpKind::Expand { target_shape } = &np.op
                    && target_shape.len() == 3
                    && target_shape[2] == d
                    && target_shape[0] > 0
                    && target_shape[1] > 1
                    && target_shape[0].saturating_mul(target_shape[1]) == hv
                {
                    Some(target_shape[0])
                } else {
                    None
                }
            };
            let hk = match (infer_rep_hk(ins_gdn[0].0), infer_rep_hk(ins_gdn[1].0)) {
                (Some(hq), Some(hk_)) if hq == hk_ => hq,
                _ => *num_k_heads,
            };
            if hk == 0 || hv < hk || !hv.is_multiple_of(hk) {
                continue;
            }
            let key_dim = hk * d;
            let val_dim = hv * d;
            let qkv_dim = 2 * key_dim + val_dim;
            let layout = GdnF32Layout::new(hk, hv, d, rows);
            if layout.lin_bytes > f32_lin_cap || layout.attn_bytes > f32_attn_cap {
                continue;
            }
            let q_unit = if rows == 1 { 0 } else { layout.unit };
            let k_unit = q_unit + (key_dim * 4) as u64;
            let mut gdn_extra_skips: Vec<usize> = Vec::new();
            let mut gdn_extra_slots: Vec<(ValId, F32DecodeSlot)> = Vec::new();

            // 1. Optional HF `repeat_interleave` (`Expand([hk, 1, d] -> [hk, hv/hk, d])`) on Q/K.
            let unwrap_rep = |val: ValId,
                              skips: &mut Vec<usize>,
                              slots: &mut Vec<(ValId, F32DecodeSlot)>,
                              rep_slot: F32DecodeSlot,
                              norm_slot: F32DecodeSlot|
             -> Option<(Option<(usize, ValId)>, ValId, usize)> {
                let (root, r_ops, r_vals) = unwrap_back_reshapes(val, &all_skip_ops);
                let op_p = *producer.get(&root)?;
                if !in_range(op_p) || all_skip_ops.contains(&op_p) {
                    return None;
                }
                let (np, _, insp, _, _) = get_compute(op_p)?;
                if let OpKind::Expand { target_shape } = &np.op
                    && hv > hk
                    && target_shape.as_slice() == [hk, hv / hk, d]
                {
                    let exp_cons = r_ops.last().copied().unwrap_or(op_gdn);
                    if is_graph_output_with_aliases(root)
                        || active_consumers_of(root, &all_skip_ops) != [exp_cons]
                    {
                        return None;
                    }
                    skips.extend_from_slice(&r_ops);
                    for &rv in &r_vals {
                        slots.push((rv, rep_slot));
                    }
                    let (in_root, in_r_ops, in_r_vals) =
                        unwrap_back_reshapes(insp[0].0, &all_skip_ops);
                    skips.extend_from_slice(&in_r_ops);
                    for &rv in &in_r_vals {
                        slots.push((rv, norm_slot));
                    }
                    Some((
                        Some((op_p, root)),
                        in_root,
                        in_r_ops.last().copied().unwrap_or(op_p),
                    ))
                } else {
                    skips.extend_from_slice(&r_ops);
                    for &rv in &r_vals {
                        slots.push((rv, norm_slot));
                    }
                    Some((None, root, r_ops.last().copied().unwrap_or(op_gdn)))
                }
            };
            let (
                Some((q_rep_opt, q_norm_in, q_exp_cons)),
                Some((k_rep_opt, k_norm_in, k_exp_cons)),
            ) = (
                unwrap_rep(
                    ins_gdn[0].0,
                    &mut gdn_extra_skips,
                    &mut gdn_extra_slots,
                    F32DecodeSlot::Attn(layout.unit),
                    F32DecodeSlot::Attn(q_unit),
                ),
                unwrap_rep(
                    ins_gdn[1].0,
                    &mut gdn_extra_skips,
                    &mut gdn_extra_slots,
                    F32DecodeSlot::Attn(layout.k_rep),
                    F32DecodeSlot::Attn(k_unit),
                ),
            )
            else {
                continue;
            };

            // 2. Match `Scale(RmsNorm(q_heads, eps/d), 1/sqrt(d))` & same for `k_heads`.
            let match_qk_l2 = |sc_root: ValId,
                               expected_cons: usize|
             -> Option<(usize, usize, ValId, ValId, f32, Vec<usize>)> {
                let op_sc = *producer.get(&sc_root)?;
                if !in_range(op_sc)
                    || all_skip_ops.contains(&op_sc)
                    || is_graph_output_with_aliases(sc_root)
                    || active_consumers_of(sc_root, &all_skip_ops) != [expected_cons]
                {
                    return None;
                }
                let (n_sc, _, ins_sc, _, _) = get_compute(op_sc)?;
                let OpKind::Elementwise(ElementwiseOp::Scale(scale_v)) = &n_sc.op else {
                    return None;
                };
                if (scale_v.to_f32() - 1.0_f32 / (d as f32).sqrt()).abs() > 1e-5 {
                    return None;
                }
                let (rms_root, r_mid, _) = unwrap_back_reshapes(ins_sc[0].0, &all_skip_ops);
                let op_rms = *producer.get(&rms_root)?;
                let rms_cons = r_mid.last().copied().unwrap_or(op_sc);
                if !in_range(op_rms)
                    || all_skip_ops.contains(&op_rms)
                    || is_graph_output_with_aliases(rms_root)
                    || active_consumers_of(rms_root, &all_skip_ops) != [rms_cons]
                {
                    return None;
                }
                let (n_rms, _, ins_rms, _, _) = get_compute(op_rms)?;
                let OpKind::RmsNorm {
                    eps,
                    weight: None,
                    zero_centered: false,
                } = &n_rms.op
                else {
                    return None;
                };
                Some((op_rms, op_sc, ins_rms[0].0, sc_root, eps.to_f32(), r_mid))
            };
            let (
                Some((op_q_rms, op_q_sc, q_heads_in, q_norm_root, eps_q, r_q_mid)),
                Some((op_k_rms, op_k_sc, k_heads_in, k_norm_root, eps_k, r_k_mid)),
            ) = (
                match_qk_l2(q_norm_in, q_exp_cons),
                match_qk_l2(k_norm_in, k_exp_cons),
            )
            else {
                continue;
            };
            gdn_extra_skips.extend_from_slice(&r_q_mid);
            gdn_extra_skips.extend_from_slice(&r_k_mid);
            if (eps_q - eps_k).abs() > 1e-12 {
                continue;
            }
            let eps_l2 = (eps_q * (d as f32)).sqrt().max(1e-12);
            let l2_anchor = op_q_sc.max(op_k_sc);
            if l2_anchor >= op_gdn
                || q_rep_opt.is_some_and(|(op, _)| l2_anchor >= op)
                || k_rep_opt.is_some_and(|(op, _)| l2_anchor >= op)
            {
                continue;
            }

            // 3. Trace `(q_heads_in, k_heads_in, v_heads)` back to `Slice`s of `conv_act`.
            let match_conv_slice = |val: ValId,
                                    exp_start: usize,
                                    exp_len: usize|
             -> Option<(usize, ValId, ValId, Vec<usize>, Vec<ValId>)> {
                let (sl_root, r_ops, r_vals) = unwrap_back_reshapes(val, &all_skip_ops);
                let op_sl = *producer.get(&sl_root)?;
                if !in_range(op_sl)
                    || opt.skip_ops.contains(&op_sl)
                    || is_graph_output_with_aliases(sl_root)
                {
                    return None;
                }
                let (n_sl, _, ins_sl, _, _) = get_compute(op_sl)?;
                let OpKind::Slice {
                    axis: 2,
                    start,
                    len,
                } = &n_sl.op
                else {
                    return None;
                };
                if *start != exp_start || *len != exp_len {
                    return None;
                }
                let (conv_root, _, _) = unwrap_back_reshapes(ins_sl[0].0, &all_skip_ops);
                Some((op_sl, sl_root, conv_root, r_ops, r_vals))
            };
            let (
                Some((op_sq, q_flat_root, conv_q, r_sq, rv_sq)),
                Some((op_sk, k_flat_root, conv_k, r_sk, rv_sk)),
                Some((op_sv, v_flat_root, conv_v, r_sv, rv_sv)),
            ) = (
                match_conv_slice(q_heads_in, 0, key_dim),
                match_conv_slice(k_heads_in, key_dim, key_dim),
                match_conv_slice(ins_gdn[2].0, 2 * key_dim, val_dim),
            )
            else {
                continue;
            };
            gdn_extra_skips.extend_from_slice(&r_sq);
            gdn_extra_skips.extend_from_slice(&r_sk);
            gdn_extra_skips.extend_from_slice(&r_sv);
            for &rv in &rv_sq {
                gdn_extra_slots.push((rv, F32DecodeSlot::Attn(0)));
            }
            for &rv in &rv_sk {
                gdn_extra_slots.push((rv, F32DecodeSlot::Attn((key_dim * 4) as u64)));
            }
            for &rv in &rv_sv {
                gdn_extra_slots.push((rv, F32DecodeSlot::Attn((2 * key_dim * 4) as u64)));
            }
            if conv_q != conv_k || conv_q != conv_v || is_graph_output_with_aliases(conv_q) {
                continue;
            }
            let Some(&op_conv_silu) = producer.get(&conv_q) else {
                continue;
            };
            let Some(conv_plan_ro) = opt.fused_ssm_conv.get(&op_conv_silu) else {
                continue;
            };
            let mut conv_cuts = [op_sq, op_sk, op_sv];
            conv_cuts.sort_unstable();
            if conv_plan_ro.seq_len != rows
                || conv_plan_ro.channels != qkv_dim
                || active_consumers_of(conv_q, &reshape_aliases.ops) != conv_cuts
            {
                continue;
            }
            let raw_val = conv_plan_ro.raw_val;

            // 4. Match `gate_3d` and `beta_3d` to `op_decay` in `opt.fused_gdn_decay_beta`.
            let (gate_root, r_gate, rv_gate) = unwrap_back_reshapes(ins_gdn[3].0, &all_skip_ops);
            let (beta_root, r_beta, rv_beta) = unwrap_back_reshapes(ins_gdn[4].0, &all_skip_ops);
            let Some(&op_decay) = producer.get(&gate_root) else {
                continue;
            };
            let Some(dec_plan_ro) = opt.fused_gdn_decay_beta.get(&op_decay) else {
                continue;
            };
            let gate_cons = r_gate.last().copied().unwrap_or(op_gdn);
            let beta_cons = r_beta.last().copied().unwrap_or(op_gdn);
            if dec_plan_ro.rows != rows
                || dec_plan_ro.num_v_heads != hv
                || dec_plan_ro.beta_out_val.map(origin_of) != Some(beta_root)
                || is_graph_output_with_aliases(gate_root)
                || is_graph_output_with_aliases(beta_root)
                || active_consumers_of(gate_root, &all_skip_ops) != [gate_cons]
                || active_consumers_of(beta_root, &all_skip_ops) != [beta_cons]
            {
                continue;
            }
            gdn_extra_skips.extend_from_slice(&r_gate);
            gdn_extra_skips.extend_from_slice(&r_beta);
            for &rv in &rv_gate {
                gdn_extra_slots.push((rv, F32DecodeSlot::Attn(layout.gate)));
            }
            for &rv in &rv_beta {
                gdn_extra_slots.push((rv, F32DecodeSlot::Attn(layout.beta)));
            }
            let alpha_val = dec_plan_ro.alpha_val;
            let Some(beta_in_val) = dec_plan_ro.beta_in_val else {
                continue;
            };

            // 5. Match `y -> ssm_norm (weighted OR unweighted*WeightConst) -> mul(., silu(z) OR sigmoid(z)) -> ssm_out`.
            let y_val = outs_gdn[0].0;
            if is_graph_output_with_aliases(y_val) {
                continue;
            }
            let Some((op_ynorm, r_after_y, _)) = unwrap_fwd_reshapes(y_val, &all_skip_ops) else {
                continue;
            };
            gdn_extra_skips.extend_from_slice(&r_after_y);
            let Some((n_yn, _, _, outs_yn, _)) = get_compute(op_ynorm) else {
                continue;
            };
            let OpKind::RmsNorm {
                eps: y_eps,
                weight: y_w_opt,
                zero_centered: false,
            } = &n_yn.op
            else {
                continue;
            };
            let yn_out = outs_yn[0].0;
            if is_graph_output_with_aliases(yn_out) {
                continue;
            }
            let Some((yn_next, r_after_yn, _)) = unwrap_fwd_reshapes(yn_out, &all_skip_ops) else {
                continue;
            };
            gdn_extra_skips.extend_from_slice(&r_after_yn);
            let (y_norm_final_val, ssm_norm_w, ssm_norm_slot, op_ymul, extra_skip_ops) =
                if let Some(w) = y_w_opt {
                    if !matches!(
                        w.encoding,
                        WeightEncoding::F32 | WeightEncoding::Bf16 | WeightEncoding::F16
                    ) {
                        continue;
                    }
                    (
                        yn_out,
                        w.clone(),
                        get_weight_slot(op_ynorm),
                        yn_next,
                        Vec::new(),
                    )
                } else {
                    let op_wmul = yn_next;
                    let Some((n_wm, _, ins_wm, outs_wm, _)) = get_compute(op_wmul) else {
                        continue;
                    };
                    if !matches!(n_wm.op, OpKind::Elementwise(ElementwiseOp::Mul))
                        || ins_wm.len() != 2
                        || is_graph_output_with_aliases(outs_wm[0].0)
                    {
                        continue;
                    }
                    let (wm0_r, _, _) = unwrap_back_reshapes(ins_wm[0].0, &all_skip_ops);
                    let (wm1_r, _, _) = unwrap_back_reshapes(ins_wm[1].0, &all_skip_ops);
                    let other_w_in = if wm0_r == origin_of(yn_out) {
                        ins_wm[1].0
                    } else if wm1_r == origin_of(yn_out) {
                        ins_wm[0].0
                    } else {
                        continue;
                    };
                    let Some((w, op_nw, op_wextra, can_skip_nw)) =
                        unwrap_gdn_weight_const(other_w_in, op_wmul, &all_skip_ops)
                    else {
                        continue;
                    };
                    if !matches!(
                        w.encoding,
                        WeightEncoding::F32 | WeightEncoding::Bf16 | WeightEncoding::F16
                    ) {
                        continue;
                    }
                    let Some((ym_op, r_after_wm, _)) =
                        unwrap_fwd_reshapes(outs_wm[0].0, &all_skip_ops)
                    else {
                        continue;
                    };
                    let mut ex = vec![op_wmul];
                    if can_skip_nw {
                        ex.push(op_nw);
                    }
                    ex.extend_from_slice(&op_wextra);
                    ex.extend_from_slice(&r_after_wm);
                    (outs_wm[0].0, w, get_weight_slot(op_nw), ym_op, ex)
                };
            let Some((n_ym, _, ins_ym, outs_ym, _)) = get_compute(op_ymul) else {
                continue;
            };
            if !matches!(n_ym.op, OpKind::Elementwise(ElementwiseOp::Mul))
                || ins_ym.len() != 2
                || is_graph_output_with_aliases(outs_ym[0].0)
            {
                continue;
            }
            let (ym0_r, _, _) = unwrap_back_reshapes(ins_ym[0].0, &all_skip_ops);
            let (ym1_r, _, _) = unwrap_back_reshapes(ins_ym[1].0, &all_skip_ops);
            let z_silu_in = if ym0_r == origin_of(y_norm_final_val) {
                ins_ym[1].0
            } else if ym1_r == origin_of(y_norm_final_val) {
                ins_ym[0].0
            } else {
                continue;
            };
            let (z_silu_root, r_z_silu, _) = unwrap_back_reshapes(z_silu_in, &all_skip_ops);
            let Some(&op_z_silu) = producer.get(&z_silu_root) else {
                continue;
            };
            let zs_cons = r_z_silu.last().copied().unwrap_or(op_ymul);
            if !in_range(op_z_silu)
                || all_skip_ops.contains(&op_z_silu)
                || is_graph_output_with_aliases(z_silu_root)
                || active_consumers_of(z_silu_root, &all_skip_ops) != [zs_cons]
            {
                continue;
            }
            gdn_extra_skips.extend_from_slice(&r_z_silu);
            let Some((n_zs, _, ins_zs, _, _)) = get_compute(op_z_silu) else {
                continue;
            };
            let OpKind::Elementwise(gate @ (ElementwiseOp::Silu | ElementwiseOp::Sigmoid)) =
                &n_zs.op
            else {
                continue;
            };
            let (z_val, r_z, rv_z) = unwrap_back_reshapes(ins_zs[0].0, &all_skip_ops);
            gdn_extra_skips.extend_from_slice(&r_z);
            for &rv in &rv_z {
                gdn_extra_slots.push((rv, F32DecodeSlot::Lin(layout.z)));
            }
            let gated_val = outs_ym[0].0;
            let Some((op_ssm_out, r_after_gated, rv_after_gated)) =
                unwrap_fwd_reshapes(gated_val, &all_skip_ops)
            else {
                continue;
            };
            if op_ssm_out <= op_ymul {
                continue;
            }
            let Some((n_so, k_so, _, _, _)) = get_compute(op_ssm_out) else {
                continue;
            };
            if !matches!(&n_so.op, OpKind::Linear { in_features, bias: None, .. } if *in_features == val_dim)
            {
                continue;
            }
            let ssm_out_is_ggml = matches!(
                k_so,
                "cuda_backend::ggml_q8_0_linear"
                    | "cuda_backend::ggml_q5_0_linear"
                    | "cuda_backend::ggml_q5_1_linear"
                    | "cuda_backend::ggml_q4k_linear"
                    | "cuda_backend::ggml_q5k_linear"
                    | "cuda_backend::ggml_q6k_linear"
            );
            let ssm_out_is_cublas = matches!(k_so, "cublaslt_matmul_bf16" | "cublaslt_matmul_f16");
            if !ssm_out_is_ggml && !ssm_out_is_cublas {
                continue;
            }
            let Some(gated_d) = graph.value_desc(gated_val) else {
                continue;
            };

            // 6. Match what `raw, z, beta_in, alpha` come from: a slab of sibling `Linear`s that has all
            //    four or the first two, or GGML `Linear`s, each read whole or cut into two of them.
            let raw_root = origin_of(raw_val);
            let z_root = origin_of(z_val);
            let beta_in_root = origin_of(beta_in_val);
            let alpha_root = origin_of(alpha_val);
            let projected =
                |parts: &[(ValId, usize, &[usize])]| -> Option<(usize, ValId, Vec<usize>)> {
                    let mut wide = parts[0].0;
                    let mut cuts = Vec::new();
                    let mut at = 0;
                    for &(root, width, readers) in parts {
                        let read_by = active_consumers_of(root, &reshape_aliases.ops);
                        if is_graph_output_with_aliases(root)
                            || read_by.is_empty()
                            || !read_by.iter().all(|op| readers.contains(op))
                        {
                            return None;
                        }
                        if parts.len() > 1 {
                            let op = *producer.get(&root)?;
                            let (node, _, ins, _, _) = get_compute(op)?;
                            let rank = graph.value_desc(ins[0].0)?.shape.len();
                            let from = origin_of(ins[0].0);
                            if !in_range(op)
                                || !matches!(node.op, OpKind::Slice { axis, start, len }
                                if axis + 1 == rank && start == at && len == width)
                                || (at > 0 && from != wide)
                            {
                                return None;
                            }
                            wide = from;
                            cuts.push(op);
                        }
                        at += width;
                    }
                    let op_lin = *producer.get(&wide)?;
                    if !in_range(op_lin)
                        || all_skip_ops.contains(&op_lin)
                        || opt.fused_sibling_linear.contains_key(&op_lin)
                    {
                        return None;
                    }
                    if !cuts.is_empty() {
                        let mut read_by = cuts.clone();
                        read_by.sort_unstable();
                        if is_graph_output_with_aliases(wide)
                            || active_consumers_of(wide, &reshape_aliases.ops) != read_by
                        {
                            return None;
                        }
                    }
                    let (node, _, ins, _, _) = get_compute(op_lin)?;
                    let OpKind::Linear {
                        in_features,
                        out_features,
                        weight,
                        bias: None,
                    } = &node.op
                    else {
                        return None;
                    };
                    (weight.encoding.is_ggml()
                        && *out_features == at
                        && graph.value_desc(ins[0].0)?.numel().ok()? == rows * in_features)
                        .then_some((op_lin, wide, cuts))
                };
            let Some(&op_raw) = producer.get(&raw_root) else {
                continue;
            };
            let sib_ro = opt.fused_sibling_linear.get(&op_raw);
            let is_4way = sib_ro.is_some_and(|sib_ro| {
                sib_ro.members.len() == 4
                    && sib_ro.total_out == qkv_dim + val_dim + 2 * hv
                    && sib_ro.members[0].out_val == raw_root
                    && sib_ro.members[1].out_val == z_root
                    && sib_ro.members[2].out_val == beta_in_root
                    && sib_ro.members[3].out_val == alpha_root
            });
            let is_2way = sib_ro.is_some_and(|sib_ro| {
                sib_ro.members.len() == 2
                    && sib_ro.total_out == qkv_dim + val_dim
                    && sib_ro.members[0].out_val == raw_root
                    && sib_ro.members[1].out_val == z_root
            });
            let whole = |a, b| Some(vec![projected(&[a])?, projected(&[b])?]);
            let by_two = |a, b| projected(&[a, b]).map(|both| vec![both]);
            let raw_part = (raw_root, qkv_dim, &[conv_plan_ro.op_cat][..]);
            let z_part = (
                z_root,
                val_dim,
                &[r_z.last().copied().unwrap_or(op_z_silu)][..],
            );
            let raw_z = if is_4way || is_2way {
                Vec::new()
            } else if let Some(found) = by_two(raw_part, z_part).or_else(|| whole(raw_part, z_part))
            {
                found
            } else {
                continue;
            };
            let mut decay_ops = dec_plan_ro.skipped_ops.clone();
            decay_ops.push(op_decay);
            let beta_part = (beta_in_root, hv, &decay_ops[..]);
            let alpha_part = (alpha_root, hv, &decay_ops[..]);
            let alpha_first = by_two(alpha_part, beta_part);
            let beta_alpha = if is_4way {
                None
            } else {
                alpha_first
                    .clone()
                    .or_else(|| by_two(beta_part, alpha_part))
                    .or_else(|| whole(beta_part, alpha_part))
            };
            // Beta and alpha in the arena are cast where the convolution writes.
            if !is_4way && beta_alpha.is_none() && op_decay >= op_conv_silu {
                continue;
            }
            let singles = || raw_z.iter().chain(beta_alpha.iter().flatten());
            let mut projections: Vec<usize> = singles().map(|&(op, _, _)| op).collect();
            if is_4way || is_2way {
                projections.insert(0, op_raw);
            }
            let cuts: Vec<usize> = singles().flat_map(|(_, _, cuts)| cuts.clone()).collect();
            if projections
                .iter()
                .chain(&cuts)
                .any(|&op| op >= op_conv_silu)
                || !(op_conv_silu < l2_anchor && l2_anchor < op_gdn && op_gdn < op_ymul)
            {
                continue;
            }
            let first = projections.iter().copied().min().unwrap_or(op_raw);
            if !lin_span_free(&lin_used_spans, first, op_ssm_out) {
                continue;
            }

            // Commit F_GDN_F32 + F_GDN_L2 + F_GDN_OUT for this GDN layer!
            if (is_4way || is_2way)
                && let Some(sib) = opt.fused_sibling_linear.get_mut(&op_raw)
            {
                sib.keep_f32 = true;
            }
            if let Some(cp) = opt.fused_ssm_conv.get_mut(&op_conv_silu) {
                cp.hist_tmp_attn_off = layout.unit;
            }
            let mut layer_slots: Vec<(ValId, F32DecodeSlot)> = Vec::new();
            for &(v, sl) in &gdn_extra_slots {
                for vv in equiv_vals(v) {
                    layer_slots.push((vv, sl));
                }
            }
            for (found, at) in [(Some(&raw_z), 0), (beta_alpha.as_ref(), layout.beta_alpha)] {
                if let Some([(_, wide, _)]) = found.map(Vec::as_slice) {
                    for v in equiv_vals(*wide) {
                        layer_slots.push((v, F32DecodeSlot::Lin(at)));
                    }
                }
            }
            for v in equiv_vals(raw_val) {
                layer_slots.push((v, F32DecodeSlot::Lin(layout.raw)));
            }
            for v in equiv_vals(z_val) {
                layer_slots.push((v, F32DecodeSlot::Lin(layout.z)));
            }
            if is_4way || beta_alpha.is_some() {
                let (beta_at, alpha_at) = if rows == 1 && alpha_first.is_some() {
                    (layout.alpha, layout.beta_in)
                } else {
                    (layout.beta_in, layout.alpha)
                };
                for v in equiv_vals(beta_in_val) {
                    layer_slots.push((v, F32DecodeSlot::Lin(beta_at)));
                }
                for v in equiv_vals(alpha_val) {
                    layer_slots.push((v, F32DecodeSlot::Lin(alpha_at)));
                }
            }
            for v in equiv_vals(conv_q)
                .into_iter()
                .chain(equiv_vals(q_flat_root))
            {
                layer_slots.push((v, F32DecodeSlot::Attn(0)));
            }
            for v in equiv_vals(k_flat_root) {
                layer_slots.push((v, F32DecodeSlot::Attn((key_dim * 4) as u64)));
            }
            for v in equiv_vals(q_norm_root) {
                layer_slots.push((v, F32DecodeSlot::Attn(q_unit)));
            }
            for v in equiv_vals(k_norm_root) {
                layer_slots.push((v, F32DecodeSlot::Attn(k_unit)));
            }
            for v in equiv_vals(v_flat_root) {
                layer_slots.push((v, F32DecodeSlot::Attn((2 * key_dim * 4) as u64)));
            }
            for v in equiv_vals(gate_root) {
                layer_slots.push((v, F32DecodeSlot::Attn(layout.gate)));
            }
            for v in equiv_vals(beta_root) {
                layer_slots.push((v, F32DecodeSlot::Attn(layout.beta)));
            }
            if let Some((_, qr_root)) = q_rep_opt {
                for v in equiv_vals(qr_root) {
                    layer_slots.push((v, F32DecodeSlot::Attn(layout.unit)));
                }
            }
            if let Some((_, kr_root)) = k_rep_opt {
                for v in equiv_vals(kr_root) {
                    layer_slots.push((v, F32DecodeSlot::Attn(layout.k_rep)));
                }
            }
            for v in equiv_vals(y_val) {
                layer_slots.push((v, F32DecodeSlot::Lin(0)));
            }
            let mut layer_skips: Vec<usize> = gdn_extra_skips;
            if rows == 1 {
                layer_skips.extend(cuts);
            }
            if ssm_out_is_ggml {
                layer_skips.extend_from_slice(&r_after_gated);
                for v in rv_after_gated.into_iter().flat_map(equiv_vals) {
                    layer_slots.push((v, F32DecodeSlot::Lin(0)));
                }
            }
            layer_skips.extend([op_sq, op_sk, op_sv, op_q_rms, op_k_rms, op_ynorm, op_z_silu]);
            if op_q_sc != l2_anchor {
                layer_skips.push(op_q_sc);
            }
            if op_k_sc != l2_anchor {
                layer_skips.push(op_k_sc);
            }
            layer_skips.extend(extra_skip_ops);
            layer_skips.retain(|op| !base.skip_ops.contains(op));
            layer_skips.sort_unstable();
            layer_skips.dedup();

            // Deduplicate `layer_slots` keeping the last assignment per `ValId`.
            let mut slot_map: BTreeMap<ValId, F32DecodeSlot> = BTreeMap::new();
            for (v, sl) in layer_slots {
                slot_map.insert(v, sl);
                f32_val_slot.insert(v, sl);
            }
            let dedup_slots: Vec<(ValId, F32DecodeSlot)> = slot_map.into_iter().collect();

            for &sk in &layer_skips {
                record_decode_skip(&mut opt, &mut all_skip_ops, sk);
            }
            lin_used_spans.push((first, op_ssm_out));
            opt.f32_gdn_layers.insert(
                op_gdn,
                F32GdnLayerPlan {
                    rows,
                    projections,
                    op_conv_silu,
                    op_decay,
                    op_l2_anchor: l2_anchor,
                    op_gdn,
                    op_ymul,
                    op_ssm_out,
                    hist_tmp_attn_off: layout.unit,
                    qk_l2: FusedGdnQkL2Plan {
                        conv_act_val: conv_q,
                        unit_val: q_norm_root,
                        rows: if rows == 1 {
                            2 * hk
                        } else {
                            rows * (2 * hk + hv)
                        },
                        head_dim: d,
                        eps_l2: CanonicalF32::new(eps_l2),
                    },
                    out_gate: FusedGdnOutGatePlan {
                        y_val,
                        z_val,
                        norm_weight: ssm_norm_w,
                        norm_weight_slot: ssm_norm_slot,
                        rows: rows * hv,
                        head_dim: d,
                        eps: *y_eps,
                        gate: *gate,
                        cast_to_arena_dtype: (!ssm_out_is_ggml).then_some(gated_d.dtype),
                    },
                    skipped_ops: layer_skips,
                    f32_val_slots: dedup_slots,
                    f32_strides: if rows == 1 {
                        Vec::new()
                    } else {
                        ins_gdn[..3].iter().map(|&(v, _)| (v, qkv_dim)).collect()
                    },
                    required_f32_lin_bytes: layout.lin_bytes,
                    required_f32_attn_bytes: layout.attn_bytes,
                    lin_span: (first, op_ssm_out),
                },
            );
        }
    }

    // Track anchor ops already claimed by F6a gated attention or F_GDN_F32 `op_ymul`.
    let f6a_gated_muls: BTreeSet<usize> = opt
        .f32_full_attn
        .values()
        .filter_map(|p| p.gated.as_ref().map(|g| g.op_mul))
        .collect();
    let gdn_out_muls: BTreeSet<usize> = opt.f32_gdn_layers.values().map(|p| p.op_ymul).collect();

    // Pass F_SIGMOID_GATE: Standalone BF16 `Mul(y, Sigmoid(gate))` -> `sigmoid_mul_bf16`.
    for idx in start_op..end_op {
        if all_skip_ops.contains(&idx)
            || f6a_gated_muls.contains(&idx)
            || gdn_out_muls.contains(&idx)
            || opt.fused_sigmoid_gate.contains_key(&idx)
            || opt.fused_gdn_decay_beta.contains_key(&idx)
        {
            continue;
        }
        let Some((node, _, ins, outs, _)) = get_compute(idx) else {
            continue;
        };
        if !matches!(node.op, OpKind::Elementwise(ElementwiseOp::Mul)) || ins.len() != 2 {
            continue;
        }
        let Some(out_d) = graph.value_desc(outs[0].0) else {
            continue;
        };
        if out_d.dtype != DType::Bf16 || f32_val_slot.contains_key(&outs[0].0) {
            continue;
        }
        let Ok(numel) = out_d.numel() else { continue };
        let try_pair = |y_pair: (ValId, ArenaSlice),
                        sig_pair: (ValId, ArenaSlice)|
         -> Option<(usize, ValId, ArenaSlice, ValId, ArenaSlice)> {
            let sig_root = origin_of(sig_pair.0);
            let op_sig = *producer.get(&sig_root)?;
            if !in_range(op_sig)
                || all_skip_ops.contains(&op_sig)
                || is_graph_output_with_aliases(sig_root)
                || active_consumers_of(sig_root, &all_skip_ops) != [idx]
            {
                return None;
            }
            let (n_sig, _, ins_sig, _, _) = get_compute(op_sig)?;
            if !matches!(n_sig.op, OpKind::Elementwise(ElementwiseOp::Sigmoid)) {
                return None;
            }
            let (gate_val, gate_sl_raw) = ins_sig[0];
            let (Some(yd), Some(gd)) = (graph.value_desc(y_pair.0), graph.value_desc(gate_val))
            else {
                return None;
            };
            if yd.dtype != DType::Bf16
                || gd.dtype != DType::Bf16
                || yd.numel().ok() != Some(numel)
                || gd.numel().ok() != Some(numel)
                || f32_val_slot.contains_key(&y_pair.0)
                || f32_val_slot.contains_key(&gate_val)
            {
                return None;
            }
            let y_sl = base.alias_slice.get(&y_pair.0).copied().unwrap_or(y_pair.1);
            let gate_sl = base
                .alias_slice
                .get(&gate_val)
                .copied()
                .unwrap_or(gate_sl_raw);
            let out_sl = base
                .alias_slice
                .get(&outs[0].0)
                .copied()
                .unwrap_or(outs[0].1);
            let out_alias_ok = (out_sl.offset == gate_sl.offset
                || !ranges_overlap(out_sl.offset, out_sl.len, gate_sl.offset, gate_sl.len))
                && (out_sl.offset == y_sl.offset
                    || !ranges_overlap(out_sl.offset, out_sl.len, y_sl.offset, y_sl.len));
            let safe = out_alias_ok
                && ((op_sig + 1)..idx).all(|mid| {
                    if base.skip_ops.contains(&mid) {
                        return true;
                    }
                    if opt.fused_sibling_linear.contains_key(&mid)
                        || opt.fused_ggml_swiglu.contains_key(&mid)
                    {
                        return false;
                    }
                    !slice_overlaps_op_writes(gate_sl, mid, &base.skip_ops)
                });
            safe.then_some((op_sig, y_pair.0, y_sl, gate_val, gate_sl))
        };
        if let Some((op_sig, y_val, y_slice, gate_val, gate_slice)) =
            try_pair(ins[0], ins[1]).or_else(|| try_pair(ins[1], ins[0]))
        {
            record_decode_skip(&mut opt, &mut all_skip_ops, op_sig);
            opt.fused_sigmoid_gate.insert(
                idx,
                FusedSigmoidGatePlan {
                    op_sig,
                    y_val,
                    y_slice,
                    gate_val,
                    gate_slice,
                    numel,
                },
            );
        }
    }

    // Pass F6b: Whole residual stream `Embedding -> Add+RmsNormQ8_1 -> ... -> Add+output_norm
    // -> GatherRows -> lm_head` in FP32 inside `f32_decode_scratch` (for `hidden_dim <= 2048`).
    let mut f6b_claimed_adds: BTreeSet<usize> = BTreeSet::new();
    let mut f6b_claimed_norms: BTreeSet<usize> = BTreeSet::new();
    if quant_scratch_bytes > 0 && f32_res_cap > 0 && f32_lin_cap > 0 && f32_attn_cap > 0 {
        struct F6bStepRaw {
            op_add: usize,
            op_norm: usize,
            op_sub: usize,
            res_is_input0: bool,
            add_out: ValId,
            norm_out: ValId,
            sub_val: ValId,
            weight: Option<WeightRef>,
            norm_weight_slot: Option<SlotRef>,
            eps: CanonicalF32,
            zero_centered: bool,
            write_norm_to_attn: bool,
            sel_val_f32: Option<ValId>,
        }
        let is_norm_all_ggml_m1 = |op_norm: usize,
                                   dim: usize,
                                   opt_ref: &DecodeFusionPlan,
                                   all_skip_ref: &BTreeSet<usize>|
         -> bool {
            if opt_ref.fused_rmsnorm_q8_1.contains_key(&op_norm) {
                return true;
            }
            if !in_range(op_norm) || all_skip_ref.contains(&op_norm) {
                return false;
            }
            let Some((n_norm, _, ins_n, outs_n, _)) = get_compute(op_norm) else {
                return false;
            };
            let OpKind::RmsNorm { weight, .. } = &n_norm.op else {
                return false;
            };
            if let Some(w) = weight
                && weight_dense_dtype(w).and_then(GgmlType::from_dtype).is_none()
            {
                return false;
            }
            let Some(in_d) = graph.value_desc(ins_n[0].0) else {
                return false;
            };
            if !matches!(in_d.dtype, DType::Bf16 | DType::F32) || in_d.numel().ok() != Some(dim) {
                return false;
            }
            let norm_out = outs_n[0].0;
            if is_graph_output_with_aliases(norm_out) {
                return false;
            }
            let mut active_cons: Vec<usize> = Vec::new();
            let mut span_end = op_norm;
            for &c_op in &active_consumers_of(norm_out, all_skip_ref) {
                if !in_range(c_op) {
                    return false;
                }
                if let Some(sib) = opt_ref
                    .fused_sibling_linear
                    .get(&c_op)
                    .filter(|s| s.is_ggml && s.in_features == dim)
                {
                    active_cons.push(c_op);
                    if let Some(last_m) = sib.members.last() {
                        span_end = span_end.max(last_m.op_idx);
                    }
                    continue;
                }
                let is_plain_ggml = get_compute(c_op).is_some_and(|(cn, ck, _, _, _)| {
                    matches!(
                        ck,
                        "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q5_0_linear" | "cuda_backend::ggml_q5_1_linear" | "cuda_backend::ggml_q4k_linear" | "cuda_backend::ggml_q5k_linear" | "cuda_backend::ggml_q6k_linear"
                    ) && equiv_vals(norm_out).contains(&cn.inputs[0])
                        && matches!(&cn.op, OpKind::Linear { in_features, .. } if *in_features == dim)
                });
                if is_plain_ggml {
                    active_cons.push(c_op);
                    span_end = span_end.max(c_op);
                } else {
                    return false;
                }
            }
            if let Some(sw_ops) = ggml_swiglu_consumers_of.get(&norm_out) {
                for &sw_op in sw_ops {
                    if !in_range(sw_op) {
                        return false;
                    }
                    active_cons.push(sw_op);
                    span_end = span_end.max(sw_op);
                }
            }
            if active_cons.is_empty() {
                return false;
            }
            let mut own_ops: BTreeSet<usize> = active_cons.iter().copied().collect();
            for &c_op in &active_cons {
                if let Some(sib) = opt_ref.fused_sibling_linear.get(&c_op) {
                    for m in &sib.members {
                        own_ops.insert(m.op_idx);
                    }
                }
            }
            ((op_norm + 1)..=span_end).all(|mid| {
                if all_skip_ref.contains(&mid) || own_ops.contains(&mid) {
                    return true;
                }
                if base.fused_mod_quant.contains_key(&mid)
                    || base.fused_act_prologues.contains_key(&mid)
                    || base.swiglu_linear_out.contains_key(&mid)
                    || opt_ref.fused_rmsnorm_q8_1.contains_key(&mid)
                    || opt_ref.fused_ggml_swiglu.contains_key(&mid)
                    || opt_ref
                        .fused_sibling_linear
                        .get(&mid)
                        .is_some_and(|s| s.is_ggml)
                {
                    return false;
                }
                !get_compute(mid).is_some_and(|(_, ck, _, _, _)| {
                    matches!(
                        ck,
                        "gemm_int8_mma"
                            | "gemm_fp8_tma"
                            | "cuda_backend::ggml_q8_0_linear"
                            | "cuda_backend::ggml_q5_0_linear"
                            | "cuda_backend::ggml_q5_1_linear"
                            | "cuda_backend::ggml_q4k_linear"
                            | "cuda_backend::ggml_q5k_linear"
                            | "cuda_backend::ggml_q6k_linear"
                    )
                })
            })
        };

        let mut emb_cand: Option<(usize, ValId, usize)> = None;
        for idx in start_op..end_op {
            if all_skip_ops.contains(&idx) {
                continue;
            }
            let Some((node, _, ins, outs, _)) = get_compute(idx) else {
                continue;
            };
            if let OpKind::Embedding {
                embed_dim, weight, ..
            } = &node.op
                && (weight.encoding.is_ggml()
                    || matches!(
                        weight.encoding,
                        WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32
                    ))
                && graph.value_desc(ins[0].0).and_then(|d| d.numel().ok()) == Some(1)
                && ((*embed_dim * 4) as u64) <= f32_res_cap
                && ((*embed_dim * 4) as u64) <= f32_lin_cap
                && ((*embed_dim * 4) as u64) <= f32_attn_cap
                && !is_graph_output_with_aliases(outs[0].0)
            {
                emb_cand = Some((idx, outs[0].0, *embed_dim));
                break;
            }
        }
        if let Some((op_emb, v_emb, hidden_dim)) = emb_cand
            && hidden_dim <= 2048
        {
            let emb_cs = active_consumers_of(v_emb, &all_skip_ops);
            let q8_need_h = (GgmlType::q8_1_row_bytes(hidden_dim) as u64).next_multiple_of(256);
            if emb_cs.len() == 2
                && quant_scratch_bytes >= q8_need_h
                && is_norm_all_ggml_m1(emb_cs[0], hidden_dim, &opt, &all_skip_ops)
                && get_compute(emb_cs[1])
                    .is_some_and(|(n, _, _, _, _)| matches!(n.op, OpKind::Elementwise(ElementwiseOp::Add)))
            {
                let op_first_norm = emb_cs[0];
                let first_norm_out = get_compute(op_first_norm).map(|(_, _, _, o, _)| o[0].0);
                let mut cur_res_root = v_emb;
                let mut cur_add = emb_cs[1];
                let mut steps: Vec<F6bStepRaw> = Vec::new();
                let mut chain_complete = false;
                while quant_scratch_bytes >= q8_need_h && in_range(cur_add) {
                    let Some((n_add, _, ins_add, outs_add, _)) = get_compute(cur_add) else {
                        break;
                    };
                    if !matches!(n_add.op, OpKind::Elementwise(ElementwiseOp::Add))
                        || ins_add.len() != 2
                    {
                        break;
                    }
                    let cur_equiv = equiv_vals(cur_res_root);
                    let (res_is_input0, sub_val) = if cur_equiv.contains(&ins_add[0].0) {
                        (true, ins_add[1].0)
                    } else if cur_equiv.contains(&ins_add[1].0) {
                        (false, ins_add[0].0)
                    } else {
                        break;
                    };
                    if is_graph_output_with_aliases(sub_val) {
                        break;
                    }
                    let sub_cs = active_consumers_of(sub_val, &all_skip_ops);
                    if sub_cs != [cur_add] {
                        break;
                    }
                    let Some(&op_sub) = producer.get(&origin_of(sub_val)) else {
                        break;
                    };
                    if !in_range(op_sub)
                        || op_sub >= cur_add
                        || all_skip_ops.contains(&op_sub)
                        || opt.fused_linear_argmax.contains_key(&op_sub)
                        || opt.fused_sibling_linear.contains_key(&op_sub)
                    {
                        break;
                    }
                    let Some((n_sub, k_sub, ins_sub, _, _)) = get_compute(op_sub) else {
                        break;
                    };
                    let sub_ok = matches!(
                        k_sub,
                        "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q5_0_linear" | "cuda_backend::ggml_q5_1_linear" | "cuda_backend::ggml_q4k_linear" | "cuda_backend::ggml_q5k_linear" | "cuda_backend::ggml_q6k_linear"
                    ) && matches!(
                        &n_sub.op,
                        OpKind::Linear { in_features, out_features, bias: None, .. }
                        if *out_features == hidden_dim
                            && graph.value_desc(ins_sub[0].0).and_then(|d| d.numel().ok()) == Some(*in_features)
                    );
                    if !sub_ok {
                        break;
                    }
                    let lin_conflict = lin_used_spans
                        .iter()
                        .any(|&(a, b)| !(cur_add <= a || op_sub >= b));
                    if lin_conflict {
                        break;
                    }
                    let mut op_norm = cur_add + 1;
                    while op_norm < end_op
                        && (base.skip_ops.contains(&op_norm)
                            || get_compute(op_norm).is_some_and(|(n, _, _, _, _)| {
                                matches!(n.op, OpKind::BlockEnter(_) | OpKind::BlockExit(_))
                            }))
                    {
                        op_norm += 1;
                    }
                    if op_norm >= end_op
                        || all_skip_ops.contains(&op_norm)
                        || !matches!(schedule.get(op_norm), Some(ScheduleOp::ComputeNode { .. }))
                    {
                        break;
                    }
                    let Some((n_norm, _, ins_norm, outs_norm, _)) = get_compute(op_norm) else {
                        break;
                    };
                    let OpKind::RmsNorm {
                        eps,
                        weight,
                        zero_centered,
                    } = &n_norm.op
                    else {
                        break;
                    };
                    let add_out = outs_add[0].0;
                    if is_graph_output_with_aliases(add_out) {
                        break;
                    }
                    let add_out_equiv = equiv_vals(add_out);
                    if !add_out_equiv.contains(&ins_norm[0].0) {
                        break;
                    }
                    if let Some(w) = weight
                        && weight_dense_dtype(w).and_then(GgmlType::from_dtype).is_none()
                    {
                        break;
                    }
                    let norm_out = outs_norm[0].0;
                    let add_cs = active_consumers_of(add_out, &all_skip_ops);
                    if add_cs.len() == 2
                        && add_cs[0] == op_norm
                        && is_norm_all_ggml_m1(op_norm, hidden_dim, &opt, &all_skip_ops)
                        && get_compute(add_cs[1]).is_some_and(|(n, _, _, _, _)| {
                            matches!(n.op, OpKind::Elementwise(ElementwiseOp::Add))
                        })
                    {
                        steps.push(F6bStepRaw {
                            op_add: cur_add,
                            op_norm,
                            op_sub,
                            res_is_input0,
                            add_out,
                            norm_out,
                            sub_val,
                            weight: weight.clone(),
                            norm_weight_slot: get_weight_slot(op_norm),
                            eps: *eps,
                            zero_centered: *zero_centered,
                            write_norm_to_attn: false,
                            sel_val_f32: None,
                        });
                        cur_res_root = add_out;
                        cur_add = add_cs[1];
                        continue;
                    } else if add_cs == [op_norm]
                        && !opt.fused_rmsnorm_q8_1.contains_key(&op_norm)
                        && !is_graph_output_with_aliases(norm_out)
                    {
                        let norm_cs = active_consumers_of(norm_out, &all_skip_ops);
                        if norm_cs.len() == 1 && in_range(norm_cs[0]) {
                            let op_gather = norm_cs[0];
                            if let Some((n_g, _, ins_g, outs_g, _)) = get_compute(op_gather)
                                && let OpKind::GatherRows { axis } = &n_g.op
                                && let (Some(gx_d), Some(gi_d)) = (
                                    graph.value_desc(ins_g[0].0),
                                    graph.value_desc(ins_g[1].0),
                                )
                                && gx_d.shape[..*axis].iter().product::<usize>() == 1
                                && gx_d.shape[*axis + 1..].iter().product::<usize>() == hidden_dim
                                && gi_d.dtype == DType::I32
                                && gi_d.shape.first() == Some(&1)
                            {
                                let sel_val = outs_g[0].0;
                                let sel_cs = active_consumers_of(sel_val, &all_skip_ops);
                                let sel_is_ggml_m1 = !is_graph_output_with_aliases(sel_val)
                                    && !sel_cs.is_empty()
                                    && sel_cs.iter().all(|&c| {
                                        in_range(c)
                                            && get_compute(c).is_some_and(|(cn, ck, _, _, _)| {
                                                matches!(
                                                    ck,
                                                    "cuda_backend::ggml_q8_0_linear"
                                                        | "cuda_backend::ggml_q5_0_linear"
                                                        | "cuda_backend::ggml_q5_1_linear"
                                                        | "cuda_backend::ggml_q4k_linear"
                                                        | "cuda_backend::ggml_q5k_linear"
                                                        | "cuda_backend::ggml_q6k_linear"
                                                ) && matches!(
                                                    &cn.op,
                                                    OpKind::Linear { in_features, .. }
                                                    if *in_features == hidden_dim
                                                )
                                            })
                                    });
                                steps.push(F6bStepRaw {
                                    op_add: cur_add,
                                    op_norm,
                                    op_sub,
                                    res_is_input0,
                                    add_out,
                                    norm_out,
                                    sub_val,
                                    weight: weight.clone(),
                                    norm_weight_slot: get_weight_slot(op_norm),
                                    eps: *eps,
                                    zero_centered: *zero_centered,
                                    write_norm_to_attn: true,
                                    sel_val_f32: sel_is_ggml_m1.then_some(sel_val),
                                });
                                chain_complete = true;
                            }
                        }
                        break;
                    } else {
                        break;
                    }
                }
                if chain_complete
                    && !steps.is_empty()
                    && let Some(first_norm_out_val) = first_norm_out
                {
                    let emb_f32_vals = equiv_vals(v_emb);
                    for &v in &emb_f32_vals {
                        f32_val_slot.insert(v, F32DecodeSlot::Res);
                    }
                    f6b_claimed_norms.insert(op_first_norm);
                    let mut step_plans = Vec::with_capacity(steps.len());
                    for st in steps {
                        let mut st_slots = Vec::new();
                        for v in equiv_vals(st.sub_val) {
                            st_slots.push((v, F32DecodeSlot::Lin(0)));
                        }
                        for v in equiv_vals(st.add_out) {
                            st_slots.push((v, F32DecodeSlot::Res));
                        }
                        if st.write_norm_to_attn {
                            for v in equiv_vals(st.norm_out) {
                                st_slots.push((v, F32DecodeSlot::Attn(0)));
                            }
                            if let Some(sv) = st.sel_val_f32 {
                                for v in equiv_vals(sv) {
                                    st_slots.push((v, F32DecodeSlot::Lin(0)));
                                }
                            }
                        }
                        for &(v, sl) in &st_slots {
                            f32_val_slot.insert(v, sl);
                        }
                        opt.fused_rmsnorm_q8_1.remove(&st.op_norm);
                        record_decode_skip(&mut opt, &mut all_skip_ops, st.op_norm);
                        f6b_claimed_adds.insert(st.op_add);
                        f6b_claimed_norms.insert(st.op_norm);
                        step_plans.push(F32ResidualStepPlan {
                            op_add: st.op_add,
                            op_norm: st.op_norm,
                            op_sub: st.op_sub,
                            plan: FusedAddRmsNormQ81Plan {
                                res_is_input0: st.res_is_input0,
                                norm_out_val: st.norm_out,
                                weight: st.weight,
                                norm_weight_slot: st.norm_weight_slot,
                                eps: st.eps,
                                zero_centered: st.zero_centered,
                                write_norm_to_attn: st.write_norm_to_attn,
                            },
                            f32_val_slots: st_slots,
                        });
                    }
                    opt.f32_residual_chain = Some(F32ResidualChainPlan {
                        op_emb,
                        op_first_norm,
                        first_norm_out_val,
                        hidden_dim,
                        required_quant_scratch_bytes: q8_need_h,
                        required_f32_bytes: (hidden_dim * 4) as u64,
                        emb_f32_vals,
                        steps: step_plans,
                    });
                }
            }
        }
    }

    // Pass F5: BF16 `Add(residual, x) + RmsNorm` fusion via `residual_rms_norm_adaln_bf16`.
    for idx in start_op..end_op {
        if all_skip_ops.contains(&idx) || f6b_claimed_adds.contains(&idx) {
            continue;
        }
        let Some((node_add, _, ins_add, outs_add, _)) = get_compute(idx) else {
            continue;
        };
        if !matches!(node_add.op, OpKind::Elementwise(ElementwiseOp::Add)) || ins_add.len() < 2 {
            continue;
        }
        let Some(add_d) = graph.value_desc(outs_add[0].0) else {
            continue;
        };
        if add_d.dtype != DType::Bf16 || f32_val_slot.contains_key(&outs_add[0].0) {
            continue;
        }
        let mut op_norm = idx + 1;
        while op_norm < end_op
            && (base.skip_ops.contains(&op_norm)
                || get_compute(op_norm).is_some_and(|(n, _, _, _, _)| {
                    matches!(n.op, OpKind::BlockEnter(_) | OpKind::BlockExit(_))
                }))
        {
            op_norm += 1;
        }
        if !in_range(op_norm)
            || all_skip_ops.contains(&op_norm)
            || opt.fused_rmsnorm_q8_1.contains_key(&op_norm)
            || f6b_claimed_norms.contains(&op_norm)
            || f6b_claimed_adds.contains(&op_norm)
        {
            continue;
        }
        let Some((node_norm, _, ins_norm, outs_norm, _)) = get_compute(op_norm) else {
            continue;
        };
        if f32_val_slot.contains_key(&outs_norm[0].0) {
            continue;
        }
        let OpKind::RmsNorm {
            eps,
            weight,
            zero_centered,
        } = &node_norm.op
        else {
            continue;
        };
        let add_out_v = outs_add[0].0;
        let norm_reads_add = ins_norm[0].0 == add_out_v
            || reshape_alias_children
                .get(&add_out_v)
                .is_some_and(|ch| ch.contains(&ins_norm[0].0));
        if !norm_reads_add {
            continue;
        }
        let requires_bf16_norm_mirror = if let Some(w) = weight {
            if w.encoding == WeightEncoding::Bf16 {
                false
            } else if can_have_bf16_norm_mirror(w) {
                true
            } else {
                continue;
            }
        } else {
            false
        };
        let res_sl = base
            .alias_slice
            .get(&ins_add[0].0)
            .copied()
            .unwrap_or(ins_add[0].1);
        let x_sl = base
            .alias_slice
            .get(&ins_add[1].0)
            .copied()
            .unwrap_or(ins_add[1].1);
        let u_sl = outs_add[0].1;
        let norm_out_sl = base
            .alias_slice
            .get(&outs_norm[0].0)
            .copied()
            .unwrap_or(outs_norm[0].1);
        let dim = *add_d.shape.last().unwrap_or(&1);
        let Ok(add_numel) = add_d.numel() else {
            continue;
        };
        let rows = add_numel / dim.max(1);
        let norm_races_inputs = rows > 1
            && ((ranges_overlap(
                norm_out_sl.offset,
                norm_out_sl.len,
                res_sl.offset,
                res_sl.len,
            ) && norm_out_sl.offset != res_sl.offset)
                || (ranges_overlap(norm_out_sl.offset, norm_out_sl.len, x_sl.offset, x_sl.len)
                    && norm_out_sl.offset != x_sl.offset));
        if ranges_overlap(norm_out_sl.offset, norm_out_sl.len, u_sl.offset, u_sl.len)
            || ranges_overlap(u_sl.offset, u_sl.len, res_sl.offset, res_sl.len)
            || ranges_overlap(u_sl.offset, u_sl.len, x_sl.offset, x_sl.len)
            || norm_races_inputs
        {
            continue;
        }
        opt.fused_add_rmsnorm_bf16.insert(
            idx,
            FusedAddRmsNormPlan {
                op_norm,
                norm_out_slice: norm_out_sl,
                weight: weight.clone(),
                norm_weight_slot: get_weight_slot(op_norm),
                eps: *eps,
                zero_centered: *zero_centered,
                requires_bf16_norm_mirror,
            },
        );
        record_decode_skip(&mut opt, &mut all_skip_ops, op_norm);
    }

    // Pass F7: Multi-stream fork-join (`copy_stream` vs `compute_stream`) for parallel
    // `(attn_k_norm -> rope(k) -> kv_scatter)` concurrently with `(attn_q_norm -> rope(q))`
    // inside a `FullResident` CUDA Graph.
    let no_copy_stream_ops = is_full_resident
        && (start_op..end_op).all(|i| {
            !matches!(
                schedule.get(i),
                Some(
                    ScheduleOp::WeightH2D { .. }
                        | ScheduleOp::SignalCopyReady { .. }
                        | ScheduleOp::WaitCopyReady { .. }
                        | ScheduleOp::SignalCopyFree { .. }
                        | ScheduleOp::WaitCopyFree { .. }
                )
            )
        });
    if no_copy_stream_ops {
        let mut scratch_val_owner: BTreeMap<ValId, usize> = BTreeMap::new();
        for (&op_sib, sib) in &opt.fused_sibling_linear {
            if !sib.keep_f32 {
                for m in &sib.members {
                    scratch_val_owner.insert(m.out_val, op_sib);
                    for &av in &m.aliases {
                        scratch_val_owner.insert(av, op_sib);
                    }
                }
            }
        }
        for op_attn in start_op..end_op {
            if all_skip_ops.contains(&op_attn) {
                continue;
            }
            let Some((n_attn, _, ins_attn, _, _)) = get_compute(op_attn) else {
                continue;
            };
            let OpKind::KvAttention {
                heads,
                head_dim,
                sliding_window: None,
                has_prefix: true,
                has_new_kv: true,
                has_kv_len: true,
                scatter_into_prefix: true,
                select_block_size: 0,
                ..
            } = &n_attn.op
            else {
                continue;
            };
            let Some(aq_d) = graph.value_desc(ins_attn[0].0) else {
                continue;
            };
            let Some(kp_d) = ins_attn.get(3).and_then(|(v, _)| graph.value_desc(*v)) else {
                continue;
            };
            if aq_d.shape != [1, 1, *heads, *head_dim]
                || !matches!(*head_dim, 64 | 128 | 256)
                || !matches!(aq_d.dtype, DType::Bf16 | DType::Fp16)
                || kp_d.shape.len() != 4
                || !kp_d.shape[1].is_multiple_of(128)
            {
                continue;
            }
            let (qr_out, kr_out, v_val) = (ins_attn[0].0, ins_attn[1].0, ins_attn[2].0);
            let (Some(&op_qr), Some(&op_kr)) = (producer.get(&qr_out), producer.get(&kr_out))
            else {
                continue;
            };
            if !in_range(op_qr)
                || !in_range(op_kr)
                || op_qr >= op_attn
                || op_kr >= op_attn
                || all_skip_ops.contains(&op_qr)
                || all_skip_ops.contains(&op_kr)
            {
                continue;
            }
            let (Some((n_qr, _, ins_qr, outs_qr, _)), Some((n_kr, _, ins_kr, outs_kr, _))) =
                (get_compute(op_qr), get_compute(op_kr))
            else {
                continue;
            };
            if !matches!(n_qr.op, OpKind::RopePos { .. })
                || !matches!(n_kr.op, OpKind::RopePos { .. })
            {
                continue;
            }
            let (qn_out, kn_out) = (ins_qr[0].0, ins_kr[0].0);
            let (Some(&op_qn), Some(&op_kn)) = (producer.get(&qn_out), producer.get(&kn_out))
            else {
                continue;
            };
            if !in_range(op_qn)
                || !in_range(op_kn)
                || op_qn >= op_qr
                || op_kn >= op_kr
                || all_skip_ops.contains(&op_qn)
                || all_skip_ops.contains(&op_kn)
                || opt.fused_rmsnorm_q8_1.contains_key(&op_qn)
                || opt.fused_rmsnorm_q8_1.contains_key(&op_kn)
                || f6b_claimed_norms.contains(&op_qn)
                || f6b_claimed_norms.contains(&op_kn)
            {
                continue;
            }
            let (Some((n_qn, _, ins_qn, outs_qn, _)), Some((n_kn, _, ins_kn, outs_kn, _))) =
                (get_compute(op_qn), get_compute(op_kn))
            else {
                continue;
            };
            if !matches!(n_qn.op, OpKind::RmsNorm { .. })
                || !matches!(n_kn.op, OpKind::RmsNorm { .. })
            {
                continue;
            }
            let single_cons = |v: ValId, target: usize| -> bool {
                !graph_outputs.contains(&v)
                    && consumers.get(&v).is_some_and(|cs| {
                        let mut active = cs.iter().copied().filter(|c| !all_skip_ops.contains(c));
                        active.next() == Some(target) && active.next().is_none()
                    })
            };
            if !single_cons(qn_out, op_qr)
                || !single_cons(kn_out, op_kr)
                || !single_cons(qr_out, op_attn)
                || !single_cons(kr_out, op_attn)
            {
                continue;
            }
            let first_qk = op_qn.min(op_kn);
            let mut req_f6a_op: Option<usize> = None;
            let mut contiguous_block = true;
            for m in first_qk..op_attn {
                if m == op_qn || m == op_kn || m == op_qr || m == op_kr || base.skip_ops.contains(&m)
                {
                    continue;
                }
                if let Some(&f6a_owner) = f32_full_attn_by_skip_op.get(&m) {
                    if req_f6a_op.is_some_and(|prev| prev != f6a_owner) {
                        contiguous_block = false;
                        break;
                    }
                    req_f6a_op = Some(f6a_owner);
                    continue;
                }
                contiguous_block = false;
                break;
            }
            if !contiguous_block {
                continue;
            }
            let q_f32 = f32_val_slot.contains_key(&qn_out) && f32_val_slot.contains_key(&qr_out);
            let k_f32 = f32_val_slot.contains_key(&kn_out) && f32_val_slot.contains_key(&kr_out);
            let mut requires_non_f32_sibling_op: Option<usize> = None;
            let mut requires_direct_inputs_for_disjoint: Vec<ValId> = Vec::new();
            let disjoint = if q_f32 && k_f32 {
                let q_owner = f32_full_attn_by_val.get(&qn_out).copied();
                let k_owner = f32_full_attn_by_val.get(&kn_out).copied();
                let ok = f32_val_slot.get(&qn_out) != f32_val_slot.get(&kn_out)
                    && f32_val_slot.get(&qn_out) != f32_val_slot.get(&v_val)
                    && q_owner.is_some()
                    && q_owner == k_owner
                    && req_f6a_op.is_none_or(|prev| Some(prev) == q_owner);
                if ok {
                    req_f6a_op = q_owner;
                }
                ok
            } else if !q_f32 && !k_f32 {
                // Check arena disjointness first assuming NO scratch/direct exclusions; if an
                // input overlaps only in arena, see whether a non-F32 sibling scratch or direct
                // graph input resolves the overlap and record that explicit runtime precondition!
                let arena_sl = |v: ValId, s: ArenaSlice| -> ArenaSlice {
                    base.alias_slice.get(&v).copied().unwrap_or(s)
                };
                let q_writes = [
                    (qn_out, arena_sl(qn_out, outs_qn[0].1)),
                    (qr_out, arena_sl(qr_out, outs_qr[0].1)),
                ];
                let k_writes = [
                    (kn_out, arena_sl(kn_out, outs_kn[0].1)),
                    (kr_out, arena_sl(kr_out, outs_kr[0].1)),
                ];
                let q_reads = [(ins_qn[0].0, arena_sl(ins_qn[0].0, ins_qn[0].1))];
                let k_reads = [
                    (ins_kn[0].0, arena_sl(ins_kn[0].0, ins_kn[0].1)),
                    (v_val, arena_sl(v_val, ins_attn[2].1)),
                ];
                let mut ok = true;
                // Write-write must ALWAYS be arena-disjoint (outputs live in arena).
                for &(_, qw) in &q_writes {
                    for &(_, kw) in &k_writes {
                        if ranges_overlap(qw.offset, qw.len, kw.offset, kw.len) {
                            ok = false;
                        }
                    }
                }
                // Cross-branch write vs read: if arena overlaps, check if the read value is in
                // scratch_val_owner or graph_inputs!
                let mut check_w_vs_r = |w: ArenaSlice, r_val: ValId, r_sl: ArenaSlice| -> bool {
                    if !ranges_overlap(w.offset, w.len, r_sl.offset, r_sl.len) {
                        return true;
                    }
                    if let Some(&sib_op) = scratch_val_owner.get(&r_val) {
                        if requires_non_f32_sibling_op.is_some_and(|prev| prev != sib_op) {
                            return false;
                        }
                        requires_non_f32_sibling_op = Some(sib_op);
                        return true;
                    }
                    if graph_inputs.contains(&r_val) {
                        if !requires_direct_inputs_for_disjoint.contains(&r_val) {
                            requires_direct_inputs_for_disjoint.push(r_val);
                        }
                        return true;
                    }
                    false
                };
                for &(_, qw) in &q_writes {
                    for &(rv, rsl) in &k_reads {
                        if !check_w_vs_r(qw, rv, rsl) {
                            ok = false;
                        }
                    }
                }
                for &(_, kw) in &k_writes {
                    for &(rv, rsl) in &q_reads {
                        if !check_w_vs_r(kw, rv, rsl) {
                            ok = false;
                        }
                    }
                }
                ok
            } else {
                false
            };
            if !disjoint {
                continue;
            }
            let inplace_sib_cand = match (
                scratch_val_owner.get(&ins_qn[0].0).copied(),
                scratch_val_owner.get(&ins_kn[0].0).copied(),
                scratch_val_owner.get(&v_val).copied(),
            ) {
                (Some(a), Some(b), Some(c)) if a == b && b == c => Some(a),
                _ => None,
            };
            let inplace_qk_in_scratch = !q_f32
                && !k_f32
                && inplace_sib_cand.is_some()
                && single_cons(ins_qn[0].0, op_qn)
                && single_cons(ins_kn[0].0, op_kn)
                && matches!(n_qn.op, OpKind::RmsNorm { weight: Some(ref w), .. } if weight_dense_dtype(w) == Some(aq_d.dtype))
                && matches!(n_kn.op, OpKind::RmsNorm { weight: Some(ref w), .. } if weight_dense_dtype(w) == Some(aq_d.dtype));
            record_decode_skip(&mut opt, &mut all_skip_ops, op_qn);
            record_decode_skip(&mut opt, &mut all_skip_ops, op_kn);
            record_decode_skip(&mut opt, &mut all_skip_ops, op_qr);
            record_decode_skip(&mut opt, &mut all_skip_ops, op_kr);
            opt.parallel_qk_attn.insert(
                op_attn,
                ParallelQkAttnPlan {
                    op_qn,
                    op_kn,
                    op_qr,
                    op_kr,
                    inplace_qk_in_scratch,
                    inplace_sibling_op: inplace_sib_cand.filter(|_| inplace_qk_in_scratch),
                    requires_f32_full_attn_op: req_f6a_op,
                    requires_non_f32_sibling_op,
                    requires_direct_inputs_for_disjoint,
                },
            );
        }
    }

    opt
}
