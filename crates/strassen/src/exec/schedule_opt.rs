//! Planner-owned CUDA schedule fusion & aliasing analysis (`strassen::exec::schedule_opt`,
//! `GEMINI-NEXT-9` §3.3–§3.4).
//!
//! Runs inside [`crate::exec::planner`] **before** [`crate::exec::check::verify_schedule`] so the
//! verified [`crate::exec::planner::CompiledPlan`] equals the executed program and the optional
//! `QuantActScratch` device buffer is accounted for in `vmm_reservations` and
//! `peak_total_vram_bytes`. Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::exec::graph::{
    CanonicalF32, DType, ElementwiseOp, GateMode, NormKind, OpGraph, OpKind, OpNode,
    QUANT_PART_ALIGN, ValId, WeightEncoding, nvfp4_scale_bytes,
};
use crate::exec::kernels::{ExecTarget, KernelChoice};
use crate::exec::planner::{ArenaLayout, ArenaSlice, ResidencyMode, ScheduleOp, view_offset};

mod decode;
mod late_reads;
pub use decode::{
    DecodeFusionPlan, DecodeScratchPlan, F32DecodeSlot, F32FullAttnPlan, F32GatedAttnSpec,
    F32GdnLayerPlan, F32ResidualChainPlan, F32ResidualStepPlan, FusedAddRmsNormPlan,
    FusedAddRmsNormQ81Plan, FusedGdnDecayBetaPlan, FusedGdnOutGatePlan, FusedGdnQkL2Plan,
    FusedGgmlSwigluPlan, FusedLinearArgmaxPlan, FusedRmsNormQ81Plan, FusedSiblingLinearMember,
    FusedSiblingLinearPlan, FusedSigmoidGatePlan, FusedSsmConvPlan, ParallelQkAttnPlan,
    WeightMirror, ZeroCopyReshapeAliases, collect_zero_copy_reshape_aliases,
    estimate_full_resident_decode_scratch, full_resident_decode_scratch, is_scratch_in_ptr_consumer,
    plan_decode_fusions, sibling_linear_output_consumers_max_use, weight_mirror,
};
pub(super) use decode::reads_raw_while_writing;
pub(crate) use decode::weight_dense_dtype;
pub(super) use late_reads::late_reads;

/// The workspace of a quantized linear's input `[m, k]`, for a weight of `encoding`: the values, aligned up to [`QUANT_PART_ALIGN`], and
/// their scales. INT8 and FP8 take a byte per value and an F32 scale per row; NVFP4 half a byte, for `m` rounded up to 16 rows, and a
/// scale per 16 values in cuBLASLt's order. Returns `(scale_offset_bytes, total_bytes)`.
pub fn act_quant_layout(encoding: WeightEncoding, m: usize, k: usize) -> Option<(u64, u64)> {
    let (rows, k) = (m as u64, k as u64);
    let (values, scales) = match encoding {
        WeightEncoding::NvFp4 => (rows.checked_next_multiple_of(16)?.checked_mul(k.div_ceil(2))?, nvfp4_scale_bytes(rows, k)?),
        _ => (rows.checked_mul(k)?, rows.checked_mul(4)?),
    };
    let scales_at = values.checked_next_multiple_of(QUANT_PART_ALIGN)?;
    Some((scales_at, scales_at.checked_add(scales)?))
}

/// Whether `kernel_id` is a linear that reads an input quantized beforehand, in the plan's `QuantActScratch` where several share it.
pub(crate) fn shares_quantized_input(kernel_id: &str) -> bool {
    matches!(kernel_id, "gemm_int8_mma" | "gemm_fp8_tma" | "cublaslt_matmul_nvfp4")
}

/// True when two non-empty byte ranges `[a_off, a_off + a_len)` and `[b_off, b_off + b_len)`
/// overlap.
#[inline]
pub fn ranges_overlap(a_off: u64, a_len: u64, b_off: u64, b_len: u64) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_off.saturating_add(a_len);
    let b_end = b_off.saturating_add(b_len);
    a_off < b_end && b_off < a_end
}

/// Whether a merged step that writes `out` changes what it has yet to read of `input`. One that goes
/// element by element may write exactly where it reads.
pub(super) fn overwrites_unread(out: ArenaSlice, input: ArenaSlice, elementwise: bool) -> bool {
    ranges_overlap(out.offset, out.len, input.offset, input.len)
        && !(elementwise && out.offset == input.offset)
}

/// Compute the maximum non-arena `QuantActScratch` byte capacity needed across CUDA
/// `gemm_int8_mma` / `gemm_fp8_tma` `Linear` nodes in `graph` that actually benefit from
/// out-of-arena scratch (`0` on `CpuRef` or when none exist):
/// - shared-input quantized `Linear`s (`uses >= 2`, cross-op `CachedQuantAct`, e.g. Q/K/V, gate/up)
/// - post-`Modulate` (with optional `Reshape`) or post-`SiluMul` quantized `Linear`s
///   (Pass B `fused_mod_quant`, Pass B2 `fused_act_prologues`, Pass A `swiglu_linear_out`).
///
/// Single-consumer non-prologue `Linear`s (e.g. `to_out.0` `[S, 7168]`) already carry their own
/// per-op `workspace_slice` in `plan.arena` and never reuse `QuantActScratch`.
pub fn required_quant_act_scratch_bytes(graph: &OpGraph, arena: &ArenaLayout) -> u64 {
    in_quant_act_scratch(graph, &arena.kernel_choices).into_iter().map(|(_, need)| need).max().unwrap_or(0)
}

/// Takes the workspace of their own from the `Linear`s that `QuantActScratch` serves. Their plans then always need that
/// ([`only_in_quant_act_scratch`]).
pub(super) fn leave_to_quant_act_scratch(graph: &OpGraph, choices: &mut [KernelChoice]) {
    for (at, _) in in_quant_act_scratch(graph, choices) {
        choices[at].workspace_bytes = Some(only_unpacks(graph, at));
    }
}

/// The workspace of a `Linear` whose quantized input lies elsewhere.
fn only_unpacks(graph: &OpGraph, at: usize) -> u64 {
    graph.nodes[at].op.unpacks().map_or(0, |(_, _, bytes)| bytes)
}

/// Whether some `Linear` of `graph` has no workspace of its own for its quantized input.
pub(super) fn only_in_quant_act_scratch(graph: &OpGraph, choices: &[KernelChoice]) -> bool {
    in_quant_act_scratch(graph, choices).into_iter().any(|(at, _)| choices[at].workspace_bytes == Some(only_unpacks(graph, at)))
}

/// The nodes that [`required_quant_act_scratch_bytes`] is about, each with its bytes.
fn in_quant_act_scratch(graph: &OpGraph, choices: &[KernelChoice]) -> Vec<(usize, u64)> {
    let mut quant_input_uses: BTreeMap<ValId, usize> = BTreeMap::new();
    let mut prologue_vals: BTreeSet<ValId> = BTreeSet::new();
    for (node, choice) in graph.nodes.iter().zip(choices) {
        match &node.op {
            OpKind::Modulate { .. } | OpKind::SiluMul => {
                if let Some(&out_v) = node.outputs.first() {
                    prologue_vals.insert(out_v);
                }
            }
            OpKind::Reshape { .. } => {
                if let (Some(&in_v), Some(&out_v)) = (node.inputs.first(), node.outputs.first())
                    && prologue_vals.contains(&in_v)
                {
                    prologue_vals.insert(out_v);
                }
            }
            OpKind::Linear { .. } if shares_quantized_input(&choice.kernel_id) =>
            {
                if let Some(&in_v) = node.inputs.first() {
                    *quant_input_uses.entry(in_v).or_insert(0) += 1;
                }
            }
            _ => {}
        }
    }
    let mut served = Vec::new();
    for (at, (node, choice)) in graph.nodes.iter().zip(choices).enumerate() {
        if !shares_quantized_input(&choice.kernel_id) {
            continue;
        }
        let OpKind::Linear { in_features, weight, .. } = &node.op else {
            continue;
        };
        if *in_features == 0 {
            continue;
        }
        let Some(&in_v) = node.inputs.first() else {
            continue;
        };
        // No norm is computed straight into NVFP4.
        let after_a_norm = weight.encoding != WeightEncoding::NvFp4 && prologue_vals.contains(&in_v);
        let needs_scratch = quant_input_uses.get(&in_v).copied().unwrap_or(0) >= 2 || after_a_norm;
        if !needs_scratch {
            continue;
        }
        if let Some(in_desc) = graph.value_desc(in_v)
            && let Ok(numel) = in_desc.numel()
            && numel.is_multiple_of(*in_features)
            && let Some((_, need)) = act_quant_layout(weight.encoding, numel / *in_features, *in_features)
        {
            served.push((at, need));
        }
    }
    served
}

/// Kind of deferred activation prologue fused directly into immediately following quantized
/// `Linear` consumers (Pass B2, replacing runtime `try_fuse_act_prologue`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FusedActPrologueKind {
    Modulate {
        norm_kind: NormKind,
        eps: CanonicalF32,
        has_shift: bool,
        rows_per_entry: i32,
        scale_stride: i64,
        shift_stride: i64,
    },
    SiluMul,
}

/// Planner-verified deferred activation prologue fused into a contiguous run of quantized
/// `Linear` consumers (`gemm_int8_mma` or `gemm_fp8_tma`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedActPrologueSpec {
    pub kind: FusedActPrologueKind,
    pub out_val: ValId,
    pub out_slice: ArenaSlice,
    /// Ordered input `(ValId, ArenaSlice)` pairs (`[x, scale]` or `[x, shift, scale]` for
    /// `Modulate`; `[gate, up]` for `SiluMul`). At runtime the CUDA backend resolves every
    /// `ValId` through `direct_device_input_ptrs` before falling back to `arena + slice.offset`.
    pub input_vals: Vec<(ValId, ArenaSlice)>,
    pub m: usize,
    pub k: usize,
    pub consumer_ops: Vec<usize>,
}

/// One `[1, D]` segment parameter streamed directly from L1 cache by Pass E segmented broadcast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentedSlice {
    pub src_val: ValId,
    pub src_slice: ArenaSlice,
    pub rows: usize,
}

/// Planner-owned schedule optimization decisions for one contiguous `ComputeRun` segment
/// `[start_op..end_op)`.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleOptPlan {
    pub skip_ops: BTreeSet<usize>,
    pub alias_slice: BTreeMap<ValId, ArenaSlice>,
    pub fused_mod_quant: BTreeMap<usize, ValId>,
    pub fused_act_prologues: BTreeMap<usize, FusedActPrologueSpec>,
    pub fused_gn_silu: BTreeMap<usize, ArenaSlice>,
    pub split_linear_in: BTreeMap<usize, usize>,
    pub swiglu_linear_out: BTreeMap<usize, (ArenaSlice, usize, usize)>,
    pub segmented_broadcast: BTreeMap<ValId, Vec<SegmentedSlice>>,
    /// Planner-owned CUDA decode fusion plan (Passes F0–F7, F_SSM_CONV, F_GDN_DECAY,
    /// F_GDN_F32, F_SIGMOID_GATE), verified statically by `check::verify_schedule`
    /// (`GEMINI-NEXT-11` §2 #2).
    #[serde(default)]
    pub decode_fusions: DecodeFusionPlan,
}

impl ScheduleOptPlan {
    pub fn is_empty(&self) -> bool {
        self.skip_ops.is_empty()
            && self.alias_slice.is_empty()
            && self.fused_mod_quant.is_empty()
            && self.fused_act_prologues.is_empty()
            && self.fused_gn_silu.is_empty()
            && self.split_linear_in.is_empty()
            && self.swiglu_linear_out.is_empty()
            && self.segmented_broadcast.is_empty()
            && self.decode_fusions.is_empty()
    }

    /// Shift all recorded activation arena offsets by `delta` (used when shifting a plan's
    /// activation slices in conformance tests).
    pub fn shift_slices(&mut self, delta: u64) {
        for s in self.alias_slice.values_mut() {
            s.offset = s.offset.saturating_add(delta);
        }
        for spec in self.fused_act_prologues.values_mut() {
            spec.out_slice.offset = spec.out_slice.offset.saturating_add(delta);
            for (_, s) in &mut spec.input_vals {
                s.offset = s.offset.saturating_add(delta);
            }
        }
        for s in self.fused_gn_silu.values_mut() {
            s.offset = s.offset.saturating_add(delta);
        }
        for (s, _, _) in self.swiglu_linear_out.values_mut() {
            s.offset = s.offset.saturating_add(delta);
        }
        for segs in self.segmented_broadcast.values_mut() {
            for seg in segs {
                seg.src_slice.offset = seg.src_slice.offset.saturating_add(delta);
            }
        }
        self.decode_fusions.shift_slices(delta);
    }
}

/// One segment's planner-verified [`ScheduleOptPlan`] stored in [`crate::exec::planner::CompiledPlan`]
/// as a JSON-friendly sorted list keyed by `(start_op, end_op)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentOptEntry {
    pub start_op: usize,
    pub end_op: usize,
    pub plan: ScheduleOptPlan,
}

/// Facts shared by every compute range of *one* concrete schedule. A value can be
/// consumed across a copy or synchronization boundary. Its lifetime must cover the
/// entire schedule even though fusion decisions remain local to each range.
/// Borrow the inputs so analysis from one residency tier cannot be used with another.
pub(super) struct ScheduleAnalysis<'a> {
    graph: &'a OpGraph,
    schedule: &'a [ScheduleOp],
    graph_inputs: BTreeSet<ValId>,
    graph_outputs: BTreeSet<ValId>,
    producer: BTreeMap<ValId, usize>,
    consumers: BTreeMap<ValId, Vec<usize>>,
    last_use: BTreeMap<ValId, usize>,
    silu_mul_inputs: BTreeSet<ValId>,
    original_slices: BTreeMap<ValId, ArenaSlice>,
}

impl<'a> ScheduleAnalysis<'a> {
    pub(super) fn new(graph: &'a OpGraph, schedule: &'a [ScheduleOp]) -> Self {
        #[cfg(test)]
        tests::analyzed();

        let graph_inputs: BTreeSet<_> = graph.inputs.iter().copied().collect();
        let graph_outputs: BTreeSet<_> = graph.outputs.iter().copied().collect();
        let mut producer = BTreeMap::new();
        let mut consumers: BTreeMap<_, Vec<_>> = BTreeMap::new();
        let mut last_use = BTreeMap::new();
        let mut silu_mul_inputs = BTreeSet::new();
        let mut original_slices = BTreeMap::new();

        for (idx, op) in schedule.iter().enumerate() {
            let ScheduleOp::ComputeNode {
                node_id,
                input_slices,
                output_slices,
                ..
            } = op else {
                continue;
            };
            for &(value, slice) in input_slices.iter().chain(output_slices) {
                original_slices.entry(value).or_insert(slice);
            }
            let Some(node) = graph.node(*node_id) else {
                continue;
            };
            for &v in &node.inputs {
                // Preserve repeated uses of an input by a single node.
                consumers.entry(v).or_default().push(idx);
                last_use.insert(v, idx);
                if matches!(node.op, OpKind::SiluMul) {
                    silu_mul_inputs.insert(v);
                }
            }
            for &v in &node.outputs {
                producer.insert(v, idx);
            }
        }
        // Outputs stay live past their final internal use, including passthrough inputs, but those that have left.
        for &v in graph_outputs.difference(&graph.leaving) {
            if producer.contains_key(&v) || graph_inputs.contains(&v) {
                last_use.insert(v, schedule.len());
            }
        }
        Self {
            graph,
            schedule,
            graph_inputs,
            graph_outputs,
            producer,
            consumers,
            last_use,
            silu_mul_inputs,
            original_slices,
        }
    }
}

/// Compute the planner-owned [`ScheduleOptPlan`] for the contiguous schedule range
/// `[start_op..end_op)` assuming [`ResidencyMode::FullResident`].
pub fn plan_schedule_opt_range(
    graph: &OpGraph,
    schedule: &[ScheduleOp],
    start_op: usize,
    end_op: usize,
    quant_scratch_bytes: u64,
) -> ScheduleOptPlan {
    plan_schedule_opt_range_for_mode(
        graph,
        schedule,
        ResidencyMode::FullResident,
        start_op,
        end_op,
        quant_scratch_bytes,
        true,
    )
}

/// Compute the planner-owned [`ScheduleOptPlan`] (Passes A–E + decode fusions F0–F7) for the
/// contiguous schedule range `[start_op..end_op)` under `residency_mode`.
///
/// Covers Passes A, B, C, D, B2 (`fused_act_prologues`), E, and decode fusions F0–F7 with full
/// soundness guards for:
/// 1. Request (`graph.inputs`) tensors passed directly to `Modulate` or any fused op;
/// 2. Scale-only (`inputs.len() == 2`) `Modulate` feeding a merged SwiGLU (`split_linear_in`);
/// 3. Pass E when segment rows and `x` rows differ;
/// 4. Non-concat `Expand` whose consumer is a Pass-D-aliased `Reshape`/`Slice` (never skipped);
/// 5. In-place `QkNormRope` when the input is also a graph output, graph input, or overlaps
///    any live graph output / peer input;
/// 6. Sibling-`Linear` scratch fusion refusing Pass-D removed `Slice` consumers (`#5470`).
pub fn plan_schedule_opt_range_for_mode(
    graph: &OpGraph,
    schedule: &[ScheduleOp],
    residency_mode: ResidencyMode,
    start_op: usize,
    end_op: usize,
    quant_scratch_bytes: u64,
    decode_scratch_reserved: bool,
) -> ScheduleOptPlan {
    if start_op >= end_op || end_op > schedule.len() {
        return ScheduleOptPlan::default();
    }
    plan_analyzed_range(
        &ScheduleAnalysis::new(graph, schedule),
        residency_mode,
        start_op,
        end_op,
        quant_scratch_bytes,
        decode_scratch_reserved,
    )
}

pub(super) fn plan_analyzed_range(
    analysis: &ScheduleAnalysis<'_>,
    residency_mode: ResidencyMode,
    start_op: usize,
    end_op: usize,
    quant_scratch_bytes: u64,
    decode_scratch_reserved: bool,
) -> ScheduleOptPlan {
    let graph = analysis.graph;
    let schedule = analysis.schedule;
    let ScheduleAnalysis {
        graph_inputs,
        graph_outputs,
        producer,
        consumers,
        last_use,
        ..
    } = analysis;
    let mut opt = ScheduleOptPlan::default();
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

    let slice_overlaps_op_writes = |slice: ArenaSlice,
                                    op_idx: usize,
                                    skip: &BTreeSet<usize>,
                                    gn_silu: &BTreeMap<usize, ArenaSlice>,
                                    mod_quant: &BTreeMap<usize, ValId>,
                                    prologues: &BTreeMap<usize, FusedActPrologueSpec>|
     -> bool {
        if skip.contains(&op_idx)
            || mod_quant.contains_key(&op_idx)
            || prologues.contains_key(&op_idx)
        {
            return false;
        }
        let Some((_, _, _, outs, ws)) = get_compute(op_idx) else {
            return false;
        };
        if let Some(&gn_out) = gn_silu.get(&op_idx) {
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

    // Pass A: Fused `linear_in(Int8) -> Slice(0..ff) + Slice(ff..2*ff) -> SiluMul -> linear_out(Int8)`.
    for idx in start_op..end_op {
        let Some((node_out, k_out, _, outs_out, ws_out)) = get_compute(idx) else {
            continue;
        };
        if k_out != "gemm_int8_mma" {
            continue;
        }
        let OpKind::Linear {
            in_features: ff, ..
        } = &node_out.op
        else {
            continue;
        };
        let ff = *ff;
        if ff == 0 || !ff.is_multiple_of(256) || ff > 32_768 {
            continue;
        }
        let act_val = node_out.inputs[0];
        if graph_outputs.contains(&act_val) || consumers.get(&act_val).map_or(0, Vec::len) != 1 {
            continue;
        }
        let Some(&op_silu) = producer.get(&act_val) else {
            continue;
        };
        if !in_range(op_silu) {
            continue;
        }
        let Some((node_silu, _, _, _, _)) = get_compute(op_silu) else {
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
        let (Some(&op_s0), Some(&op_s1)) = (producer.get(&gate_val), producer.get(&up_val)) else {
            continue;
        };
        if !in_range(op_s0) || !in_range(op_s1) {
            continue;
        }
        let (Some((n0, _, _, _, _)), Some((n1, _, _, _, _))) =
            (get_compute(op_s0), get_compute(op_s1))
        else {
            continue;
        };
        let (
            OpKind::Slice {
                axis: 1,
                start: 0,
                len: l0,
            },
            OpKind::Slice {
                axis: 1,
                start: s1,
                len: l1,
            },
        ) = (&n0.op, &n1.op)
        else {
            continue;
        };
        if *l0 != ff || *s1 != ff || *l1 != ff || n0.inputs[0] != n1.inputs[0] {
            continue;
        }
        let h_val = n0.inputs[0];
        if graph_outputs.contains(&h_val) || consumers.get(&h_val).map_or(0, Vec::len) != 2 {
            continue;
        }
        let Some(h_desc) = graph.value_desc(h_val) else {
            continue;
        };
        if h_desc.dtype != DType::Bf16 || h_desc.shape.len() != 2 || h_desc.shape[1] != 2 * ff {
            continue;
        }
        let rows = h_desc.shape[0];
        let Some((_, need)) = act_quant_layout(WeightEncoding::Int8, rows, ff) else {
            continue;
        };
        let Some(&op_lin_in) = producer.get(&h_val) else {
            continue;
        };
        if !in_range(op_lin_in) {
            continue;
        }
        let Some((node_in, k_in, _, outs_in, _)) = get_compute(op_lin_in) else {
            continue;
        };
        if k_in != "gemm_int8_mma" {
            continue;
        }
        let OpKind::Linear {
            out_features: out_in,
            weight: w_in,
            bias: None,
            ..
        } = &node_in.op
        else {
            continue;
        };
        if *out_in != 2 * ff || w_in.encoding.computed() != WeightEncoding::Int8 {
            continue;
        }
        let h_slice = outs_in[0].1;
        let use_scratch = quant_scratch_bytes >= need;
        let has_safe_ws = use_scratch
            || ws_out.is_some_and(|w| {
                w.len >= need && !ranges_overlap(h_slice.offset, h_slice.len, w.offset, w.len)
            });
        let out_overlaps_h = outs_out
            .iter()
            .any(|(_, os)| ranges_overlap(h_slice.offset, h_slice.len, os.offset, os.len));
        // Unpacking a weight comes before the read.
        let unpacks_over_h = node_out.op.unpacks().is_some()
            && ws_out.is_some_and(|w| ranges_overlap(h_slice.offset, h_slice.len, w.offset, w.len));
        if !has_safe_ws || out_overlaps_h || unpacks_over_h {
            continue;
        }
        let mut safe = true;
        for mid in (op_lin_in + 1)..idx {
            if mid == op_s0 || mid == op_s1 || mid == op_silu {
                continue;
            }
            if slice_overlaps_op_writes(
                h_slice,
                mid,
                &opt.skip_ops,
                &opt.fused_gn_silu,
                &opt.fused_mod_quant,
                &opt.fused_act_prologues,
            ) {
                safe = false;
                break;
            }
        }
        if !safe {
            continue;
        }
        opt.split_linear_in.insert(op_lin_in, ff);
        opt.skip_ops.insert(op_s0);
        opt.skip_ops.insert(op_s1);
        opt.skip_ops.insert(op_silu);
        opt.swiglu_linear_out.insert(idx, (h_slice, rows, ff));
    }

    // Pass B: Fused `Modulate(LayerNorm|RmsNorm, no weight/bias, 2 or 3 inputs) -> [Reshape] -> gemm_int8_mma+`.
    // Handles both shift+scale (`inputs.len() == 3`) AND scale-only (`inputs.len() == 2`) Modulate
    // (including feeding Pass A `split_linear_in` via `cached_quant_act`).
    if quant_scratch_bytes > 0 {
        for idx in start_op..end_op {
            if opt.skip_ops.contains(&idx) {
                continue;
            }
            let Some((node_mod, _, _, _, _)) = get_compute(idx) else {
                continue;
            };
            let OpKind::Modulate {
                norm_kind: NormKind::LayerNorm | NormKind::RmsNorm,
                zero_centered: false,
                weight: None,
                bias: None,
                ..
            } = &node_mod.op
            else {
                continue;
            };
            let has_shift = match node_mod.inputs.len() {
                3 => true,
                2 => false,
                _ => continue,
            };
            let scale_idx = if has_shift { 2 } else { 1 };
            let (Some(x_d), Some(sc_d)) = (
                graph.value_desc(node_mod.inputs[0]),
                graph.value_desc(node_mod.inputs[scale_idx]),
            ) else {
                continue;
            };
            if x_d.dtype != DType::Bf16 || sc_d.dtype != DType::Bf16 {
                continue;
            }
            let Some(&dim) = x_d.shape.last() else {
                continue;
            };
            if dim == 0 || !dim.is_multiple_of(256) || dim > 32_768 {
                continue;
            }
            let (Ok(x_n), Ok(sc_n)) = (x_d.numel(), sc_d.numel()) else {
                continue;
            };
            if x_n == 0 || sc_n == 0 || !x_n.is_multiple_of(dim) || !sc_n.is_multiple_of(dim) {
                continue;
            }
            let (rows, sc_rows) = (x_n / dim, sc_n / dim);
            if sc_rows == 0 || !rows.is_multiple_of(sc_rows) {
                continue;
            }
            if has_shift {
                let Some(sh_d) = graph.value_desc(node_mod.inputs[1]) else {
                    continue;
                };
                if sh_d.dtype != DType::Bf16 || sh_d.numel().ok() != Some(sc_n) {
                    continue;
                }
            }
            let Some((_, need)) = act_quant_layout(WeightEncoding::Int8, rows, dim) else {
                continue;
            };
            if quant_scratch_bytes < need {
                continue;
            }
            let mod_out = node_mod.outputs[0];
            if graph_outputs.contains(&mod_out) {
                continue;
            }
            let (effective_val, skip_r) = match consumers.get(&mod_out).map(Vec::as_slice) {
                Some(&[op_r]) if in_range(op_r) => {
                    if let Some((nr, _, _, _, _)) = get_compute(op_r)
                        && matches!(nr.op, OpKind::Reshape { .. })
                        && !graph_outputs.contains(&nr.outputs[0])
                    {
                        (nr.outputs[0], Some(op_r))
                    } else {
                        (mod_out, None)
                    }
                }
                _ => (mod_out, None),
            };
            let Some(eff_cons) = consumers.get(&effective_val) else {
                continue;
            };
            if eff_cons.is_empty() || !eff_cons.iter().all(|&c| in_range(c)) {
                continue;
            }
            let all_int8_lin = eff_cons.iter().all(|&c| {
                get_compute(c).is_some_and(|(cn, ck, _, _, _)| {
                    ck == "gemm_int8_mma"
                        && cn.inputs.first() == Some(&effective_val)
                        && !cn.inputs[1..].contains(&effective_val)
                        && !opt.swiglu_linear_out.contains_key(&c)
                        && matches!(cn.op, OpKind::Linear { in_features, .. } if in_features == dim)
                        && graph
                            .value_desc(effective_val)
                            .and_then(|d| d.numel().ok())
                            .is_some_and(|n| n.is_multiple_of(dim) && n / dim == rows)
                })
            });
            if !all_int8_lin {
                continue;
            }
            let max_c = *eff_cons.iter().max().unwrap_or(&idx);
            let mut scratch_clean = true;
            for mid in (idx + 1)..=max_c {
                if Some(mid) == skip_r || eff_cons.contains(&mid) || opt.skip_ops.contains(&mid) {
                    continue;
                }
                if opt.fused_mod_quant.contains_key(&mid) || opt.swiglu_linear_out.contains_key(&mid)
                {
                    scratch_clean = false;
                    break;
                }
                if let Some((_, ck, _, _, _)) = get_compute(mid)
                    && matches!(ck, "gemm_int8_mma" | "gemm_fp8_tma")
                {
                    scratch_clean = false;
                    break;
                }
            }
            if !scratch_clean {
                continue;
            }
            opt.fused_mod_quant.insert(idx, effective_val);
            if let Some(r) = skip_r {
                opt.skip_ops.insert(r);
            }
        }
    }

    // Pass C: Fused `GroupNorm -> Silu` (`apply_silu = true`).
    for idx in start_op..end_op {
        if opt.skip_ops.contains(&idx) {
            continue;
        }
        let Some((node_gn, _, ins_gn, _, _)) = get_compute(idx) else {
            continue;
        };
        if !matches!(node_gn.op, OpKind::GroupNorm { .. }) {
            continue;
        }
        let Some(in_d) = graph.value_desc(node_gn.inputs[0]) else {
            continue;
        };
        if !matches!(in_d.dtype, DType::Bf16 | DType::Fp16) {
            continue;
        }
        let gn_out = node_gn.outputs[0];
        if graph_outputs.contains(&gn_out) {
            continue;
        }
        let Some(&[op_silu]) = consumers.get(&gn_out).map(Vec::as_slice) else {
            continue;
        };
        if !in_range(op_silu) || opt.skip_ops.contains(&op_silu) {
            continue;
        }
        let Some((node_silu, _, _, outs_silu, _)) = get_compute(op_silu) else {
            continue;
        };
        if !matches!(node_silu.op, OpKind::Elementwise(ElementwiseOp::Silu))
            || node_silu.inputs.first() != Some(&gn_out)
        {
            continue;
        }
        let silu_out_slice = outs_silu[0].1;
        let mut safe = !overwrites_unread(silu_out_slice, ins_gn[0].1, true);
        for mid in (idx + 1)..op_silu {
            if slice_overlaps_op_writes(
                silu_out_slice,
                mid,
                &opt.skip_ops,
                &opt.fused_gn_silu,
                &opt.fused_mod_quant,
                &opt.fused_act_prologues,
            ) {
                safe = false;
                break;
            }
            if let Some((_, _, ins_m, _, _)) = get_compute(mid)
                && !opt.skip_ops.contains(&mid)
                && ins_m
                    .iter()
                    .any(|(_, s)| ranges_overlap(silu_out_slice.offset, silu_out_slice.len, s.offset, s.len))
            {
                safe = false;
                break;
            }
        }
        if !safe {
            continue;
        }
        opt.fused_gn_silu.insert(idx, silu_out_slice);
        opt.skip_ops.insert(op_silu);
    }

    // Pass D: Zero-copy `Reshape` / contiguous `outer == 1` `Slice` + In-place `QkNormRope`.
    // Never alias a graph input, which may live outside the activation arena.
    for idx in start_op..end_op {
        if opt.skip_ops.contains(&idx)
            || opt.fused_mod_quant.contains_key(&idx)
            || opt.fused_gn_silu.contains_key(&idx)
            || opt.split_linear_in.contains_key(&idx)
            || opt.swiglu_linear_out.contains_key(&idx)
        {
            continue;
        }
        let Some((node, _, ins, outs, _)) = get_compute(idx) else {
            continue;
        };
        match &node.op {
            OpKind::Reshape { .. } => {
                let (in_val, out_val) = (ins[0].0, outs[0].0);
                if graph_outputs.contains(&out_val) || graph_inputs.contains(&in_val) {
                    continue;
                }
                let src = opt.alias_slice.get(&in_val).copied().unwrap_or(ins[0].1);
                let lu = last_use.get(&out_val).copied().unwrap_or(idx);
                if lu >= end_op {
                    continue;
                }
                let clobbered = ((idx + 1)..=lu).any(|mid| {
                    slice_overlaps_op_writes(
                        src,
                        mid,
                        &opt.skip_ops,
                        &opt.fused_gn_silu,
                        &opt.fused_mod_quant,
                        &opt.fused_act_prologues,
                    )
                });
                if !clobbered {
                    opt.alias_slice.insert(out_val, src);
                    opt.skip_ops.insert(idx);
                }
            }
            OpKind::Permute { dims } => {
                let (in_val, out_val) = (ins[0].0, outs[0].0);
                if graph_outputs.contains(&out_val) || graph_inputs.contains(&in_val) {
                    continue;
                }
                let Some(in_d) = graph.value_desc(in_val) else {
                    continue;
                };
                if dims.len() != in_d.shape.len() {
                    continue;
                }
                let mut prev_non_unit: Option<usize> = None;
                let mut is_noop = true;
                for &d in dims {
                    if d >= in_d.shape.len() {
                        is_noop = false;
                        break;
                    }
                    if in_d.shape[d] > 1 {
                        if prev_non_unit.is_some_and(|p| d <= p) {
                            is_noop = false;
                            break;
                        }
                        prev_non_unit = Some(d);
                    }
                }
                if !is_noop {
                    continue;
                }
                let src = opt.alias_slice.get(&in_val).copied().unwrap_or(ins[0].1);
                let lu = last_use.get(&out_val).copied().unwrap_or(idx);
                if lu >= end_op {
                    continue;
                }
                let clobbered = ((idx + 1)..=lu).any(|mid| {
                    slice_overlaps_op_writes(
                        src,
                        mid,
                        &opt.skip_ops,
                        &opt.fused_gn_silu,
                        &opt.fused_mod_quant,
                        &opt.fused_act_prologues,
                    )
                });
                if !clobbered {
                    opt.alias_slice.insert(out_val, src);
                    opt.skip_ops.insert(idx);
                }
            }
            OpKind::Slice { .. } | OpKind::Expand { .. } => {
                let (in_val, out_val) = (ins[0].0, outs[0].0);
                if graph_outputs.contains(&out_val) || graph_inputs.contains(&in_val) {
                    continue;
                }
                let Some(offset) = view_offset(graph, node) else {
                    continue;
                };
                let Some(width) = graph.value_desc(out_val).and_then(|d| d.byte_len().ok()) else {
                    continue;
                };
                let base = opt.alias_slice.get(&in_val).copied().unwrap_or(ins[0].1);
                let src = ArenaSlice {
                    offset: base.offset + offset,
                    len: width,
                    align: base.align,
                    first_def: outs[0].1.first_def,
                    last_use: outs[0].1.last_use,
                };
                let lu = last_use.get(&out_val).copied().unwrap_or(idx);
                if lu >= end_op {
                    continue;
                }
                let clobbered = ((idx + 1)..=lu).any(|mid| {
                    slice_overlaps_op_writes(
                        src,
                        mid,
                        &opt.skip_ops,
                        &opt.fused_gn_silu,
                        &opt.fused_mod_quant,
                        &opt.fused_act_prologues,
                    )
                });
                if !clobbered {
                    opt.alias_slice.insert(out_val, src);
                    opt.skip_ops.insert(idx);
                }
            }
            OpKind::QkNormRope { .. } => {
                for slot in 0..2 {
                    let (in_val, out_val) = (ins[slot].0, outs[slot].0);
                    // Guard #5: never mutate a graph output, a graph input, or any slice
                    // overlapping an already-defined graph output or peer input of this op.
                    if graph_outputs.contains(&out_val)
                        || graph_outputs.contains(&in_val)
                        || graph_inputs.contains(&in_val)
                    {
                        continue;
                    }
                    let src = opt.alias_slice.get(&in_val).copied().unwrap_or(ins[slot].1);
                    let lu = last_use.get(&out_val).copied().unwrap_or(idx);
                    if lu >= end_op {
                        continue;
                    }
                    // Earlier aliases in this range take precedence over the immutable layout.
                    let active_slice = |v: &ValId| {
                        opt.alias_slice.get(v).or_else(|| analysis.original_slices.get(v))
                    };
                    // Reject if `src` overlaps any live graph output (e.g. an upstream value
                    // aliased to `in_val` via Reshape/Slice).
                    let overlaps_graph_output = graph_outputs.difference(&graph.leaving).any(|&go| {
                        let defined_at_or_before = graph_inputs.contains(&go)
                            || producer.get(&go).is_some_and(|&p| p <= idx);
                        defined_at_or_before
                            && active_slice(&go).is_some_and(|gs| {
                                ranges_overlap(src.offset, src.len, gs.offset, gs.len)
                            })
                    });
                    if overlaps_graph_output {
                        continue;
                    }
                    // Reject if `src` overlaps any other input (or the peer output) of this node.
                    let overlaps_peer = ins.iter().enumerate().any(|(j, &(jv, js))| {
                        if j == slot {
                            return false;
                        }
                        let eff = active_slice(&jv).copied().unwrap_or(js);
                        ranges_overlap(src.offset, src.len, eff.offset, eff.len)
                    }) || (slot == 1 && {
                        let eff0 = active_slice(&outs[0].0).copied().unwrap_or(outs[0].1);
                        ranges_overlap(src.offset, src.len, eff0.offset, eff0.len)
                    });
                    if overlaps_peer {
                        continue;
                    }
                    // Safe to mutate `src` in-place iff no later non-skipped op (or Pass A
                    // `swiglu_linear_out` reading `h_slice`) reads any other value overlapping
                    // `src` and no op in `(idx+1..=lu)` writes over `src`.
                    let other_reader = ((idx + 1)..schedule.len()).any(|mid| {
                        if opt.skip_ops.contains(&mid) {
                            return false;
                        }
                        if let Some(&(h_sl, _, _)) = opt.swiglu_linear_out.get(&mid)
                            && ranges_overlap(src.offset, src.len, h_sl.offset, h_sl.len)
                        {
                            return true;
                        }
                        let Some((_, _, m_ins, _, _)) = get_compute(mid) else {
                            return false;
                        };
                        m_ins.iter().any(|&(mv, ms)| {
                            if mv == out_val || producer.get(&mv).is_some_and(|&p| p > idx) {
                                return false;
                            }
                            let eff = active_slice(&mv).copied().unwrap_or(ms);
                            ranges_overlap(src.offset, src.len, eff.offset, eff.len)
                        })
                    });
                    if other_reader {
                        continue;
                    }
                    let clobbered = ((idx + 1)..=lu).any(|mid| {
                        slice_overlaps_op_writes(
                            src,
                            mid,
                            &opt.skip_ops,
                            &opt.fused_gn_silu,
                            &opt.fused_mod_quant,
                            &opt.fused_act_prologues,
                        )
                    });
                    if !clobbered {
                        opt.alias_slice.insert(out_val, src);
                    }
                }
            }
            _ => {}
        }
    }

    // Pass B2 (`fused_act_prologues`, replaces runtime `try_fuse_act_prologue`):
    // General `Modulate` (2- or 3-input, e.g. FP8 or no `quant_act_scratch`) / standalone
    // `SiluMul` prologue fused directly into an immediately following contiguous run of
    // `gemm_int8_mma` / `gemm_fp8_tma` `Linear` ops.
    // Guard #2: NEVER fuse into any op claimed by Pass A (`split_linear_in` / `swiglu_linear_out`),
    // Pass B (`fused_mod_quant`), Pass C (`fused_gn_silu`), or `skip_ops`!
    for idx in start_op..end_op {
        if opt.skip_ops.contains(&idx)
            || opt.fused_mod_quant.contains_key(&idx)
            || opt.fused_gn_silu.contains_key(&idx)
            || opt.split_linear_in.contains_key(&idx)
            || opt.swiglu_linear_out.contains_key(&idx)
        {
            continue;
        }
        let Some((node, _, ins, outs, _)) = get_compute(idx) else {
            continue;
        };
        if node.outputs.len() != 1 || outs.len() != 1 || node.inputs.iter().any(|input| graph.unwritten.contains(input)) {
            continue;
        }
        let out_val = node.outputs[0];
        if graph_outputs.contains(&out_val) {
            continue;
        }
        let Some(all_uses) = consumers.get(&out_val) else {
            continue;
        };
        let total_uses = all_uses.len();
        if total_uses == 0 {
            continue;
        }

        let resolved_in = |i: usize| -> (ValId, ArenaSlice) {
            let (v, s) = ins[i];
            (v, opt.alias_slice.get(&v).copied().unwrap_or(s))
        };

        let (kind, input_vals, m, k) = match &node.op {
            OpKind::Modulate {
                eps,
                norm_kind,
                zero_centered: false,
                weight: None,
                bias: None,
            } => {
                let Some(in_desc) = node.inputs.first().and_then(|&v| graph.value_desc(v)) else {
                    continue;
                };
                if in_desc.dtype != DType::Bf16 {
                    continue;
                }
                let Some(&k) = in_desc.shape.last() else {
                    continue;
                };
                if k == 0 || !k.is_multiple_of(8) {
                    continue;
                }
                let Ok(numel) = in_desc.numel() else {
                    continue;
                };
                if numel == 0 || !numel.is_multiple_of(k) {
                    continue;
                }
                let m = numel / k;
                let has_shift = match node.inputs.len() {
                    3 => true,
                    2 => false,
                    _ => continue,
                };
                let scale_idx = if has_shift { 2 } else { 1 };
                let Some(scale_desc) = graph.value_desc(node.inputs[scale_idx]) else {
                    continue;
                };
                if scale_desc.dtype != DType::Bf16 {
                    continue;
                }
                let Ok(scale_numel) = scale_desc.numel() else {
                    continue;
                };
                if scale_numel == 0 || !scale_numel.is_multiple_of(k) {
                    continue;
                }
                let scale_rows = scale_numel / k;
                if !m.is_multiple_of(scale_rows) {
                    continue;
                }
                let Ok(rows_per_entry) = i32::try_from(m / scale_rows) else {
                    continue;
                };
                if rows_per_entry <= 0 {
                    continue;
                }
                let scale_stride = if scale_rows > 1 { k as i64 } else { 0 };
                let (shift_stride, ivals) = if has_shift {
                    let Some(sh_desc) = graph.value_desc(node.inputs[1]) else {
                        continue;
                    };
                    if sh_desc.dtype != DType::Bf16 || sh_desc.numel().ok() != Some(scale_numel) {
                        continue;
                    }
                    let ss = if scale_rows > 1 { k as i64 } else { 0 };
                    (ss, vec![resolved_in(0), resolved_in(1), resolved_in(2)])
                } else {
                    (0, vec![resolved_in(0), resolved_in(1)])
                };
                (
                    FusedActPrologueKind::Modulate {
                        norm_kind: *norm_kind,
                        eps: *eps,
                        has_shift,
                        rows_per_entry,
                        scale_stride,
                        shift_stride,
                    },
                    ivals,
                    m,
                    k,
                )
            }
            OpKind::SiluMul => {
                if node.inputs.len() != 2 {
                    continue;
                }
                let (Some(d0), Some(d1)) = (
                    graph.value_desc(node.inputs[0]),
                    graph.value_desc(node.inputs[1]),
                ) else {
                    continue;
                };
                if d0.dtype != DType::Bf16 || d1.dtype != DType::Bf16 || d0.shape != d1.shape {
                    continue;
                }
                let Some(&k) = d0.shape.last() else {
                    continue;
                };
                if k == 0 || !k.is_multiple_of(8) {
                    continue;
                }
                let Ok(numel) = d0.numel() else {
                    continue;
                };
                if numel == 0 || !numel.is_multiple_of(k) {
                    continue;
                }
                let m = numel / k;
                (
                    FusedActPrologueKind::SiluMul,
                    vec![resolved_in(0), resolved_in(1)],
                    m,
                    k,
                )
            }
            _ => continue,
        };

        let Some((_, need_ws)) = act_quant_layout(WeightEncoding::Int8, m, k) else {
            continue;
        };
        let mut consumer_ops = Vec::new();
        let mut common_kernel: Option<&str> = None;
        let mut valid_run = true;
        for next_idx in (idx + 1)..end_op {
            // Never fuse into an op claimed by another pass (especially Pass A `split_linear_in`,
            // which does NOT consume `pending_act_prologue`!).
            if opt.skip_ops.contains(&next_idx)
                || opt.split_linear_in.contains_key(&next_idx)
                || opt.swiglu_linear_out.contains_key(&next_idx)
                || opt.fused_mod_quant.contains_key(&next_idx)
                || opt.fused_gn_silu.contains_key(&next_idx)
            {
                break;
            }
            let Some((next_node, next_kid, next_in, next_out, next_ws)) = get_compute(next_idx)
            else {
                break;
            };
            if next_node.inputs.first().copied() != Some(out_val) {
                break;
            }
            if next_node.inputs[1..].contains(&out_val) {
                valid_run = false;
                break;
            }
            let OpKind::Linear { in_features, .. } = &next_node.op else {
                valid_run = false;
                break;
            };
            if !matches!(next_kid, "gemm_int8_mma" | "gemm_fp8_tma") || *in_features != k {
                valid_run = false;
                break;
            }
            if let Some(ck) = common_kernel {
                if ck != next_kid {
                    valid_run = false;
                    break;
                }
            } else {
                common_kernel = Some(next_kid);
            }
            let Some(next_in_desc) = graph.value_desc(out_val) else {
                valid_run = false;
                break;
            };
            if next_in_desc.dtype != DType::Bf16 || next_in_desc.numel().ok() != Some(m * k) {
                valid_run = false;
                break;
            }
            if next_in.first().map(|&(v, _)| v) != Some(out_val) {
                valid_run = false;
                break;
            }
            // Workspace check: either dedicated `quant_act_scratch` suffices, or `next_ws`
            // suffices AND does not overlap any prologue input arena slice.
            let uses_scratch = quant_scratch_bytes >= need_ws;
            // Unpacking a weight comes before the read.
            if !uses_scratch || next_node.op.unpacks().is_some() {
                let Some(ws_s) = next_ws else {
                    valid_run = false;
                    break;
                };
                if (!uses_scratch && ws_s.len < need_ws)
                    || input_vals
                        .iter()
                        .any(|(_, s)| ranges_overlap(ws_s.offset, ws_s.len, s.offset, s.len))
                {
                    valid_run = false;
                    break;
                }
            }
            let Some((_, raw_out_s)) = next_out.first() else {
                valid_run = false;
                break;
            };
            let out_s = opt
                .alias_slice
                .get(&next_out[0].0)
                .copied()
                .unwrap_or(*raw_out_s);
            if input_vals
                .iter()
                .any(|(_, s)| ranges_overlap(out_s.offset, out_s.len, s.offset, s.len))
            {
                valid_run = false;
                break;
            }
            consumer_ops.push(next_idx);
            if consumer_ops.len() == total_uses {
                break;
            }
        }
        if !valid_run || consumer_ops.len() != total_uses {
            continue;
        }
        let out_slice = opt.alias_slice.get(&out_val).copied().unwrap_or(outs[0].1);
        opt.fused_act_prologues.insert(
            idx,
            FusedActPrologueSpec {
                kind,
                out_val,
                out_slice,
                input_vals,
                m,
                k,
                consumer_ops,
            },
        );
    }

    // Pass E: Segmented row-broadcast elimination for `Concat(axis=0)` of `Expand([1, D] -> [N, D])`
    // (including nested `Concat` for B=2 CFG). Skips materializing `[S, D]` modulation buffers and
    // streams `[1, D]` segment parameters directly from L1 cache in fused Modulate & GateResidual.
    struct SegCand {
        op_idx: usize,
        dim: usize,
        // `(src_producer_op_opt, src_val, src_slice_1xD, seg_rows)`
        segs: Vec<(Option<usize>, ValId, ArenaSlice, usize)>,
        is_concat: bool,
    }
    let mut seg_cands: BTreeMap<ValId, SegCand> = BTreeMap::new();
    for idx in start_op..end_op {
        if opt.skip_ops.contains(&idx) {
            continue;
        }
        let Some((node, _, ins, outs, _)) = get_compute(idx) else {
            continue;
        };
        match &node.op {
            OpKind::Expand {
                target_shape: shape,
            } if shape.len() == 2 && ins.len() == 1 && outs.len() == 1 => {
                let (in_val, out_val) = (ins[0].0, outs[0].0);
                if graph_outputs.contains(&out_val) {
                    continue;
                }
                let Some(in_d) = graph.value_desc(in_val) else {
                    continue;
                };
                if in_d.dtype != DType::Bf16
                    || in_d.shape.len() != 2
                    || in_d.shape[0] != 1
                    || in_d.shape[1] != shape[1]
                    || shape[0] == 0
                {
                    continue;
                }
                let src_sl = opt.alias_slice.get(&in_val).copied().unwrap_or(ins[0].1);
                let src_prod = producer.get(&in_val).copied();
                seg_cands.insert(
                    out_val,
                    SegCand {
                        op_idx: idx,
                        dim: shape[1],
                        segs: vec![(src_prod, in_val, src_sl, shape[0])],
                        is_concat: false,
                    },
                );
            }
            OpKind::Concat {
                axis: 0,
                update_in0_tail: false,
                has_snap_out: false,
            } if !ins.is_empty() && outs.len() == 1 => {
                let out_val = outs[0].0;
                if graph_outputs.contains(&out_val) {
                    continue;
                }
                let Some(out_d) = graph.value_desc(out_val) else {
                    continue;
                };
                if out_d.dtype != DType::Bf16 || out_d.shape.len() != 2 {
                    continue;
                }
                let dim = out_d.shape[1];
                let mut flat = Vec::new();
                let mut all_ok = true;
                for &(in_val, _) in ins {
                    let Some(c) = seg_cands.get(&in_val) else {
                        all_ok = false;
                        break;
                    };
                    if c.dim != dim {
                        all_ok = false;
                        break;
                    }
                    flat.extend_from_slice(&c.segs);
                }
                let total_rows: usize = flat.iter().map(|s| s.3).sum();
                if all_ok && total_rows == out_d.shape[0] {
                    seg_cands.insert(
                        out_val,
                        SegCand {
                            op_idx: idx,
                            dim,
                            segs: flat,
                            is_concat: true,
                        },
                    );
                }
            }
            _ => {}
        }
    }
    if !seg_cands.is_empty() {
        let mut valid_seg: BTreeSet<ValId> = seg_cands
            .iter()
            .filter_map(|(&v, c)| c.is_concat.then_some(v))
            .collect();
        // Check base slice non-clobbering up to each candidate's last use.
        valid_seg.retain(|&v| {
            let c = &seg_cands[&v];
            let lu = last_use.get(&v).copied().unwrap_or(c.op_idx);
            if lu >= end_op {
                return false;
            }
            let all_cons_in_range = consumers
                .get(&v)
                .is_some_and(|cs| !cs.is_empty() && cs.iter().all(|&op| in_range(op)));
            if !all_cons_in_range {
                return false;
            }
            c.segs.iter().all(|&(src_prod, _, src_sl, _)| {
                let start_check = src_prod.map_or(start_op, |p| p + 1);
                !(start_check..=lu).any(|mid| {
                    slice_overlaps_op_writes(
                        src_sl,
                        mid,
                        &opt.skip_ops,
                        &opt.fused_gn_silu,
                        &opt.fused_mod_quant,
                        &opt.fused_act_prologues,
                    )
                })
            })
        });
        // Fixpoint: keep only candidates whose EVERY consumer explicitly supports segmented
        // broadcast AND matches exact `(x_rows == seg_total_rows, x_dim == seg_dim)` (Guard #3).
        // Never blindly accept generic `opt.skip_ops.contains(&op_c)` (e.g. a Pass-D aliased
        // `Reshape` still relies on this Concat's arena buffer!).
        loop {
            let prev_len = valid_seg.len();
            let snapshot = valid_seg.clone();
            valid_seg.retain(|&v| {
                let cand = &seg_cands[&v];
                let my_segs = &cand.segs;
                let seg_dim = cand.dim;
                let seg_total_rows: usize = my_segs.iter().map(|s| s.3).sum();
                let Some(cs) = consumers.get(&v) else {
                    return false;
                };
                cs.iter().all(|&op_c| {
                    if opt.skip_ops.contains(&op_c) {
                        return false;
                    }
                    let Some((cn, _, _, c_outs, _)) = get_compute(op_c) else {
                        return false;
                    };
                    let is_seg_modulate = opt.fused_mod_quant.contains_key(&op_c)
                        || (!opt.fused_act_prologues.contains_key(&op_c)
                            && matches!(
                                cn.op,
                                OpKind::Modulate {
                                    norm_kind: NormKind::LayerNorm | NormKind::RmsNorm,
                                    zero_centered: false,
                                    weight: None,
                                    bias: None,
                                    ..
                                }
                            )
                            && cn.inputs.len() == 3);
                    if is_seg_modulate {
                        // Guard #3: `x` must not be `v`, and `x_rows` MUST equal `seg_total_rows`!
                        if cn.inputs.first() == Some(&v) {
                            return false;
                        }
                        let Some(x_d) = cn.inputs.first().and_then(|&xv| graph.value_desc(xv))
                        else {
                            return false;
                        };
                        let Ok(x_n) = x_d.numel() else {
                            return false;
                        };
                        if x_d.dtype != DType::Bf16
                            || x_d.shape.last() != Some(&seg_dim)
                            || !x_n.is_multiple_of(seg_dim)
                            || x_n / seg_dim != seg_total_rows
                        {
                            return false;
                        }
                        match cn.inputs.len() {
                            3 => {
                                if cn.inputs[1] != v && cn.inputs[2] != v {
                                    return false;
                                }
                                let other = if cn.inputs[1] == v {
                                    cn.inputs[2]
                                } else {
                                    cn.inputs[1]
                                };
                                snapshot.contains(&other)
                                    && seg_cands[&other].dim == seg_dim
                                    && seg_cands[&other].segs.len() == my_segs.len()
                                    && seg_cands[&other]
                                        .segs
                                        .iter()
                                        .zip(my_segs.iter())
                                        .all(|(a, b)| a.3 == b.3)
                            }
                            2 => cn.inputs[1] == v,
                            _ => false,
                        }
                    } else if matches!(
                        cn.op,
                        OpKind::GateResidual {
                            mode: GateMode::Linear
                        }
                    ) && cn.inputs.len() >= 3
                        && cn.inputs[2] == v
                        && cn.inputs[0] != v
                        && cn.inputs[1] != v
                    {
                        // Guard #3: require exact `(x_rows == seg_total_rows, x_dim == seg_dim)`
                        // and matching `y` shape/dtype.
                        let (Some(x_d), Some(y_d)) = (
                            graph.value_desc(cn.inputs[0]),
                            graph.value_desc(cn.inputs[1]),
                        ) else {
                            return false;
                        };
                        let Ok(x_n) = x_d.numel() else {
                            return false;
                        };
                        x_d.dtype == DType::Bf16
                            && y_d.dtype == DType::Bf16
                            && x_d.shape == y_d.shape
                            && x_d.shape.last() == Some(&seg_dim)
                            && x_n.is_multiple_of(seg_dim)
                            && x_n / seg_dim == seg_total_rows
                    } else if matches!(
                        cn.op,
                        OpKind::Concat {
                            axis: 0,
                            update_in0_tail: false,
                            has_snap_out: false,
                        }
                    )
                        && c_outs.first().is_some_and(|(ov, _)| snapshot.contains(ov))
                    {
                        true
                    } else {
                        false
                    }
                })
            });
            if valid_seg.len() == prev_len {
                break;
            }
        }
        // Commit validated segmented broadcasts & skip their Concat producers.
        for &v in &valid_seg {
            let c = &seg_cands[&v];
            opt.segmented_broadcast.insert(
                v,
                c.segs
                    .iter()
                    .map(|&(_, src_val, src_slice, rows)| SegmentedSlice {
                        src_val,
                        src_slice,
                        rows,
                    })
                    .collect(),
            );
            opt.skip_ops.insert(c.op_idx);
        }
        // Guard #4: skip a non-concat `Expand` ONLY if every consumer is specifically a `Concat`
        // whose output `ValId` was absorbed into `valid_seg` (NEVER skip an `Expand` whose
        // consumer is a Pass-D-aliased `Reshape`/`Slice`!).
        for (&v, c) in &seg_cands {
            if !c.is_concat
                && !graph_outputs.contains(&v)
                && consumers.get(&v).is_some_and(|cs| {
                    !cs.is_empty()
                        && cs.iter().all(|&op_c| {
                            get_compute(op_c).is_some_and(|(cn, _, _, c_outs, _)| {
                                matches!(
                                    cn.op,
                                    OpKind::Concat {
                                        axis: 0,
                                        update_in0_tail: false,
                                        has_snap_out: false,
                                    }
                                )
                                    && c_outs
                                        .first()
                                        .is_some_and(|(ov, _)| valid_seg.contains(ov))
                            })
                        })
                })
            {
                opt.skip_ops.insert(c.op_idx);
            }
        }
    }

    // Passes F0–F7 / F_SSM_CONV / F_GDN_DECAY / F_GDN_F32 / F_SIGMOID_GATE:
    // Planned BEFORE `check::verify_schedule` (`GEMINI-NEXT-11` §2 #2).
    opt.decode_fusions = decode::plan_analyzed_fusions(
        analysis,
        residency_mode,
        start_op,
        end_op,
        &opt,
        quant_scratch_bytes,
        decode_scratch_reserved,
    );

    opt
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::exec::check::{CheckError, verify_schedule};
    use crate::exec::graph::{GraphBuilder, PrecisionReq, TensorDesc, WeightRef};
    use crate::exec::kernels::{ExecTarget, KernelChoice};
    use crate::exec::planner::{HardwareBudget, VmmHandleRole, compile_plan_ladder_prepared};

    fn cuda_target() -> ExecTarget {
        ExecTarget::Sm90
    }

    fn int8_weight(slot: &str, key: &str, out_f: usize, in_f: usize) -> WeightRef {
        let bytes = WeightEncoding::Int8
            .quant_layout(&[out_f, in_f])
            .expect("int8 layout")
            .bytes;
        WeightRef::new(slot, key, bytes, WeightEncoding::Int8)
    }

    fn bf16_weight(slot: &str, key: &str, elems: usize) -> WeightRef {
        WeightRef::new(slot, key, (elems * 2) as u64, WeightEncoding::Bf16)
    }

    fn big_budget() -> HardwareBudget {
        HardwareBudget {
            usable_vram_bytes: 8 * 1024 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 24.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        }
    }

    fn compile_cuda_plan(graph: &OpGraph) -> crate::exec::planner::CompiledPlan {
        compile_cuda_ladder(graph).primary().expect("primary plan").clone()
    }

    pub(in crate::exec) fn compile_cuda_ladder(graph: &OpGraph) -> crate::exec::planner::PlanLadder {
        compile_cuda_ladder_within(graph, &big_budget())
    }

    fn compile_cuda_ladder_within(graph: &OpGraph, budget: &HardwareBudget) -> crate::exec::planner::PlanLadder {
        compile_plan_ladder_prepared(
            graph,
            cuda_target(),
            budget,
            |node: &OpNode, choice: &KernelChoice| {
                if matches!(
                    choice.workspace_query.as_deref(),
                    Some("quantize_int8_hadamard" | "quantize_fp8_rowwise")
                ) && let OpKind::Linear { in_features, .. } = &node.op
                    && let Some(d) = node.inputs.first().and_then(|&v| graph.value_desc(v))
                    && let Ok(n) = d.numel()
                    && let Some((_, need)) = act_quant_layout(WeightEncoding::Int8, n / (*in_features).max(1), *in_features)
                {
                    return Ok(need);
                }
                if choice.workspace_query.as_deref() == Some("ggml_linear_workspace_bytes")
                    && let OpKind::Linear {
                        in_features,
                        out_features,
                        ..
                    } = &node.op
                    && let Some(d) = node.inputs.first().and_then(|&v| graph.value_desc(v))
                    && let Ok(n) = d.numel()
                {
                    let m = n / (*in_features).max(1);
                    let f32_need = ((m * (*out_features) * 4) as u64).next_multiple_of(256);
                    let q8_need =
                        ((m * crate::exec::ggml_types::GgmlType::q8_1_row_bytes(*in_features)) as u64)
                            .next_multiple_of(256);
                    return Ok(f32_need.saturating_add(q8_need).saturating_add(4096));
                }
                if choice.workspace_query.as_deref() == Some("argmax_workspace_bytes")
                    && let Some(d) = node.inputs.first().and_then(|&v| graph.value_desc(v))
                    && let Ok(vocab) = d.numel()
                {
                    let max_blocks = vocab.div_ceil(2048).clamp(1, 1024);
                    return Ok(((vocab * 4) as u64)
                        .next_multiple_of(256)
                        .saturating_add(
                            ((max_blocks * 4) as u64)
                                .next_multiple_of(256)
                                .saturating_mul(2),
                        ));
                }
                Ok(0)
            },
        )
        .expect("compile CUDA plan ladder")
    }

    fn ggml_q8_0_weight(slot: &str, key: &str, out_f: usize, in_f: usize) -> WeightRef {
        let bytes = WeightEncoding::GgmlQ8_0
            .device_bytes(&[out_f, in_f])
            .expect("q8_0 bytes");
        WeightRef::new(slot, key, bytes, WeightEncoding::GgmlQ8_0)
    }

    #[test]
    fn nvfp4_projections_of_one_input_share_it_quantized() {
        let bytes = WeightEncoding::NvFp4.quant_layout(&[256, 256]).unwrap().bytes;
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![40, 256], DType::Bf16));
        for key in ["q", "k", "v"] {
            let w = WeightRef::new("model", key, bytes, WeightEncoding::NvFp4);
            let y = gb.linear(key, x, 256, 256, w, None, PrecisionReq::for_weight_encoding(WeightEncoding::NvFp4));
            gb.mark_output(y);
        }
        let graph = gb.finish().unwrap();
        let ladder = compile_plan_ladder_prepared(&graph, ExecTarget::Sm120, &big_budget(), |_, choice| {
            assert_eq!(choice.workspace_query.as_deref(), Some("quantize_nvfp4"));
            Ok(act_quant_layout(WeightEncoding::NvFp4, 40, 256).unwrap().1)
        });
        // 40 rows are 48 of values and 128 of scales.
        assert_eq!(ladder.unwrap().primary().unwrap().quant_act_scratch_bytes, 48 * 128 + 128 * 16);
    }

    fn push_scale_only_modulate(
        gb: &mut GraphBuilder,
        name: &str,
        x: ValId,
        scale: ValId,
        desc: TensorDesc,
    ) -> ValId {
        gb.push_op(
            name,
            OpKind::Modulate {
                eps: CanonicalF32::new(1e-6),
                norm_kind: NormKind::LayerNorm,
                weight: None,
                bias: None,
                zero_centered: false,
            },
            vec![x, scale],
            vec![(format!("{name}.out"), desc)],
            PrecisionReq::default(),
            &[],
            &[],
        )[0]
    }

    fn push_reshape(gb: &mut GraphBuilder, name: &str, x: ValId, shape: Vec<usize>) -> ValId {
        let desc = TensorDesc::contiguous(shape.clone(), DType::Bf16);
        gb.push_op(
            name,
            OpKind::Reshape {
                target_shape: shape,
            },
            vec![x],
            vec![(format!("{name}.out"), desc)],
            PrecisionReq::default(),
            &[],
            &[],
        )[0]
    }

    fn push_slice(
        gb: &mut GraphBuilder,
        name: &str,
        x: ValId,
        axis: usize,
        start: usize,
        len: usize,
        out_shape: Vec<usize>,
    ) -> ValId {
        let desc = TensorDesc::contiguous(out_shape, DType::Bf16);
        gb.push_op(
            name,
            OpKind::Slice { axis, start, len },
            vec![x],
            vec![(format!("{name}.out"), desc)],
            PrecisionReq::default(),
            &[],
            &[],
        )[0]
    }

    fn push_expand(gb: &mut GraphBuilder, name: &str, x: ValId, shape: Vec<usize>) -> ValId {
        let desc = TensorDesc::contiguous(shape.clone(), DType::Bf16);
        gb.push_op(
            name,
            OpKind::Expand {
                target_shape: shape,
            },
            vec![x],
            vec![(format!("{name}.out"), desc)],
            PrecisionReq::default(),
            &[],
            &[],
        )[0]
    }

    fn push_concat(
        gb: &mut GraphBuilder,
        name: &str,
        xs: Vec<ValId>,
        axis: usize,
        out_shape: Vec<usize>,
    ) -> ValId {
        let desc = TensorDesc::contiguous(out_shape, DType::Bf16);
        gb.push_op(
            name,
            OpKind::Concat {
                axis,
                update_in0_tail: false,
                has_snap_out: false,
            },
            xs,
            vec![(format!("{name}.out"), desc)],
            PrecisionReq::default(),
            &[],
            &[],
        )[0]
    }

    fn push_add(gb: &mut GraphBuilder, name: &str, a: ValId, b: ValId, shape: Vec<usize>) -> ValId {
        let desc = TensorDesc::contiguous(shape, DType::Bf16);
        gb.push_op(
            name,
            OpKind::Elementwise(ElementwiseOp::Add),
            vec![a, b],
            vec![(format!("{name}.out"), desc)],
            PrecisionReq::default(),
            &[],
            &[],
        )[0]
    }

    thread_local! {
        static ANALYSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    pub(super) fn analyzed() {
        ANALYSES.set(ANALYSES.get() + 1);
    }

    #[test]
    fn streaming_plans_analyze_once_per_schedule() {
        let mut gb = GraphBuilder::new();
        let mut x = gb.input("x", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        for i in 0..6 {
            let block = gb.block_enter(format!("layer.{i}"));
            let weight = bf16_weight("model", &format!("layer.{i}.weight"), 256 * 256);
            x = gb.linear(
                format!("proj.{i}"),
                x,
                256,
                256,
                weight,
                None,
                PrecisionReq::default(),
            );
            gb.block_exit(block);
        }
        gb.mark_output(x);
        let graph = gb.finish().unwrap();
        ANALYSES.set(0);
        let ladder = compile_cuda_ladder(&graph);
        assert_eq!(ANALYSES.get(), 0);
        let plans = ladder.plans().unwrap();
        assert!(plans.iter().any(|p| p.segment_opts.len() > 1));
        assert_eq!(ANALYSES.get(), plans.len());

        for plan in plans {
            verify_schedule(&graph, plan).expect("each fallback must verify");
            for segment in &plan.segment_opts {
                let independent = plan_schedule_opt_range_for_mode(
                    &graph,
                    &plan.schedule,
                    plan.residency_mode,
                    segment.start_op,
                    segment.end_op,
                    plan.quant_act_scratch_bytes,
                    true,
                );
                assert_eq!(segment.plan, independent);
            }
        }
    }

    #[test]
    fn schedule_analysis_keeps_cross_range_readers_and_local_aliases() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![4, 64], DType::Bf16));
        let sum = push_add(&mut gb, "sum", x, x, vec![4, 64]);
        let view = push_reshape(&mut gb, "view", sum, vec![1, 4, 64]);
        let gated = gb.silu_mul("gate", view, view, PrecisionReq::default());
        let back = push_reshape(&mut gb, "back", gated, vec![4, 64]);
        let out = push_add(&mut gb, "out", back, sum, vec![4, 64]);
        gb.mark_output(x);
        gb.mark_output(out);
        let graph = gb.finish().unwrap();
        let plan = compile_cuda_plan(&graph);
        let schedule = &plan.schedule;
        let analysis = ScheduleAnalysis::new(&graph, schedule);
        let mode = ResidencyMode::FullResident;

        assert_eq!(analysis.consumers[&view], [2, 2]);
        assert_eq!(analysis.last_use[&sum], 4);
        assert_eq!(analysis.last_use[&x], schedule.len());
        assert_eq!(analysis.last_use[&out], schedule.len());
        assert!(analysis.silu_mul_inputs.contains(&view));

        // The whole range can alias the reshape. Ending before the consumer must
        // keep it materialized, independent of the order in which ranges are planned.
        let limited = plan_analyzed_range(&analysis, mode, 0, 2, 0, true);
        assert!(!limited.skip_ops.contains(&1));
        assert!(!limited.alias_slice.contains_key(&view));
        let full = plan_analyzed_range(&analysis, mode, 0, 5, 0, true);
        assert!(full.skip_ops.contains(&1));
        assert_eq!(full.alias_slice[&view], analysis.original_slices[&sum]);
        assert_eq!(plan_analyzed_range(&analysis, mode, 0, 2, 0, true), limited);
        assert_eq!(plan_schedule_opt_range(&graph, schedule, 0, 5, 0), full);
        assert_eq!(plan_schedule_opt_range(&graph, schedule, 2, 2, 0), ScheduleOptPlan::default());
        assert_eq!(
            plan_decode_fusions(&graph, schedule, mode, 0, schedule.len() + 1, &full, 0, true),
            DecodeFusionPlan::default()
        );
    }

    /// Edge Case #1 (`GEMINI-NEXT-9` §3.4):
    /// A request tensor (`graph.inputs`) passed directly to `Modulate` -> `gemm_int8_mma`.
    /// Also verifies Pass D never aliases a `graph.inputs` value (`Reshape` / `Slice`).
    #[test]
    fn edge_case_1_request_tensor_passed_directly_to_modulate_and_reshape() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x_req", TensorDesc::contiguous(vec![4, 256], DType::Bf16));
        let shift = gb.input("shift_req", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        let scale = gb.input("scale_req", TensorDesc::contiguous(vec![1, 256], DType::Bf16));

        let m = gb.modulate(
            "mod_direct",
            x,
            shift,
            scale,
            1e-6,
            NormKind::LayerNorm,
            None,
            None,
            PrecisionReq::default(),
        );
        let w = int8_weight("dit", "proj.weight", 256, 256);
        let y = gb.linear(
            "proj",
            m,
            256,
            256,
            w,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::Int8),
        );
        // Also reshape a direct graph input -> must NOT be skipped/aliased by Pass D!
        let xr = push_reshape(&mut gb, "reshape_direct", x, vec![1, 4, 256]);
        let xr2 = push_reshape(&mut gb, "reshape_back", xr, vec![4, 256]);
        let out = push_add(&mut gb, "add", y, xr2, vec![4, 256]);
        gb.mark_output(out);
        let graph = gb.finish().expect("finish graph");

        let plan = compile_cuda_plan(&graph);
        verify_schedule(&graph, &plan).expect("verify_schedule must pass");

        // QuantActScratch must be reserved inside the plan and counted in peak VRAM.
        assert!(plan.quant_act_scratch_bytes > 0);
        assert!(plan.vmm_reservations.iter().any(|r| {
            r.role == VmmHandleRole::QuantActScratch
                && r.aligned_bytes >= plan.quant_act_scratch_bytes
        }));
        assert_eq!(plan.segment_opts.len(), 1);
        let opt = &plan.segment_opts[0].plan;
        // Pass B fused Modulate (op 0) even though inputs are direct graph.inputs.
        assert!(opt.fused_mod_quant.contains_key(&0));
        // Pass D must NOT alias `xr` (whose input `x` is a direct graph input!).
        assert!(
            !opt.alias_slice.contains_key(&xr),
            "Pass D must never alias a direct graph.inputs tensor"
        );
        assert!(
            !opt.skip_ops.contains(&2),
            "Reshape consuming a direct graph.inputs tensor must not be skipped"
        );
    }

    /// Edge Case #2 (`GEMINI-NEXT-9` §3.4):
    /// A scale-only `Modulate` (`inputs.len() == 2`) feeding a merged SwiGLU
    /// (`linear_in(2*ff) -> Slice(0..ff) + Slice(ff..2*ff) -> SiluMul -> linear_out(ff)`).
    /// Must stay sound BOTH when `quant_act_scratch > 0` (Pass B fuses it -> `cached_quant_act`)
    /// AND when `quant_act_scratch == 0` (Pass B2 refuses to fuse into `split_linear_in`!).
    #[test]
    fn edge_case_2_scale_only_modulate_feeding_merged_swiglu() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![4, 256], DType::Bf16));
        let scale = gb.input("scale", TensorDesc::contiguous(vec![1, 256], DType::Bf16));

        let m = push_scale_only_modulate(
            &mut gb,
            "mod_scale_only",
            x,
            scale,
            TensorDesc::contiguous(vec![4, 256], DType::Bf16),
        );
        let w_in = int8_weight("dit", "mlp.in.weight", 512, 256);
        let h = gb.linear(
            "mlp_in",
            m,
            256,
            512,
            w_in,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::Int8),
        );
        let gate = push_slice(&mut gb, "gate", h, 1, 0, 256, vec![4, 256]);
        let up = push_slice(&mut gb, "up", h, 1, 256, 256, vec![4, 256]);
        let act = gb.silu_mul("swiglu", gate, up, PrecisionReq::default());
        let w_out = int8_weight("dit", "mlp.out.weight", 256, 256);
        let out = gb.linear(
            "mlp_out",
            act,
            256,
            256,
            w_out,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::Int8),
        );
        gb.mark_output(out);
        let graph = gb.finish().expect("finish graph");

        let plan = compile_cuda_plan(&graph);
        verify_schedule(&graph, &plan).expect("verify_schedule");

        // Regime A: `quant_act_scratch > 0` — Pass A merges SwiGLU, Pass B fuses scale-only
        // Modulate cleanly into `fused_mod_quant`, and Pass B2 does NOT collide!
        let opt_with_scratch = &plan.segment_opts[0].plan;
        assert!(opt_with_scratch.split_linear_in.contains_key(&1));
        assert!(opt_with_scratch.swiglu_linear_out.contains_key(&5));
        assert!(
            opt_with_scratch.fused_mod_quant.contains_key(&0),
            "Pass B should fuse scale-only Modulate cleanly via cached_quant_act"
        );
        assert!(
            !opt_with_scratch.fused_act_prologues.contains_key(&0),
            "Pass B2 must never claim an op already handled by Pass B"
        );

        // Regime B: `quant_scratch_bytes == 0` — Pass B cannot run; Pass A may still merge SwiGLU
        // via workspace, and Pass B2 MUST NOT fuse scale-only Modulate into `split_linear_in`!
        let end_compute = plan.schedule.len() - 1;
        let opt_no_scratch =
            plan_schedule_opt_range(&graph, &plan.schedule, 0, end_compute, 0);
        assert!(
            !opt_no_scratch.fused_mod_quant.contains_key(&0),
            "Pass B requires quant_act_scratch"
        );
        if opt_no_scratch.split_linear_in.contains_key(&1) {
            assert!(
                !opt_no_scratch.fused_act_prologues.contains_key(&0),
                "Pass B2 MUST refuse to fuse Modulate into Pass A split_linear_in!"
            );
        }
    }

    /// Edge Case #3 (`GEMINI-NEXT-9` §3.4):
    /// Pass E when segment rows (`4`) and `x` rows (`8`) differ on BOTH `Modulate` (fused in
    /// Pass B) and `GateResidual(Linear)` — Pass E MUST refuse to eliminate the `Concat`.
    #[test]
    fn edge_case_3_pass_e_refuses_when_segment_rows_differ_from_x_rows() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![8, 256], DType::Bf16));
        let y = gb.input("y", TensorDesc::contiguous(vec![8, 256], DType::Bf16));
        let sh0 = gb.input("sh0", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        let sh1 = gb.input("sh1", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        let sc0 = gb.input("sc0", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        let sc1 = gb.input("sc1", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        let g0 = gb.input("g0", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        let g1 = gb.input("g1", TensorDesc::contiguous(vec![1, 256], DType::Bf16));

        // 2 + 2 = 4 segment rows, whereas x has 8 rows (broadcast factor 2).
        let sh_e0 = push_expand(&mut gb, "sh_e0", sh0, vec![2, 256]);
        let sh_e1 = push_expand(&mut gb, "sh_e1", sh1, vec![2, 256]);
        let sh_cat = push_concat(&mut gb, "sh_cat", vec![sh_e0, sh_e1], 0, vec![4, 256]);

        let sc_e0 = push_expand(&mut gb, "sc_e0", sc0, vec![2, 256]);
        let sc_e1 = push_expand(&mut gb, "sc_e1", sc1, vec![2, 256]);
        let sc_cat = push_concat(&mut gb, "sc_cat", vec![sc_e0, sc_e1], 0, vec![4, 256]);

        let m = gb.modulate(
            "mod_bcast",
            x,
            sh_cat,
            sc_cat,
            1e-6,
            NormKind::LayerNorm,
            None,
            None,
            PrecisionReq::default(),
        );
        let w = int8_weight("dit", "w.weight", 256, 256);
        let lin = gb.linear(
            "lin",
            m,
            256,
            256,
            w,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::Int8),
        );

        // Also GateResidual(Linear) with 4-row gate vs 8-row x/y.
        let g_e0 = push_expand(&mut gb, "g_e0", g0, vec![2, 256]);
        let g_e1 = push_expand(&mut gb, "g_e1", g1, vec![2, 256]);
        let g_cat = push_concat(&mut gb, "g_cat", vec![g_e0, g_e1], 0, vec![4, 256]);
        let out = gb.gate_residual(
            "gate_res",
            y,
            lin,
            g_cat,
            GateMode::Linear,
            PrecisionReq::default(),
        );
        gb.mark_output(out);
        let graph = gb.finish().expect("finish graph");

        let plan = compile_cuda_plan(&graph);
        verify_schedule(&graph, &plan).expect("verify_schedule");

        let opt = &plan.segment_opts[0].plan;
        assert!(
            !opt.segmented_broadcast.contains_key(&sh_cat),
            "Pass E must refuse sh_cat when seg rows (4) != x rows (8)"
        );
        assert!(
            !opt.segmented_broadcast.contains_key(&sc_cat),
            "Pass E must refuse sc_cat when seg rows (4) != x rows (8)"
        );
        assert!(
            !opt.segmented_broadcast.contains_key(&g_cat),
            "Pass E must refuse g_cat on GateResidual when seg rows (4) != x rows (8)"
        );
    }

    /// Edge Case #4 (`GEMINI-NEXT-9` §3.4):
    /// A non-concat `Expand` whose only consumer is a Pass-D-aliased `Reshape` must NOT be
    /// skipped by Pass E! Also verifies a `Concat` whose consumer is an aliased `Reshape` is not
    /// skipped by Pass E.
    #[test]
    fn edge_case_4_expand_and_concat_feeding_aliased_reshape_are_not_skipped() {
        let mut gb = GraphBuilder::new();
        let a = gb.input("a", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        let b = gb.input("b", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        let x = gb.input("x", TensorDesc::contiguous(vec![1, 4, 256], DType::Bf16));

        // Expand -> Reshape (aliased & skipped by Pass D) -> Add
        let exp = push_expand(&mut gb, "exp_solo", a, vec![4, 256]);
        let reshaped_exp = push_reshape(&mut gb, "reshape_exp", exp, vec![1, 4, 256]);
        let sum1 = push_add(&mut gb, "add1", x, reshaped_exp, vec![1, 4, 256]);

        // Expand + Expand -> Concat -> Reshape (aliased & skipped by Pass D) -> Add
        let e0 = push_expand(&mut gb, "e0", a, vec![2, 256]);
        let e1 = push_expand(&mut gb, "e1", b, vec![2, 256]);
        let cat = push_concat(&mut gb, "cat", vec![e0, e1], 0, vec![4, 256]);
        let reshaped_cat = push_reshape(&mut gb, "reshape_cat", cat, vec![1, 4, 256]);
        let out = push_add(&mut gb, "add2", sum1, reshaped_cat, vec![1, 4, 256]);
        gb.mark_output(out);
        let graph = gb.finish().expect("finish graph");

        let plan = compile_cuda_plan(&graph);
        verify_schedule(&graph, &plan).expect("verify_schedule");

        let opt = &plan.segment_opts[0].plan;
        // Pass D skipped both Reshapes (op 1 and op 6).
        assert!(
            opt.skip_ops.contains(&1),
            "reshape_exp should be aliased by Pass D"
        );
        assert!(
            opt.skip_ops.contains(&6),
            "reshape_cat should be aliased by Pass D"
        );
        // Pass E MUST NOT skip `exp_solo` (op 0) or `cat` (op 5) or `e0`/`e1` (ops 3/4)!
        assert!(
            !opt.skip_ops.contains(&0),
            "Expand whose only consumer is an aliased Reshape must NOT be skipped!"
        );
        assert!(
            !opt.skip_ops.contains(&5),
            "Concat whose consumer is an aliased Reshape must NOT be skipped!"
        );
        assert!(!opt.skip_ops.contains(&3) && !opt.skip_ops.contains(&4));
    }

    /// One token's slices, and an expand that repeats nothing, are read where they lie, also when
    /// other values are written before their reader comes.
    #[test]
    fn small_values_stay_for_their_views() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![1, 260], DType::Bf16));
        let both = push_add(&mut gb, "both", x, x, vec![1, 260]);
        let low = push_slice(&mut gb, "low", both, 1, 0, 256, vec![1, 256]);
        let inject = push_slice(&mut gb, "inject", both, 1, 256, 4, vec![1, 4]);
        let doubled = push_add(&mut gb, "doubled", low, low, vec![1, 256]);
        let weight = push_reshape(&mut gb, "weight", doubled, vec![1, 4, 64]);
        let same = push_expand(&mut gb, "same", weight, vec![1, 4, 64]);
        let mut streams = push_reshape(&mut gb, "streams", low, vec![1, 4, 64]);
        for i in 0..4 {
            streams = push_add(
                &mut gb,
                &format!("between.{i}"),
                streams,
                streams,
                vec![1, 4, 64],
            );
        }
        let scaled = push_add(&mut gb, "scaled", streams, same, vec![1, 4, 64]);
        let injected = push_add(&mut gb, "injected", inject, inject, vec![1, 4]);
        gb.mark_output(scaled);
        gb.mark_output(injected);
        let graph = gb.finish().expect("finish graph");
        let plan = compile_cuda_plan(&graph);
        verify_schedule(&graph, &plan).expect("verify_schedule");
        let opt = &plan.segment_opts[0].plan;
        for (idx, node) in graph.nodes.iter().enumerate() {
            let view = matches!(node.op, OpKind::Slice { .. } | OpKind::Expand { .. });
            assert!(
                !view || opt.skip_ops.contains(&idx),
                "{} is copied",
                node.name
            );
        }
    }

    /// Edge Case #5 (`GEMINI-NEXT-9` §3.4):
    /// In-place `QkNormRope` when its input `q_proj` is also a `graph.outputs` value must NOT
    /// alias `q_rope` onto `q_proj`'s slice (which would overwrite the graph output in-place!).
    #[test]
    fn edge_case_5_inplace_qknorm_rope_refuses_when_input_is_graph_output() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![1, 4, 2, 64], DType::Bf16));
        let cos = gb.input("cos", TensorDesc::contiguous(vec![4, 32], DType::F32));
        let sin = gb.input("sin", TensorDesc::contiguous(vec![4, 32], DType::F32));

        // Create internal q_proj and k_proj (not graph.inputs), then mark q_proj as a graph output!
        let q_proj = push_add(&mut gb, "q_proj", x, x, vec![1, 4, 2, 64]);
        let k_proj = push_add(&mut gb, "k_proj", x, x, vec![1, 4, 2, 64]);
        let qw = bf16_weight("dit", "q_norm.weight", 64);
        let kw = bf16_weight("dit", "k_norm.weight", 64);
        let qk_outs = gb.push_op(
            "qk_rope",
            OpKind::QkNormRope {
                heads: 2,
                kv_heads: 2,
                head_dim: 64,
                eps: CanonicalF32::new(1e-6),
                interleaved: false,
                q_weight: qw,
                k_weight: kw,
            },
            vec![q_proj, k_proj, cos, sin],
            vec![
                (
                    "q_rope".to_owned(),
                    TensorDesc::contiguous(vec![1, 4, 2, 64], DType::Bf16),
                ),
                (
                    "k_rope".to_owned(),
                    TensorDesc::contiguous(vec![1, 4, 2, 64], DType::Bf16),
                ),
            ],
            PrecisionReq::default(),
            &[],
            &[],
        );
        let (q_rope, k_rope) = (qk_outs[0], qk_outs[1]);
        let out = push_add(&mut gb, "out", q_rope, k_rope, vec![1, 4, 2, 64]);
        // Mark BOTH `q_proj` (input to QkNormRope) AND `out` as graph outputs!
        gb.mark_output(q_proj);
        gb.mark_output(out);
        let graph = gb.finish().expect("finish graph");

        let plan = compile_cuda_plan(&graph);
        verify_schedule(&graph, &plan).expect("verify_schedule");

        let opt = &plan.segment_opts[0].plan;
        assert!(
            !opt.alias_slice.contains_key(&q_rope),
            "QkNormRope must NOT overwrite q_proj in-place when q_proj is a graph output!"
        );
        // Meanwhile k_proj is NOT a graph output and has no other readers, so k_rope CAN run in-place.
        assert!(
            opt.alias_slice.contains_key(&k_rope),
            "k_rope should still safely run in-place when k_proj is internal and dead"
        );
    }

    /// Negative control (`§3.3`): tampering with `QuantActScratch` reservation or `segment_opts`
    /// MUST be caught by `verify_schedule` before execution.
    #[test]
    fn verify_schedule_rejects_unbacked_quant_scratch_and_tampered_segment_opts() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![4, 256], DType::Bf16));
        let sc = gb.input("sc", TensorDesc::contiguous(vec![1, 256], DType::Bf16));
        let m = push_scale_only_modulate(
            &mut gb,
            "m",
            x,
            sc,
            TensorDesc::contiguous(vec![4, 256], DType::Bf16),
        );
        let w = int8_weight("dit", "proj.weight", 256, 256);
        let y = gb.linear(
            "proj",
            m,
            256,
            256,
            w,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::Int8),
        );
        gb.mark_output(y);
        let graph = gb.finish().expect("finish graph");

        let plan = compile_cuda_plan(&graph);
        verify_schedule(&graph, &plan).expect("untampered plan passes");

        // 1. Strip QuantActScratch VMM reservation -> must fail with BackingOutOfBounds.
        let mut no_scratch_res = plan.clone();
        no_scratch_res
            .vmm_reservations
            .retain(|r| r.role != VmmHandleRole::QuantActScratch);
        let err1 = verify_schedule(&graph, &no_scratch_res).expect_err("missing scratch res");
        assert!(matches!(err1, CheckError::BackingOutOfBounds { .. }), "got {err1:?}");

        // 2. Tamper segment_opts to skip a live non-skippable Linear op -> must fail.
        let mut bad_skip = plan.clone();
        bad_skip.segment_opts[0].plan.skip_ops.insert(1);
        let err2 = verify_schedule(&graph, &bad_skip).expect_err("illegal skip_op");
        assert!(matches!(err2, CheckError::InvalidScheduleOpt { .. }), "got {err2:?}");
    }

    /// `cr-529`: a prompt paid for the merged output of a one-token step, once for each of its rows.
    #[test]
    fn only_a_one_token_step_has_room_for_merged_outputs() {
        const D: usize = 256;
        let scratch = |rows: usize| {
            let mut gb = GraphBuilder::new();
            let x = gb.input("x", TensorDesc::contiguous(vec![rows, D], DType::Bf16));
            let w = ggml_q8_0_weight("llm", "ffn_up.weight", D, D);
            let encoding = PrecisionReq::for_weight_encoding(WeightEncoding::GgmlQ8_0);
            let y = gb.linear("ffn_up", x, D, D, w, None, encoding);
            gb.mark_output(y);
            let graph = gb.finish().unwrap();
            let plan = compile_cuda_plan(&graph);
            verify_schedule(&graph, &plan).unwrap();
            full_resident_decode_scratch(&graph, &plan.arena)
        };
        assert_eq!(scratch(1).fused_out_bytes, 4 * D as u64);
        let prompt = scratch(4096);
        assert_eq!(prompt.fused_out_bytes, 0);
        assert!(prompt.ggml_quant_bytes > 0);
    }

    /// `GEMINI-NEXT-11` §2 #2: Planner plans decode fusions (Pass F1 sibling Linear, Pass F3/F3b
    /// GGML SwiGLU, Pass F0 Linear->Argmax, Pass F5 BF16 Add+RmsNorm, Pass F_SIGMOID_GATE)
    /// BEFORE `verify_schedule`, and `check.rs::verify_schedule` explicitly rejects tampered
    /// decode fusions (Pass-D sliced sibling Linear `#5470`, overlapping `fused_out_scratch`
    /// spans, orphan `decode_fusions.skip_ops`, overlapping SwiGLU workspace, and overlapping F5
    /// output/residual slices).
    #[test]
    fn planner_owned_decode_fusions_verify_and_reject_tampered_invariants() {
        const D: usize = 256;

        // 1. Sibling BF16 linears feeding Pass-D removed Slices (Klein `#5470` pattern):
        //    planner MUST refuse Pass F1, AND injecting a tampered F1 plan MUST be rejected by
        //    `verify_schedule`!
        let mut gb_sliced = GraphBuilder::new();
        let temb = gb_sliced.input("temb", TensorDesc::contiguous(vec![1, D], DType::Bf16));
        let x = gb_sliced.input("x", TensorDesc::contiguous(vec![1, 32, D], DType::Bf16));
        let w_e = bf16_weight("dit", "early.weight", 2 * D * D);
        let w_s = bf16_weight("dit", "single.weight", 2 * D * D);
        let early = gb_sliced.linear("early", temb, D, 2 * D, w_e.clone(), None, PrecisionReq::default());
        let single = gb_sliced.linear("single", temb, D, 2 * D, w_s.clone(), None, PrecisionReq::default());
        let sh0 = push_slice(&mut gb_sliced, "sh0", early, 1, 0, D, vec![1, D]);
        let sc0 = push_slice(&mut gb_sliced, "sc0", early, 1, D, D, vec![1, D]);
        let h0 = gb_sliced.modulate("m0", x, sh0, sc0, 1e-6, NormKind::LayerNorm, None, None, PrecisionReq::default());
        let sh1 = push_slice(&mut gb_sliced, "sh1", single, 1, 0, D, vec![1, D]);
        let sc1 = push_slice(&mut gb_sliced, "sc1", single, 1, D, D, vec![1, D]);
        let h1 = gb_sliced.modulate("m1", h0, sh1, sc1, 1e-6, NormKind::LayerNorm, None, None, PrecisionReq::default());
        gb_sliced.mark_output(h1);
        let g_sliced = gb_sliced.finish().expect("finish sliced graph");
        let plan_sliced = compile_cuda_plan(&g_sliced);
        verify_schedule(&g_sliced, &plan_sliced).expect("clean sliced plan verifies");
        assert!(
            plan_sliced.segment_opts[0]
                .plan
                .decode_fusions
                .fused_sibling_linear
                .is_empty(),
            "planner Pass F1 must refuse sibling-Linear fusion when outputs feed Pass-D removed Slices"
        );

        // Tamper `#5470`: inject a fake FusedSiblingLinearPlan over ops [0, 1] despite their
        // Pass-D removed Slice consumers -> `verify_schedule` MUST reject it!
        let mut tampered_klein = plan_sliced.clone();
        let df_k = &mut tampered_klein.segment_opts[0].plan.decode_fusions;
        df_k.skip_ops.insert(1);
        df_k.fused_sibling_linear.insert(
            0,
            FusedSiblingLinearPlan {
                in_val: temb,
                in_features: D,
                total_out: 4 * D,
                dtype: DType::Bf16,
                weight_enc: WeightEncoding::Bf16,
                is_ggml: false,
                keep_f32: false,
                act_out_aligned_bytes: ((4 * D * 2) as u64).next_multiple_of(256),
                required_fused_scratch_bytes: ((4 * D * 2) as u64).next_multiple_of(256),
                max_last_use: 7,
                members: vec![
                    FusedSiblingLinearMember {
                        op_idx: 0,
                        out_val: early,
                        aliases: Vec::new(),
                        out_features: 2 * D,
                        byte_off: 0,
                        weight: w_e,
                    },
                    FusedSiblingLinearMember {
                        op_idx: 1,
                        out_val: single,
                        aliases: Vec::new(),
                        out_features: 2 * D,
                        byte_off: (2 * D * 2) as u64,
                        weight: w_s,
                    },
                ],
            },
        );
        let err_klein = verify_schedule(&g_sliced, &tampered_klein)
            .expect_err("verify_schedule MUST reject sibling-Linear fusion feeding Pass-D removed Slice");
        assert!(
            matches!(err_klein, CheckError::InvalidScheduleOpt { .. }),
            "expected InvalidScheduleOpt for #5470 tampered sibling linear, got {err_klein:?}"
        );

        // 2. Clean LLM-style decode graph exercising Pass F1 (sibling Linear with Pass-D Reshape),
        //    Pass F5 (BF16 Add + RmsNorm), Pass F_SIGMOID_GATE (Mul + Sigmoid), Pass F3/F3b
        //    (GGML SwiGLU -> ffn_down), and Pass F0 (GGML Linear -> Argmax).
        let mut gb = GraphBuilder::new();
        let x0 = gb.input("x0", TensorDesc::contiguous(vec![1, D], DType::Bf16));
        let res = gb.input("res", TensorDesc::contiguous(vec![1, D], DType::Bf16));
        let w_norm = bf16_weight("llm", "norm.weight", D);
        let u = push_add(&mut gb, "res_add", res, x0, vec![1, D]);
        let h_norm = gb.rms_norm("norm", u, 1e-6, Some(w_norm), PrecisionReq::default());

        // Sibling BF16 projections with Pass-D Reshape aliases feeding Sigmoid + Mul (F_SIGMOID_GATE).
        let w_a = bf16_weight("llm", "proj_a.weight", D * D);
        let w_b = bf16_weight("llm", "proj_b.weight", D * D);
        let pa = gb.linear("proj_a", h_norm, D, D, w_a, None, PrecisionReq::default());
        let pb = gb.linear("proj_b", h_norm, D, D, w_b, None, PrecisionReq::default());
        let pa_r = push_reshape(&mut gb, "pa_r", pa, vec![1, 1, D]);
        let pb_r = push_reshape(&mut gb, "pb_r", pb, vec![1, 1, D]);
        let sig = gb.push_op(
            "gate_sig",
            OpKind::Elementwise(ElementwiseOp::Sigmoid),
            vec![pb_r],
            vec![("gate_sig.out".to_owned(), TensorDesc::contiguous(vec![1, 1, D], DType::Bf16))],
            PrecisionReq::default(),
            &[],
            &[],
        )[0];
        let gated = gb.push_op(
            "gate_mul",
            OpKind::Elementwise(ElementwiseOp::Mul),
            vec![pa_r, sig],
            vec![("gate_mul.out".to_owned(), TensorDesc::contiguous(vec![1, 1, D], DType::Bf16))],
            PrecisionReq::default(),
            &[],
            &[],
        )[0];
        let gated_2d = push_reshape(&mut gb, "gated_2d", gated, vec![1, D]);

        // GGML Q8_0 SwiGLU -> ffn_down -> lm_head -> Argmax.
        let w_gate = ggml_q8_0_weight("llm", "ffn_gate.weight", D, D);
        let w_up = ggml_q8_0_weight("llm", "ffn_up.weight", D, D);
        let w_down = ggml_q8_0_weight("llm", "ffn_down.weight", D, D);
        let w_lm = ggml_q8_0_weight("llm", "lm_head.weight", D, D);
        let g_out = gb.linear(
            "ffn_gate",
            gated_2d,
            D,
            D,
            w_gate,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::GgmlQ8_0),
        );
        let u_out = gb.linear(
            "ffn_up",
            gated_2d,
            D,
            D,
            w_up,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::GgmlQ8_0),
        );
        let sw = gb.silu_mul("swiglu", g_out, u_out, PrecisionReq::default());
        let dn = gb.linear(
            "ffn_down",
            sw,
            D,
            D,
            w_down,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::GgmlQ8_0),
        );
        let logits = gb.linear(
            "lm_head",
            dn,
            D,
            D,
            w_lm,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::GgmlQ8_0),
        );
        let tok = gb.push_op(
            "argmax",
            OpKind::Argmax,
            vec![logits],
            vec![("tok".to_owned(), TensorDesc::contiguous(vec![1], DType::I32))],
            PrecisionReq::default(),
            &[],
            &[],
        )[0];
        gb.mark_output(tok);
        let graph = gb.finish().expect("finish decode graph");

        let plan = compile_cuda_plan(&graph);
        verify_schedule(&graph, &plan).expect("planner-owned decode fusions must verify cleanly");
        let df = &plan.segment_opts[0].plan.decode_fusions;
        assert_eq!(df.fused_add_rmsnorm_bf16.len(), 1, "Pass F5 Add+RmsNorm planned");
        assert_eq!(df.fused_sibling_linear.len(), 1, "Pass F1 sibling Linear planned");
        assert_eq!(df.fused_sigmoid_gate.len(), 1, "Pass F_SIGMOID_GATE planned");
        assert_eq!(df.fused_ggml_swiglu.len(), 1, "Pass F3/F3b GGML SwiGLU planned");
        assert!(
            df.fused_ggml_swiglu.values().next().unwrap().direct_f32_to_next_down,
            "Pass F3b direct_f32_to_next_down planned"
        );
        assert_eq!(df.fused_linear_argmax.len(), 1, "Pass F0 Linear->Argmax planned");
        // What they need beside the arena is the plan's own, and in its peak.
        let need = full_resident_decode_scratch(&graph, &plan.arena);
        assert_eq!(need, estimate_full_resident_decode_scratch(&graph, &plan.schedule));
        assert!(need.mirror_bytes > 0 && need.fused_out_bytes > 0);
        let reserved: u64 = plan
            .vmm_reservations
            .iter()
            .filter(|r| r.role == VmmHandleRole::DecodeScratch)
            .map(|r| r.aligned_bytes)
            .sum();
        assert!(reserved >= need.total_bytes());
        assert_eq!(plan.vmm_reservations.iter().map(|r| r.aligned_bytes).sum::<u64>(), plan.peak_total_vram_bytes);
        // One byte short of it, none of the steps that need it are merged.
        let short = HardwareBudget { usable_vram_bytes: plan.peak_total_vram_bytes - 1, ..big_budget() };
        let short = compile_cuda_ladder_within(&graph, &short);
        let short = short.primary().expect("primary plan");
        assert_eq!(short.residency_mode, ResidencyMode::FullResident);
        assert!(short.vmm_reservations.iter().all(|r| r.role != VmmHandleRole::DecodeScratch));
        let merged = &short.segment_opts[0].plan.decode_fusions;
        assert!(merged.fused_sibling_linear.is_empty());
        assert!(merged.fused_ggml_swiglu.values().all(|f| !f.direct_f32_to_next_down));

        // Negative control A: orphan op injected into `decode_fusions.skip_ops` -> rejected!
        let mut orphan_skip = plan.clone();
        orphan_skip.segment_opts[0]
            .plan
            .decode_fusions
            .skip_ops
            .insert(0);
        let err_a = verify_schedule(&graph, &orphan_skip)
            .expect_err("orphan op in decode_fusions.skip_ops must fail");
        assert!(matches!(err_a, CheckError::InvalidScheduleOpt { .. }), "got {err_a:?}");

        // Negative control B: overlapping `fused_out_scratch` span (extend sibling linear's
        // `max_last_use` into F3b SwiGLU's `[op_silu..=op_dn]` span) -> rejected!
        let mut overlap_scratch = plan.clone();
        let sw_op = *df.fused_ggml_swiglu.keys().next().unwrap();
        let sib_mut = overlap_scratch.segment_opts[0]
            .plan
            .decode_fusions
            .fused_sibling_linear
            .values_mut()
            .next()
            .unwrap();
        sib_mut.max_last_use = sw_op;
        let err_b = verify_schedule(&graph, &overlap_scratch)
            .expect_err("overlapping fused_out_scratch span must fail");
        assert!(matches!(err_b, CheckError::InvalidScheduleOpt { .. }), "got {err_b:?}");

        // Negative control C: F5 `norm_out_slice` tampered to overlap `res_add` output slice -> rejected!
        let mut bad_f5 = plan.clone();
        let add_out_slice = match &plan.schedule[0] {
            ScheduleOp::ComputeNode { output_slices, .. } => output_slices[0].1,
            _ => panic!("expected ComputeNode at op 0"),
        };
        bad_f5.segment_opts[0]
            .plan
            .decode_fusions
            .fused_add_rmsnorm_bf16
            .values_mut()
            .next()
            .unwrap()
            .norm_out_slice = add_out_slice;
        let err_c = verify_schedule(&graph, &bad_f5)
            .expect_err("Pass F5 norm_out_slice overlapping u_sl must fail");
        assert!(matches!(err_c, CheckError::InvalidScheduleOpt { .. }), "got {err_c:?}");

        // Negative control D: F3 `gate_ws_slice` tampered to overlap `x_slice` -> rejected!
        let mut bad_f3 = plan.clone();
        let sw_mut = bad_f3.segment_opts[0]
            .plan
            .decode_fusions
            .fused_ggml_swiglu
            .values_mut()
            .next()
            .unwrap();
        sw_mut.gate_ws_slice = Some(sw_mut.x_slice);
        let err_d = verify_schedule(&graph, &bad_f3)
            .expect_err("Pass F3 gate_ws_slice overlapping x_slice must fail");
        assert!(matches!(err_d, CheckError::InvalidScheduleOpt { .. }), "got {err_d:?}");
    }

    #[test]
    fn query_and_key_norms_with_a_weight_for_each_head_stay_out_of_the_attention() {
        use crate::author::net::{MemoryWeightResolver, Net};
        use crate::exec::graph::AttentionMask;
        // As many of each as leaves the merge's four outputs apart in memory, which it asks for.
        const HEADS: usize = 8;
        const KV_HEADS: usize = 4;
        const DIM: usize = 64;
        let half = |rows: usize, heads: usize| TensorDesc::contiguous(vec![1, rows, heads, DIM], DType::Bf16);
        let one = |dtype: DType| TensorDesc::contiguous(vec![1], dtype);
        let inputs = [
            ("q", half(1, HEADS)), ("k", half(1, KV_HEADS)), ("v", half(1, KV_HEADS)), ("k_kept", half(128, KV_HEADS)), ("v_kept", half(128, KV_HEADS)),
            ("kept", one(DType::I64)), ("asked", one(DType::I64)), ("all", one(DType::I32)), ("pos", one(DType::I32)),
        ];
        let one_token = |for_q: usize, for_k: usize| {
            let mut known = MemoryWeightResolver::new();
            known.insert_shaped("llm", "q.weight", [for_q], WeightEncoding::Bf16).unwrap();
            known.insert_shaped("llm", "k.weight", [for_k], WeightEncoding::Bf16).unwrap();
            let graph = Net::record_multi_with_slot("llm", &inputs, &known, |n, x| {
                let q = n.rms_norm_with_weight("q", "q.weight", &[for_q], x[0], 1e-6, false)?;
                let k = n.rms_norm_with_weight("k", "k.weight", &[for_k], x[1], 1e-6, false)?;
                let (q, k) = (n.rope_pos_sections(q, x[8], DIM, false, 1e4, [0; 4])?, n.rope_pos_sections(k, x[8], DIM, false, 1e4, [0; 4])?);
                let out = n.kv_attention(
                    "attn", q, Some(k), Some(x[2]), Some(x[3]), Some(x[4]), Some(x[5]), x[6], Some(x[7]), Some(x[8]), true, HEADS, KV_HEADS, DIM,
                    AttentionMask::Causal, None, None, None, 0, 0, None,
                )?;
                Ok(vec![out])
            })
            .unwrap();
            let plan = compile_cuda_plan(&graph);
            verify_schedule(&graph, &plan).unwrap();
            (graph, plan)
        };
        let merged = |plan: &crate::exec::planner::CompiledPlan| plan.segment_opts[0].plan.decode_fusions.parallel_qk_attn.len();
        let (_, shared) = one_token(DIM, DIM);
        assert_eq!(merged(&shared), 1);
        for (for_q, for_k) in [(HEADS * DIM, DIM), (DIM, KV_HEADS * DIM)] {
            let (graph, mut by_head) = one_token(for_q, for_k);
            assert_eq!(merged(&by_head), 0);
            by_head.segment_opts = shared.segment_opts.clone();
            let refused = verify_schedule(&graph, &by_head).unwrap_err().to_string();
            assert!(refused.contains("parallel QK op kinds or ordering violated"), "{refused}");
        }
    }

    /// Regression test for RTX 4090 uncapped vs 6 GiB cap MiniMax-H3 `SSIM 0.889` parity bug:
    /// 1. `required_quant_act_scratch_bytes` must NOT inflate for single-consumer non-prologue
    ///    `gemm_int8_mma` linears (e.g. `to_out.0` `[S, 7168]`) that use their own arena workspace.
    /// 2. Across `FullResident`, tight `PartialResidentPin` (RTX 4090 24 GiB boundary), tight
    ///    `FullResident` boundary, and tight `FullDoubleBuffered` (6 GiB boundary), the planner
    ///    must reserve `QuantActScratch` rather than greedily pinning 1 extra block at the cost of
    ///    silently dropping Pass B (`fused_mod_quant`) and introducing BF16 truncation drift.
    /// 3. Extreme floor caps where even `FullDoubleBuffered + QuantActScratch` cannot fit must
    ///    still succeed without inflating `min_floor_bytes`.
    #[test]
    fn partial_resident_pin_reserves_quant_act_scratch_and_preserves_pass_b_across_caps() {
        const MIB: u64 = 1024 * 1024;
        const NUM_BLOCKS: usize = 6;
        const ROWS: usize = 4096;
        const H: usize = 512;
        const INNER: usize = 4096;

        let mut gb = GraphBuilder::new();
        let mut cur = gb.input("x", TensorDesc::contiguous(vec![ROWS, H], DType::Bf16));
        let shift = gb.input("shift", TensorDesc::contiguous(vec![1, H], DType::Bf16));
        let scale = gb.input("scale", TensorDesc::contiguous(vec![1, H], DType::Bf16));

        for i in 0..NUM_BLOCKS {
            let blk = gb.block_enter(format!("transformer_blocks.{i}"));
            let m = gb.modulate(
                format!("b{i}.mod1"),
                cur,
                shift,
                scale,
                1e-6,
                NormKind::RmsNorm,
                None,
                None,
                PrecisionReq::default(),
            );
            let wq = int8_weight("dit", &format!("b{i}.to_q.weight"), INNER, H);
            let wk = int8_weight("dit", &format!("b{i}.to_k.weight"), INNER, H);
            let wo = int8_weight("dit", &format!("b{i}.to_out.weight"), H, INNER);
            let q = gb.linear(
                format!("b{i}.to_q"),
                m,
                H,
                INNER,
                wq,
                None,
                PrecisionReq::for_weight_encoding(WeightEncoding::Int8),
            );
            let k = gb.linear(
                format!("b{i}.to_k"),
                m,
                H,
                INNER,
                wk,
                None,
                PrecisionReq::for_weight_encoding(WeightEncoding::Int8),
            );
            let qk = push_add(&mut gb, &format!("b{i}.qk"), q, k, vec![ROWS, INNER]);
            // Single-consumer non-prologue linear with 8x larger `in_features` (like H3 `to_out.0`).
            let o = gb.linear(
                format!("b{i}.to_out"),
                qk,
                INNER,
                H,
                wo,
                None,
                PrecisionReq::for_weight_encoding(WeightEncoding::Int8),
            );
            cur = push_add(&mut gb, &format!("b{i}.res"), cur, o, vec![ROWS, H]);
            gb.block_exit(blk);
        }
        gb.mark_output(cur);
        let graph = gb.finish().expect("finish multi-block H3-shaped graph");

        let compile_sm89 = |cap_bytes: u64| -> crate::exec::planner::CompiledPlan {
            let budget = HardwareBudget {
                usable_vram_bytes: cap_bytes,
                vram_cap_bytes: Some(cap_bytes),
                pcie_h2d_gbps: 24.0,
                steps: 8,
                block_compute_ms_hint: 5.0,
            };
            let ladder = compile_plan_ladder_prepared(
                &graph,
                ExecTarget::Sm89,
                &budget,
                |node: &OpNode, choice: &KernelChoice| {
                    if matches!(
                        choice.workspace_query.as_deref(),
                        Some("quantize_int8_hadamard" | "quantize_fp8_rowwise")
                    ) && let OpKind::Linear { in_features, .. } = &node.op
                        && let Some(d) = node.inputs.first().and_then(|&v| graph.value_desc(v))
                        && let Ok(n) = d.numel()
                        && let Some((_, need)) =
                            act_quant_layout(WeightEncoding::Int8, n / (*in_features).max(1), *in_features)
                    {
                        return Ok(need);
                    }
                    Ok(0)
                },
            )
            .expect("compile Sm89 plan ladder");
            ladder.primary().expect("primary plan").clone()
        };
        let fused_mod_quant_count = |p: &crate::exec::planner::CompiledPlan| -> usize {
            p.segment_opts
                .iter()
                .map(|s| s.plan.fused_mod_quant.len())
                .sum()
        };

        let (_, need_h) = act_quant_layout(WeightEncoding::Int8, ROWS, H).expect("act_quant_layout(WeightEncoding::Int8, ROWS, H)");
        let (_, need_inner) = act_quant_layout(WeightEncoding::Int8, ROWS, INNER).expect("act_quant_layout(WeightEncoding::Int8, ROWS, INNER)");
        assert!(need_inner > need_h);

        // 1. Uncapped (5090-like): FullResident with exact `need_h` (NOT inflated to `need_inner`).
        let plan_full = compile_sm89(8 * 1024 * MIB);
        verify_schedule(&graph, &plan_full).expect("uncapped plan verifies");
        assert_eq!(plan_full.residency_mode, ResidencyMode::FullResident);
        assert_eq!(plan_full.quant_act_scratch_bytes, need_h);
        assert_eq!(fused_mod_quant_count(&plan_full), NUM_BLOCKS);

        let quant_vmm: u64 = plan_full
            .vmm_reservations
            .iter()
            .filter(|r| r.role == VmmHandleRole::QuantActScratch)
            .map(|r| r.aligned_bytes)
            .sum();
        assert_eq!(quant_vmm, 4 * MIB);
        let pinned_non_block_vmm =
            crate::exec::planner::round_vmm_window(graph.pinned_weight_bytes)
                .expect("round pinned non-block");
        let base_fixed = plan_full.arena.vmm_window_bytes + pinned_non_block_vmm;
        let block_vmm = 8 * MIB;
        assert_eq!(
            plan_full.peak_total_vram_bytes,
            base_fixed + (NUM_BLOCKS as u64) * block_vmm + quant_vmm
        );

        // 2. Tight PartialResidentPin cap (RTX 4090 24 GiB uncapped boundary): leaves only 2 MiB
        //    (< 4 MiB quant_vmm) above k=3 (5 blocks in VRAM). Must reserve QuantActScratch and
        //    pick k=2 instead of greedily pinning k=3 with quant_act_scratch_bytes == 0.
        let cap_4090_like = base_fixed + 5 * block_vmm + 2 * MIB;
        let plan_4090 = compile_sm89(cap_4090_like);
        verify_schedule(&graph, &plan_4090).expect("4090-like plan verifies");
        assert_eq!(
            plan_4090.residency_mode,
            ResidencyMode::PartialResidentPin {
                resident_blocks: 2,
                ring_slots: 2,
            }
        );
        assert_eq!(plan_4090.quant_act_scratch_bytes, need_h);
        assert_eq!(fused_mod_quant_count(&plan_4090), NUM_BLOCKS);

        // 3. Tight FullResident boundary: FullResident fits only without QuantActScratch (2 MiB
        //    slack < 4 MiB quant_vmm). Must prefer PartialResidentPin(k=3) with QuantActScratch.
        let cap_full_tight = base_fixed + (NUM_BLOCKS as u64) * block_vmm + 2 * MIB;
        let plan_full_tight = compile_sm89(cap_full_tight);
        verify_schedule(&graph, &plan_full_tight).expect("tight FullResident plan verifies");
        assert_eq!(
            plan_full_tight.residency_mode,
            ResidencyMode::PartialResidentPin {
                resident_blocks: 3,
                ring_slots: 2,
            }
        );
        assert_eq!(plan_full_tight.quant_act_scratch_bytes, need_h);
        assert_eq!(fused_mod_quant_count(&plan_full_tight), NUM_BLOCKS);

        // 4. Tight 6 GiB-like cap: PartialResidentPin(k=1) fits only without QuantActScratch,
        //    whereas FullDoubleBuffered fits WITH QuantActScratch. Must pick FullDoubleBuffered
        //    with Pass B intact.
        let cap_6gib_tight = base_fixed + 3 * block_vmm + 2 * MIB;
        let plan_6gib = compile_sm89(cap_6gib_tight);
        verify_schedule(&graph, &plan_6gib).expect("6GiB-like plan verifies");
        assert_eq!(
            plan_6gib.residency_mode,
            ResidencyMode::FullDoubleBuffered { ring_slots: 2 }
        );
        assert_eq!(plan_6gib.quant_act_scratch_bytes, need_h);
        assert_eq!(fused_mod_quant_count(&plan_6gib), NUM_BLOCKS);

        // 5. Extreme floor cap: even FullDoubleBuffered + QuantActScratch does not fit, so the
        //    planner must still succeed without QuantActScratch (never inflating min_floor_bytes).
        let cap_floor = base_fixed + 2 * block_vmm;
        let plan_floor = compile_sm89(cap_floor);
        verify_schedule(&graph, &plan_floor).expect("floor plan verifies");
        assert_eq!(
            plan_floor.residency_mode,
            ResidencyMode::FullDoubleBuffered { ring_slots: 2 }
        );
        assert_eq!(plan_floor.quant_act_scratch_bytes, 0);
    }
}
