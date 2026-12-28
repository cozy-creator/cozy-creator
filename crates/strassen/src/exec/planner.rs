//! Liveness arena allocator, optimistic lookahead memory-movement residency planner, and
//! hybrid OOM-catch step-down ladder (`strassen::exec::planner`, D2/D16/D17).
//!
//! Architecture (Owner decision 2026-12-21):
//! 1. **Checked liveness allocator (`allocate_arena`, `ggml_gallocr`-style):** computes exact
//!    `[first_def, last_use]` intervals for every `ValId` and per-op workspace slice, assigning
//!    checked aligned starts `start = align_up(base + end, align) - base` and rounding VMM windows
//!    to [`VMM_PAGE_GRANULARITY_BYTES`] (2 MiB).
//! 2. **Optimistic lookahead + minimal memory movement (`plan_residency_ladder`):** refuses upfront
//!    ONLY when the true minimum viable floor (`min_activations + largest_single_block + pinned`)
//!    cannot fit under cap. Otherwise emits an ordered [`PlanLadder`] ranked by lowest latency and
//!    lowest memory movement:
//!    - `FullResident` (0 B/step, 0 B warm-to-warm)
//!    - `PartialResidentPin { resident_blocks: K, ring_slots: 2 }` (keeps `K` blocks across steps and
//!      warm requests; the others, spread over the step, are copied ahead of their use into two slots)
//!    - `FullDoubleBuffered { ring_slots: 2 }`
//!    - `SingleSlot`
//!    - `ActivationStriped { stripes: 2 | 4 }` (when graph ops are stripeable)
//! 3. **Coarse VMM reservations:** every residency plan declares coarse contiguous VMM handles
//!    (1 handle per pinned block, 1 per ring slot, 1 for pinned non-block weights, 1 for arena)
//!    rather than 2 MiB slab loops.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use varena::Held;

use crate::exec::check::{CheckError, CheckReceipt, verify_schedule};
use crate::exec::graph::{
    BlockId, BlockSummary, ElementwiseOp, GGML_WEIGHT_TAIL_BYTES, GraphFingerprint, Layout, NodeId, OpGraph, OpKind, OpNode,
    SlotId, TensorDesc, ValId, WeightEncoding, WeightRef, staged_bytes,
};
use crate::exec::graphlets::{ScheduleSegment, partition_schedule_slice_into_segments};
use crate::exec::kernels::{
    ExecTarget, KernelChoice, PlanError, resolve_workspaces, select_kernels_for_graph,
};
use crate::exec::schedule_opt::{
    ScheduleAnalysis, ScheduleOptPlan, SegmentOptEntry, full_resident_decode_scratch, late_reads, plan_analyzed_range,
    leave_to_quant_act_scratch, only_in_quant_act_scratch, required_quant_act_scratch_bytes,
};
use crate::exec::signs::SignPlan;
use crate::exec::ulysses::{UlyssesGraphPlan, plan_graph_ulysses};

/// Default byte alignment for activation and workspace slices inside the arena (CUDA 256-byte).
pub const DEFAULT_TENSOR_ALIGN_BYTES: u64 = 256;

/// VMM physical backing page granularity (2 MiB on CUDA VMM).
pub const VMM_PAGE_GRANULARITY_BYTES: u64 = 2 * 1024 * 1024;

/// Checked power-of-two round-up with zero wrap-around.
pub fn align_up_checked(value: u64, align: u64) -> Result<u64, PlanError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(PlanError::InvalidAlignment { align });
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| PlanError::ArithmeticOverflow {
            context: format!("align_up({value}, {align})"),
        })
}

/// D2 exact aligned start relative to `base`: `start = align_up(base + end, align) - base`.
pub fn aligned_offset_from_base(base: u64, end: u64, align: u64) -> Result<u64, PlanError> {
    let abs_end = base
        .checked_add(end)
        .ok_or_else(|| PlanError::ArithmeticOverflow {
            context: format!("base({base}) + end({end})"),
        })?;
    let abs_aligned = align_up_checked(abs_end, align)?;
    abs_aligned
        .checked_sub(base)
        .ok_or_else(|| PlanError::ArithmeticOverflow {
            context: format!("aligned({abs_aligned}) - base({base})"),
        })
}

/// Round an independently backed VMM window up to [`VMM_PAGE_GRANULARITY_BYTES`] (0 stays 0).
pub fn round_vmm_window(bytes: u64) -> Result<u64, PlanError> {
    if bytes == 0 {
        return Ok(0);
    }
    align_up_checked(bytes, VMM_PAGE_GRANULARITY_BYTES)
}

/// Checked byte slice within the static activation/workspace arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaSlice {
    pub offset: u64,
    pub len: u64,
    pub align: u64,
    pub first_def: usize,
    pub last_use: usize,
}

impl ArenaSlice {
    /// Where the slices of what an arena has no room for start, a graph's `in_place` inputs and its `unwritten` values: past
    /// any arena, each with bytes of its own.
    const OUTSIDE: u64 = 1 << 60;

    /// Whether this isn't in the arena: the owner of an `in_place` input holds it, and nobody an `unwritten` value.
    pub const fn is_outside(&self) -> bool {
        self.offset >= Self::OUTSIDE
    }

    /// Checked exclusive end offset (`offset + len`).
    pub fn end(&self) -> Result<u64, PlanError> {
        self.offset
            .checked_add(self.len)
            .ok_or_else(|| PlanError::ArithmeticOverflow {
                context: format!("ArenaSlice end ({} + {})", self.offset, self.len),
            })
    }

    /// True if two non-empty slices overlap in physical byte offsets `[offset, end)`.
    pub fn overlaps_bytes(&self, other: &Self) -> Result<bool, PlanError> {
        if self.len == 0 || other.len == 0 {
            return Ok(false);
        }
        let self_end = self.end()?;
        let other_end = other.end()?;
        Ok(self.offset < other_end && other.offset < self_end)
    }

    /// True if two liveness intervals `[first_def, last_use]` overlap inclusively.
    #[inline]
    pub const fn overlaps_lifetime(&self, other: &Self) -> bool {
        self.first_def <= other.last_use && other.first_def <= self.last_use
    }
}

/// Exact static liveness arena assignment produced by [`allocate_arena`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaLayout {
    pub base_va: u64,
    pub align_bytes: u64,
    pub target: ExecTarget,
    pub kernel_choices: Vec<KernelChoice>,
    pub value_slices: BTreeMap<ValId, ArenaSlice>,
    pub workspace_slices: BTreeMap<NodeId, ArenaSlice>,
    pub peak_activation_bytes: u64,
    pub peak_workspace_bytes: u64,
    pub total_arena_bytes: u64,
    pub vmm_window_bytes: u64,
}

#[derive(Clone, Copy)]
enum AllocItemKind {
    Value(ValId),
    Workspace(NodeId),
}

#[derive(Clone, Copy)]
struct AllocItem {
    kind: AllocItemKind,
    len: u64,
    first_def: usize,
    last_use: usize,
}

/// A place for each of `items`, in their order: the smallest gap that is free as long as it lives, or the end.
fn place(items: &[AllocItem], base_va: u64, align_bytes: u64) -> Result<Vec<ArenaSlice>, PlanError> {
    let mut placed: Vec<ArenaSlice> = Vec::with_capacity(items.len());
    for item in items {
        let probe = ArenaSlice {
            offset: 0,
            len: item.len,
            align: align_bytes,
            first_def: item.first_def,
            last_use: item.last_use,
        };

        let mut active: Vec<(u64, u64)> = Vec::new();
        for existing in &placed {
            if existing.len > 0 && existing.overlaps_lifetime(&probe) {
                active.push((existing.offset, existing.end()?));
            }
        }
        active.sort_unstable_by_key(|&(start, end)| (start, end));

        let offset = if item.len == 0 {
            aligned_offset_from_base(base_va, 0, align_bytes)?
        } else {
            let mut cursor: u64 = 0;
            let mut best_fit: Option<(u64 /* slack */, u64 /* offset */)> = None;

            for (busy_start, busy_end) in active {
                let candidate = aligned_offset_from_base(base_va, cursor, align_bytes)?;
                let candidate_end =
                    candidate
                        .checked_add(item.len)
                        .ok_or_else(|| PlanError::ArithmeticOverflow {
                            context: "arena slice end during gap scan".to_owned(),
                        })?;
                if candidate_end <= busy_start {
                    let slack = busy_start - candidate_end;
                    let take = match best_fit {
                        None => true,
                        Some((best_slack, best_off)) => (slack, candidate) < (best_slack, best_off),
                    };
                    if take {
                        best_fit = Some((slack, candidate));
                    }
                }
                if busy_end > cursor {
                    cursor = busy_end;
                }
            }

            match best_fit {
                Some((_, off)) => off,
                None => aligned_offset_from_base(base_va, cursor, align_bytes)?,
            }
        };

        let slice = ArenaSlice {
            offset,
            len: item.len,
            align: align_bytes,
            first_def: item.first_def,
            last_use: item.last_use,
        };
        placed.push(slice);
    }
    Ok(placed)
}

fn highest_end(slices: &[ArenaSlice]) -> Result<u64, PlanError> {
    slices.iter().try_fold(0, |highest: u64, slice| Ok(highest.max(slice.end()?)))
}

/// The largest value kept for its views: a copy of so little costs its launch, not its bytes.
const KEPT_FOR_VIEWS_BYTES: u64 = 64 << 10;

/// How many bytes into its input the output of `node` already lies: a `Slice` in one piece, or an
/// `Expand` that repeats nothing. (`Expand` to two axes is how modulation reaches its segments.)
pub(crate) fn view_offset(graph: &OpGraph, node: &OpNode) -> Option<u64> {
    let input = graph.value_desc(*node.inputs.first()?)?;
    let output = graph.value_desc(*node.outputs.first()?)?;
    match &node.op {
        OpKind::Expand { target_shape } => (target_shape.len() != 2
            && input.dtype == output.dtype
            && input.numel().ok()? == output.numel().ok()?)
        .then_some(0),
        OpKind::Slice { axis, start, .. } => {
            let row: usize = input.shape[*axis + 1..].iter().product();
            let offset = (start * row * input.dtype.byte_size()) as u64;
            (input.shape[..*axis].iter().all(|&n| n == 1) && offset.is_multiple_of(256))
                .then_some(offset)
        }
        _ => None,
    }
}

/// Allocate checked, aligned, non-overlapping static arena offsets for every value and per-op
/// workspace slice in `graph` (`ggml_gallocr`-style liveness pass with D2 checked alignment).
pub fn allocate_arena(graph: &OpGraph, choices: &[KernelChoice]) -> Result<ArenaLayout, PlanError> {
    allocate_arena_with_base(graph, choices, 0, DEFAULT_TENSOR_ALIGN_BYTES)
}

/// Allocate static arena offsets relative to an explicit `base_va` and `align_bytes`.
pub fn allocate_arena_with_base(
    graph: &OpGraph,
    choices: &[KernelChoice],
    base_va: u64,
    align_bytes: u64,
) -> Result<ArenaLayout, PlanError> {
    let lens = value_byte_lens(graph)?;
    allocate_arena_from_byte_lens(graph, choices, &lens, &late_reads(graph), base_va, align_bytes, false, false)
}

/// The arena as it would be if every value were done with when the graph is done with it: what
/// tests of merged steps compare with.
#[cfg(any(test, feature = "test-hooks"))]
pub fn allocate_arena_without_late_reads(graph: &OpGraph, choices: &[KernelChoice]) -> Result<ArenaLayout, PlanError> {
    allocate_arena_from_byte_lens(graph, choices, &value_byte_lens(graph)?, &[], 0, DEFAULT_TENSOR_ALIGN_BYTES, false, false)
}

fn value_byte_lens(graph: &OpGraph) -> Result<BTreeMap<ValId, u64>, PlanError> {
    graph
        .values
        .iter()
        .map(|val| Ok((val.id, val.desc.byte_len().map_err(|e| PlanError::InvalidGraph(e.to_string()))?)))
        .collect()
}

fn allocate_arena_from_byte_lens(
    graph: &OpGraph,
    choices: &[KernelChoice],
    value_byte_lens: &BTreeMap<ValId, u64>,
    late_reads: &[(ValId, usize)],
    base_va: u64,
    align_bytes: u64,
    pack_again: bool,
    over_operands: bool,
) -> Result<ArenaLayout, PlanError> {
    if choices.len() != graph.nodes.len() {
        return Err(PlanError::InvalidGraph(format!(
            "kernel choices count {} does not match graph node count {}",
            choices.len(),
            graph.nodes.len()
        )));
    }
    // Validate alignment upfront.
    let _ = align_up_checked(0, align_bytes)?;

    let target = choices
        .first()
        .map(|c| c.target)
        .unwrap_or(ExecTarget::CpuRef);
    let num_nodes = graph.nodes.len();

    // 1. Compute exact [first_def, last_use] liveness intervals for every ValId.
    let mut intervals: BTreeMap<ValId, (usize, usize)> = BTreeMap::new();
    for &inp in &graph.inputs {
        intervals.insert(inp, (0, 0));
    }
    for (idx, node) in graph.nodes.iter().enumerate() {
        for &inp in &node.inputs {
            let entry = intervals.entry(inp).or_insert((0, idx));
            if idx > entry.1 {
                entry.1 = idx;
            }
        }
        for &out in &node.outputs {
            intervals.entry(out).or_insert((idx, idx));
        }
    }
    // Graph outputs remain live past the final node so callers can read them after TerminalJoin, but those that leave.
    let graph_inputs: std::collections::BTreeSet<ValId> = graph.inputs.iter().copied().collect();
    let graph_outputs: std::collections::BTreeSet<ValId> = graph.outputs.iter().copied().collect();
    for &out in &graph.outputs {
        let entry = intervals.entry(out).or_insert((0, num_nodes));
        if !graph.leaving.contains(&out) {
            entry.1 = num_nodes;
        }
    }

    // Zero-byte arena aliasing for read-only `Reshape` views and last-use in-place `QkNormRope`
    // outputs on GPU targets (`check.rs` verifies both invariants soundly). Eliminates up to
    // 3.84 GiB of duplicate `[S, H]` Q/K/V/SDPA buffers on 15s video graphs while preserving
    // zero-copy execution and exact lifetime safety.
    let mut alias_of: BTreeMap<ValId, ValId> = BTreeMap::new();
    let resolve_alias_root = |mut v: ValId, map: &BTreeMap<ValId, ValId>| -> ValId {
        while let Some(&p) = map.get(&v) {
            v = p;
        }
        v
    };
    if target != ExecTarget::CpuRef {
        // Pass 1: Zero-byte read-only `Reshape` view aliases (forward order). Never alias a
        // direct `graph.inputs` root (which may be bound via `ExecInput::DeviceDirect`).
        for node in &graph.nodes {
            if let OpKind::Reshape { .. } = &node.op
                && let (Some(&inp), Some(&out)) = (node.inputs.first(), node.outputs.first())
                && !graph_outputs.contains(&out)
                && !graph_inputs.contains(&out)
            {
                let root = resolve_alias_root(inp, &alias_of);
                if root != out
                    && !graph_inputs.contains(&root)
                    && value_byte_lens.get(&out).copied() == value_byte_lens.get(&root).copied()
                    && let Some(&(_, out_end)) = intervals.get(&out)
                {
                    alias_of.insert(out, root);
                    if let Some(root_iv) = intervals.get_mut(&root) {
                        root_iv.1 = root_iv.1.max(out_end);
                    }
                }
            }
        }
        // Merged steps read some values later than the graph does; the arena keeps those until then.
        for &(val, until) in late_reads {
            let root = resolve_alias_root(val, &alias_of);
            if let Some(iv) = intervals.get_mut(&root) {
                iv.1 = iv.1.max(until);
            }
        }
        // Pass 2: Last-use in-place `QkNormRope` aliases (safe iff root and all its Reshape views
        // have no readers past `idx`, root is not a graph input, and Q/K roots are distinct).
        for (idx, node) in graph.nodes.iter().enumerate() {
            if let OpKind::QkNormRope { .. } = &node.op
                && node.inputs.len() >= 2
                && node.outputs.len() >= 2
            {
                let r0 = resolve_alias_root(node.inputs[0], &alias_of);
                let r1 = resolve_alias_root(node.inputs[1], &alias_of);
                if r0 != r1 {
                    for slot in 0..2 {
                        let root = if slot == 0 { r0 } else { r1 };
                        let out = node.outputs[slot];
                        if !graph_inputs.contains(&root)
                            && !graph_outputs.contains(&root)
                            && !graph_outputs.contains(&node.inputs[slot])
                            && !graph_outputs.contains(&out)
                            && !alias_of.contains_key(&out)
                            && value_byte_lens.get(&out).copied()
                                == value_byte_lens.get(&root).copied()
                            && intervals.get(&root).is_some_and(|&(_, end)| end <= idx)
                            && let Some(&(_, out_end)) = intervals.get(&out)
                        {
                            alias_of.insert(out, root);
                            if let Some(root_iv) = intervals.get_mut(&root) {
                                root_iv.1 = root_iv.1.max(out_end);
                            }
                        }
                    }
                }
            }
        }
        // Preserve tiny `[1, D]` source slices feeding `Expand -> Concat(axis=0)` segmented
        // modulation broadcasts so the CUDA backend can skip materializing `[S, D]` copies and
        // stream segment modulations directly from L1 cache.
        let mut tiny_expand_srcs: std::collections::BTreeMap<ValId, Vec<ValId>> =
            std::collections::BTreeMap::new();
        for node in &graph.nodes {
            match &node.op {
                OpKind::Expand { target_shape: shape }
                    if shape.len() == 2
                        && node.inputs.len() == 1
                        && node.outputs.len() == 1
                        && !graph_outputs.contains(&node.outputs[0]) =>
                {
                    let (inp, out) = (node.inputs[0], node.outputs[0]);
                    if let Some(d) = graph.value_desc(inp)
                        && d.dtype == crate::exec::graph::DType::Bf16
                        && d.shape.len() == 2
                        && d.shape[0] == 1
                        && d.shape[1] == shape[1]
                    {
                        tiny_expand_srcs.insert(out, vec![inp]);
                    }
                }
                OpKind::Concat { axis: 0, .. }
                    if !node.inputs.is_empty()
                        && node.outputs.len() == 1
                        && !graph_outputs.contains(&node.outputs[0]) =>
                {
                    if node.inputs.iter().all(|v| tiny_expand_srcs.contains_key(v)) {
                        let mut srcs = Vec::new();
                        for v in &node.inputs {
                            srcs.extend_from_slice(&tiny_expand_srcs[v]);
                        }
                        tiny_expand_srcs.insert(node.outputs[0], srcs);
                    }
                }
                _ => {}
            }
        }
        // Rows that an `unwritten` value repeats: only the merged steps read them, later than the graph does.
        let mut read_late = std::collections::BTreeSet::new();
        for (val, srcs) in tiny_expand_srcs {
            if let Some(&(_, end)) = intervals.get(&val) {
                for src in srcs {
                    let root = resolve_alias_root(src, &alias_of);
                    if graph.unwritten.contains(&val) {
                        read_late.insert(root);
                    }
                    if let Some(iv) = intervals.get_mut(&root) {
                        iv.1 = iv.1.max(end);
                    }
                }
            }
        }
        // A small value stays until the last reader of what is cut out of it, so that Pass D of
        // `schedule_opt` can have that read where it lies. Backwards, for a view of a view. So does a value of any size
        // that such late rows are cut out of: there's no room to write out what repeats them.
        for node in graph.nodes.iter().rev() {
            if view_offset(graph, node).is_none() {
                continue;
            }
            let root = resolve_alias_root(node.inputs[0], &alias_of);
            if read_late.contains(&resolve_alias_root(node.outputs[0], &alias_of)) {
                read_late.insert(root);
            } else if value_byte_lens
                .get(&root)
                .is_none_or(|&len| len > KEPT_FOR_VIEWS_BYTES)
            {
                continue;
            }
            if let Some(&(_, out_end)) = intervals.get(&node.outputs[0])
                && let Some(root_iv) = intervals.get_mut(&root)
            {
                root_iv.1 = root_iv.1.max(out_end);
            }
        }
        // Last, as the passes above let values live longer: a result takes the place of an operand that nothing reads any more.
        // Never that of an input or an output of the graph, nor of what a view of one lies in.
        if over_operands {
            let kept: std::collections::BTreeSet<ValId> =
                graph_inputs.iter().chain(&graph_outputs).map(|&val| resolve_alias_root(val, &alias_of)).collect();
            for (idx, node) in graph.nodes.iter().enumerate() {
                let &[out] = node.outputs.as_slice() else { continue };
                if alias_of.contains_key(&out) || graph_outputs.contains(&out) || graph.has_no_room(out, target) {
                    continue;
                }
                let roots: Vec<ValId> = node.inputs.iter().map(|&val| resolve_alias_root(val, &alias_of)).collect();
                let Some(&place) = node.op.may_write_over().iter().filter_map(|&at| roots.get(at)).find(|&place| {
                    roots.iter().filter(|&root| root == place).count() == 1
                        && !kept.contains(place)
                        && !graph.has_no_room(*place, target)
                        && value_byte_lens.get(&out) == value_byte_lens.get(place)
                        && intervals.get(place).is_some_and(|&(_, end)| end == idx)
                }) else {
                    continue;
                };
                alias_of.insert(out, place);
                let end = intervals.get(&out).map_or(idx, |&(_, end)| end);
                if let Some(interval) = intervals.get_mut(&place) {
                    interval.1 = interval.1.max(end);
                }
            }
        }
    }

    // 2. Collect all allocation requests (values + non-zero per-op workspaces).
    let mut items = Vec::with_capacity(graph.values.len() + choices.len());
    let mut peak_workspace_bytes: u64 = 0;

    for val in &graph.values {
        if alias_of.contains_key(&val.id) || graph.has_no_room(val.id, target) {
            continue;
        }
        let len = value_byte_lens.get(&val.id).copied().ok_or_else(|| {
            PlanError::InvalidGraph(format!("missing byte length for value {}", val.id))
        })?;
        let (first_def, last_use) = intervals.get(&val.id).copied().unwrap_or((0, 0));
        items.push(AllocItem {
            kind: AllocItemKind::Value(val.id),
            len,
            first_def,
            last_use,
        });
    }

    for (idx, choice) in choices.iter().enumerate() {
        let workspace_bytes = choice
            .workspace_bytes
            .ok_or_else(|| PlanError::WorkspaceUnresolved {
                node_id: choice.node_id,
                kernel_id: choice.kernel_id.clone(),
                query: choice.workspace_query.clone().unwrap_or_default(),
            })?;
        if workspace_bytes > 0 {
            peak_workspace_bytes = peak_workspace_bytes.max(workspace_bytes);
            items.push(AllocItem {
                kind: AllocItemKind::Workspace(choice.node_id),
                len: workspace_bytes,
                first_def: idx,
                last_use: idx,
            });
        }
    }

    // Order deterministically: largest buffers FIRST (classic decreasing-size interval packing)
    // so multi-GiB attention workspaces and FFN intermediates pack tightly at the base of the
    // arena instead of being fragmented by scattered 6 KiB modulation slices.
    items.sort_by(|a, b| {
        b.len
            .cmp(&a.len)
            .then_with(|| a.first_def.cmp(&b.first_def))
            .then_with(|| a.last_use.cmp(&b.last_use))
    });

    // 3. Best-fit interval coloring in 1D checked byte space.
    let mut slices = place(&items, base_va, align_bytes)?;
    if pack_again {
        // Among values of about the same size, those that live longest first: short ones between them leave holes.
        let mut others = items.clone();
        others.sort_by_key(|item| (std::cmp::Reverse((item.len.max(1).ilog2(), item.last_use - item.first_def, item.len)), item.first_def));
        let packed = place(&others, base_va, align_bytes)?;
        if highest_end(&packed)? < highest_end(&slices)? {
            (items, slices) = (others, packed);
        }
    }
    let mut value_slices: BTreeMap<ValId, ArenaSlice> = BTreeMap::new();
    let mut workspace_slices: BTreeMap<NodeId, ArenaSlice> = BTreeMap::new();
    let mut peak_activation_bytes: u64 = 0;
    let mut total_arena_bytes: u64 = 0;

    for (item, slice) in items.iter().zip(slices) {
        let end = slice.end()?;
        total_arena_bytes = total_arena_bytes.max(end);
        match item.kind {
            AllocItemKind::Value(val_id) => {
                if end > peak_activation_bytes {
                    peak_activation_bytes = end;
                }
                value_slices.insert(val_id, slice);
            }
            AllocItemKind::Workspace(node_id) => {
                workspace_slices.insert(node_id, slice);
            }
        }
    }

    // An F32 conv2d runs as many output rows at a time as its workspace holds, and every strip costs
    // three kernel launches. Give it the largest gap free while it runs, up to all its rows. The
    // arena doesn't grow, so the same plans fit.
    for (idx, (node, choice)) in graph.nodes.iter().zip(choices).enumerate() {
        if choice.kernel_id != "cuda_backend::conv2d_f32" {
            continue;
        }
        let Some(ws) = workspace_slices.get_mut(&node.id) else {
            continue;
        };
        let rows = node.outputs.first().and_then(|&v| graph.value_desc(v)?.shape.get(2).copied());
        let mut busy: Vec<(u64, u64)> = Vec::new();
        for slice in value_slices.values().filter(|v| v.len > 0 && v.first_def <= idx && idx <= v.last_use) {
            busy.push((slice.offset, slice.end()?));
        }
        busy.sort_unstable();
        busy.push((total_arena_bytes, total_arena_bytes));
        let (mut free, mut best) = (0, (ws.len, ws.offset));
        for (start, end) in busy {
            let at = aligned_offset_from_base(base_va, free, align_bytes)?;
            if start.saturating_sub(at) > best.0 {
                best = (start - at, at);
            }
            free = free.max(end);
        }
        ws.offset = best.1;
        ws.len *= (best.0 / ws.len).min(rows.unwrap_or(1).max(1) as u64);
    }

    let mut outside = ArenaSlice::OUTSIDE;
    for val in graph.values.iter().map(|val| val.id).filter(|&val| graph.has_no_room(val, target)) {
        let len = value_byte_lens.get(&val).copied().ok_or_else(|| {
            PlanError::InvalidGraph(format!("missing byte length for value {val}"))
        })?;
        let (first_def, last_use) = intervals.get(&val).copied().unwrap_or((0, 0));
        let slice = ArenaSlice { offset: outside, len, align: align_bytes, first_def, last_use };
        outside = align_up_checked(slice.end()?, align_bytes)?;
        value_slices.insert(val, slice);
    }

    // Materialize exact `(offset, len)` slices for zero-byte aliased `Reshape` / in-place outputs from their allocated roots.
    for &alias_val in alias_of.keys() {
        let root = resolve_alias_root(alias_val, &alias_of);
        let root_sl = value_slices.get(&root).copied().ok_or_else(|| {
            PlanError::InvalidGraph(format!("missing root slice {root} for alias {alias_val}"))
        })?;
        let (first_def, last_use) = intervals.get(&alias_val).copied().unwrap_or((0, 0));
        value_slices.insert(
            alias_val,
            ArenaSlice {
                offset: root_sl.offset,
                len: root_sl.len,
                align: root_sl.align,
                first_def,
                last_use,
            },
        );
    }

    let vmm_window_bytes = round_vmm_window(total_arena_bytes)?;

    Ok(ArenaLayout {
        base_va,
        align_bytes,
        target,
        kernel_choices: choices.to_vec(),
        value_slices,
        workspace_slices,
        peak_activation_bytes,
        peak_workspace_bytes,
        total_arena_bytes,
        vmm_window_bytes,
    })
}

/// Hardware VRAM, cap, bandwidth, and compute-overlap hints driving lookahead residency planning.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HardwareBudget {
    pub usable_vram_bytes: u64,
    pub vram_cap_bytes: Option<u64>,
    pub pcie_h2d_gbps: f64,
    pub steps: usize,
    pub block_compute_ms_hint: f64,
}

impl HardwareBudget {
    /// Effective upper memory ceiling (`min(usable_vram_bytes, vram_cap_bytes)`).
    #[inline]
    pub fn effective_cap_bytes(&self) -> u64 {
        match self.vram_cap_bytes {
            Some(cap) => self.usable_vram_bytes.min(cap),
            None => self.usable_vram_bytes,
        }
    }

    fn transfer_ms(&self, bytes: u64) -> f64 {
        if bytes == 0 || self.pcie_h2d_gbps <= 0.0 || !self.pcie_h2d_gbps.is_finite() {
            return 0.0;
        }
        // 1 GB/s = 1e9 B/s = 1e6 B/ms.
        (bytes as f64) / (self.pcie_h2d_gbps * 1_000_000.0)
    }
}

/// Weight residency & activation granularity tier in a [`PlanLadder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ResidencyMode {
    /// All weights + activations fit resident (`0 B/step`, `0 B` warm-to-warm).
    FullResident,
    /// `resident_blocks` stay on the card across steps and warm requests; the others, spread over the step
    /// (`leaving_order`), are copied in turn through a ring of slots, each ahead of its use.
    PartialResidentPin {
        resident_blocks: usize,
        ring_slots: usize,
    },
    /// All blocks stream asynchronously through a 2-slot double-buffered ring.
    FullDoubleBuffered { ring_slots: usize },
    /// Strict single-slot demand streaming (1 block resident at a time).
    SingleSlot,
    /// Single-slot weight streaming paired with activation striping (`stripes = 2 | 4`).
    ActivationStriped { stripes: usize },
}

/// Scoped cross-stream synchronization event identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EventId(pub u32);

impl fmt::Display for EventId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ev{}", self.0)
    }
}

/// Versioned reference to a specific staging/ring slot generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotRef {
    pub slot: SlotId,
    pub generation: u64,
}

impl fmt::Display for SlotRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@gen{}", self.slot, self.generation)
    }
}

/// Execution stream owning a [`ScheduleOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamKind {
    Compute,
    Copy,
}

/// Explicit row-tile bounds for physically-tiled [`ResidencyMode::ActivationStriped`] schedules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowTile {
    pub tile_index: usize,
    pub total_tiles: usize,
    pub row_start: usize,
    pub row_count: usize,
    pub total_rows: usize,
}

/// One lowered operation in the explicit two-stream schedule consumed by both the verifier
/// (`check::verify_schedule`) and the executor (`executor::execute_plan`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ScheduleOp {
    WeightH2D {
        stream: StreamKind,
        node_id: Option<NodeId>,
        block: Option<BlockId>,
        weights: Vec<WeightRef>,
        /// The inputs that travel with the block, behind its weights in the slot, and the bytes of each.
        #[serde(default)]
        inputs: Vec<(ValId, u64)>,
        slot: SlotRef,
        bytes: u64,
    },
    SignalCopyReady {
        stream: StreamKind,
        event: EventId,
        slot: SlotRef,
    },
    WaitCopyReady {
        stream: StreamKind,
        event: EventId,
        slot: SlotRef,
    },
    /// Copy one contiguous row tile `[row_start..row_start + row_count)` of a graph input from
    /// host bytes (`host_byte_offset`) into its physically-tiled arena slice.
    TileInputRead {
        stream: StreamKind,
        val_id: ValId,
        tile: RowTile,
        host_byte_offset: u64,
        slice: ArenaSlice,
    },
    ComputeNode {
        stream: StreamKind,
        node_id: NodeId,
        kernel_id: String,
        input_slices: Vec<(ValId, ArenaSlice)>,
        output_slices: Vec<(ValId, ArenaSlice)>,
        workspace_slice: Option<ArenaSlice>,
        weight_slot: Option<SlotRef>,
    },
    /// Copy one contiguous row tile `[row_start..row_start + row_count)` of a graph output out of
    /// its physically-tiled arena slice to host output bytes (`host_byte_offset`).
    TileOutputWrite {
        stream: StreamKind,
        val_id: ValId,
        tile: RowTile,
        host_byte_offset: u64,
        slice: ArenaSlice,
    },
    SignalCopyFree {
        stream: StreamKind,
        event: EventId,
        slot: SlotRef,
    },
    WaitCopyFree {
        stream: StreamKind,
        event: EventId,
        slot: SlotRef,
    },
    TerminalJoin {
        stream: StreamKind,
        drain_events: Vec<EventId>,
    },
}

/// Coarse contiguous VMM handle role (1 handle per block/ring-slot/arena, never 2 MiB slab loops).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum VmmHandleRole {
    ActivationArena,
    PinnedNonBlockWeights,
    PinnedBlock(BlockId),
    /// What travels with a block that stays ([`OpGraph::travels`]).
    BlockValues(BlockId),
    RingSlot(SlotId),
    /// Per-rank NCCL All-to-All staging & head-sharded scratch buffers for Ulysses SP (`world_size > 1`).
    UlyssesCommScratch,
    /// Optional planner-owned quantized-activation scratch (`q`, `scales`) for fused INT8/FP8
    /// activation quantization reuse (`GEMINI-NEXT-9` §3.3).
    QuantActScratch,
    /// The scratch and small weight copies a `FullResident` plan's merged decode steps need
    /// ([`full_resident_decode_scratch`]).
    DecodeScratch,
}

/// One coarse contiguous physical VMM reservation declared by a [`CompiledPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VmmReservation {
    pub handle_id: u32,
    pub role: VmmHandleRole,
    pub aligned_bytes: u64,
}

/// Complete, immutable, self-contained execution plan for one residency tier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledPlan {
    pub graph_fingerprint: GraphFingerprint,
    pub target: ExecTarget,
    pub residency_mode: ResidencyMode,
    pub arena: ArenaLayout,
    pub vmm_reservations: Vec<VmmReservation>,
    pub bytes_moved_per_step: u64,
    pub warm_request_bytes_moved: u64,
    pub estimated_transfer_stall_ms: f64,
    pub peak_total_vram_bytes: u64,
    /// What the card holds while it runs: the peak has each block's weights as one buffer, and here each weight has the slot or
    /// the pages that it gets. On the CPU the peak.
    pub held_bytes: u64,
    /// The graph's blocks that are copied in every step, in the order they run.
    pub streamed_blocks: Vec<usize>,
    pub ring_slots: usize,
    /// Per-rank Ulysses SP collective & comm-scratch accounting (`None` when `world_size == 1` or no SP ops).
    #[serde(default)]
    pub ulysses_plan: Option<UlyssesGraphPlan>,
    /// Planner-accounted quantized-activation scratch capacity (`0` when absent or CPU).
    #[serde(default)]
    pub quant_act_scratch_bytes: u64,
    /// Planner-owned CUDA schedule fusion & aliasing plans computed BEFORE `verify_schedule`
    /// (`GEMINI-NEXT-9` §3.3), keyed by contiguous `ComputeRun` range `(start_op, end_op)`.
    #[serde(default)]
    pub segment_opts: Vec<SegmentOptEntry>,
    pub schedule: Vec<ScheduleOp>,
    /// Where the graph says that it goes on.
    #[serde(default)]
    pub signs: SignPlan,
    #[serde(skip)]
    pub verified: Verified,
}

impl CompiledPlan {
    /// The blocks whose weights stay on the card.
    pub fn resident_blocks<'g>(&self, graph: &'g OpGraph) -> impl Iterator<Item = &'g BlockSummary> {
        let blocks = graph.blocks.iter().enumerate();
        blocks.filter(|&(at, _)| !self.streams(at)).map(|(_, block)| block)
    }

    /// Whether the graph's block at `at` is copied in every step.
    pub(crate) fn streams(&self, at: usize) -> bool {
        self.streamed_blocks.binary_search(&at).is_ok()
    }

    /// Whether `val` travels with a block that is copied in every step, so that it's in RAM between them.
    pub(crate) fn away(&self, graph: &OpGraph, val: ValId) -> bool {
        graph.travels.get(&val).is_some_and(|&at| self.streams(at))
    }
}

/// The receipt of a plan's first [`verify_schedule`], kept with the plan so that running it again
/// doesn't check it again. A clone starts unchecked, since clones are what get edited.
#[derive(Debug, Default)]
pub struct Verified(OnceLock<CheckReceipt>);

impl Clone for Verified {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for Verified {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl CompiledPlan {
    /// [`verify_schedule`] for a plan about to run on `graph`: the full check the first time, its
    /// receipt after that. The check reads only the graph and the plan, and neither changes.
    pub fn verify(&self, graph: &OpGraph) -> Result<CheckReceipt, CheckError> {
        if graph.fingerprint == self.graph_fingerprint
            && let Some(receipt) = self.verified.0.get()
        {
            return Ok(receipt.clone());
        }
        let receipt = verify_schedule(graph, self)?;
        Ok(self.verified.0.get_or_init(|| receipt).clone())
    }

    /// Look up the planner-verified [`ScheduleOptPlan`] for a contiguous `ComputeRun` range
    /// `[start_op..end_op)`.
    pub fn segment_opt(&self, start_op: usize, end_op: usize) -> Option<&ScheduleOptPlan> {
        self.segment_opts
            .iter()
            .find(|e| e.start_op == start_op && e.end_op == end_op)
            .map(|e| &e.plan)
    }

    /// The weights that stay on the device while this plan runs.
    pub(crate) fn resident_weights<'a>(&self, graph: &'a OpGraph) -> impl Iterator<Item = &'a WeightRef> {
        graph.pinned_weights.iter().chain(self.resident_blocks(graph).flat_map(|block| &block.weights))
    }

    /// Total device bytes needed to retain the requested unique `device_outputs` outside the
    /// activation arena, each in a buffer of its own on `target`. A plan's own peak has those that travel with a block.
    pub fn surviving_output_bytes(
        target: ExecTarget,
        graph: &OpGraph,
        device_outputs: impl IntoIterator<Item = ValId>,
    ) -> u64 {
        let mut seen = BTreeSet::new();
        let mut total = 0u64;
        for val_id in device_outputs {
            if graph.travels.contains_key(&val_id) || !seen.insert(val_id) {
                continue;
            }
            if let Some(desc) = graph.value_desc(val_id)
                && let Ok(len) = desc.byte_len()
                && len > 0
            {
                total = total.saturating_add(target.held_bytes(len.max(DEFAULT_TENSOR_ALIGN_BYTES)));
            }
        }
        total
    }

    /// What this plan holds, with the device outputs that stay after the run.
    pub fn peak_vram_with_surviving_outputs(
        &self,
        graph: &OpGraph,
        device_outputs: impl IntoIterator<Item = ValId>,
    ) -> u64 {
        self.held_bytes
            .saturating_add(Self::surviving_output_bytes(self.target, graph, device_outputs))
    }
}

/// The plans a graph can run by under one cap: the first moves the least, and each needs less memory than the
/// one before it. A plan is built when it's first asked for, since most are never run.
#[derive(Debug, Clone)]
pub struct PlanLadder {
    pub graph: OpGraph,
    pub min_floor_bytes: u64,
    pub effective_cap_bytes: u64,
    hw_budget: HardwareBudget,
    arena: ArenaLayout,
    tiled_arenas: Vec<(ArenaLayout, Vec<RowTile>)>,
    pinned_non_block_vmm: u64,
    /// What the weights in that hold.
    pinned_held: u64,
    explicit_slot_vmm: BTreeMap<SlotId, u64>,
    blocks: Vec<BlockRoom>,
    ulysses_plan: UlyssesGraphPlan,
    rungs: Vec<(Rung, OnceLock<CompiledPlan>)>,
}

impl PlanLadder {
    /// What its smallest plan holds with the room for quantized activations, without which it would round another way.
    pub fn least_bytes(&self) -> Result<u64, PlanError> {
        let floor = self.min_floor_bytes - self.pinned_non_block_vmm + self.pinned_held;
        if only_in_quant_act_scratch(&self.graph, &self.arena.kernel_choices) {
            return Ok(floor);
        }
        let quantized = round_vmm_window(required_quant_act_scratch_bytes(&self.graph, &self.arena))?;
        Ok(floor.saturating_add(quantized))
    }

    /// The plan that moves the least.
    pub fn primary(&self) -> Result<&CompiledPlan, PlanError> {
        self.plan(0)
    }

    /// Every plan, built.
    pub fn plans(&self) -> Result<Vec<&CompiledPlan>, PlanError> {
        (0..self.rungs.len()).map(|at| self.plan(at)).collect()
    }

    pub(crate) fn peak(&self, at: usize) -> u64 {
        self.rungs[at].0.peak_total
    }

    /// [`CompiledPlan::held_bytes`].
    pub(crate) fn held(&self, at: usize) -> u64 {
        self.rungs[at].0.held
    }

    /// What it holds without rounding on the CPU, and [`Self::held`] on a card, but less than the plan before.
    pub(crate) fn taken(&self, at: usize) -> u64 {
        self.rungs[at].0.taken
    }

    pub(crate) fn last(&self) -> usize {
        self.rungs.len() - 1
    }

    /// How much of all blocks a run by the plan at `at` copies onto the card: those that don't stay.
    pub(crate) fn copied_share(&self, at: usize) -> f64 {
        let resident = self.rungs[at].0.resident;
        if resident >= self.blocks.len() {
            return 0.0;
        }
        let copied = staying_order(&self.blocks).into_iter().skip(resident).map(|block| self.blocks[block].slot);
        copied.sum::<u64>() as f64 / self.blocks.iter().map(|block| block.slot).sum::<u64>().max(1) as f64
    }

    /// The first plan that needs at most `bytes`, or the last.
    pub(crate) fn largest_within(&self, bytes: u64) -> usize {
        self.rungs.iter().position(|(rung, _)| rung.peak_total <= bytes).unwrap_or(self.last())
    }

    /// Where to begin with `room` bytes if the plan at `last` ran before. One block more isn't worth another
    /// plan: what the driver takes for a plan's graph alone can cost it that block again.
    pub(crate) fn start(&self, room: u64, last: Option<usize>) -> usize {
        let best = self.rungs.iter().position(|(rung, _)| rung.taken <= room).unwrap_or(self.last());
        last.filter(|&last| best > 0 && best + 1 == last && last < self.rungs.len()).unwrap_or(best)
    }

    pub(crate) fn plan(&self, at: usize) -> Result<&CompiledPlan, PlanError> {
        let (rung, built) = &self.rungs[at];
        if let Some(plan) = built.get() {
            return Ok(plan);
        }
        let plan = self.build(rung)?;
        Ok(built.get_or_init(|| plan))
    }

    fn build(&self, rung: &Rung) -> Result<CompiledPlan, PlanError> {
        let (arena, tiles) = match rung.striped {
            None => (&self.arena, None),
            Some(at) => (&self.tiled_arenas[at].0, Some(self.tiled_arenas[at].1.as_slice())),
        };
        build_compiled_plan(
            &self.graph,
            arena,
            &self.hw_budget,
            rung.mode,
            rung.resident,
            rung.ring_slots,
            arena.vmm_window_bytes,
            self.pinned_non_block_vmm,
            &self.explicit_slot_vmm,
            &self.blocks,
            rung.largest_streamed_vmm,
            rung.peak_total,
            rung.held,
            rung.quant_scratch_bytes,
            rung.quant_scratch_vmm,
            rung.decode_scratch_vmm,
            &self.ulysses_plan,
            tiles,
        )
    }
}

fn checked_add_u64(a: u64, b: u64, ctx: &str) -> Result<u64, PlanError> {
    a.checked_add(b)
        .ok_or_else(|| PlanError::ArithmeticOverflow {
            context: ctx.to_owned(),
        })
}

fn checked_mul_u64(a: u64, b: u64, ctx: &str) -> Result<u64, PlanError> {
    a.checked_mul(b)
        .ok_or_else(|| PlanError::ArithmeticOverflow {
            context: ctx.to_owned(),
        })
}

/// Returns `true` when `op` is physically row-independent and can be lowered into a real
/// tiled `TileInputRead -> ComputeNode -> TileOutputWrite` sequence over the leading row dimension.
pub fn op_is_physically_row_stripeable(op: &OpKind) -> bool {
    match op {
        // A tile may begin at any row, also in the middle of a group of streams.
        OpKind::RmsNorm { streams: 1, .. }
        | OpKind::LayerNorm { .. }
        | OpKind::Linear { .. }
        | OpKind::SwiGluLinear { .. }
        | OpKind::SiluMul
        | OpKind::SwiGluPacked { .. }
        | OpKind::Cast { .. }
        | OpKind::WeightH2D { .. }
        | OpKind::BlockEnter(_)
        | OpKind::BlockExit(_) => true,
        OpKind::Elementwise(ew) => !matches!(ew, ElementwiseOp::ScaleBy),
        _ => false,
    }
}

/// If `graph` can be physically row-tiled (every op row-independent, zero mutable states, every
/// value contiguous with rank >= 2 and identical leading row count `R > 0`), returns `Ok(Some(R))`.
/// Otherwise returns `Ok(None)` so the planner refuses rather than dividing an untiled estimate.
pub fn physically_stripeable_rows(graph: &OpGraph) -> Result<Option<usize>, PlanError> {
    if !graph.is_stripeable
        || !graph.leaving.is_empty()
        || !graph.travels.is_empty()
        || !graph.states.is_empty()
        || graph.nodes.is_empty()
        || graph.inputs.is_empty()
        || graph.outputs.is_empty()
    {
        return Ok(None);
    }
    if !graph
        .nodes
        .iter()
        .all(|n| op_is_physically_row_stripeable(&n.op))
    {
        return Ok(None);
    }
    let mut shared_rows: Option<usize> = None;
    for val in &graph.values {
        if val.desc.layout != Layout::Contiguous || val.desc.shape.len() < 2 {
            return Ok(None);
        }
        let trailing_dim = *val.desc.shape.last().unwrap_or(&0);
        let leading = val
            .desc
            .leading_rows()
            .map_err(|e| PlanError::InvalidGraph(e.to_string()))?;
        let Ok(rows) = usize::try_from(leading) else {
            return Ok(None);
        };
        if rows == 0 || trailing_dim == 0 {
            return Ok(None);
        }
        match shared_rows {
            None => shared_rows = Some(rows),
            Some(prev) if prev != rows => return Ok(None),
            Some(_) => {}
        }
    }
    Ok(shared_rows)
}

/// Construct a tiled [`TensorDesc`] for `desc` covering `tile_rows` leading rows.
pub fn tiled_tensor_desc(desc: &TensorDesc, tile_rows: usize) -> Result<TensorDesc, PlanError> {
    let trailing_dim = *desc.shape.last().ok_or_else(|| {
        PlanError::InvalidGraph(format!("cannot row-tile rank-0 tensor {:?}", desc.shape))
    })?;
    Ok(TensorDesc::contiguous(
        vec![tile_rows, trailing_dim],
        desc.dtype,
    ))
}

/// Build a real physically-tiled [`ArenaLayout`] and exact [`RowTile`] partition for `stripes`
/// row stripes. Never divides an untiled estimate: every value slice and workspace slice in the
/// returned `ArenaLayout` is re-allocated for `max_tile_rows = ceil(total_rows / stripes)`.
fn allocate_tiled_arena(
    graph: &OpGraph,
    untiled_arena: &ArenaLayout,
    stripes: usize,
) -> Result<Option<(ArenaLayout, Vec<RowTile>)>, PlanError> {
    if stripes < 2 {
        return Ok(None);
    }
    // A prepared (vendor-queried) workspace was measured for the untiled shapes; tiled shapes
    // would need a fresh query, so such graphs get no tiled tier.
    if untiled_arena.kernel_choices.iter().any(|c| c.workspace_query.is_some()) {
        return Ok(None);
    }
    let Some(total_rows) = physically_stripeable_rows(graph)? else {
        return Ok(None);
    };
    if total_rows < stripes {
        return Ok(None);
    }
    let max_tile_rows = total_rows.div_ceil(stripes);
    let mut raw_ranges = Vec::new();
    let mut row_start = 0usize;
    while row_start < total_rows {
        let row_count = (total_rows - row_start).min(max_tile_rows);
        raw_ranges.push((row_start, row_count));
        row_start += row_count;
    }
    if raw_ranges.len() < 2 {
        return Ok(None);
    }
    let total_tiles = raw_ranges.len();
    let tiles: Vec<RowTile> = raw_ranges
        .into_iter()
        .enumerate()
        .map(|(tile_index, (row_start, row_count))| RowTile {
            tile_index,
            total_tiles,
            row_start,
            row_count,
            total_rows,
        })
        .collect();

    let mut tiled_byte_lens: BTreeMap<ValId, u64> = BTreeMap::new();
    for val in &graph.values {
        let t_desc = tiled_tensor_desc(&val.desc, max_tile_rows)?;
        let len = t_desc
            .byte_len()
            .map_err(|e| PlanError::InvalidGraph(e.to_string()))?;
        tiled_byte_lens.insert(val.id, len);
    }

    let tiled_choices = untiled_arena.kernel_choices.clone();

    let tiled_arena = allocate_arena_from_byte_lens(
        graph,
        &tiled_choices,
        &tiled_byte_lens,
        &late_reads(graph),
        untiled_arena.base_va,
        untiled_arena.align_bytes,
        false,
        false,
    )?;
    Ok(Some((tiled_arena, tiles)))
}

/// Planner-owned residency tier decision for persistent request tensors (`Q1 Option-B`).
///
/// When `plan.peak_total_vram_bytes + persistent_vram_bytes + surviving_output_bytes` exceeds the
/// effective GPU cap (e.g. MOSS 4 MP 8.1 GiB ref K/V under a 6 GiB GPU cap), the planner computes
/// the exact persistent tensor bytes to move into the bounded `HostMemoryBudget`-governed host-RAM
/// tier (zero disk I/O, never exposed as a public author `spill_tensor` API).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostRamTierPlan {
    /// Total persistent request tensor bytes currently resident in GPU VRAM.
    pub persistent_vram_bytes: u64,
    /// Combined VRAM demand (`plan_peak_vram + surviving_outputs + persistent_vram`).
    pub total_requested_vram_bytes: u64,
    /// Effective GPU VRAM cap.
    pub effective_cap_bytes: u64,
    /// Minimum persistent tensor bytes to move from VRAM into the bounded host-RAM tier (`0` when
    /// everything fits resident in VRAM).
    pub bytes_to_move_to_host_ram: u64,
    /// Remaining VRAM headroom available for non-evicted persistent request tensors.
    pub remaining_persistent_vram_budget: u64,
}

/// Compute the deterministic planner-owned host-RAM tier offload requirement (`Q1 Option-B`) for
/// persistent request tensors alongside a plan under `effective_cap_bytes`.
pub fn plan_persistent_tensor_host_ram_tier(
    plan_peak_vram_bytes: u64,
    surviving_output_bytes: u64,
    persistent_vram_bytes: u64,
    effective_cap_bytes: u64,
) -> HostRamTierPlan {
    let plan_plus_outputs = plan_peak_vram_bytes.saturating_add(surviving_output_bytes);
    let total_requested_vram_bytes = plan_plus_outputs.saturating_add(persistent_vram_bytes);
    let remaining_persistent_vram_budget = effective_cap_bytes.saturating_sub(plan_plus_outputs);
    let bytes_to_move_to_host_ram =
        persistent_vram_bytes.saturating_sub(remaining_persistent_vram_budget);
    HostRamTierPlan {
        persistent_vram_bytes,
        total_requested_vram_bytes,
        effective_cap_bytes,
        bytes_to_move_to_host_ram,
        remaining_persistent_vram_budget,
    }
}

/// Post-reserve effective VRAM cap (`8.0 GiB`, matching `8.5 GiB * 15 / 16 = 7.97 GiB` from
/// `compute_monotonic_usable_vram`) at or below which [`recommend_ffn_row_stripes`] applies an
/// 8-way FFN row-stripe floor for large FFN scratch (`>= 512 MiB`), so 6 GiB (`~5.57 GiB` usable)
/// and 8 GiB (`~7.50 GiB` usable) GPUs get 8-way video FFN striping while 10 GiB GPUs
/// (`~9.16 GiB` usable) and 1 MP image DiTs (`~300 MiB` FFN scratch) avoid unnecessary weight
/// re-reads (`cr-657`).
const LOW_VRAM_FFN_STRIPE_USABLE_CAP_BYTES: u64 = 8 * (1u64 << 30);

/// Minimum unstriped FFN activation working set (`512 MiB`) before the low-VRAM 8-way stripe
/// floor engages in [`recommend_ffn_row_stripes`].
const LOW_VRAM_FFN_STRIPE_MIN_WS_BYTES: u64 = 512 * (1u64 << 20);

/// Recommend FFN row-stripe count (`1`, `2`, `4`, or `8`) from a resolved [`HardwareBudget`] and
/// unstriped FFN activation working set (`rows * 5 * ffn_dim`) so model runners never hard-code
/// VRAM thresholds locally.
///
/// The returned power-of-two stripe count is clamped to `<= (rows / 64).max(1)` (`1` when
/// `rows < 128`) so callers gating striped FFN on `rows >= stripes * 64` never silently fall back
/// to unstriped execution.
pub fn recommend_ffn_row_stripes(budget: &HardwareBudget, rows: usize, ffn_dim: usize) -> usize {
    let cap = budget.effective_cap_bytes();
    let ffn_ws_bytes = (rows as u64)
        .saturating_mul(5)
        .saturating_mul(ffn_dim as u64);
    if cap == 0 || ffn_ws_bytes == 0 || rows < 128 {
        return 1;
    }
    // In 4 parts it takes over half of this, and then more than attention by groups of heads (`exec::heads`).
    let mut stripes = if ffn_ws_bytes > cap {
        8
    } else if ffn_ws_bytes.saturating_mul(5) > cap {
        4
    } else if ffn_ws_bytes.saturating_mul(7) > cap {
        2
    } else {
        1
    };
    if cap <= LOW_VRAM_FFN_STRIPE_USABLE_CAP_BYTES && ffn_ws_bytes >= LOW_VRAM_FFN_STRIPE_MIN_WS_BYTES
    {
        stripes = stripes.max(8);
    }
    // Largest power of two <= (rows / 64).max(1): 2 for 128..256, 4 for 256..512, >= 8 for >= 512.
    let max_chunks = (rows / 64).max(1);
    let max_stripes = 1usize << (usize::BITS - 1 - max_chunks.leading_zeros());
    stripes.min(max_stripes)
}

/// Summary of the primary lookahead residency decision for a block sequence under `hw_budget`
/// (shared single source of truth between [`plan_residency_ladder`] and `cozy-runtime` live
/// admission).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookaheadResidencyDecision {
    pub mode: ResidencyMode,
    pub resident_blocks: usize,
    pub ring_slots: usize,
    pub peak_total_vram_bytes: u64,
    pub min_floor_bytes: u64,
}

/// What a block takes on the card, in whole pages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct BlockRoom {
    weights: u64,
    /// What travels with it, while it stays. Each of them has memory of its own.
    values: u64,
    /// What it is copied into otherwise. An output isn't in there: it goes to RAM from the working memory.
    slot: u64,
}

impl BlockRoom {
    fn of(graph: &OpGraph, at: usize) -> Result<Self, PlanError> {
        let block = &graph.blocks[at];
        let too_large = || PlanError::ArithmeticOverflow { context: format!("staged bytes for block {}", block.id) };
        // The 256-byte alignment of each tensor that `weight_h2d` stages counts here (`#5365` Must-Fix #1), and not in
        // `bytes_moved_per_step`.
        let weights = round_vmm_window(block.staged_weight_bytes().ok_or_else(too_large)?)?;
        let slot = round_vmm_window(staged_bytes(&block.weights, &graph.block_takes(at)).ok_or_else(too_large)?)?;
        let values = graph.travelling(at).try_fold(0, |sum, (_, bytes)| {
            checked_add_u64(sum, round_vmm_window(bytes)?, "what travels with a block")
        })?;
        Ok(Self { weights, values, slot })
    }

    fn of_weights(weights: u64) -> Self {
        Self { weights, values: 0, slot: weights }
    }

    fn stays(&self) -> u64 {
        self.weights.saturating_add(self.values)
    }
}

/// The order in which blocks of these `bytes` leave the card as memory gets short. Blocks of one size: the last, the
/// middle, the middles of the halves, and so on, so that however many are off it, they lie evenly over the step and the
/// card computes others while each is copied. Smaller ones go before larger ones, sizes taken in quarters of the largest,
/// since the largest copied block sets the size of every slot. A plan with more room keeps every block that a plan with
/// less keeps.
fn leaving_order(bytes: &[u64]) -> Vec<usize> {
    let Some(largest) = bytes.iter().max() else { return Vec::new() };
    let blocks = bytes.len();
    let mut left = BTreeSet::new();
    let halvings = (0..blocks.next_power_of_two() as u32).map(|i| (u64::from(i.reverse_bits()) * blocks as u64) >> 32);
    let mut order: Vec<usize> =
        halvings.map(|from_end| blocks - 1 - from_end as usize).filter(|&at| left.insert(at)).collect();
    order.sort_by_key(|&at| (4.0 * bytes[at] as f64 / (*largest).max(1) as f64).round() as u32);
    order
}

/// The places of blocks in the order they stay: the first `k` are the ones a plan with `k` resident blocks keeps.
fn staying_order(blocks: &[BlockRoom]) -> Vec<usize> {
    let mut order = leaving_order(&blocks.iter().map(BlockRoom::stays).collect::<Vec<_>>());
    order.reverse();
    order
}

/// Evaluate the nonmonotonic suffix-max lookahead residency decision and minimum viable floor for
/// a block sequence under `hw_budget` (refusing with [`PlanError::InfeasibleFloor`] ONLY when the
/// true minimum floor exceeds `hw_budget.effective_cap_bytes()`).
///
/// `total_weight_vmm` is all of the component's weights. Those neither pinned nor in a block (a vision tower, a draft
/// head) don't count in the floor, but only with them on the card is the component fully resident.
pub fn select_lookahead_residency_mode(
    total_weight_vmm: u64,
    pinned_non_block_vmm: u64,
    block_vmm_bytes: &[u64],
    unstriped_arena_vmm: u64,
    min_activation_vmm: u64,
    hw_budget: &HardwareBudget,
) -> Result<LookaheadResidencyDecision, PlanError> {
    let blocks: Vec<_> = block_vmm_bytes.iter().map(|&bytes| BlockRoom::of_weights(bytes)).collect();
    let staying: Vec<_> = staying_order(&blocks).into_iter().map(|at| blocks[at]).collect();
    let cap = hw_budget.effective_cap_bytes();
    let largest_block_vmm = block_vmm_bytes.iter().copied().max().unwrap_or(0);
    let min_floor_bytes = checked_add_u64(
        checked_add_u64(
            min_activation_vmm,
            largest_block_vmm,
            "min_activations + largest_block",
        )?,
        pinned_non_block_vmm,
        "min_floor + pinned",
    )?;
    if min_floor_bytes > cap {
        return Err(PlanError::InfeasibleFloor {
            min_floor_bytes,
            cap_bytes: cap,
            min_activation_bytes: min_activation_vmm,
            largest_block_bytes: largest_block_vmm,
            pinned_bytes: pinned_non_block_vmm,
        });
    }

    let num_blocks = block_vmm_bytes.len();
    let base_fixed_unstriped =
        checked_add_u64(unstriped_arena_vmm, pinned_non_block_vmm, "arena + pinned")?;
    let total_blocks_vmm = block_vmm_bytes.iter().try_fold(0u64, |acc, &b| {
        checked_add_u64(acc, b, "total block VMM bytes")
    })?;

    // Tier 1: FullResident.
    let pinned_and_blocks = checked_add_u64(pinned_non_block_vmm, total_blocks_vmm, "pinned + blocks")?;
    let full_peak = checked_add_u64(
        unstriped_arena_vmm,
        pinned_and_blocks.max(total_weight_vmm),
        "FullResident peak VRAM",
    )?;
    if full_peak <= cap {
        return Ok(LookaheadResidencyDecision {
            mode: ResidencyMode::FullResident,
            resident_blocks: num_blocks,
            ring_slots: 0,
            peak_total_vram_bytes: full_peak,
            min_floor_bytes,
        });
    }

    // Tier 2: PartialResidentPin { resident_blocks: K, ring_slots: 2 } using full
    // suffix-max scan (no early break on nonmonotonic block sizes).
    if num_blocks >= 3 && base_fixed_unstriped <= cap {
        let block_budget = cap - base_fixed_unstriped;
        let max_k = find_max_resident(&staying, block_budget, 2)?;
        if max_k >= 1 && num_blocks - max_k >= 2 {
            let peak = compute_tier_peak_vram(
                unstriped_arena_vmm,
                pinned_non_block_vmm,
                0,
                &staying,
                max_k,
                2,
            )?;
            if peak <= cap {
                return Ok(LookaheadResidencyDecision {
                    mode: ResidencyMode::PartialResidentPin {
                        resident_blocks: max_k,
                        ring_slots: 2,
                    },
                    resident_blocks: max_k,
                    ring_slots: 2,
                    peak_total_vram_bytes: peak,
                    min_floor_bytes,
                });
            }
        }
    }

    // Tier 3: FullDoubleBuffered { ring_slots: 2 }.
    if num_blocks >= 2 && base_fixed_unstriped <= cap {
        let peak = compute_tier_peak_vram(
            unstriped_arena_vmm,
            pinned_non_block_vmm,
            0,
            &staying,
            0,
            2,
        )?;
        if peak <= cap {
            return Ok(LookaheadResidencyDecision {
                mode: ResidencyMode::FullDoubleBuffered { ring_slots: 2 },
                resident_blocks: 0,
                ring_slots: 2,
                peak_total_vram_bytes: peak,
                min_floor_bytes,
            });
        }
    }

    // Tier 4: SingleSlot (unstriped activations).
    if num_blocks >= 1 && base_fixed_unstriped <= cap {
        let peak = compute_tier_peak_vram(
            unstriped_arena_vmm,
            pinned_non_block_vmm,
            0,
            &staying,
            0,
            1,
        )?;
        if peak <= cap {
            return Ok(LookaheadResidencyDecision {
                mode: ResidencyMode::SingleSlot,
                resident_blocks: 0,
                ring_slots: 1,
                peak_total_vram_bytes: peak,
                min_floor_bytes,
            });
        }
    }

    // Tier 5: ActivationStriped { stripes: 4 } (at min_activation_vmm).
    let ring_slots = usize::from(num_blocks >= 1);
    Ok(LookaheadResidencyDecision {
        mode: ResidencyMode::ActivationStriped { stripes: 4 },
        resident_blocks: 0,
        ring_slots,
        peak_total_vram_bytes: min_floor_bytes,
        min_floor_bytes,
    })
}

fn compute_tier_peak_vram(
    arena_vmm: u64,
    pinned_non_block_vmm: u64,
    explicit_slots_vmm: u64,
    staying: &[BlockRoom],
    resident: usize,
    ring_slots: usize,
) -> Result<u64, PlanError> {
    let num_blocks = staying.len();
    let mut pinned_blocks_vmm: u64 = 0;
    for block in staying.iter().take(resident) {
        pinned_blocks_vmm = checked_add_u64(pinned_blocks_vmm, block.stays(), "resident block VMM bytes")?;
    }
    let largest_streamed_vmm = staying.iter().skip(resident).map(|block| block.slot).max().unwrap_or(0);
    let effective_ring_slots = if resident < num_blocks {
        ring_slots.min(num_blocks - resident)
    } else {
        0
    };
    let ring_vmm = checked_mul_u64(
        largest_streamed_vmm,
        effective_ring_slots as u64,
        "tail ring slot VMM bytes",
    )?;
    let fixed = checked_add_u64(
        checked_add_u64(arena_vmm, pinned_non_block_vmm, "arena + pinned")?,
        explicit_slots_vmm,
        "arena + pinned + explicit slots",
    )?;
    checked_add_u64(
        fixed,
        checked_add_u64(pinned_blocks_vmm, ring_vmm, "pinned_blocks + ring")?,
        "peak total VRAM",
    )
}

/// End-to-end convenience planner: selects kernels, allocates static liveness arena, and builds
/// the optimistic lookahead + OOM step-down residency ladder.
pub fn compile_plan_ladder(
    graph: &OpGraph,
    target: ExecTarget,
    hw_budget: &HardwareBudget,
) -> Result<PlanLadder, PlanError> {
    let choices = select_kernels_for_graph(graph, target)?;
    let arena = allocate_arena(graph, &choices)?;
    plan_residency_ladder(graph, &arena, hw_budget)
}

/// [`compile_plan_ladder`] for kernels whose workspace preparation measures (D18): `query` runs
/// the cuDNN / cuBLASLt / `*_workspace_bytes` query for each unresolved node before allocation.
pub fn compile_plan_ladder_prepared(
    graph: &OpGraph,
    target: ExecTarget,
    hw_budget: &HardwareBudget,
    query: impl FnMut(&OpNode, &KernelChoice) -> Result<u64, PlanError>,
) -> Result<PlanLadder, PlanError> {
    compile_plan_ladder_prepared_with_policy(
        graph,
        target,
        hw_budget,
        PlanSearchPolicy::default(),
        query,
    )
}

/// [`compile_plan_ladder_prepared`] with an explicit [`PlanSearchPolicy`].
pub fn compile_plan_ladder_prepared_with_policy(
    graph: &OpGraph,
    target: ExecTarget,
    hw_budget: &HardwareBudget,
    policy: PlanSearchPolicy,
    query: impl FnMut(&OpNode, &KernelChoice) -> Result<u64, PlanError>,
) -> Result<PlanLadder, PlanError> {
    let mut choices = select_kernels_for_graph(graph, target)?;
    resolve_workspaces(graph, &mut choices, query)?;
    if policy.tight {
        leave_to_quant_act_scratch(graph, &mut choices);
    }
    let lens = value_byte_lens(graph)?;
    let late = late_reads(graph);
    let arena = |over_operands| allocate_arena_from_byte_lens(graph, &choices, &lens, &late, 0, DEFAULT_TENSOR_ALIGN_BYTES, policy.tight, over_operands);
    let mut arena_of = arena(false)?;
    if policy.over_operands {
        // Fewer values, but some of them live longer, so it isn't always the smaller one.
        let over = arena(true)?;
        if over.total_arena_bytes < arena_of.total_arena_bytes {
            arena_of = over;
        }
    }
    let arena = arena_of;
    plan_residency_ladder_with_policy(graph, &arena, hw_budget, policy)
}

/// The arena, the quantized activations, the decode scratch and the outputs of a step of `graph`, with all its weights
/// on the card, whichever of `ladder`'s plans runs.
pub(crate) fn resident_step_bytes(graph: &OpGraph, ladder: &PlanLadder) -> Result<[u64; 4], PlanError> {
    let arena = &ladder.primary()?.arena;
    let mut outputs = 0;
    for value in graph.unique_outputs() {
        // Small buffers share a page, in sizes that are powers of two.
        outputs += match graph.value_desc(value).and_then(|desc| desc.byte_len().ok()).unwrap_or(0) {
            small @ 0..=0x10_0000 => small.next_power_of_two(),
            large => round_vmm_window(large)?,
        };
    }
    Ok([
        arena.vmm_window_bytes,
        round_vmm_window(required_quant_act_scratch_bytes(graph, arena))?,
        round_vmm_window(full_resident_decode_scratch(graph, arena).total_bytes())?,
        outputs,
    ])
}

/// Policy controls bounding the residency ladder search space (`#5259` MF6c).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanSearchPolicy {
    /// Maximum number of candidate tiers evaluated before returning [`PlanError::SearchExhausted`].
    pub max_candidates: usize,
    pub allow_full_resident: bool,
    pub allow_partial_resident_pin: bool,
    pub allow_double_buffered: bool,
    pub allow_single_slot: bool,
    pub allow_activation_striped: bool,
    /// For a step that has to fit in less than it would like: its quantized inputs lie in `QuantActScratch` alone, which
    /// every plan then has, and the arena is packed in a second order as well and the smaller one taken. Any other step
    /// keeps its plans, and saves the time.
    pub tight: bool,
    /// Results may take the place of operands that nothing reads any more ([`OpKind::may_write_over`]), if the arena gets
    /// smaller by it. For a network in parts ([`super::parts::in_parts`]), which writes each part over a value that's there.
    pub over_operands: bool,
}

impl Default for PlanSearchPolicy {
    fn default() -> Self {
        Self {
            max_candidates: usize::MAX,
            allow_full_resident: true,
            allow_partial_resident_pin: true,
            allow_double_buffered: true,
            allow_single_slot: true,
            allow_activation_striped: true,
            tight: false,
            over_operands: false,
        }
    }
}

/// Plan the ordered [`PlanLadder`] for `graph` and its static [`ArenaLayout`] under `hw_budget`.
///
/// Refuses upfront with [`PlanError::InfeasibleFloor`] ONLY if the minimum viable floor
/// (`min_activations + largest_single_block + pinned_non_block + explicit_staging_slots`) exceeds
/// `hw_budget.effective_cap_bytes()`. If the proven floor fits but the search space yields no
/// feasible plan, returns [`PlanError::SearchExhausted`].
/// Guaranteed invariants:
/// - The plans are **strictly decreasing** in `peak_total_vram_bytes`.
/// - Every `ActivationStriped` candidate carries a real physically-tiled [`ArenaLayout`] and
///   explicit `TileInputRead -> ComputeNode -> TileOutputWrite` schedule (never a fake divided
///   estimate over an untiled arena).
pub fn plan_residency_ladder(
    graph: &OpGraph,
    arena: &ArenaLayout,
    hw_budget: &HardwareBudget,
) -> Result<PlanLadder, PlanError> {
    plan_residency_ladder_with_policy(graph, arena, hw_budget, PlanSearchPolicy::default())
}

/// Plan the ordered [`PlanLadder`] under an explicit [`PlanSearchPolicy`] (`#5259` MF6c).
pub fn plan_residency_ladder_with_policy(
    graph: &OpGraph,
    arena: &ArenaLayout,
    hw_budget: &HardwareBudget,
    policy: PlanSearchPolicy,
) -> Result<PlanLadder, PlanError> {
    if arena.kernel_choices.len() != graph.nodes.len() {
        return Err(PlanError::InvalidGraph(format!(
            "arena kernel choices count {} != graph nodes {}",
            arena.kernel_choices.len(),
            graph.nodes.len()
        )));
    }
    // Expert slots only make sense where they stay; with less memory a graph gets fewer of them.
    let policy = if graph.expert_weights().any(|(_, _, slots)| slots.is_some()) {
        PlanSearchPolicy {
            allow_partial_resident_pin: false,
            allow_double_buffered: false,
            allow_single_slot: false,
            allow_activation_striped: false,
            ..policy
        }
    } else {
        policy
    };

    let cap = hw_budget.effective_cap_bytes();
    let pinned_non_block_vmm = round_vmm_window(graph.pinned_weight_bytes)?;

    let blocks = (0..graph.blocks.len()).map(|at| BlockRoom::of(graph, at)).collect::<Result<Vec<_>, _>>()?;
    let largest_single_block_vmm = blocks.iter().map(|block| block.slot).max().unwrap_or(0);

    // Reserve real VMM backing for every explicit `OpKind::WeightH2D` staging slot so the
    // verifier can check every transfer against its reservation.
    let mut explicit_slot_vmm: BTreeMap<SlotId, u64> = BTreeMap::new();
    for node in &graph.nodes {
        if let OpKind::WeightH2D { weight, slot, .. } = &node.op {
            let aligned = round_vmm_window(weight.bytes)?;
            let entry = explicit_slot_vmm.entry(*slot).or_insert(0);
            if aligned > *entry {
                *entry = aligned;
            }
        }
    }
    let mut explicit_slots_total_vmm: u64 = 0;
    for &aligned in explicit_slot_vmm.values() {
        explicit_slots_total_vmm =
            checked_add_u64(explicit_slots_total_vmm, aligned, "explicit WeightH2D slot VMM")?;
    }

    // Account for runtime-owned Ulysses Sequence Parallelism NCCL All-to-All scratch (`world_size > 1`)
    // so multi-GPU plans never under-reserve VMM headroom (cr-422).
    let ulysses_plan = plan_graph_ulysses(graph)?;
    let ulysses_comm_vmm = ulysses_plan.comm_scratch_vmm_bytes;
    let fixed_extra_vmm = checked_add_u64(
        explicit_slots_total_vmm,
        ulysses_comm_vmm,
        "explicit slots + ulysses comm scratch VMM",
    )?;

    // Build REAL physically-tiled `ArenaLayout` candidates (never divide the untiled estimate).
    let mut stripes_of = Vec::new();
    let mut tiled_arenas = Vec::new();
    let mut min_activation_vmm = arena.vmm_window_bytes;
    for stripes in [2usize, 4usize] {
        if let Some((tiled_arena, tiles)) = allocate_tiled_arena(graph, arena, stripes)? {
            if tiled_arena.vmm_window_bytes < min_activation_vmm {
                min_activation_vmm = tiled_arena.vmm_window_bytes;
            }
            if tiled_arena.vmm_window_bytes < arena.vmm_window_bytes {
                stripes_of.push(stripes);
                tiled_arenas.push((tiled_arena, tiles));
            }
        }
    }

    let min_activation_with_comm = checked_add_u64(
        min_activation_vmm,
        ulysses_comm_vmm,
        "min_activations + ulysses comm scratch",
    )?;
    let untiled_quant_scratch = required_quant_act_scratch_bytes(graph, arena);
    let untiled_quant_scratch_vmm = round_vmm_window(untiled_quant_scratch)?;
    let scratch_is_needed = only_in_quant_act_scratch(graph, &arena.kernel_choices);
    let min_floor_bytes = checked_add_u64(
        checked_add_u64(
            checked_add_u64(
                min_activation_with_comm,
                largest_single_block_vmm,
                "min_activations + largest_block",
            )?,
            pinned_non_block_vmm,
            "min_floor + pinned",
        )?,
        explicit_slots_total_vmm,
        "min_floor + explicit_slots",
    )?;

    let min_floor_bytes = checked_add_u64(
        min_floor_bytes,
        if scratch_is_needed { untiled_quant_scratch_vmm } else { 0 },
        "min_floor + quant_act_scratch",
    )?;

    // What lies beside a plan stays.
    let floor_beside = checked_add_u64(min_floor_bytes, graph.beside, "min_floor + beside")?;
    if floor_beside > cap {
        return Err(PlanError::InfeasibleFloor {
            min_floor_bytes: floor_beside,
            cap_bytes: cap,
            min_activation_bytes: min_activation_with_comm,
            largest_block_bytes: largest_single_block_vmm,
            pinned_bytes: pinned_non_block_vmm,
        });
    }

    let num_blocks = graph.blocks.len();
    let order = staying_order(&blocks);
    let staying: Vec<BlockRoom> = order.iter().map(|&at| blocks[at]).collect();
    let held = held_with_blocks(graph, arena.target, &order);
    let base_fixed_unstriped = checked_add_u64(
        checked_add_u64(arena.vmm_window_bytes, pinned_non_block_vmm, "arena + pinned")?,
        fixed_extra_vmm,
        "arena + pinned + explicit_slots + ulysses_comm",
    )?;

    let mut tiers: Vec<Rung> = Vec::new();
    let mut candidates_evaluated: usize = 0;

    // Helper closure to build and push a candidate tier if feasible under `cap` AND strictly
    // lower in `peak_total_vram_bytes` than every previously emitted rung. Returns whether it was.
    let mut try_push_tier = |mode: ResidencyMode,
                             resident: usize,
                             ring_slots: usize,
                             striped: Option<usize>|
     -> Result<bool, PlanError> {
        if super::cancel::requested() { return Err(PlanError::Cancelled); }
        if candidates_evaluated >= policy.max_candidates {
            return Ok(false);
        }
        candidates_evaluated = candidates_evaluated.saturating_add(1);
        let tier_arena = striped.map_or(arena, |at| &tiled_arenas[at].0);

        let largest_streamed_vmm = staying.iter().skip(resident).map(|block| block.slot).max().unwrap_or(0);
        let effective_ring_slots = if resident < num_blocks {
            ring_slots.min(num_blocks - resident)
        } else {
            0
        };
        let base_peak = compute_tier_peak_vram(
            tier_arena.vmm_window_bytes,
            pinned_non_block_vmm,
            fixed_extra_vmm,
            &staying,
            resident,
            effective_ring_slots,
        )?;
        if base_peak > cap {
            return Ok(false);
        }
        // Optional planner-owned `QuantActScratch` (`GEMINI-NEXT-9` §3.3): reserve it inside the
        // tier's VMM budget whenever it fits cleanly under `cap` and maintains the strictly
        // decreasing ladder invariant. Never inflates `min_floor_bytes`.
        let (raw_quant_scratch, quant_scratch_vmm) = match striped {
            None => (untiled_quant_scratch, untiled_quant_scratch_vmm),
            Some(_) => (0, 0),
        };
        let (tier_quant_scratch_bytes, tier_quant_scratch_vmm, peak_total) =
            if quant_scratch_vmm > 0 {
                let with_scratch =
                    checked_add_u64(base_peak, quant_scratch_vmm, "peak + quant_act_scratch")?;
                let strictly_smaller = tiers.last().is_none_or(|prev| with_scratch < prev.peak_total);
                if with_scratch <= cap && strictly_smaller {
                    (raw_quant_scratch, quant_scratch_vmm, with_scratch)
                } else {
                    (0, 0, base_peak)
                }
            } else {
                (0, 0, base_peak)
            };
        if scratch_is_needed && tier_quant_scratch_bytes == 0 {
            return Ok(false);
        }
        let reserved = pinned_non_block_vmm + staying[..resident].iter().map(BlockRoom::stays).sum::<u64>();
        // Paid for by the plan: from leftovers, a merged step could find its room gone and round otherwise.
        // Without that room the plan merges none of them, and as the second one it leaves it out.
        let decode_scratch_vmm = if mode == ResidencyMode::FullResident && tiers.is_empty() {
            let need = round_vmm_window(full_resident_decode_scratch(graph, tier_arena).total_bytes())?;
            (checked_add_u64(peak_total, need, "peak + decode scratch")? <= cap).then_some(need)
        } else {
            None
        };
        let peak_total = checked_add_u64(peak_total, decode_scratch_vmm.unwrap_or(0), "peak + decode scratch")?;
        // Strictly decreasing ladder invariant: a higher- or equal-VRAM alternative must NEVER
        // be emitted as a lower-memory retry below an earlier tier!
        if let Some(prev) = tiers.last()
            && peak_total >= prev.peak_total
        {
            return Ok(false);
        }

        // It falls from plan to plan too, though tiny blocks take less than the slots they'd be copied in: after a plan that
        // found no room, the one that then ran has to be the largest that seems to fit.
        let less = tiers.last().map_or(u64::MAX, |prev| prev.taken.saturating_sub(1));
        let holds = peak_total - reserved + held[resident];
        tiers.push(Rung {
            striped,
            mode,
            resident,
            ring_slots: effective_ring_slots,
            largest_streamed_vmm,
            peak_total,
            held: if arena.target == ExecTarget::CpuRef { peak_total } else { holds },
            taken: less.min(holds),
            quant_scratch_bytes: tier_quant_scratch_bytes,
            quant_scratch_vmm: tier_quant_scratch_vmm,
            decode_scratch_vmm,
        });
        Ok(true)
    };

    if arena.vmm_window_bytes > 2 * 1024 * 1024 * 1024 {
        let block_sum: u64 = blocks.iter().map(BlockRoom::stays).sum();
        tracing::info!(
            num_blocks,
            cap_mib = cap >> 20,
            arena_vmm_mib = arena.vmm_window_bytes >> 20,
            peak_act_mib = arena.peak_activation_bytes >> 20,
            peak_ws_mib = arena.peak_workspace_bytes >> 20,
            pinned_non_block_mib = pinned_non_block_vmm >> 20,
            block_sum_mib = block_sum >> 20,
            fixed_extra_mib = fixed_extra_vmm >> 20,
            "strassen::planner ladder VRAM breakdown"
        );
    }
    let partial_max_k_with_scratch = if policy.allow_partial_resident_pin
        && num_blocks >= 3
        && untiled_quant_scratch_vmm > 0
        && let Some(scratch_block_budget) = cap
            .checked_sub(base_fixed_unstriped)
            .and_then(|b| b.checked_sub(untiled_quant_scratch_vmm))
    {
        let k = find_max_resident(&staying, scratch_block_budget, 2)?;
        (k >= 1 && num_blocks - k >= 2).then_some(k)
    } else {
        None
    };
    let double_buf_fits_with_scratch = policy.allow_double_buffered
        && num_blocks >= 2
        && untiled_quant_scratch_vmm > 0
        && {
            let db_base_peak = compute_tier_peak_vram(
                arena.vmm_window_bytes,
                pinned_non_block_vmm,
                fixed_extra_vmm,
                &staying,
                0,
                2,
            )?;
            db_base_peak <= cap
                && checked_add_u64(
                    db_base_peak,
                    untiled_quant_scratch_vmm,
                    "FullDoubleBuffered peak + quant_act_scratch",
                )? <= cap
        };

    // Tier 1: FullResident (0 B/step, 0 B warm-to-warm).
    // When `QuantActScratch` is needed for Pass B (`fused_mod_quant`) / cross-op quant reuse and
    // `FullResident` only fits by silently dropping `QuantActScratch` to 0, prefer a lower tier
    // that keeps `QuantActScratch` intact (preventing BF16 truncation drift across VRAM caps while
    // preserving fused Modulate->INT8 speed).
    let stays_whole = if policy.allow_full_resident {
        let full_base_peak = compute_tier_peak_vram(
            arena.vmm_window_bytes,
            pinned_non_block_vmm,
            fixed_extra_vmm,
            &staying,
            num_blocks,
            0,
        )?;
        let full_would_drop_scratch = untiled_quant_scratch_vmm > 0
            && full_base_peak <= cap
            && checked_add_u64(
                full_base_peak,
                untiled_quant_scratch_vmm,
                "FullResident peak + quant_act_scratch",
            )? > cap;
        if full_would_drop_scratch
            && (partial_max_k_with_scratch.is_some() || double_buf_fits_with_scratch)
        {
            false
        } else {
            let kept = try_push_tier(ResidencyMode::FullResident, num_blocks, 0, None)?;
            if kept {
                try_push_tier(ResidencyMode::FullResident, num_blocks, 0, None)?;
            }
            kept
        }
    } else {
        false
    };

    // Tier 2: PartialResidentPin { resident_blocks: K, ring_slots: 2 }.
    // Scans ALL candidate counts K using precomputed suffix maxima (no early break on
    // nonmonotonic block sizes!). Reserves `untiled_quant_scratch_vmm` first so greedy
    // pinning never drops `QuantActScratch` (and Pass B `fused_mod_quant`) just to pin one extra
    // block when a scratch-preserving count or double-buffered tier fits.
    if policy.allow_partial_resident_pin && num_blocks >= 3 && base_fixed_unstriped <= cap {
        let block_budget = cap - base_fixed_unstriped;
        let skip_scratchless_partial = !stays_whole
            && untiled_quant_scratch_vmm > 0
            && partial_max_k_with_scratch.is_none()
            && double_buf_fits_with_scratch;
        if !skip_scratchless_partial {
            let max_k = match partial_max_k_with_scratch {
                Some(k) => k,
                None => find_max_resident(&staying, block_budget, 2)?,
            };
            for resident_blocks in (1..=max_k).rev() {
                let mode = ResidencyMode::PartialResidentPin { resident_blocks, ring_slots: 2 };
                try_push_tier(mode, resident_blocks, 2, None)?;
            }
        }
    }

    // Tier 3: FullDoubleBuffered { ring_slots: 2 } (emitted only when strictly smaller than
    // previous tiers — never below a smaller FullResident or PartialResidentPin plan!).
    if policy.allow_double_buffered && num_blocks >= 2 {
        try_push_tier(
            ResidencyMode::FullDoubleBuffered { ring_slots: 2 },
            0,
            2,
            None,
        )?;
    }

    // Tier 4: SingleSlot (1 block resident at a time).
    if policy.allow_single_slot && num_blocks >= 1 {
        try_push_tier(ResidencyMode::SingleSlot, 0, 1, None)?;
    }

    // Tier 5: ActivationStriped { stripes: 2 | 4 } using REAL physically-tiled ArenaLayouts.
    if policy.allow_activation_striped {
        let ring_for_striped = usize::from(num_blocks >= 1);
        for (at, stripes) in stripes_of.into_iter().enumerate() {
            try_push_tier(
                ResidencyMode::ActivationStriped { stripes },
                0,
                ring_for_striped,
                Some(at),
            )?;
        }
    }

    if tiers.is_empty() {
        return Err(PlanError::SearchExhausted {
            min_floor_bytes,
            cap_bytes: cap,
            candidates_evaluated,
            detail: format!(
                "no candidate tier fit within cap {cap} B under search policy (max_candidates={})",
                policy.max_candidates
            ),
        });
    }

    Ok(PlanLadder {
        graph: graph.clone(),
        min_floor_bytes,
        effective_cap_bytes: cap,
        hw_budget: *hw_budget,
        arena: arena.clone(),
        tiled_arenas,
        pinned_non_block_vmm,
        pinned_held: if arena.target == ExecTarget::CpuRef { pinned_non_block_vmm } else { held[0] },
        explicit_slot_vmm,
        blocks,
        ulysses_plan,
        rungs: tiers.into_iter().map(|rung| (rung, OnceLock::new())).collect(),
    })
}

/// What weights, and the values that travel with them, hold on `target` while none of the blocks stays, the first of `order`,
/// the first two, and so on.
fn held_with_blocks(graph: &OpGraph, target: ExecTarget, order: &[usize]) -> Vec<u64> {
    let blocks = order.iter().map(|&at| (&graph.blocks[at], graph.travelling(at).map(|(_, bytes)| bytes)));
    if target == ExecTarget::CpuRef {
        let own = blocks.map(|(block, values)| block.weight_bytes + values.sum::<u64>());
        let sums = own.scan(graph.pinned_weight_bytes, |sum, own| { *sum += own; Some(*sum) });
        return std::iter::once(graph.pinned_weight_bytes).chain(sums).collect();
    }
    let together = LoadedTogether::of(graph);
    let mut counted = BTreeSet::new();
    let mut and = |held: Held, weights: &[WeightRef]| {
        together.and(held, weights.iter().filter(|w| counted.insert(w.scoped_cache_key())))
    };
    let mut held = and(Held::default(), &graph.pinned_weights);
    let mut values = Held::default();
    let mut all = vec![held.bytes()];
    for (block, own) in blocks {
        (held, values) = (and(held, &block.weights), own.fold(values, Held::and));
        all.push(held.bytes() + values.bytes());
    }
    all
}

/// What `weights` of `graph` hold on `target` once they are loaded.
pub(crate) fn bytes_to_load<'a>(target: ExecTarget, graph: &OpGraph, weights: impl Iterator<Item = &'a WeightRef>) -> u64 {
    let weights: BTreeMap<_, _> = weights.map(|w| (w.scoped_cache_key(), w)).collect();
    if target == ExecTarget::CpuRef || weights.is_empty() {
        return weights.values().map(|w| w.allocated_bytes()).sum();
    }
    LoadedTogether::of(graph).and(Held::default(), weights.into_values()).bytes()
}

/// The buffers that hold several weights of a graph, by [`weights_read_together`].
struct LoadedTogether<'a> {
    groups: Vec<Vec<&'a WeightRef>>,
    group_of: BTreeMap<(String, String), usize>,
}

impl<'a> LoadedTogether<'a> {
    fn of(graph: &'a OpGraph) -> Self {
        let groups = weights_read_together(graph.nodes.iter());
        let keys = groups.iter().enumerate().flat_map(|(at, group)| group.iter().map(move |w| (w.scoped_cache_key(), at)));
        Self { group_of: keys.collect(), groups }
    }

    /// `held` with `weights`, each named once: those of a group in one buffer if all of it is among them.
    fn and<'w>(&self, held: Held, weights: impl Iterator<Item = &'w WeightRef>) -> Held {
        let mut alone: BTreeMap<_, _> = weights.map(|w| (w.scoped_cache_key(), w.allocated_bytes())).collect();
        let groups: BTreeSet<usize> = alone.keys().filter_map(|key| self.group_of.get(key)).copied().collect();
        let mut held = held;
        for group in groups.into_iter().map(|at| &self.groups[at]) {
            let keys: Vec<_> = group.iter().map(|w| w.scoped_cache_key()).collect();
            if keys.iter().all(|key| alone.contains_key(key)) {
                keys.iter().for_each(|key| _ = alone.remove(key));
                held = held.and(buffer_bytes(group));
            }
        }
        alone.into_values().fold(held, Held::and)
    }
}

/// The weights of linears with one input, which are loaded into one buffer, side by side, unless they're copied for each step.
pub(crate) fn weights_read_together<'a>(nodes: impl Iterator<Item = &'a OpNode> + Clone) -> Vec<Vec<&'a WeightRef>> {
    let feeds_silu_mul: BTreeSet<ValId> =
        nodes.clone().filter(|node| matches!(node.op, OpKind::SiluMul)).flat_map(|node| node.inputs.iter().copied()).collect();
    let mut places = BTreeMap::new();
    let mut groups: Vec<Vec<(&WeightRef, ValId)>> = Vec::new();
    for node in nodes {
        if let OpKind::Linear { in_features, weight, bias: None, .. } = &node.op
            && (matches!(weight.encoding, WeightEncoding::Bf16 | WeightEncoding::F16) || weight.encoding.is_ggml())
            && let (Some(&read), Some(&made)) = (node.inputs.first(), node.outputs.first())
        {
            let at = *places.entry((read, *in_features, weight.encoding)).or_insert(groups.len());
            if at == groups.len() {
                groups.push(Vec::new());
            }
            groups[at].push((weight, made));
        }
    }
    let mut claimed = BTreeSet::new();
    groups.retain(|group| {
        let gated = group.len() == 2 && group.iter().all(|(_, made)| feeds_silu_mul.contains(made));
        let merges = (2..=4).contains(&group.len()) && !(gated && group[0].0.encoding.is_ggml());
        let keys: BTreeSet<_> = group.iter().map(|(w, _)| w.scoped_cache_key()).collect();
        let whole = group.iter().all(|(w, _)| w.bytes > 0 && w.bytes.is_multiple_of(256));
        let free = merges && whole && keys.len() == group.len() && claimed.is_disjoint(&keys);
        if free {
            claimed.extend(keys);
        }
        free
    });
    groups.into_iter().map(|group| group.into_iter().map(|(w, _)| w).collect()).collect()
}

/// The size of the buffer for such weights.
pub(crate) fn buffer_bytes(weights: &[&WeightRef]) -> u64 {
    weights.iter().map(|w| w.bytes).sum::<u64>() + if weights[0].encoding.is_ggml() { GGML_WEIGHT_TAIL_BYTES } else { 0 }
}

/// Find the most blocks `K` (`0 <= K <= B - tail_slots`), of blocks in the order they stay, such that
/// `sum(stays[0..K]) + tail_slots * max(slot[K..B]) <= block_budget`.
///
/// Uses precomputed suffix maxima and evaluates **all** candidates `K` without breaking early so
/// nonmonotonic block sequences (e.g., `[2, 16, 2, 2, 2]` MiB in a `22 MiB` weight window) discover
/// fits past an initial giant-tail spike (`K = 1` costs `34 MiB`, `K = 2` costs `22 MiB`).
fn find_max_resident(
    staying: &[BlockRoom],
    block_budget: u64,
    tail_slots: usize,
) -> Result<usize, PlanError> {
    let n = staying.len();
    if n <= tail_slots {
        return Ok(0);
    }

    // Precompute suffix maximums so each candidate K is evaluated in O(1):
    // `suffix_max[k] = max(slot[k..n])`.
    let mut suffix_max = vec![0u64; n + 1];
    for i in (0..n).rev() {
        suffix_max[i] = suffix_max[i + 1].max(staying[i].slot);
    }

    let mut prefix_sum: u64 = 0;
    let mut best_k: usize = 0;
    let max_candidate = n - tail_slots;
    for k in 1..=max_candidate {
        prefix_sum = checked_add_u64(
            prefix_sum,
            staying[k - 1].stays(),
            "prefix sum during PartialResidentPin search",
        )?;
        let ring_bytes = checked_mul_u64(
            suffix_max[k],
            tail_slots as u64,
            "tail ring bytes during PartialResidentPin search",
        )?;
        let total = checked_add_u64(prefix_sum, ring_bytes, "prefix + tail ring")?;
        if total <= block_budget {
            best_k = k;
        }
    }
    Ok(best_k)
}

/// What tells a ladder's plans apart.
#[derive(Debug, Clone)]
struct Rung {
    mode: ResidencyMode,
    resident: usize,
    ring_slots: usize,
    /// Which tiled arena it runs in, if not the graph's own.
    striped: Option<usize>,
    largest_streamed_vmm: u64,
    peak_total: u64,
    held: u64,
    taken: u64,
    quant_scratch_bytes: u64,
    quant_scratch_vmm: u64,
    decode_scratch_vmm: Option<u64>,
}

#[allow(clippy::too_many_arguments)]
fn build_compiled_plan(
    graph: &OpGraph,
    arena: &ArenaLayout,
    hw_budget: &HardwareBudget,
    mode: ResidencyMode,
    resident_blocks: usize,
    ring_slots: usize,
    arena_vmm: u64,
    pinned_non_block_vmm: u64,
    explicit_slot_vmm: &BTreeMap<SlotId, u64>,
    blocks: &[BlockRoom],
    largest_streamed_vmm: u64,
    peak_total_vram_bytes: u64,
    held_bytes: u64,
    quant_act_scratch_bytes: u64,
    quant_act_scratch_vmm: u64,
    decode_scratch_vmm: Option<u64>,
    ulysses_plan: &UlyssesGraphPlan,
    tiles: Option<&[RowTile]>,
) -> Result<CompiledPlan, PlanError> {
    let num_blocks = graph.blocks.len();
    let mut streamed_blocks = staying_order(blocks).split_off(resident_blocks);
    streamed_blocks.sort_unstable();
    let steps = hw_budget.steps.max(1) as u64;
    let tile_multiplier = tiles.map_or(1u64, |t| t.len().max(1) as u64);

    // 1. Compute exact memory-movement and uncovered transfer stall metrics.
    let mut bytes_moved_per_step: u64 = 0;
    let mut estimated_transfer_stall_ms: f64 = 0.0;

    for &idx in &streamed_blocks {
        let block_moved = checked_mul_u64(
            copied_bytes(graph, idx),
            tile_multiplier,
            "tiled streamed block bytes per step",
        )?;
        bytes_moved_per_step = checked_add_u64(
            bytes_moved_per_step,
            block_moved,
            "streamed block bytes per step",
        )?;
        let xfer_ms = hw_budget.transfer_ms(block_moved);
        let overlap_ms = match mode {
            ResidencyMode::FullResident => xfer_ms,
            ResidencyMode::PartialResidentPin { .. } => {
                // The card computes the blocks between two streamed ones while the next is copied.
                hw_budget.block_compute_ms_hint.max(0.0) * num_blocks as f64 / streamed_blocks.len() as f64
            }
            ResidencyMode::FullDoubleBuffered { .. } => {
                if idx == 0 {
                    0.0 // Cold start for block 0 on step 0.
                } else {
                    hw_budget.block_compute_ms_hint.max(0.0)
                }
            }
            ResidencyMode::SingleSlot | ResidencyMode::ActivationStriped { .. } => 0.0,
        };
        estimated_transfer_stall_ms += (xfer_ms - overlap_ms).max(0.0);
    }

    // Account for any explicit WeightH2D ops declared directly in the graph.
    let mut explicit_h2d_bytes: u64 = 0;
    for node in &graph.nodes {
        if let OpKind::WeightH2D { weight, .. } = &node.op {
            explicit_h2d_bytes = checked_add_u64(
                explicit_h2d_bytes,
                checked_mul_u64(weight.bytes, tile_multiplier, "tiled explicit WeightH2D bytes")?,
                "explicit WeightH2D bytes",
            )?;
        }
    }
    bytes_moved_per_step = checked_add_u64(
        bytes_moved_per_step,
        explicit_h2d_bytes,
        "total bytes moved per step",
    )?;

    // Account for real host<->device tile input/output transfers on `ActivationStriped` plans.
    if tiles.is_some() {
        let mut tile_io_bytes: u64 = 0;
        for val_id in graph.inputs.iter().copied().chain(graph.unique_outputs()) {
            let desc = graph.value_desc(val_id).ok_or_else(|| {
                PlanError::InvalidGraph(format!("missing value desc for tiled IO {val_id}"))
            })?;
            let bytes = desc
                .byte_len()
                .map_err(|e| PlanError::InvalidGraph(e.to_string()))?;
            tile_io_bytes = checked_add_u64(tile_io_bytes, bytes, "tiled host/device IO bytes")?;
        }
        bytes_moved_per_step = checked_add_u64(
            bytes_moved_per_step,
            tile_io_bytes,
            "bytes moved per step + tiled IO",
        )?;
        estimated_transfer_stall_ms += hw_budget.transfer_ms(tile_io_bytes);
    }

    let warm_request_bytes_moved = checked_mul_u64(
        bytes_moved_per_step,
        steps,
        "warm request bytes moved across steps",
    )?;

    // 2. Build coarse VMM reservations (1 contiguous handle per pinned block & ring slot).
    let mut ring_slot_base: u32 = 0;
    for node in &graph.nodes {
        if let OpKind::WeightH2D { slot, .. } = &node.op {
            ring_slot_base = ring_slot_base.max(slot.0.saturating_add(1));
        }
    }

    let mut vmm_reservations = Vec::new();
    let mut next_handle: u32 = 0;
    if arena_vmm > 0 {
        vmm_reservations.push(VmmReservation {
            handle_id: next_handle,
            role: VmmHandleRole::ActivationArena,
            aligned_bytes: arena_vmm,
        });
        next_handle += 1;
    }
    if pinned_non_block_vmm > 0 {
        vmm_reservations.push(VmmReservation {
            handle_id: next_handle,
            role: VmmHandleRole::PinnedNonBlockWeights,
            aligned_bytes: pinned_non_block_vmm,
        });
        next_handle += 1;
    }
    for (idx, block) in graph.blocks.iter().enumerate() {
        if streamed_blocks.binary_search(&idx).is_ok() {
            continue;
        }
        let room = [
            (VmmHandleRole::PinnedBlock(block.id), blocks[idx].weights),
            (VmmHandleRole::BlockValues(block.id), blocks[idx].values),
        ];
        for (role, aligned_bytes) in room.into_iter().filter(|&(_, bytes)| bytes > 0) {
            vmm_reservations.push(VmmReservation { handle_id: next_handle, role, aligned_bytes });
            next_handle += 1;
        }
    }
    for (&slot_id, &aligned) in explicit_slot_vmm {
        if aligned > 0 {
            vmm_reservations.push(VmmReservation {
                handle_id: next_handle,
                role: VmmHandleRole::RingSlot(slot_id),
                aligned_bytes: aligned,
            });
            next_handle += 1;
        }
    }
    for s in 0..ring_slots {
        if largest_streamed_vmm > 0 {
            vmm_reservations.push(VmmReservation {
                handle_id: next_handle,
                role: VmmHandleRole::RingSlot(SlotId(ring_slot_base + s as u32)),
                aligned_bytes: largest_streamed_vmm,
            });
            next_handle += 1;
        }
    }
    if ulysses_plan.comm_scratch_vmm_bytes > 0 {
        vmm_reservations.push(VmmReservation {
            handle_id: next_handle,
            role: VmmHandleRole::UlyssesCommScratch,
            aligned_bytes: ulysses_plan.comm_scratch_vmm_bytes,
        });
        next_handle += 1;
    }
    if quant_act_scratch_vmm > 0 {
        vmm_reservations.push(VmmReservation {
            handle_id: next_handle,
            role: VmmHandleRole::QuantActScratch,
            aligned_bytes: quant_act_scratch_vmm,
        });
        next_handle += 1;
    }
    if let Some(aligned_bytes) = decode_scratch_vmm.filter(|&b| b > 0) {
        vmm_reservations.push(VmmReservation {
            handle_id: next_handle,
            role: VmmHandleRole::DecodeScratch,
            aligned_bytes,
        });
    }

    // 3. Emit explicit two-stream schedule (Compute + Copy with ready/free events & generations).
    let schedule = match tiles {
        Some(row_tiles) => emit_tiled_two_stream_schedule(
            graph,
            arena,
            row_tiles,
            ring_slots,
            ring_slot_base,
        )?,
        None => emit_two_stream_schedule(
            graph,
            arena,
            &streamed_blocks,
            ring_slots,
            ring_slot_base,
        )?,
    };

    // 4. Plan CUDA schedule optimizations BEFORE `verify_schedule` (`GEMINI-NEXT-9` §3.3) so the
    //    verified `CompiledPlan` equals the executed program.
    let mut segment_opts = Vec::new();
    if arena.target != ExecTarget::CpuRef && tiles.is_none() {
        let analysis = ScheduleAnalysis::new(graph, &schedule);
        // Merged, a step can round otherwise by a last bit, and which ones a plan can merge depends on its room. A text that's
        // read once merges none, so an encoder makes the same states whatever else is on the card.
        let reads_once = graph.reads_once();
        for seg in partition_schedule_slice_into_segments(graph, &schedule, &arena.kernel_choices) {
            if let ScheduleSegment::ComputeRun {
                start_op, end_op, ..
            } = seg
            {
                let opt = if reads_once {
                    ScheduleOptPlan::default()
                } else {
                    plan_analyzed_range(
                        &analysis,
                        mode,
                        start_op,
                        end_op,
                        quant_act_scratch_bytes,
                        decode_scratch_vmm.is_some(),
                    )
                };
                segment_opts.push(SegmentOptEntry {
                    start_op,
                    end_op,
                    plan: opt,
                });
            }
        }
    }

    Ok(CompiledPlan {
        graph_fingerprint: graph.fingerprint,
        target: arena.target,
        residency_mode: mode,
        arena: arena.clone(),
        vmm_reservations,
        bytes_moved_per_step,
        warm_request_bytes_moved,
        estimated_transfer_stall_ms,
        peak_total_vram_bytes,
        held_bytes,
        streamed_blocks,
        ring_slots,
        ulysses_plan: (!ulysses_plan.is_empty()).then_some(ulysses_plan.clone()),
        quant_act_scratch_bytes,
        segment_opts,
        signs: SignPlan::of(graph, &schedule),
        schedule,
        verified: Verified::default(),
    })
}

/// What a run copies onto the card for the block at `at`, if that doesn't stay.
pub(super) fn copied_bytes(graph: &OpGraph, at: usize) -> u64 {
    graph.blocks[at].weight_bytes + graph.block_takes(at).iter().map(|&(_, bytes)| bytes).sum::<u64>()
}

struct StreamedBlockPlan {
    /// Its place among the streamed blocks.
    at: usize,
    slot_ref: SlotRef,
    ready_event: EventId,
    free_event: EventId,
}

struct ExplicitSlotState {
    /// Exact `(slot, key)` weight identity staged in this slot (`#5259` MF3).
    weight_key: (String, String),
    slot_ref: SlotRef,
    free_event: Option<EventId>,
    last_reader_node: Option<usize>,
    freed: bool,
}

fn emit_two_stream_schedule(
    graph: &OpGraph,
    arena: &ArenaLayout,
    streamed: &[usize],
    ring_slots: usize,
    ring_slot_base: u32,
) -> Result<Vec<ScheduleOp>, PlanError> {
    let mut schedule = Vec::new();
    let mut next_event_id: u32 = 0;
    let mut alloc_event = || -> EventId {
        let ev = EventId(next_event_id);
        next_event_id = next_event_id.saturating_add(1);
        ev
    };

    // Each streamed block's slot in the ring, its generation and its events.
    let mut streamed_blocks: BTreeMap<BlockId, StreamedBlockPlan> = BTreeMap::new();
    if ring_slots > 0 {
        for (at, &block_idx) in streamed.iter().enumerate() {
            let slot = SlotId(ring_slot_base + (at % ring_slots) as u32);
            let slot_ref = SlotRef { slot, generation: (at / ring_slots) as u64 + 1 };
            let plan = StreamedBlockPlan { at, slot_ref, ready_event: alloc_event(), free_event: alloc_event() };
            streamed_blocks.insert(graph.blocks[block_idx].id, plan);
        }
    }

    // Track the most recent Copy-stream SignalCopyReady event for terminal drain.
    let mut last_copy_ready_event: Option<EventId> = None;

    // Issue initial lookahead prefetches for the first `ring_slots` streamed blocks on Copy stream.
    for &block_idx in streamed.iter().take(ring_slots) {
        let block = &graph.blocks[block_idx];
        let plan = &streamed_blocks[&block.id];
        schedule.push(ScheduleOp::WeightH2D {
            stream: StreamKind::Copy,
            node_id: None,
            block: Some(block.id),
            weights: block.weights.clone(),
            inputs: graph.block_takes(block_idx),
            slot: plan.slot_ref,
            bytes: copied_bytes(graph, block_idx),
        });
        schedule.push(ScheduleOp::SignalCopyReady {
            stream: StreamKind::Copy,
            event: plan.ready_event,
            slot: plan.slot_ref,
        });
        last_copy_ready_event = Some(plan.ready_event);
    }

    // Pre-scan explicit OpKind::WeightH2D nodes to determine each staging generation's last reader.
    // Match strictly by exact `(slot, key)` identity (`#5259` MF3), never component name alone.
    let mut explicit_last_reader: BTreeMap<usize, Option<usize>> = BTreeMap::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        if let OpKind::WeightH2D { weight, slot, .. } = &node.op {
            let mut last_reader = None;
            for (next_idx, next_node) in graph.nodes.iter().enumerate().skip(idx + 1) {
                if let OpKind::WeightH2D {
                    weight: next_weight,
                    slot: next_slot,
                    ..
                } = &next_node.op
                {
                    if next_slot == slot
                        || (next_weight.slot == weight.slot && next_weight.key == weight.key)
                    {
                        break;
                    }
                }
                if next_node
                    .op
                    .weight_refs()
                    .iter()
                    .any(|w| w.slot == weight.slot && w.key == weight.key)
                {
                    last_reader = Some(next_idx);
                }
            }
            explicit_last_reader.insert(idx, last_reader);
        }
    }

    let mut explicit_slots: BTreeMap<SlotId, ExplicitSlotState> = BTreeMap::new();
    let mut active_streamed_block: Option<(BlockId, SlotRef, EventId, usize)> = None;

    for (node_idx, node) in graph.nodes.iter().enumerate() {
        let choice = &arena.kernel_choices[node_idx];

        match &node.op {
            OpKind::WeightH2D {
                weight,
                slot,
                block,
            } => {
                // If this slot already held a previous generation, ensure Compute freed it and
                // Copy waits on that copy-free event before overwriting the slot.
                let next_generation = if let Some(prev) = explicit_slots.get_mut(slot) {
                    let free_ev = if let Some(ev) = prev.free_event {
                        ev
                    } else {
                        let ev = alloc_event();
                        schedule.push(ScheduleOp::SignalCopyFree {
                            stream: StreamKind::Compute,
                            event: ev,
                            slot: prev.slot_ref,
                        });
                        prev.free_event = Some(ev);
                        prev.freed = true;
                        ev
                    };
                    schedule.push(ScheduleOp::WaitCopyFree {
                        stream: StreamKind::Copy,
                        event: free_ev,
                        slot: prev.slot_ref,
                    });
                    prev.slot_ref.generation.saturating_add(1)
                } else {
                    1
                };

                let slot_ref = SlotRef {
                    slot: *slot,
                    generation: next_generation,
                };
                let ready_ev = alloc_event();

                schedule.push(ScheduleOp::WeightH2D {
                    stream: StreamKind::Copy,
                    node_id: Some(node.id),
                    block: *block,
                    weights: vec![weight.clone()],
                    inputs: Vec::new(),
                    slot: slot_ref,
                    bytes: weight.bytes,
                });
                schedule.push(ScheduleOp::SignalCopyReady {
                    stream: StreamKind::Copy,
                    event: ready_ev,
                    slot: slot_ref,
                });
                last_copy_ready_event = Some(ready_ev);

                schedule.push(ScheduleOp::WaitCopyReady {
                    stream: StreamKind::Compute,
                    event: ready_ev,
                    slot: slot_ref,
                });

                let last_reader = explicit_last_reader.get(&node_idx).copied().flatten();
                let mut free_event = None;
                let mut freed = false;
                if last_reader.is_none() {
                    let ev = alloc_event();
                    schedule.push(ScheduleOp::SignalCopyFree {
                        stream: StreamKind::Compute,
                        event: ev,
                        slot: slot_ref,
                    });
                    free_event = Some(ev);
                    freed = true;
                }

                explicit_slots.insert(
                    *slot,
                    ExplicitSlotState {
                        weight_key: (weight.slot.clone(), weight.key.clone()),
                        slot_ref,
                        free_event,
                        last_reader_node: last_reader,
                        freed,
                    },
                );
            }
            OpKind::BlockEnter(block_id) => {
                if let Some(plan) = streamed_blocks.get(block_id) {
                    schedule.push(ScheduleOp::WaitCopyReady {
                        stream: StreamKind::Compute,
                        event: plan.ready_event,
                        slot: plan.slot_ref,
                    });
                    active_streamed_block =
                        Some((*block_id, plan.slot_ref, plan.free_event, plan.at));
                }
                schedule.push(ScheduleOp::ComputeNode {
                    stream: StreamKind::Compute,
                    node_id: node.id,
                    kernel_id: choice.kernel_id.clone(),
                    input_slices: Vec::new(),
                    output_slices: Vec::new(),
                    workspace_slice: None,
                    weight_slot: None,
                });
            }
            OpKind::BlockExit(block_id) => {
                schedule.push(ScheduleOp::ComputeNode {
                    stream: StreamKind::Compute,
                    node_id: node.id,
                    kernel_id: choice.kernel_id.clone(),
                    input_slices: Vec::new(),
                    output_slices: Vec::new(),
                    workspace_slice: None,
                    weight_slot: None,
                });
                if let Some((active_id, slot_ref, free_ev, at)) = active_streamed_block {
                    if active_id == *block_id {
                        schedule.push(ScheduleOp::SignalCopyFree {
                            stream: StreamKind::Compute,
                            event: free_ev,
                            slot: slot_ref,
                        });
                        active_streamed_block = None;

                        // The slot is free for the streamed block that is next to use it.
                        if let Some(&next) = streamed.get(at + ring_slots) {
                            let next_block = &graph.blocks[next];
                            let next_plan = &streamed_blocks[&next_block.id];
                            schedule.push(ScheduleOp::WaitCopyFree {
                                stream: StreamKind::Copy,
                                event: free_ev,
                                slot: slot_ref,
                            });
                            schedule.push(ScheduleOp::WeightH2D {
                                stream: StreamKind::Copy,
                                node_id: None,
                                block: Some(next_block.id),
                                weights: next_block.weights.clone(),
                                inputs: graph.block_takes(next),
                                slot: next_plan.slot_ref,
                                bytes: copied_bytes(graph, next),
                            });
                            schedule.push(ScheduleOp::SignalCopyReady {
                                stream: StreamKind::Copy,
                                event: next_plan.ready_event,
                                slot: next_plan.slot_ref,
                            });
                            last_copy_ready_event = Some(next_plan.ready_event);
                        }
                    }
                }
            }
            _ => {
                let mut input_slices = Vec::with_capacity(node.inputs.len());
                for &val_id in &node.inputs {
                    let slice = arena.value_slices.get(&val_id).copied().ok_or_else(|| {
                        PlanError::InvalidGraph(format!(
                            "missing arena slice for input value {val_id}"
                        ))
                    })?;
                    input_slices.push((val_id, slice));
                }
                let mut output_slices = Vec::with_capacity(node.outputs.len());
                for &val_id in &node.outputs {
                    let slice = arena.value_slices.get(&val_id).copied().ok_or_else(|| {
                        PlanError::InvalidGraph(format!(
                            "missing arena slice for output value {val_id}"
                        ))
                    })?;
                    output_slices.push((val_id, slice));
                }
                let workspace_slice = arena.workspace_slices.get(&node.id).copied();

                // Bind weight slot: explicit staged slot matched strictly by `(slot, key)` takes
                // precedence over the streamed block slot (`#5259` MF3).
                let mut matched_explicit_slot: Option<SlotId> = None;
                let node_weights = node.op.weight_refs();
                for (&slot_id, state) in &explicit_slots {
                    if !state.freed
                        && node_weights
                            .iter()
                            .any(|w| w.slot == state.weight_key.0 && w.key == state.weight_key.1)
                    {
                        matched_explicit_slot = Some(slot_id);
                        break;
                    }
                }

                let weight_slot = if let Some(slot_id) = matched_explicit_slot {
                    explicit_slots.get(&slot_id).map(|s| s.slot_ref)
                } else if !node_weights.is_empty() {
                    active_streamed_block.map(|(_, slot_ref, _, _)| slot_ref)
                } else {
                    None
                };

                schedule.push(ScheduleOp::ComputeNode {
                    stream: StreamKind::Compute,
                    node_id: node.id,
                    kernel_id: choice.kernel_id.clone(),
                    input_slices,
                    output_slices,
                    workspace_slice,
                    weight_slot,
                });

                // If this node was the final consumer of an explicit staged slot, free it immediately.
                if let Some(slot_id) = matched_explicit_slot {
                    if let Some(state) = explicit_slots.get_mut(&slot_id) {
                        if state.last_reader_node == Some(node_idx) && !state.freed {
                            let ev = alloc_event();
                            schedule.push(ScheduleOp::SignalCopyFree {
                                stream: StreamKind::Compute,
                                event: ev,
                                slot: state.slot_ref,
                            });
                            state.free_event = Some(ev);
                            state.freed = true;
                        }
                    }
                }
            }
        }
    }

    // Ensure every remaining explicit staging slot is explicitly freed before TerminalJoin.
    for state in explicit_slots.values_mut() {
        if !state.freed {
            let ev = alloc_event();
            schedule.push(ScheduleOp::SignalCopyFree {
                stream: StreamKind::Compute,
                event: ev,
                slot: state.slot_ref,
            });
            state.free_event = Some(ev);
            state.freed = true;
        }
    }

    let drain_events = last_copy_ready_event.into_iter().collect();
    schedule.push(ScheduleOp::TerminalJoin {
        stream: StreamKind::Compute,
        drain_events,
    });

    Ok(schedule)
}

#[allow(clippy::too_many_arguments)]
fn emit_tiled_two_stream_schedule(
    graph: &OpGraph,
    arena: &ArenaLayout,
    tiles: &[RowTile],
    ring_slots: usize,
    ring_slot_base: u32,
) -> Result<Vec<ScheduleOp>, PlanError> {
    let mut schedule = Vec::new();
    let mut next_event_id: u32 = 0;
    let mut alloc_event = || -> EventId {
        let ev = EventId(next_event_id);
        next_event_id = next_event_id.saturating_add(1);
        ev
    };

    // Map BlockId -> index in `graph.blocks`.
    let block_index_by_id: BTreeMap<BlockId, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // Pre-scan explicit OpKind::WeightH2D nodes to find each staging slot's last reader per tile.
    // Match strictly by exact `(slot, key)` identity (`#5259` MF3).
    let mut explicit_last_reader: BTreeMap<usize, Option<usize>> = BTreeMap::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        if let OpKind::WeightH2D { weight, slot, .. } = &node.op {
            let mut last_reader = None;
            for (next_idx, next_node) in graph.nodes.iter().enumerate().skip(idx + 1) {
                if let OpKind::WeightH2D {
                    weight: next_weight,
                    slot: next_slot,
                    ..
                } = &next_node.op
                    && (next_slot == slot
                        || (next_weight.slot == weight.slot && next_weight.key == weight.key))
                {
                    break;
                }
                if next_node
                    .op
                    .weight_refs()
                    .iter()
                    .any(|w| w.slot == weight.slot && w.key == weight.key)
                {
                    last_reader = Some(next_idx);
                }
            }
            explicit_last_reader.insert(idx, last_reader);
        }
    }

    let tile_slice_and_host_off =
        |val_id: ValId, tile: RowTile| -> Result<(ArenaSlice, u64), PlanError> {
            let base_slice = arena.value_slices.get(&val_id).copied().ok_or_else(|| {
                PlanError::InvalidGraph(format!("missing tiled arena slice for value {val_id}"))
            })?;
            let desc = graph.value_desc(val_id).ok_or_else(|| {
                PlanError::InvalidGraph(format!("missing value descriptor for {val_id}"))
            })?;
            let trailing_dim = *desc.shape.last().ok_or_else(|| {
                PlanError::InvalidGraph(format!("cannot tile rank-0 value {val_id}"))
            })?;
            let row_bytes = checked_mul_u64(
                trailing_dim as u64,
                desc.dtype.byte_size() as u64,
                "row bytes for tiled slice",
            )?;
            let tile_len = checked_mul_u64(
                tile.row_count as u64,
                row_bytes,
                "tile byte length",
            )?;
            let host_byte_offset = checked_mul_u64(
                tile.row_start as u64,
                row_bytes,
                "tile host byte offset",
            )?;
            if tile_len > base_slice.len {
                return Err(PlanError::InvalidGraph(format!(
                    "tiled slice for {val_id} ({tile_len} B) exceeds allocated tile slice ({} B)",
                    base_slice.len
                )));
            }
            Ok((
                ArenaSlice {
                    len: tile_len,
                    ..base_slice
                },
                host_byte_offset,
            ))
        };

    let mut slot_next_gen: BTreeMap<SlotId, u64> = BTreeMap::new();
    let mut slot_last_free: BTreeMap<SlotId, (SlotRef, EventId)> = BTreeMap::new();
    let mut last_copy_ready_event: Option<EventId> = None;

    for &tile in tiles {
        // 1. Read each graph input's row tile from host bytes into the tiled arena.
        for &inp_val in &graph.inputs {
            let (slice, host_byte_offset) = tile_slice_and_host_off(inp_val, tile)?;
            schedule.push(ScheduleOp::TileInputRead {
                stream: StreamKind::Compute,
                val_id: inp_val,
                tile,
                host_byte_offset,
                slice,
            });
        }

        // 2. Run all graph nodes for this tile (with strict monotonic slot generations & waits).
        let mut explicit_slots: BTreeMap<SlotId, ExplicitSlotState> = BTreeMap::new();
        let mut active_streamed_block: Option<(BlockId, SlotRef, EventId)> = None;

        for (node_idx, node) in graph.nodes.iter().enumerate() {
            let choice = &arena.kernel_choices[node_idx];

            match &node.op {
                OpKind::WeightH2D {
                    weight,
                    slot,
                    block,
                } => {
                    if let Some(prev) = explicit_slots.get_mut(slot)
                        && !prev.freed
                    {
                        let ev = alloc_event();
                        schedule.push(ScheduleOp::SignalCopyFree {
                            stream: StreamKind::Compute,
                            event: ev,
                            slot: prev.slot_ref,
                        });
                        prev.free_event = Some(ev);
                        prev.freed = true;
                        slot_last_free.insert(*slot, (prev.slot_ref, ev));
                    }
                    if let Some(&(prev_ref, prev_free_ev)) = slot_last_free.get(slot) {
                        schedule.push(ScheduleOp::WaitCopyFree {
                            stream: StreamKind::Copy,
                            event: prev_free_ev,
                            slot: prev_ref,
                        });
                    }
                    let generation = {
                        let g = slot_next_gen.entry(*slot).or_insert(0);
                        *g = g.saturating_add(1);
                        *g
                    };
                    let slot_ref = SlotRef {
                        slot: *slot,
                        generation,
                    };
                    let ready_ev = alloc_event();

                    schedule.push(ScheduleOp::WeightH2D {
                        stream: StreamKind::Copy,
                        node_id: Some(node.id),
                        block: *block,
                        weights: vec![weight.clone()],
                        inputs: Vec::new(),
                        slot: slot_ref,
                        bytes: weight.bytes,
                    });
                    schedule.push(ScheduleOp::SignalCopyReady {
                        stream: StreamKind::Copy,
                        event: ready_ev,
                        slot: slot_ref,
                    });
                    last_copy_ready_event = Some(ready_ev);
                    schedule.push(ScheduleOp::WaitCopyReady {
                        stream: StreamKind::Compute,
                        event: ready_ev,
                        slot: slot_ref,
                    });

                    let last_reader = explicit_last_reader.get(&node_idx).copied().flatten();
                    let mut free_event = None;
                    let mut freed = false;
                    if last_reader.is_none() {
                        let ev = alloc_event();
                        schedule.push(ScheduleOp::SignalCopyFree {
                            stream: StreamKind::Compute,
                            event: ev,
                            slot: slot_ref,
                        });
                        free_event = Some(ev);
                        freed = true;
                        slot_last_free.insert(*slot, (slot_ref, ev));
                    }
                    explicit_slots.insert(
                        *slot,
                        ExplicitSlotState {
                            weight_key: (weight.slot.clone(), weight.key.clone()),
                            slot_ref,
                            free_event,
                            last_reader_node: last_reader,
                            freed,
                        },
                    );
                }
                OpKind::BlockEnter(block_id) => {
                    if let Some(&b_idx) = block_index_by_id.get(block_id)
                        && ring_slots > 0
                    {
                        let block = &graph.blocks[b_idx];
                        let slot = SlotId(ring_slot_base + (b_idx % ring_slots) as u32);
                        if let Some(&(prev_ref, prev_free_ev)) = slot_last_free.get(&slot) {
                            schedule.push(ScheduleOp::WaitCopyFree {
                                stream: StreamKind::Copy,
                                event: prev_free_ev,
                                slot: prev_ref,
                            });
                        }
                        let generation = {
                            let g = slot_next_gen.entry(slot).or_insert(0);
                            *g = g.saturating_add(1);
                            *g
                        };
                        let slot_ref = SlotRef { slot, generation };
                        let ready_ev = alloc_event();
                        let free_ev = alloc_event();
                        schedule.push(ScheduleOp::WeightH2D {
                            stream: StreamKind::Copy,
                            node_id: None,
                            block: Some(*block_id),
                            weights: block.weights.clone(),
                            inputs: Vec::new(),
                            slot: slot_ref,
                            bytes: block.weight_bytes,
                        });
                        schedule.push(ScheduleOp::SignalCopyReady {
                            stream: StreamKind::Copy,
                            event: ready_ev,
                            slot: slot_ref,
                        });
                        last_copy_ready_event = Some(ready_ev);
                        schedule.push(ScheduleOp::WaitCopyReady {
                            stream: StreamKind::Compute,
                            event: ready_ev,
                            slot: slot_ref,
                        });
                        active_streamed_block = Some((*block_id, slot_ref, free_ev));
                    }
                    schedule.push(ScheduleOp::ComputeNode {
                        stream: StreamKind::Compute,
                        node_id: node.id,
                        kernel_id: choice.kernel_id.clone(),
                        input_slices: Vec::new(),
                        output_slices: Vec::new(),
                        workspace_slice: None,
                        weight_slot: None,
                    });
                }
                OpKind::BlockExit(block_id) => {
                    schedule.push(ScheduleOp::ComputeNode {
                        stream: StreamKind::Compute,
                        node_id: node.id,
                        kernel_id: choice.kernel_id.clone(),
                        input_slices: Vec::new(),
                        output_slices: Vec::new(),
                        workspace_slice: None,
                        weight_slot: None,
                    });
                    if let Some((active_id, slot_ref, free_ev)) = active_streamed_block
                        && active_id == *block_id
                    {
                        schedule.push(ScheduleOp::SignalCopyFree {
                            stream: StreamKind::Compute,
                            event: free_ev,
                            slot: slot_ref,
                        });
                        slot_last_free.insert(slot_ref.slot, (slot_ref, free_ev));
                        active_streamed_block = None;
                    }
                }
                _ => {
                    let mut input_slices = Vec::with_capacity(node.inputs.len());
                    for &val_id in &node.inputs {
                        let (slice, _) = tile_slice_and_host_off(val_id, tile)?;
                        input_slices.push((val_id, slice));
                    }
                    let mut output_slices = Vec::with_capacity(node.outputs.len());
                    for &val_id in &node.outputs {
                        let (slice, _) = tile_slice_and_host_off(val_id, tile)?;
                        output_slices.push((val_id, slice));
                    }
                    let workspace_slice = arena.workspace_slices.get(&node.id).copied();

                    let mut matched_explicit_slot: Option<SlotId> = None;
                    let node_weights = node.op.weight_refs();
                    for (&slot_id, state) in &explicit_slots {
                        if !state.freed
                            && node_weights
                                .iter()
                                .any(|w| w.slot == state.weight_key.0 && w.key == state.weight_key.1)
                        {
                            matched_explicit_slot = Some(slot_id);
                            break;
                        }
                    }

                    let weight_slot = if let Some(slot_id) = matched_explicit_slot {
                        explicit_slots.get(&slot_id).map(|s| s.slot_ref)
                    } else if !node_weights.is_empty() {
                        active_streamed_block.map(|(_, slot_ref, _)| slot_ref)
                    } else {
                        None
                    };

                    schedule.push(ScheduleOp::ComputeNode {
                        stream: StreamKind::Compute,
                        node_id: node.id,
                        kernel_id: choice.kernel_id.clone(),
                        input_slices,
                        output_slices,
                        workspace_slice,
                        weight_slot,
                    });

                    if let Some(slot_id) = matched_explicit_slot
                        && let Some(state) = explicit_slots.get_mut(&slot_id)
                        && state.last_reader_node == Some(node_idx)
                        && !state.freed
                    {
                        let ev = alloc_event();
                        schedule.push(ScheduleOp::SignalCopyFree {
                            stream: StreamKind::Compute,
                            event: ev,
                            slot: state.slot_ref,
                        });
                        state.free_event = Some(ev);
                        state.freed = true;
                        slot_last_free.insert(slot_id, (state.slot_ref, ev));
                    }
                }
            }
        }

        // Free any remaining explicit staging slots for this tile before advancing to the next tile.
        for (&slot_id, state) in &mut explicit_slots {
            if !state.freed {
                let ev = alloc_event();
                schedule.push(ScheduleOp::SignalCopyFree {
                    stream: StreamKind::Compute,
                    event: ev,
                    slot: state.slot_ref,
                });
                state.free_event = Some(ev);
                state.freed = true;
                slot_last_free.insert(slot_id, (state.slot_ref, ev));
            }
        }

        // 3. Write each graph output's row tile back out to host output bytes.
        for out_val in graph.unique_outputs() {
            let (slice, host_byte_offset) = tile_slice_and_host_off(out_val, tile)?;
            schedule.push(ScheduleOp::TileOutputWrite {
                stream: StreamKind::Compute,
                val_id: out_val,
                tile,
                host_byte_offset,
                slice,
            });
        }
    }

    let drain_events = last_copy_ready_event.into_iter().collect();
    schedule.push(ScheduleOp::TerminalJoin {
        stream: StreamKind::Compute,
        drain_events,
    });

    Ok(schedule)
}

#[cfg(test)]
mod host_ram_tier_tests {
    use super::*;

    #[test]
    fn blocks_leave_evenly_spread() {
        for blocks in 1..=80usize {
            let order = leaving_order(&vec![1; blocks]);
            assert_eq!(order.iter().copied().collect::<BTreeSet<_>>(), (0..blocks).collect(), "{blocks} blocks");
            for off in 1..=blocks {
                let mut at = order[..off].to_vec();
                at.sort_unstable();
                // The step after the last block is the first again.
                let around = at[0] + blocks - at[off - 1];
                let widest = at.windows(2).map(|two| two[1] - two[0]).fold(around, usize::max);
                assert!(widest <= 2 * blocks.div_ceil(off), "{off} of {blocks} off the card lie {widest} apart");
            }
        }
    }

    #[test]
    fn small_blocks_leave_before_large_ones() {
        // FLUX's shape: 8 blocks of 2, then 24 of 1.
        let bytes: Vec<u64> = (0..32).map(|at| if at < 8 { 2 } else { 1 }).collect();
        assert!(leaving_order(&bytes)[..24].iter().all(|&at| at >= 8));
        // With room for 90, 75, 50 and 30% of them, no more is copied than if the first blocks stayed.
        let blocks: Vec<_> = bytes.iter().map(|&bytes| BlockRoom::of_weights(bytes)).collect();
        let staying: Vec<_> = staying_order(&blocks).into_iter().map(|at| blocks[at]).collect();
        let copied = |order: &[BlockRoom], room| {
            let stay = find_max_resident(order, room, 2).unwrap();
            order[stay..].iter().map(|block| block.slot).sum::<u64>()
        };
        for (room, want) in [(36, 6), (30, 12), (20, 22), (12, 32)] {
            assert_eq!((copied(&staying, room), copied(&blocks, room)), (want, want), "room for {room} of 40");
        }
    }

    #[test]
    fn plan_persistent_tensor_host_ram_tier_computes_exact_offload_for_oversized_ref_kv() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // MOSS 4 MP scenario: 8.1 GiB persistent ref K/V + 3.5 GiB active plan under 6 GiB GPU cap.
        let persistent = 8 * GIB + (100 << 20);
        let plan_vram = 3 * GIB + (512 << 20);
        let surviving = 256 << 20;
        let cap = 6 * GIB;
        let decision =
            plan_persistent_tensor_host_ram_tier(plan_vram, surviving, persistent, cap);
        assert_eq!(decision.remaining_persistent_vram_budget, cap - plan_vram - surviving);
        assert_eq!(
            decision.bytes_to_move_to_host_ram,
            persistent - decision.remaining_persistent_vram_budget
        );
        assert!(decision.bytes_to_move_to_host_ram > 5 * GIB);

        // When everything fits in VRAM, zero persistent bytes move to host RAM.
        let fit = plan_persistent_tensor_host_ram_tier(2 * GIB, 256 << 20, 2 * GIB, 6 * GIB);
        assert_eq!(fit.bytes_to_move_to_host_ram, 0);
        assert_eq!(fit.remaining_persistent_vram_budget, 6 * GIB - 2 * GIB - (256 << 20));
    }

    #[test]
    fn a_step_takes_room_for_what_it_leaves() {
        use crate::exec::graph::{DType, GraphBuilder, PrecisionReq, TensorDesc, WeightEncoding, WeightRef};
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous([3 << 14, 16], DType::F32));
        for (name, columns) in [("wide", 16), ("narrow", 1)] {
            let w = WeightRef::new("model", name, 16 * columns as u64 * 4, WeightEncoding::F32);
            let y = gb.linear(name, x, 16, columns, w, None, PrecisionReq::exact_dense());
            gb.mark_output(y);
        }
        let g = gb.finish().unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget).unwrap();
        let [arena, .., outputs] = resident_step_bytes(&g, &ladder).unwrap();
        assert_eq!(arena, ladder.primary().unwrap().arena.vmm_window_bytes);
        assert_eq!(outputs, (4 << 20) + (256 << 10), "3 MiB in whole pages, and 192 KiB in a shared one");
    }

    /// The first try of a plan failed where its weights fit by their bytes. On the card each has whole pages, and those that read
    /// the same share theirs.
    #[test]
    fn a_plan_begins_only_where_the_pages_of_its_weights_have_room() {
        use crate::exec::graph::{DType, GraphBuilder, PrecisionReq, TensorDesc, WeightEncoding, WeightRef};
        const MIB: u64 = 1 << 20;
        const BLOCKS: u64 = 12;
        let (dim, wide) = (1024usize, 1280usize);
        let mut gb = GraphBuilder::new();
        let mut x = gb.input("x", TensorDesc::contiguous([1, dim], DType::Bf16));
        for at in 0..BLOCKS {
            let block = gb.block_enter(format!("blocks.{at}"));
            // 2.5 MiB, for which it holds 4.
            let mut linear = |name: &str, x, from: usize, to: usize| {
                let name = format!("blocks.{at}.{name}");
                let w = WeightRef::new("model", name.clone(), (from * to * 2) as u64, WeightEncoding::Bf16);
                gb.linear(name, x, from, to, w, None, PrecisionReq::exact_dense())
            };
            let (gate, up) = (linear("gate", x, dim, wide), linear("up", x, dim, wide));
            let both = gb.silu_mul("both", gate, up, PrecisionReq::exact_dense());
            let w = WeightRef::new("model", format!("blocks.{at}.down"), (wide * dim * 2) as u64, WeightEncoding::Bf16);
            x = gb.linear("down", both, wide, dim, w, None, PrecisionReq::exact_dense());
            gb.block_exit(block);
        }
        gb.mark_output(x);
        let g = gb.finish().unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 256 * MIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder_prepared(&g, ExecTarget::Sm89, &budget, |_, _| Ok(0)).unwrap();
        let holds = |plan: &CompiledPlan| {
            let beside = plan.vmm_reservations.iter().filter(|r| !matches!(r.role, VmmHandleRole::PinnedBlock(_)));
            let blocks = plan.resident_blocks(&g).count() as u64;
            // The gate and what goes through it share a buffer of 5 MiB.
            beside.map(|r| r.aligned_bytes).sum::<u64>() + blocks * (6 + 4) * MIB
        };
        for room in (ladder.min_floor_bytes..=256 * MIB).step_by(MIB as usize) {
            let at = ladder.start(room, None);
            let holds = |at| holds(ladder.plan(at).unwrap());
            assert!(holds(at) <= room || at == ladder.last(), "plan {at} holds {} B of {room}", holds(at));
            assert!((0..at).all(|at| holds(at) > room), "a plan before {at} has room in {room} B");
        }
        // What a step still has to load is counted the same way. One that is loaded without the other gets pages of its own.
        let to_load = |names: &[&str]| {
            let named = |w: &&WeightRef| names.iter().any(|name| w.scoped_cache_key().1 == format!("blocks.0.{name}"));
            bytes_to_load(ExecTarget::Sm89, &g, g.weights().filter(named)) / MIB
        };
        let sets: [&[&str]; 5] = [&[], &["gate"], &["gate", "down"], &["gate", "up"], &["gate", "up", "down"]];
        assert_eq!(sets.map(to_load), [0, 4, 8, 6, 10]);
    }

    #[test]
    fn recommend_ffn_row_stripes_covers_low_vram_video_image_10gib_row_clamp_and_cpu_test() {
        const MIB: u64 = 1u64 << 20;
        const GIB: u64 = 1u64 << 30;
        let mk_budget = |usable: u64, cap: Option<u64>| HardwareBudget {
            usable_vram_bytes: usable,
            vram_cap_bytes: cap,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };

        // Zero cap, zero FFN working set, or rows < 128 always return 1.
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(0, None), 4096, 14_336), 1);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(6 * GIB, None), 0, 14_336), 1);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(6 * GIB, None), 4096, 0), 1);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(6 * GIB, None), 127, 1_000_000), 1);

        // (a) 5s / 15s H3-Video @ 6 GiB (~5.57 GiB usable), 8 GiB (~7.50 GiB usable), and 8.0 GiB
        //     boundary (ffn_ws >= 512 MiB, usable <= 8.0 GiB) -> 8.
        //     5s clip: 18_000 * 5 * 14_336 ~= 1.20 GiB; 15s clip: 45_000 * 5 * 14_336 ~= 3.00 GiB.
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(5 * GIB + 584 * MIB, None), 18_000, 14_336), 8);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(24 * GIB, Some(6 * GIB)), 45_000, 14_336), 8);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(7 * GIB + 512 * MIB, None), 18_000, 14_336), 8);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(8 * GIB, None), 18_000, 14_336), 8);
        // Exact 512 MiB / 8.0 GiB / 512-row boundary engages 8 stripes; 1 byte outside stays 1.
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(8 * GIB, None), 512, 209_716), 8);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(8 * GIB, None), 512, 209_715), 1);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(8 * GIB + 1, None), 512, 209_716), 1);

        // (b) 1 MP H3-Image @ 6 GiB (s_r ~= 4200, ffn_ws ~= 301 MiB < 512 MiB) -> 1 (no 8x weight re-read!).
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(5 * GIB + 584 * MIB, None), 4200, 14_336), 1);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(24 * GIB, Some(6 * GIB)), 4200, 14_336), 1);

        // (c) 10 GiB RTX 3080 (~9.16 GiB post-reserve usable > 8.0 GiB) uses normal 1/2/4 ratios, NOT forced 8.
        let b10_usable = mk_budget(9 * GIB + 164 * MIB, None);
        assert_eq!(recommend_ffn_row_stripes(&b10_usable, 10_000, 14_336), 1); // ~0.67 GiB (*7 <= 9.16 GiB)
        assert_eq!(recommend_ffn_row_stripes(&b10_usable, 22_000, 14_336), 2); // ~1.47 GiB (*7 > 9.16, *5 <= 9.16)
        assert_eq!(recommend_ffn_row_stripes(&b10_usable, 30_000, 14_336), 4); // ~2.00 GiB (*5 > 9.16 GiB)

        // (d) Row-count clamp prevents `stripes * 64 > rows` inversion (e.g. 384 rows -> clamped <= 4, never 8).
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(6 * GIB, None), 384, 300_000), 4);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(6 * GIB, None), 128, 1_000_000), 2);

        // (e) 64 MiB CPU test budget with small rows stays 1 (not forced 8).
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(64 * MIB, None), 64, 128), 1);
        assert_eq!(recommend_ffn_row_stripes(&mk_budget(64 * MIB, None), 1024, 1024), 1);
    }
}
