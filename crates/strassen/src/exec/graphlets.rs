//! Per-block CUDA graphlets while streaming (`cr-427`, Owner decision 2026-12-21).
//!
//! Partitions any [`CompiledPlan::schedule`] into maximal contiguous [`ScheduleSegment::ComputeRun`]
//! segments separated by [`ScheduleSegment::SyncOrCopy`] ops so each compute block captures into an
//! engine-managed `GraphSlotLease` and replays against fixed-VA `varena` ring slots while async H2D
//! transfers overlap on `copy_stream`. Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::exec::graph::{GraphFingerprint, OpGraph, OpKind, OpNode, SlotId, WeightRef};
use crate::exec::planner::{CompiledPlan, ResidencyMode, ScheduleOp};
#[cfg(any(feature = "cuda", test))]
use crate::engine::{GraphSlotKey, GraphSlotLease};

/// Default bounded-LRU capacity for [`GraphletCache`] (covers 50-block DiTs across dense+sparse
/// regimes and multi-phase ClipRows transitions without eviction; `DEFAULT_MAX_GRAPH_SLOTS = 1024`).
pub const DEFAULT_GRAPHLET_CACHE_CAP: usize = 256;

/// Engine [`GraphSlotKey`] namespace reserved for streaming graphlets (distinct from `0xEE01`).
#[cfg(any(feature = "cuda", test))]
pub(crate) const GRAPHLET_SLOT_NAMESPACE: u16 = 0xEE02;

/// One contiguous segment produced by [`partition_schedule_into_segments`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleSegment {
    /// Single non-compute op index (`WeightH2D`, copy/compute events, tile IO, `TerminalJoin`).
    SyncOrCopy(usize),
    /// Maximal contiguous range `[start_op..end_op)` of `ScheduleOp::ComputeNode` ops.
    ComputeRun {
        seg_idx: usize,
        start_op: usize,
        end_op: usize,
        capture_safe: bool,
        used_ring_slots: Vec<SlotId>,
        used_pinned_keys: Vec<(String, String)>,
    },
}

/// Deterministic identity for one captured streaming CUDA graphlet (`cr-444` P0-5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphletKey {
    pub fingerprint: GraphFingerprint,
    pub plan_layout_digest: [u8; 32],
    pub seg_idx: usize,
    pub arena_va: u64,
    pub ring_slot_vas_digest: u64,
    pub staged_offsets_digest: u64,
    pub pinned_vas_digest: u64,
}

#[derive(Default)]
struct PendingRun {
    start_op: usize,
    end_op: usize,
    all_safe: bool,
    real_ops: usize,
    ring_slots: BTreeSet<SlotId>,
    pinned_keys: BTreeSet<(String, String)>,
}

impl PendingRun {
    fn flush(pending: &mut Option<Self>, out: &mut Vec<ScheduleSegment>, next_seg: &mut usize) {
        if let Some(r) = pending.take() {
            let seg_idx = *next_seg;
            *next_seg = next_seg.saturating_add(1);
            out.push(ScheduleSegment::ComputeRun {
                seg_idx,
                start_op: r.start_op,
                end_op: r.end_op,
                capture_safe: r.all_safe && r.real_ops > 0,
                used_ring_slots: r.ring_slots.into_iter().collect(),
                used_pinned_keys: r.pinned_keys.into_iter().collect(),
            });
        }
    }
}

/// True when `node` executes a distributed Ulysses NCCL collective (`sequence_parallel` attention
/// or `GatherSequence`) that runs outside local CUDA graphlet capture while surrounding compute
/// segments capture & replay with full `ScheduleOptPlan` fusions (`cr-469`).
fn is_distributed_collective_node(graph: &OpGraph, node: Option<&OpNode>) -> bool {
    if !graph.ulysses_rank.is_distributed() {
        return false;
    }
    node.is_some_and(|n| {
        (n.sequence_parallel
            && matches!(
                n.op,
                OpKind::Attention(_) | OpKind::MaskedAttention { .. }
            ))
            || matches!(n.op, OpKind::GatherSequence { .. })
    })
}

/// Partition any [`ScheduleOp`] slice into maximal contiguous [`ScheduleSegment::ComputeRun`]
/// segments separated by [`ScheduleSegment::SyncOrCopy`] ops (weight H2D/sync barriers and, on
/// distributed Ulysses graphs, NCCL collective nodes).
pub fn partition_schedule_slice_into_segments(
    graph: &OpGraph,
    schedule: &[ScheduleOp],
    kernel_choices: &[crate::exec::kernels::KernelChoice],
) -> Vec<ScheduleSegment> {
    let mut out = Vec::new();
    let mut next_seg = 0usize;
    let mut staged: BTreeMap<SlotId, BTreeSet<(String, String)>> = BTreeMap::new();
    let mut pending: Option<PendingRun> = None;

    for (idx, op) in schedule.iter().enumerate() {
        match op {
            ScheduleOp::ComputeNode {
                node_id,
                weight_slot,
                ..
            } => {
                let node = graph.node(*node_id);
                if matches!(node.map(|n| &n.op), Some(OpKind::WeightH2D { .. }))
                    || is_distributed_collective_node(graph, node)
                {
                    PendingRun::flush(&mut pending, &mut out, &mut next_seg);
                    out.push(ScheduleSegment::SyncOrCopy(idx));
                    continue;
                }
                let safe = kernel_choices
                    .get(node_id.index())
                    .filter(|c| c.node_id == *node_id)
                    .or_else(|| kernel_choices.iter().find(|c| c.node_id == *node_id))
                    .is_some_and(|c| c.capture_safe);
                let marker = matches!(
                    node.map(|n| &n.op),
                    Some(OpKind::BlockEnter(_) | OpKind::BlockExit(_))
                );
                let run = pending.get_or_insert_with(|| PendingRun {
                    start_op: idx,
                    all_safe: true,
                    ..PendingRun::default()
                });
                run.end_op = idx + 1;
                run.all_safe &= safe;
                run.real_ops += usize::from(!marker);
                if let Some(sr) = weight_slot {
                    run.ring_slots.insert(sr.slot);
                }
                if let Some(node) = node {
                    for w in node.op.weight_refs() {
                        let k = w.scoped_cache_key();
                        let hit = weight_slot
                            .is_some_and(|sr| staged.get(&sr.slot).is_some_and(|s| s.contains(&k)));
                        if !hit {
                            run.pinned_keys.insert(k);
                        }
                    }
                }
            }
            ScheduleOp::WeightH2D { slot, weights, .. } => {
                PendingRun::flush(&mut pending, &mut out, &mut next_seg);
                let ks = weights.iter().map(WeightRef::scoped_cache_key).collect();
                staged.insert(slot.slot, ks);
                out.push(ScheduleSegment::SyncOrCopy(idx));
            }
            _ => {
                PendingRun::flush(&mut pending, &mut out, &mut next_seg);
                out.push(ScheduleSegment::SyncOrCopy(idx));
            }
        }
    }
    PendingRun::flush(&mut pending, &mut out, &mut next_seg);
    out
}

/// Partition any [`CompiledPlan::schedule`] into maximal contiguous [`ScheduleSegment::ComputeRun`]
/// segments separated by [`ScheduleSegment::SyncOrCopy`] ops (`BlockEnter`/`BlockExit` markers stay
/// inside their surrounding `ComputeRun`; marker-only runs are marked `capture_safe = false`).
pub fn partition_schedule_into_segments(
    graph: &OpGraph,
    plan: &CompiledPlan,
) -> Vec<ScheduleSegment> {
    partition_schedule_slice_into_segments(graph, &plan.schedule, &plan.arena.kernel_choices)
}

fn mix_bytes(mut h: u64, bs: &[u8]) -> u64 {
    for &b in bs {
        h = (h ^ u64::from(b))
            .wrapping_mul(0x0000_0100_0000_01b3)
            .rotate_left(7);
    }
    h
}

fn mix_u64(h: u64, v: u64) -> u64 {
    mix_bytes(h, &v.to_le_bytes())
}

fn mix_str(h: u64, s: &str) -> u64 {
    mix_bytes(mix_u64(h, s.len() as u64), s.as_bytes())
}

fn finalize_digest(h: u64) -> u64 {
    let z = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn seed_digest(domain: u64, len: usize) -> u64 {
    mix_u64(mix_u64(0xcbf2_9ce4_8422_2325, domain), len as u64)
}

/// Deterministic 256-bit digest covering a [`CompiledPlan`]'s execution layout
/// (`arena.value_slices`, `arena.workspace_slices`, kernel IDs & workspace bytes, residency mode,
/// schedule compute bindings, and `exec_generation`).
///
/// Changing any live activation slice offset, workspace slice, kernel ID, or prepared executable
/// generation changes this digest even when base VAs stay fixed (`cr-444` P0-5, `review-5400-exec` S7).
pub fn digest_plan_layout(plan: &CompiledPlan, exec_generation: u64) -> [u8; 32] {
    const SEEDS: [u64; 4] = [
        0xcbf2_9ce4_8422_2325,
        0x517c_c1b7_2722_0a95,
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
    ];
    const PRIMES: [u64; 4] = [
        0x0000_0100_0000_01b3,
        0x0000_0100_0000_01c9,
        0x0000_0100_0000_01df,
        0x0000_0100_0000_01f3,
    ];
    let mut state = SEEDS;
    let mix_u64 = |st: &mut [u64; 4], v: u64| {
        for (lane, slot) in st.iter_mut().enumerate() {
            *slot ^= v.wrapping_add((lane as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            *slot = slot
                .wrapping_mul(PRIMES[lane])
                .rotate_left(13 + (lane as u32) * 5);
        }
    };
    let mix_str = |st: &mut [u64; 4], s: &str| {
        mix_u64(st, s.len() as u64);
        let mut chunks = s.as_bytes().chunks_exact(8);
        for c in chunks.by_ref() {
            mix_u64(
                st,
                u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
            );
        }
        if !chunks.remainder().is_empty() {
            let mut tail = [0u8; 8];
            tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
            mix_u64(st, u64::from_le_bytes(tail));
        }
    };

    mix_u64(&mut state, exec_generation);
    for &w in &plan.graph_fingerprint.0 {
        mix_u64(&mut state, w);
    }
    match plan.residency_mode {
        ResidencyMode::FullResident => mix_u64(&mut state, 1),
        ResidencyMode::PartialResidentPin {
            pinned_prefix_blocks,
            tail_ring_slots,
        } => {
            mix_u64(&mut state, 2);
            mix_u64(&mut state, pinned_prefix_blocks as u64);
            mix_u64(&mut state, tail_ring_slots as u64);
        }
        ResidencyMode::FullDoubleBuffered { ring_slots } => {
            mix_u64(&mut state, 3);
            mix_u64(&mut state, ring_slots as u64);
        }
        ResidencyMode::SingleSlot => mix_u64(&mut state, 4),
        ResidencyMode::ActivationStriped { stripes } => {
            mix_u64(&mut state, 5);
            mix_u64(&mut state, stripes as u64);
        }
    }
    mix_u64(&mut state, plan.arena.base_va);
    mix_u64(&mut state, plan.arena.align_bytes);
    mix_u64(&mut state, plan.arena.total_arena_bytes);
    mix_u64(&mut state, plan.arena.vmm_window_bytes);
    mix_u64(&mut state, plan.quant_act_scratch_bytes);
    mix_u64(&mut state, plan.segment_opts.len() as u64);
    for seg in &plan.segment_opts {
        mix_u64(&mut state, seg.start_op as u64);
        mix_u64(&mut state, seg.end_op as u64);
        mix_u64(&mut state, seg.plan.skip_ops.len() as u64);
        for &s in &seg.plan.skip_ops {
            mix_u64(&mut state, s as u64);
        }
        mix_u64(&mut state, seg.plan.fused_mod_quant.len() as u64);
        mix_u64(&mut state, seg.plan.fused_act_prologues.len() as u64);
        mix_u64(&mut state, seg.plan.split_linear_in.len() as u64);
        mix_u64(&mut state, seg.plan.swiglu_linear_out.len() as u64);
        mix_u64(&mut state, seg.plan.segmented_broadcast.len() as u64);
        let df = &seg.plan.decode_fusions;
        mix_u64(&mut state, df.skip_ops.len() as u64);
        for &s in &df.skip_ops {
            mix_u64(&mut state, s as u64);
        }
        mix_u64(&mut state, df.fused_linear_argmax.len() as u64);
        mix_u64(&mut state, df.fused_add_rmsnorm_bf16.len() as u64);
        mix_u64(&mut state, df.fused_ggml_swiglu.len() as u64);
        mix_u64(&mut state, df.fused_sibling_linear.len() as u64);
        mix_u64(&mut state, df.fused_rmsnorm_q8_1.len() as u64);
        mix_u64(&mut state, df.fused_ssm_conv.len() as u64);
        mix_u64(&mut state, df.fused_gdn_decay_beta.len() as u64);
        mix_u64(&mut state, df.f32_full_attn.len() as u64);
        mix_u64(&mut state, df.f32_gdn_layers.len() as u64);
        mix_u64(&mut state, df.fused_sigmoid_gate.len() as u64);
        mix_u64(&mut state, u64::from(df.f32_residual_chain.is_some()));
        mix_u64(&mut state, df.parallel_qk_attn.len() as u64);
    }

    mix_u64(&mut state, plan.arena.value_slices.len() as u64);
    for (val_id, slice) in &plan.arena.value_slices {
        mix_u64(&mut state, u64::from(val_id.0));
        mix_u64(&mut state, slice.offset);
        mix_u64(&mut state, slice.len);
        mix_u64(&mut state, slice.align);
    }

    mix_u64(&mut state, plan.arena.workspace_slices.len() as u64);
    for (node_id, slice) in &plan.arena.workspace_slices {
        mix_u64(&mut state, u64::from(node_id.0));
        mix_u64(&mut state, slice.offset);
        mix_u64(&mut state, slice.len);
        mix_u64(&mut state, slice.align);
    }

    mix_u64(&mut state, plan.arena.kernel_choices.len() as u64);
    for choice in &plan.arena.kernel_choices {
        mix_u64(&mut state, u64::from(choice.node_id.0));
        mix_str(&mut state, &choice.kernel_id);
        mix_u64(&mut state, choice.workspace_bytes.unwrap_or(u64::MAX));
        mix_u64(&mut state, u64::from(choice.capture_safe));
    }

    mix_u64(&mut state, plan.schedule.len() as u64);
    for op in &plan.schedule {
        if let ScheduleOp::ComputeNode {
            node_id,
            kernel_id,
            input_slices,
            output_slices,
            workspace_slice,
            weight_slot,
            ..
        } = op
        {
            mix_u64(&mut state, u64::from(node_id.0));
            mix_str(&mut state, kernel_id);
            mix_u64(&mut state, input_slices.len() as u64);
            for (vid, s) in input_slices {
                mix_u64(&mut state, u64::from(vid.0));
                mix_u64(&mut state, s.offset);
                mix_u64(&mut state, s.len);
            }
            mix_u64(&mut state, output_slices.len() as u64);
            for (vid, s) in output_slices {
                mix_u64(&mut state, u64::from(vid.0));
                mix_u64(&mut state, s.offset);
                mix_u64(&mut state, s.len);
            }
            match workspace_slice {
                Some(ws) => {
                    mix_u64(&mut state, 1);
                    mix_u64(&mut state, ws.offset);
                    mix_u64(&mut state, ws.len);
                }
                None => mix_u64(&mut state, 0),
            }
            match weight_slot {
                Some(sr) => {
                    mix_u64(&mut state, 1);
                    mix_u64(&mut state, u64::from(sr.slot.0));
                    mix_u64(&mut state, sr.generation);
                }
                None => mix_u64(&mut state, 0),
            }
        }
    }

    let mut out = [0u8; 32];
    for (i, &lane) in state.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&finalize_digest(lane).to_le_bytes());
    }
    out
}

/// Deterministic 64-bit digest of the device base VAs of ring slots read by a `ComputeRun`.
pub fn digest_ring_slot_vas(slots: &[SlotId], mut va_of: impl FnMut(SlotId) -> u64) -> u64 {
    if slots.is_empty() {
        return 0;
    }
    let mut h = seed_digest(0x5249_4e47_5641_0001, slots.len());
    for &s in slots {
        h = mix_u64(mix_u64(h, u64::from(s.0)), va_of(s));
    }
    finalize_digest(h)
}

/// Deterministic 64-bit digest of staged `(slot, key) -> (offset, len)` maps in used ring slots.
pub fn digest_staged_offsets<'a, I>(
    slots: &[SlotId],
    mut offsets_of: impl FnMut(SlotId) -> Option<I>,
) -> u64
where
    I: IntoIterator<Item = (&'a (String, String), &'a (usize, usize))>,
{
    if slots.is_empty() {
        return 0;
    }
    let mut h = seed_digest(0x5354_4147_4f46_0002, slots.len());
    for &s in slots {
        h = mix_u64(h, u64::from(s.0));
        if let Some(entries) = offsets_of(s) {
            h = mix_u64(h, 1);
            let mut n = 0u64;
            for ((ws, wk), &(off, len)) in entries {
                h = mix_u64(mix_u64(mix_str(mix_str(h, ws), wk), off as u64), len as u64);
                n = n.saturating_add(1);
            }
            h = mix_u64(h, n);
        } else {
            h = mix_u64(h, 0);
        }
    }
    finalize_digest(h)
}

/// Deterministic 64-bit digest of the device base VAs of pinned weights read by a `ComputeRun`.
pub fn digest_pinned_vas(
    keys: &[(String, String)],
    mut va_of: impl FnMut(&(String, String)) -> u64,
) -> u64 {
    if keys.is_empty() {
        return 0;
    }
    let mut h = seed_digest(0x5049_4e56_4100_0003, keys.len());
    for k in keys {
        h = mix_u64(mix_str(mix_str(h, &k.0), &k.1), va_of(k));
    }
    finalize_digest(h)
}

/// Engine graph-slot key private to one `(backend_ns, fp, seg_idx)` streaming graphlet.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn graphlet_slot_key(ns: usize, fp: GraphFingerprint, seg: usize) -> GraphSlotKey {
    let mut h = seed_digest(0x4752_4150_484c_4554, seg);
    for &w in &fp.0 {
        h = mix_u64(h, w);
    }
    let (hi, lo) = (((seg >> 16) & 0xFFFF) as u16, (seg & 0xFFFF) as u16);
    (GRAPHLET_SLOT_NAMESPACE, ns, hi, lo, finalize_digest(h))
}

/// One captured streaming CUDA graphlet paired with its engine-owned `GraphSlotLease`.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CapturedGraphlet {
    pub(crate) key: GraphletKey,
    pub(crate) lease: GraphSlotLease,
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy)]
struct CacheEntry {
    captured: CapturedGraphlet,
    tick: u64,
}

/// Bounded-LRU cache of captured streaming CUDA graphlets keyed by `(GraphFingerprint, seg_idx)`.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug)]
pub(crate) struct GraphletCache {
    max_entries: usize,
    tick: u64,
    entries: BTreeMap<(GraphFingerprint, usize), CacheEntry>,
}

#[cfg(any(feature = "cuda", test))]
impl Default for GraphletCache {
    fn default() -> Self {
        Self::new(DEFAULT_GRAPHLET_CACHE_CAP)
    }
}

#[cfg(any(feature = "cuda", test))]
impl GraphletCache {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            tick: 0,
            entries: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn live_slot_indices(&self) -> Vec<usize> {
        self.entries
            .values()
            .map(|e| e.captured.lease.slot_idx)
            .collect()
    }

    /// Return the `arena_va` of any live cached graphlet for `fp` so `prepare_cuda` can swap back
    /// the exact resident arena without retiring or recapturing graphlets across stage transitions.
    pub(crate) fn preferred_arena_va(
        &self,
        fp: GraphFingerprint,
        lease_live: impl Fn(GraphSlotLease) -> bool,
    ) -> Option<u64> {
        self.entries
            .range((fp, 0)..=(fp, usize::MAX))
            .find(|(_, e)| lease_live(e.captured.lease))
            .map(|(_, e)| e.captured.key.arena_va)
    }

    /// Evict ONLY cached graphlets bound to `arena_va` and return their leases for destruction,
    /// preserving all graphlets captured against other resident arenas.
    pub(crate) fn invalidate_arena_va(&mut self, arena_va: u64) -> Vec<GraphSlotLease> {
        let mut evicted = Vec::new();
        self.entries.retain(|_, e| {
            if e.captured.key.arena_va == arena_va {
                evicted.push(e.captured.lease);
                false
            } else {
                true
            }
        });
        evicted
    }

    /// Return replayable `slot_idx` only when exact `key` matches and `lease_live` holds.
    pub(crate) fn resolve_live(
        &mut self,
        key: &GraphletKey,
        lease_live: impl Fn(GraphSlotLease) -> bool,
    ) -> Option<usize> {
        let e = self.entries.get_mut(&(key.fingerprint, key.seg_idx))?;
        if e.captured.key == *key && lease_live(e.captured.lease) {
            self.tick = self.tick.wrapping_add(1);
            e.tick = self.tick;
            return Some(e.captured.lease.slot_idx);
        }
        None
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn take_stale(
        &mut self,
        fp: GraphFingerprint,
        seg: usize,
    ) -> Option<GraphSlotLease> {
        self.entries.remove(&(fp, seg)).map(|e| e.captured.lease)
    }

    /// Insert a captured graphlet, returning any LRU-evicted or superseded leases to destroy.
    pub(crate) fn insert(&mut self, captured: CapturedGraphlet) -> Vec<GraphSlotLease> {
        let sk = (captured.key.fingerprint, captured.key.seg_idx);
        let mut evicted = Vec::new();
        if let Some(prev) = self.entries.remove(&sk)
            && prev.captured.lease.slot_idx != captured.lease.slot_idx
        {
            evicted.push(prev.captured.lease);
        }
        self.entries
            .retain(|_, e| e.captured.lease.slot_idx != captured.lease.slot_idx);
        while self.entries.len() >= self.max_entries {
            let Some(k) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.tick)
                .map(|(&k, _)| k)
            else {
                break;
            };
            if let Some(e) = self.entries.remove(&k) {
                evicted.push(e.captured.lease);
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(
            sk,
            CacheEntry {
                captured,
                tick: self.tick,
            },
        );
        evicted
    }

    /// Drain all cached entries and return their leases for destruction.
    pub(crate) fn invalidate_all(&mut self) -> Vec<GraphSlotLease> {
        std::mem::take(&mut self.entries)
            .into_values()
            .map(|e| e.captured.lease)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::author::{MemoryWeightResolver, Net};
    use crate::exec::graph::{DType, TensorDesc};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{HardwareBudget, ResidencyMode, compile_plan_ladder};
    use crate::engine::GraphSlotTable;

    fn runs_of(p: &CompiledPlan, g: &OpGraph) -> Vec<(usize, usize, usize, bool, usize, usize)> {
        let (mut cur, mut out) = (0usize, Vec::new());
        for seg in partition_schedule_into_segments(g, p) {
            match seg {
                ScheduleSegment::SyncOrCopy(i) => {
                    assert!(i == cur && !matches!(p.schedule[i], ScheduleOp::ComputeNode { .. }));
                    cur += 1;
                }
                ScheduleSegment::ComputeRun {
                    seg_idx,
                    start_op,
                    end_op,
                    capture_safe,
                    used_ring_slots,
                    used_pinned_keys,
                } => {
                    assert!(start_op == cur && end_op > start_op);
                    cur = end_op;
                    let (nr, np) = (used_ring_slots.len(), used_pinned_keys.len());
                    out.push((seg_idx, start_op, end_op, capture_safe, nr, np));
                }
            }
        }
        assert_eq!(cur, p.schedule.len());
        out
    }

    #[test]
    fn partition_splits_partial_pinned_and_full_streaming_schedules_cleanly() {
        let mut r = MemoryWeightResolver::new();
        for i in 0..5 {
            let k = format!("blocks.{i}.proj.weight");
            r.insert_f32("model", k, vec![1024, 1024]).unwrap();
        }
        let x = TensorDesc::contiguous(vec![1, 1024], DType::F32);
        let g = Net::record(&[("x", x)], &r, |net, xs| {
            let mut h = xs[0];
            for i in 0..5 {
                h = net.block(i, "blocks", |b| {
                    let n = b.rms_norm("norm", h, 1e-6)?;
                    b.linear("proj", n, 1024)
                })?;
            }
            Ok(h)
        })
        .unwrap();
        let cap = 18 << 20;
        let b = HardwareBudget {
            usable_vram_bytes: cap,
            vram_cap_bytes: Some(cap),
            pcie_h2d_gbps: 25.0,
            steps: 2,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder(&g, ExecTarget::CpuRef, &b).unwrap();

        let partial = ladder
            .plans
            .iter()
            .find(|p| p.pinned_prefix_blocks == 2 && p.ring_slots == 2)
            .unwrap();
        assert!(matches!(
            partial.residency_mode,
            ResidencyMode::PartialResidentPin {
                pinned_prefix_blocks: 2,
                tail_ring_slots: 2
            }
        ));
        let pr = runs_of(partial, &g);
        assert_eq!(pr.len(), 4);
        assert_eq!((pr[0].0, pr[0].3, pr[0].4, pr[0].5), (0, true, 0, 2));
        for (i, r) in pr.iter().enumerate().skip(1) {
            assert!((r.0, r.3, r.4, r.5) == (i, true, 1, 0) && r.2 - r.1 >= 2);
        }

        // Non-capture-safe op disables only its own ComputeRun.
        let mut nc = partial.clone();
        if let ScheduleOp::ComputeNode { node_id, .. } = nc.schedule[pr[2].1 + 1] {
            nc.arena.kernel_choices[node_id.index()].capture_safe = false;
        }
        let flags: Vec<_> = runs_of(&nc, &g).into_iter().map(|r| r.3).collect();
        assert_eq!(flags, [true, true, false, true]);

        let full = ladder
            .plans
            .iter()
            .find(|p| p.pinned_prefix_blocks == 0 && p.ring_slots == 2)
            .unwrap();
        assert!(matches!(
            full.residency_mode,
            ResidencyMode::FullDoubleBuffered { ring_slots: 2 }
        ));
        let fr = runs_of(full, &g);
        assert_eq!(fr.len(), 5);
        for (i, r) in fr.iter().enumerate() {
            assert_eq!((r.0, r.3, r.4, r.5), (i, true, 1, 0));
        }
    }

    #[test]
    fn graphlet_key_invalidation_lru_eviction_and_distinct_slot_keys() {
        let fp = GraphFingerprint([11, 22, 33, 44]);
        let fp_b = GraphFingerprint([4, 3, 2, 1]);
        let k0 = graphlet_slot_key(1, fp, 0);
        assert!(k0 != graphlet_slot_key(1, fp, 1) && k0 != graphlet_slot_key(2, fp, 0));
        assert!(k0 != graphlet_slot_key(1, fp_b, 0) && k0.0 == GRAPHLET_SLOT_NAMESPACE);

        let slots = [SlotId(0)];
        let pin = vec![("model".to_owned(), "head.weight".to_owned())];
        let off_a = BTreeMap::from([(("model".to_owned(), "b2.w".to_owned()), (0, 4096))]);
        let off_b = BTreeMap::from([(("model".to_owned(), "b2.w".to_owned()), (256, 4096))]);
        let layout_a = [0x11u8; 32];
        let layout_b = [0x22u8; 32];
        let key = GraphletKey {
            fingerprint: fp,
            plan_layout_digest: layout_a,
            seg_idx: 1,
            arena_va: 0x1000_0000,
            ring_slot_vas_digest: digest_ring_slot_vas(&slots, |_| 0x2000_0000),
            staged_offsets_digest: digest_staged_offsets(&slots, |_| Some(off_a.iter())),
            pinned_vas_digest: digest_pinned_vas(&pin, |_| 0x3000_0000),
        };
        let (ours, theirs) = (Arc::new(()), Arc::new(()));
        let (ow, tw) = (Arc::downgrade(&ours), Arc::downgrade(&theirs));
        let mut t1 = GraphSlotTable::new(1);
        let k1 = graphlet_slot_key(1, fp, 1);
        let (lease, _) = t1.resolve_with_evictions(k1, &ow, &[], &[]).unwrap();
        let mut cache = GraphletCache::new(DEFAULT_GRAPHLET_CACHE_CAP);
        assert!(cache.insert(CapturedGraphlet { key, lease }).is_empty());
        assert_eq!(
            cache.resolve_live(&key, |l| t1.is_lease_live(l)),
            Some(lease.slot_idx)
        );

        let mut bads = [key; 5];
        bads[0].arena_va = 0x1000_2000;
        bads[1].ring_slot_vas_digest = digest_ring_slot_vas(&slots, |_| 0x2000_4000);
        bads[2].staged_offsets_digest = digest_staged_offsets(&slots, |_| Some(off_b.iter()));
        bads[3].pinned_vas_digest = digest_pinned_vas(&pin, |_| 0x3000_8000);
        bads[4].plan_layout_digest = layout_b;
        for bad in bads {
            assert!(bad != key && cache.resolve_live(&bad, |l| t1.is_lease_live(l)).is_none());
        }
        let k2 = graphlet_slot_key(2, fp, 1);
        let (other, ev) = t1.resolve_with_evictions(k2, &tw, &[], &[]).unwrap();
        assert_eq!((other.slot_idx, ev), (lease.slot_idx, vec![lease.slot_idx]));
        assert_eq!(cache.resolve_live(&key, |l| t1.is_lease_live(l)), None);

        let mut t4 = GraphSlotTable::new(4);
        let mut mk = |seg_idx: usize| {
            let k = graphlet_slot_key(1, fp, seg_idx);
            let (lease, _) = t4.resolve_with_evictions(k, &ow, &[], &[]).unwrap();
            CapturedGraphlet {
                key: GraphletKey { seg_idx, ..key },
                lease,
            }
        };
        let (g0, g1, g2) = (mk(0), mk(1), mk(2));
        let mut lru = GraphletCache::new(2);
        assert!(lru.insert(g0).is_empty() && lru.insert(g1).is_empty());
        assert_eq!(
            lru.resolve_live(&g0.key, |l| t4.is_lease_live(l)),
            Some(g0.lease.slot_idx)
        );
        assert_eq!(lru.insert(g2), vec![g1.lease]);
        assert!(lru.resolve_live(&g1.key, |l| t4.is_lease_live(l)).is_none());
        let drained = lru.invalidate_all();
        assert_eq!(drained.len(), 2);
        assert!(drained.contains(&g0.lease) && drained.contains(&g2.lease) && lru.len() == 0);

        // Multi-arena graphlet retention: `preferred_arena_va` resolves each fingerprint's bound
        // arena, and `invalidate_arena_va` evicts ONLY the retired arena's graphlets while
        // preserving dense+sparse graphlets on the kept arena.
        let mut t_multi = GraphSlotTable::new(8);
        let va_dit = 0x1000_0000_u64;
        let va_vae = 0x2000_0000_u64;
        let mut mk_for = |fp_cur: GraphFingerprint, seg_idx: usize, arena_va: u64| {
            let sk = graphlet_slot_key(1, fp_cur, seg_idx);
            let (lease, _) = t_multi.resolve_with_evictions(sk, &ow, &[], &[]).unwrap();
            CapturedGraphlet {
                key: GraphletKey {
                    fingerprint: fp_cur,
                    seg_idx,
                    arena_va,
                    ..key
                },
                lease,
            }
        };
        let d0 = mk_for(fp, 0, va_dit);
        let d1 = mk_for(fp, 1, va_dit);
        let v0 = mk_for(fp_b, 0, va_vae);
        let mut multi = GraphletCache::new(DEFAULT_GRAPHLET_CACHE_CAP);
        assert!(multi.insert(d0).is_empty() && multi.insert(d1).is_empty() && multi.insert(v0).is_empty());
        assert_eq!(
            multi.preferred_arena_va(fp, |l| t_multi.is_lease_live(l)),
            Some(va_dit)
        );
        assert_eq!(
            multi.preferred_arena_va(fp_b, |l| t_multi.is_lease_live(l)),
            Some(va_vae)
        );
        let retired = multi.invalidate_arena_va(va_vae);
        assert_eq!(retired, vec![v0.lease]);
        assert_eq!(
            multi.preferred_arena_va(fp_b, |l| t_multi.is_lease_live(l)),
            None
        );
        assert_eq!(
            multi.resolve_live(&d0.key, |l| t_multi.is_lease_live(l)),
            Some(d0.lease.slot_idx)
        );
        assert_eq!(
            multi.resolve_live(&d1.key, |l| t_multi.is_lease_live(l)),
            Some(d1.lease.slot_idx)
        );
    }

    #[test]
    fn plan_layout_digest_invalidates_when_activation_slice_offset_changes_at_fixed_vas() {
        let mut r = MemoryWeightResolver::new();
        r.insert_f32("model", "p.weight", [4, 4]).unwrap();
        let g = Net::record(
            &[("x", TensorDesc::contiguous([1, 4], DType::F32))],
            &r,
            |net, xs| net.linear("p", xs[0], 4),
        )
        .unwrap();
        let b = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let plan_a = compile_plan_ladder(&g, ExecTarget::CpuRef, &b)
            .unwrap()
            .plans
            .remove(0);
        let mut plan_b = plan_a.clone();
        // Shift a live activation slice offset while keeping fingerprint and base VAs identical.
        let out_val = g.outputs[0];
        plan_b.arena.value_slices.get_mut(&out_val).unwrap().offset += 256;

        let da = digest_plan_layout(&plan_a, 1);
        let db = digest_plan_layout(&plan_b, 1);
        let dc = digest_plan_layout(&plan_a, 2);
        assert_ne!(da, db, "changing an activation slice offset must change plan_layout_digest");
        assert_ne!(da, dc, "changing exec_generation must change plan_layout_digest");
    }

    #[test]
    fn partition_splits_distributed_ulysses_at_sp_attention_across_2_4_7_8_ranks() {
        use crate::exec::check::verify_schedule;
        use crate::exec::graph::{AttentionMask, AttentionParams, GraphBuilder, PrecisionReq};
        use crate::exec::ulysses::UlyssesRankConfig;

        let heads = 56usize;
        let hd = 128usize;
        let global_seq = 131usize; // not divisible by 2, 4, 7, or 8

        for ws in [2usize, 4, 7, 8] {
            let local_seq = global_seq.div_ceil(ws);
            let mut gb = GraphBuilder::new();
            gb.set_ulysses_rank(UlyssesRankConfig::new(ws - 1, ws).unwrap());
            let d = TensorDesc::contiguous(vec![1, local_seq, heads, hd], DType::Bf16);
            let (q0, k0, v0) = (gb.input("q0", d.clone()), gb.input("k0", d.clone()), gb.input("v0", d.clone()));
            let (q1, k1, v1) = (gb.input("q1", d.clone()), gb.input("k1", d.clone()), gb.input("v1", d));
            let o0 = gb.attention_sequence_parallel_with_global_seq(
                "sp_attn_0",
                q0,
                k0,
                v0,
                AttentionParams {
                    heads,
                    kv_heads: heads,
                    head_dim: hd,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
                global_seq,
                global_seq,
                PrecisionReq::exact_dense(),
                &[],
                &[],
            );
            let mid = gb.silu_mul("mid_op", o0, q1, PrecisionReq::exact_dense());
            let o1 = gb.attention_sequence_parallel_with_global_seq(
                "sp_attn_1",
                mid,
                k1,
                v1,
                AttentionParams {
                    heads,
                    kv_heads: heads,
                    head_dim: hd,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
                global_seq,
                global_seq,
                PrecisionReq::exact_dense(),
                &[],
                &[],
            );
            let out = gb.silu_mul("tail_op", o1, v0, PrecisionReq::exact_dense());
            gb.mark_output(out);
            let g = gb.finish().unwrap();

            let open = HardwareBudget {
                usable_vram_bytes: 2 << 30,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            };
            let plan = compile_plan_ladder(&g, ExecTarget::CpuRef, &open)
                .unwrap()
                .primary()
                .unwrap()
                .clone();
            verify_schedule(&g, &plan).unwrap();

            let segs = partition_schedule_into_segments(&g, &plan);
            let sp_boundaries: Vec<usize> = segs
                .iter()
                .filter_map(|s| match *s {
                    ScheduleSegment::SyncOrCopy(op_i)
                        if matches!(plan.schedule[op_i], ScheduleOp::ComputeNode { .. }) =>
                    {
                        Some(op_i)
                    }
                    _ => None,
                })
                .collect();
            let compute_runs: Vec<(usize, usize, bool)> = segs
                .iter()
                .filter_map(|s| match *s {
                    ScheduleSegment::ComputeRun {
                        start_op,
                        end_op,
                        capture_safe,
                        ..
                    } => Some((start_op, end_op, capture_safe)),
                    _ => None,
                })
                .collect();
            assert_eq!(
                sp_boundaries.len(),
                2,
                "world_size={ws}: both SP attention nodes must become SyncOrCopy boundaries"
            );
            assert_eq!(
                compute_runs.len(),
                2,
                "world_size={ws}: mid_add and tail_add must form separate capture-safe ComputeRuns"
            );
            assert!(
                compute_runs.iter().all(|&(_, _, safe)| safe),
                "world_size={ws}: local ComputeRuns between SP collectives must remain capture-safe"
            );
        }
    }
}
