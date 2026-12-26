//! Runtime-owned Ulysses Sequence Parallelism (`strassen::exec::ulysses`, `cr-438` / `cr-422`).
//!
//! Keeps model `forward()` rank-agnostic while `strassen::exec` owns per-rank sequence/head
//! partitioning (`UlyssesRankConfig`, `UlyssesShardPlan`), generalized multi-modal segment
//! intersections (`SequenceSegment`, `RankSegmentSlice`), and exact per-rank activation + NCCL
//! All-to-All buffer accounting (`UlyssesCollectiveOp`, `UlyssesGraphPlan`, `plan_graph_ulysses`).
//! Single-rank execution (`world_size == 1`) is a zero-cost no-op.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::exec::graph::{DType, NodeId, OpGraph, OpKind};
use crate::exec::kernels::PlanError;
use crate::exec::planner::round_vmm_window;
use crate::engine::ProcessGroup;

/// Maximum distinct Ulysses workspace geometries cached concurrently per rank in `ProcessGroup`.
pub const MAX_CACHED_ULYSSES_WORKSPACES: usize = 8;

/// Runtime-owned multi-GPU Ulysses rank identity (`world_size == 1` is a zero-cost no-op).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct UlyssesRankConfig {
    pub rank: usize,
    pub world_size: usize,
}

impl Default for UlyssesRankConfig {
    #[inline]
    fn default() -> Self { Self::single() }
}

impl UlyssesRankConfig {
    #[inline] pub const fn single() -> Self { Self { rank: 0, world_size: 1 } }
    #[inline] pub fn from_process_group(pg: &ProcessGroup) -> Self { Self { rank: pg.rank(), world_size: pg.world_size() } }
    #[inline] pub const fn is_distributed(self) -> bool { self.world_size > 1 }
    #[inline] pub const fn is_single_rank(self) -> bool { self.world_size <= 1 }

    pub fn new(rank: usize, world_size: usize) -> Result<Self, PlanError> {
        let cfg = Self { rank, world_size };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(self) -> Result<(), PlanError> {
        if self.world_size == 0 || self.rank >= self.world_size {
            return Err(PlanError::InvalidGraph(format!(
                "invalid UlyssesRankConfig rank={} for world_size={}", self.rank, self.world_size
            )));
        }
        Ok(())
    }
}

/// Contiguous modality segment inside a concatenated multi-modal sequence (e.g. text/video/audio/ref).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SequenceSegment {
    pub name: String,
    pub start: usize,
    pub len: usize,
}

impl SequenceSegment {
    pub fn new(name: impl Into<String>, start: usize, len: usize) -> Self {
        Self { name: name.into(), start, len }
    }

    #[inline] pub const fn end(&self) -> usize { self.start.saturating_add(self.len) }

    /// Pack contiguous named segments back-to-back starting at global token `0`.
    pub fn packed(specs: &[(&str, usize)]) -> Vec<Self> {
        let mut cursor = 0usize;
        specs.iter().map(|&(name, len)| {
            let seg = Self::new(name, cursor, len);
            cursor = cursor.saturating_add(len);
            seg
        }).collect()
    }
}

/// Exact intersection of one [`SequenceSegment`] with a single rank's unpadded local shard.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RankSegmentSlice {
    pub name: String,
    pub global_offset: usize,
    pub local_offset: usize,
    pub len: usize,
}

impl RankSegmentSlice {
    #[inline] pub const fn global_range(&self) -> Range<usize> { self.global_offset..(self.global_offset + self.len) }
    #[inline] pub const fn local_range(&self) -> Range<usize> { self.local_offset..(self.local_offset + self.len) }
    #[inline] pub const fn segment_offset(&self, seg: &SequenceSegment) -> usize { self.global_offset.saturating_sub(seg.start) }
}

/// Per-rank sequence/head shard plan and NCCL All-to-All Q/K/V/O scratch geometry.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UlyssesShardPlan {
    pub rank_cfg: UlyssesRankConfig,
    pub seq_len: usize,
    pub padded_seq_len: usize,
    pub kv_seq_len: usize,
    pub padded_kv_seq_len: usize,
    pub local_seq_offset: usize,
    pub local_seq_len: usize,
    pub valid_local_seq_len: usize,
    pub pad_tokens: usize,
    pub local_kv_seq_offset: usize,
    pub local_kv_seq_len: usize,
    pub valid_local_kv_seq_len: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub local_head_offset: usize,
    pub local_head_count: usize,
    pub local_kv_head_offset: usize,
    pub local_kv_head_count: usize,
    pub kv_head_replication: usize,
}

fn checked_mul(a: u64, b: u64, ctx: &str) -> Result<u64, PlanError> {
    a.checked_mul(b).ok_or_else(|| PlanError::ArithmeticOverflow { context: ctx.to_owned() })
}

fn checked_add(a: u64, b: u64, ctx: &str) -> Result<u64, PlanError> {
    a.checked_add(b).ok_or_else(|| PlanError::ArithmeticOverflow { context: ctx.to_owned() })
}

fn checked_prod(factors: &[usize], ctx: &str) -> Result<u64, PlanError> {
    factors.iter().try_fold(1u64, |acc, &f| checked_mul(acc, f as u64, ctx))
}

impl UlyssesShardPlan {
    /// Build a self-attention (`seq_q == seq_kv`) shard plan for `rank_cfg`.
    pub fn new(rank_cfg: UlyssesRankConfig, seq_len: usize, heads: usize, kv_heads: usize, head_dim: usize) -> Result<Self, PlanError> {
        Self::new_cross(rank_cfg, seq_len, seq_len, heads, kv_heads, head_dim)
    }

    /// Build a cross-attention (`seq_q`, `seq_kv`) shard plan validating head sharding & GQA replication.
    pub fn new_cross(
        rank_cfg: UlyssesRankConfig, seq_q: usize, seq_kv: usize, heads: usize, kv_heads: usize, head_dim: usize,
    ) -> Result<Self, PlanError> {
        rank_cfg.validate()?;
        if seq_q == 0 || seq_kv == 0 || heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(PlanError::InvalidGraph(format!(
                "UlyssesShardPlan requires positive dims (sq={seq_q}, sk={seq_kv}, h={heads}, hkv={kv_heads}, d={head_dim})"
            )));
        }
        let (rank, world_size) = (rank_cfg.rank, rank_cfg.world_size);
        if !heads.is_multiple_of(kv_heads) || !heads.is_multiple_of(world_size) {
            return Err(PlanError::InvalidGraph(format!(
                "UlyssesShardPlan requires heads ({heads}) divisible by kv_heads ({kv_heads}) and world_size ({world_size})"
            )));
        }
        let local_head_count = heads / world_size;
        let (local_kv_head_count, local_kv_head_offset, kv_head_replication) =
            if kv_heads.is_multiple_of(world_size) {
                let c = kv_heads / world_size;
                (c, rank * c, 1)
            } else if world_size.is_multiple_of(kv_heads) {
                let rep = world_size / kv_heads;
                (1, rank / rep, rep)
            } else {
                return Err(PlanError::InvalidGraph(format!(
                    "UlyssesShardPlan requires kv_heads ({kv_heads}) divisible by world_size ({world_size}) or GQA replication"
                )));
            };

        let padded_seq_len = seq_q.checked_next_multiple_of(world_size)
            .ok_or_else(|| PlanError::ArithmeticOverflow { context: "padded_seq_len".into() })?;
        let local_seq_len = padded_seq_len / world_size;
        let local_seq_offset = rank * local_seq_len;
        let valid_local_seq_len = seq_q.saturating_sub(local_seq_offset).min(local_seq_len);

        let padded_kv_seq_len = seq_kv.checked_next_multiple_of(world_size)
            .ok_or_else(|| PlanError::ArithmeticOverflow { context: "padded_kv_seq_len".into() })?;
        let local_kv_seq_len = padded_kv_seq_len / world_size;
        let local_kv_seq_offset = rank * local_kv_seq_len;
        let valid_local_kv_seq_len = seq_kv.saturating_sub(local_kv_seq_offset).min(local_kv_seq_len);

        Ok(Self {
            rank_cfg, seq_len: seq_q, padded_seq_len, kv_seq_len: seq_kv, padded_kv_seq_len,
            local_seq_offset, local_seq_len, valid_local_seq_len, pad_tokens: local_seq_len - valid_local_seq_len,
            local_kv_seq_offset, local_kv_seq_len, valid_local_kv_seq_len,
            heads, kv_heads, head_dim, local_head_offset: rank * local_head_count, local_head_count,
            local_kv_head_offset, local_kv_head_count, kv_head_replication,
        })
    }

    /// Reconstruct a [`UlyssesShardPlan`] from a per-rank sharded attention node's local sequence lengths.
    pub fn from_local_attention(
        rank_cfg: UlyssesRankConfig, local_seq_q: usize, local_seq_kv: usize, heads: usize, kv_heads: usize, head_dim: usize,
    ) -> Result<Self, PlanError> {
        Self::from_local_attention_with_global(rank_cfg, local_seq_q, local_seq_kv, None, None, heads, kv_heads, head_dim)
    }

    /// Reconstruct a [`UlyssesShardPlan`] using explicit unpadded global sequence lengths when
    /// provided (`cr-444` P0-4 / `A14`), validating exact padded-shard consistency and never
    /// confusing `valid_tokens + pad` with all-valid tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn from_local_attention_with_global(
        rank_cfg: UlyssesRankConfig,
        local_seq_q: usize,
        local_seq_kv: usize,
        global_seq_q: Option<usize>,
        global_seq_kv: Option<usize>,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, PlanError> {
        rank_cfg.validate()?;
        let padded_q = local_seq_q.checked_mul(rank_cfg.world_size).ok_or_else(|| PlanError::ArithmeticOverflow { context: "global_seq_q".into() })?;
        let padded_kv = local_seq_kv.checked_mul(rank_cfg.world_size).ok_or_else(|| PlanError::ArithmeticOverflow { context: "global_seq_kv".into() })?;
        let sq = match global_seq_q {
            Some(gq) => {
                if gq == 0 || gq > padded_q || gq.checked_next_multiple_of(rank_cfg.world_size) != Some(padded_q) {
                    return Err(PlanError::InvalidGraph(format!(
                        "SP attention global_seq_q={gq} disagrees with local_seq_q={local_seq_q} on world_size={}",
                        rank_cfg.world_size
                    )));
                }
                gq
            }
            None => padded_q,
        };
        let sk = match global_seq_kv {
            Some(gkv) => {
                if gkv == 0 || gkv > padded_kv || gkv.checked_next_multiple_of(rank_cfg.world_size) != Some(padded_kv) {
                    return Err(PlanError::InvalidGraph(format!(
                        "SP attention global_seq_kv={gkv} disagrees with local_seq_kv={local_seq_kv} on world_size={}",
                        rank_cfg.world_size
                    )));
                }
                gkv
            }
            None => padded_kv,
        };
        Self::new_cross(rank_cfg, sq, sk, heads, kv_heads, head_dim)
    }

    /// Intersect one [`SequenceSegment`] with this rank's unpadded query shard (excluding pad tail).
    pub fn intersect_segment(&self, segment: &SequenceSegment) -> Option<RankSegmentSlice> {
        let s_start = self.local_seq_offset;
        let s_end = s_start.saturating_add(self.valid_local_seq_len);
        let (lo, hi) = (segment.start.max(s_start), segment.end().min(s_end));
        (lo < hi).then(|| RankSegmentSlice { name: segment.name.clone(), global_offset: lo, local_offset: lo - s_start, len: hi - lo })
    }

    /// Intersect all modality segments with this rank's unpadded local query shard.
    pub fn intersect_segments(&self, segments: &[SequenceSegment]) -> Vec<RankSegmentSlice> {
        segments.iter().filter_map(|s| self.intersect_segment(s)).collect()
    }

    /// Build per-rank shard plans and modality intersections across `0..world_size`.
    pub fn all_rank_segments(
        world_size: usize, seq_len: usize, heads: usize, kv_heads: usize, head_dim: usize, segments: &[SequenceSegment],
    ) -> Result<Vec<(Self, Vec<RankSegmentSlice>)>, PlanError> {
        if world_size == 0 {
            return Err(PlanError::InvalidGraph("all_rank_segments requires world_size >= 1".into()));
        }
        (0..world_size).map(|r| {
            let plan = Self::new(UlyssesRankConfig::new(r, world_size)?, seq_len, heads, kv_heads, head_dim)?;
            let slices = plan.intersect_segments(segments);
            Ok((plan, slices))
        }).collect()
    }

    /// Head-sharded Q/K/V/O buffer bytes allocated per rank (`0` when `world_size == 1`).
    pub fn head_buffers_bytes(&self, batch: usize, dtype: DType) -> Result<u64, PlanError> {
        if !self.rank_cfg.is_distributed() || batch == 0 { return Ok(0); }
        let eb = dtype.byte_size();
        let q = checked_prod(&[batch, self.padded_seq_len, self.local_head_count, self.head_dim, eb], "q/o head bufs")?;
        let kv = checked_prod(&[batch, self.padded_kv_seq_len, self.local_kv_head_count, self.head_dim, eb], "k/v head bufs")?;
        checked_add(checked_mul(q, 2, "q+o head bufs")?, checked_mul(kv, 2, "k+v head bufs")?, "head bufs")
    }

    /// Compacted remote-peer NCCL All-to-All send/recv staging buffer bytes (`0` when `world_size == 1`).
    pub fn staging_buffers_bytes(&self, batch: usize, dtype: DType) -> Result<u64, PlanError> {
        if !self.rank_cfg.is_distributed() || batch == 0 { return Ok(0); }
        let (eb, peers) = (dtype.byte_size(), self.rank_cfg.world_size - 1);
        let q = checked_prod(&[batch, self.local_seq_len, peers, self.local_head_count, self.head_dim, eb], "q/o staging")?;
        let kv = checked_prod(&[batch, self.local_kv_seq_len, peers, self.local_kv_head_count, self.head_dim, eb], "k/v staging")?;
        checked_add(checked_mul(q, 2, "q+o staging")?, checked_mul(kv, 2, "k+v staging")?, "staging bufs")
    }

    /// Exact per-rank NCCL All-to-All Q/K/V/O scratch bytes for `batch = 1` (`0` on single rank).
    pub fn comm_scratch_bytes(&self, dtype: DType) -> Result<u64, PlanError> {
        self.comm_scratch_bytes_for_batch(1, dtype)
    }

    /// Exact per-rank NCCL All-to-All Q/K/V/O scratch bytes for `batch` (`0` on single rank).
    pub fn comm_scratch_bytes_for_batch(&self, batch: usize, dtype: DType) -> Result<u64, PlanError> {
        checked_add(self.head_buffers_bytes(batch, dtype)?, self.staging_buffers_bytes(batch, dtype)?, "ulysses comm scratch")
    }

    /// Per-rank sequence-sharded Q/K/V/O activation bytes (`[B, local_seq, H, D]` × 4).
    pub fn per_rank_attention_activation_bytes(&self, batch: usize, dtype: DType) -> Result<u64, PlanError> {
        if batch == 0 { return Ok(0); }
        let eb = dtype.byte_size();
        let q = checked_prod(&[batch, self.local_seq_len, self.heads, self.head_dim, eb], "local q/o act")?;
        let kv = checked_prod(&[batch, self.local_kv_seq_len, self.kv_heads, self.head_dim, eb], "local k/v act")?;
        checked_add(checked_mul(q, 2, "local q+o act")?, checked_mul(kv, 2, "local k+v act")?, "local attn act")
    }
}

/// Find contiguous runs `(start_in_modality, len)` of rows whose packed global index falls inside
/// `[lo, hi)`, returning `(runs, total_local_rows)`.
pub fn build_local_row_runs(indices: &[usize], lo: usize, hi: usize) -> (Vec<(usize, usize)>, usize) {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut total = 0usize;
    for (local_i, &packed_idx) in indices.iter().enumerate() {
        if packed_idx >= lo && packed_idx < hi {
            if let Some(last) = runs.last_mut()
                && last.0 + last.1 == local_i
            {
                last.1 += 1;
            } else {
                runs.push((local_i, 1));
            }
            total += 1;
        }
    }
    (runs, total)
}

/// Extract contiguous row runs from row-major `src` (`[_, cols]`).
pub fn gather_row_runs_f32(src: &[f32], runs: &[(usize, usize)], cols: usize) -> Vec<f32> {
    let total_rows: usize = runs.iter().map(|&(_, l)| l).sum();
    let mut out = Vec::with_capacity(total_rows * cols);
    for &(start, len) in runs {
        out.extend_from_slice(&src[start * cols..(start + len) * cols]);
    }
    out
}

/// Validate counts, checked byte products, and shard byte length, then scatter ragged
/// little-endian `f32` rank shards gathered on rank 0 back into `[total_rows, cols]`.
pub fn scatter_rank_shards_f32(
    gathered_bytes: &[u8],
    all_runs: &[Vec<(usize, usize)>],
    total_rows: usize,
    cols: usize,
) -> Result<Vec<f32>, PlanError> {
    let total_elems = total_rows.checked_mul(cols).ok_or_else(|| PlanError::ArithmeticOverflow {
        context: "scatter_rank_shards_f32 total_rows * cols".into(),
    })?;
    let row_bytes = cols
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| PlanError::ArithmeticOverflow {
            context: "scatter_rank_shards_f32 cols * 4".into(),
        })?;
    if !gathered_bytes.len().is_multiple_of(std::mem::size_of::<f32>()) {
        return Err(PlanError::InvalidGraph(format!(
            "scatter_rank_shards_f32 gathered_bytes len {} is not a multiple of 4",
            gathered_bytes.len()
        )));
    }

    let mut expected_rows = 0usize;
    for (rank, runs) in all_runs.iter().enumerate() {
        for &(start, len) in runs {
            let end = start.checked_add(len).ok_or_else(|| PlanError::ArithmeticOverflow {
                context: format!("scatter_rank_shards_f32 rank {rank} run end"),
            })?;
            if end > total_rows {
                return Err(PlanError::InvalidGraph(format!(
                    "scatter_rank_shards_f32 rank {rank} run {start}..{end} exceeds total_rows={total_rows}"
                )));
            }
            expected_rows = expected_rows.checked_add(len).ok_or_else(|| {
                PlanError::ArithmeticOverflow {
                    context: "scatter_rank_shards_f32 expected_rows".into(),
                }
            })?;
        }
    }
    let expected_bytes = expected_rows.checked_mul(row_bytes).ok_or_else(|| {
        PlanError::ArithmeticOverflow {
            context: "scatter_rank_shards_f32 expected_rows * row_bytes".into(),
        }
    })?;
    if gathered_bytes.len() != expected_bytes {
        return Err(PlanError::InvalidGraph(format!(
            "scatter_rank_shards_f32 gathered_bytes len {} != expected {} ({expected_rows} rows * {cols} cols * 4 B)",
            gathered_bytes.len(),
            expected_bytes
        )));
    }

    let mut out = vec![0.0_f32; total_elems];
    let mut cursor = 0usize;
    let chunks = gathered_bytes.as_chunks::<4>().0;
    for runs in all_runs {
        for &(start, len) in runs {
            let n = len * cols;
            let dst = &mut out[start * cols..(start + len) * cols];
            for (d, &b) in dst.iter_mut().zip(&chunks[cursor..cursor + n]) {
                *d = f32::from_le_bytes(b);
            }
            cursor += n;
        }
    }
    Ok(out)
}

/// Rank-local Ulysses shard plan for one target modality embedded in a globally packed sequence.
///
/// Partitions by global padded sequence chunks `s_r = ceil(global_seq / world_size)` and maps
/// each modality's `target_packed_indices` against each rank's global range `[r * s_r, (r + 1) * s_r)`.
/// This preserves exact per-rank ragged counts (e.g. `global_seq = 137`, `target = 19..112` on
/// 2 ranks splits at global index `69` into `50` and `43` rows, not naive `47` and `46`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UlyssesRowShardPlan {
    pub rank_cfg: UlyssesRankConfig,
    pub global_seq: usize,
    pub s_r: usize,
    pub local_range: (usize, usize),
    pub pad_len: usize,
    pub local_runs: Vec<(usize, usize)>,
    pub local_row_count: usize,
    pub rank_row_counts: Vec<usize>,
    pub all_rank_runs: Vec<Vec<(usize, usize)>>,
}

impl UlyssesRowShardPlan {
    /// Partition `target_packed_indices` across `rank_cfg.world_size` uniform padded sequence
    /// chunks `s_r = ceil(global_seq / world_size)`.
    pub fn build(
        global_seq: usize,
        rank_cfg: UlyssesRankConfig,
        target_packed_indices: &[usize],
    ) -> Self {
        let ws = rank_cfg.world_size.max(1);
        let rank = rank_cfg.rank;
        assert!(
            rank < ws,
            "invalid UlyssesRankConfig rank={rank} for world_size={ws}"
        );
        let s_r = global_seq.div_ceil(ws);
        let r_start = rank.saturating_mul(s_r).min(global_seq);
        let r_end = (rank + 1).saturating_mul(s_r).min(global_seq);
        let valid_local = r_end.saturating_sub(r_start);
        let pad_len = s_r.saturating_sub(valid_local);

        let mut all_rank_runs = Vec::with_capacity(ws);
        let mut rank_row_counts = Vec::with_capacity(ws);
        for r in 0..ws {
            let lo = r.saturating_mul(s_r).min(global_seq);
            let hi = (r + 1).saturating_mul(s_r).min(global_seq);
            let (runs, count) = build_local_row_runs(target_packed_indices, lo, hi);
            all_rank_runs.push(runs);
            rank_row_counts.push(count);
        }
        let local_runs = all_rank_runs[rank].clone();
        let local_row_count = rank_row_counts[rank];

        Self {
            rank_cfg,
            global_seq,
            s_r,
            local_range: (r_start, r_end),
            pad_len,
            local_runs,
            local_row_count,
            rank_row_counts,
            all_rank_runs,
        }
    }

    /// Gather this rank's local rows from the full `[total_rows, cols]` host buffer, returning a
    /// 1-row zero placeholder when `local_row_count == 0` so device state tensors stay non-empty.
    pub fn gather_local_rows_f32(&self, full_rows: &[f32], cols: usize) -> Vec<f32> {
        if self.local_row_count > 0 {
            gather_row_runs_f32(full_rows, &self.local_runs, cols)
        } else {
            vec![0.0_f32; cols]
        }
    }

    /// Validate plan tables, run bounds, and checked `f32` byte products, returning
    /// `(rank_byte_counts, total_gathered_bytes)`.
    pub fn checked_rank_byte_counts(
        &self,
        total_rows: usize,
        cols: usize,
    ) -> Result<(Vec<usize>, usize), PlanError> {
        self.rank_cfg.validate()?;
        let ws = self.rank_cfg.world_size;
        let rank = self.rank_cfg.rank;
        if self.rank_row_counts.len() != ws || self.all_rank_runs.len() != ws {
            return Err(PlanError::InvalidGraph(format!(
                "UlyssesRowShardPlan rank table mismatch: world_size={ws}, rank_row_counts={}, all_rank_runs={}",
                self.rank_row_counts.len(),
                self.all_rank_runs.len()
            )));
        }
        if self.local_row_count != self.rank_row_counts[rank]
            || self.local_runs != self.all_rank_runs[rank]
        {
            return Err(PlanError::InvalidGraph(format!(
                "UlyssesRowShardPlan rank {rank} local fields disagree with rank tables"
            )));
        }
        let _total_elems = total_rows.checked_mul(cols).ok_or_else(|| {
            PlanError::ArithmeticOverflow {
                context: "UlyssesRowShardPlan total_rows * cols".into(),
            }
        })?;
        let row_bytes = cols
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| PlanError::ArithmeticOverflow {
                context: "UlyssesRowShardPlan cols * 4".into(),
            })?;

        let mut rank_byte_counts = Vec::with_capacity(ws);
        let mut total_bytes = 0usize;
        for r in 0..ws {
            let mut run_rows = 0usize;
            for &(start, len) in &self.all_rank_runs[r] {
                let end = start.checked_add(len).ok_or_else(|| PlanError::ArithmeticOverflow {
                    context: format!("UlyssesRowShardPlan rank {r} run end"),
                })?;
                if end > total_rows {
                    return Err(PlanError::InvalidGraph(format!(
                        "UlyssesRowShardPlan rank {r} run {start}..{end} exceeds total_rows={total_rows}"
                    )));
                }
                run_rows = run_rows.checked_add(len).ok_or_else(|| {
                    PlanError::ArithmeticOverflow {
                        context: format!("UlyssesRowShardPlan rank {r} run row sum"),
                    }
                })?;
            }
            if run_rows != self.rank_row_counts[r] {
                return Err(PlanError::InvalidGraph(format!(
                    "UlyssesRowShardPlan rank {r} run row sum ({run_rows}) != rank_row_counts[{r}] ({})",
                    self.rank_row_counts[r]
                )));
            }
            let bytes = self.rank_row_counts[r].checked_mul(row_bytes).ok_or_else(|| {
                PlanError::ArithmeticOverflow {
                    context: format!("UlyssesRowShardPlan rank {r} byte count"),
                }
            })?;
            total_bytes = total_bytes.checked_add(bytes).ok_or_else(|| {
                PlanError::ArithmeticOverflow {
                    context: "UlyssesRowShardPlan total gathered bytes".into(),
                }
            })?;
            rank_byte_counts.push(bytes);
        }
        Ok((rank_byte_counts, total_bytes))
    }
}

/// Direction/kind of a runtime-owned Ulysses collective op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UlyssesCollectiveKind {
    QkvSeqToHeads,
    OutHeadsToSeq,
    FusedAttentionAllToAll,
}

/// Planner descriptor for one sequence-parallel attention node's NCCL All-to-All collective.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UlyssesCollectiveOp {
    pub node_id: NodeId,
    pub kind: UlyssesCollectiveKind,
    pub batch: usize,
    pub dtype: DType,
    pub shard_plan: UlyssesShardPlan,
    pub comm_scratch_bytes: u64,
    pub local_activation_bytes: u64,
}

/// Aggregated per-rank Ulysses SP plan across all sequence-parallel ops in an [`OpGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UlyssesGraphPlan {
    pub rank_cfg: UlyssesRankConfig,
    pub collectives: Vec<UlyssesCollectiveOp>,
    pub peak_comm_scratch_bytes: u64,
    pub reserved_comm_scratch_bytes: u64,
    pub comm_scratch_vmm_bytes: u64,
    pub total_local_attention_activation_bytes: u64,
}

impl UlyssesGraphPlan {
    #[inline] pub fn is_empty(&self) -> bool { self.collectives.is_empty() && self.comm_scratch_vmm_bytes == 0 }
}

/// Analyze `graph` for runtime-owned Ulysses SP and compute exact per-rank activation and
/// VMM-page-aligned NCCL All-to-All workspace reservations (`0` on single-rank graphs).
pub fn plan_graph_ulysses(graph: &OpGraph) -> Result<UlyssesGraphPlan, PlanError> {
    graph.ulysses_rank.validate()?;
    if graph.ulysses_rank.is_single_rank() {
        return Ok(UlyssesGraphPlan {
            rank_cfg: graph.ulysses_rank, collectives: Vec::new(), peak_comm_scratch_bytes: 0,
            reserved_comm_scratch_bytes: 0, comm_scratch_vmm_bytes: 0, total_local_attention_activation_bytes: 0,
        });
    }

    let mut collectives = Vec::new();
    let mut distinct_ws: BTreeMap<(usize, usize, usize, usize, usize, usize, usize), u64> = BTreeMap::new();
    let (mut peak_comm_scratch_bytes, mut total_local_attention_activation_bytes) = (0u64, 0u64);

    for node in &graph.nodes {
        if let OpKind::Attention(p) | OpKind::MaskedAttention { params: p, .. } = &node.op
            && node.sequence_parallel
        {
            let (Some(&q_id), Some(&k_id)) = (node.inputs.first(), node.inputs.get(1)) else {
                return Err(PlanError::InvalidGraph(format!("SP attention {} missing Q/K inputs", node.name)));
            };
            let q = graph.value_desc(q_id).ok_or_else(|| PlanError::InvalidGraph(format!("missing {q_id}")))?;
            let k = graph.value_desc(k_id).ok_or_else(|| PlanError::InvalidGraph(format!("missing {k_id}")))?;
            if q.shape.len() != 4 || k.shape.len() != 4 || q.shape[0] == 0 || q.shape[0] != k.shape[0]
                || q.shape[2] != p.heads || k.shape[2] != p.kv_heads || q.shape[3] != p.head_dim || k.shape[3] != p.head_dim
            {
                return Err(PlanError::InvalidGraph(format!("SP attention {} shapes q={:?}/k={:?} disagree with {:?}", node.name, q.shape, k.shape, p)));
            }
            let batch = q.shape[0];
            let (gq, gkv) = node
                .ulysses_meta
                .map_or((None, None), |m| (Some(m.global_seq_q), Some(m.global_seq_kv)));
            let shard_plan = UlyssesShardPlan::from_local_attention_with_global(
                graph.ulysses_rank, q.shape[1], k.shape[1], gq, gkv, p.heads, p.kv_heads, p.head_dim,
            )?;
            let comm_scratch_bytes = shard_plan.comm_scratch_bytes_for_batch(batch, q.dtype)?;
            let local_activation_bytes = shard_plan.per_rank_attention_activation_bytes(batch, q.dtype)?;
            let ws_key = (batch, shard_plan.padded_seq_len, shard_plan.padded_kv_seq_len, p.heads, p.kv_heads, p.head_dim, q.dtype.byte_size());
            distinct_ws.entry(ws_key).and_modify(|v| *v = (*v).max(comm_scratch_bytes)).or_insert(comm_scratch_bytes);
            peak_comm_scratch_bytes = peak_comm_scratch_bytes.max(comm_scratch_bytes);
            total_local_attention_activation_bytes = checked_add(total_local_attention_activation_bytes, local_activation_bytes, "total local attn act")?;
            collectives.push(UlyssesCollectiveOp {
                node_id: node.id, kind: UlyssesCollectiveKind::FusedAttentionAllToAll, batch,
                dtype: q.dtype, shard_plan, comm_scratch_bytes, local_activation_bytes,
            });
        }
    }

    if distinct_ws.len() > MAX_CACHED_ULYSSES_WORKSPACES {
        return Err(PlanError::InvalidGraph(format!(
            "graph has {} distinct Ulysses SP attention workspace shapes, exceeding MAX_CACHED_ULYSSES_WORKSPACES ({MAX_CACHED_ULYSSES_WORKSPACES}); refuse before Ready to prevent post-Ready eviction/reallocation",
            distinct_ws.len()
        )));
    }

    let reserved_comm_scratch_bytes = distinct_ws
        .into_values()
        .try_fold(0u64, |acc, b| checked_add(acc, b, "reserved ulysses comm scratch"))?;

    Ok(UlyssesGraphPlan {
        rank_cfg: graph.ulysses_rank, collectives, peak_comm_scratch_bytes, reserved_comm_scratch_bytes,
        comm_scratch_vmm_bytes: round_vmm_window(reserved_comm_scratch_bytes)?,
        total_local_attention_activation_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::check::verify_schedule;
    use crate::exec::graph::{AttentionMask, AttentionParams, GraphBuilder, PrecisionReq, TensorDesc};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{HardwareBudget, VMM_PAGE_GRANULARITY_BYTES, VmmHandleRole, compile_plan_ladder};

    #[test]
    fn shard_partitioning_single_rank_noop_and_uneven_seq_gqa_across_2_4_8_ranks() {
        let single = UlyssesShardPlan::new(UlyssesRankConfig::default(), 737, 24, 8, 128).unwrap();
        assert_eq!((single.padded_seq_len, single.local_seq_offset, single.local_seq_len, single.pad_tokens), (737, 0, 737, 0));
        assert_eq!((single.local_head_count, single.local_kv_head_count, single.kv_head_replication, single.comm_scratch_bytes(DType::Bf16).unwrap()), (24, 8, 1, 0));

        for world_size in [2usize, 4, 8] {
            for seq in [5usize, 13, 1001] {
                let padded = seq.next_multiple_of(world_size);
                let mut valid_sum = 0;
                for rank in 0..world_size {
                    let p = UlyssesShardPlan::new(UlyssesRankConfig::new(rank, world_size).unwrap(), seq, 16, 2, 128).unwrap();
                    assert_eq!((p.padded_seq_len, p.local_seq_len * world_size, p.local_seq_offset), (padded, padded, rank * p.local_seq_len));
                    assert_eq!((p.local_head_count, p.local_head_offset), (16 / world_size, rank * (16 / world_size)));
                    let expected_kv = if world_size == 2 { (1, rank, 1) } else { (1, rank / (world_size / 2), world_size / 2) };
                    assert_eq!((p.local_kv_head_count, p.local_kv_head_offset, p.kv_head_replication), expected_kv);
                    valid_sum += p.valid_local_seq_len;
                }
                assert_eq!(valid_sum, seq);
            }
        }
        assert!(UlyssesShardPlan::new(UlyssesRankConfig::new(0, 4).unwrap(), 64, 14, 14, 64).is_err());
        assert!(UlyssesShardPlan::new(UlyssesRankConfig::new(0, 4).unwrap(), 64, 12, 6, 64).is_err());
    }

    #[test]
    fn multi_segment_modality_intersection_covers_all_tokens_without_pad_leakage() {
        let segs = SequenceSegment::packed(&[("text", 77), ("cond_video", 192), ("audio", 123), ("target_video", 345)]);
        for world_size in [2usize, 4, 8] {
            let per_rank = UlyssesShardPlan::all_rank_segments(world_size, 737, 24, 24, 128, &segs).unwrap();
            let (mut covered, mut counts) = (vec![false; 737], BTreeMap::<String, usize>::new());
            for (plan, slices) in &per_rank {
                let mut local_sum = 0;
                for sl in slices {
                    assert!(sl.len > 0 && sl.local_offset + sl.len <= plan.valid_local_seq_len);
                    assert_eq!(sl.global_offset, plan.local_seq_offset + sl.local_offset);
                    let seg = segs.iter().find(|s| s.name == sl.name).unwrap();
                    assert!(sl.global_offset >= seg.start && sl.global_range().end <= seg.end());
                    for tok in sl.global_range() { assert!(!covered[tok]); covered[tok] = true; }
                    *counts.entry(sl.name.clone()).or_insert(0) += sl.len;
                    local_sum += sl.len;
                }
                assert_eq!(local_sum, plan.valid_local_seq_len);
            }
            assert!(covered.into_iter().all(|c| c));
            for s in &segs { assert_eq!(counts.get(&s.name).copied().unwrap_or(0), s.len); }
        }
    }

    #[test]
    fn planner_accounts_for_per_rank_activations_and_comm_scratch_preventing_vmm_oom() {
        let (seq, heads, hd) = (1001usize, 24usize, 128usize);
        let single_act = UlyssesShardPlan::new(UlyssesRankConfig::single(), seq, heads, heads, hd).unwrap()
            .per_rank_attention_activation_bytes(1, DType::Bf16).unwrap();
        for world_size in [2usize, 4, 8] {
            let p = UlyssesShardPlan::new(UlyssesRankConfig::new(0, world_size).unwrap(), seq, heads, heads, hd).unwrap();
            let padded = seq.next_multiple_of(world_size) as u64;
            let (lseq, lh) = (padded / world_size as u64, (heads / world_size) as u64);
            let exp_comm = 4 * padded * lh * hd as u64 * 2 + 4 * lseq * (world_size - 1) as u64 * lh * hd as u64 * 2;
            assert_eq!(p.comm_scratch_bytes(DType::Bf16).unwrap(), exp_comm);
            let rank_act = p.per_rank_attention_activation_bytes(1, DType::Bf16).unwrap();
            assert_eq!(rank_act, 4 * lseq * heads as u64 * hd as u64 * 2);
            assert!(rank_act < single_act);
        }

        let build = |cfg: UlyssesRankConfig, local_seq: usize| {
            let mut gb = GraphBuilder::new();
            gb.set_ulysses_rank(cfg);
            let d = TensorDesc::contiguous(vec![1, local_seq, heads, hd], DType::Bf16);
            let (q, k, v) = (gb.input("q", d.clone()), gb.input("k", d.clone()), gb.input("v", d));
            let o = gb.attention_sequence_parallel(
                "sp_attn", q, k, v,
                AttentionParams { heads, kv_heads: heads, head_dim: hd, mask: AttentionMask::Dense, scale: None },
                PrecisionReq::exact_dense(), &[], &[],
            );
            gb.mark_output(o);
            gb.finish().unwrap()
        };
        let (g1, g4) = (build(UlyssesRankConfig::single(), 1024), build(UlyssesRankConfig::new(0, 4).unwrap(), 256));
        assert_ne!(g1.fingerprint, g4.fingerprint);
        let open = HardwareBudget { usable_vram_bytes: 512 << 20, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };

        let p1 = compile_plan_ladder(&g1, ExecTarget::CpuRef, &open).unwrap().primary().unwrap().clone();
        assert!(p1.ulysses_plan.is_none() && !p1.vmm_reservations.iter().any(|r| r.role == VmmHandleRole::UlyssesCommScratch));
        verify_schedule(&g1, &p1).unwrap();

        let p4 = compile_plan_ladder(&g4, ExecTarget::CpuRef, &open).unwrap().primary().unwrap().clone();
        let up4 = p4.ulysses_plan.as_ref().expect("4-rank SP plan");
        assert!(up4.comm_scratch_vmm_bytes >= VMM_PAGE_GRANULARITY_BYTES);
        assert!(p4.vmm_reservations.iter().any(|r| r.role == VmmHandleRole::UlyssesCommScratch && r.aligned_bytes == up4.comm_scratch_vmm_bytes));
        assert_eq!(p4.peak_total_vram_bytes, p4.arena.vmm_window_bytes + up4.comm_scratch_vmm_bytes);
        verify_schedule(&g4, &p4).unwrap();

        let tight_cap = p4.peak_total_vram_bytes - (300 * 1024);
        let tight = HardwareBudget { usable_vram_bytes: tight_cap, vram_cap_bytes: Some(tight_cap), ..open };
        let err = compile_plan_ladder(&g4, ExecTarget::CpuRef, &tight).unwrap_err();
        assert!(matches!(err, PlanError::InfeasibleFloor { min_floor_bytes, cap_bytes, .. } if min_floor_bytes == p4.peak_total_vram_bytes && cap_bytes == tight_cap));
    }

    #[test]
    fn planner_refuses_nine_distinct_ulysses_shapes_and_preserves_uneven_global_seq() {
        let rank_cfg = UlyssesRankConfig::new(0, 2).unwrap();
        // 9 distinct attention shapes must fail at planning time before Ready (> MAX_CACHED_ULYSSES_WORKSPACES = 8).
        let mut gb = GraphBuilder::new();
        gb.set_ulysses_rank(rank_cfg);
        let mut last = None;
        for i in 0..=MAX_CACHED_ULYSSES_WORKSPACES {
            let local_seq = 16 + i * 2;
            let d = TensorDesc::contiguous(vec![1, local_seq, 4, 64], DType::Bf16);
            let q = gb.input(format!("q{i}"), d.clone());
            let k = gb.input(format!("k{i}"), d.clone());
            let v = gb.input(format!("v{i}"), d);
            last = Some(gb.attention_sequence_parallel(
                format!("sp_{i}"), q, k, v,
                AttentionParams { heads: 4, kv_heads: 4, head_dim: 64, mask: AttentionMask::Dense, scale: None },
                PrecisionReq::exact_dense(), &[], &[],
            ));
        }
        gb.mark_output(last.unwrap());
        let g9 = gb.finish().unwrap();
        let err = plan_graph_ulysses(&g9).expect_err("9 distinct SP shapes must be refused");
        assert!(matches!(err, PlanError::InvalidGraph(ref msg) if msg.contains("MAX_CACHED_ULYSSES_WORKSPACES")), "{err}");

        // Uneven shard (3 valid tokens + 1 pad on 2 ranks -> local_seq = 2, global_seq = 3).
        let mut gb_u = GraphBuilder::new();
        gb_u.set_ulysses_rank(UlyssesRankConfig::new(1, 2).unwrap());
        let d = TensorDesc::contiguous(vec![1, 2, 4, 64], DType::Bf16);
        let (q, k, v) = (gb_u.input("q", d.clone()), gb_u.input("k", d.clone()), gb_u.input("v", d));
        let o = gb_u.attention_sequence_parallel_with_global_seq(
            "uneven_sp", q, k, v,
            AttentionParams { heads: 4, kv_heads: 4, head_dim: 64, mask: AttentionMask::Dense, scale: None },
            3, 3, PrecisionReq::exact_dense(), &[], &[],
        );
        gb_u.mark_output(o);
        let gu = gb_u.finish().unwrap();
        let up = plan_graph_ulysses(&gu).unwrap();
        let sp = &up.collectives[0].shard_plan;
        assert_eq!((sp.seq_len, sp.padded_seq_len, sp.valid_local_seq_len, sp.pad_tokens), (3, 4, 1, 1));
    }

    #[test]
    fn minimax_h3_56_heads_across_1_2_4_7_8_ranks_with_ragged_seq_and_segments() {
        let heads = 56usize;
        let hd = 128usize;
        // Realistic MiniMax-H3 packed sequences (not divisible by 7 or 8):
        // 5s 720p (~37759), short test (737), 15s 720p (~109190).
        let cases = [
            (737usize, [("text", 77usize), ("cond_video", 192), ("audio", 123), ("target_video", 345)]),
            (37759usize, [("text", 128), ("cond_video", 0), ("audio", 125), ("target_video", 37506)]),
            (109190usize, [("text", 128), ("cond_video", 0), ("audio", 375), ("target_video", 108687)]),
        ];
        for (seq, seg_specs) in cases {
            let segs = SequenceSegment::packed(&seg_specs);
            for ws in [1usize, 2, 4, 7, 8] {
                let per_rank = UlyssesShardPlan::all_rank_segments(ws, seq, heads, heads, hd, &segs).unwrap();
                let mut valid_total = 0usize;
                let mut seg_totals = BTreeMap::<String, usize>::new();
                for (rank, (plan, slices)) in per_rank.iter().enumerate() {
                    assert_eq!(plan.local_head_count, heads / ws);
                    assert_eq!(plan.local_head_offset, rank * (heads / ws));
                    assert_eq!(plan.local_kv_head_count, heads / ws);
                    assert_eq!(plan.kv_head_replication, 1);
                    assert_eq!(plan.padded_seq_len, seq.next_multiple_of(ws));
                    assert_eq!(plan.local_seq_len * ws, plan.padded_seq_len);
                    assert_eq!(plan.valid_local_seq_len + plan.pad_tokens, plan.local_seq_len);
                    valid_total += plan.valid_local_seq_len;
                    let local_seg_sum: usize = slices.iter().map(|s| s.len).sum();
                    assert_eq!(local_seg_sum, plan.valid_local_seq_len);
                    for s in slices {
                        *seg_totals.entry(s.name.clone()).or_insert(0) += s.len;
                    }
                    // Verify planner + verifier accept ragged global_seq on every rank (esp. last rank with pad_tokens > 0).
                    if seq == 737 {
                        let mut gb = GraphBuilder::new();
                        gb.set_ulysses_rank(plan.rank_cfg);
                        let d = TensorDesc::contiguous(vec![1, plan.local_seq_len, heads, hd], DType::Bf16);
                        let (q, k, v) = (gb.input("q", d.clone()), gb.input("k", d.clone()), gb.input("v", d));
                        let o = gb.attention_sequence_parallel_with_global_seq(
                            "h3_sp",
                            q,
                            k,
                            v,
                            AttentionParams { heads, kv_heads: heads, head_dim: hd, mask: AttentionMask::Dense, scale: None },
                            seq,
                            seq,
                            PrecisionReq::exact_dense(),
                            &[],
                            &[],
                        );
                        gb.mark_output(o);
                        let g = gb.finish().unwrap();
                        let open = HardwareBudget {
                            usable_vram_bytes: 2 << 30,
                            vram_cap_bytes: None,
                            pcie_h2d_gbps: 25.0,
                            steps: 1,
                            block_compute_ms_hint: 1.0,
                        };
                        let compiled = compile_plan_ladder(&g, ExecTarget::CpuRef, &open)
                            .unwrap()
                            .primary()
                            .unwrap()
                            .clone();
                        verify_schedule(&g, &compiled).unwrap();
                        if ws == 1 {
                            assert!(compiled.ulysses_plan.is_none());
                        } else {
                            let up = compiled.ulysses_plan.as_ref().expect("distributed plan");
                            assert_eq!(up.collectives[0].shard_plan.seq_len, seq);
                            assert_eq!(up.collectives[0].shard_plan.local_head_count, heads / ws);
                        }
                    }
                }
                assert_eq!(valid_total, seq);
                for s in &segs {
                    assert_eq!(seg_totals.get(&s.name).copied().unwrap_or(0), s.len);
                }
            }
        }
        // Degree 3 does not divide 56 heads and must be rejected.
        assert!(UlyssesShardPlan::new(UlyssesRankConfig::new(0, 3).unwrap(), 737, heads, heads, hd).is_err());
    }

    #[test]
    fn ulysses_row_shard_plan_counterexample_noncontiguous_empty_ranks_and_validation() {
        // Auditor counterexample (`tracker#386` / `cr-659`):
        // global_seq = 137 splits at s_r = ceil(137 / 2) = 69 on world_size = 2.
        // Target packed indices 19..112 (93 rows) MUST split into 50 and 43 rows (NOT 47 and 46).
        let global_seq = 137usize;
        let target_indices: Vec<usize> = (19..112).collect();
        let cols = 4usize;
        let p0 = UlyssesRowShardPlan::build(
            global_seq,
            UlyssesRankConfig::new(0, 2).unwrap(),
            &target_indices,
        );
        let p1 = UlyssesRowShardPlan::build(
            global_seq,
            UlyssesRankConfig::new(1, 2).unwrap(),
            &target_indices,
        );
        assert_eq!(p0.s_r, 69);
        assert_eq!(p0.local_range, (0, 69));
        assert_eq!(p0.pad_len, 0);
        assert_eq!(p0.local_row_count, 50);
        assert_eq!(p0.local_runs, vec![(0, 50)]);
        assert_eq!(p0.rank_row_counts, vec![50, 43]);
        assert_eq!(p1.local_range, (69, 137));
        assert_eq!(p1.pad_len, 1);
        assert_eq!(p1.local_row_count, 43);
        assert_eq!(p1.local_runs, vec![(50, 43)]);
        assert_eq!(p1.rank_row_counts, vec![50, 43]);

        // Round-trip reconstruction across world sizes 1, 2, 4, 7, 8 including -0.0 bit preservation.
        let mut orig: Vec<f32> = (0..target_indices.len() * cols)
            .map(|i| (i as f32) * 0.25 - 3.0)
            .collect();
        orig[0] = -0.0_f32;
        for ws in [1usize, 2, 4, 7, 8] {
            let mut gathered = Vec::new();
            let mut all_runs = Vec::new();
            for rank in 0..ws {
                let rc = UlyssesRankConfig::new(rank, ws).unwrap();
                let plan = UlyssesRowShardPlan::build(global_seq, rc, &target_indices);
                let (rank_bytes, total_bytes) =
                    plan.checked_rank_byte_counts(target_indices.len(), cols).unwrap();
                assert_eq!(total_bytes, target_indices.len() * cols * 4);
                let local = if plan.local_row_count > 0 {
                    plan.gather_local_rows_f32(&orig, cols)
                } else {
                    // Empty rank still builds a 1-row zero device placeholder but transmits 0 bytes.
                    assert_eq!(plan.gather_local_rows_f32(&orig, cols), vec![0.0_f32; cols]);
                    assert_eq!(rank_bytes[rank], 0);
                    Vec::new()
                };
                assert_eq!(local.len() * 4, rank_bytes[rank]);
                gathered.extend(local.iter().flat_map(|f| f.to_le_bytes()));
                if rank == 0 {
                    all_runs = plan.all_rank_runs.clone();
                }
            }
            let reconstructed =
                scatter_rank_shards_f32(&gathered, &all_runs, target_indices.len(), cols).unwrap();
            assert_eq!(
                reconstructed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "ws={ws} ragged scatter bit mismatch"
            );
        }

        // Separate video & audio mappings with noncontiguous indices and empty ranks across 1, 2, 4, 7, 8.
        let packed_seq = 137usize;
        let audio_indices = vec![20usize, 21, 22, 23, 24, 25]; // strictly inside early ranks -> trailing ranks empty on ws >= 4
        let video_indices = vec![2usize, 3, 18, 68, 69, 70, 12, 13, 130, 136]; // noncontiguous & unsorted across ranks
        let a_cols = 3usize;
        let v_cols = 5usize;
        let orig_a: Vec<f32> = (0..audio_indices.len() * a_cols).map(|i| -(i as f32) - 0.5).collect();
        let orig_v: Vec<f32> = (0..video_indices.len() * v_cols).map(|i| (i as f32) * 1.5 + 0.125).collect();

        for ws in [1usize, 2, 4, 7, 8] {
            for (indices, orig_buf, c) in [
                (&audio_indices, &orig_a, a_cols),
                (&video_indices, &orig_v, v_cols),
            ] {
                let mut gathered = Vec::new();
                let mut all_runs = Vec::new();
                let mut saw_empty = false;
                for rank in 0..ws {
                    let plan = UlyssesRowShardPlan::build(
                        packed_seq,
                        UlyssesRankConfig::new(rank, ws).unwrap(),
                        indices,
                    );
                    let (rank_bytes, _) = plan.checked_rank_byte_counts(indices.len(), c).unwrap();
                    if plan.local_row_count == 0 {
                        saw_empty = true;
                        assert_eq!(plan.gather_local_rows_f32(orig_buf, c), vec![0.0_f32; c]);
                        assert_eq!(rank_bytes[rank], 0);
                    } else {
                        let local = plan.gather_local_rows_f32(orig_buf, c);
                        assert_eq!(local.len() * 4, rank_bytes[rank]);
                        gathered.extend(local.iter().flat_map(|f| f.to_le_bytes()));
                    }
                    if rank == 0 {
                        all_runs = plan.all_rank_runs.clone();
                    }
                }
                if ws >= 4 && std::ptr::eq(indices, &audio_indices) {
                    assert!(saw_empty, "ws={ws} audio shard must exercise empty ranks");
                }
                let out = scatter_rank_shards_f32(&gathered, &all_runs, indices.len(), c).unwrap();
                assert_eq!(out, *orig_buf, "ws={ws} noncontiguous roundtrip mismatch");
            }
        }

        // Validation guards before scatter: truncated/extra/unaligned bytes, OOB runs, and overflows.
        let valid_bytes = vec![0u8; target_indices.len() * cols * 4];
        assert!(scatter_rank_shards_f32(&valid_bytes[..valid_bytes.len() - 4], &p0.all_rank_runs, target_indices.len(), cols).is_err());
        assert!(scatter_rank_shards_f32(&valid_bytes[..valid_bytes.len() - 1], &p0.all_rank_runs, target_indices.len(), cols).is_err());
        let mut extra_bytes = valid_bytes.clone();
        extra_bytes.extend_from_slice(&[0u8; 4]);
        assert!(scatter_rank_shards_f32(&extra_bytes, &p0.all_rank_runs, target_indices.len(), cols).is_err());
        assert!(scatter_rank_shards_f32(&valid_bytes, &p0.all_rank_runs, target_indices.len() - 1, cols).is_err());
        assert!(p0.checked_rank_byte_counts(target_indices.len() - 1, cols).is_err());
        assert!(p0.checked_rank_byte_counts(target_indices.len(), usize::MAX).is_err());
        let mut bad_plan = p0.clone();
        bad_plan.rank_row_counts[0] += 1;
        assert!(bad_plan.checked_rank_byte_counts(target_indices.len(), cols).is_err());
    }
}
