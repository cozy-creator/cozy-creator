//! Arbitrary-World-Size Multi-GPU Ulysses Sequence Parallelism (`1×, 2×, 4×, 7×, 8×, ...`).
//!
//! Unlike naive power-of-2 / divisible-head Ulysses implementations that reject `world_size = 7`
//! (or pad heads with wasted compute and NVLink traffic), [`UlyssesPlan`] partitions **both**
//! sequence tokens and attention heads with exact balanced remainders:
//! - Sequence sharding (outside attention): `seq_counts[r] = S / P + (r < S % P)`, `sum == S`.
//! - Uneven head sharding (inside Flash SDPA): `head_counts[r] = H / P + (r < H % P)`, `sum == H`.
//!   - Example (`H = 24, P = 7`, FLUX.2 klein-4b / MiniMax-H3): `[4, 4, 4, 3, 3, 3, 3]`.
//!   - Example (`H = 32, P = 7`, LTX-2.5 / Qwen-Image-2): `[5, 5, 5, 5, 4, 4, 4]`.
//!   - Handles `world_size > num_heads` (0-head ranks participate in All-to-All and skip SDPA) and
//!     `world_size > seq_len` (0-token ranks) cleanly with zero padding waste.
//!
//! On GPU (`--features cuda`), the `[S_src, H, D] -> [S, H_dst, D]` forward All-to-All packs
//! head slices via async `cuMemcpy2DAsync_v2` and lands received slabs **directly** into the
//! contiguous `[S, H_dst, D]` layout expected by `strassen_flash_sdpa_bf16` (zero receive unpack!).
//! Conversely, the inverse `[S, H_src, D] -> [S_dst, H, D]` All-to-All sends **directly** out of
//! `o_heads` (zero send pack!) and unpacks into `[S_dst, H, D]` via `cuMemcpy2DAsync_v2`.
//!
//! Zero `unsafe` code lives in this module; all CUDA and NCCL FFI is isolated in `cuda_ffi` and
//! `nccl_ffi`.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Exact, zero-padding sequence + uneven-head sharding plan for arbitrary world sizes `P >= 1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UlyssesPlan {
    world_size: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    seq_counts: Vec<usize>,
    seq_offsets: Vec<usize>,
    head_counts: Vec<usize>,
    head_offsets: Vec<usize>,
}

impl UlyssesPlan {
    /// Build an exact Ulysses sharding plan for any `world_size >= 1`, `seq_len >= 1`,
    /// `num_heads >= 1`, and `head_dim >= 1`.
    ///
    /// Neither `seq_len` nor `num_heads` needs to be divisible by `world_size`.
    pub fn new(
        world_size: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if world_size == 0 {
            return Err(Error::Config(
                "UlyssesPlan requires world_size >= 1".to_owned(),
            ));
        }
        if seq_len == 0 {
            return Err(Error::Config(
                "UlyssesPlan requires seq_len >= 1".to_owned(),
            ));
        }
        if num_heads == 0 {
            return Err(Error::Config(
                "UlyssesPlan requires num_heads >= 1".to_owned(),
            ));
        }
        if head_dim == 0 {
            return Err(Error::Config(
                "UlyssesPlan requires head_dim >= 1".to_owned(),
            ));
        }

        let (seq_counts, seq_offsets) = partition_balanced(seq_len, world_size);
        let (head_counts, head_offsets) = partition_balanced(num_heads, world_size);

        Ok(Self {
            world_size,
            seq_len,
            num_heads,
            head_dim,
            seq_counts,
            seq_offsets,
            head_counts,
            head_offsets,
        })
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Number of sequence tokens owned by every rank (`sum == seq_len`).
    #[inline]
    pub fn seq_counts(&self) -> &[usize] {
        &self.seq_counts
    }

    /// Starting global token offset for every rank.
    #[inline]
    pub fn seq_offsets(&self) -> &[usize] {
        &self.seq_offsets
    }

    /// Number of attention heads owned by every rank (`sum == num_heads`).
    #[inline]
    pub fn head_counts(&self) -> &[usize] {
        &self.head_counts
    }

    /// Starting global attention head offset for every rank.
    #[inline]
    pub fn head_offsets(&self) -> &[usize] {
        &self.head_offsets
    }

    /// Number of sequence tokens owned by `rank`.
    #[inline]
    pub fn seq_count(&self, rank: usize) -> usize {
        self.seq_counts[rank]
    }

    /// Starting global token index owned by `rank`.
    #[inline]
    pub fn seq_offset(&self, rank: usize) -> usize {
        self.seq_offsets[rank]
    }

    /// Number of attention heads owned by `rank` (may be `0` if `world_size > num_heads`).
    #[inline]
    pub fn head_count(&self, rank: usize) -> usize {
        self.head_counts[rank]
    }

    /// Starting global head index owned by `rank`.
    #[inline]
    pub fn head_offset(&self, rank: usize) -> usize {
        self.head_offsets[rank]
    }

    /// Whether `rank` owns at least one attention head.
    #[inline]
    pub fn has_local_heads(&self, rank: usize) -> bool {
        self.head_counts[rank] > 0
    }

    /// Element count of `rank`'s sequence-sharded tensor `[S_r, H, D]`.
    #[inline]
    pub fn seq_shard_elems(&self, rank: usize) -> usize {
        self.seq_counts[rank] * self.num_heads * self.head_dim
    }

    /// Element count of `rank`'s head-sharded tensor `[S, H_r, D]`.
    #[inline]
    pub fn head_shard_elems(&self, rank: usize) -> usize {
        self.seq_len * self.head_counts[rank] * self.head_dim
    }

    /// Element count transferred from `src` to `dst` during a single forward (`seq_to_heads`)
    /// All-to-All (`seq_counts[src] * head_counts[dst] * head_dim`).
    ///
    /// During the inverse (`heads_to_seq`) All-to-All, `src` sends `transfer_elems(dst, src)`
    /// elements to `dst`.
    #[inline]
    pub fn transfer_elems(&self, src: usize, dst: usize) -> usize {
        self.seq_counts[src] * self.head_counts[dst] * self.head_dim
    }

    /// Byte offsets inside `rank`'s contiguous forward send buffer (`[S_r, H, D]` repacked by
    /// destination rank `dst in 0..P`).
    pub fn send_slab_offsets_seq_to_heads(&self, rank: usize, elem_bytes: usize) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(self.world_size);
        let mut cursor = 0usize;
        for dst in 0..self.world_size {
            offsets.push(cursor);
            cursor += self.transfer_elems(rank, dst) * elem_bytes;
        }
        offsets
    }

    /// Byte offsets inside `rank`'s contiguous inverse receive buffer (`[S_r, H, D]` packed by
    /// source rank `src in 0..P`).
    pub fn recv_slab_offsets_heads_to_seq(&self, rank: usize, elem_bytes: usize) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(self.world_size);
        let mut cursor = 0usize;
        for src in 0..self.world_size {
            offsets.push(cursor);
            cursor += self.transfer_elems(rank, src) * elem_bytes;
        }
        offsets
    }

    /// Off-GPU P2P bytes transmitted by `rank` across one full Ulysses attention block
    /// (Q, K, V forward `seq_to_heads` + O inverse `heads_to_seq`), excluding local self-copies.
    pub fn rank_attention_p2p_tx_bytes(&self, rank: usize, elem_bytes: usize) -> usize {
        let mut fwd_tx = 0usize;
        let mut inv_tx = 0usize;
        for peer in 0..self.world_size {
            if peer == rank {
                continue;
            }
            fwd_tx += self.transfer_elems(rank, peer) * elem_bytes;
            inv_tx += self.transfer_elems(peer, rank) * elem_bytes;
        }
        3 * fwd_tx + inv_tx
    }

    /// Off-GPU P2P bytes received by `rank` across one full Ulysses attention block
    /// (Q, K, V forward `seq_to_heads` + O inverse `heads_to_seq`), excluding local self-copies.
    pub fn rank_attention_p2p_rx_bytes(&self, rank: usize, elem_bytes: usize) -> usize {
        let mut fwd_rx = 0usize;
        let mut inv_rx = 0usize;
        for peer in 0..self.world_size {
            if peer == rank {
                continue;
            }
            fwd_rx += self.transfer_elems(peer, rank) * elem_bytes;
            inv_rx += self.transfer_elems(rank, peer) * elem_bytes;
        }
        3 * fwd_rx + inv_rx
    }

    /// Total cluster-wide off-GPU P2P bytes transferred across one full Ulysses attention block
    /// (sum of TX across all ranks == sum of RX across all ranks).
    pub fn total_attention_p2p_bytes(&self, elem_bytes: usize) -> usize {
        (0..self.world_size)
            .map(|r| self.rank_attention_p2p_tx_bytes(r, elem_bytes))
            .sum()
    }
}

/// Exact unequal-length (`seq_q != seq_kv`, or equal-length self-attention as a special case)
/// multi-GPU Ulysses sharding plan for arbitrary world sizes `P >= 1` (e.g. LTX-2.5 bidirectional
/// Audio↔Video cross-attention `a2v_attn` / `v2a_attn`).
///
/// Both `q_plan` and `kv_plan` share the exact same `(world_size, num_heads, head_dim)` head
/// partition (`q_plan.head_counts() == kv_plan.head_counts()`), while sharding query tokens
/// (`seq_q`) and key/value tokens (`seq_kv`) independently with exact balanced remainders.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UlyssesCrossPlan {
    q_plan: UlyssesPlan,
    kv_plan: UlyssesPlan,
}

impl UlyssesCrossPlan {
    /// Build an exact unequal-length Ulysses cross-attention sharding plan for any
    /// `world_size >= 1`, `seq_q >= 1`, `seq_kv >= 1`, `num_heads >= 1`, and `head_dim >= 1`.
    pub fn new(
        world_size: usize,
        seq_q: usize,
        seq_kv: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let q_plan = UlyssesPlan::new(world_size, seq_q, num_heads, head_dim)?;
        let kv_plan = UlyssesPlan::new(world_size, seq_kv, num_heads, head_dim)?;
        Ok(Self { q_plan, kv_plan })
    }

    /// Wrap an equal-length self-attention [`UlyssesPlan`] (`seq_q == seq_kv`).
    pub fn equal(plan: UlyssesPlan) -> Self {
        let kv_plan = plan.clone();
        Self {
            q_plan: plan,
            kv_plan,
        }
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.q_plan.world_size()
    }

    #[inline]
    pub fn seq_q(&self) -> usize {
        self.q_plan.seq_len()
    }

    #[inline]
    pub fn seq_kv(&self) -> usize {
        self.kv_plan.seq_len()
    }

    #[inline]
    pub fn num_heads(&self) -> usize {
        self.q_plan.num_heads()
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.q_plan.head_dim()
    }

    #[inline]
    pub fn is_equal_length(&self) -> bool {
        self.q_plan.seq_len() == self.kv_plan.seq_len()
    }

    #[inline]
    pub fn q_plan(&self) -> &UlyssesPlan {
        &self.q_plan
    }

    #[inline]
    pub fn kv_plan(&self) -> &UlyssesPlan {
        &self.kv_plan
    }

    #[inline]
    pub fn q_seq_count(&self, rank: usize) -> usize {
        self.q_plan.seq_count(rank)
    }

    #[inline]
    pub fn q_seq_offset(&self, rank: usize) -> usize {
        self.q_plan.seq_offset(rank)
    }

    #[inline]
    pub fn kv_seq_count(&self, rank: usize) -> usize {
        self.kv_plan.seq_count(rank)
    }

    #[inline]
    pub fn kv_seq_offset(&self, rank: usize) -> usize {
        self.kv_plan.seq_offset(rank)
    }

    #[inline]
    pub fn head_count(&self, rank: usize) -> usize {
        self.q_plan.head_count(rank)
    }

    #[inline]
    pub fn head_offset(&self, rank: usize) -> usize {
        self.q_plan.head_offset(rank)
    }

    #[inline]
    pub fn head_counts(&self) -> &[usize] {
        self.q_plan.head_counts()
    }

    #[inline]
    pub fn head_offsets(&self) -> &[usize] {
        self.q_plan.head_offsets()
    }
}

/// Minimum number of pipelined head-group stages required to enable multi-stage Ulysses overlap
/// (1-head warmup + at least 2 middle stages + 1-head tail; mirrors `cozy-runtime` `_ROUNDS = 4`).
pub const ULYSSES_PIPELINE_MIN_GROUPS: usize = 4;

/// Minimum Q/K/V bytes exchanged per peer in a middle head-group stage before auto-enabling
/// pipelining (8 MiB — activates on 2×4090 / 4×H100 video diffusion while leaving small
/// latency-bound shapes on the single-launch path).
pub const ULYSSES_PIPELINE_MIN_ROUND_BYTES: usize = 8 << 20;

/// One synchronized pipeline stage across all ranks, assigning each rank `r` a contiguous subset
/// of its owned heads (`local_head_offsets[r]..+head_counts[r]`, corresponding to global heads
/// `global_head_offsets[r]..+head_counts[r]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UlyssesHeadStage {
    head_counts: Vec<usize>,
    local_head_offsets: Vec<usize>,
    global_head_offsets: Vec<usize>,
}

impl UlyssesHeadStage {
    #[inline]
    pub fn head_count(&self, rank: usize) -> usize {
        self.head_counts[rank]
    }

    #[inline]
    pub fn local_head_offset(&self, rank: usize) -> usize {
        self.local_head_offsets[rank]
    }

    #[inline]
    pub fn global_head_offset(&self, rank: usize) -> usize {
        self.global_head_offsets[rank]
    }

    #[inline]
    pub fn head_counts(&self) -> &[usize] {
        &self.head_counts
    }
}

/// Synchronized head-group pipeline schedule for overlapping Ulysses QKV/O All-to-All transport
/// with local SDPA compute on a separate CUDA stream (zero padding, exact uneven-head support).
///
/// When pipelined (`num_stages() >= 4`), stage `0` carries 1 head per rank (warmup) and the final
/// stage carries 1 head per rank (tail), matching `cozy-runtime/internal/parallel/ulysses.py` so
/// attention starts immediately after a 1-head crossing and the final exposed return is 1 head.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UlyssesPipelinePlan {
    stages: Vec<UlyssesHeadStage>,
}

impl UlyssesPipelinePlan {
    /// Unpipelined single-stage schedule covering all local heads per rank in one All-to-All.
    pub fn single_stage(plan: &UlyssesCrossPlan) -> Self {
        let p = plan.world_size();
        Self {
            stages: vec![UlyssesHeadStage {
                head_counts: plan.head_counts().to_vec(),
                local_head_offsets: vec![0; p],
                global_head_offsets: plan.head_offsets().to_vec(),
            }],
        }
    }

    /// Construct a pipelined head-group schedule with 1-head warmup, balanced middle groups of at
    /// most `max_mid_heads_per_rank` heads per rank (using the minimum rank's head count to ensure
    /// `>= 4` stages), and 1-head tail. Falls back to [`Self::single_stage`] when `world_size <= 1`
    /// or any rank owns fewer than [`ULYSSES_PIPELINE_MIN_GROUPS`] heads.
    pub fn with_max_group_heads(
        plan: &UlyssesCrossPlan,
        max_mid_heads_per_rank: usize,
    ) -> Result<Self> {
        if max_mid_heads_per_rank == 0 {
            return Err(Error::Config(
                "UlyssesPipelinePlan requires max_mid_heads_per_rank >= 1".to_owned(),
            ));
        }
        let p = plan.world_size();
        let min_h = plan.head_counts().iter().copied().min().unwrap_or(0);
        if p <= 1 || min_h < ULYSSES_PIPELINE_MIN_GROUPS {
            return Ok(Self::single_stage(plan));
        }
        let rem_min = min_h - 2;
        let mid_stages = rem_min.div_ceil(max_mid_heads_per_rank).max(2).min(rem_min);
        let num_stages = mid_stages + 2;

        let mut per_rank_counts: Vec<Vec<usize>> = Vec::with_capacity(p);
        for r in 0..p {
            let h_r = plan.head_count(r);
            let mut counts = Vec::with_capacity(num_stages);
            counts.push(1);
            let (mid_c, _) = partition_balanced(h_r - 2, mid_stages);
            counts.extend_from_slice(&mid_c);
            counts.push(1);
            per_rank_counts.push(counts);
        }

        let mut cursors = vec![0usize; p];
        let mut stages = Vec::with_capacity(num_stages);
        for s in 0..num_stages {
            let mut head_counts = Vec::with_capacity(p);
            let mut local_head_offsets = Vec::with_capacity(p);
            let mut global_head_offsets = Vec::with_capacity(p);
            for r in 0..p {
                let c = per_rank_counts[r][s];
                let local_off = cursors[r];
                head_counts.push(c);
                local_head_offsets.push(local_off);
                global_head_offsets.push(plan.head_offset(r) + local_off);
                cursors[r] += c;
            }
            stages.push(UlyssesHeadStage {
                head_counts,
                local_head_offsets,
                global_head_offsets,
            });
        }
        Ok(Self { stages })
    }

    /// Automatically choose a pipelined (`>= 4` stages) or single-stage schedule for `(plan, elem_bytes)`.
    ///
    /// Pipelining activates when `world_size > 1`, every rank owns at least
    /// [`ULYSSES_PIPELINE_MIN_GROUPS`] heads, and the coarsest `>= 4`-stage middle group moves at
    /// least [`ULYSSES_PIPELINE_MIN_ROUND_BYTES`] of Q/K/V payload per peer.
    pub fn auto(plan: &UlyssesCrossPlan, elem_bytes: usize) -> Self {
        let p = plan.world_size();
        let min_h = plan.head_counts().iter().copied().min().unwrap_or(0);
        if p <= 1 || min_h < ULYSSES_PIPELINE_MIN_GROUPS || elem_bytes == 0 {
            return Self::single_stage(plan);
        }
        let max_sq = plan.q_plan().seq_counts().iter().copied().max().unwrap_or(0);
        let max_skv = plan.kv_plan().seq_counts().iter().copied().max().unwrap_or(0);
        let bytes_per_head = max_sq
            .saturating_add(max_skv.saturating_mul(2))
            .saturating_mul(plan.head_dim())
            .saturating_mul(elem_bytes);
        let coarsest_mid = (min_h - 2) / 2;
        if coarsest_mid == 0
            || coarsest_mid.saturating_mul(bytes_per_head) < ULYSSES_PIPELINE_MIN_ROUND_BYTES
        {
            return Self::single_stage(plan);
        }
        Self::with_max_group_heads(plan, coarsest_mid)
            .unwrap_or_else(|_| Self::single_stage(plan))
    }

    #[inline]
    pub fn stages(&self) -> &[UlyssesHeadStage] {
        &self.stages
    }

    #[inline]
    pub fn num_stages(&self) -> usize {
        self.stages.len()
    }

    #[inline]
    pub fn is_pipelined(&self) -> bool {
        self.stages.len() >= ULYSSES_PIPELINE_MIN_GROUPS
    }
}

/// Partition `total` across `parts` ranks with remainder distributed to the first `total % parts`
/// ranks (`counts[r] = total / parts + (r < total % parts)`).
fn partition_balanced(total: usize, parts: usize) -> (Vec<usize>, Vec<usize>) {
    let base = total / parts;
    let rem = total % parts;
    let mut counts = Vec::with_capacity(parts);
    let mut offsets = Vec::with_capacity(parts);
    let mut offset = 0usize;
    for r in 0..parts {
        let count = base + usize::from(r < rem);
        offsets.push(offset);
        counts.push(count);
        offset += count;
    }
    (counts, offsets)
}

// ============================================================================
// Pure-CPU Reference Sharding, Variable-Size All-to-All & Exact SDPA
// ============================================================================

/// Shard a contiguous full-sequence tensor `[S, H, D]` into `world_size` sequence shards
/// `[S_r, H, D]`.
pub fn shard_sequence<T: Copy>(plan: &UlyssesPlan, full: &[T]) -> Result<Vec<Vec<T>>> {
    let expected = plan.seq_len * plan.num_heads * plan.head_dim;
    if full.len() != expected {
        return Err(Error::Config(format!(
            "shard_sequence length mismatch: got {}, expected {} ([{}, {}, {}])",
            full.len(),
            expected,
            plan.seq_len,
            plan.num_heads,
            plan.head_dim
        )));
    }
    let row_elems = plan.num_heads * plan.head_dim;
    let mut shards = Vec::with_capacity(plan.world_size);
    for r in 0..plan.world_size {
        let start = plan.seq_offsets[r] * row_elems;
        let end = start + plan.seq_counts[r] * row_elems;
        shards.push(full[start..end].to_vec());
    }
    Ok(shards)
}

/// Gather `world_size` sequence shards `[S_r, H, D]` back into one contiguous `[S, H, D]` tensor.
pub fn gather_sequence<T: Copy>(plan: &UlyssesPlan, shards: &[Vec<T>]) -> Result<Vec<T>> {
    if shards.len() != plan.world_size {
        return Err(Error::Config(format!(
            "gather_sequence rank count mismatch: got {}, expected {}",
            shards.len(),
            plan.world_size
        )));
    }
    let mut out = Vec::with_capacity(plan.seq_len * plan.num_heads * plan.head_dim);
    for (r, shard) in shards.iter().enumerate() {
        let expected = plan.seq_shard_elems(r);
        if shard.len() != expected {
            return Err(Error::Config(format!(
                "gather_sequence rank {r} length mismatch: got {}, expected {expected}",
                shard.len()
            )));
        }
        out.extend_from_slice(shard);
    }
    Ok(out)
}

/// Pure-CPU variable-size Ulysses forward All-to-All:
/// transforms `world_size` sequence-sharded tensors `[S_r, H, D]` into `world_size`
/// head-sharded tensors `[S, H_r, D]` with arbitrary uneven head/sequence splits.
pub fn all_to_all_seq_to_heads<T: Copy + Default>(
    plan: &UlyssesPlan,
    seq_shards: &[Vec<T>],
) -> Result<Vec<Vec<T>>> {
    if seq_shards.len() != plan.world_size {
        return Err(Error::Config(format!(
            "all_to_all_seq_to_heads rank count mismatch: got {}, expected {}",
            seq_shards.len(),
            plan.world_size
        )));
    }
    for (r, shard) in seq_shards.iter().enumerate() {
        let expected = plan.seq_shard_elems(r);
        if shard.len() != expected {
            return Err(Error::Config(format!(
                "all_to_all_seq_to_heads rank {r} length mismatch: got {}, expected {expected}",
                shard.len()
            )));
        }
    }

    let h_total = plan.num_heads;
    let d = plan.head_dim;
    let mut head_shards = (0..plan.world_size)
        .map(|dst| vec![T::default(); plan.head_shard_elems(dst)])
        .collect::<Vec<_>>();

    for (src, src_buf) in seq_shards.iter().enumerate() {
        let s_src = plan.seq_counts[src];
        if s_src == 0 {
            continue;
        }
        let seq_base = plan.seq_offsets[src];
        for (dst, dst_buf) in head_shards.iter_mut().enumerate() {
            let h_dst = plan.head_counts[dst];
            if h_dst == 0 {
                continue;
            }
            let head_base = plan.head_offsets[dst];
            let chunk = h_dst * d;
            for local_s in 0..s_src {
                let src_off = (local_s * h_total + head_base) * d;
                let dst_off = (seq_base + local_s) * chunk;
                dst_buf[dst_off..dst_off + chunk]
                    .copy_from_slice(&src_buf[src_off..src_off + chunk]);
            }
        }
    }

    Ok(head_shards)
}

/// Pure-CPU variable-size Ulysses inverse All-to-All:
/// transforms `world_size` head-sharded tensors `[S, H_r, D]` back into `world_size`
/// sequence-sharded tensors `[S_r, H, D]`.
pub fn all_to_all_heads_to_seq<T: Copy + Default>(
    plan: &UlyssesPlan,
    head_shards: &[Vec<T>],
) -> Result<Vec<Vec<T>>> {
    if head_shards.len() != plan.world_size {
        return Err(Error::Config(format!(
            "all_to_all_heads_to_seq rank count mismatch: got {}, expected {}",
            head_shards.len(),
            plan.world_size
        )));
    }
    for (r, shard) in head_shards.iter().enumerate() {
        let expected = plan.head_shard_elems(r);
        if shard.len() != expected {
            return Err(Error::Config(format!(
                "all_to_all_heads_to_seq rank {r} length mismatch: got {}, expected {expected}",
                shard.len()
            )));
        }
    }

    let h_total = plan.num_heads;
    let d = plan.head_dim;
    let mut seq_shards = (0..plan.world_size)
        .map(|dst| vec![T::default(); plan.seq_shard_elems(dst)])
        .collect::<Vec<_>>();

    for (src, src_buf) in head_shards.iter().enumerate() {
        let h_src = plan.head_counts[src];
        if h_src == 0 {
            continue;
        }
        let head_base = plan.head_offsets[src];
        let chunk = h_src * d;
        for (dst, dst_buf) in seq_shards.iter_mut().enumerate() {
            let s_dst = plan.seq_counts[dst];
            if s_dst == 0 {
                continue;
            }
            let seq_base = plan.seq_offsets[dst];
            for local_s in 0..s_dst {
                let src_off = (seq_base + local_s) * chunk;
                let dst_off = (local_s * h_total + head_base) * d;
                dst_buf[dst_off..dst_off + chunk]
                    .copy_from_slice(&src_buf[src_off..src_off + chunk]);
            }
        }
    }

    Ok(seq_shards)
}

/// Round an `f32` to IEEE-754 BF16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Convert IEEE-754 BF16 (`u16`) back to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Exact CPU reference scaled dot-product attention over `[S, H, D]` in `f32`.
pub fn reference_sdpa_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    reference_cross_sdpa_f32(q, k, v, seq_len, seq_len, num_heads, head_dim, scale)
}

/// Exact CPU reference rectangular scaled dot-product attention over `Q[S_q, H, D]` ×
/// `K,V[S_kv, H, D]` -> `O[S_q, H, D]` in `f32`.
#[allow(clippy::too_many_arguments)]
pub fn reference_cross_sdpa_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_kv: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    let expected_q = seq_q * num_heads * head_dim;
    let expected_kv = seq_kv * num_heads * head_dim;
    if q.len() != expected_q || k.len() != expected_kv || v.len() != expected_kv {
        return Err(Error::Config(format!(
            "reference_cross_sdpa_f32 shape mismatch: q={} (expected {expected_q}), k={} / v={} (expected {expected_kv})",
            q.len(),
            k.len(),
            v.len(),
        )));
    }
    let mut out = vec![0.0_f32; expected_q];
    if num_heads == 0 || seq_q == 0 || seq_kv == 0 {
        return Ok(out);
    }
    let eff_scale = if scale > 0.0 {
        scale
    } else {
        1.0 / (head_dim as f32).sqrt()
    };
    let row_stride = num_heads * head_dim;
    let mut scores = vec![0.0_f32; seq_kv];

    for h in 0..num_heads {
        let h_off = h * head_dim;
        for sq in 0..seq_q {
            let q_row = &q[sq * row_stride + h_off..sq * row_stride + h_off + head_dim];
            let mut max_score = f32::NEG_INFINITY;
            for (sk, slot) in scores.iter_mut().enumerate() {
                let k_row = &k[sk * row_stride + h_off..sk * row_stride + h_off + head_dim];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q_row[d] * k_row[d];
                }
                let s = dot * eff_scale;
                *slot = s;
                if s > max_score {
                    max_score = s;
                }
            }
            let mut denom = 0.0_f32;
            for s in &mut scores {
                let w = (*s - max_score).exp();
                *s = w;
                denom += w;
            }
            let inv_denom = 1.0 / denom;
            let o_row = &mut out[sq * row_stride + h_off..sq * row_stride + h_off + head_dim];
            for (sk, &w) in scores.iter().enumerate() {
                let p = w * inv_denom;
                let v_row = &v[sk * row_stride + h_off..sk * row_stride + h_off + head_dim];
                for d in 0..head_dim {
                    o_row[d] += p * v_row[d];
                }
            }
        }
    }
    Ok(out)
}

/// Exact CPU reference rectangular scaled dot-product attention over `Q[S_q, H, D]` ×
/// `K,V[S_kv, H, D]` in BF16 (FP32 accumulation, BF16 output rounding).
#[allow(clippy::too_many_arguments)]
pub fn reference_cross_sdpa_bf16(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    seq_q: usize,
    seq_kv: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Vec<u16>> {
    let q_f32: Vec<f32> = q.iter().copied().map(bf16_to_f32).collect();
    let k_f32: Vec<f32> = k.iter().copied().map(bf16_to_f32).collect();
    let v_f32: Vec<f32> = v.iter().copied().map(bf16_to_f32).collect();
    let o_f32 =
        reference_cross_sdpa_f32(&q_f32, &k_f32, &v_f32, seq_q, seq_kv, num_heads, head_dim, scale)?;
    Ok(o_f32.into_iter().map(f32_to_bf16).collect())
}

/// Exact CPU reference scaled dot-product attention over `[S, H, D]` in BF16 (FP32 accumulation,
/// BF16 output rounding).
pub fn reference_sdpa_bf16(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Vec<u16>> {
    let q_f32: Vec<f32> = q.iter().copied().map(bf16_to_f32).collect();
    let k_f32: Vec<f32> = k.iter().copied().map(bf16_to_f32).collect();
    let v_f32: Vec<f32> = v.iter().copied().map(bf16_to_f32).collect();
    let o_f32 = reference_sdpa_f32(&q_f32, &k_f32, &v_f32, seq_len, num_heads, head_dim, scale)?;
    Ok(o_f32.into_iter().map(f32_to_bf16).collect())
}

/// Pure-CPU multi-rank Ulysses attention (`f32`):
/// `all_to_all_seq_to_heads(Q, K, V)` -> per-rank local SDPA over `[S, H_r, D]` ->
/// `all_to_all_heads_to_seq(O)`.
pub fn ulysses_attention_cpu_f32(
    plan: &UlyssesPlan,
    q_seq_shards: &[Vec<f32>],
    k_seq_shards: &[Vec<f32>],
    v_seq_shards: &[Vec<f32>],
    scale: f32,
) -> Result<Vec<Vec<f32>>> {
    let q_heads = all_to_all_seq_to_heads(plan, q_seq_shards)?;
    let k_heads = all_to_all_seq_to_heads(plan, k_seq_shards)?;
    let v_heads = all_to_all_seq_to_heads(plan, v_seq_shards)?;

    let mut o_heads = Vec::with_capacity(plan.world_size);
    for r in 0..plan.world_size {
        let h_r = plan.head_counts[r];
        if h_r == 0 {
            o_heads.push(Vec::new());
        } else {
            o_heads.push(reference_sdpa_f32(
                &q_heads[r],
                &k_heads[r],
                &v_heads[r],
                plan.seq_len,
                h_r,
                plan.head_dim,
                scale,
            )?);
        }
    }

    all_to_all_heads_to_seq(plan, &o_heads)
}

/// Pure-CPU multi-rank Ulysses attention (`bf16` raw `u16` bits).
pub fn ulysses_attention_cpu_bf16(
    plan: &UlyssesPlan,
    q_seq_shards: &[Vec<u16>],
    k_seq_shards: &[Vec<u16>],
    v_seq_shards: &[Vec<u16>],
    scale: f32,
) -> Result<Vec<Vec<u16>>> {
    let q_heads = all_to_all_seq_to_heads(plan, q_seq_shards)?;
    let k_heads = all_to_all_seq_to_heads(plan, k_seq_shards)?;
    let v_heads = all_to_all_seq_to_heads(plan, v_seq_shards)?;

    let mut o_heads = Vec::with_capacity(plan.world_size);
    for r in 0..plan.world_size {
        let h_r = plan.head_counts[r];
        if h_r == 0 {
            o_heads.push(Vec::new());
        } else {
            o_heads.push(reference_sdpa_bf16(
                &q_heads[r],
                &k_heads[r],
                &v_heads[r],
                plan.seq_len,
                h_r,
                plan.head_dim,
                scale,
            )?);
        }
    }

    all_to_all_heads_to_seq(plan, &o_heads)
}

/// Pure-CPU multi-rank unequal-length (`seq_q != seq_kv`) Ulysses cross-attention (`f32`):
/// `all_to_all_seq_to_heads(Q)` + `all_to_all_seq_to_heads(K, V)` -> per-rank rectangular SDPA
/// over `[S_q, H_r, D] × [S_kv, H_r, D]` -> `all_to_all_heads_to_seq(O)`.
pub fn ulysses_cross_attention_cpu_f32(
    plan: &UlyssesCrossPlan,
    q_seq_shards: &[Vec<f32>],
    k_seq_shards: &[Vec<f32>],
    v_seq_shards: &[Vec<f32>],
    scale: f32,
) -> Result<Vec<Vec<f32>>> {
    let q_heads = all_to_all_seq_to_heads(plan.q_plan(), q_seq_shards)?;
    let k_heads = all_to_all_seq_to_heads(plan.kv_plan(), k_seq_shards)?;
    let v_heads = all_to_all_seq_to_heads(plan.kv_plan(), v_seq_shards)?;

    let mut o_heads = Vec::with_capacity(plan.world_size());
    for r in 0..plan.world_size() {
        let h_r = plan.head_count(r);
        if h_r == 0 {
            o_heads.push(Vec::new());
        } else {
            o_heads.push(reference_cross_sdpa_f32(
                &q_heads[r],
                &k_heads[r],
                &v_heads[r],
                plan.seq_q(),
                plan.seq_kv(),
                h_r,
                plan.head_dim(),
                scale,
            )?);
        }
    }

    all_to_all_heads_to_seq(plan.q_plan(), &o_heads)
}

/// Pure-CPU multi-rank unequal-length (`seq_q != seq_kv`) Ulysses cross-attention (`bf16` raw `u16`).
pub fn ulysses_cross_attention_cpu_bf16(
    plan: &UlyssesCrossPlan,
    q_seq_shards: &[Vec<u16>],
    k_seq_shards: &[Vec<u16>],
    v_seq_shards: &[Vec<u16>],
    scale: f32,
) -> Result<Vec<Vec<u16>>> {
    let q_heads = all_to_all_seq_to_heads(plan.q_plan(), q_seq_shards)?;
    let k_heads = all_to_all_seq_to_heads(plan.kv_plan(), k_seq_shards)?;
    let v_heads = all_to_all_seq_to_heads(plan.kv_plan(), v_seq_shards)?;

    let mut o_heads = Vec::with_capacity(plan.world_size());
    for r in 0..plan.world_size() {
        let h_r = plan.head_count(r);
        if h_r == 0 {
            o_heads.push(Vec::new());
        } else {
            o_heads.push(reference_cross_sdpa_bf16(
                &q_heads[r],
                &k_heads[r],
                &v_heads[r],
                plan.seq_q(),
                plan.seq_kv(),
                h_r,
                plan.head_dim(),
                scale,
            )?);
        }
    }

    all_to_all_heads_to_seq(plan.q_plan(), &o_heads)
}

/// Pure-CPU reference simulation of stage-by-stage pipelined head-group Ulysses cross-attention
/// (`f32`), executing the exact per-stage head slicing, QKV All-to-All, local rectangular SDPA,
/// and disjoint-column output unpack of [`UlyssesPipelinePlan`].
pub fn ulysses_cross_attention_pipelined_cpu_f32(
    plan: &UlyssesCrossPlan,
    pipeline: &UlyssesPipelinePlan,
    q_seq_shards: &[Vec<f32>],
    k_seq_shards: &[Vec<f32>],
    v_seq_shards: &[Vec<f32>],
    scale: f32,
) -> Result<Vec<Vec<f32>>> {
    let p = plan.world_size();
    let h_total = plan.num_heads();
    let d = plan.head_dim();
    if q_seq_shards.len() != p || k_seq_shards.len() != p || v_seq_shards.len() != p {
        return Err(Error::Config(format!(
            "ulysses_cross_attention_pipelined_cpu_f32 rank count mismatch: expected {p}"
        )));
    }
    for r in 0..p {
        if q_seq_shards[r].len() != plan.q_plan().seq_shard_elems(r)
            || k_seq_shards[r].len() != plan.kv_plan().seq_shard_elems(r)
            || v_seq_shards[r].len() != plan.kv_plan().seq_shard_elems(r)
        {
            return Err(Error::Config(format!(
                "ulysses_cross_attention_pipelined_cpu_f32 rank {r} shard length mismatch"
            )));
        }
    }

    let mut out_shards: Vec<Vec<f32>> = (0..p)
        .map(|r| vec![0.0_f32; plan.q_plan().seq_shard_elems(r)])
        .collect();

    for stage in pipeline.stages() {
        // Stage forward All-to-All for Q (`seq_q`) and K/V (`seq_kv`).
        let mut q_stage: Vec<Vec<f32>> = (0..p)
            .map(|r| vec![0.0_f32; plan.seq_q() * stage.head_count(r) * d])
            .collect();
        let mut k_stage: Vec<Vec<f32>> = (0..p)
            .map(|r| vec![0.0_f32; plan.seq_kv() * stage.head_count(r) * d])
            .collect();
        let mut v_stage: Vec<Vec<f32>> = (0..p)
            .map(|r| vec![0.0_f32; plan.seq_kv() * stage.head_count(r) * d])
            .collect();

        for src in 0..p {
            let sq_src = plan.q_seq_count(src);
            let sq_base = plan.q_seq_offset(src);
            let skv_src = plan.kv_seq_count(src);
            let skv_base = plan.kv_seq_offset(src);
            for dst in 0..p {
                let h_dst = stage.head_count(dst);
                if h_dst == 0 {
                    continue;
                }
                let head_base = stage.global_head_offset(dst);
                let chunk = h_dst * d;
                for ls in 0..sq_src {
                    let src_off = (ls * h_total + head_base) * d;
                    let dst_off = (sq_base + ls) * chunk;
                    q_stage[dst][dst_off..dst_off + chunk]
                        .copy_from_slice(&q_seq_shards[src][src_off..src_off + chunk]);
                }
                for ls in 0..skv_src {
                    let src_off = (ls * h_total + head_base) * d;
                    let dst_off = (skv_base + ls) * chunk;
                    k_stage[dst][dst_off..dst_off + chunk]
                        .copy_from_slice(&k_seq_shards[src][src_off..src_off + chunk]);
                    v_stage[dst][dst_off..dst_off + chunk]
                        .copy_from_slice(&v_seq_shards[src][src_off..src_off + chunk]);
                }
            }
        }

        // Per-rank stage SDPA over `stage.head_count(r)` heads.
        let mut o_stage: Vec<Vec<f32>> = Vec::with_capacity(p);
        for r in 0..p {
            let h_g = stage.head_count(r);
            if h_g == 0 {
                o_stage.push(Vec::new());
            } else {
                o_stage.push(reference_cross_sdpa_f32(
                    &q_stage[r],
                    &k_stage[r],
                    &v_stage[r],
                    plan.seq_q(),
                    plan.seq_kv(),
                    h_g,
                    d,
                    scale,
                )?);
            }
        }

        // Stage inverse All-to-All + disjoint-column unpack into `out_shards`.
        for (src, o_buf) in o_stage.iter().enumerate() {
            let h_src = stage.head_count(src);
            if h_src == 0 {
                continue;
            }
            let head_base = stage.global_head_offset(src);
            let chunk = h_src * d;
            for (dst, out_dst) in out_shards.iter_mut().enumerate() {
                let sq_dst = plan.q_seq_count(dst);
                let sq_base = plan.q_seq_offset(dst);
                for ls in 0..sq_dst {
                    let src_off = (sq_base + ls) * chunk;
                    let dst_off = (ls * h_total + head_base) * d;
                    out_dst[dst_off..dst_off + chunk]
                        .copy_from_slice(&o_buf[src_off..src_off + chunk]);
                }
            }
        }
    }

    Ok(out_shards)
}

/// Numerical parity summary comparing multi-GPU Ulysses output against a 1-GPU reference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParityStats {
    pub elements: usize,
    pub max_abs_diff: f64,
    pub mean_abs_diff: f64,
    pub l2_rel_err: f64,
    pub cosine_similarity: f64,
    pub non_finite_count: usize,
}

impl ParityStats {
    /// Compare two `f32` buffers element-by-element.
    pub fn compare_f32(reference: &[f32], candidate: &[f32]) -> Result<Self> {
        if reference.len() != candidate.len() {
            return Err(Error::Config(format!(
                "parity length mismatch: reference={} vs candidate={}",
                reference.len(),
                candidate.len()
            )));
        }
        let mut max_abs_diff = 0.0_f64;
        let mut sum_abs_diff = 0.0_f64;
        let mut sum_sq_diff = 0.0_f64;
        let mut sum_sq_ref = 0.0_f64;
        let mut sum_sq_cand = 0.0_f64;
        let mut dot = 0.0_f64;
        let mut non_finite_count = 0usize;

        for (&r, &c) in reference.iter().zip(candidate.iter()) {
            if !r.is_finite() || !c.is_finite() {
                non_finite_count += 1;
                continue;
            }
            let rf = r as f64;
            let cf = c as f64;
            let diff = (rf - cf).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
            sum_abs_diff += diff;
            sum_sq_diff += diff * diff;
            sum_sq_ref += rf * rf;
            sum_sq_cand += cf * cf;
            dot += rf * cf;
        }

        let elements = reference.len();
        let mean_abs_diff = if elements > 0 {
            sum_abs_diff / elements as f64
        } else {
            0.0
        };
        let l2_rel_err = if sum_sq_ref > 0.0 {
            sum_sq_diff.sqrt() / sum_sq_ref.sqrt()
        } else {
            sum_sq_diff.sqrt()
        };
        let denom = sum_sq_ref.sqrt() * sum_sq_cand.sqrt();
        let cosine_similarity = if denom > 0.0 {
            (dot / denom).clamp(-1.0, 1.0)
        } else if sum_sq_diff == 0.0 {
            1.0
        } else {
            0.0
        };

        Ok(Self {
            elements,
            max_abs_diff,
            mean_abs_diff,
            l2_rel_err,
            cosine_similarity,
            non_finite_count,
        })
    }

    /// Compare two raw little-endian BF16 byte buffers.
    pub fn compare_bf16_bytes(reference: &[u8], candidate: &[u8]) -> Result<Self> {
        if reference.len() != candidate.len() || !reference.len().is_multiple_of(2) {
            return Err(Error::Config(format!(
                "BF16 parity byte length mismatch: reference={} vs candidate={}",
                reference.len(),
                candidate.len()
            )));
        }
        let ref_f32: Vec<f32> = reference
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect();
        let cand_f32: Vec<f32> = candidate
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect();
        Self::compare_f32(&ref_f32, &cand_f32)
    }
}

// ============================================================================
// Multi-GPU NCCL + CUDA Execution (`--features cuda`, zero `unsafe`!)
// ============================================================================

#[cfg(feature = "cuda")]
pub mod gpu {
    use std::path::Path;
    use std::sync::OnceLock;

    use super::{UlyssesCrossPlan, UlyssesHeadStage, UlyssesPipelinePlan, UlyssesPlan};
    use crate::cuda_ffi::{
        CuDevicePtr, CudaBlockGraphRuntime, DeviceBuf, OwnedStream, StrassenKernelOps,
        StreamHandle, SyncEvent,
    };
    use crate::kernels::SmArch;
    use crate::nccl_ffi::{NcclDataType, NcclRankComm, NcclWorld};
    use crate::ops::{SdpaBackend, select_sdpa_backend};
    use crate::{Error, Result};

    /// Preallocated per-stage disjoint byte offsets into `send_qkv_buf` and `recv_o_buf`
    /// so every pipelined head-group stage writes non-overlapping slices with zero extra VRAM.
    struct StageOffsets {
        q_send_slabs: Vec<usize>,
        k_send_slabs: Vec<usize>,
        v_send_slabs: Vec<usize>,
        o_recv_slabs: Vec<usize>,
        q_head_byte_off: usize,
        kv_head_byte_off: usize,
    }

    /// Preallocated per-GPU staging and head-sharded buffers for zero-allocation Ulysses
    /// All-to-All + Flash SDPA execution (supporting both equal-length self-attention and
    /// unequal-length `seq_q != seq_kv` cross-attention, plus `>= 4`-stage head-group pipelining
    /// over a dedicated communication stream).
    pub struct UlyssesRankWorkspace {
        cross_plan: UlyssesCrossPlan,
        pipeline: UlyssesPipelinePlan,
        rank: usize,
        elem_bytes: usize,
        arch: Option<SmArch>,
        cudnn_avail: OnceLock<bool>,
        send_q_slab_offsets: Vec<usize>,
        send_kv_slab_offsets: Vec<usize>,
        recv_o_slab_offsets: Vec<usize>,
        /// Compacted remote-only Q and K/V staging partition sizes (`peer != rank`; 0 for self).
        q_remote_bytes: usize,
        kv_remote_bytes: usize,
        stage_offsets: Vec<StageOffsets>,
        /// Contiguous packed send staging buffer for `(Q, K, V)` forward All-to-All covering ONLY
        /// remote peers (`peer != rank`, saving `1/P` VRAM — e.g. 50% on 2 GPUs; Codex §9).
        ///
        /// Declared BEFORE `comm_stream` so Rust drops all `DeviceBuf`s first while `comm_stream`
        /// is still live — allowing `varena::working::free` to stamp `comm_stream` before
        /// `OwnedStream::drop` seals/retires and destroys the handle.
        send_qkv_buf: DeviceBuf,
        /// Contiguous receive staging buffer for `O` inverse All-to-All covering ONLY remote peers
        /// (`peer != rank`; 0 bytes when `world_size == 1`).
        recv_o_buf: DeviceBuf,
        /// Head-sharded Q (`[S_q, H_rank, D]`), K/V (`[S_kv, H_rank, D]`), O (`[S_q, H_rank, D]`).
        q_heads: DeviceBuf,
        k_heads: DeviceBuf,
        v_heads: DeviceBuf,
        o_heads: DeviceBuf,
        /// Dedicated normal-priority non-blocking CUDA stream owned by this workspace when no
        /// clique-wide shared `comm_stream` is supplied.
        comm_stream: Option<OwnedStream>,
        /// Optional clique-wide shared normal-priority non-blocking CUDA stream owned by
        /// `ProcessGroup`'s `NcclCliqueState` (strictly outlives all workspaces). When set, EVERY
        /// NCCL collective across all workspaces and gather calls on this rank's `ncclComm_t`
        /// executes in FIFO order on this single stream (avoiding NCCL multi-stream deadlocks and
        /// high-priority SM starvation against `compute_stream`).
        shared_comm_stream: Option<StreamHandle>,
        inputs_ready: Option<SyncEvent>,
        all_done: Option<SyncEvent>,
        qkv_ready: Vec<SyncEvent>,
        attn_done: Vec<SyncEvent>,
        /// Synchronizes `all_done` on the host ONCE on the first execution of this workspace so
        /// subsequent first-time cuDNN plan builds on Block 0 (which may acquire a sidecar lock
        /// and synchronize the CUDA device) never deadlock against an in-flight NCCL collective
        /// waiting on a peer rank. Zero host syncs occur in steady state.
        synced_first_call: std::sync::atomic::AtomicBool,
    }

    impl UlyssesRankWorkspace {
        #[inline]
        fn active_comm_stream(&self) -> Option<StreamHandle> {
            self.shared_comm_stream
                .or_else(|| self.comm_stream.as_ref().map(|s| s.handle()))
        }

        /// Allocate all Ulysses scratch and head-sharded buffers for equal-length self-attention
        /// (`seq_q == seq_kv`) on `runtime`'s GPU.
        pub fn new(
            runtime: &CudaBlockGraphRuntime,
            plan: UlyssesPlan,
            rank: usize,
            elem_bytes: usize,
        ) -> Result<Self> {
            Self::new_cross(runtime, UlyssesCrossPlan::equal(plan), rank, elem_bytes)
        }

        /// Allocate all Ulysses scratch and head-sharded buffers for general equal or unequal-length
        /// (`seq_q != seq_kv`) cross-attention on `runtime`'s GPU, automatically enabling
        /// `>= 4`-stage head-group pipelining when the exchange is bandwidth-bound.
        pub fn new_cross(
            runtime: &CudaBlockGraphRuntime,
            cross_plan: UlyssesCrossPlan,
            rank: usize,
            elem_bytes: usize,
        ) -> Result<Self> {
            let pipeline = UlyssesPipelinePlan::auto(&cross_plan, elem_bytes);
            Self::new_cross_with_pipeline_and_stream(
                runtime, cross_plan, pipeline, rank, elem_bytes, None,
            )
        }

        /// Like [`Self::new_cross`], but binds all NCCL collectives on this workspace (both
        /// single-stage and pipelined) to a caller-owned clique-wide `shared_comm_stream` that
        /// outlives this workspace.
        pub fn new_cross_with_comm_stream(
            runtime: &CudaBlockGraphRuntime,
            cross_plan: UlyssesCrossPlan,
            rank: usize,
            elem_bytes: usize,
            shared_comm_stream: Option<StreamHandle>,
        ) -> Result<Self> {
            let pipeline = UlyssesPipelinePlan::auto(&cross_plan, elem_bytes);
            Self::new_cross_with_pipeline_and_stream(
                runtime,
                cross_plan,
                pipeline,
                rank,
                elem_bytes,
                shared_comm_stream,
            )
        }

        /// Allocate a workspace with an explicit [`UlyssesPipelinePlan`] (used for deterministic
        /// multi-stage pipelining verification and tuning).
        pub fn new_cross_with_pipeline(
            runtime: &CudaBlockGraphRuntime,
            cross_plan: UlyssesCrossPlan,
            pipeline: UlyssesPipelinePlan,
            rank: usize,
            elem_bytes: usize,
        ) -> Result<Self> {
            Self::new_cross_with_pipeline_and_stream(
                runtime, cross_plan, pipeline, rank, elem_bytes, None,
            )
        }

        fn new_cross_with_pipeline_and_stream(
            runtime: &CudaBlockGraphRuntime,
            cross_plan: UlyssesCrossPlan,
            pipeline: UlyssesPipelinePlan,
            rank: usize,
            elem_bytes: usize,
            shared_comm_stream: Option<StreamHandle>,
        ) -> Result<Self> {
            if rank >= cross_plan.world_size() {
                return Err(Error::Config(format!(
                    "UlyssesRankWorkspace rank {rank} out of bounds for world_size {}",
                    cross_plan.world_size()
                )));
            }
            if elem_bytes == 0 {
                return Err(Error::Config(
                    "UlyssesRankWorkspace requires elem_bytes >= 1".to_owned(),
                ));
            }

            let p = cross_plan.world_size();
            let d = cross_plan.head_dim();
            let remote_slab_offsets = |plan: &UlyssesPlan| -> (Vec<usize>, usize) {
                let mut offsets = Vec::with_capacity(plan.world_size());
                let mut cursor = 0usize;
                for peer in 0..plan.world_size() {
                    offsets.push(cursor);
                    if peer != rank {
                        cursor += plan.transfer_elems(rank, peer) * elem_bytes;
                    }
                }
                (offsets, cursor)
            };
            let (send_q_slab_offsets, q_remote_bytes) = remote_slab_offsets(cross_plan.q_plan());
            let (send_kv_slab_offsets, kv_remote_bytes) =
                remote_slab_offsets(cross_plan.kv_plan());
            let recv_o_slab_offsets = send_q_slab_offsets.clone();

            let q_head_bytes = cross_plan.q_plan().head_shard_elems(rank) * elem_bytes;
            let kv_head_bytes = cross_plan.kv_plan().head_shard_elems(rank) * elem_bytes;

            // Precompute disjoint per-stage slab offsets partitioning the compacted remote-only
            // staging buffers (`peer == rank` copies directly to/from `q_heads`/`o_heads` and
            // allocates 0 staging bytes; Codex §9).
            let mut stage_offsets = Vec::with_capacity(pipeline.num_stages());
            let mut q_send_cursor = 0usize;
            let mut k_send_cursor = q_remote_bytes;
            let mut v_send_cursor = q_remote_bytes + kv_remote_bytes;
            let mut o_recv_cursor = 0usize;
            let sq_r = cross_plan.q_seq_count(rank);
            let skv_r = cross_plan.kv_seq_count(rank);
            for stage in pipeline.stages() {
                let mut q_send_slabs = Vec::with_capacity(p);
                let mut k_send_slabs = Vec::with_capacity(p);
                let mut v_send_slabs = Vec::with_capacity(p);
                let mut o_recv_slabs = Vec::with_capacity(p);
                for peer in 0..p {
                    q_send_slabs.push(q_send_cursor);
                    k_send_slabs.push(k_send_cursor);
                    v_send_slabs.push(v_send_cursor);
                    o_recv_slabs.push(o_recv_cursor);
                    if peer != rank {
                        let h_peer = stage.head_count(peer);
                        let q_bytes = sq_r * h_peer * d * elem_bytes;
                        let kv_bytes = skv_r * h_peer * d * elem_bytes;
                        q_send_cursor += q_bytes;
                        k_send_cursor += kv_bytes;
                        v_send_cursor += kv_bytes;
                        o_recv_cursor += q_bytes;
                    }
                }
                let local_off = stage.local_head_offset(rank);
                let q_head_byte_off = cross_plan.seq_q() * local_off * d * elem_bytes;
                let kv_head_byte_off = cross_plan.seq_kv() * local_off * d * elem_bytes;
                stage_offsets.push(StageOffsets {
                    q_send_slabs,
                    k_send_slabs,
                    v_send_slabs,
                    o_recv_slabs,
                    q_head_byte_off,
                    kv_head_byte_off,
                });
            }

            // Single-GPU mode skips NCCL staging completely; multi-GPU allocates remote peers only.
            let staging_qkv_bytes = if p > 1 {
                q_remote_bytes + kv_remote_bytes * 2
            } else {
                0
            };
            let staging_o_bytes = if p > 1 { q_remote_bytes } else { 0 };

            let send_qkv_buf = runtime.alloc_buf(staging_qkv_bytes)?;
            let recv_o_buf = runtime.alloc_buf(staging_o_bytes)?;
            let q_heads = runtime.alloc_buf(q_head_bytes)?;
            let k_heads = runtime.alloc_buf(kv_head_bytes)?;
            let v_heads = runtime.alloc_buf(kv_head_bytes)?;
            let o_heads = runtime.alloc_buf(q_head_bytes)?;
            let arch = runtime.sm_code().ok().and_then(SmArch::from_sm_code);

            let (comm_stream, shared_comm_stream, inputs_ready, all_done, qkv_ready, attn_done) =
                if p > 1 && (pipeline.is_pipelined() || shared_comm_stream.is_some()) {
                    // Use normal-priority non-blocking stream (high-priority NCCL spin-wait kernels
                    // can starve normal-priority `compute_stream` SMs that produce `attn_done`).
                    let (owned_cs, cs_handle) = match shared_comm_stream {
                        Some(h) => (None, h),
                        None => {
                            let cs = runtime.create_non_blocking_stream()?;
                            let h = cs.handle();
                            (Some(cs), h)
                        }
                    };
                    let ir = runtime.create_sync_event()?;
                    let ad = runtime.create_sync_event()?;
                    let (qr, at) = if pipeline.is_pipelined() {
                        let mut qr = Vec::with_capacity(pipeline.num_stages());
                        let mut at = Vec::with_capacity(pipeline.num_stages());
                        for _ in 0..pipeline.num_stages() {
                            qr.push(runtime.create_sync_event()?);
                            at.push(runtime.create_sync_event()?);
                        }
                        (qr, at)
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    // Register `comm_stream` as a consumer on every workspace buffer that pack/
                    // unpack kernels or NCCL touch on `comm_stream` so varena fences both
                    // `compute_stream` and `comm_stream` before reusing their pages.
                    for buf in [
                        &send_qkv_buf,
                        &recv_o_buf,
                        &q_heads,
                        &k_heads,
                        &v_heads,
                        &o_heads,
                    ] {
                        buf.record_stream(cs_handle)?;
                    }
                    (owned_cs, shared_comm_stream, Some(ir), Some(ad), qr, at)
                } else {
                    (None, None, None, None, Vec::new(), Vec::new())
                };

            Ok(Self {
                cross_plan,
                pipeline,
                rank,
                elem_bytes,
                arch,
                cudnn_avail: OnceLock::new(),
                send_q_slab_offsets,
                send_kv_slab_offsets,
                recv_o_slab_offsets,
                q_remote_bytes,
                kv_remote_bytes,
                stage_offsets,
                send_qkv_buf,
                recv_o_buf,
                q_heads,
                k_heads,
                v_heads,
                o_heads,
                comm_stream,
                shared_comm_stream,
                inputs_ready,
                all_done,
                qkv_ready,
                attn_done,
                synced_first_call: std::sync::atomic::AtomicBool::new(false),
            })
        }

        #[inline]
        pub fn plan(&self) -> &UlyssesPlan {
            self.cross_plan.q_plan()
        }

        #[inline]
        pub fn cross_plan(&self) -> &UlyssesCrossPlan {
            &self.cross_plan
        }

        #[inline]
        pub fn pipeline(&self) -> &UlyssesPipelinePlan {
            &self.pipeline
        }

        #[inline]
        pub fn rank(&self) -> usize {
            self.rank
        }

        /// Total GPU memory allocated by this workspace in bytes.
        pub fn allocated_bytes(&self) -> usize {
            self.send_qkv_buf.bytes()
                + self.recv_o_buf.bytes()
                + self.q_heads.bytes()
                + self.k_heads.bytes()
                + self.v_heads.bytes()
                + self.o_heads.bytes()
        }

        #[inline]
        pub fn q_heads(&self) -> &DeviceBuf {
            &self.q_heads
        }

        #[inline]
        pub fn k_heads(&self) -> &DeviceBuf {
            &self.k_heads
        }

        #[inline]
        pub fn v_heads(&self) -> &DeviceBuf {
            &self.v_heads
        }

        #[inline]
        pub fn o_heads(&self) -> &DeviceBuf {
            &self.o_heads
        }

        /// Pack one `[S_r, H, D]` tensor (described by `seq_plan`) into `send_base` (for `peer != rank`)
        /// and directly into `out_heads` (for `peer == rank`) using async `cuMemcpy2DAsync_v2` on `stream`.
        #[allow(clippy::too_many_arguments)]
        fn pack_seq_to_heads_tensor_on_stream(
            &self,
            runtime: &CudaBlockGraphRuntime,
            stream: StreamHandle,
            seq_plan: &UlyssesPlan,
            send_slabs: &[usize],
            in_seq: CuDevicePtr,
            send_base: CuDevicePtr,
            out_heads: CuDevicePtr,
        ) -> Result<()> {
            let s_r = seq_plan.seq_count(self.rank);
            if s_r == 0 {
                return Ok(());
            }
            let h_total = seq_plan.num_heads();
            let d = seq_plan.head_dim();
            let src_pitch = h_total * d * self.elem_bytes;

            for dst in 0..seq_plan.world_size() {
                let h_dst = seq_plan.head_count(dst);
                if h_dst == 0 {
                    continue;
                }
                let width_bytes = h_dst * d * self.elem_bytes;
                let src_x_bytes = seq_plan.head_offset(dst) * d * self.elem_bytes;
                let dst_ptr = if dst == self.rank {
                    let self_off = seq_plan.seq_offset(self.rank) * width_bytes;
                    out_heads + self_off as u64
                } else {
                    send_base + send_slabs[dst] as u64
                };
                runtime.memcpy_2d_dtod_on_stream(
                    stream,
                    dst_ptr,
                    width_bytes,
                    0,
                    in_seq,
                    src_pitch,
                    src_x_bytes,
                    width_bytes,
                    s_r,
                )?;
            }
            Ok(())
        }

        /// Forward variable-size All-to-All for a single tensor matching `self.plan()` (`q_plan`):
        /// `[S_q_r, H, D]` (`in_seq`) -> `[S_q, H_r, D]` (`out_heads`).
        pub fn all_to_all_seq_to_heads(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: Option<&NcclRankComm<'_>>,
            in_seq: CuDevicePtr,
            out_heads: CuDevicePtr,
        ) -> Result<()> {
            let q_plan = self.cross_plan.q_plan();
            if q_plan.world_size() == 1 {
                let bytes = q_plan.seq_shard_elems(0) * self.elem_bytes;
                if in_seq != out_heads {
                    runtime.dtod_on_compute(out_heads, in_seq, bytes)?;
                }
                return Ok(());
            }
            let comm = comm.ok_or_else(|| {
                Error::Config(
                    "NcclRankComm is required for all_to_all_seq_to_heads when world_size > 1"
                        .to_owned(),
                )
            })?;
            let stream = runtime.compute_stream_handle();
            let send_base = self.send_qkv_buf.ptr();
            self.pack_seq_to_heads_tensor_on_stream(
                runtime,
                stream,
                q_plan,
                &self.send_q_slab_offsets,
                in_seq,
                send_base,
                out_heads,
            )?;

            let h_r = q_plan.head_count(self.rank);
            let d = q_plan.head_dim();
            comm.group(|c| {
                for peer in 0..q_plan.world_size() {
                    if peer == self.rank {
                        continue;
                    }
                    let send_bytes = q_plan.transfer_elems(self.rank, peer) * self.elem_bytes;
                    if send_bytes > 0 {
                        c.send(
                            send_base + self.send_q_slab_offsets[peer] as u64,
                            send_bytes,
                            NcclDataType::Uint8,
                            peer,
                            stream,
                        )?;
                    }
                    let recv_bytes = q_plan.transfer_elems(peer, self.rank) * self.elem_bytes;
                    if recv_bytes > 0 {
                        let dst_off = q_plan.seq_offset(peer) * h_r * d * self.elem_bytes;
                        c.recv(
                            out_heads + dst_off as u64,
                            recv_bytes,
                            NcclDataType::Uint8,
                            peer,
                            stream,
                        )?;
                    }
                }
                Ok(())
            })
        }

        /// Fused forward variable-size All-to-All for `(Q, K, V)` inside **one**
        /// `ncclGroupStart`..`ncclGroupEnd` launch (supporting both `seq_q == seq_kv` and
        /// unequal-length `seq_q != seq_kv`), landing directly in `self.q_heads` (`[S_q, H_r, D]`),
        /// `self.k_heads` (`[S_kv, H_r, D]`), and `self.v_heads` (`[S_kv, H_r, D]`) with zero
        /// receive unpack!
        pub fn all_to_all_qkv_seq_to_heads(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: Option<&NcclRankComm<'_>>,
            q_seq: CuDevicePtr,
            k_seq: CuDevicePtr,
            v_seq: CuDevicePtr,
        ) -> Result<()> {
            self.all_to_all_qkv_seq_to_heads_on_stream(
                runtime,
                comm,
                runtime.compute_stream_handle(),
                q_seq,
                k_seq,
                v_seq,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn all_to_all_qkv_seq_to_heads_on_stream(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: Option<&NcclRankComm<'_>>,
            stream: StreamHandle,
            q_seq: CuDevicePtr,
            k_seq: CuDevicePtr,
            v_seq: CuDevicePtr,
        ) -> Result<()> {
            let q_plan = self.cross_plan.q_plan();
            let kv_plan = self.cross_plan.kv_plan();
            if q_plan.world_size() == 1 {
                let q_bytes = q_plan.seq_shard_elems(0) * self.elem_bytes;
                let kv_bytes = kv_plan.seq_shard_elems(0) * self.elem_bytes;
                runtime.dtod_on_compute(self.q_heads.ptr(), q_seq, q_bytes)?;
                runtime.dtod_on_compute(self.k_heads.ptr(), k_seq, kv_bytes)?;
                runtime.dtod_on_compute(self.v_heads.ptr(), v_seq, kv_bytes)?;
                return Ok(());
            }
            let comm = comm.ok_or_else(|| {
                Error::Config(
                    "NcclRankComm is required for all_to_all_qkv_seq_to_heads when world_size > 1"
                        .to_owned(),
                )
            })?;

            let send_bases = [
                self.send_qkv_buf.ptr(),
                self.send_qkv_buf.ptr_at(self.q_remote_bytes)?,
                self.send_qkv_buf
                    .ptr_at(self.q_remote_bytes + self.kv_remote_bytes)?,
            ];
            let inputs = [q_seq, k_seq, v_seq];
            let outputs = [self.q_heads.ptr(), self.k_heads.ptr(), self.v_heads.ptr()];
            let plans = [q_plan, kv_plan, kv_plan];
            let slabs: [&[usize]; 3] = [
                &self.send_q_slab_offsets,
                &self.send_kv_slab_offsets,
                &self.send_kv_slab_offsets,
            ];

            for idx in 0..3 {
                self.pack_seq_to_heads_tensor_on_stream(
                    runtime,
                    stream,
                    plans[idx],
                    slabs[idx],
                    inputs[idx],
                    send_bases[idx],
                    outputs[idx],
                )?;
            }

            let h_r = q_plan.head_count(self.rank);
            let d = q_plan.head_dim();
            comm.group(|c| {
                for idx in 0..3 {
                    let sp = plans[idx];
                    for peer in 0..sp.world_size() {
                        if peer == self.rank {
                            continue;
                        }
                        let send_bytes = sp.transfer_elems(self.rank, peer) * self.elem_bytes;
                        if send_bytes > 0 {
                            c.send(
                                send_bases[idx] + slabs[idx][peer] as u64,
                                send_bytes,
                                NcclDataType::Uint8,
                                peer,
                                stream,
                            )?;
                        }
                        let recv_bytes = sp.transfer_elems(peer, self.rank) * self.elem_bytes;
                        if recv_bytes > 0 {
                            let dst_off = sp.seq_offset(peer) * h_r * d * self.elem_bytes;
                            c.recv(
                                outputs[idx] + dst_off as u64,
                                recv_bytes,
                                NcclDataType::Uint8,
                                peer,
                                stream,
                            )?;
                        }
                    }
                }
                Ok(())
            })
        }

        /// Inverse variable-size All-to-All: `[S_q, H_r, D]` (`in_heads`) -> `[S_q_r, H, D]` (`out_seq`).
        ///
        /// Sends directly out of `in_heads` (zero send pack!) and unpacks received head slabs into
        /// `out_seq` via async `cuMemcpy2DAsync_v2`.
        pub fn all_to_all_heads_to_seq(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: Option<&NcclRankComm<'_>>,
            in_heads: CuDevicePtr,
            out_seq: CuDevicePtr,
        ) -> Result<()> {
            self.all_to_all_heads_to_seq_on_stream(
                runtime,
                comm,
                runtime.compute_stream_handle(),
                in_heads,
                out_seq,
            )
        }

        fn all_to_all_heads_to_seq_on_stream(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: Option<&NcclRankComm<'_>>,
            stream: StreamHandle,
            in_heads: CuDevicePtr,
            out_seq: CuDevicePtr,
        ) -> Result<()> {
            let q_plan = self.cross_plan.q_plan();
            if q_plan.world_size() == 1 {
                let bytes = q_plan.seq_shard_elems(0) * self.elem_bytes;
                if in_heads != out_seq {
                    runtime.dtod_on_compute(out_seq, in_heads, bytes)?;
                }
                return Ok(());
            }
            let comm = comm.ok_or_else(|| {
                Error::Config(
                    "NcclRankComm is required for all_to_all_heads_to_seq when world_size > 1"
                        .to_owned(),
                )
            })?;

            let h_r = q_plan.head_count(self.rank);
            let d = q_plan.head_dim();
            let recv_base = self.recv_o_buf.ptr();

            comm.group(|c| {
                for peer in 0..q_plan.world_size() {
                    if peer == self.rank {
                        continue;
                    }
                    let send_bytes = q_plan.transfer_elems(peer, self.rank) * self.elem_bytes;
                    if send_bytes > 0 {
                        let src_off = q_plan.seq_offset(peer) * h_r * d * self.elem_bytes;
                        c.send(
                            in_heads + src_off as u64,
                            send_bytes,
                            NcclDataType::Uint8,
                            peer,
                            stream,
                        )?;
                    }
                    let recv_bytes = q_plan.transfer_elems(self.rank, peer) * self.elem_bytes;
                    if recv_bytes > 0 {
                        c.recv(
                            recv_base + self.recv_o_slab_offsets[peer] as u64,
                            recv_bytes,
                            NcclDataType::Uint8,
                            peer,
                            stream,
                        )?;
                    }
                }
                Ok(())
            })?;

            let s_r = q_plan.seq_count(self.rank);
            if s_r == 0 {
                return Ok(());
            }
            let dst_pitch = q_plan.num_heads() * d * self.elem_bytes;
            for src in 0..q_plan.world_size() {
                let h_src = q_plan.head_count(src);
                if h_src == 0 {
                    continue;
                }
                let width_bytes = h_src * d * self.elem_bytes;
                let dst_x_bytes = q_plan.head_offset(src) * d * self.elem_bytes;
                let src_ptr = if src == self.rank {
                    let self_off = q_plan.seq_offset(self.rank) * width_bytes;
                    in_heads + self_off as u64
                } else {
                    recv_base + self.recv_o_slab_offsets[src] as u64
                };
                runtime.memcpy_2d_dtod_on_stream(
                    stream,
                    out_seq,
                    dst_pitch,
                    dst_x_bytes,
                    src_ptr,
                    width_bytes,
                    0,
                    width_bytes,
                    s_r,
                )?;
            }
            Ok(())
        }

        /// Pack and transmit one pipelined head-group stage's `(Q, K, V)` on `comm_stream`, landing
        /// directly into the stage's disjoint head-sharded slices.
        #[allow(clippy::too_many_arguments)]
        fn enqueue_stage_qkv_on_stream(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: &NcclRankComm<'_>,
            stream: StreamHandle,
            stage_idx: usize,
            q_seq: CuDevicePtr,
            k_seq: CuDevicePtr,
            v_seq: CuDevicePtr,
        ) -> Result<()> {
            let stage: &UlyssesHeadStage = &self.pipeline.stages()[stage_idx];
            let offs = &self.stage_offsets[stage_idx];
            let p = self.cross_plan.world_size();
            let h_total = self.cross_plan.num_heads();
            let d = self.cross_plan.head_dim();
            let src_pitch = h_total * d * self.elem_bytes;
            let send_base = self.send_qkv_buf.ptr();
            let q_out = self.q_heads.ptr() + offs.q_head_byte_off as u64;
            let k_out = self.k_heads.ptr() + offs.kv_head_byte_off as u64;
            let v_out = self.v_heads.ptr() + offs.kv_head_byte_off as u64;
            let q_plan = self.cross_plan.q_plan();
            let kv_plan = self.cross_plan.kv_plan();

            let pack_one = |seq_plan: &UlyssesPlan,
                            slabs: &[usize],
                            in_seq: CuDevicePtr,
                            out_heads: CuDevicePtr|
             -> Result<()> {
                let s_r = seq_plan.seq_count(self.rank);
                if s_r == 0 {
                    return Ok(());
                }
                for dst in 0..p {
                    let h_dst = stage.head_count(dst);
                    if h_dst == 0 {
                        continue;
                    }
                    let width_bytes = h_dst * d * self.elem_bytes;
                    let src_x_bytes = stage.global_head_offset(dst) * d * self.elem_bytes;
                    let dst_ptr = if dst == self.rank {
                        let self_off = seq_plan.seq_offset(self.rank) * width_bytes;
                        out_heads + self_off as u64
                    } else {
                        send_base + slabs[dst] as u64
                    };
                    runtime.memcpy_2d_dtod_on_stream(
                        stream,
                        dst_ptr,
                        width_bytes,
                        0,
                        in_seq,
                        src_pitch,
                        src_x_bytes,
                        width_bytes,
                        s_r,
                    )?;
                }
                Ok(())
            };

            pack_one(q_plan, &offs.q_send_slabs, q_seq, q_out)?;
            pack_one(kv_plan, &offs.k_send_slabs, k_seq, k_out)?;
            pack_one(kv_plan, &offs.v_send_slabs, v_seq, v_out)?;

            let h_r = stage.head_count(self.rank);
            let sq_r = q_plan.seq_count(self.rank);
            let skv_r = kv_plan.seq_count(self.rank);
            comm.group(|c| {
                let items: [(&UlyssesPlan, usize, &[usize], CuDevicePtr); 3] = [
                    (q_plan, sq_r, &offs.q_send_slabs, q_out),
                    (kv_plan, skv_r, &offs.k_send_slabs, k_out),
                    (kv_plan, skv_r, &offs.v_send_slabs, v_out),
                ];
                for &(sp, s_local, slabs, out_buf) in &items {
                    for peer in 0..p {
                        if peer == self.rank {
                            continue;
                        }
                        let send_bytes = s_local * stage.head_count(peer) * d * self.elem_bytes;
                        if send_bytes > 0 {
                            c.send(
                                send_base + slabs[peer] as u64,
                                send_bytes,
                                NcclDataType::Uint8,
                                peer,
                                stream,
                            )?;
                        }
                        let recv_bytes = sp.seq_count(peer) * h_r * d * self.elem_bytes;
                        if recv_bytes > 0 {
                            let dst_off = sp.seq_offset(peer) * h_r * d * self.elem_bytes;
                            c.recv(
                                out_buf + dst_off as u64,
                                recv_bytes,
                                NcclDataType::Uint8,
                                peer,
                                stream,
                            )?;
                        }
                    }
                }
                Ok(())
            })
        }

        /// Transmit one pipelined head-group stage's attended output `O` and unpack into its
        /// disjoint global head columns in `o_seq` on `comm_stream`.
        #[allow(clippy::too_many_arguments)]
        fn enqueue_stage_o_return_on_stream(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: &NcclRankComm<'_>,
            stream: StreamHandle,
            stage_idx: usize,
            o_seq: CuDevicePtr,
        ) -> Result<()> {
            let stage: &UlyssesHeadStage = &self.pipeline.stages()[stage_idx];
            let offs = &self.stage_offsets[stage_idx];
            let p = self.cross_plan.world_size();
            let q_plan = self.cross_plan.q_plan();
            let d = self.cross_plan.head_dim();
            let h_r = stage.head_count(self.rank);
            let sq_r = q_plan.seq_count(self.rank);
            let o_in = self.o_heads.ptr() + offs.q_head_byte_off as u64;
            let recv_base = self.recv_o_buf.ptr();

            comm.group(|c| {
                for peer in 0..p {
                    if peer == self.rank {
                        continue;
                    }
                    let send_bytes = q_plan.seq_count(peer) * h_r * d * self.elem_bytes;
                    if send_bytes > 0 {
                        let src_off = q_plan.seq_offset(peer) * h_r * d * self.elem_bytes;
                        c.send(
                            o_in + src_off as u64,
                            send_bytes,
                            NcclDataType::Uint8,
                            peer,
                            stream,
                        )?;
                    }
                    let recv_bytes = sq_r * stage.head_count(peer) * d * self.elem_bytes;
                    if recv_bytes > 0 {
                        c.recv(
                            recv_base + offs.o_recv_slabs[peer] as u64,
                            recv_bytes,
                            NcclDataType::Uint8,
                            peer,
                            stream,
                        )?;
                    }
                }
                Ok(())
            })?;

            if sq_r == 0 {
                return Ok(());
            }
            let dst_pitch = q_plan.num_heads() * d * self.elem_bytes;
            for src in 0..p {
                let h_src = stage.head_count(src);
                if h_src == 0 {
                    continue;
                }
                let width_bytes = h_src * d * self.elem_bytes;
                let dst_x_bytes = stage.global_head_offset(src) * d * self.elem_bytes;
                let src_ptr = if src == self.rank {
                    let self_off = q_plan.seq_offset(self.rank) * width_bytes;
                    o_in + self_off as u64
                } else {
                    recv_base + offs.o_recv_slabs[src] as u64
                };
                runtime.memcpy_2d_dtod_on_stream(
                    stream,
                    o_seq,
                    dst_pitch,
                    dst_x_bytes,
                    src_ptr,
                    width_bytes,
                    0,
                    width_bytes,
                    sq_r,
                )?;
            }
            Ok(())
        }

        #[inline]
        fn use_cudnn_sdpa(&self, kernels: &StrassenKernelOps) -> bool {
            let cudnn_avail = *self
                .cudnn_avail
                .get_or_init(|| kernels.cudnn_sdpa_available());
            self.arch.is_some_and(|arch| {
                select_sdpa_backend(arch, self.cross_plan.head_dim(), cudnn_avail)
                    == SdpaBackend::Cudnn9Flash
            })
        }

        /// Pre-build and cache the cuDNN 9 SDPA execution plan(s) for this rank's local head shard
        /// (and each distinct pipelined stage head count) outside CUDA Graph capture when cuDNN 9
        /// is preferred for `(arch, head_dim)`.
        pub fn prepare_cudnn_sdpa_bf16(&self, kernels: &StrassenKernelOps) {
            if !self.use_cudnn_sdpa(kernels) {
                return;
            }
            let head_dim = self.cross_plan.head_dim();
            let (Ok(seq_q), Ok(seq_kv), Ok(hd)) = (
                i32::try_from(self.cross_plan.seq_q()),
                i32::try_from(self.cross_plan.seq_kv()),
                i32::try_from(head_dim),
            ) else {
                return;
            };
            let mut distinct_heads: Vec<usize> = Vec::new();
            if self.cross_plan.world_size() == 1 {
                distinct_heads.push(self.cross_plan.num_heads());
            } else if self.pipeline.is_pipelined() {
                for stage in self.pipeline.stages() {
                    let h = stage.head_count(self.rank);
                    if h > 0 && !distinct_heads.contains(&h) {
                        distinct_heads.push(h);
                    }
                }
            } else {
                let h = self.cross_plan.head_count(self.rank);
                if h > 0 {
                    distinct_heads.push(h);
                }
            }
            for h_local in distinct_heads {
                if let Ok(heads) = i32::try_from(h_local) {
                    let stride = (h_local * head_dim) as i64;
                    let _ = kernels.cudnn_sdpa_prepare(
                        1, heads, seq_q, seq_kv, hd, stride, stride, stride, stride,
                    );
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_sdpa_bf16(
            &self,
            runtime: &CudaBlockGraphRuntime,
            kernels: &StrassenKernelOps,
            q: CuDevicePtr,
            k: CuDevicePtr,
            v: CuDevicePtr,
            out: CuDevicePtr,
            heads_usize: usize,
            scale: f32,
        ) -> Result<()> {
            let seq_q = i32::try_from(self.cross_plan.seq_q())
                .map_err(|_| Error::Config("seq_q overflows i32".to_owned()))?;
            let seq_kv = i32::try_from(self.cross_plan.seq_kv())
                .map_err(|_| Error::Config("seq_kv overflows i32".to_owned()))?;
            let heads = i32::try_from(heads_usize)
                .map_err(|_| Error::Config("head_count overflows i32".to_owned()))?;
            let head_dim_usize = self.cross_plan.head_dim();
            let head_dim = i32::try_from(head_dim_usize)
                .map_err(|_| Error::Config("head_dim overflows i32".to_owned()))?;
            let stride = (heads_usize * head_dim_usize) as i64;
            let stream = runtime.compute_stream_handle();
            if self.use_cudnn_sdpa(kernels) {
                return kernels.cudnn_sdpa_bf16(
                    q, k, v, out, 1, heads, seq_q, seq_kv, head_dim, stride, stride, stride,
                    stride, scale, stream,
                );
            }
            kernels.flash_sdpa_bf16(
                q, k, v, out, 1, heads, seq_q, seq_kv, head_dim, stride, stride, stride, stride,
                scale, stream,
            )
        }

        /// Run local BF16 Flash SDPA (preferring cuDNN 9 on Hopper/Blackwell when available, with
        /// safe fallback to `strassen_flash_sdpa_bf16`) on this rank's owned heads
        /// `[1, S_q, H_r, D] × [1, S_kv, H_r, D]`. No-op if `head_count(rank) == 0`.
        pub fn flash_sdpa_local_bf16(
            &self,
            runtime: &CudaBlockGraphRuntime,
            kernels: &StrassenKernelOps,
            scale: f32,
        ) -> Result<()> {
            let h_r = self.cross_plan.head_count(self.rank);
            if h_r == 0 {
                return Ok(());
            }
            self.dispatch_sdpa_bf16(
                runtime,
                kernels,
                self.q_heads.ptr(),
                self.k_heads.ptr(),
                self.v_heads.ptr(),
                self.o_heads.ptr(),
                h_r,
                scale,
            )
        }

        /// Generic Ulysses transport driver (supporting both `seq_q == seq_kv` and unequal-length
        /// `seq_q != seq_kv`) executing caller-supplied `local_sdpa(q, k, v, out, h_local)` on this
        /// rank's head-sharded buffers (`[1, S_q, h_local, D]` × `[1, S_kv, h_local, D]`).
        ///
        /// Composes cleanly with any per-head `AttentionPolicy` backend (`BlockSparseInt8Mma`,
        /// `BlockSparseInt8Fp8Wgmma`, `BlockSparseFp8Tcgen05`, `Int8Mma`, `Int8Fp8Wgmma`,
        /// `Fp8Tcgen05`, `Cudnn`, `FlashAttention`, `Fp16Accum`)
        /// across both single-stage All-to-All and `>= 4`-stage head-group pipelined schedules.
        #[allow(clippy::too_many_arguments)]
        pub fn ulysses_execute_with_local_sdpa<F>(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: Option<&NcclRankComm<'_>>,
            q_seq: CuDevicePtr,
            k_seq: CuDevicePtr,
            v_seq: CuDevicePtr,
            o_seq: CuDevicePtr,
            mut local_sdpa: F,
        ) -> Result<()>
        where
            F: FnMut(CuDevicePtr, CuDevicePtr, CuDevicePtr, CuDevicePtr, usize) -> Result<()>,
        {
            if self.cross_plan.world_size() == 1 {
                // Direct zero-copy SDPA on 1 GPU without copying through staging buffers.
                return local_sdpa(q_seq, k_seq, v_seq, o_seq, self.cross_plan.num_heads());
            }
            if self.pipeline.is_pipelined()
                && let (Some(comm), Some(comm_stream), Some(inputs_ready), Some(all_done)) = (
                    comm,
                    self.active_comm_stream(),
                    self.inputs_ready.as_ref(),
                    self.all_done.as_ref(),
                )
            {
                let compute_stream = runtime.compute_stream_handle();
                let num_stages = self.pipeline.num_stages();

                // Ensure Q/K/V produced on `compute_stream` are visible before `comm_stream` packs.
                inputs_ready.record(compute_stream)?;
                inputs_ready.wait_on(comm_stream)?;

                // Scope guard guarantees `all_done` is ALWAYS recorded on `comm_stream` and waited
                // on by `compute_stream` even on an early `?` error in the pipelined stage loop, so
                // queued comm-stream pack/unpack kernels are ordered ahead of compute-stream buffer
                // reuse or teardown.
                struct CommFenceGuard<'a> {
                    all_done: &'a SyncEvent,
                    comm_stream: StreamHandle,
                    compute_stream: StreamHandle,
                    disarmed: bool,
                }
                impl Drop for CommFenceGuard<'_> {
                    fn drop(&mut self) {
                        if !self.disarmed {
                            let _ = self.all_done.record(self.comm_stream);
                            let _ = self.all_done.wait_on(self.compute_stream);
                        }
                    }
                }
                let mut fence_guard = CommFenceGuard {
                    all_done,
                    comm_stream,
                    compute_stream,
                    disarmed: false,
                };

                // Stage 0 warmup (1 head per rank): smallest crossing before first SDPA launches.
                self.enqueue_stage_qkv_on_stream(
                    runtime, comm, comm_stream, 0, q_seq, k_seq, v_seq,
                )?;
                self.qkv_ready[0].record(comm_stream)?;

                // Strictly acyclic pipelined loop — every rank submits the exact same NCCL order
                // on `comm_stream` (`QKV[0], QKV[1], QKV[2], O[0], ..., QKV[G-1], O[G-2], O[G-1]`).
                for g in 0..num_stages {
                    if g + 1 < num_stages {
                        self.enqueue_stage_qkv_on_stream(
                            runtime,
                            comm,
                            comm_stream,
                            g + 1,
                            q_seq,
                            k_seq,
                            v_seq,
                        )?;
                        self.qkv_ready[g + 1].record(comm_stream)?;
                    }
                    if g >= 1 {
                        self.attn_done[g - 1].wait_on(comm_stream)?;
                        self.enqueue_stage_o_return_on_stream(
                            runtime,
                            comm,
                            comm_stream,
                            g - 1,
                            o_seq,
                        )?;
                    }

                    self.qkv_ready[g].wait_on(compute_stream)?;
                    let h_g = self.pipeline.stages()[g].head_count(self.rank);
                    if h_g > 0 {
                        let offs = &self.stage_offsets[g];
                        local_sdpa(
                            self.q_heads.ptr() + offs.q_head_byte_off as u64,
                            self.k_heads.ptr() + offs.kv_head_byte_off as u64,
                            self.v_heads.ptr() + offs.kv_head_byte_off as u64,
                            self.o_heads.ptr() + offs.q_head_byte_off as u64,
                            h_g,
                        )?;
                    }
                    self.attn_done[g].record(compute_stream)?;
                }

                // Final stage tail (1 head per rank) return + order `compute_stream` behind it.
                let last = num_stages - 1;
                self.attn_done[last].wait_on(comm_stream)?;
                self.enqueue_stage_o_return_on_stream(runtime, comm, comm_stream, last, o_seq)?;
                all_done.record(comm_stream)?;
                all_done.wait_on(compute_stream)?;
                fence_guard.disarmed = true;
                if !self
                    .synced_first_call
                    .swap(true, std::sync::atomic::Ordering::AcqRel)
                {
                    all_done.synchronize()?;
                }
                return Ok(());
            }

            if let (Some(comm_stream), Some(inputs_ready), Some(all_done)) = (
                self.active_comm_stream(),
                self.inputs_ready.as_ref(),
                self.all_done.as_ref(),
            ) {
                let compute_stream = runtime.compute_stream_handle();
                inputs_ready.record(compute_stream)?;
                inputs_ready.wait_on(comm_stream)?;
                let qkv_res = self.all_to_all_qkv_seq_to_heads_on_stream(
                    runtime,
                    comm,
                    comm_stream,
                    q_seq,
                    k_seq,
                    v_seq,
                );
                let rec_res = all_done.record(comm_stream);
                let wait_res = all_done.wait_on(compute_stream);
                qkv_res?;
                rec_res?;
                wait_res?;
                let h_r = self.cross_plan.head_count(self.rank);
                if h_r > 0 {
                    local_sdpa(
                        self.q_heads.ptr(),
                        self.k_heads.ptr(),
                        self.v_heads.ptr(),
                        self.o_heads.ptr(),
                        h_r,
                    )?;
                }
                inputs_ready.record(compute_stream)?;
                inputs_ready.wait_on(comm_stream)?;
                let o_res = self.all_to_all_heads_to_seq_on_stream(
                    runtime,
                    comm,
                    comm_stream,
                    self.o_heads.ptr(),
                    o_seq,
                );
                let rec_res = all_done.record(comm_stream);
                let wait_res = all_done.wait_on(compute_stream);
                o_res?;
                rec_res?;
                wait_res?;
                if !self
                    .synced_first_call
                    .swap(true, std::sync::atomic::Ordering::AcqRel)
                {
                    all_done.synchronize()?;
                }
                return Ok(());
            }

            self.all_to_all_qkv_seq_to_heads(runtime, comm, q_seq, k_seq, v_seq)?;
            let h_r = self.cross_plan.head_count(self.rank);
            if h_r > 0 {
                local_sdpa(
                    self.q_heads.ptr(),
                    self.k_heads.ptr(),
                    self.v_heads.ptr(),
                    self.o_heads.ptr(),
                    h_r,
                )?;
            }
            self.all_to_all_heads_to_seq(runtime, comm, self.o_heads.ptr(), o_seq)
        }

        /// Full Ulysses BF16 Flash Attention step on this rank (supporting both `seq_q == seq_kv`
        /// and unequal-length `seq_q != seq_kv`). When `self.pipeline.is_pipelined()` (`>= 4`
        /// stages with 1-head warmup and 1-head tail), overlaps QKV/O All-to-All on `comm_stream`
        /// with local Flash SDPA on `compute_stream` via a strictly acyclic event DAG.
        #[allow(clippy::too_many_arguments)]
        pub fn ulysses_flash_sdpa_bf16(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: Option<&NcclRankComm<'_>>,
            kernels: &StrassenKernelOps,
            q_seq: CuDevicePtr,
            k_seq: CuDevicePtr,
            v_seq: CuDevicePtr,
            o_seq: CuDevicePtr,
            scale: f32,
        ) -> Result<()> {
            self.ulysses_execute_with_local_sdpa(
                runtime,
                comm,
                q_seq,
                k_seq,
                v_seq,
                o_seq,
                |q, k, v, out, h_local| {
                    self.dispatch_sdpa_bf16(runtime, kernels, q, k, v, out, h_local, scale)
                },
            )
        }
    }

    /// End-to-end single-process multi-GPU BF16 Ulysses Flash SDPA helper:
    /// spawns 1 OS thread per GPU in `devices` (`std::thread::scope`), shards `q_bf16`, `k_bf16`,
    /// `v_bf16` (`[S, H, D]` raw little-endian BF16 bytes) by sequence, executes NCCL All-to-All ->
    /// `strassen_flash_sdpa_bf16` -> inverse NCCL All-to-All, and returns the gathered `[S, H, D]`
    /// BF16 output bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_ulysses_flash_sdpa_bf16_multi_gpu(
        devices: &[i32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
        sidecar_path: &Path,
        q_bf16: &[u8],
        k_bf16: &[u8],
        v_bf16: &[u8],
    ) -> Result<Vec<u8>> {
        let plan = UlyssesPlan::new(devices.len(), seq_len, num_heads, head_dim)?;
        let expected_bytes = seq_len * num_heads * head_dim * 2;
        if q_bf16.len() != expected_bytes
            || k_bf16.len() != expected_bytes
            || v_bf16.len() != expected_bytes
        {
            return Err(Error::Config(format!(
                "BF16 input size mismatch: expected {expected_bytes} bytes ([{seq_len}, {num_heads}, {head_dim}] bf16)"
            )));
        }

        let nccl_world = if devices.len() > 1 {
            Some(NcclWorld::new(devices)?)
        } else {
            None
        };
        let kernels = StrassenKernelOps::load(sidecar_path)?;
        let row_bytes = num_heads * head_dim * 2;

        let parent_telemetry = crate::v1::telemetry::current_scope();
        let rank_outputs: Vec<Result<Vec<u8>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(devices.len());
            for (rank, &dev) in devices.iter().enumerate() {
                let plan_ref = &plan;
                let kernels_ref = &kernels;
                let nccl_ref = nccl_world.as_ref();
                let telemetry_ref = parent_telemetry.as_ref();
                let start = plan.seq_offset(rank) * row_bytes;
                let len = plan.seq_count(rank) * row_bytes;
                let q_slice = &q_bf16[start..start + len];
                let k_slice = &k_bf16[start..start + len];
                let v_slice = &v_bf16[start..start + len];

                handles.push(scope.spawn(move || -> Result<Vec<u8>> {
                    let _telemetry_guard = telemetry_ref.map(crate::v1::telemetry::TelemetryScopeHandle::enter);
                    let runtime = CudaBlockGraphRuntime::new_on_device(dev, 0)?;
                    let stream = runtime.compute_stream_handle();
                    let comm = match nccl_ref {
                        Some(w) => Some(w.rank(rank)?),
                        None => None,
                    };
                    let ws = UlyssesRankWorkspace::new(&runtime, plan_ref.clone(), rank, 2)?;
                    ws.prepare_cudnn_sdpa_bf16(kernels_ref);
                    let q_buf = runtime.alloc_buf(len)?;
                    let k_buf = runtime.alloc_buf(len)?;
                    let v_buf = runtime.alloc_buf(len)?;
                    let o_buf = runtime.alloc_buf(len)?;

                    q_buf.upload_sync(q_slice, stream)?;
                    k_buf.upload_sync(k_slice, stream)?;
                    v_buf.upload_sync(v_slice, stream)?;

                    ws.ulysses_flash_sdpa_bf16(
                        &runtime,
                        comm.as_ref(),
                        kernels_ref,
                        q_buf.ptr(),
                        k_buf.ptr(),
                        v_buf.ptr(),
                        o_buf.ptr(),
                        scale,
                    )?;
                    runtime.sync_compute()?;

                    let mut out = vec![0u8; len];
                    o_buf.download_sync(&mut out, stream)?;
                    Ok(out)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| Error::Kernel("Ulysses GPU worker thread panicked".to_owned()))?
                })
                .collect()
        });

        let mut gathered = Vec::with_capacity(expected_bytes);
        for res in rank_outputs {
            gathered.extend_from_slice(&res?);
        }
        Ok(gathered)
    }
}

// ============================================================================
// Deterministic CPU Unit Tests (Exact Round-Trip & Attention Equivalence)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64 PRNG (zero external crates).
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f32_sym(&mut self) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        }
    }

    #[test]
    fn plan_rejects_zero_dimensions() {
        assert!(UlyssesPlan::new(0, 128, 24, 128).is_err());
        assert!(UlyssesPlan::new(4, 0, 24, 128).is_err());
        assert!(UlyssesPlan::new(4, 128, 0, 128).is_err());
        assert!(UlyssesPlan::new(4, 128, 24, 0).is_err());
    }

    #[test]
    fn uneven_head_sharding_exact_splits_for_flagship_models() {
        // H = 24 (FLUX.2 klein-4b / MiniMax-H3) on 7 GPUs
        let p24_7 = UlyssesPlan::new(7, 4608, 24, 128).unwrap();
        assert_eq!(p24_7.head_counts(), &[4, 4, 4, 3, 3, 3, 3]);
        assert_eq!(p24_7.head_offsets(), &[0, 4, 8, 12, 15, 18, 21]);
        assert_eq!(p24_7.head_counts().iter().sum::<usize>(), 24);
        assert_eq!(p24_7.seq_counts(), &[659, 659, 658, 658, 658, 658, 658]);
        assert_eq!(p24_7.seq_counts().iter().sum::<usize>(), 4608);

        // H = 32 (LTX-2.5 / Qwen-Image-2) on 7 GPUs
        let p32_7 = UlyssesPlan::new(7, 10000, 32, 128).unwrap();
        assert_eq!(p32_7.head_counts(), &[5, 5, 5, 5, 4, 4, 4]);
        assert_eq!(p32_7.head_offsets(), &[0, 5, 10, 15, 20, 24, 28]);
        assert_eq!(p32_7.head_counts().iter().sum::<usize>(), 32);
        assert_eq!(p32_7.seq_counts().iter().sum::<usize>(), 10000);

        // H = 48 (FLUX.2 [dev]) on 7 GPUs
        let p48_7 = UlyssesPlan::new(7, 7777, 48, 128).unwrap();
        assert_eq!(p48_7.head_counts(), &[7, 7, 7, 7, 7, 7, 6]);
        assert_eq!(p48_7.head_counts().iter().sum::<usize>(), 48);
        assert_eq!(p48_7.seq_counts(), &[1111, 1111, 1111, 1111, 1111, 1111, 1111]);

        // Edge case: world_size > num_heads (some ranks hold 0 heads)
        let p4_7 = UlyssesPlan::new(7, 23, 4, 64).unwrap();
        assert_eq!(p4_7.head_counts(), &[1, 1, 1, 1, 0, 0, 0]);
        assert!(p4_7.has_local_heads(3));
        assert!(!p4_7.has_local_heads(4));
        assert!(!p4_7.has_local_heads(6));

        // Edge case: world_size > seq_len (some ranks hold 0 tokens)
        let p24_7_short = UlyssesPlan::new(7, 5, 24, 64).unwrap();
        assert_eq!(p24_7_short.seq_counts(), &[1, 1, 1, 1, 1, 0, 0]);
    }

    #[test]
    fn all_to_all_bit_exact_roundtrip_large_non_divisible_geometries() {
        // Test P in {1, 2, 4, 7, 8} across H in {24, 32, 48} and S in {4608, 10000, 7777}.
        // Use head_dim = 4 so all 45 combinations run quickly on CPU while exercising the exact
        // full sequence & head index arithmetic for S = 4608, 10000, 7777.
        let world_sizes = [1usize, 2, 4, 7, 8];
        let head_counts = [24usize, 32, 48];
        let seq_lens = [4608usize, 10000, 7777];
        let head_dim = 4usize;

        for &s in &seq_lens {
            for &h in &head_counts {
                // Encode unique deterministic coordinates into each u16 element.
                let total = s * h * head_dim;
                let mut full = Vec::with_capacity(total);
                for idx in 0..total {
                    full.push(((idx as u32).wrapping_mul(2654435761) >> 16) as u16);
                }

                for &p in &world_sizes {
                    let plan = UlyssesPlan::new(p, s, h, head_dim).unwrap();
                    let seq_shards = shard_sequence(&plan, &full).unwrap();
                    let head_shards = all_to_all_seq_to_heads(&plan, &seq_shards).unwrap();

                    // Verify every head shard matches the exact global slice `[0..S, head_off..+H_r, 0..D]`.
                    for (r, h_shard) in head_shards.iter().enumerate() {
                        let h_r = plan.head_count(r);
                        let h_off = plan.head_offset(r);
                        assert_eq!(h_shard.len(), s * h_r * head_dim);
                        // Spot-check first, middle, and last token of this rank's head shard.
                        for &tok in &[0usize, s / 2, s - 1] {
                            let expected_start = (tok * h + h_off) * head_dim;
                            let actual_start = tok * h_r * head_dim;
                            assert_eq!(
                                &h_shard[actual_start..actual_start + h_r * head_dim],
                                &full[expected_start..expected_start + h_r * head_dim],
                                "forward layout mismatch at P={p} S={s} H={h} rank={r} tok={tok}"
                            );
                        }
                    }

                    let roundtrip_shards = all_to_all_heads_to_seq(&plan, &head_shards).unwrap();
                    let gathered = gather_sequence(&plan, &roundtrip_shards).unwrap();
                    assert_eq!(
                        gathered, full,
                        "bit-exact round-trip failed for P={p}, S={s}, H={h}"
                    );
                }
            }
        }
    }

    #[test]
    fn ulysses_attention_bit_exact_equivalence_f32_and_bf16_all_world_sizes() {
        let world_sizes = [1usize, 2, 4, 7, 8];
        // Flagship head counts: 24 (klein-4b/h3), 32 (ltx-2.5/qwen-image-2), 48 (flux-2-dev),
        // plus edge case 4 (< world_size 7, 8 so some ranks have 0 heads!).
        let head_counts = [24usize, 32, 48, 4];
        // Odd / prime / non-divisible sequence lengths, plus S < world_size edge case (5).
        let seq_lens = [37usize, 5];
        let head_dim = 16usize;
        let scale = 1.0 / (head_dim as f32).sqrt();

        for &s in &seq_lens {
            for &h in &head_counts {
                let mut rng = SplitMix64(0xDEAD_BEEF ^ ((s as u64) << 16) ^ (h as u64));
                let n = s * h * head_dim;
                let q_f32: Vec<f32> = (0..n).map(|_| rng.next_f32_sym() * 0.5).collect();
                let k_f32: Vec<f32> = (0..n).map(|_| rng.next_f32_sym() * 0.5).collect();
                let v_f32: Vec<f32> = (0..n).map(|_| rng.next_f32_sym() * 0.5).collect();

                let ref_f32 =
                    reference_sdpa_f32(&q_f32, &k_f32, &v_f32, s, h, head_dim, scale).unwrap();

                let q_bf16: Vec<u16> = q_f32.iter().copied().map(f32_to_bf16).collect();
                let k_bf16: Vec<u16> = k_f32.iter().copied().map(f32_to_bf16).collect();
                let v_bf16: Vec<u16> = v_f32.iter().copied().map(f32_to_bf16).collect();
                let ref_bf16 =
                    reference_sdpa_bf16(&q_bf16, &k_bf16, &v_bf16, s, h, head_dim, scale).unwrap();

                for &p in &world_sizes {
                    let plan = UlyssesPlan::new(p, s, h, head_dim).unwrap();

                    // FP32 bit-exact check
                    let q_shards = shard_sequence(&plan, &q_f32).unwrap();
                    let k_shards = shard_sequence(&plan, &k_f32).unwrap();
                    let v_shards = shard_sequence(&plan, &v_f32).unwrap();
                    let out_shards =
                        ulysses_attention_cpu_f32(&plan, &q_shards, &k_shards, &v_shards, scale)
                            .unwrap();
                    let gathered = gather_sequence(&plan, &out_shards).unwrap();
                    assert_eq!(gathered.len(), ref_f32.len());
                    for (idx, (&a, &b)) in gathered.iter().zip(ref_f32.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "f32 bit mismatch at P={p} S={s} H={h} idx={idx}: got {a} vs {b}"
                        );
                    }
                    let stats = ParityStats::compare_f32(&ref_f32, &gathered).unwrap();
                    assert_eq!(stats.max_abs_diff, 0.0);
                    assert_eq!(stats.non_finite_count, 0);
                    assert!((stats.cosine_similarity - 1.0).abs() < 1e-12);

                    // BF16 bit-exact check
                    let qb_shards = shard_sequence(&plan, &q_bf16).unwrap();
                    let kb_shards = shard_sequence(&plan, &k_bf16).unwrap();
                    let vb_shards = shard_sequence(&plan, &v_bf16).unwrap();
                    let ob_shards = ulysses_attention_cpu_bf16(
                        &plan, &qb_shards, &kb_shards, &vb_shards, scale,
                    )
                    .unwrap();
                    let gathered_bf16 = gather_sequence(&plan, &ob_shards).unwrap();
                    assert_eq!(
                        gathered_bf16, ref_bf16,
                        "bf16 bit mismatch at P={p} S={s} H={h}"
                    );
                }
            }
        }
    }

    #[test]
    fn p2p_byte_accounting_is_balanced_and_exact() {
        for &p in &[1usize, 2, 4, 7, 8] {
            let plan = UlyssesPlan::new(p, 7777, 24, 128).unwrap();
            let sum_tx: usize = (0..p)
                .map(|r| plan.rank_attention_p2p_tx_bytes(r, 2))
                .sum();
            let sum_rx: usize = (0..p)
                .map(|r| plan.rank_attention_p2p_rx_bytes(r, 2))
                .sum();
            assert_eq!(sum_tx, sum_rx);
            assert_eq!(sum_tx, plan.total_attention_p2p_bytes(2));
            if p == 1 {
                assert_eq!(sum_tx, 0);
            } else {
                assert!(sum_tx > 0);
            }
        }

        // Exact closed-form check for balanced split: P=8, S=32768, H=24, D=128, BF16 (2B).
        // Each rank has S_r=4096, H_r=3.
        // Per rank TX = 4 * (4096) * (24 - 3) * 128 * 2 = 4 * 4096 * 21 * 256 = 88,080,384 bytes.
        let bal = UlyssesPlan::new(8, 32768, 24, 128).unwrap();
        for r in 0..8 {
            assert_eq!(bal.rank_attention_p2p_tx_bytes(r, 2), 88_080_384);
            assert_eq!(bal.rank_attention_p2p_rx_bytes(r, 2), 88_080_384);
        }
    }

    #[test]
    fn send_and_recv_slab_offsets_tile_exact_seq_shard() {
        let plan = UlyssesPlan::new(7, 4608, 32, 128).unwrap();
        for r in 0..7 {
            let send_offs = plan.send_slab_offsets_seq_to_heads(r, 2);
            let recv_offs = plan.recv_slab_offsets_heads_to_seq(r, 2);
            assert_eq!(send_offs, recv_offs);
            let last_end = send_offs[6] + plan.transfer_elems(r, 6) * 2;
            assert_eq!(last_end, plan.seq_shard_elems(r) * 2);
        }
    }

    #[test]
    fn unequal_length_ulysses_cross_attention_bit_exact_f32_and_bf16_all_world_sizes() {
        let world_sizes = [1usize, 2, 4, 7, 8];
        // LTX-2.5 AV cross-attention: video->audio (47x13), audio->video (13x47),
        // plus S_q < world_size edge case (5x19).
        let seq_pairs = [(47usize, 13usize), (13, 47), (5, 19)];
        let head_counts = [24usize, 32, 4];
        let head_dim = 16usize;
        let scale = 1.0 / (head_dim as f32).sqrt();

        for &(sq, skv) in &seq_pairs {
            for &h in &head_counts {
                let mut rng =
                    SplitMix64(0xCAFE_BABE ^ ((sq as u64) << 24) ^ ((skv as u64) << 8) ^ (h as u64));
                let q_f32: Vec<f32> = (0..(sq * h * head_dim))
                    .map(|_| rng.next_f32_sym() * 0.5)
                    .collect();
                let k_f32: Vec<f32> = (0..(skv * h * head_dim))
                    .map(|_| rng.next_f32_sym() * 0.5)
                    .collect();
                let v_f32: Vec<f32> = (0..(skv * h * head_dim))
                    .map(|_| rng.next_f32_sym() * 0.5)
                    .collect();

                let ref_f32 =
                    reference_cross_sdpa_f32(&q_f32, &k_f32, &v_f32, sq, skv, h, head_dim, scale)
                        .unwrap();

                let q_bf16: Vec<u16> = q_f32.iter().copied().map(f32_to_bf16).collect();
                let k_bf16: Vec<u16> = k_f32.iter().copied().map(f32_to_bf16).collect();
                let v_bf16: Vec<u16> = v_f32.iter().copied().map(f32_to_bf16).collect();
                let ref_bf16 = reference_cross_sdpa_bf16(
                    &q_bf16, &k_bf16, &v_bf16, sq, skv, h, head_dim, scale,
                )
                .unwrap();

                for &p in &world_sizes {
                    let cross = UlyssesCrossPlan::new(p, sq, skv, h, head_dim).unwrap();
                    assert!(!cross.is_equal_length());
                    assert_eq!(cross.head_counts(), cross.kv_plan().head_counts());

                    let q_shards = shard_sequence(cross.q_plan(), &q_f32).unwrap();
                    let k_shards = shard_sequence(cross.kv_plan(), &k_f32).unwrap();
                    let v_shards = shard_sequence(cross.kv_plan(), &v_f32).unwrap();
                    let out_shards = ulysses_cross_attention_cpu_f32(
                        &cross, &q_shards, &k_shards, &v_shards, scale,
                    )
                    .unwrap();
                    let gathered = gather_sequence(cross.q_plan(), &out_shards).unwrap();
                    assert_eq!(gathered.len(), ref_f32.len());
                    for (idx, (&a, &b)) in gathered.iter().zip(ref_f32.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "unequal f32 bit mismatch at P={p} Sq={sq} Skv={skv} H={h} idx={idx}"
                        );
                    }

                    let qb_shards = shard_sequence(cross.q_plan(), &q_bf16).unwrap();
                    let kb_shards = shard_sequence(cross.kv_plan(), &k_bf16).unwrap();
                    let vb_shards = shard_sequence(cross.kv_plan(), &v_bf16).unwrap();
                    let ob_shards = ulysses_cross_attention_cpu_bf16(
                        &cross, &qb_shards, &kb_shards, &vb_shards, scale,
                    )
                    .unwrap();
                    let gathered_bf16 = gather_sequence(cross.q_plan(), &ob_shards).unwrap();
                    assert_eq!(
                        gathered_bf16, ref_bf16,
                        "unequal bf16 bit mismatch at P={p} Sq={sq} Skv={skv} H={h}"
                    );
                }
            }
        }
    }

    #[test]
    fn pipelined_head_group_schedule_invariants_and_bit_exact_equivalence() {
        // 1. Auto-pipelining activates (>= 4 stages, 1-head warmup & 1-head tail) on flagship
        //    bandwidth-bound multi-GPU video geometries (MiniMax-H3 2x4090 and 4xH100).
        let h3_2x = UlyssesCrossPlan::new(2, 40_960, 40_960, 24, 128).unwrap();
        let pipe_2x = UlyssesPipelinePlan::auto(&h3_2x, 2);
        assert!(pipe_2x.is_pipelined());
        assert!(pipe_2x.num_stages() >= ULYSSES_PIPELINE_MIN_GROUPS);
        assert_eq!(pipe_2x.stages().first().unwrap().head_counts(), &[1, 1]);
        assert_eq!(pipe_2x.stages().last().unwrap().head_counts(), &[1, 1]);

        let h3_4x = UlyssesCrossPlan::new(4, 40_960, 40_960, 24, 128).unwrap();
        let pipe_4x = UlyssesPipelinePlan::auto(&h3_4x, 2);
        assert!(pipe_4x.is_pipelined());
        assert_eq!(pipe_4x.num_stages(), 4);
        assert_eq!(pipe_4x.stages().first().unwrap().head_counts(), &[1, 1, 1, 1]);
        assert_eq!(pipe_4x.stages().last().unwrap().head_counts(), &[1, 1, 1, 1]);

        // Small latency-bound shapes and ranks with < 4 heads stay single-stage.
        let tiny = UlyssesCrossPlan::new(2, 256, 256, 24, 128).unwrap();
        assert!(!UlyssesPipelinePlan::auto(&tiny, 2).is_pipelined());
        assert_eq!(UlyssesPipelinePlan::auto(&tiny, 2).num_stages(), 1);

        let few_heads = UlyssesCrossPlan::new(7, 40_960, 40_960, 24, 128).unwrap();
        // head_counts = [4, 4, 4, 3, 3, 3, 3], min = 3 < 4 -> single-stage.
        assert!(!UlyssesPipelinePlan::auto(&few_heads, 2).is_pipelined());

        // 2. Partition coverage + bit-exact pipelined CPU SDPA on both even and uneven head counts
        //    (including unequal-length seq_q != seq_kv!).
        let cases = [
            (2usize, 37usize, 37usize, 24usize, 4usize),
            (4, 37, 19, 24, 2),
            (7, 29, 17, 32, 1), // head_counts = [5,5,5,5,4,4,4] (uneven heads + unequal seqs!)
        ];
        let head_dim = 16usize;
        let scale = 1.0 / (head_dim as f32).sqrt();

        for (p, sq, skv, h, max_mid) in cases {
            let cross = UlyssesCrossPlan::new(p, sq, skv, h, head_dim).unwrap();
            let pipe = UlyssesPipelinePlan::with_max_group_heads(&cross, max_mid).unwrap();
            assert!(pipe.is_pipelined(), "expected >= 4 stages for P={p} H={h}");
            assert!(pipe.num_stages() >= ULYSSES_PIPELINE_MIN_GROUPS);

            // Verify exact contiguous disjoint head partition per rank and 1-head warmup/tail.
            for r in 0..p {
                assert_eq!(pipe.stages().first().unwrap().head_count(r), 1);
                assert_eq!(pipe.stages().last().unwrap().head_count(r), 1);
                let mut cursor = 0usize;
                for st in pipe.stages() {
                    assert_eq!(st.local_head_offset(r), cursor);
                    assert_eq!(st.global_head_offset(r), cross.head_offset(r) + cursor);
                    assert!(st.head_count(r) >= 1);
                    cursor += st.head_count(r);
                }
                assert_eq!(cursor, cross.head_count(r));
            }

            let mut rng = SplitMix64(0x1234_5678 ^ ((p as u64) << 16) ^ (sq as u64));
            let q_f32: Vec<f32> = (0..(sq * h * head_dim))
                .map(|_| rng.next_f32_sym() * 0.5)
                .collect();
            let k_f32: Vec<f32> = (0..(skv * h * head_dim))
                .map(|_| rng.next_f32_sym() * 0.5)
                .collect();
            let v_f32: Vec<f32> = (0..(skv * h * head_dim))
                .map(|_| rng.next_f32_sym() * 0.5)
                .collect();

            let ref_f32 =
                reference_cross_sdpa_f32(&q_f32, &k_f32, &v_f32, sq, skv, h, head_dim, scale)
                    .unwrap();
            let q_shards = shard_sequence(cross.q_plan(), &q_f32).unwrap();
            let k_shards = shard_sequence(cross.kv_plan(), &k_f32).unwrap();
            let v_shards = shard_sequence(cross.kv_plan(), &v_f32).unwrap();
            let out_shards = ulysses_cross_attention_pipelined_cpu_f32(
                &cross, &pipe, &q_shards, &k_shards, &v_shards, scale,
            )
            .unwrap();
            let gathered = gather_sequence(cross.q_plan(), &out_shards).unwrap();
            for (idx, (&a, &b)) in gathered.iter().zip(ref_f32.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "pipelined f32 bit mismatch at P={p} Sq={sq} Skv={skv} H={h} idx={idx}"
                );
            }
        }
    }
}
