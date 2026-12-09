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
    let expected = seq_len * num_heads * head_dim;
    if q.len() != expected || k.len() != expected || v.len() != expected {
        return Err(Error::Config(format!(
            "reference_sdpa_f32 shape mismatch: expected {expected} elements ([{seq_len}, {num_heads}, {head_dim}])"
        )));
    }
    let mut out = vec![0.0_f32; expected];
    if num_heads == 0 || seq_len == 0 {
        return Ok(out);
    }
    let eff_scale = if scale > 0.0 {
        scale
    } else {
        1.0 / (head_dim as f32).sqrt()
    };
    let row_stride = num_heads * head_dim;
    let mut scores = vec![0.0_f32; seq_len];

    for h in 0..num_heads {
        let h_off = h * head_dim;
        for sq in 0..seq_len {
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

    use super::UlyssesPlan;
    use crate::cuda_ffi::{CuDevicePtr, CudaBlockGraphRuntime, DeviceBuf, StrassenKernelOps};
    use crate::kernels::SmArch;
    use crate::nccl_ffi::{NcclDataType, NcclRankComm, NcclWorld};
    use crate::ops::{SdpaBackend, select_sdpa_backend};
    use crate::{Error, Result};

    /// Preallocated per-GPU staging and head-sharded buffers for zero-allocation Ulysses
    /// All-to-All + Flash SDPA execution on one rank's compute stream.
    pub struct UlyssesRankWorkspace {
        plan: UlyssesPlan,
        rank: usize,
        elem_bytes: usize,
        arch: Option<SmArch>,
        cudnn_avail: OnceLock<bool>,
        send_slab_offsets: Vec<usize>,
        recv_slab_offsets: Vec<usize>,
        /// Contiguous packed send staging buffer for `(Q, K, V)` forward All-to-All:
        /// 3 × `seq_counts[rank] * H * D * elem_bytes` (0 bytes when `world_size == 1`).
        send_qkv_buf: DeviceBuf,
        /// Contiguous receive staging buffer for `O` inverse All-to-All:
        /// `seq_counts[rank] * H * D * elem_bytes` (0 bytes when `world_size == 1`).
        recv_o_buf: DeviceBuf,
        /// Head-sharded Q, K, V, O tensors of shape `[S, H_rank, D]` each.
        q_heads: DeviceBuf,
        k_heads: DeviceBuf,
        v_heads: DeviceBuf,
        o_heads: DeviceBuf,
    }

    impl UlyssesRankWorkspace {
        /// Allocate all Ulysses scratch and head-sharded buffers for `rank` on `runtime`'s GPU.
        pub fn new(
            runtime: &CudaBlockGraphRuntime,
            plan: UlyssesPlan,
            rank: usize,
            elem_bytes: usize,
        ) -> Result<Self> {
            if rank >= plan.world_size() {
                return Err(Error::Config(format!(
                    "UlyssesRankWorkspace rank {rank} out of bounds for world_size {}",
                    plan.world_size()
                )));
            }
            if elem_bytes == 0 {
                return Err(Error::Config(
                    "UlyssesRankWorkspace requires elem_bytes >= 1".to_owned(),
                ));
            }

            let send_slab_offsets = plan.send_slab_offsets_seq_to_heads(rank, elem_bytes);
            let recv_slab_offsets = plan.recv_slab_offsets_heads_to_seq(rank, elem_bytes);

            let seq_bytes = plan.seq_shard_elems(rank) * elem_bytes;
            let head_bytes = plan.head_shard_elems(rank) * elem_bytes;

            // Single-GPU mode skips NCCL staging completely.
            let staging_seq_bytes = if plan.world_size() > 1 { seq_bytes } else { 0 };

            let send_qkv_buf = runtime.alloc_buf(staging_seq_bytes * 3)?;
            let recv_o_buf = runtime.alloc_buf(staging_seq_bytes)?;
            let q_heads = runtime.alloc_buf(head_bytes)?;
            let k_heads = runtime.alloc_buf(head_bytes)?;
            let v_heads = runtime.alloc_buf(head_bytes)?;
            let o_heads = runtime.alloc_buf(head_bytes)?;
            let arch = runtime.sm_code().ok().and_then(SmArch::from_sm_code);

            Ok(Self {
                plan,
                rank,
                elem_bytes,
                arch,
                cudnn_avail: OnceLock::new(),
                send_slab_offsets,
                recv_slab_offsets,
                send_qkv_buf,
                recv_o_buf,
                q_heads,
                k_heads,
                v_heads,
                o_heads,
            })
        }

        #[inline]
        pub fn plan(&self) -> &UlyssesPlan {
            &self.plan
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

        /// Pack one `[S_r, H, D]` tensor into `send_base` (for `peer != rank`) and directly into
        /// `out_heads` (for `peer == rank`) using async `cuMemcpy2DAsync_v2` on `compute_stream`.
        fn pack_seq_to_heads_tensor(
            &self,
            runtime: &CudaBlockGraphRuntime,
            in_seq: CuDevicePtr,
            send_base: CuDevicePtr,
            out_heads: CuDevicePtr,
        ) -> Result<()> {
            let s_r = self.plan.seq_count(self.rank);
            if s_r == 0 {
                return Ok(());
            }
            let h_total = self.plan.num_heads();
            let d = self.plan.head_dim();
            let src_pitch = h_total * d * self.elem_bytes;

            for dst in 0..self.plan.world_size() {
                let h_dst = self.plan.head_count(dst);
                if h_dst == 0 {
                    continue;
                }
                let width_bytes = h_dst * d * self.elem_bytes;
                let src_x_bytes = self.plan.head_offset(dst) * d * self.elem_bytes;
                let dst_ptr = if dst == self.rank {
                    let self_off = self.plan.seq_offset(self.rank) * width_bytes;
                    out_heads + self_off as u64
                } else {
                    send_base + self.send_slab_offsets[dst] as u64
                };
                runtime.memcpy_2d_dtod_on_compute(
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

        /// Forward variable-size All-to-All for a single tensor:
        /// `[S_r, H, D]` (`in_seq`) -> `[S, H_r, D]` (`out_heads`).
        pub fn all_to_all_seq_to_heads(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: Option<&NcclRankComm<'_>>,
            in_seq: CuDevicePtr,
            out_heads: CuDevicePtr,
        ) -> Result<()> {
            if self.plan.world_size() == 1 {
                let bytes = self.plan.seq_shard_elems(0) * self.elem_bytes;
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
            let send_base = self.send_qkv_buf.ptr();
            self.pack_seq_to_heads_tensor(runtime, in_seq, send_base, out_heads)?;

            let stream = runtime.compute_stream_handle();
            let h_r = self.plan.head_count(self.rank);
            let d = self.plan.head_dim();
            comm.group(|c| {
                for peer in 0..self.plan.world_size() {
                    if peer == self.rank {
                        continue;
                    }
                    let send_bytes = self.plan.transfer_elems(self.rank, peer) * self.elem_bytes;
                    if send_bytes > 0 {
                        c.send(
                            send_base + self.send_slab_offsets[peer] as u64,
                            send_bytes,
                            NcclDataType::Uint8,
                            peer,
                            stream,
                        )?;
                    }
                    let recv_bytes = self.plan.transfer_elems(peer, self.rank) * self.elem_bytes;
                    if recv_bytes > 0 {
                        let dst_off = self.plan.seq_offset(peer) * h_r * d * self.elem_bytes;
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
        /// `ncclGroupStart`..`ncclGroupEnd` launch, landing directly in `self.q_heads`,
        /// `self.k_heads`, `self.v_heads` (`[S, H_r, D]`) with zero receive unpack!
        pub fn all_to_all_qkv_seq_to_heads(
            &self,
            runtime: &CudaBlockGraphRuntime,
            comm: Option<&NcclRankComm<'_>>,
            q_seq: CuDevicePtr,
            k_seq: CuDevicePtr,
            v_seq: CuDevicePtr,
        ) -> Result<()> {
            if self.plan.world_size() == 1 {
                let bytes = self.plan.seq_shard_elems(0) * self.elem_bytes;
                runtime.dtod_on_compute(self.q_heads.ptr(), q_seq, bytes)?;
                runtime.dtod_on_compute(self.k_heads.ptr(), k_seq, bytes)?;
                runtime.dtod_on_compute(self.v_heads.ptr(), v_seq, bytes)?;
                return Ok(());
            }
            let comm = comm.ok_or_else(|| {
                Error::Config(
                    "NcclRankComm is required for all_to_all_qkv_seq_to_heads when world_size > 1"
                        .to_owned(),
                )
            })?;

            let single_bytes = self.plan.seq_shard_elems(self.rank) * self.elem_bytes;
            let send_bases = [
                self.send_qkv_buf.ptr(),
                self.send_qkv_buf.ptr_at(single_bytes)?,
                self.send_qkv_buf.ptr_at(single_bytes * 2)?,
            ];
            let inputs = [q_seq, k_seq, v_seq];
            let outputs = [self.q_heads.ptr(), self.k_heads.ptr(), self.v_heads.ptr()];

            for idx in 0..3 {
                self.pack_seq_to_heads_tensor(runtime, inputs[idx], send_bases[idx], outputs[idx])?;
            }

            let stream = runtime.compute_stream_handle();
            let h_r = self.plan.head_count(self.rank);
            let d = self.plan.head_dim();
            comm.group(|c| {
                for idx in 0..3 {
                    for peer in 0..self.plan.world_size() {
                        if peer == self.rank {
                            continue;
                        }
                        let send_bytes =
                            self.plan.transfer_elems(self.rank, peer) * self.elem_bytes;
                        if send_bytes > 0 {
                            c.send(
                                send_bases[idx] + self.send_slab_offsets[peer] as u64,
                                send_bytes,
                                NcclDataType::Uint8,
                                peer,
                                stream,
                            )?;
                        }
                        let recv_bytes =
                            self.plan.transfer_elems(peer, self.rank) * self.elem_bytes;
                        if recv_bytes > 0 {
                            let dst_off = self.plan.seq_offset(peer) * h_r * d * self.elem_bytes;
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

        /// Inverse variable-size All-to-All: `[S, H_r, D]` (`in_heads`) -> `[S_r, H, D]` (`out_seq`).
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
            if self.plan.world_size() == 1 {
                let bytes = self.plan.seq_shard_elems(0) * self.elem_bytes;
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

            let stream = runtime.compute_stream_handle();
            let h_r = self.plan.head_count(self.rank);
            let d = self.plan.head_dim();
            let recv_base = self.recv_o_buf.ptr();

            comm.group(|c| {
                for peer in 0..self.plan.world_size() {
                    if peer == self.rank {
                        continue;
                    }
                    let send_bytes = self.plan.transfer_elems(peer, self.rank) * self.elem_bytes;
                    if send_bytes > 0 {
                        let src_off = self.plan.seq_offset(peer) * h_r * d * self.elem_bytes;
                        c.send(
                            in_heads + src_off as u64,
                            send_bytes,
                            NcclDataType::Uint8,
                            peer,
                            stream,
                        )?;
                    }
                    let recv_bytes = self.plan.transfer_elems(self.rank, peer) * self.elem_bytes;
                    if recv_bytes > 0 {
                        c.recv(
                            recv_base + self.recv_slab_offsets[peer] as u64,
                            recv_bytes,
                            NcclDataType::Uint8,
                            peer,
                            stream,
                        )?;
                    }
                }
                Ok(())
            })?;

            let s_r = self.plan.seq_count(self.rank);
            if s_r == 0 {
                return Ok(());
            }
            let dst_pitch = self.plan.num_heads() * d * self.elem_bytes;
            for src in 0..self.plan.world_size() {
                let h_src = self.plan.head_count(src);
                if h_src == 0 {
                    continue;
                }
                let width_bytes = h_src * d * self.elem_bytes;
                let dst_x_bytes = self.plan.head_offset(src) * d * self.elem_bytes;
                let src_ptr = if src == self.rank {
                    let self_off = self.plan.seq_offset(self.rank) * width_bytes;
                    in_heads + self_off as u64
                } else {
                    recv_base + self.recv_slab_offsets[src] as u64
                };
                runtime.memcpy_2d_dtod_on_compute(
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

        #[inline]
        fn use_cudnn_sdpa(&self, kernels: &StrassenKernelOps) -> bool {
            let cudnn_avail = *self
                .cudnn_avail
                .get_or_init(|| kernels.cudnn_sdpa_available());
            self.arch.is_some_and(|arch| {
                select_sdpa_backend(arch, self.plan.head_dim(), cudnn_avail)
                    == SdpaBackend::Cudnn9Flash
            })
        }

        /// Pre-build and cache the cuDNN 9 SDPA execution plan for this rank's local head shard
        /// outside CUDA Graph capture when cuDNN 9 is preferred for `(arch, head_dim)`.
        pub fn prepare_cudnn_sdpa_bf16(&self, kernels: &StrassenKernelOps) {
            let h_local = if self.plan.world_size() == 1 {
                self.plan.num_heads()
            } else {
                self.plan.head_count(self.rank)
            };
            if h_local == 0 || !self.use_cudnn_sdpa(kernels) {
                return;
            }
            let head_dim = self.plan.head_dim();
            if let (Ok(seq), Ok(heads), Ok(hd)) = (
                i32::try_from(self.plan.seq_len()),
                i32::try_from(h_local),
                i32::try_from(head_dim),
            ) {
                let stride = (h_local * head_dim) as i64;
                let _ = kernels.cudnn_sdpa_prepare(
                    1, heads, seq, seq, hd, stride, stride, stride, stride,
                );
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
            let seq = i32::try_from(self.plan.seq_len())
                .map_err(|_| Error::Config("seq_len overflows i32".to_owned()))?;
            let heads = i32::try_from(heads_usize)
                .map_err(|_| Error::Config("head_count overflows i32".to_owned()))?;
            let head_dim_usize = self.plan.head_dim();
            let head_dim = i32::try_from(head_dim_usize)
                .map_err(|_| Error::Config("head_dim overflows i32".to_owned()))?;
            let stride = (heads_usize * head_dim_usize) as i64;
            let stream = runtime.compute_stream_handle();
            if self.use_cudnn_sdpa(kernels) {
                return kernels.cudnn_sdpa_bf16(
                    q, k, v, out, 1, heads, seq, seq, head_dim, stride, stride, stride, stride,
                    scale, stream,
                );
            }
            kernels.flash_sdpa_bf16(
                q, k, v, out, 1, heads, seq, seq, head_dim, stride, stride, stride, stride, scale,
                stream,
            )
        }

        /// Run local BF16 Flash SDPA (preferring cuDNN 9 on Hopper/Blackwell when available, with
        /// safe fallback to `strassen_flash_sdpa_bf16`) on this rank's owned heads `[1, S, H_r, D]`.
        /// No-op if `head_count(rank) == 0` (e.g. `world_size > num_heads`).
        pub fn flash_sdpa_local_bf16(
            &self,
            runtime: &CudaBlockGraphRuntime,
            kernels: &StrassenKernelOps,
            scale: f32,
        ) -> Result<()> {
            let h_r = self.plan.head_count(self.rank);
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

        /// Full Ulysses BF16 Flash Attention step on this rank:
        /// `all_to_all_qkv_seq_to_heads` -> local cuDNN 9 / Flash SDPA -> `all_to_all_heads_to_seq`.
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
            if self.plan.world_size() == 1 {
                // Direct zero-copy SDPA on 1 GPU without copying through staging buffers.
                return self.dispatch_sdpa_bf16(
                    runtime,
                    kernels,
                    q_seq,
                    k_seq,
                    v_seq,
                    o_seq,
                    self.plan.num_heads(),
                    scale,
                );
            }
            self.all_to_all_qkv_seq_to_heads(runtime, comm, q_seq, k_seq, v_seq)?;
            self.flash_sdpa_local_bf16(runtime, kernels, scale)?;
            self.all_to_all_heads_to_seq(runtime, comm, self.o_heads.ptr(), o_seq)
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

        let rank_outputs: Vec<Result<Vec<u8>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(devices.len());
            for (rank, &dev) in devices.iter().enumerate() {
                let plan_ref = &plan;
                let kernels_ref = &kernels;
                let nccl_ref = nccl_world.as_ref();
                let start = plan.seq_offset(rank) * row_bytes;
                let len = plan.seq_count(rank) * row_bytes;
                let q_slice = &q_bf16[start..start + len];
                let k_slice = &k_bf16[start..start + len];
                let v_slice = &v_bf16[start..start + len];

                handles.push(scope.spawn(move || -> Result<Vec<u8>> {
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
}
