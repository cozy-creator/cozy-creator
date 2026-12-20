//! Sequence sharding ([`SequenceShard`]) and reusable multi-GPU Ulysses All-to-All scratch
//! buffers ([`UlyssesScratch`]) for `strassen::dist`.

#![forbid(unsafe_code)]

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::internal::dist::UlyssesCrossPlan;
#[cfg(feature = "cuda")]
use crate::internal::dist::UlyssesPlan;
use crate::v1::ctx::StepCtx;
#[cfg(feature = "cuda")]
use crate::v1::nn::ops::contiguous;
use crate::v1::nn::ops::{cat, copy_into};
use crate::v1::nn::rope::RopeTable;
use crate::v1::tensor::{DType, IntoShape, Layout, Tensor};
use crate::{Error, Result};

/// Balanced per-rank sequence shard descriptor matching [`crate::dist::UlyssesPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SequenceShard {
    pub world_size: usize,
    pub rank: usize,
    pub full_seq_len: usize,
    pub local_start: usize,
    pub local_len: usize,
    pub pad_tokens: usize,
}

impl SequenceShard {
    pub fn from_ctx(ctx: &StepCtx, full_seq_len: usize) -> Self {
        Self::new(ctx.world_size(), ctx.rank(), full_seq_len)
    }

    pub fn new(world_size: usize, rank: usize, full_seq_len: usize) -> Self {
        Self::try_new(world_size, rank, full_seq_len).expect("SequenceShard requires world_size >= 1 and rank < world_size")
    }

    pub fn try_new(world_size: usize, rank: usize, full_seq_len: usize) -> Result<Self> {
        if world_size == 0 || rank >= world_size {
            return Err(Error::Config(format!("invalid SequenceShard rank={rank} for world_size={world_size}")));
        }
        let (base, rem) = (full_seq_len / world_size, full_seq_len % world_size);
        let local_len = base + usize::from(rank < rem);
        let local_start = rank * base + rank.min(rem);
        let pad_tokens = full_seq_len.div_ceil(world_size).saturating_sub(local_len);
        Ok(Self { world_size, rank, full_seq_len, local_start, local_len, pad_tokens })
    }

    #[inline] pub const fn is_sharded(&self) -> bool { self.world_size > 1 }
    #[inline] pub const fn local_range(&self) -> Range<usize> { self.local_start..(self.local_start + self.local_len) }
    #[inline] pub const fn padded_local_len(&self) -> usize { self.local_len + self.pad_tokens }
    #[inline] fn default_seq_axis(t: &Tensor) -> usize { if t.ndim() == 4 { 1 } else { 0 } }

    /// Exact unpadded token count owned by every rank `0..world_size` (`sum == full_seq_len`).
    pub fn rank_counts(&self) -> Vec<usize> {
        let (base, rem) = (self.full_seq_len / self.world_size, self.full_seq_len % self.world_size);
        (0..self.world_size).map(|r| base + usize::from(r < rem)).collect()
    }

    /// Shard `full_x` onto this rank's slice (`axis 1` for 4D, `axis 0` otherwise; zero-copy).
    pub fn shard_tensor(&self, ctx: &StepCtx, full_x: &Tensor) -> Result<Tensor> {
        self.shard_tensor_dim(ctx, full_x, Self::default_seq_axis(full_x))
    }

    /// Shard `full_x` along explicit `seq_axis` (zero-copy view).
    pub fn shard_tensor_dim(&self, _ctx: &StepCtx, full_x: &Tensor, seq_axis: usize) -> Result<Tensor> {
        full_x.validate_live()?;
        if seq_axis >= full_x.ndim() || full_x.dim(seq_axis as isize)? != self.full_seq_len {
            return Err(Error::Config(format!("shard_tensor_dim {:?} axis {seq_axis} != {}", full_x.shape(), self.full_seq_len)));
        }
        if !self.is_sharded() { Ok(full_x.clone()) } else { full_x.narrow(seq_axis as isize, self.local_start, self.local_len) }
    }

    /// Shard `full_x` and zero-pad trailing `pad_tokens` to uniform `padded_local_len()`.
    pub fn shard_tensor_padded(&self, ctx: &StepCtx, full_x: &Tensor) -> Result<Tensor> {
        let axis = Self::default_seq_axis(full_x);
        let local = self.shard_tensor_dim(ctx, full_x, axis)?;
        self.pad_local(ctx, &local, axis)
    }

    /// Append `self.pad_tokens` zero rows along `seq_axis` (zero-copy when `pad_tokens == 0`).
    pub fn pad_local(&self, ctx: &StepCtx, local_x: &Tensor, seq_axis: usize) -> Result<Tensor> {
        local_x.validate_live()?;
        if local_x.dim(seq_axis as isize)? != self.local_len {
            return Err(Error::Config(format!("pad_local dim[{seq_axis}] != local_len ({})", self.local_len)));
        }
        if self.pad_tokens == 0 { return Ok(local_x.clone()); }
        let mut pad_shape = local_x.dim_vec();
        pad_shape.as_mut_slice()[seq_axis] = self.pad_tokens;
        let zeros = alloc_zeroed_scratch(ctx, pad_shape, local_x.dtype())?;
        if self.local_len == 0 { Ok(zeros) } else { cat(ctx, &[local_x, &zeros], seq_axis as isize) }
    }

    /// Strip trailing `pad_tokens` from a padded local shard along `seq_axis` (zero-copy).
    pub fn unpad_local(&self, local_x: &Tensor, seq_axis: usize) -> Result<Tensor> {
        local_x.validate_live()?;
        let len = local_x.dim(seq_axis as isize)?;
        if len == self.local_len { Ok(local_x.clone()) }
        else if len == self.padded_local_len() { local_x.narrow(seq_axis as isize, 0, self.local_len) }
        else { Err(Error::Config(format!("unpad_local dim[{seq_axis}] ({len}) != {} or {}", self.local_len, self.padded_local_len()))) }
    }

    /// Gather this rank's local shard (unpadded or padded) into `[..., full_seq_len, ...]`.
    pub fn gather_tensor(&self, ctx: &StepCtx, local_x: &Tensor) -> Result<Tensor> {
        self.gather_tensor_dim(ctx, local_x, Self::default_seq_axis(local_x))
    }

    /// Gather along explicit `seq_axis` via `ctx`'s process group (unpadding if padded).
    pub fn gather_tensor_dim(&self, ctx: &StepCtx, local_x: &Tensor, seq_axis: usize) -> Result<Tensor> {
        local_x.validate_live()?;
        if seq_axis >= local_x.ndim() { return Err(Error::Config(format!("gather_tensor_dim axis {seq_axis} out of bounds"))); }
        if !self.is_sharded() {
            if local_x.dim(seq_axis as isize)? != self.full_seq_len {
                return Err(Error::Config(format!("gather_tensor_dim dim[{seq_axis}] != {}", self.full_seq_len)));
            }
            return Ok(local_x.clone());
        }
        if ctx.world_size() != self.world_size || ctx.rank() != self.rank {
            return Err(Error::Config(format!("SequenceShard ({},{}) != StepCtx ({},{})", self.world_size, self.rank, ctx.world_size(), ctx.rank())));
        }
        let unpadded = self.unpad_local(local_x, seq_axis)?;
        if self.full_seq_len.is_multiple_of(self.world_size) && seq_axis == Self::default_seq_axis(&unpadded) {
            return ctx.gather_sequence(&unpadded);
        }
        ctx.all_gather_sequence_ragged_dim(&unpadded, seq_axis, &self.rank_counts())
    }

    /// Zero-copy RoPE `(cos, sin)` slicing along sequence axis `0` for this rank's `local_range()`.
    pub fn slice_rope(&self, full_cos: &Tensor, full_sin: &Tensor) -> Result<(Tensor, Tensor)> {
        full_cos.validate_live()?; full_sin.validate_live()?;
        if full_cos.shape() != full_sin.shape() || full_cos.dim(0)? != self.full_seq_len {
            return Err(Error::Config(format!("slice_rope mismatch: {:?}/{:?} vs {}", full_cos.shape(), full_sin.shape(), self.full_seq_len)));
        }
        if !self.is_sharded() { Ok((full_cos.clone(), full_sin.clone())) }
        else { Ok((full_cos.narrow(0, self.local_start, self.local_len)?, full_sin.narrow(0, self.local_start, self.local_len)?)) }
    }

    /// Zero-copy slice of a [`RopeTable`] to this rank's `local_range()`.
    pub fn slice_rope_table(&self, full_rope: &RopeTable) -> Result<RopeTable> {
        if full_rope.seq_len() != self.full_seq_len {
            return Err(Error::Config(format!("slice_rope_table seq_len {} != {}", full_rope.seq_len(), self.full_seq_len)));
        }
        if !self.is_sharded() { Ok(full_rope.clone()) } else { full_rope.slice(self.local_range()) }
    }

    /// Pure-CPU multi-rank gather + unpad helper for offline simulation tests.
    pub fn gather_shards_cpu(ctx: &StepCtx, shards: &[&Tensor], full_seq_len: usize, seq_axis: usize) -> Result<Tensor> {
        if shards.is_empty() { return Err(Error::Config("gather_shards_cpu requires >= 1 shard".into())); }
        let mut unpadded = Vec::with_capacity(shards.len());
        for (rank, &s) in shards.iter().enumerate() {
            let desc = Self::try_new(shards.len(), rank, full_seq_len)?;
            let u = desc.unpad_local(s, seq_axis)?;
            if desc.local_len > 0 { unpadded.push(u); }
        }
        if unpadded.is_empty() {
            let mut shape = shards[0].dim_vec();
            shape.as_mut_slice()[seq_axis] = 0;
            return ctx.alloc(shape, shards[0].dtype());
        }
        let refs: Vec<&Tensor> = unpadded.iter().collect();
        cat(ctx, &refs, seq_axis as isize)
    }
}

/// Reusable fixed-VA (persistent) or scoped All-to-All buffer holder for multi-GPU Ulysses
/// attention (replaces per-model fixed-VA buffer structs such as `UlyssesAttnBuffers`).
#[derive(Debug, Clone)]
pub struct UlyssesScratch {
    q_seq: Option<Tensor>,
    k_seq: Option<Tensor>,
    v_seq: Option<Tensor>,
    out_seq: Option<Tensor>,
    live_step: Arc<AtomicUsize>,
}

impl Default for UlyssesScratch {
    fn default() -> Self { Self::scoped() }
}

impl UlyssesScratch {
    pub fn scoped() -> Self {
        Self { q_seq: None, k_seq: None, v_seq: None, out_seq: None, live_step: Arc::new(AtomicUsize::new(0)) }
    }

    pub fn persistent(ctx: &StepCtx, local_seq: usize, heads: usize, head_dim: usize, dtype: DType) -> Result<Self> {
        Self::persistent_cross(ctx, local_seq, local_seq, heads, head_dim, dtype)
    }

    pub fn persistent_cross(ctx: &StepCtx, local_seq_q: usize, local_seq_kv: usize, heads: usize, head_dim: usize, dtype: DType) -> Result<Self> {
        Ok(Self {
            q_seq: Some(ctx.alloc_persistent([1, local_seq_q, heads, head_dim], dtype)?.with_layout(Layout::Bshd)),
            k_seq: Some(ctx.alloc_persistent([1, local_seq_kv, heads, head_dim], dtype)?.with_layout(Layout::Bshd)),
            v_seq: Some(ctx.alloc_persistent([1, local_seq_kv, heads, head_dim], dtype)?.with_layout(Layout::Bshd)),
            out_seq: Some(ctx.alloc_persistent([1, local_seq_q, heads, head_dim], dtype)?.with_layout(Layout::Bshd)),
            live_step: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub fn persistent_if_distributed(ctx: &StepCtx, local_seq: usize, heads: usize, head_dim: usize, dtype: DType) -> Result<Option<Self>> {
        if ctx.world_size() > 1 && local_seq > 0 { Ok(Some(Self::persistent(ctx, local_seq, heads, head_dim, dtype)?)) } else { Ok(None) }
    }

    #[inline] pub fn is_persistent(&self) -> bool { self.q_seq.is_some() }
    #[inline] pub fn q_buf(&self) -> Option<&Tensor> { self.q_seq.as_ref() }
    #[inline] pub fn k_buf(&self) -> Option<&Tensor> { self.k_seq.as_ref() }
    #[inline] pub fn v_buf(&self) -> Option<&Tensor> { self.v_seq.as_ref() }
    #[inline] pub fn out_buf(&self) -> Option<&Tensor> { self.out_seq.as_ref() }
    #[inline] pub fn set_live_step(&self, step_idx: usize) { self.live_step.store(step_idx, Ordering::Release); }
    #[inline] pub fn live_step(&self) -> usize { self.live_step.load(Ordering::Acquire) }
    #[inline] pub fn live_step_handle(&self) -> Arc<AtomicUsize> { Arc::clone(&self.live_step) }

    /// Forward Ulysses All-to-All (`[1, s_q_r, H, D]` -> `[1, S_q, H_r, D]`, zero-copy for `P == 1`).
    pub fn all_to_all_qkv(
        &self, ctx: &StepCtx, q: &Tensor, k: &Tensor, v: &Tensor, global_seq_q: usize, global_seq_kv: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        q.validate_live()?; k.validate_live()?; v.validate_live()?;
        if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 {
            return Err(Error::Config(format!("all_to_all_qkv expects 4D tensors, got {:?}/{:?}/{:?}", q.shape(), k.shape(), v.shape())));
        }
        let (b, s_q, h, d, s_k) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?, k.dim(1)?);
        if k.shape() != [b, s_k, h, d] || v.shape() != [b, s_k, h, d] || q.dtype() != k.dtype() || q.dtype() != v.dtype() {
            return Err(Error::Config(format!("all_to_all_qkv mismatch: q={:?}, k={:?}, v={:?}", q.shape(), k.shape(), v.shape())));
        }
        let Some(pg) = ctx.dist().filter(|pg| pg.is_distributed()) else { return Ok((q.clone(), k.clone(), v.clone())); };
        if b != 1 { return Err(Error::Unsupported(format!("all_to_all_qkv requires batch=1 (got {b})"))); }
        if ctx.is_capturing() { return Err(Error::Schedule("all_to_all_qkv cannot run inside CUDA graph capture; wrap in ctx.no_graph(...)".into())); }
        let plan = pg.ulysses_cross_plan(global_seq_q, global_seq_kv, h, d)?;
        let rank = pg.rank();
        if plan.q_seq_count(rank) != s_q || plan.kv_seq_count(rank) != s_k {
            return Err(Error::Config(format!("all_to_all_qkv rank {rank} seqs ({s_q},{s_k}) != ({},{})", plan.q_seq_count(rank), plan.kv_seq_count(rank))));
        }
        let h_r = plan.head_count(rank);
        let q_h = ctx.alloc([1, global_seq_q, h_r, d], q.dtype())?.with_layout(Layout::Bshd);
        let k_h = ctx.alloc([1, global_seq_kv, h_r, d], k.dtype())?.with_layout(Layout::Bshd);
        let v_h = ctx.alloc([1, global_seq_kv, h_r, d], v.dtype())?.with_layout(Layout::Bshd);
        let _verify = ctx.enter_verified_op("ulysses_all_to_all_qkv", &[&q_h, &k_h, &v_h]);
        if record_ulysses_dry_run(ctx, &plan, q.dtype(), "ulysses_all_to_all_qkv", &[q, k, v], &[&q_h, &k_h, &v_h],
            format!("ulysses_qkv:sq={global_seq_q},sk={global_seq_kv},h={h},hl={h_r},d={d}")) {
            return Ok((q_h, k_h, v_h));
        }
        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            cuda_all_to_all_seq_to_heads(ctx, pg, plan.q_plan(), q, &q_h)?;
            cuda_all_to_all_seq_to_heads(ctx, pg, plan.kv_plan(), k, &k_h)?;
            cuda_all_to_all_seq_to_heads(ctx, pg, plan.kv_plan(), v, &v_h)?;
            return Ok((q_h, k_h, v_h));
        }
        Err(Error::Unsupported(format!("all_to_all_qkv with world_size={} requires CUDA NCCL or DryRun", pg.world_size())))
    }

    /// Inverse Ulysses All-to-All (`[1, S_q, H_r, D]` -> `[1, s_q_r, H, D]`), reusing persistent `out_buf()`.
    pub fn all_to_all_out(&self, ctx: &StepCtx, o_heads: &Tensor, global_seq_q: usize, num_heads: usize) -> Result<Tensor> {
        o_heads.validate_live()?;
        let Some(pg) = ctx.dist().filter(|pg| pg.is_distributed()) else { return Ok(o_heads.clone()); };
        let d = o_heads.dim(3)?;
        let expected = [1, pg.ulysses_plan(global_seq_q, num_heads, d)?.seq_count(pg.rank()), num_heads, d];
        let mut out = match self.out_seq.as_ref() {
            Some(p) if p.shape() == expected && p.dtype() == o_heads.dtype() => p.clone(),
            _ => ctx.alloc(expected, o_heads.dtype())?.with_layout(Layout::Bshd),
        };
        self.all_to_all_out_into(ctx, o_heads, global_seq_q, num_heads, &mut out)?;
        Ok(out)
    }

    /// Inverse Ulysses All-to-All writing directly into caller-provided `out` (`[1, s_q_r, H, D]`).
    pub fn all_to_all_out_into(&self, ctx: &StepCtx, o_heads: &Tensor, global_seq_q: usize, num_heads: usize, out: &mut Tensor) -> Result<()> {
        o_heads.validate_live()?; out.validate_live()?;
        if o_heads.ndim() != 4 || out.ndim() != 4 {
            return Err(Error::Config(format!("all_to_all_out expects 4D tensors, got {:?}/{:?}", o_heads.shape(), out.shape())));
        }
        let Some(pg) = ctx.dist().filter(|pg| pg.is_distributed()) else { return copy_into(ctx, o_heads, out); };
        if ctx.is_capturing() { return Err(Error::Schedule("all_to_all_out cannot run inside CUDA graph capture; wrap in ctx.no_graph(...)".into())); }
        let (b, s_q, h_r, d) = (o_heads.dim(0)?, o_heads.dim(1)?, o_heads.dim(2)?, o_heads.dim(3)?);
        let plan = pg.ulysses_plan(global_seq_q, num_heads, d)?;
        let (rank, s_r) = (pg.rank(), plan.seq_count(pg.rank()));
        if b != 1 || s_q != global_seq_q || h_r != plan.head_count(rank) || out.shape() != [1, s_r, num_heads, d] || out.dtype() != o_heads.dtype() {
            return Err(Error::Config(format!("all_to_all_out mismatch: o_heads={:?}, out={:?}", o_heads.shape(), out.shape())));
        }
        let _verify = ctx.enter_verified_op("ulysses_all_to_all_out", &[out]);
        let cross = UlyssesCrossPlan::equal(plan);
        if record_ulysses_dry_run(ctx, &cross, o_heads.dtype(), "ulysses_all_to_all_out", &[o_heads], &[out],
            format!("ulysses_out:sq={global_seq_q},sr={s_r},h={num_heads},hl={h_r},d={d}")) {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            return cuda_all_to_all_heads_to_seq(ctx, pg, cross.q_plan(), o_heads, out);
        }
        Err(Error::Unsupported(format!("all_to_all_out with world_size={} requires CUDA NCCL or DryRun", pg.world_size())))
    }
}

fn record_ulysses_dry_run(
    ctx: &StepCtx, plan: &UlyssesCrossPlan, dtype: DType, op: &str, inputs: &[&Tensor], outputs: &[&Tensor], tag: String,
) -> bool {
    if !ctx.engine().is_dry_run() { return false; }
    let eb = dtype.byte_size();
    let per_rank: Vec<u64> = (0..plan.world_size()).map(|r| crate::v1::engine::ulysses_rank_workspace_bytes(plan, r, eb)).collect();
    ctx.engine().dry_run_record_collective_per_rank(&per_rank);
    ctx.record_dry_run_op(op, inputs, outputs, Some(tag));
    true
}

fn alloc_zeroed_scratch(ctx: &StepCtx, shape: impl IntoShape, dtype: DType) -> Result<Tensor> {
    let t = ctx.alloc(shape, dtype)?;
    if t.byte_len() == 0 { return Ok(t); }
    let _verify = ctx.enter_verified_op("zero_fill", &[&t]);
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        cuda.memset_d8_async(cuda.resolve_va(&t)?, 0, t.byte_len())?;
        return Ok(t);
    }
    if ctx.record_dry_run_op("zero_fill", &[], &[&t], None) { return Ok(t); }
    ctx.engine().upload_into_tensor_bytes(&t, &vec![0u8; t.byte_len()])?;
    Ok(t)
}

#[cfg(feature = "cuda")]
fn cuda_all_to_all_seq_to_heads(ctx: &StepCtx, pg: &crate::v1::engine::ProcessGroup, plan: &UlyssesPlan, src: &Tensor, dst: &Tensor) -> Result<()> {
    let cuda = ctx.engine().cuda_inner()?;
    let (p, rank, eb) = (plan.world_size(), pg.rank(), src.dtype().byte_size());
    for dst_rank in 0..p {
        let h_dst = plan.head_count(dst_rank);
        if h_dst == 0 { continue; }
        let rank_bytes: Vec<usize> = (0..p).map(|r| plan.transfer_elems(r, dst_rank) * eb).collect();
        ctx.scope(|sc| {
            let packed = if rank_bytes[rank] > 0 { Some(contiguous(sc, &src.narrow(2, plan.head_offset(dst_rank), h_dst)?)?) } else { None };
            let send_va = match packed.as_ref() { Some(t) => Some(cuda.resolve_va(t)?), None => None };
            let recv_va = if rank == dst_rank && dst.byte_len() > 0 { Some(cuda.resolve_va(dst)?) } else { None };
            pg.gather_bytes_ragged(ctx.engine(), send_va, rank_bytes[rank], &rank_bytes, recv_va, dst_rank)
        })?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_all_to_all_heads_to_seq(ctx: &StepCtx, pg: &crate::v1::engine::ProcessGroup, plan: &UlyssesPlan, o_heads: &Tensor, out_seq: &mut Tensor) -> Result<()> {
    let cuda = ctx.engine().cuda_inner()?;
    let (p, rank, eb, d, h_total) = (plan.world_size(), pg.rank(), o_heads.dtype().byte_size(), plan.head_dim(), plan.num_heads());
    let o_c = contiguous(ctx, o_heads)?;
    let (out_target, needs_copy) = if out_seq.is_contiguous() { (out_seq.clone(), false) } else { (ctx.alloc(out_seq.dim_vec(), out_seq.dtype())?, true) };
    for dst_rank in 0..p {
        let s_dst = plan.seq_count(dst_rank);
        if s_dst == 0 { continue; }
        let rank_bytes: Vec<usize> = (0..p).map(|sr| plan.transfer_elems(dst_rank, sr) * eb).collect();
        ctx.scope(|sc| {
            let recv_packed = if rank == dst_rank { Some(sc.alloc([s_dst * h_total * d], o_c.dtype())?) } else { None };
            let send_slice = if rank_bytes[rank] > 0 { Some(o_c.narrow(1, plan.seq_offset(dst_rank), s_dst)?) } else { None };
            let send_va = match send_slice.as_ref() { Some(t) => Some(cuda.resolve_va(t)?), None => None };
            let recv_va = match recv_packed.as_ref() { Some(t) if t.byte_len() > 0 => Some(cuda.resolve_va(t)?), _ => None };
            pg.gather_bytes_ragged(ctx.engine(), send_va, rank_bytes[rank], &rank_bytes, recv_va, dst_rank)?;
            if let Some(recv_base) = recv_va {
                let (out_va, dst_pitch, mut src_off) = (cuda.resolve_va(&out_target)?, h_total * d * eb, 0usize);
                for (src_r, &bytes) in rank_bytes.iter().enumerate() {
                    let h_src = plan.head_count(src_r);
                    if h_src > 0 {
                        let w = h_src * d * eb;
                        cuda.memcpy_2d_dtod_async(out_va, dst_pitch, plan.head_offset(src_r) * d * eb, recv_base + src_off as u64, w, 0, w, s_dst)?;
                    }
                    src_off += bytes;
                }
            }
            Ok(())
        })?;
    }
    if needs_copy { copy_into(ctx, &out_target, out_seq)?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::SmArch;
    use crate::v1::engine::{Engine, ProcessGroup};

    #[test]
    fn sequence_shard_single_rank_and_simulated_cpu_multi_rank_roundtrip() {
        let (world_size, full_seq, dim) = (4usize, 10usize, 3usize);
        let full_vals: Vec<f32> = (0..(full_seq * dim)).map(|i| (i + 1) as f32).collect();
        let cos_vals: Vec<f32> = (0..(full_seq * 2)).map(|i| i as f32 * 0.1).collect();
        let sin_vals: Vec<f32> = (0..(full_seq * 2)).map(|i| -(i as f32) * 0.1).collect();

        let host = StepCtx::new(2 << 20);
        host.begin_step();
        let full_t = host.from_host_f32(&full_vals, [full_seq, dim]).unwrap();
        let full_cos = host.from_host_f32(&cos_vals, [full_seq, 2]).unwrap();
        let full_sin = host.from_host_f32(&sin_vals, [full_seq, 2]).unwrap();

        // Single-rank zero-copy passthrough.
        let s1 = SequenceShard::from_ctx(&host, full_seq);
        assert!(!s1.is_sharded() && s1.local_range() == (0..full_seq) && s1.pad_tokens == 0);
        assert_eq!(host.to_host_f32(&s1.gather_tensor(&host, &s1.shard_tensor(&host, &full_t).unwrap()).unwrap()).unwrap(), full_vals);
        assert_eq!(s1.slice_rope(&full_cos, &full_sin).unwrap().0.shape(), &[full_seq, 2]);

        // Simulated 4-rank uneven splitting, padding, unpadding, RoPE slicing, and gather.
        let (mut unpadded, mut padded) = (Vec::new(), Vec::new());
        for rank in 0..world_size {
            let rctx = StepCtx::new(1 << 20).with_dist(ProcessGroup::simulated_cpu(world_size, rank).unwrap());
            let shard = SequenceShard::from_ctx(&rctx, full_seq);
            assert!(shard.is_sharded() && shard.padded_local_len() == 3);
            assert_eq!((shard.local_len, shard.pad_tokens), if rank < 2 { (3, 0) } else { (2, 1) });
            let (u, p) = (shard.shard_tensor(&host, &full_t).unwrap(), shard.shard_tensor_padded(&host, &full_t).unwrap());
            assert_eq!((u.shape(), p.shape()), (&[shard.local_len, dim][..], &[3, dim][..]));
            if shard.pad_tokens > 0 { assert_eq!(&host.to_host_f32(&p).unwrap()[shard.local_len * dim..], &[0.0; 3]); }
            assert_eq!(host.to_host_f32(&shard.unpad_local(&p, 0).unwrap()).unwrap(), host.to_host_f32(&u).unwrap());
            let (c_r, s_r) = shard.slice_rope(&full_cos, &full_sin).unwrap();
            let (lo, hi) = (shard.local_start * 2, (shard.local_start + shard.local_len) * 2);
            assert_eq!((host.to_host_f32(&c_r).unwrap(), host.to_host_f32(&s_r).unwrap()), (cos_vals[lo..hi].to_vec(), sin_vals[lo..hi].to_vec()));
            unpadded.push(u); padded.push(p);
        }
        let (ur, pr): (Vec<&Tensor>, Vec<&Tensor>) = (unpadded.iter().collect(), padded.iter().collect());
        assert_eq!(host.to_host_f32(&SequenceShard::gather_shards_cpu(&host, &ur, full_seq, 0).unwrap()).unwrap(), full_vals);
        assert_eq!(host.to_host_f32(&SequenceShard::gather_shards_cpu(&host, &pr, full_seq, 0).unwrap()).unwrap(), full_vals);
        assert_eq!((SequenceShard::new(4, 2, 2).local_len, SequenceShard::new(4, 2, 2).pad_tokens), (0, 1));
    }

    #[test]
    fn sequence_shard_and_ulysses_scratch_dry_run_accounting() {
        let eng = Engine::dry_run(SmArch::Sm89, 4, 2);
        let ctx = StepCtx::with_engine(Arc::clone(&eng), 1 << 20).unwrap().with_dist(ProcessGroup::simulated_cpu(4, 2).unwrap());
        ctx.begin_step();
        let shard = SequenceShard::from_ctx(&ctx, 10);
        let padded = shard.shard_tensor_padded(&ctx, &ctx.alloc([10, 16], DType::Bf16).unwrap()).unwrap();
        assert_eq!((padded.shape(), shard.gather_tensor(&ctx, &padded).unwrap().shape()), (&[3, 16][..], &[10, 16][..]));

        let scratch = UlyssesScratch::persistent_if_distributed(&ctx, 2, 8, 16, DType::Bf16).unwrap().unwrap();
        assert!(scratch.is_persistent());
        scratch.set_live_step(5);
        assert_eq!(scratch.live_step(), 5);
        let (qh, kh, vh) = scratch.all_to_all_qkv(&ctx, scratch.q_buf().unwrap(), scratch.k_buf().unwrap(), scratch.v_buf().unwrap(), 10, 10).unwrap();
        assert_eq!((qh.shape(), kh.shape(), vh.shape()), (&[1, 10, 2, 16][..], &[1, 10, 2, 16][..], &[1, 10, 2, 16][..]));
        assert_eq!(scratch.all_to_all_out(&ctx, &qh, 10, 8).unwrap().shape(), &[1, 2, 8, 16]);

        let tape = eng.finish_dry_run_tape().unwrap();
        for op in ["all_gather_ragged", "ulysses_all_to_all_qkv", "ulysses_all_to_all_out"] {
            assert!(tape.ops.iter().any(|o| o.op_name == op), "missing {op}");
        }
        assert!(tape.collective_bytes_per_rank.iter().all(|&b| b > 0));
    }
}
