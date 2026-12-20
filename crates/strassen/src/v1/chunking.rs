//! Activation striping, head-group planning, and token-chunking budgets (`strassen::chunking`).

#![forbid(unsafe_code)]

use std::ops::Range;

use crate::v1::ctx::StepCtx;
use crate::{Error, Result};

/// Default non-activation VRAM reserve (1 GiB: CUDA context, VMM cushion, allocator slack).
pub const DEFAULT_RUNTIME_RESERVE_BYTES: u64 = 1024 * 1024 * 1024;
/// Additional reserve when runtime LoRAs are active (512 MiB for CoW baking).
pub const DEFAULT_LORA_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// Activation scratch budget governing automatic attention head-striping and token chunking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkBudget {
    pub vram_budget_bytes: u64,
    pub reserve_bytes: u64,
    pub max_activation_bytes: u64,
}

impl ChunkBudget {
    /// Derive an activation [`ChunkBudget`] from `ctx.vram_budget_bytes()` and active LoRAs.
    pub fn from_ctx(ctx: &StepCtx) -> Self {
        Self::from_vram_bytes(ctx.vram_budget_bytes(), !ctx.loras().is_empty())
    }

    /// Derive a [`ChunkBudget`] from a raw VRAM limit (`0` = unlimited) and active-LoRA flag.
    pub const fn from_vram_bytes(vram_budget_bytes: u64, has_active_loras: bool) -> Self {
        if vram_budget_bytes == 0 { return Self::unlimited(); }
        let reserve_bytes = DEFAULT_RUNTIME_RESERVE_BYTES + if has_active_loras { DEFAULT_LORA_RESERVE_BYTES } else { 0 };
        Self { vram_budget_bytes, reserve_bytes, max_activation_bytes: vram_budget_bytes.saturating_sub(reserve_bytes) / 3 }
    }

    /// Explicit activation byte cap override (for deterministic tests and custom caps).
    #[inline]
    pub const fn with_max_activation_bytes(max_activation_bytes: u64) -> Self {
        Self { vram_budget_bytes: max_activation_bytes, reserve_bytes: 0, max_activation_bytes }
    }

    /// Uncapped budget that never triggers head striping or token chunking.
    #[inline]
    pub const fn unlimited() -> Self {
        Self { vram_budget_bytes: 0, reserve_bytes: 0, max_activation_bytes: u64::MAX }
    }

    /// Subtract additional caller-specific reserve bytes from [`Self::max_activation_bytes`].
    #[inline]
    pub const fn with_extra_reserve(mut self, extra_bytes: u64) -> Self {
        self.reserve_bytes = self.reserve_bytes.saturating_add(extra_bytes);
        if self.max_activation_bytes != u64::MAX {
            self.max_activation_bytes = self.max_activation_bytes.saturating_sub(extra_bytes);
        }
        self
    }
}

/// Deterministic head-group striping plan returned by [`plan_head_stripes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StripePlan {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub heads_per_stripe: usize,
    pub kv_heads_per_stripe: usize,
    pub num_stripes: usize,
    pub needs_striping: bool,
    pub estimated_full_bytes: u64,
    pub estimated_stripe_bytes: u64,
}

impl StripePlan {
    /// Iterate over every head stripe, yielding `(q_head_start, q_head_count, kv_head_start, kv_head_count)`.
    pub fn for_each<F: FnMut(usize, usize, usize, usize) -> Result<()>>(&self, f: F) -> Result<()> {
        for_each_head_stripe(self.num_heads, self.num_kv_heads, self.heads_per_stripe, f)
    }
}

#[inline]
const fn attn_stripe_bytes(q_h: usize, kv_h: usize, sq: usize, sk: usize, hd: usize, eb: usize) -> u64 {
    let qo = (sq as u64).saturating_mul(q_h as u64);
    let kv = (sk as u64).saturating_mul(kv_h as u64);
    2u64.saturating_mul(qo.saturating_add(kv)).saturating_mul(hd as u64).saturating_mul(eb as u64)
}

/// Plan head-group striping for self-attention (`seq_q == seq_k == seq_len`), aligned to GQA `num_heads / num_kv_heads`.
pub fn plan_head_stripes(
    num_heads: usize, num_kv_heads: usize, seq_len: usize, head_dim: usize, elem_bytes: usize, budget: ChunkBudget,
) -> StripePlan {
    plan_head_stripes_cross(num_heads, num_kv_heads, seq_len, seq_len, head_dim, elem_bytes, budget)
}

/// Generalized cross-attention head-group stripe planner (`seq_q` may differ from `seq_k`).
pub fn plan_head_stripes_cross(
    num_heads: usize, num_kv_heads: usize, seq_q: usize, seq_k: usize, head_dim: usize, elem_bytes: usize, budget: ChunkBudget,
) -> StripePlan {
    let eff_kv = if num_heads == 0 { 0 } else if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) { num_heads } else { num_kv_heads };
    let full_bytes = if num_heads == 0 || seq_q == 0 || seq_k == 0 || head_dim == 0 || elem_bytes == 0 {
        0
    } else {
        attn_stripe_bytes(num_heads, eff_kv, seq_q, seq_k, head_dim, elem_bytes)
    };
    if full_bytes == 0 || full_bytes <= budget.max_activation_bytes || eff_kv <= 1 {
        return StripePlan {
            num_heads, num_kv_heads: eff_kv, heads_per_stripe: num_heads, kv_heads_per_stripe: eff_kv,
            num_stripes: usize::from(num_heads > 0), needs_striping: false,
            estimated_full_bytes: full_bytes, estimated_stripe_bytes: full_bytes,
        };
    }
    let group = num_heads / eff_kv;
    let (mut chosen_kv, mut chosen_bytes) = (1usize, attn_stripe_bytes(group, 1, seq_q, seq_k, head_dim, elem_bytes));
    for k in (1..eff_kv).rev() {
        if eff_kv.is_multiple_of(k) {
            let b = attn_stripe_bytes(k * group, k, seq_q, seq_k, head_dim, elem_bytes);
            if b <= budget.max_activation_bytes { chosen_kv = k; chosen_bytes = b; break; }
        }
    }
    let heads_per_stripe = chosen_kv * group;
    StripePlan {
        num_heads, num_kv_heads: eff_kv, heads_per_stripe, kv_heads_per_stripe: chosen_kv,
        num_stripes: eff_kv / chosen_kv, needs_striping: heads_per_stripe < num_heads,
        estimated_full_bytes: full_bytes, estimated_stripe_bytes: chosen_bytes,
    }
}

/// Plan FFN / AdaLN / norm chunk rows (`seq_len` when unchunked, else 64-aligned rows fitting budget).
pub fn plan_token_chunks(seq_len: usize, row_bytes: usize, budget: ChunkBudget) -> usize {
    if seq_len == 0 || row_bytes == 0 || (seq_len as u64).saturating_mul(row_bytes as u64) <= budget.max_activation_bytes {
        return seq_len;
    }
    let capped = usize::try_from((budget.max_activation_bytes / row_bytes as u64).max(1)).unwrap_or(seq_len).min(seq_len);
    if capped >= 64 { (capped / 64) * 64 } else { capped.max(1) }
}

/// Iterate contiguous `start..end` token ranges of width `<= chunk_rows` covering `0..total_tokens`.
pub fn for_each_token_chunk<F: FnMut(Range<usize>) -> Result<()>>(total_tokens: usize, chunk_rows: usize, mut f: F) -> Result<()> {
    if chunk_rows == 0 { return Err(Error::Config("for_each_token_chunk requires chunk_rows >= 1".into())); }
    let mut start = 0usize;
    while start < total_tokens {
        let end = start.saturating_add(chunk_rows).min(total_tokens);
        f(start..end)?;
        start = end;
    }
    Ok(())
}

/// Scoped convenience wrapper delegating to [`StepCtx::chunked`] (per-chunk rewind + cancel polling).
pub fn for_each_token_chunk_scoped<F: FnMut(&StepCtx, Range<usize>) -> Result<()>>(
    ctx: &StepCtx, total_tokens: usize, chunk_rows: usize, f: F,
) -> Result<()> {
    ctx.chunked(total_tokens, chunk_rows, f)
}

/// Iterate head stripes covering `0..num_heads` and `0..num_kv_heads`, yielding
/// `(q_head_start, q_head_count, kv_head_start, kv_head_count)`.
pub fn for_each_head_stripe<F: FnMut(usize, usize, usize, usize) -> Result<()>>(
    num_heads: usize, num_kv_heads: usize, heads_per_stripe: usize, mut f: F,
) -> Result<()> {
    if num_heads == 0 { return Ok(()); }
    if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(Error::Config(format!("for_each_head_stripe requires num_heads ({num_heads}) divisible by num_kv_heads ({num_kv_heads})")));
    }
    let group = num_heads / num_kv_heads;
    if heads_per_stripe == 0 || !heads_per_stripe.is_multiple_of(group) {
        return Err(Error::Config(format!("for_each_head_stripe requires heads_per_stripe ({heads_per_stripe}) multiple of GQA group ({group})")));
    }
    let mut q_start = 0usize;
    while q_start < num_heads {
        let q_count = (num_heads - q_start).min(heads_per_stripe);
        f(q_start, q_count, q_start / group, q_count / group)?;
        q_start += q_count;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::SmArch;
    use crate::v1::engine::Engine;
    use crate::v1::tensor::DType;

    const GIB: u64 = 1 << 30;

    #[test]
    fn stripe_plan_6gib_vs_32gib_gqa_and_non_divisible_edges() {
        let (heads, hd, seq, eb) = (56, 128, 109_190, 2);
        let b_6g = ChunkBudget::from_vram_bytes(6 * GIB, false);
        let p_6g = plan_head_stripes(heads, heads, seq, hd, eb, b_6g);
        assert!(p_6g.needs_striping && heads.is_multiple_of(p_6g.heads_per_stripe) && p_6g.estimated_stripe_bytes <= b_6g.max_activation_bytes);

        let b_6g_lora = ChunkBudget::from_vram_bytes(6 * GIB, true);
        assert_eq!(b_6g_lora.reserve_bytes, DEFAULT_RUNTIME_RESERVE_BYTES + DEFAULT_LORA_RESERVE_BYTES);
        assert!(b_6g_lora.max_activation_bytes < b_6g.max_activation_bytes);
        assert!(plan_head_stripes(heads, heads, seq, hd, eb, b_6g_lora).estimated_stripe_bytes <= b_6g_lora.max_activation_bytes);

        let p_32g = plan_head_stripes(heads, heads, seq, hd, eb, ChunkBudget::from_vram_bytes(32 * GIB, false));
        assert!(!p_32g.needs_striping && p_32g.heads_per_stripe == heads && p_32g.num_stripes == 1);
        assert!(!plan_head_stripes(heads, heads, seq, hd, eb, ChunkBudget::from_vram_bytes(0, false)).needs_striping);

        let gqa = plan_head_stripes(48, 12, 16_384, 128, 2, ChunkBudget::with_max_activation_bytes(180 << 20));
        assert!(gqa.needs_striping && gqa.heads_per_stripe == 16 && gqa.kv_heads_per_stripe == 4 && gqa.num_stripes == 3);
        let mut stripes = Vec::new();
        gqa.for_each(|qs, qc, kvs, kvc| { stripes.push((qs, qc, kvs, kvc)); Ok(()) }).unwrap();
        assert_eq!(stripes, vec![(0, 16, 0, 4), (16, 16, 4, 4), (32, 16, 8, 4)]);

        let prime = plan_head_stripes(7, 7, 1024, 64, 2, ChunkBudget::with_max_activation_bytes(1 << 20));
        assert!(prime.needs_striping && prime.heads_per_stripe == 1 && prime.num_stripes == 7);

        let mut ragged = Vec::new();
        for_each_head_stripe(12, 4, 9, |qs, qc, kvs, kvc| { ragged.push((qs, qc, kvs, kvc)); Ok(()) }).unwrap();
        assert_eq!(ragged, vec![(0, 9, 0, 3), (9, 3, 3, 1)]);
        assert!(for_each_head_stripe(12, 4, 5, |_, _, _, _| Ok(())).is_err());
        assert!(for_each_head_stripe(10, 3, 2, |_, _, _, _| Ok(())).is_err());
        assert!(!plan_head_stripes(8, 1, 1024, 64, 2, ChunkBudget::with_max_activation_bytes(1)).needs_striping);
    }

    #[test]
    fn token_chunk_planner_from_ctx_and_scoped_scratch_reuse() {
        let ctx = StepCtx::with_engine(Engine::cpu_with_vram_budget(SmArch::Sm89, 6 * GIB), 1 << 20).unwrap();
        let b_6g = ChunkBudget::from_ctx(&ctx);
        let (seq, row_bytes) = (32_768, 164 * 1024);
        let c_6g = plan_token_chunks(seq, row_bytes, b_6g);
        assert!(c_6g < seq && c_6g >= 64 && c_6g.is_multiple_of(64) && (c_6g as u64) * (row_bytes as u64) <= b_6g.max_activation_bytes);
        assert_eq!(plan_token_chunks(seq, row_bytes, ChunkBudget::from_vram_bytes(32 * GIB, false)), seq);

        ctx.begin_step();
        let mut ranges = Vec::new();
        let out = ctx.scoped_out([100, 16], DType::F32, |s, _| {
            for_each_token_chunk(100, 30, |r| s.scope(|cs| { let _tmp = cs.alloc([r.len(), 64], DType::F32)?; ranges.push(r); Ok(()) }))
        }).unwrap();
        assert_eq!(ranges, vec![0..30, 30..60, 60..90, 90..100]);
        assert!(out.is_live() && ctx.scratch().high_water_bytes() <= 16_384);
        assert!(for_each_token_chunk(10, 0, |_| Ok(())).is_err());
    }
}
