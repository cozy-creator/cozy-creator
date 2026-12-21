//! Mixture-of-Experts routing, gather/scatter, and embedding lookup primitives (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`: works cleanly on both CPU and CUDA engines using existing
//! Strassen v1 primitives (`bmm_nt_f32`, `mul_spatial_gate_nchw`, `add_in_place`, and async D2D
//! transfers).

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::ops::Range;

use crate::v1::ctx::StepCtx;
#[cfg(feature = "cuda")]
use crate::v1::nn::ops::{add_in_place, mul_spatial_gate_nchw, swiglu};
use crate::v1::nn::ops::{bmm_nt_f32, contiguous, copy_into, to_dtype};
use crate::v1::tensor::{DType, Tensor};
use crate::v1::weights::WeightTensor;
use crate::{Error, Result};

/// Routing plan produced by [`moe_route_topk`] for a batch of `num_tokens` tokens across
/// `num_experts` routed experts with `top_k` active experts per token.
#[derive(Debug, Clone)]
pub struct MoeRouting {
    /// Number of input tokens `T`.
    pub num_tokens: usize,
    /// Total number of routed experts `E`.
    pub num_experts: usize,
    /// Number of active experts selected per token `K`.
    pub top_k: usize,
    /// Normalized FP32 top-k routing weights in `[T * K]` `(token * K + slot)` order.
    pub topk_weights: Vec<f32>,
    /// Selected expert indices in `[T * K]` `(token * K + slot)` order (`0..E`).
    pub topk_indices: Vec<usize>,
    /// Stable sort permutation `order` of length `T * K` grouping assignments by expert ID.
    /// `order[pos] = token * K + slot`.
    pub order: Vec<usize>,
    /// Source token index for each sorted position `pos` (`order[pos] / top_k`), length `T * K`.
    pub sorted_token_indices: Vec<usize>,
    /// Normalized FP32 routing weight for each sorted position `pos` (`topk_weights[order[pos]]`).
    pub sorted_weights: Vec<f32>,
    /// Number of assigned token-slots per expert (`counts.len() == E`, sum == `T * K`).
    pub counts: Vec<usize>,
    /// Start offset in the sorted dispatch buffer for each expert (`offsets.len() == E`).
    pub offsets: Vec<usize>,
}

impl MoeRouting {
    /// Ordered list of expert IDs that received at least one token (`counts[e] > 0`).
    pub fn active_experts(&self) -> Vec<usize> {
        self.counts
            .iter()
            .enumerate()
            .filter_map(|(e, &c)| (c > 0).then_some(e))
            .collect()
    }
}

/// Embedding table lookup: gathers `token_ids` (`[S]`) from `weight` (`[V, D]`) into `[S, D]`.
///
/// Coalesces consecutive token ID runs into single D2D copies on CUDA and executes a direct
/// single-pass lookup on CPU.
pub fn embedding_lookup(
    ctx: &StepCtx,
    weight: &WeightTensor,
    token_ids: &[u32],
) -> Result<Tensor> {
    if weight.shape.len() != 2 {
        return Err(Error::Config(format!(
            "nn::embedding_lookup expects 2D [V, D] weight, got {:?}",
            weight.shape.as_slice()
        )));
    }
    let vocab_size = weight.shape[0];
    let hidden_dim = weight.shape[1];
    let seq_len = token_ids.len();
    for (pos, &tid) in token_ids.iter().enumerate() {
        if (tid as usize) >= vocab_size {
            return Err(Error::Config(format!(
                "nn::embedding_lookup token_ids[{pos}]={tid} out of range for vocab_size={vocab_size}"
            )));
        }
    }

    let dtype = weight.dtype;
    let out = ctx.alloc([seq_len, hidden_dim], dtype)?;
    if seq_len == 0 || hidden_dim == 0 {
        return Ok(out);
    }
    let _verify = ctx.enter_verified_op("embedding_lookup", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let sr: Vec<usize> = token_ids.iter().map(|&id| id as usize).collect();
        let dr: Vec<usize> = (0..seq_len).collect();
        crate::metal_ggml::copy_rows_coalesced(ctx, weight.as_tensor(), &out, hidden_dim, dtype, &sr, &dr)?;
        return Ok(out);
    }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let w_va = cuda.resolve_va(weight.as_tensor())?;
        let out_va = cuda.resolve_va(&out)?;
        let row_bytes = hidden_dim * dtype.byte_size();

        let mut i = 0usize;
        while i < seq_len {
            let start_id = token_ids[i] as usize;
            let mut run = 1usize;
            while i + run < seq_len && (token_ids[i + run] as usize) == start_id + run {
                run += 1;
            }
            let src_off = (start_id * row_bytes) as u64;
            let dst_off = (i * row_bytes) as u64;
            cuda.dtod_async(out_va + dst_off, w_va + src_off, run * row_bytes)?;
            i += run;
        }
        return Ok(out);
    }

    if ctx.record_dry_run_op("embedding_lookup", &[], &[&out], None) { return Ok(out); }

    let table = ctx.engine().read_weight_f32_cpu(weight)?;
    let mut gathered = vec![0.0f32; seq_len * hidden_dim];
    for (pos, &tid) in token_ids.iter().enumerate() {
        let src_start = (tid as usize) * hidden_dim;
        let dst_start = pos * hidden_dim;
        gathered[dst_start..dst_start + hidden_dim]
            .copy_from_slice(&table[src_start..src_start + hidden_dim]);
    }
    ctx.engine().write_tensor_f32_cpu(&out, &gathered)?;
    Ok(out)
}

/// Scatter rows of `src` (`[K, D]`) in-place into `dst` (`[S, D]`) at row `indices` (`len == K`).
///
/// Contiguous destination runs (e.g. injecting a 4,096-token image slice) coalesce into a single
/// async D2D copy on CUDA.
pub fn scatter_rows_in_place(
    ctx: &StepCtx,
    dst: &mut Tensor,
    indices: &[usize],
    src: &Tensor,
) -> Result<()> {
    dst.validate_live()?;
    src.validate_live()?;
    if dst.ndim() != 2 || src.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::scatter_rows_in_place expects 2D [S, D] dst and [K, D] src, got dst={:?}, src={:?}",
            dst.shape(),
            src.shape()
        )));
    }
    let (dst_rows, d) = (dst.dim(0)?, dst.dim(1)?);
    let (src_rows, src_d) = (src.dim(0)?, src.dim(1)?);
    if d != src_d {
        return Err(Error::Config(format!(
            "nn::scatter_rows_in_place dim mismatch: dst={d}, src={src_d}"
        )));
    }
    if indices.len() != src_rows {
        return Err(Error::Config(format!(
            "nn::scatter_rows_in_place indices len {} != src rows {src_rows}",
            indices.len()
        )));
    }
    if dst.dtype() != src.dtype() {
        return Err(Error::Config(format!(
            "nn::scatter_rows_in_place dtype mismatch: dst={}, src={}",
            dst.dtype(),
            src.dtype()
        )));
    }
    for (k, &row_idx) in indices.iter().enumerate() {
        if row_idx >= dst_rows {
            return Err(Error::Config(format!(
                "nn::scatter_rows_in_place indices[{k}]={row_idx} out of bounds for dst rows={dst_rows}"
            )));
        }
    }
    if src_rows == 0 || d == 0 {
        return Ok(());
    }
    let _verify = ctx.enter_verified_op("scatter_rows_in_place", &[dst]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        if !dst.is_contiguous() { return Err(Error::Config("Metal nn::scatter_rows_in_place requires contiguous dst".into())); }
        let src_c = contiguous(ctx, src)?;
        let sr: Vec<usize> = (0..src_rows).collect();
        return crate::metal_ggml::copy_rows_coalesced(ctx, &src_c, dst, d, dst.dtype(), &sr, indices);
    }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !dst.is_contiguous() {
            return Err(Error::Config(
                "CUDA nn::scatter_rows_in_place requires contiguous dst".into(),
            ));
        }
        let src_c = contiguous(ctx, src)?;
        let cuda = ctx.engine().cuda_inner()?;
        let src_va = cuda.resolve_va(&src_c)?;
        let dst_va = cuda.resolve_va(dst)?;
        let row_bytes = d * dst.dtype().byte_size();

        let mut i = 0usize;
        while i < src_rows {
            let start_dst = indices[i];
            let mut run = 1usize;
            while i + run < src_rows && indices[i + run] == start_dst + run {
                run += 1;
            }
            let src_off = (i * row_bytes) as u64;
            let dst_off = (start_dst * row_bytes) as u64;
            cuda.dtod_async(dst_va + dst_off, src_va + src_off, run * row_bytes)?;
            i += run;
        }
        return Ok(());
    }

    if ctx.record_dry_run_op("scatter_rows_in_place", &[dst, src], &[dst], None) { return Ok(()); }

    let mut dst_vals = ctx.engine().read_tensor_f32_cpu(dst)?;
    let src_vals = ctx.engine().read_tensor_f32_cpu(src)?;
    for (k, &row_idx) in indices.iter().enumerate() {
        let s0 = k * d;
        let d0 = row_idx * d;
        dst_vals[d0..d0 + d].copy_from_slice(&src_vals[s0..s0 + d]);
    }
    ctx.engine().write_tensor_f32_cpu(dst, &dst_vals)
}

/// FP32 top-k MoE router matching Hunyuan-Image-3's `HunyuanTopKGate`:
/// 1. Upcast `hidden_states` (`[..., D]` -> `[T, D]`) and `gate_weight` (`[E, D]`) to FP32.
/// 2. Compute FP32 logits `h @ wg^T` (`[T, E]`).
/// 3. Numerically stable FP32 softmax across experts `0..E`.
/// 4. Top-`k` selection (deterministic lowest-index tie break), sum clamped to `>= 1e-8`,
///    renormalize weights.
/// 5. Stable sort assignments by expert ID (`order`), computing `counts`, `offsets`,
///    `sorted_token_indices`, and `sorted_weights`.
pub fn moe_route_topk(
    ctx: &StepCtx,
    hidden_states: &Tensor,
    gate_weight: &WeightTensor,
    top_k: usize,
) -> Result<MoeRouting> {
    hidden_states.validate_live()?;
    if hidden_states.ndim() < 2 {
        return Err(Error::Config(format!(
            "nn::moe_route_topk expects rank >= 2 hidden_states, got {:?}",
            hidden_states.shape()
        )));
    }
    if gate_weight.shape.len() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_route_topk expects 2D [E, D] gate_weight, got {:?}",
            gate_weight.shape.as_slice()
        )));
    }
    let hidden_dim = hidden_states.dim(-1)?;
    let num_experts = gate_weight.shape[0];
    let gate_in = gate_weight.shape[1];
    if hidden_dim != gate_in {
        return Err(Error::Config(format!(
            "nn::moe_route_topk hidden_dim {hidden_dim} != gate_weight in_dim {gate_in}"
        )));
    }
    if top_k == 0 || top_k > num_experts {
        return Err(Error::Config(format!(
            "nn::moe_route_topk invalid top_k={top_k} for num_experts={num_experts}"
        )));
    }

    let num_tokens = hidden_states.numel() / hidden_dim;
    let _verify = ctx.enter_verified_op("moe_route_topk", &[]);
    if ctx.record_dry_run_op("moe_route_topk", &[hidden_states], &[], None) {
        let total = num_tokens * top_k;
        let w = 1.0f32 / (top_k as f32);
        let topk_indices: Vec<usize> = (0..num_tokens).flat_map(|_| 0..top_k).collect();
        let order: Vec<usize> = (0..top_k).flat_map(|e| (0..num_tokens).map(move |t| t * top_k + e)).collect();
        let sorted_token_indices: Vec<usize> = (0..top_k).flat_map(|_| 0..num_tokens).collect();
        let counts: Vec<usize> = (0..num_experts).map(|e| if e < top_k { num_tokens } else { 0 }).collect();
        let offsets: Vec<usize> = (0..num_experts).map(|e| e.min(top_k) * num_tokens).collect();
        return Ok(MoeRouting {
            num_tokens, num_experts, top_k, topk_weights: vec![w; total], topk_indices,
            order, sorted_token_indices, sorted_weights: vec![w; total], counts, offsets,
        });
    }
    let logits_host: Vec<f32> = if num_tokens == 0 {
        Vec::new()
    } else {
        ctx.scope(|s| {
            let h_c = contiguous(s, hidden_states)?;
            let h_2d = h_c.view([num_tokens, hidden_dim])?;
            let h_f32 = to_dtype(s, &h_2d, DType::F32)?;
            let w_f32 = if s.engine().is_cuda() || s.engine().is_metal() {
                to_dtype(s, gate_weight.as_tensor(), DType::F32)?
            } else {
                let w_vals = s.engine().read_weight_f32_cpu(gate_weight)?;
                s.from_host_f32(&w_vals, [num_experts, hidden_dim])?
            };
            let logits = bmm_nt_f32(s, &h_f32, &w_f32)?;
            s.to_host_f32(&logits)
        })?
    };

    route_from_fp32_logits(&logits_host, num_tokens, num_experts, top_k)
}

/// Pure-CPU deterministic routing helper operating directly on FP32 logits `[T, E]`.
pub(crate) fn route_from_fp32_logits(
    logits: &[f32],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<MoeRouting> {
    if logits.len() != num_tokens * num_experts {
        return Err(Error::Config(format!(
            "route_from_fp32_logits len {} != {num_tokens} * {num_experts}",
            logits.len()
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
                let p = if v.is_finite() {
                    let ex = (v - max_v).exp();
                    if ex.is_finite() { ex } else { 0.0 }
                } else {
                    0.0
                };
                probs[e] = p;
                exp_sum += p;
            }
        } else {
            probs.fill(0.0);
        }
        let inv_sum = if exp_sum.is_finite() && exp_sum > 0.0 {
            1.0 / exp_sum
        } else {
            0.0
        };
        ranked.clear();
        for (e, &p) in probs.iter().enumerate() {
            ranked.push((e, p * inv_sum));
        }
        // Sort descending by probability, breaking ties by ascending expert index (matching PyTorch).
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

    // Stable sort by expert_id: preserves token order within every expert.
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

/// Gather rows from 2D `x` (`[T, D]`) according to `token_indices` (`len == N`) into `[N, D]`.
pub fn moe_gather_rows(
    ctx: &StepCtx,
    x: &Tensor,
    token_indices: &[usize],
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_gather_rows expects 2D [T, D] tensor, got {:?}",
            x.shape()
        )));
    }
    let (num_tokens, d) = (x.dim(0)?, x.dim(1)?);
    let n = token_indices.len();
    for (pos, &tok) in token_indices.iter().enumerate() {
        if tok >= num_tokens {
            return Err(Error::Config(format!(
                "nn::moe_gather_rows token_indices[{pos}]={tok} out of bounds for T={num_tokens}"
            )));
        }
    }

    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc([n, d], x_c.dtype())?;
    if n == 0 || d == 0 {
        return Ok(out);
    }
    let _verify = ctx.enter_verified_op("moe_gather_rows", &[&out]);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        if x_c.dtype() == DType::Bf16
            && cuda.ops().has_moe_ops()
            && let Ok(cols_i32) = i32::try_from(d)
        {
            let idx_i32: Vec<i32> = token_indices
                .iter()
                .map(|&tok| {
                    i32::try_from(tok).map_err(|_| {
                        Error::Config(format!("nn::moe_gather_rows index {tok} overflows i32"))
                    })
                })
                .collect::<Result<Vec<i32>>>()?;
            let idx_dev = ctx.from_host_i32(&idx_i32, [n])?;
            let src_va = cuda.resolve_va(&x_c)?;
            let idx_va = cuda.resolve_va(&idx_dev)?;
            let dst_va = cuda.resolve_va(&out)?;
            cuda.ops().gather_rows_bf16(
                src_va,
                idx_va,
                dst_va,
                n as i64,
                cols_i32,
                cuda.compute_stream(),
            )?;
            return Ok(out);
        }

        // Fallback for older prebuilt sidecars or non-BF16 dtypes: coalesce contiguous runs.
        let src_va = cuda.resolve_va(&x_c)?;
        let dst_va = cuda.resolve_va(&out)?;
        let row_bytes = d * x_c.dtype().byte_size();

        let mut i = 0usize;
        while i < n {
            let start_tok = token_indices[i];
            let mut run = 1usize;
            while i + run < n && token_indices[i + run] == start_tok + run {
                run += 1;
            }
            let src_off = (start_tok * row_bytes) as u64;
            let dst_off = (i * row_bytes) as u64;
            cuda.dtod_async(dst_va + dst_off, src_va + src_off, run * row_bytes)?;
            i += run;
        }
        return Ok(out);
    }

    if ctx.record_dry_run_op("moe_gather_rows", &[&x_c], &[&out], None) { return Ok(out); }

    let src_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut out_vals = vec![0.0f32; n * d];
    for (pos, &tok) in token_indices.iter().enumerate() {
        let s0 = tok * d;
        let d0 = pos * d;
        out_vals[d0..d0 + d].copy_from_slice(&src_vals[s0..s0 + d]);
    }
    ctx.engine().write_tensor_f32_cpu(&out, &out_vals)?;
    Ok(out)
}

/// Combine sorted expert outputs (`[T * K, D]`) back into `[T, D]` via per-assignment routing
/// weight scaling and scatter-add reduction across the `K` active experts per token.
pub fn moe_combine_scatter_add(
    ctx: &StepCtx,
    expert_outputs: &Tensor,
    routing: &MoeRouting,
) -> Result<Tensor> {
    expert_outputs.validate_live()?;
    if expert_outputs.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_combine_scatter_add expects 2D [T*K, D] tensor, got {:?}",
            expert_outputs.shape()
        )));
    }
    let expected_rows = routing.num_tokens * routing.top_k;
    let (rows, d) = (expert_outputs.dim(0)?, expert_outputs.dim(1)?);
    if rows != expected_rows {
        return Err(Error::Config(format!(
            "nn::moe_combine_scatter_add rows {rows} != T*K ({expected_rows})"
        )));
    }
    let dtype = expert_outputs.dtype();
    if routing.num_tokens == 0 || d == 0 {
        return ctx.alloc([routing.num_tokens, d], dtype);
    }
    let _verify = ctx.enter_verified_op_bytes("moe_combine_scatter_add", (routing.num_tokens * d * dtype.byte_size()) as u64, false);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let out_shape = [routing.num_tokens, d];
        return ctx.scoped_out(out_shape, dtype, |s, out| {
            let exp_c = contiguous(s, expert_outputs)?;
            let cuda = s.engine().cuda_inner()?;

            // Build inverse mapping `(tok, k) -> sorted_pos` and exact FP32 weight `(tok, k)`.
            let mut tok_pos = vec![0i32; expected_rows];
            let mut tok_weight = vec![0.0f32; expected_rows];
            for (pos, &orig_slot) in routing.order.iter().enumerate() {
                tok_pos[orig_slot] = i32::try_from(pos).map_err(|_| {
                    Error::Config(format!("nn::moe_combine_scatter_add pos {pos} overflows i32"))
                })?;
                tok_weight[orig_slot] = routing.sorted_weights[pos];
            }

            // Fast single-launch kernel path: exact FP32 accumulation, zero atomics, zero `[K,T,D]` scratch!
            if dtype == DType::Bf16
                && cuda.ops().has_moe_ops()
                && let (Ok(topk_i32), Ok(cols_i32)) = (i32::try_from(routing.top_k), i32::try_from(d))
            {
                let pos_dev = s.from_host_i32(&tok_pos, [expected_rows])?;
                let w_dev = s.from_host_f32(&tok_weight, [expected_rows])?;
                let exp_va = cuda.resolve_va(&exp_c)?;
                let pos_va = cuda.resolve_va(&pos_dev)?;
                let w_va = cuda.resolve_va(&w_dev)?;
                let out_va = cuda.resolve_va(out)?;
                cuda.ops().moe_combine_bf16(
                    exp_va,
                    pos_va,
                    w_va,
                    out_va,
                    routing.num_tokens as i64,
                    topk_i32,
                    cols_i32,
                    cuda.compute_stream(),
                )?;
                return Ok(());
            }

            // Fallback for older prebuilt sidecars or F32 tensors: stream one slot `k` at a time
            // into a single `[T, D]` FP32 accumulator (no `[K, T, D]` scratch and exact FP32 weights).
            if !matches!(dtype, DType::Bf16 | DType::F32) {
                return Err(Error::Unsupported(format!(
                    "CUDA nn::moe_combine_scatter_add requires BF16 or F32 (got {dtype})"
                )));
            }
            let mut acc_f32 = s.alloc([routing.num_tokens, d], DType::F32)?;
            let row_bytes = d * dtype.byte_size();
            let src_va = cuda.resolve_va(&exp_c)?;
            let mut slot_weights = vec![0.0f32; routing.num_tokens];

            for k in 0..routing.top_k {
                s.scope(|ks| {
                    let slot_raw = ks.alloc([routing.num_tokens, d], dtype)?;
                    let slot_va = cuda.resolve_va(&slot_raw)?;
                    for tok in 0..routing.num_tokens {
                        let orig_slot = tok * routing.top_k + k;
                        let pos = tok_pos[orig_slot] as usize;
                        slot_weights[tok] = tok_weight[orig_slot];
                        cuda.dtod_async(
                            slot_va + (tok * row_bytes) as u64,
                            src_va + (pos * row_bytes) as u64,
                            row_bytes,
                        )?;
                    }
                    let slot_f32 = if dtype == DType::F32 {
                        slot_raw
                    } else {
                        to_dtype(ks, &slot_raw, DType::F32)?
                    };
                    let w_f32 = ks.from_host_f32(&slot_weights, [routing.num_tokens, 1, 1, 1])?;
                    let weighted_f32 = mul_spatial_gate_nchw(
                        ks,
                        &slot_f32.view([routing.num_tokens, d, 1, 1])?,
                        &w_f32,
                    )?
                    .view([routing.num_tokens, d])?;
                    if k == 0 {
                        copy_into(ks, &weighted_f32, &mut acc_f32)?;
                    } else {
                        add_in_place(ks, &mut acc_f32, &weighted_f32)?;
                    }
                    Ok(())
                })?;
            }

            if dtype == DType::F32 {
                copy_into(s, &acc_f32, out)?;
            } else {
                let acc_bf16 = to_dtype(s, &acc_f32, DType::Bf16)?;
                copy_into(s, &acc_bf16, out)?;
            }
            Ok(())
        });
    }

    if ctx.engine().is_dry_run() {
        let exp_c = contiguous(ctx, expert_outputs)?;
        let out = ctx.alloc([routing.num_tokens, d], dtype)?;
        ctx.record_dry_run_op("moe_combine_scatter_add", &[&exp_c], &[&out], None);
        return Ok(out);
    }

    let exp_c = contiguous(ctx, expert_outputs)?;
    let exp_vals = ctx.engine().read_tensor_f32_cpu(&exp_c)?;
    let mut acc = vec![0.0f32; routing.num_tokens * d];
    for (pos, &orig_slot) in routing.order.iter().enumerate() {
        let tok = orig_slot / routing.top_k;
        let w = routing.sorted_weights[pos];
        let src_row = &exp_vals[pos * d..(pos + 1) * d];
        let dst_row = &mut acc[tok * d..(tok + 1) * d];
        for c in 0..d {
            dst_row[c] += src_row[c] * w;
        }
    }
    let out = ctx.alloc([routing.num_tokens, d], dtype)?;
    ctx.engine().write_tensor_f32_cpu(&out, &acc)?;
    Ok(out)
}

/// Device-resident Mixture-of-Experts routing state produced by [`moe_route_topk_device`].
///
/// Contains zero host-side synchronization or D2H round-trips on CUDA, enabling full CUDA Graph
/// capture across Hunyuan-Image-3 and other MoE models when paired with
/// [`moe_gather_rows_device`], [`moe_grouped_gemm_bf16`], and [`moe_combine_scatter_add_device`].
#[derive(Debug, Clone)]
pub struct MoeRoutingDevice {
    /// Number of input tokens `T`.
    pub num_tokens: usize,
    /// Total number of routed experts `E`.
    pub num_experts: usize,
    /// Number of active experts selected per token `K`.
    pub top_k: usize,
    /// Selected expert IDs `[T * K]` (`I32`).
    pub topk_indices: Tensor,
    /// Normalized FP32 routing weights `[T * K]` (`F32`) in `(token * K + slot)` order.
    pub topk_weights: Tensor,
    /// Per-expert assignment counts `[E]` (`I32`).
    pub expert_counts: Tensor,
    /// Exclusive prefix sum of counts `[E + 1]` (`I32`, `expert_offsets[E] == T * K`).
    pub expert_offsets: Tensor,
    /// Source token index `[T * K]` (`I32`) for each expert-sorted row.
    pub sorted_token_indices: Tensor,
    /// Normalized FP32 routing weight `[T * K]` (`F32`) for each expert-sorted row.
    pub sorted_weights: Tensor,
    /// Inverse permutation `[T * K]` (`I32`): `inv_pos[token * K + slot] = sorted_pos`.
    pub inv_pos: Tensor,
}

impl MoeRoutingDevice {
    /// Read the active expert `(expert_id, start_row, row_count)` schedule for streamed/quantized
    /// per-expert execution (e.g. `ExpertBank::with_expert` when weights cannot run via grouped
    /// BF16 GEMM).
    ///
    /// - On `Engine::dry_run`: returns a deterministic synthetic schedule (`top_k` active experts,
    ///   each with `num_tokens` rows) without touching host memory.
    /// - On live backends: downloads ONLY the `(num_experts + 1) * 4`-byte `expert_offsets` table
    ///   (never the `[T, E]` router logits); the grouped BF16 hot path never calls this method
    ///   and performs zero device-to-host copies per MoE layer.
    pub fn active_expert_schedule(&self, ctx: &StepCtx) -> Result<Vec<(usize, usize, usize)>> {
        if self.num_tokens == 0 {
            return Ok(Vec::new());
        }
        if ctx.engine().is_dry_run() {
            return Ok((0..self.top_k)
                .map(|e| (e, e * self.num_tokens, self.num_tokens))
                .collect());
        }
        let off_bytes = ctx.to_host_bytes(&self.expert_offsets)?;
        let expected_bytes = (self.num_experts + 1) * 4;
        if off_bytes.len() != expected_bytes {
            return Err(Error::Config(format!(
                "MoeRoutingDevice::active_expert_schedule offsets len {} != {expected_bytes}",
                off_bytes.len()
            )));
        }
        let total_assignments = self.num_tokens * self.top_k;
        let offsets: Vec<usize> = off_bytes
            .chunks_exact(4)
            .map(|c| {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                usize::try_from(v).map_err(|_| {
                    Error::Config(format!(
                        "MoeRoutingDevice::active_expert_schedule negative offset {v}"
                    ))
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        let mut schedule = Vec::with_capacity(self.num_experts);
        for e in 0..self.num_experts {
            let start = offsets[e];
            let end = offsets[e + 1];
            if start > end || end > total_assignments {
                return Err(Error::Config(format!(
                    "MoeRoutingDevice::active_expert_schedule invalid range [{start}..{end}) \
                     for expert {e} (total_assignments={total_assignments})"
                )));
            }
            if end > start {
                schedule.push((e, start, end - start));
            }
        }
        Ok(schedule)
    }
}

fn materialize_routing_device(ctx: &StepCtx, host: &MoeRouting) -> Result<MoeRoutingDevice> {
    let total_assignments = host.num_tokens * host.top_k;
    let topk_indices_i32: Vec<i32> = host.topk_indices.iter().map(|&v| v as i32).collect();
    let counts_i32: Vec<i32> = host.counts.iter().map(|&v| v as i32).collect();
    let mut offsets_i32: Vec<i32> = host.offsets.iter().map(|&v| v as i32).collect();
    offsets_i32.push(total_assignments as i32);
    let sorted_tok_i32: Vec<i32> = host
        .sorted_token_indices
        .iter()
        .map(|&v| v as i32)
        .collect();
    let mut inv_pos_i32 = vec![0i32; total_assignments];
    for (pos, &orig_slot) in host.order.iter().enumerate() {
        inv_pos_i32[orig_slot] = pos as i32;
    }

    let topk_indices = ctx.from_host_i32(&topk_indices_i32, [total_assignments])?;
    let topk_weights = ctx.from_host_f32(&host.topk_weights, [total_assignments])?;
    let expert_counts = ctx.from_host_i32(&counts_i32, [host.num_experts])?;
    let expert_offsets = ctx.from_host_i32(&offsets_i32, [host.num_experts + 1])?;
    let sorted_token_indices = ctx.from_host_i32(&sorted_tok_i32, [total_assignments])?;
    let sorted_weights = ctx.from_host_f32(&host.sorted_weights, [total_assignments])?;
    let inv_pos = ctx.from_host_i32(&inv_pos_i32, [total_assignments])?;

    Ok(MoeRoutingDevice {
        num_tokens: host.num_tokens,
        num_experts: host.num_experts,
        top_k: host.top_k,
        topk_indices,
        topk_weights,
        expert_counts,
        expert_offsets,
        sorted_token_indices,
        sorted_weights,
        inv_pos,
    })
}

/// Compute exact FP32 MoE router logits `[T, E]` (`hidden_states @ gate_weight^T`) over the
/// entire token sequence in a single GEMM with zero device-to-host readback on CUDA/Metal.
///
/// Temporary `[T, D]` and `[E, D]` FP32 casts are freed immediately inside an internal scope so
/// only the compact `[T, E]` FP32 logits stay live when feeding chunked
/// [`moe_route_topk_from_logits_device`] / [`moe_for_each_token_chunk_from_logits`].
pub fn moe_router_logits_f32(
    ctx: &StepCtx,
    hidden_states: &Tensor,
    gate_weight: &WeightTensor,
) -> Result<Tensor> {
    hidden_states.validate_live()?;
    if hidden_states.ndim() < 2 {
        return Err(Error::Config(format!(
            "nn::moe_router_logits_f32 expects rank >= 2 hidden_states, got {:?}",
            hidden_states.shape()
        )));
    }
    if gate_weight.shape.len() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_router_logits_f32 expects 2D [E, D] gate_weight, got {:?}",
            gate_weight.shape.as_slice()
        )));
    }
    let hidden_dim = hidden_states.dim(-1)?;
    let num_experts = gate_weight.shape[0];
    let gate_in = gate_weight.shape[1];
    if hidden_dim != gate_in {
        return Err(Error::Config(format!(
            "nn::moe_router_logits_f32 hidden_dim {hidden_dim} != gate_weight in_dim {gate_in}"
        )));
    }
    let num_tokens = hidden_states.numel() / hidden_dim;
    if num_tokens == 0 {
        return ctx.alloc([0, num_experts], DType::F32);
    }

    ctx.scoped_out([num_tokens, num_experts], DType::F32, |s, out| {
        let h_c = contiguous(s, hidden_states)?;
        let h_2d = h_c.view([num_tokens, hidden_dim])?;
        let h_f32 = to_dtype(s, &h_2d, DType::F32)?;
        let w_f32 = if s.engine().is_cuda() || s.engine().is_metal() || s.engine().is_dry_run() {
            to_dtype(s, gate_weight.as_tensor(), DType::F32)?
        } else {
            let w_vals = s.engine().read_weight_f32_cpu(gate_weight)?;
            s.from_host_f32(&w_vals, [num_experts, hidden_dim])?
        };
        let logits = bmm_nt_f32(s, &h_f32, &w_f32)?;
        copy_into(s, &logits, out)
    })
}

#[cfg(feature = "cuda")]
fn cuda_route_topk_device_inner(
    ctx: &StepCtx,
    op_name: &str,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    produce_logits: impl FnOnce(&StepCtx) -> Result<Tensor>,
) -> Result<MoeRoutingDevice> {
    let cuda = ctx.engine().cuda_inner()?;
    if !cuda.ops().has_moe_gpu_routing() {
        return Err(Error::Unsupported(format!(
            "CUDA nn::{op_name} requires sidecar GPU MoE routing kernels \
             (moe_topk_softmax + moe_permute + moe_grouped_gemm); refusing silent \
             host-readback fallback"
        )));
    }
    let t_i32 = i32::try_from(num_tokens)
        .map_err(|_| Error::Config(format!("nn::{op_name} num_tokens {num_tokens} overflows i32")))?;
    let e_i32 = i32::try_from(num_experts).map_err(|_| {
        Error::Config(format!("nn::{op_name} num_experts {num_experts} overflows i32"))
    })?;
    let k_i32 = i32::try_from(top_k)
        .map_err(|_| Error::Config(format!("nn::{op_name} top_k {top_k} overflows i32")))?;

    let total_assignments = num_tokens * top_k;
    let topk_indices = ctx.alloc([total_assignments], DType::I32)?;
    let topk_weights = ctx.alloc([total_assignments], DType::F32)?;
    let expert_counts = ctx.alloc([num_experts], DType::I32)?;
    let expert_offsets = ctx.alloc([num_experts + 1], DType::I32)?;
    let sorted_token_indices = ctx.alloc([total_assignments], DType::I32)?;
    let sorted_weights = ctx.alloc([total_assignments], DType::F32)?;
    let inv_pos = ctx.alloc([total_assignments], DType::I32)?;

    ctx.scope(|s| {
        let logits = produce_logits(s)?;
        // Resolve all VAs strictly AFTER all `alloc` / `contiguous` calls.
        let logits_va = cuda.resolve_va(&logits)?;
        let idx_va = cuda.resolve_va(&topk_indices)?;
        let w_va = cuda.resolve_va(&topk_weights)?;
        let counts_va = cuda.resolve_va(&expert_counts)?;
        let offsets_va = cuda.resolve_va(&expert_offsets)?;
        let sorted_tok_va = cuda.resolve_va(&sorted_token_indices)?;
        let sorted_w_va = cuda.resolve_va(&sorted_weights)?;
        let inv_va = cuda.resolve_va(&inv_pos)?;
        let stream = cuda.compute_stream();

        cuda.ops().moe_route_topk_f32(
            logits_va, idx_va, w_va, counts_va, t_i32, e_i32, k_i32, stream,
        )?;
        cuda.ops().moe_permute_indices_i32(
            idx_va,
            w_va,
            counts_va,
            offsets_va,
            sorted_tok_va,
            sorted_w_va,
            inv_va,
            t_i32,
            e_i32,
            k_i32,
            stream,
        )
    })?;

    Ok(MoeRoutingDevice {
        num_tokens,
        num_experts,
        top_k,
        topk_indices,
        topk_weights,
        expert_counts,
        expert_offsets,
        sorted_token_indices,
        sorted_weights,
        inv_pos,
    })
}

fn dry_run_routing_device(
    ctx: &StepCtx,
    input_dep: &Tensor,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<MoeRoutingDevice> {
    let total_assignments = num_tokens * top_k;
    let (topk_indices, topk_weights) = (
        ctx.alloc([total_assignments], DType::I32)?,
        ctx.alloc([total_assignments], DType::F32)?,
    );
    let (expert_counts, expert_offsets) = (
        ctx.alloc([num_experts], DType::I32)?,
        ctx.alloc([num_experts + 1], DType::I32)?,
    );
    let (sorted_token_indices, sorted_weights, inv_pos) = (
        ctx.alloc([total_assignments], DType::I32)?,
        ctx.alloc([total_assignments], DType::F32)?,
        ctx.alloc([total_assignments], DType::I32)?,
    );
    ctx.record_dry_run_op(
        "moe_route_topk_device",
        &[input_dep],
        &[
            &topk_indices,
            &topk_weights,
            &expert_counts,
            &expert_offsets,
            &sorted_token_indices,
            &sorted_weights,
            &inv_pos,
        ],
        None,
    );
    Ok(MoeRoutingDevice {
        num_tokens,
        num_experts,
        top_k,
        topk_indices,
        topk_weights,
        expert_counts,
        expert_offsets,
        sorted_token_indices,
        sorted_weights,
        inv_pos,
    })
}

/// GPU-native FP32 top-k MoE router operating directly on precomputed FP32 `logits` (`[T, E]`),
/// producing 100% device-resident [`MoeRoutingDevice`] tensors with zero host synchronization
/// or D2H readback on CUDA.
///
/// Refuses silent host-readback fallback on CUDA if GPU MoE routing kernels are unavailable.
pub fn moe_route_topk_from_logits_device(
    ctx: &StepCtx,
    logits_f32: &Tensor,
    top_k: usize,
) -> Result<MoeRoutingDevice> {
    logits_f32.validate_live()?;
    if logits_f32.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_route_topk_from_logits_device expects 2D [T, E] logits, got {:?}",
            logits_f32.shape()
        )));
    }
    if logits_f32.dtype() != DType::F32 {
        return Err(Error::Config(format!(
            "nn::moe_route_topk_from_logits_device expects F32 logits, got {}",
            logits_f32.dtype()
        )));
    }
    let (num_tokens, num_experts) = (logits_f32.dim(0)?, logits_f32.dim(1)?);
    if top_k == 0 || top_k > num_experts || top_k > 16 {
        return Err(Error::Config(format!(
            "nn::moe_route_topk_from_logits_device invalid top_k={top_k} for num_experts={num_experts} (supported: 1..=min(E, 16))"
        )));
    }

    let total_assignments = num_tokens * top_k;
    let _verify = ctx.enter_verified_op_bytes(
        "moe_route_topk_device",
        ((total_assignments * 5 + num_experts * 2 + 1) * 4) as u64,
        false,
    );

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        return cuda_route_topk_device_inner(
            ctx,
            "moe_route_topk_from_logits_device",
            num_tokens,
            num_experts,
            top_k,
            |s| contiguous(s, logits_f32),
        );
    }

    if ctx.engine().is_dry_run() {
        return dry_run_routing_device(ctx, logits_f32, num_tokens, num_experts, top_k);
    }

    // CPU / Metal reference path (CUDA always returns or errors above — never falls back here).
    debug_assert!(
        !ctx.engine().is_cuda(),
        "CUDA nn::moe_route_topk_from_logits_device must never reach host fallback"
    );
    let logits_host: Vec<f32> = if num_tokens == 0 {
        Vec::new()
    } else {
        ctx.scope(|s| {
            let logits_c = contiguous(s, logits_f32)?;
            s.to_host_f32(&logits_c)
        })?
    };
    let host = route_from_fp32_logits(&logits_host, num_tokens, num_experts, top_k)?;
    materialize_routing_device(ctx, &host)
}

/// GPU-native FP32 top-k MoE router (`HunyuanTopKGate`) producing 100% device-resident routing
/// tensors with zero host synchronization on CUDA (CUDA Graph capturable!).
///
/// Refuses silent host-readback fallback on CUDA if GPU MoE routing kernels are unavailable.
pub fn moe_route_topk_device(
    ctx: &StepCtx,
    hidden_states: &Tensor,
    gate_weight: &WeightTensor,
    top_k: usize,
) -> Result<MoeRoutingDevice> {
    hidden_states.validate_live()?;
    if hidden_states.ndim() < 2 {
        return Err(Error::Config(format!(
            "nn::moe_route_topk_device expects rank >= 2 hidden_states, got {:?}",
            hidden_states.shape()
        )));
    }
    if gate_weight.shape.len() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_route_topk_device expects 2D [E, D] gate_weight, got {:?}",
            gate_weight.shape.as_slice()
        )));
    }
    let hidden_dim = hidden_states.dim(-1)?;
    let num_experts = gate_weight.shape[0];
    let gate_in = gate_weight.shape[1];
    if hidden_dim != gate_in {
        return Err(Error::Config(format!(
            "nn::moe_route_topk_device hidden_dim {hidden_dim} != gate_weight in_dim {gate_in}"
        )));
    }
    if top_k == 0 || top_k > num_experts || top_k > 16 {
        return Err(Error::Config(format!(
            "nn::moe_route_topk_device invalid top_k={top_k} for num_experts={num_experts} (supported: 1..=min(E, 16))"
        )));
    }

    let num_tokens = hidden_states.numel() / hidden_dim;
    let total_assignments = num_tokens * top_k;
    let _verify = ctx.enter_verified_op_bytes(
        "moe_route_topk_device",
        ((total_assignments * 5 + num_experts * 2 + 1) * 4) as u64,
        false,
    );

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        return cuda_route_topk_device_inner(
            ctx,
            "moe_route_topk_device",
            num_tokens,
            num_experts,
            top_k,
            |s| {
                if num_tokens == 0 {
                    s.alloc([0, num_experts], DType::F32)
                } else {
                    let h_c = contiguous(s, hidden_states)?;
                    let h_2d = h_c.view([num_tokens, hidden_dim])?;
                    let h_f32 = to_dtype(s, &h_2d, DType::F32)?;
                    let w_f32 = to_dtype(s, gate_weight.as_tensor(), DType::F32)?;
                    bmm_nt_f32(s, &h_f32, &w_f32)
                }
            },
        );
    }

    if ctx.engine().is_dry_run() {
        return dry_run_routing_device(ctx, hidden_states, num_tokens, num_experts, top_k);
    }

    // CPU / Metal reference path (CUDA always returns or errors above — never falls back here).
    debug_assert!(
        !ctx.engine().is_cuda(),
        "CUDA nn::moe_route_topk_device must never reach host fallback"
    );
    let host = moe_route_topk(ctx, hidden_states, gate_weight, top_k)?;
    materialize_routing_device(ctx, &host)
}

/// Iterate over `x_flat` (`[T, D]`) and precomputed full-sequence FP32 `logits_f32` (`[T, E]`)
/// in lexical scratch scopes of at most `max_chunk_tokens` tokens, producing a fresh device-side
/// [`MoeRoutingDevice`] per chunk with zero D2H readback on CUDA.
///
/// Computing `logits_f32` once over all `T` tokens via [`moe_router_logits_f32`] guarantees
/// routing logits are invariant to `max_chunk_tokens` (eliminating M-dependent cuBLASLt
/// near-tie flips) while bounding per-chunk expert activation scratch to `O(max_chunk_tokens)`.
pub fn moe_for_each_token_chunk_from_logits(
    ctx: &StepCtx,
    x_flat: &Tensor,
    logits_f32: &Tensor,
    top_k: usize,
    max_chunk_tokens: usize,
    mut f: impl FnMut(&StepCtx, Range<usize>, &Tensor, &MoeRoutingDevice) -> Result<()>,
) -> Result<()> {
    x_flat.validate_live()?;
    logits_f32.validate_live()?;
    if x_flat.ndim() != 2 || logits_f32.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_for_each_token_chunk_from_logits expects 2D [T, D] x_flat and [T, E] logits, got x={:?}, logits={:?}",
            x_flat.shape(),
            logits_f32.shape()
        )));
    }
    let num_tokens = x_flat.dim(0)?;
    if logits_f32.dim(0)? != num_tokens {
        return Err(Error::Config(format!(
            "nn::moe_for_each_token_chunk_from_logits token mismatch: x={num_tokens}, logits={}",
            logits_f32.dim(0)?
        )));
    }
    if max_chunk_tokens == 0 {
        return Err(Error::Config(
            "nn::moe_for_each_token_chunk_from_logits max_chunk_tokens must be >= 1".into(),
        ));
    }
    if num_tokens == 0 {
        return Ok(());
    }
    if num_tokens <= max_chunk_tokens {
        return ctx.scope(|cs| {
            let routing = moe_route_topk_from_logits_device(cs, logits_f32, top_k)?;
            f(cs, 0..num_tokens, x_flat, &routing)
        });
    }
    ctx.chunked(num_tokens, max_chunk_tokens, |cs, range| {
        let x_sub = x_flat.narrow(0, range.start, range.len())?;
        let logits_sub = logits_f32.narrow(0, range.start, range.len())?;
        let routing = moe_route_topk_from_logits_device(cs, &logits_sub, top_k)?;
        f(cs, range, &x_sub, &routing)
    })
}

/// Compute full-sequence FP32 router logits once and execute `f` across bounded token chunks
/// (`<= max_chunk_tokens`) using device-side [`MoeRoutingDevice`].
pub fn moe_for_each_token_chunk(
    ctx: &StepCtx,
    x_flat: &Tensor,
    gate_weight: &WeightTensor,
    top_k: usize,
    max_chunk_tokens: usize,
    mut f: impl FnMut(&StepCtx, Range<usize>, &Tensor, &MoeRoutingDevice) -> Result<()>,
) -> Result<()> {
    x_flat.validate_live()?;
    if x_flat.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_for_each_token_chunk expects 2D [T, D] x_flat, got {:?}",
            x_flat.shape()
        )));
    }
    if max_chunk_tokens == 0 {
        return Err(Error::Config(
            "nn::moe_for_each_token_chunk max_chunk_tokens must be >= 1".into(),
        ));
    }
    let num_tokens = x_flat.dim(0)?;
    if num_tokens == 0 {
        return Ok(());
    }
    if num_tokens <= max_chunk_tokens {
        return ctx.scope(|cs| {
            let routing = moe_route_topk_device(cs, x_flat, gate_weight, top_k)?;
            f(cs, 0..num_tokens, x_flat, &routing)
        });
    }
    ctx.scope(|rs| {
        let logits_full = moe_router_logits_f32(rs, x_flat, gate_weight)?;
        moe_for_each_token_chunk_from_logits(
            rs,
            x_flat,
            &logits_full,
            top_k,
            max_chunk_tokens,
            |cs, range, x_sub, routing| f(cs, range, x_sub, routing),
        )
    })
}

/// Gather rows `[T, D] -> [T * K, D]` directly from device-resident [`MoeRoutingDevice`]
/// (`sorted_token_indices`) with zero H2D transfer on CUDA.
pub fn moe_gather_rows_device(
    ctx: &StepCtx,
    x: &Tensor,
    routing: &MoeRoutingDevice,
) -> Result<Tensor> {
    x.validate_live()?;
    routing.sorted_token_indices.validate_live()?;
    if x.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_gather_rows_device expects 2D [T, D] tensor, got {:?}",
            x.shape()
        )));
    }
    let (t, d) = (x.dim(0)?, x.dim(1)?);
    if t != routing.num_tokens {
        return Err(Error::Config(format!(
            "nn::moe_gather_rows_device token dim {t} != routing.num_tokens {}",
            routing.num_tokens
        )));
    }
    let total = routing.num_tokens * routing.top_k;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc([total, d], x_c.dtype())?;
    if total == 0 || d == 0 {
        return Ok(out);
    }
    let _verify = ctx.enter_verified_op("moe_gather_rows_device", &[&out]);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::moe_gather_rows_device requires BF16 input (got {}); \
                 refusing silent host-readback fallback",
                x_c.dtype()
            )));
        }
        let cols_i32 = i32::try_from(d).map_err(|_| {
            Error::Config(format!(
                "nn::moe_gather_rows_device cols {d} overflows i32"
            ))
        })?;
        let cuda = ctx.engine().cuda_inner()?;
        if !cuda.ops().has_moe_ops() {
            return Err(Error::Unsupported(
                "CUDA nn::moe_gather_rows_device requires sidecar gather_rows_bf16 kernel; \
                 refusing silent host-readback fallback"
                    .into(),
            ));
        }
        let src_va = cuda.resolve_va(&x_c)?;
        let idx_va = cuda.resolve_va(&routing.sorted_token_indices)?;
        let dst_va = cuda.resolve_va(&out)?;
        cuda.ops().gather_rows_bf16(
            src_va,
            idx_va,
            dst_va,
            total as i64,
            cols_i32,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    if ctx.record_dry_run_op("moe_gather_rows_device", &[&x_c, &routing.sorted_token_indices], &[&out], None) { return Ok(out); }

    // CPU / Metal reference path (CUDA always returns or errors above — never falls back here).
    debug_assert!(
        !ctx.engine().is_cuda(),
        "CUDA nn::moe_gather_rows_device must never reach host fallback"
    );
    let idx_bytes = ctx.to_host_bytes(&routing.sorted_token_indices)?;
    let indices: Vec<usize> = idx_bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    moe_gather_rows(ctx, &x_c, &indices)
}

/// Persistent Tensor Core BF16 Grouped GEMM across all routed experts in one CUDA Graph-capturable
/// launch: `Y[offsets[e]..offsets[e+1], N] = X[offsets[e]..offsets[e+1], K] @ W[e, N, K]^T + B?[e, N]`.
///
/// `weights_stacked` has shape `[E, N, K]` (`BF16` on CUDA; `BF16` or `F32` on CPU).
pub fn moe_grouped_gemm_bf16(
    ctx: &StepCtx,
    x_sorted: &Tensor,
    weights_stacked: &WeightTensor,
    biases_stacked: Option<&WeightTensor>,
    routing: &MoeRoutingDevice,
) -> Result<Tensor> {
    x_sorted.validate_live()?;
    routing.expert_offsets.validate_live()?;
    if x_sorted.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_bf16 expects 2D [T*K, K] input, got {:?}",
            x_sorted.shape()
        )));
    }
    if weights_stacked.shape.len() != 3 {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_bf16 expects 3D [E, N, K] stacked weights, got {:?}",
            weights_stacked.shape.as_slice()
        )));
    }
    let total_tokens = routing.num_tokens * routing.top_k;
    let (rows, k_in) = (x_sorted.dim(0)?, x_sorted.dim(1)?);
    let (e_w, n_out, k_w) = (
        weights_stacked.shape[0],
        weights_stacked.shape[1],
        weights_stacked.shape[2],
    );
    if rows != total_tokens || e_w != routing.num_experts || k_w != k_in {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_bf16 shape mismatch: x=[{rows},{k_in}], w=[{e_w},{n_out},{k_w}], routing=(T*K={total_tokens}, E={})",
            routing.num_experts
        )));
    }
    if let Some(b) = biases_stacked
        && b.shape.as_slice() != [routing.num_experts, n_out]
    {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_bf16 bias shape {:?} != [{}, {n_out}]",
            b.shape.as_slice(),
            routing.num_experts
        )));
    }

    let x_c = contiguous(ctx, x_sorted)?;
    let out = ctx.alloc([total_tokens, n_out], x_c.dtype())?;
    if total_tokens == 0 || n_out == 0 || k_in == 0 {
        return Ok(out);
    }
    let _verify = ctx.enter_verified_op("moe_grouped_gemm", &[&out]);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::Bf16 || weights_stacked.dtype != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::moe_grouped_gemm_bf16 requires BF16 input & weights (got x={}, w={})",
                x_c.dtype(),
                weights_stacked.dtype
            )));
        }
        if let Some(b) = biases_stacked
            && b.dtype != DType::Bf16
        {
            return Err(Error::Unsupported(format!(
                "CUDA nn::moe_grouped_gemm_bf16 requires BF16 bias (got {})",
                b.dtype
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(&x_c)?;
        let w_va = cuda.resolve_va(weights_stacked.as_tensor())?;
        let b_va = match biases_stacked {
            Some(b) => Some(cuda.resolve_va(b.as_tensor())?),
            None => None,
        };
        let off_va = cuda.resolve_va(&routing.expert_offsets)?;
        let y_va = cuda.resolve_va(&out)?;
        cuda.ops().moe_grouped_gemm_bf16(
            x_va,
            Some(w_va),
            None,
            b_va,
            None,
            off_va,
            y_va,
            i32::try_from(routing.num_experts)
                .map_err(|_| Error::Config("num_experts overflows i32".into()))?,
            i32::try_from(total_tokens)
                .map_err(|_| Error::Config("total_tokens overflows i32".into()))?,
            i32::try_from(n_out).map_err(|_| Error::Config("n_out overflows i32".into()))?,
            i32::try_from(k_in).map_err(|_| Error::Config("k_in overflows i32".into()))?,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    if ctx.record_dry_run_op("moe_grouped_gemm", &[&x_c, &routing.expert_offsets], &[&out], None) { return Ok(out); }

    // CPU / Metal reference path (CUDA always executes on-device or returns Err above;
    // never silently falls back to host offset readback).
    debug_assert!(
        !ctx.engine().is_cuda(),
        "CUDA nn::moe_grouped_gemm_bf16 must never reach host fallback"
    );
    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let w_vals = ctx.engine().read_weight_f32_cpu(weights_stacked)?;
    let b_vals = match biases_stacked {
        Some(b) => Some(ctx.engine().read_weight_f32_cpu(b)?),
        None => None,
    };
    let off_bytes = ctx.to_host_bytes(&routing.expert_offsets)?;
    let offsets: Vec<usize> = off_bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let mut y_vals = vec![0.0f32; total_tokens * n_out];
    for e in 0..routing.num_experts {
        let start = offsets[e];
        let end = offsets[e + 1];
        let w_base = e * n_out * k_in;
        for r in start..end {
            let x_row = &x_vals[r * k_in..(r + 1) * k_in];
            let y_row = &mut y_vals[r * n_out..(r + 1) * n_out];
            for o in 0..n_out {
                let mut acc = b_vals.as_ref().map_or(0.0f32, |b| b[e * n_out + o]);
                let w_row = &w_vals[w_base + o * k_in..w_base + (o + 1) * k_in];
                for ki in 0..k_in {
                    acc += x_row[ki] * w_row[ki];
                }
                y_row[o] = acc;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &y_vals)?;
    Ok(out)
}

/// Whether the active CUDA sidecar exports the full zero-D2H device-side MoE pipeline
/// (`moe_topk_softmax`, `moe_permute`, `gather_rows_bf16`, `moe_grouped_gemm`, and `moe_combine`).
#[inline]
pub fn has_moe_device_grouped_gemm(ctx: &StepCtx) -> bool {
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda()
        && let Ok(cuda) = ctx.engine().cuda_inner()
    {
        return cuda.ops().has_moe_gpu_routing() && cuda.ops().has_moe_ops();
    }
    let _ = ctx;
    false
}

/// Whether the active CUDA sidecar exports the fused SwiGLU MoE Grouped GEMM kernel
/// (`strassen_moe_grouped_gemm_swiglu_bf16`) alongside the full device-side MoE pipeline.
#[inline]
pub fn has_moe_grouped_gemm_swiglu(ctx: &StepCtx) -> bool {
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda()
        && let Ok(cuda) = ctx.engine().cuda_inner()
    {
        return cuda.ops().has_moe_grouped_gemm_swiglu()
            && cuda.ops().has_moe_gpu_routing()
            && cuda.ops().has_moe_ops();
    }
    let _ = ctx;
    false
}

/// Persistent Tensor Core BF16 Grouped GEMM with fused exact IEEE FP32 SwiGLU epilogue
/// (`strassen_moe_grouped_gemm_swiglu_bf16`): computes `[total_tokens, 2 * inter_dim]` expert
/// projection and reduces directly to `[total_tokens, inter_dim]` in ONE launch, eliminating the
/// `[total_tokens, 2 * inter_dim]` intermediate HBM write/read.
///
/// Set `gate_first = false` for `[up | gate]` layout (Hunyuan-Image-3: `up * silu(gate)`), or
/// `gate_first = true` for `[gate | up]` layout (`silu(gate) * up`).
///
/// Automatically falls back to [`moe_grouped_gemm_bf16`] + [`swiglu`] on older CUDA sidecars
/// and executes an exact FP32 reference implementation on CPU.
pub fn moe_grouped_gemm_swiglu_bf16(
    ctx: &StepCtx,
    x_sorted: &Tensor,
    weights_stacked: &WeightTensor,
    biases_stacked: Option<&WeightTensor>,
    routing: &MoeRoutingDevice,
    gate_first: bool,
) -> Result<Tensor> {
    x_sorted.validate_live()?;
    routing.expert_offsets.validate_live()?;
    if x_sorted.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_swiglu_bf16 expects 2D [T*K, K] input, got {:?}",
            x_sorted.shape()
        )));
    }
    if weights_stacked.shape.len() != 3 {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_swiglu_bf16 expects 3D [E, 2*inter_dim, K] stacked weights, got {:?}",
            weights_stacked.shape.as_slice()
        )));
    }
    let total_tokens = routing.num_tokens * routing.top_k;
    let (rows, k_in) = (x_sorted.dim(0)?, x_sorted.dim(1)?);
    let (e_w, n_out, k_w) = (
        weights_stacked.shape[0],
        weights_stacked.shape[1],
        weights_stacked.shape[2],
    );
    if rows != total_tokens || e_w != routing.num_experts || k_w != k_in || !n_out.is_multiple_of(2)
    {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_swiglu_bf16 shape mismatch: x=[{rows},{k_in}], w=[{e_w},{n_out},{k_w}], routing=(T*K={total_tokens}, E={})",
            routing.num_experts
        )));
    }
    let inter_dim = n_out / 2;
    if let Some(b) = biases_stacked
        && b.shape.as_slice() != [routing.num_experts, n_out]
    {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_swiglu_bf16 bias shape {:?} != [{}, {n_out}]",
            b.shape.as_slice(),
            routing.num_experts
        )));
    }

    let x_c = contiguous(ctx, x_sorted)?;
    if total_tokens == 0 || inter_dim == 0 || k_in == 0 {
        return ctx.alloc([total_tokens, inter_dim], x_c.dtype());
    }
    let _verify = ctx.enter_verified_op_bytes("moe_grouped_gemm_swiglu", (total_tokens * inter_dim * x_c.dtype().byte_size()) as u64, false);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::Bf16 || weights_stacked.dtype != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::moe_grouped_gemm_swiglu_bf16 requires BF16 input & weights (got x={}, w={})",
                x_c.dtype(),
                weights_stacked.dtype
            )));
        }
        if let Some(b) = biases_stacked
            && b.dtype != DType::Bf16
        {
            return Err(Error::Unsupported(format!(
                "CUDA nn::moe_grouped_gemm_swiglu_bf16 requires BF16 bias (got {})",
                b.dtype
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        if !cuda.ops().has_moe_grouped_gemm_swiglu() {
            return ctx.scoped_out([total_tokens, inter_dim], DType::Bf16, |s, out| {
                let gate_up =
                    moe_grouped_gemm_bf16(s, &x_c, weights_stacked, biases_stacked, routing)?;
                let act = swiglu(s, &gate_up, gate_first)?;
                copy_into(s, &act, out)
            });
        }
        let out = ctx.alloc([total_tokens, inter_dim], x_c.dtype())?;
        // Resolve all VAs strictly AFTER all `alloc` / `contiguous` calls.
        let x_va = cuda.resolve_va(&x_c)?;
        let w_va = cuda.resolve_va(weights_stacked.as_tensor())?;
        let b_va = match biases_stacked {
            Some(b) => Some(cuda.resolve_va(b.as_tensor())?),
            None => None,
        };
        let off_va = cuda.resolve_va(&routing.expert_offsets)?;
        let y_va = cuda.resolve_va(&out)?;
        cuda.ops().moe_grouped_gemm_swiglu_bf16(
            x_va,
            Some(w_va),
            None,
            b_va,
            None,
            off_va,
            y_va,
            i32::try_from(routing.num_experts)
                .map_err(|_| Error::Config("num_experts overflows i32".into()))?,
            i32::try_from(total_tokens)
                .map_err(|_| Error::Config("total_tokens overflows i32".into()))?,
            i32::try_from(inter_dim)
                .map_err(|_| Error::Config("inter_dim overflows i32".into()))?,
            i32::try_from(k_in).map_err(|_| Error::Config("k_in overflows i32".into()))?,
            gate_first,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let out = ctx.alloc([total_tokens, inter_dim], x_c.dtype())?;
    if ctx.record_dry_run_op("moe_grouped_gemm_swiglu", &[&x_c, &routing.expert_offsets], &[&out], None) { return Ok(out); }
    // CPU / Metal reference path (CUDA always executes on-device or returns Err above;
    // never silently falls back to host offset readback).
    debug_assert!(
        !ctx.engine().is_cuda(),
        "CUDA nn::moe_grouped_gemm_swiglu_bf16 must never reach host fallback"
    );
    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let w_vals = ctx.engine().read_weight_f32_cpu(weights_stacked)?;
    let b_vals = match biases_stacked {
        Some(b) => Some(ctx.engine().read_weight_f32_cpu(b)?),
        None => None,
    };
    let off_bytes = ctx.to_host_bytes(&routing.expert_offsets)?;
    let offsets: Vec<usize> = off_bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let mut y_vals = vec![0.0f32; total_tokens * inter_dim];
    for e in 0..routing.num_experts {
        let start = offsets[e];
        let end = offsets[e + 1];
        let w0_base = e * n_out * k_in;
        let w1_base = w0_base + inter_dim * k_in;
        for r in start..end {
            let x_row = &x_vals[r * k_in..(r + 1) * k_in];
            let y_row = &mut y_vals[r * inter_dim..(r + 1) * inter_dim];
            for o in 0..inter_dim {
                let mut v0 = b_vals.as_ref().map_or(0.0f32, |b| b[e * n_out + o]);
                let mut v1 = b_vals
                    .as_ref()
                    .map_or(0.0f32, |b| b[e * n_out + inter_dim + o]);
                let w0_row = &w_vals[w0_base + o * k_in..w0_base + (o + 1) * k_in];
                let w1_row = &w_vals[w1_base + o * k_in..w1_base + (o + 1) * k_in];
                for ki in 0..k_in {
                    v0 += x_row[ki] * w0_row[ki];
                    v1 += x_row[ki] * w1_row[ki];
                }
                let (g, u) = if gate_first { (v0, v1) } else { (v1, v0) };
                y_row[o] = (g / (1.0f32 + (-g).exp())) * u;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &y_vals)?;
    Ok(out)
}

/// Persistent Tensor Core BF16 Grouped GEMM operating over per-expert pinned [`WeightTensor`]
/// pointers (`weights[e]`: optional `[n_out, k_in]`, with `None` permitted for inactive experts
/// whose `expert_offsets[e] == expert_offsets[e + 1]`).
pub fn moe_grouped_gemm_ptrs_bf16(
    ctx: &StepCtx,
    x_sorted: &Tensor,
    weights: &[Option<&WeightTensor>],
    biases: Option<&[Option<&WeightTensor>]>,
    expert_offsets: &Tensor,
    n_out: usize,
) -> Result<Tensor> {
    x_sorted.validate_live()?;
    expert_offsets.validate_live()?;
    if x_sorted.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_ptrs_bf16 expects 2D [total_tokens, K] input, got {:?}",
            x_sorted.shape()
        )));
    }
    let num_experts = weights.len();
    if num_experts == 0 || expert_offsets.shape() != [num_experts + 1] || expert_offsets.dtype() != DType::I32 {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_ptrs_bf16 expects I32 expert_offsets [{}], got {:?} ({})",
            num_experts + 1,
            expert_offsets.shape(),
            expert_offsets.dtype()
        )));
    }
    let (total_tokens, k_in) = (x_sorted.dim(0)?, x_sorted.dim(1)?);
    if let Some(bs) = biases
        && bs.len() != num_experts
    {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_ptrs_bf16 biases len {} != num_experts {num_experts}",
            bs.len()
        )));
    }
    for (e, w_opt) in weights.iter().enumerate() {
        if let Some(w) = w_opt
            && w.shape.as_slice() != [n_out, k_in]
        {
            return Err(Error::Config(format!(
                "nn::moe_grouped_gemm_ptrs_bf16 expert {e} weight shape {:?} != [{n_out}, {k_in}]",
                w.shape.as_slice()
            )));
        }
    }
    if let Some(bs) = biases {
        for (e, b_opt) in bs.iter().enumerate() {
            if let Some(b) = b_opt
                && b.shape.as_slice() != [n_out]
            {
                return Err(Error::Config(format!(
                    "nn::moe_grouped_gemm_ptrs_bf16 expert {e} bias shape {:?} != [{n_out}]",
                    b.shape.as_slice()
                )));
            }
        }
    }
    if total_tokens == 0 || n_out == 0 || k_in == 0 {
        return ctx.alloc([total_tokens, n_out], x_sorted.dtype());
    }
    let _verify = ctx.enter_verified_op_bytes("moe_grouped_gemm", (total_tokens * n_out * x_sorted.dtype().byte_size()) as u64, false);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_sorted.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::moe_grouped_gemm_ptrs_bf16 requires BF16 input (got {})",
                x_sorted.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let mut w_vas = Vec::with_capacity(num_experts);
        for (e, w_opt) in weights.iter().enumerate() {
            match w_opt {
                Some(w) => {
                    if w.dtype != DType::Bf16 {
                        return Err(Error::Unsupported(format!(
                            "CUDA nn::moe_grouped_gemm_ptrs_bf16 expert {e} requires BF16 weight (got {})",
                            w.dtype
                        )));
                    }
                    w_vas.push(cuda.resolve_va(w.as_tensor())?);
                }
                None => w_vas.push(0u64),
            }
        }
        let b_vas = match biases {
            Some(bs) => {
                let mut v = Vec::with_capacity(num_experts);
                for (e, b_opt) in bs.iter().enumerate() {
                    match b_opt {
                        Some(b) => {
                            if b.dtype != DType::Bf16 {
                                return Err(Error::Unsupported(format!(
                                    "CUDA nn::moe_grouped_gemm_ptrs_bf16 expert {e} requires BF16 bias (got {})",
                                    b.dtype
                                )));
                            }
                            v.push(cuda.resolve_va(b.as_tensor())?);
                        }
                        None => v.push(0u64),
                    }
                }
                Some(v)
            }
            None => None,
        };
        return ctx.scoped_out([total_tokens, n_out], DType::Bf16, |s, out| {
            let x_c = contiguous(s, x_sorted)?;
            let w_ptrs_dev = s.from_host_u64(&w_vas, [num_experts])?;
            let b_ptrs_dev = match &b_vas {
                Some(v) => Some(s.from_host_u64(v, [num_experts])?),
                None => None,
            };
            // Resolve all VAs strictly AFTER all scratch allocations!
            let x_va = cuda.resolve_va(&x_c)?;
            let w_ptrs_va = cuda.resolve_va(&w_ptrs_dev)?;
            let b_ptrs_va = match &b_ptrs_dev {
                Some(t) => Some(cuda.resolve_va(t)?),
                None => None,
            };
            let off_va = cuda.resolve_va(expert_offsets)?;
            let y_va = cuda.resolve_va(out)?;
            cuda.ops().moe_grouped_gemm_bf16(
                x_va,
                None,
                Some(w_ptrs_va),
                None,
                b_ptrs_va,
                off_va,
                y_va,
                i32::try_from(num_experts)
                    .map_err(|_| Error::Config("num_experts overflows i32".into()))?,
                i32::try_from(total_tokens)
                    .map_err(|_| Error::Config("total_tokens overflows i32".into()))?,
                i32::try_from(n_out).map_err(|_| Error::Config("n_out overflows i32".into()))?,
                i32::try_from(k_in).map_err(|_| Error::Config("k_in overflows i32".into()))?,
                cuda.compute_stream(),
            )
        });
    }

    let x_c = contiguous(ctx, x_sorted)?;
    let out = ctx.alloc([total_tokens, n_out], x_c.dtype())?;
    if ctx.record_dry_run_op("moe_grouped_gemm", &[&x_c, expert_offsets], &[&out], None) { return Ok(out); }
    // CPU / Metal reference path (CUDA always executes on-device or returns Err above;
    // never silently falls back to host offset readback).
    debug_assert!(
        !ctx.engine().is_cuda(),
        "CUDA nn::moe_grouped_gemm_ptrs_bf16 must never reach host fallback"
    );
    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let off_bytes = ctx.to_host_bytes(expert_offsets)?;
    let offsets: Vec<usize> = off_bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let mut y_vals = vec![0.0f32; total_tokens * n_out];
    for e in 0..num_experts {
        let start = offsets[e];
        let end = offsets[e + 1];
        if start >= end {
            continue;
        }
        let w = weights[e].ok_or_else(|| {
            Error::Config(format!(
                "nn::moe_grouped_gemm_ptrs_bf16 missing weight for active expert {e}"
            ))
        })?;
        let w_vals = ctx.engine().read_weight_f32_cpu(w)?;
        let b_vals = match biases.and_then(|bs| bs[e]) {
            Some(b) => Some(ctx.engine().read_weight_f32_cpu(b)?),
            None => None,
        };
        for r in start..end {
            let x_row = &x_vals[r * k_in..(r + 1) * k_in];
            let y_row = &mut y_vals[r * n_out..(r + 1) * n_out];
            for o in 0..n_out {
                let mut acc = b_vals.as_ref().map_or(0.0f32, |b| b[o]);
                let w_row = &w_vals[o * k_in..(o + 1) * k_in];
                for ki in 0..k_in {
                    acc += x_row[ki] * w_row[ki];
                }
                y_row[o] = acc;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &y_vals)?;
    Ok(out)
}

/// Persistent Tensor Core BF16 Grouped GEMM with fused exact IEEE FP32 SwiGLU epilogue operating
/// over per-expert pinned [`WeightTensor`] pointers (`weights[e]`: optional `[2 * inter_dim, k_in]`,
/// with `None` permitted for inactive experts whose `expert_offsets[e] == expert_offsets[e + 1]`).
///
/// Set `gate_first = false` for `[up | gate]` layout (Hunyuan-Image-3: `up * silu(gate)`), or
/// `gate_first = true` for `[gate | up]` layout (`silu(gate) * up`).
pub fn moe_grouped_gemm_swiglu_ptrs_bf16(
    ctx: &StepCtx,
    x_sorted: &Tensor,
    weights: &[Option<&WeightTensor>],
    biases: Option<&[Option<&WeightTensor>]>,
    expert_offsets: &Tensor,
    inter_dim: usize,
    gate_first: bool,
) -> Result<Tensor> {
    x_sorted.validate_live()?;
    expert_offsets.validate_live()?;
    if x_sorted.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_swiglu_ptrs_bf16 expects 2D [total_tokens, K] input, got {:?}",
            x_sorted.shape()
        )));
    }
    let num_experts = weights.len();
    if num_experts == 0 || expert_offsets.shape() != [num_experts + 1] || expert_offsets.dtype() != DType::I32 {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_swiglu_ptrs_bf16 expects I32 expert_offsets [{}], got {:?} ({})",
            num_experts + 1,
            expert_offsets.shape(),
            expert_offsets.dtype()
        )));
    }
    let (total_tokens, k_in) = (x_sorted.dim(0)?, x_sorted.dim(1)?);
    let n_out = inter_dim
        .checked_mul(2)
        .ok_or_else(|| Error::Config("inter_dim * 2 overflow".into()))?;
    if let Some(bs) = biases
        && bs.len() != num_experts
    {
        return Err(Error::Config(format!(
            "nn::moe_grouped_gemm_swiglu_ptrs_bf16 biases len {} != num_experts {num_experts}",
            bs.len()
        )));
    }
    for (e, w_opt) in weights.iter().enumerate() {
        if let Some(w) = w_opt
            && w.shape.as_slice() != [n_out, k_in]
        {
            return Err(Error::Config(format!(
                "nn::moe_grouped_gemm_swiglu_ptrs_bf16 expert {e} weight shape {:?} != [{n_out}, {k_in}]",
                w.shape.as_slice()
            )));
        }
    }
    if let Some(bs) = biases {
        for (e, b_opt) in bs.iter().enumerate() {
            if let Some(b) = b_opt
                && b.shape.as_slice() != [n_out]
            {
                return Err(Error::Config(format!(
                    "nn::moe_grouped_gemm_swiglu_ptrs_bf16 expert {e} bias shape {:?} != [{n_out}]",
                    b.shape.as_slice()
                )));
            }
        }
    }
    if total_tokens == 0 || inter_dim == 0 || k_in == 0 {
        return ctx.alloc([total_tokens, inter_dim], x_sorted.dtype());
    }
    let _verify = ctx.enter_verified_op_bytes("moe_grouped_gemm_swiglu", (total_tokens * inter_dim * x_sorted.dtype().byte_size()) as u64, false);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_sorted.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::moe_grouped_gemm_swiglu_ptrs_bf16 requires BF16 input (got {})",
                x_sorted.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        if !cuda.ops().has_moe_grouped_gemm_swiglu() {
            return ctx.scoped_out([total_tokens, inter_dim], DType::Bf16, |s, out| {
                let gate_up =
                    moe_grouped_gemm_ptrs_bf16(s, x_sorted, weights, biases, expert_offsets, n_out)?;
                let act = swiglu(s, &gate_up, gate_first)?;
                copy_into(s, &act, out)
            });
        }
        let mut w_vas = Vec::with_capacity(num_experts);
        for (e, w_opt) in weights.iter().enumerate() {
            match w_opt {
                Some(w) => {
                    if w.dtype != DType::Bf16 {
                        return Err(Error::Unsupported(format!(
                            "CUDA nn::moe_grouped_gemm_swiglu_ptrs_bf16 expert {e} requires BF16 weight (got {})",
                            w.dtype
                        )));
                    }
                    w_vas.push(cuda.resolve_va(w.as_tensor())?);
                }
                None => w_vas.push(0u64),
            }
        }
        let b_vas = match biases {
            Some(bs) => {
                let mut v = Vec::with_capacity(num_experts);
                for (e, b_opt) in bs.iter().enumerate() {
                    match b_opt {
                        Some(b) => {
                            if b.dtype != DType::Bf16 {
                                return Err(Error::Unsupported(format!(
                                    "CUDA nn::moe_grouped_gemm_swiglu_ptrs_bf16 expert {e} requires BF16 bias (got {})",
                                    b.dtype
                                )));
                            }
                            v.push(cuda.resolve_va(b.as_tensor())?);
                        }
                        None => v.push(0u64),
                    }
                }
                Some(v)
            }
            None => None,
        };
        return ctx.scoped_out([total_tokens, inter_dim], DType::Bf16, |s, out| {
            let x_c = contiguous(s, x_sorted)?;
            let w_ptrs_dev = s.from_host_u64(&w_vas, [num_experts])?;
            let b_ptrs_dev = match &b_vas {
                Some(v) => Some(s.from_host_u64(v, [num_experts])?),
                None => None,
            };
            // Resolve all VAs strictly AFTER all scratch allocations!
            let x_va = cuda.resolve_va(&x_c)?;
            let w_ptrs_va = cuda.resolve_va(&w_ptrs_dev)?;
            let b_ptrs_va = match &b_ptrs_dev {
                Some(t) => Some(cuda.resolve_va(t)?),
                None => None,
            };
            let off_va = cuda.resolve_va(expert_offsets)?;
            let y_va = cuda.resolve_va(out)?;
            cuda.ops().moe_grouped_gemm_swiglu_bf16(
                x_va,
                None,
                Some(w_ptrs_va),
                None,
                b_ptrs_va,
                off_va,
                y_va,
                i32::try_from(num_experts)
                    .map_err(|_| Error::Config("num_experts overflows i32".into()))?,
                i32::try_from(total_tokens)
                    .map_err(|_| Error::Config("total_tokens overflows i32".into()))?,
                i32::try_from(inter_dim)
                    .map_err(|_| Error::Config("inter_dim overflows i32".into()))?,
                i32::try_from(k_in).map_err(|_| Error::Config("k_in overflows i32".into()))?,
                gate_first,
                cuda.compute_stream(),
            )
        });
    }

    let x_c = contiguous(ctx, x_sorted)?;
    let out = ctx.alloc([total_tokens, inter_dim], x_c.dtype())?;
    if ctx.record_dry_run_op("moe_grouped_gemm_swiglu", &[&x_c, expert_offsets], &[&out], None) { return Ok(out); }
    // CPU / Metal reference path (CUDA always executes on-device or returns Err above;
    // never silently falls back to host offset readback).
    debug_assert!(
        !ctx.engine().is_cuda(),
        "CUDA nn::moe_grouped_gemm_swiglu_ptrs_bf16 must never reach host fallback"
    );
    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let off_bytes = ctx.to_host_bytes(expert_offsets)?;
    let offsets: Vec<usize> = off_bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let mut y_vals = vec![0.0f32; total_tokens * inter_dim];
    for e in 0..num_experts {
        let start = offsets[e];
        let end = offsets[e + 1];
        if start >= end {
            continue;
        }
        let w = weights[e].ok_or_else(|| {
            Error::Config(format!(
                "nn::moe_grouped_gemm_swiglu_ptrs_bf16 missing weight for active expert {e}"
            ))
        })?;
        let w_vals = ctx.engine().read_weight_f32_cpu(w)?;
        let b_vals = match biases.and_then(|bs| bs[e]) {
            Some(b) => Some(ctx.engine().read_weight_f32_cpu(b)?),
            None => None,
        };
        let w1_base = inter_dim * k_in;
        for r in start..end {
            let x_row = &x_vals[r * k_in..(r + 1) * k_in];
            let y_row = &mut y_vals[r * inter_dim..(r + 1) * inter_dim];
            for o in 0..inter_dim {
                let mut v0 = b_vals.as_ref().map_or(0.0f32, |b| b[o]);
                let mut v1 = b_vals.as_ref().map_or(0.0f32, |b| b[inter_dim + o]);
                let w0_row = &w_vals[o * k_in..(o + 1) * k_in];
                let w1_row = &w_vals[w1_base + o * k_in..w1_base + (o + 1) * k_in];
                for ki in 0..k_in {
                    v0 += x_row[ki] * w0_row[ki];
                    v1 += x_row[ki] * w1_row[ki];
                }
                let (g, u) = if gate_first { (v0, v1) } else { (v1, v0) };
                y_row[o] = (g / (1.0f32 + (-g).exp())) * u;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &y_vals)?;
    Ok(out)
}

/// Combine sorted expert outputs `[T * K, D]` back into `[T, D]` directly using device-resident
/// [`MoeRoutingDevice`] (`inv_pos` and `topk_weights`) with zero H2D transfer on CUDA.
pub fn moe_combine_scatter_add_device(
    ctx: &StepCtx,
    expert_outputs: &Tensor,
    routing: &MoeRoutingDevice,
) -> Result<Tensor> {
    expert_outputs.validate_live()?;
    routing.inv_pos.validate_live()?;
    routing.topk_weights.validate_live()?;
    if expert_outputs.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_combine_scatter_add_device expects 2D [T*K, D] tensor, got {:?}",
            expert_outputs.shape()
        )));
    }
    let expected_rows = routing.num_tokens * routing.top_k;
    let (rows, d) = (expert_outputs.dim(0)?, expert_outputs.dim(1)?);
    if rows != expected_rows {
        return Err(Error::Config(format!(
            "nn::moe_combine_scatter_add_device rows {rows} != T*K ({expected_rows})"
        )));
    }
    let dtype = expert_outputs.dtype();
    if routing.num_tokens == 0 || d == 0 {
        return ctx.alloc([routing.num_tokens, d], dtype);
    }
    let _verify = ctx.enter_verified_op_bytes("moe_combine_scatter_add_device", (routing.num_tokens * d * dtype.byte_size()) as u64, false);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if dtype != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::moe_combine_scatter_add_device requires BF16 expert_outputs (got {dtype}); \
                 refusing silent host-readback fallback"
            )));
        }
        let topk_i32 = i32::try_from(routing.top_k).map_err(|_| {
            Error::Config(format!(
                "nn::moe_combine_scatter_add_device top_k {} overflows i32",
                routing.top_k
            ))
        })?;
        let cols_i32 = i32::try_from(d).map_err(|_| {
            Error::Config(format!(
                "nn::moe_combine_scatter_add_device cols {d} overflows i32"
            ))
        })?;
        let cuda = ctx.engine().cuda_inner()?;
        if !cuda.ops().has_moe_ops() {
            return Err(Error::Unsupported(
                "CUDA nn::moe_combine_scatter_add_device requires sidecar moe_combine kernel; \
                 refusing silent host-readback fallback"
                    .into(),
            ));
        }
        let out = ctx.alloc([routing.num_tokens, d], dtype)?;
        let exp_c = contiguous(ctx, expert_outputs)?;
        let exp_va = cuda.resolve_va(&exp_c)?;
        let pos_va = cuda.resolve_va(&routing.inv_pos)?;
        let w_va = cuda.resolve_va(&routing.topk_weights)?;
        let out_va = cuda.resolve_va(&out)?;
        cuda.ops().moe_combine_bf16(
            exp_va,
            pos_va,
            w_va,
            out_va,
            routing.num_tokens as i64,
            topk_i32,
            cols_i32,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    if ctx.engine().is_dry_run() {
        let exp_c = contiguous(ctx, expert_outputs)?;
        let out = ctx.alloc([routing.num_tokens, d], dtype)?;
        ctx.record_dry_run_op("moe_combine_scatter_add_device", &[&exp_c, &routing.inv_pos, &routing.topk_weights], &[&out], None);
        return Ok(out);
    }

    // CPU / Metal reference path (CUDA always executes on-device or returns Err above;
    // never silently falls back to host readback).
    debug_assert!(
        !ctx.engine().is_cuda(),
        "CUDA nn::moe_combine_scatter_add_device must never reach host fallback"
    );
    let exp_c = contiguous(ctx, expert_outputs)?;
    let exp_vals = ctx.to_host_f32(&exp_c)?;
    let inv_bytes = ctx.to_host_bytes(&routing.inv_pos)?;
    let inv_pos: Vec<usize> = inv_bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let w_vals = ctx.to_host_f32(&routing.topk_weights)?;
    let mut acc = vec![0.0f32; routing.num_tokens * d];
    for tok in 0..routing.num_tokens {
        for slot in 0..routing.top_k {
            let orig = tok * routing.top_k + slot;
            let pos = inv_pos[orig];
            let w = w_vals[orig];
            let src_row = &exp_vals[pos * d..(pos + 1) * d];
            let dst_row = &mut acc[tok * d..(tok + 1) * d];
            for c in 0..d {
                dst_row[c] += src_row[c] * w;
            }
        }
    }
    let out_f32 = ctx.from_host_f32(&acc, [routing.num_tokens, d])?;
    if dtype == DType::F32 {
        Ok(out_f32)
    } else {
        to_dtype(ctx, &out_f32, dtype)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use super::*;
    use crate::kernels::SmArch;
    use crate::v1::engine::Engine;
    use crate::v1::weights::WeightLoader;

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn embedding_lookup_and_scatter_rows_exact() {
        let engine = Engine::cpu(SmArch::Sm89);
        let mut map = BTreeMap::new();
        // Vocab 5 x dim 3
        let w_vals: Vec<f32> = (0..15).map(|i| i as f32).collect();
        map.insert("wte.weight".to_owned(), f32_to_le_bytes(&w_vals));
        let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), map, 0);
        let wte = loader
            .pinned_group("emb", |g| g.tensor_dtype("wte.weight", [5, 3], DType::F32))
            .unwrap();

        let ctx = StepCtx::with_engine(engine, 64 * 1024).unwrap();
        let looked_up = embedding_lookup(&ctx, &wte, &[3, 1, 2, 0]).unwrap();
        assert_eq!(looked_up.shape(), &[4, 3]);
        assert_eq!(
            ctx.to_host_f32(&looked_up).unwrap(),
            vec![9.0, 10.0, 11.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0, 1.0, 2.0]
        );

        // Out-of-bounds token ID fails loudly.
        assert!(embedding_lookup(&ctx, &wte, &[5]).is_err());

        // Scatter rows into [4, 3] at indices [1, 2] (contiguous run) and [0].
        let mut dst = looked_up;
        let patch = ctx
            .from_host_f32(&[100.0, 101.0, 102.0, 200.0, 201.0, 202.0], [2, 3])
            .unwrap();
        scatter_rows_in_place(&ctx, &mut dst, &[1, 2], &patch).unwrap();
        assert_eq!(
            ctx.to_host_f32(&dst).unwrap(),
            vec![
                9.0, 10.0, 11.0, 100.0, 101.0, 102.0, 200.0, 201.0, 202.0, 0.0, 1.0, 2.0
            ]
        );
    }

    #[test]
    fn moe_route_gather_combine_matches_reference_math() {
        let engine = Engine::cpu(SmArch::Sm89);
        let mut map = BTreeMap::new();
        // 4 experts, hidden_dim 2: wg = [[1,0], [0,1], [-1,0], [0,-1]]
        let wg_vals = vec![1.0f32, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
        map.insert("gate.wg.weight".to_owned(), f32_to_le_bytes(&wg_vals));
        let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), map, 0);
        let wg = loader
            .pinned_group("gate", |g| g.tensor_dtype("gate.wg.weight", [4, 2], DType::F32))
            .unwrap();

        let ctx = StepCtx::with_engine(engine, 64 * 1024).unwrap();
        // 3 tokens:
        // tok0 = [2.0, 1.0] -> logits [2, 1, -2, -1] -> top2 experts: 0, 1
        // tok1 = [-1.0, 3.0] -> logits [-1, 3, 1, -3] -> top2 experts: 1, 2
        // tok2 = [0.0, -2.0] -> logits [0, -2, 0, 2] -> top2 experts: 3, 0 (tie 0 vs 2 broken to 0!)
        let h = ctx
            .from_host_f32(&[2.0, 1.0, -1.0, 3.0, 0.0, -2.0], [3, 2])
            .unwrap();

        let routing = moe_route_topk(&ctx, &h, &wg, 2).unwrap();
        assert_eq!(routing.num_tokens, 3);
        assert_eq!(routing.num_experts, 4);
        assert_eq!(routing.top_k, 2);
        assert_eq!(routing.topk_indices, vec![0, 1, 1, 2, 3, 0]);
        // Counts: expert 0 gets tok0 & tok2 (2), expert 1 gets tok0 & tok1 (2),
        // expert 2 gets tok1 (1), expert 3 gets tok2 (1).
        assert_eq!(routing.counts, vec![2, 2, 1, 1]);
        assert_eq!(routing.offsets, vec![0, 2, 4, 5]);
        assert_eq!(routing.active_experts(), vec![0, 1, 2, 3]);
        // Stable sort order within each expert preserves token order:
        // expert 0: slot 0 (tok0), slot 5 (tok2)
        // expert 1: slot 1 (tok0), slot 2 (tok1)
        // expert 2: slot 3 (tok1)
        // expert 3: slot 4 (tok2)
        assert_eq!(routing.order, vec![0, 5, 1, 2, 3, 4]);
        assert_eq!(routing.sorted_token_indices, vec![0, 2, 0, 1, 1, 2]);

        // Weights for every token sum to 1.0.
        for t in 0..3 {
            let s: f32 = routing.topk_weights[t * 2..(t + 1) * 2].iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "tok {t} weight sum {s} != 1.0");
        }

        // Gather rows and apply distinct per-expert scaling (expert e multiplies row by (e+1)).
        let gathered = moe_gather_rows(&ctx, &h, &routing.sorted_token_indices).unwrap();
        let g_vals = ctx.to_host_f32(&gathered).unwrap();
        let mut exp_out = vec![0.0f32; g_vals.len()];
        for e in 0..4 {
            let start = routing.offsets[e];
            let end = start + routing.counts[e];
            let scale = (e + 1) as f32;
            for pos in start..end {
                for c in 0..2 {
                    exp_out[pos * 2 + c] = g_vals[pos * 2 + c] * scale;
                }
            }
        }
        let exp_tensor = ctx.from_host_f32(&exp_out, [6, 2]).unwrap();
        let combined = moe_combine_scatter_add(&ctx, &exp_tensor, &routing).unwrap();
        let got = ctx.to_host_f32(&combined).unwrap();

        let h_host = [2.0f32, 1.0, -1.0, 3.0, 0.0, -2.0];
        for t in 0..3 {
            let mut exp_t = [0.0f32; 2];
            for k in 0..2 {
                let e = routing.topk_indices[t * 2 + k];
                let w = routing.topk_weights[t * 2 + k];
                let scale = (e + 1) as f32;
                exp_t[0] += h_host[t * 2] * scale * w;
                exp_t[1] += h_host[t * 2 + 1] * scale * w;
            }
            assert!((got[t * 2] - exp_t[0]).abs() < 1e-5);
            assert!((got[t * 2 + 1] - exp_t[1]).abs() < 1e-5);
        }
    }

    #[test]
    fn moe_route_clamps_tiny_weight_sum_to_1e_minus_8() {
        // Extreme negative logits where softmax underflows to 0.0 -> sum clamped to 1e-8 (no NaN!).
        let logits = vec![f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let r = route_from_fp32_logits(&logits, 1, 3, 2).unwrap();
        assert!(r.topk_weights.iter().all(|w| w.is_finite()));
    }

    #[test]
    fn moe_device_pipeline_grouped_gemm_matches_reference() {
        let engine = Engine::cpu(SmArch::Sm89);
        let mut map = BTreeMap::new();
        // 4 experts, D = 2 -> N = 2: expert e has W_e = (e + 1) * I_2, bias_e = [0.5 * e, -0.5 * e]
        let wg_vals = vec![1.0f32, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
        let mut stacked_w = Vec::new();
        let mut stacked_b = Vec::new();
        for e in 0..4 {
            let s = (e + 1) as f32;
            stacked_w.extend_from_slice(&[s, 0.0, 0.0, s]);
            stacked_b.extend_from_slice(&[0.5 * e as f32, -0.5 * e as f32]);
        }
        map.insert("gate.wg.weight".to_owned(), f32_to_le_bytes(&wg_vals));
        map.insert("experts.weight".to_owned(), f32_to_le_bytes(&stacked_w));
        map.insert("experts.bias".to_owned(), f32_to_le_bytes(&stacked_b));
        let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), map, 0);
        let pinned = loader
            .pinned_group("moe", |g| {
                let wg = g.tensor_dtype("gate.wg.weight", [4, 2], DType::F32)?;
                let ew = g.tensor_dtype("experts.weight", [4, 2, 2], DType::F32)?;
                let eb = g.tensor_dtype("experts.bias", [4, 2], DType::F32)?;
                Ok((wg, ew, eb))
            })
            .unwrap();
        let (wg, ew, eb) = &*pinned;

        let ctx = StepCtx::with_engine(engine, 64 * 1024).unwrap();
        let h_host = [2.0f32, 1.0, -1.0, 3.0, 0.0, -2.0];
        let h = ctx.from_host_f32(&h_host, [3, 2]).unwrap();

        let dev_routing = moe_route_topk_device(&ctx, &h, &wg, 2).unwrap();
        let gathered = moe_gather_rows_device(&ctx, &h, &dev_routing).unwrap();
        let exp_out = moe_grouped_gemm_bf16(&ctx, &gathered, &ew, Some(&eb), &dev_routing).unwrap();
        let combined = moe_combine_scatter_add_device(&ctx, &exp_out, &dev_routing).unwrap();
        let got = ctx.to_host_f32(&combined).unwrap();

        let host_routing = moe_route_topk(&ctx, &h, &wg, 2).unwrap();
        for t in 0..3 {
            let mut exp_t = [0.0f32; 2];
            for k in 0..2 {
                let e = host_routing.topk_indices[t * 2 + k];
                let w = host_routing.topk_weights[t * 2 + k];
                let scale = (e + 1) as f32;
                exp_t[0] += (h_host[t * 2] * scale + 0.5 * e as f32) * w;
                exp_t[1] += (h_host[t * 2 + 1] * scale - 0.5 * e as f32) * w;
            }
            assert!((got[t * 2] - exp_t[0]).abs() < 1e-5);
            assert!((got[t * 2 + 1] - exp_t[1]).abs() < 1e-5);
        }
    }

    fn read_i32_vec(ctx: &StepCtx, t: &Tensor) -> Vec<i32> {
        ctx.to_host_bytes(t)
            .unwrap()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn moe_route_topk_device_matches_route_from_fp32_logits_bit_for_bit() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 256 * 1024).unwrap();
        // Exercise Hunyuan-Image-3 shape (E=64, K=8) with exact ties, large negative logits,
        // -inf, and partial NaNs (matching moe_topk_softmax_kernel in moe.cu).
        let (num_tokens, num_experts, top_k) = (5usize, 64usize, 8usize);
        let mut logits_host = vec![0.0f32; num_tokens * num_experts];
        for e in 0..num_experts {
            logits_host[e] = ((e as f32) * 0.37).sin() * 2.5;
            // Token 1: exact multi-way tie at 1.0 (lowest expert index must win).
            logits_host[num_experts + e] = if e % 5 == 0 { 1.0 } else { -2.0 };
            // Token 2: underflowing logits -> denom clamped to 1e-8.
            logits_host[2 * num_experts + e] = f32::NEG_INFINITY;
            // Token 3: partial NaN entries alongside finite logits.
            logits_host[3 * num_experts + e] = if e % 7 == 0 { f32::NAN } else { (e as f32) * 0.05 };
            // Token 4: steep peaked logits.
            logits_host[4 * num_experts + e] = if e == 63 { 12.0 } else { -12.0 + (e as f32) * 0.01 };
        }

        let logits_t = ctx
            .from_host_f32(&logits_host, [num_tokens, num_experts])
            .unwrap();
        let dev = moe_route_topk_from_logits_device(&ctx, &logits_t, top_k).unwrap();
        let ref_r = route_from_fp32_logits(&logits_host, num_tokens, num_experts, top_k).unwrap();

        let dev_idx = read_i32_vec(&ctx, &dev.topk_indices);
        let dev_w = ctx.to_host_f32(&dev.topk_weights).unwrap();
        let dev_counts = read_i32_vec(&ctx, &dev.expert_counts);
        let dev_offsets = read_i32_vec(&ctx, &dev.expert_offsets);
        let dev_sorted_tok = read_i32_vec(&ctx, &dev.sorted_token_indices);
        let dev_sorted_w = ctx.to_host_f32(&dev.sorted_weights).unwrap();
        let dev_inv_pos = read_i32_vec(&ctx, &dev.inv_pos);

        assert_eq!(dev_idx, ref_r.topk_indices.iter().map(|&v| v as i32).collect::<Vec<_>>());
        assert_eq!(
            dev_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_r.topk_weights.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(dev_counts, ref_r.counts.iter().map(|&v| v as i32).collect::<Vec<_>>());
        let mut ref_offsets: Vec<i32> = ref_r.offsets.iter().map(|&v| v as i32).collect();
        ref_offsets.push((num_tokens * top_k) as i32);
        assert_eq!(dev_offsets, ref_offsets);
        assert_eq!(
            dev_sorted_tok,
            ref_r.sorted_token_indices.iter().map(|&v| v as i32).collect::<Vec<_>>()
        );
        assert_eq!(
            dev_sorted_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_r.sorted_weights.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let mut ref_inv = vec![0i32; num_tokens * top_k];
        for (pos, &slot) in ref_r.order.iter().enumerate() {
            ref_inv[slot] = pos as i32;
        }
        assert_eq!(dev_inv_pos, ref_inv);

        // Verify tie-break on token 1 picked lowest tied indices: 0, 5, 10, 15, 20, 25, 30, 35.
        assert_eq!(&dev_idx[top_k..2 * top_k], &[0, 5, 10, 15, 20, 25, 30, 35]);
        // Verify active_expert_schedule matches non-zero (e, offset, count) entries exactly.
        let expected_sched: Vec<(usize, usize, usize)> = (0..num_experts)
            .filter_map(|e| (ref_r.counts[e] > 0).then_some((e, ref_r.offsets[e], ref_r.counts[e])))
            .collect();
        assert_eq!(dev.active_expert_schedule(&ctx).unwrap(), expected_sched);
    }

    #[test]
    fn moe_for_each_token_chunk_matches_unchunked_bit_for_bit() {
        let engine = Engine::cpu(SmArch::Sm89);
        let (t, d, e, k, inter) = (7usize, 4usize, 6usize, 2usize, 4usize);
        let mut map = BTreeMap::new();
        let wg_vals: Vec<f32> = (0..e * d).map(|i| ((i as f32) * 0.29).cos()).collect();
        let w_up: Vec<f32> = (0..e * 2 * inter * d).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let w_dn: Vec<f32> = (0..e * d * inter).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
        map.insert("wg".to_owned(), f32_to_le_bytes(&wg_vals));
        map.insert("w_up".to_owned(), f32_to_le_bytes(&w_up));
        map.insert("w_dn".to_owned(), f32_to_le_bytes(&w_dn));
        let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), map, 0);
        let pinned = loader
            .pinned_group("moe_chunk", |g| {
                let wg = g.tensor_dtype("wg", [e, d], DType::F32)?;
                let up = g.tensor_dtype("w_up", [e, 2 * inter, d], DType::F32)?;
                let dn = g.tensor_dtype("w_dn", [e, d, inter], DType::F32)?;
                Ok((wg, up, dn))
            })
            .unwrap();
        let (wg, up, dn) = &*pinned;

        let ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
        let x_vals: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.41).sin()).collect();
        let x = ctx.from_host_f32(&x_vals, [t, d]).unwrap();

        let run = |chunk: usize| -> (Vec<i32>, Vec<u32>, Vec<u32>) {
            let mut all_idx = Vec::new();
            let mut all_w_bits = Vec::new();
            let out = ctx.alloc([t, d], DType::F32).unwrap();
            moe_for_each_token_chunk(&ctx, &x, wg, k, chunk, |cs, range, x_sub, routing| {
                all_idx.extend(read_i32_vec(cs, &routing.topk_indices));
                all_w_bits.extend(cs.to_host_f32(&routing.topk_weights)?.into_iter().map(f32::to_bits));
                let sel = moe_gather_rows_device(cs, x_sub, routing)?;
                let mid = moe_grouped_gemm_swiglu_bf16(cs, &sel, up, None, routing, false)?;
                let exp = moe_grouped_gemm_bf16(cs, &mid, dn, None, routing)?;
                let comb = moe_combine_scatter_add_device(cs, &exp, routing)?;
                let mut dst = out.narrow(0, range.start, range.len())?;
                copy_into(cs, &comb, &mut dst)
            })
            .unwrap();
            let out_bits = ctx.to_host_f32(&out).unwrap().into_iter().map(f32::to_bits).collect();
            (all_idx, all_w_bits, out_bits)
        };

        let (idx_full, w_full, out_full) = run(64);
        let (idx_chunk, w_chunk, out_chunk) = run(3);
        assert_eq!(idx_chunk, idx_full);
        assert_eq!(w_chunk, w_full);
        assert_eq!(out_chunk, out_full);
    }

    #[test]
    fn moe_device_chunked_dry_run_avoids_host_readback() {
        let eng = Engine::dry_run(SmArch::Sm89, 1, 0);
        let ctx = StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap();
        let wl = WeightLoader::synthetic_on(Arc::clone(&eng), crate::kernels::QuantLane::Bf16, 3);
        let wg = wl.tensor("gate.wg", [8, 16]).unwrap();
        let x = ctx.alloc_persistent([10, 16], DType::Bf16).unwrap();
        let logits = moe_router_logits_f32(&ctx, &x, &wg).unwrap();
        let mut chunks_seen = 0usize;
        moe_for_each_token_chunk_from_logits(&ctx, &x, &logits, 2, 4, |cs, range, x_sub, r| {
            chunks_seen += 1;
            let sched = r.active_expert_schedule(cs)?;
            assert_eq!(sched.len(), 2);
            assert_eq!(sched[0].2, range.len());
            let sel = moe_gather_rows_device(cs, x_sub, r)?;
            let _ = moe_combine_scatter_add_device(cs, &sel, r)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(chunks_seen, 3);
        let tape = eng.finish_dry_run_tape().unwrap();
        assert!(tape.ops.iter().any(|o| o.op_name == "moe_route_topk_device"));
        assert!(tape.ops.iter().any(|o| o.op_name == "moe_gather_rows_device"));
        assert!(tape.ops.iter().any(|o| o.op_name == "moe_combine_scatter_add_device"));
    }
}
