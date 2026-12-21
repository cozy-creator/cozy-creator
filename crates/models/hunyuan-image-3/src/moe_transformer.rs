//! 32-layer 83B 64-expert MoE Transformer (`Hunyuan-Image-3`) on `strassen::author::Net`:
//! - KV-group interleaved `qkv_proj` (`[B, S, H_kv, G + 2, D]`)
//! - 2D split-half RoPE strictly BEFORE Q/K RMSNorm (`rms_norm_eps = 1e-5`)
//! - Explicit versioned `State<'p>` (`StateKind::KvCache`) prefix reuse & incremental decode
//! - Hybrid causal/bidirectional segment attention (zero 4D mask kernel!)
//! - Per-layer dense graph + exact FP32 top-k routing + single-expert streamed execution so at
//!   most ONE 72 MiB expert is ever resident in VRAM (never all 64 experts!).
//!
//! Strictly `#![forbid(unsafe_code)]`.

use std::cmp::Ordering;
use std::ops::Range;

use strassen::author::{AuthorResult, Net, State, Value, WeightResolver, encode_f32_slice};
use strassen::exec::{AttentionMask, AttentionParams, OpGraph, StateKind, TensorDesc};
use strassen::{DType, Error, Result};
use strassen_components::hires::ntk_by_parts_effective_pos;

use crate::config::HunyuanImage3Config;
use crate::unet_proj::repeat_axis;

/// NTK-by-parts low-frequency ramp lower bound (`alpha`) for HunyuanImage 3.0's 2D RoPE.
pub const HUNYUAN_ROPE_NTK_ALPHA: f64 = 1.0;

/// NTK-by-parts high-frequency ramp upper bound (`beta`) for HunyuanImage 3.0's 2D RoPE.
pub const HUNYUAN_ROPE_NTK_BETA: f64 = 8.0;

/// Token chunk size bounding per-expert MoE activation scratch while full-sequence FP32 router
/// logits are computed once across all `num_tokens`.
pub const MOE_TOKEN_CHUNK: usize = 1024;

/// One contiguous attention segment inside a multimodal prefix or denoise sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttnSegment {
    pub start: usize,
    pub end: usize,
    /// `true` for bidirectional image slices (`cond_vae_image`, `cond_vit_image`, `gen_image`),
    /// `false` for causal text/special-token segments.
    pub bidirectional: bool,
}

/// Build an exact partition of `0..seq_len` into alternating causal text segments and
/// bidirectional image segments from a sorted, non-overlapping list of bidirectional image slices.
pub fn build_attn_segments(seq_len: usize, full_attn_slices: &[Range<usize>]) -> Vec<AttnSegment> {
    let mut sorted: Vec<Range<usize>> = full_attn_slices
        .iter()
        .filter(|r| r.start < r.end && r.start < seq_len)
        .map(|r| r.start..r.end.min(seq_len))
        .collect();
    sorted.sort_by_key(|r| r.start);

    let mut segs = Vec::new();
    let mut cur = 0usize;
    for r in sorted {
        if r.start > cur {
            segs.push(AttnSegment {
                start: cur,
                end: r.start,
                bidirectional: false,
            });
        }
        let seg_start = r.start.max(cur);
        if r.end > seg_start {
            segs.push(AttnSegment {
                start: seg_start,
                end: r.end,
                bidirectional: true,
            });
            cur = r.end;
        }
    }
    if cur < seq_len {
        segs.push(AttnSegment {
            start: cur,
            end: seq_len,
            bidirectional: false,
        });
    }
    segs
}

/// One 2D image slice descriptor for [`build_2d_rope_positions`]: `(token_slice, (grid_h, grid_w))`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopeImageSlice {
    pub range: Range<usize>,
    pub grid_hw: (usize, usize),
}

/// Pure host FP32 SplitHalf 2D RoPE cos/sin tables (`[seq_len, head_dim / 2]`).
#[derive(Debug, Clone, PartialEq)]
pub struct RopeTablesF32 {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub seq_len: usize,
    pub head_dim: usize,
}

impl RopeTablesF32 {
    #[inline]
    pub fn half_dim(&self) -> usize {
        self.head_dim / 2
    }

    /// Slice a contiguous token range `range` into a sub-table.
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        if range.end > self.seq_len || range.start > range.end {
            return Err(Error::Config(format!(
                "RopeTablesF32 slice {range:?} out of bounds for seq_len={}",
                self.seq_len
            )));
        }
        let half = self.half_dim();
        let len = range.end - range.start;
        Ok(Self {
            cos: self.cos[range.start * half..range.end * half].to_vec(),
            sin: self.sin[range.start * half..range.end * half].to_vec(),
            seq_len: len,
            head_dim: self.head_dim,
        })
    }

    pub fn cos_bytes(&self) -> Result<Vec<u8>> {
        encode_f32_slice(&self.cos, DType::F32).map_err(|e| Error::Config(e.to_string()))
    }

    pub fn sin_bytes(&self) -> Result<Vec<u8>> {
        encode_f32_slice(&self.sin, DType::F32).map_err(|e| Error::Config(e.to_string()))
    }
}

/// Build Hunyuan-Image-3's 2D multimodal RoPE positions:
/// - Text tokens get 1D position `(p, p)`.
/// - Image slice starting at `L` with grid `(h, w)` gets:
///   `beta_y = L + (w * h - h) / 2`, `beta_x = L + (w * h - w) / 2`,
///   `y_pos = floor(beta_y + r)`, `x_pos = floor(beta_x + c)` for `r in 0..h, c in 0..w`.
///
/// Exact match to `modeling_hunyuan_image_3.py::build_2d_rope`.
pub fn build_2d_rope_positions(
    seq_len: usize,
    image_slices: &[RopeImageSlice],
) -> Vec<(i64, i64)> {
    let mut y_pos = Vec::with_capacity(seq_len);
    let mut x_pos = Vec::with_capacity(seq_len);
    let mut last_pos = 0usize;

    for slice in image_slices {
        let l = slice.range.start;
        if last_pos < l {
            for p in last_pos..l {
                y_pos.push(p as i64);
                x_pos.push(p as i64);
            }
        }
        let (h, w) = slice.grid_hw;
        let wh = (w * h) as f64;
        let beta_y = (l as f64) + (wh - (h as f64)) * 0.5;
        let beta_x = (l as f64) + (wh - (w as f64)) * 0.5;
        for r in 0..h {
            let yv = ((beta_y + r as f64) as f32) as i64;
            for c in 0..w {
                let xv = ((beta_x + c as f64) as f32) as i64;
                y_pos.push(yv);
                x_pos.push(xv);
            }
        }
        last_pos = l + w * h;
    }

    if last_pos < seq_len {
        for p in last_pos..seq_len {
            y_pos.push(p as i64);
            x_pos.push(p as i64);
        }
    }

    y_pos.truncate(seq_len);
    x_pos.truncate(seq_len);
    y_pos.into_iter().zip(x_pos).collect()
}

#[inline]
fn push_2d_rope_int_pos(
    cos_vals: &mut Vec<f32>,
    sin_vals: &mut Vec<f32>,
    theta: &[f64],
    quarter: usize,
    y: i64,
    x: i64,
) {
    let yf = y as f64;
    let xf = x as f64;
    for i in 0..quarter {
        let ay = yf * theta[2 * i];
        let ax = xf * theta[2 * i + 1];
        cos_vals.push(ay.cos() as f32);
        cos_vals.push(ax.cos() as f32);
        sin_vals.push(ay.sin() as f32);
        sin_vals.push(ax.sin() as f32);
    }
}

/// Build pure FP32 SplitHalf 2D RoPE cos/sin tables (`[seq_len, head_dim / 2]`).
pub fn build_2d_rope_table_f32(
    seq_len: usize,
    head_dim: usize,
    base: f64,
    image_slices: &[RopeImageSlice],
) -> Result<RopeTablesF32> {
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(Error::Config(format!(
            "build_2d_rope_table_f32 requires head_dim divisible by 4, got {head_dim}"
        )));
    }
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let theta: Vec<f64> = (0..half)
        .map(|k| 1.0 / base.powf((2 * k) as f64 / (head_dim as f64)))
        .collect();
    let positions = build_2d_rope_positions(seq_len, image_slices);

    let mut cos = Vec::with_capacity(seq_len * half);
    let mut sin = Vec::with_capacity(seq_len * half);
    for &(y, x) in &positions {
        push_2d_rope_int_pos(&mut cos, &mut sin, &theta, quarter, y, x);
    }
    Ok(RopeTablesF32 {
        cos,
        sin,
        seq_len,
        head_dim,
    })
}

/// Build pure FP32 SplitHalf 2D RoPE tables with optional anchored NTK-by-parts scaling on the
/// final (generated) image slice relative to a 1 MP base grid `base_gen_hw`.
pub fn build_2d_rope_table_scaled_f32(
    seq_len: usize,
    head_dim: usize,
    base: f64,
    image_slices: &[RopeImageSlice],
    base_gen_hw: Option<(usize, usize)>,
) -> Result<RopeTablesF32> {
    let Some((base_h, base_w)) = base_gen_hw else {
        return build_2d_rope_table_f32(seq_len, head_dim, base, image_slices);
    };
    if image_slices.is_empty() || base_h == 0 || base_w == 0 {
        return build_2d_rope_table_f32(seq_len, head_dim, base, image_slices);
    }
    let last_idx = image_slices.len() - 1;
    let (gen_h, gen_w) = image_slices[last_idx].grid_hw;
    if gen_h == base_h && gen_w == base_w {
        return build_2d_rope_table_f32(seq_len, head_dim, base, image_slices);
    }
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(Error::Config(format!(
            "build_2d_rope_table_scaled_f32 requires head_dim divisible by 4, got {head_dim}"
        )));
    }

    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let theta: Vec<f64> = (0..half)
        .map(|k| 1.0 / base.powf((2 * k) as f64 / (head_dim as f64)))
        .collect();

    let mut cos = Vec::with_capacity(seq_len * half);
    let mut sin = Vec::with_capacity(seq_len * half);
    let mut emitted = 0usize;
    let mut last_pos = 0usize;

    for (idx, slice) in image_slices.iter().enumerate() {
        let l = slice.range.start;
        if last_pos < l {
            for p in last_pos..l {
                if emitted >= seq_len {
                    break;
                }
                push_2d_rope_int_pos(&mut cos, &mut sin, &theta, quarter, p as i64, p as i64);
                emitted += 1;
            }
        }
        if idx == last_idx {
            let base_wh = (base_w * base_h) as f64;
            let beta_y = (l as f64) + (base_wh - (base_h as f64)) * 0.5;
            let beta_x = (l as f64) + (base_wh - (base_w as f64)) * 0.5;
            let s_h = (gen_h as f64) / (base_h as f64);
            let s_w = (gen_w as f64) / (base_w as f64);
            let base_h_f = base_h as f64;
            let base_w_f = base_w as f64;
            'gen_loop: for r in 0..gen_h {
                let rf = r as f64;
                for c in 0..gen_w {
                    if emitted >= seq_len {
                        break 'gen_loop;
                    }
                    let cf = c as f64;
                    for i in 0..quarter {
                        let omega_y = theta[2 * i];
                        let omega_x = theta[2 * i + 1];
                        let eff_r = ntk_by_parts_effective_pos(
                            rf,
                            omega_y,
                            s_h,
                            base_h_f,
                            HUNYUAN_ROPE_NTK_ALPHA,
                            HUNYUAN_ROPE_NTK_BETA,
                        );
                        let eff_c = ntk_by_parts_effective_pos(
                            cf,
                            omega_x,
                            s_w,
                            base_w_f,
                            HUNYUAN_ROPE_NTK_ALPHA,
                            HUNYUAN_ROPE_NTK_BETA,
                        );
                        let ay = (beta_y + eff_r) * omega_y;
                        let ax = (beta_x + eff_c) * omega_x;
                        cos.push(ay.cos() as f32);
                        cos.push(ax.cos() as f32);
                        sin.push(ay.sin() as f32);
                        sin.push(ax.sin() as f32);
                    }
                    emitted += 1;
                }
            }
            last_pos = l + gen_w * gen_h;
        } else {
            let (h, w) = slice.grid_hw;
            let wh = (w * h) as f64;
            let beta_y = (l as f64) + (wh - (h as f64)) * 0.5;
            let beta_x = (l as f64) + (wh - (w as f64)) * 0.5;
            'ref_loop: for r in 0..h {
                let yv = ((beta_y + r as f64) as f32) as i64;
                for c in 0..w {
                    if emitted >= seq_len {
                        break 'ref_loop;
                    }
                    let xv = ((beta_x + c as f64) as f32) as i64;
                    push_2d_rope_int_pos(&mut cos, &mut sin, &theta, quarter, yv, xv);
                    emitted += 1;
                }
            }
            last_pos = l + w * h;
        }
    }

    if last_pos < seq_len {
        for p in last_pos..seq_len {
            if emitted >= seq_len {
                break;
            }
            push_2d_rope_int_pos(&mut cos, &mut sin, &theta, quarter, p as i64, p as i64);
            emitted += 1;
        }
    }

    Ok(RopeTablesF32 {
        cos,
        sin,
        seq_len,
        head_dim,
    })
}

/// Persistent per-layer host KV cache (`[B, max_cache_len, num_kv_heads, head_dim]`) used across
/// `think` autoregressive decode tokens and `paint` denoising / tiled MultiDiffusion steps.
#[derive(Debug, Clone)]
pub struct HunyuanKvCache {
    pub keys: Vec<Vec<u8>>,
    pub values: Vec<Vec<u8>>,
    pub batch_size: usize,
    pub max_cache_len: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
    pub seq_len: usize,
}

impl HunyuanKvCache {
    pub fn allocate(
        num_layers: usize,
        batch_size: usize,
        max_cache_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: DType,
    ) -> Self {
        let per_layer_bytes = batch_size * max_cache_len * num_kv_heads * head_dim * dtype.byte_size();
        Self {
            keys: (0..num_layers).map(|_| vec![0u8; per_layer_bytes]).collect(),
            values: (0..num_layers).map(|_| vec![0u8; per_layer_bytes]).collect(),
            batch_size,
            max_cache_len,
            num_kv_heads,
            head_dim,
            dtype,
            seq_len: 0,
        }
    }

    #[inline]
    fn tok_stride_bytes(&self) -> usize {
        self.num_kv_heads * self.head_dim * self.dtype.byte_size()
    }

    /// Read contiguous prefix `[B, prefix_len, H_kv, D]` bytes for `layer_idx`.
    pub fn read_prefix(&self, layer_idx: usize, prefix_len: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        if prefix_len > self.max_cache_len {
            return Err(Error::Config(format!(
                "HunyuanKvCache prefix_len {prefix_len} > max_cache_len {}",
                self.max_cache_len
            )));
        }
        let tok_bytes = self.tok_stride_bytes();
        let copy_len = prefix_len * tok_bytes;
        let batch_stride = self.max_cache_len * tok_bytes;
        let mut k_out = vec![0u8; self.batch_size * copy_len];
        let mut v_out = vec![0u8; self.batch_size * copy_len];
        let k_src = &self.keys[layer_idx];
        let v_src = &self.values[layer_idx];
        for bi in 0..self.batch_size {
            let s_off = bi * batch_stride;
            let d_off = bi * copy_len;
            k_out[d_off..d_off + copy_len].copy_from_slice(&k_src[s_off..s_off + copy_len]);
            v_out[d_off..d_off + copy_len].copy_from_slice(&v_src[s_off..s_off + copy_len]);
        }
        Ok((k_out, v_out))
    }

    /// Write `[B, s_q, H_kv, D]` bytes into `[.., write_offset..write_offset + s_q, ..]`.
    pub fn write_slice(
        &mut self,
        layer_idx: usize,
        write_offset: usize,
        s_q: usize,
        k_new: &[u8],
        v_new: &[u8],
    ) -> Result<()> {
        if write_offset + s_q > self.max_cache_len {
            return Err(Error::Config(format!(
                "HunyuanKvCache write [{write_offset}..{}) exceeds max_cache_len {}",
                write_offset + s_q,
                self.max_cache_len
            )));
        }
        let tok_bytes = self.tok_stride_bytes();
        let copy_len = s_q * tok_bytes;
        let batch_stride = self.max_cache_len * tok_bytes;
        let expected = self.batch_size * copy_len;
        if k_new.len() != expected || v_new.len() != expected {
            return Err(Error::Config(format!(
                "HunyuanKvCache write_slice bytes ({}, {}) != expected {expected}",
                k_new.len(),
                v_new.len()
            )));
        }
        let k_dst = &mut self.keys[layer_idx];
        let v_dst = &mut self.values[layer_idx];
        for bi in 0..self.batch_size {
            let s_off = bi * copy_len;
            let d_off = bi * batch_stride + write_offset * tok_bytes;
            k_dst[d_off..d_off + copy_len].copy_from_slice(&k_new[s_off..s_off + copy_len]);
            v_dst[d_off..d_off + copy_len].copy_from_slice(&v_new[s_off..s_off + copy_len]);
        }
        Ok(())
    }
}

/// Routing statistics collected across layers during a `think` or `paint` stage.
#[derive(Debug, Clone, Default)]
pub struct RoutingStats {
    pub forwards: usize,
    /// Total measured per-layer active expert invocations.
    pub total_expert_invocations: usize,
    pub total_routed_tokens: usize,
    /// Measured per-layer active expert counts.
    pub per_layer_active_counts: Vec<usize>,
    /// Layers executed via a grouped full-bank path (0 on single-expert streamed execution).
    pub grouped_full_bank_layers: usize,
    /// Sum of upper bounds across grouped layers (0 on single-expert streamed execution).
    pub grouped_upper_bound_expert_invocations: usize,
    /// Per-layer active-expert upper bounds for grouped layers.
    pub per_layer_grouped_upper_bounds: Vec<usize>,
}

impl RoutingStats {
    /// Record exact measured per-layer active expert routing telemetry.
    pub fn record_layer(&mut self, layer_idx: usize, routed_tokens: usize, active_experts: usize) {
        if layer_idx == 0 {
            self.forwards += 1;
        }
        self.total_expert_invocations += active_experts;
        self.total_routed_tokens += routed_tokens;
        self.per_layer_active_counts.push(active_experts);
    }

    /// Record a grouped full-bank layer upper bound cleanly without fabricating measured counts.
    pub fn record_grouped_layer_upper_bound(
        &mut self,
        layer_idx: usize,
        routed_tokens: usize,
        max_active_experts: usize,
    ) {
        if layer_idx == 0 {
            self.forwards += 1;
        }
        self.total_routed_tokens += routed_tokens;
        self.grouped_full_bank_layers += 1;
        self.grouped_upper_bound_expert_invocations += max_active_experts;
        self.per_layer_grouped_upper_bounds.push(max_active_experts);
    }

    pub fn mean_active_experts_per_layer(&self) -> f64 {
        if self.per_layer_active_counts.is_empty() {
            0.0
        } else {
            self.per_layer_active_counts.iter().sum::<usize>() as f64
                / (self.per_layer_active_counts.len() as f64)
        }
    }

    pub fn mean_grouped_upper_bound_per_layer(&self) -> f64 {
        if self.per_layer_grouped_upper_bounds.is_empty() {
            0.0
        } else {
            self.per_layer_grouped_upper_bounds.iter().sum::<usize>() as f64
                / (self.per_layer_grouped_upper_bounds.len() as f64)
        }
    }
}

/// Exact FP32 sparse top-k MoE routing schedule for one token chunk (`[chunk_len, num_experts]`).
/// Matches `strassen::v1::nn::moe::route_from_fp32_logits` bit-for-bit:
/// full-expert FP32 softmax -> descending top-k (ascending expert-id tie break) ->
/// renormalize selected top-k weights by `top_sum.max(1e-8)`.
#[derive(Debug, Clone)]
pub struct MoeChunkSchedule {
    /// For each active expert `(expert_id, assignments)`: `assignments` is `(local_token_idx, weight)`.
    pub active_experts: Vec<(usize, Vec<(usize, f32)>)>,
}

/// Compute exact sparse top-k routing from FP32 router logits `[num_tokens, num_experts]`.
pub fn route_moe_topk_f32(
    logits: &[f32],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<MoeChunkSchedule> {
    if logits.len() != num_tokens * num_experts {
        return Err(Error::Config(format!(
            "route_moe_topk_f32 len {} != {num_tokens} * {num_experts}",
            logits.len()
        )));
    }
    if top_k == 0 || top_k > num_experts {
        return Err(Error::Config(format!(
            "route_moe_topk_f32 invalid top_k={top_k} for num_experts={num_experts}"
        )));
    }
    let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];
    let mut probs = vec![0.0_f32; num_experts];
    let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(num_experts);

    for t in 0..num_tokens {
        let row = &logits[t * num_experts..(t + 1) * num_experts];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exp_sum = 0.0_f32;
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
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let top_sum: f32 = ranked.iter().take(top_k).map(|&(_, p)| p).sum();
        let denom = top_sum.max(1e-8);
        for &(e, p) in ranked.iter().take(top_k) {
            per_expert[e].push((t, p / denom));
        }
    }

    let active_experts = per_expert
        .into_iter()
        .enumerate()
        .filter(|(_, assigns)| !assigns.is_empty())
        .collect();
    Ok(MoeChunkSchedule { active_experts })
}

/// Expand GQA K/V `[B, S, H_kv, D]` -> `[B, S, H, D]` using `reshape + repeat_axis + reshape`
/// so `OpKind::Attention` receives `kv_heads == heads` (required by `cuda_bind.rs`).
fn expand_kv_heads<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    b: usize,
    seq: usize,
    h_kv: usize,
    groups: usize,
    hd: usize,
) -> AuthorResult<Value<'p>> {
    if groups == 1 {
        return Ok(x);
    }
    let x5 = net.reshape(x, vec![b, seq, h_kv, 1, hd])?;
    let rep = repeat_axis(net, x5, 3, groups)?;
    net.reshape(rep, vec![b, seq, h_kv * groups, hd])
}

/// Record KV-group interleaved `qkv_proj` -> 2D split-half RoPE STRICTLY BEFORE Q/K RMSNorm.
/// Returns `(q [B, S, H, D], k [B, S, H_kv, D], v [B, S, H_kv, D])`.
fn project_qkv_rope_norm_net<'p>(
    attn: &Net<'p>,
    x: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    cfg: &HunyuanImage3Config,
) -> AuthorResult<(Value<'p>, Value<'p>, Value<'p>)> {
    let s = attn.shape(x)?;
    let (b, seq_q) = (s[0], s[1]);
    let h = cfg.num_attention_heads;
    let h_kv = cfg.num_key_value_heads;
    let g = cfg.num_key_value_groups();
    let hd = cfg.attention_head_dim;

    let qkv = attn.linear("qkv_proj", x, cfg.qkv_out_dim())?;
    let qkv_5d = attn.reshape(qkv, vec![b, seq_q, h_kv, g + 2, hd])?;
    let q = attn.reshape(attn.slice(qkv_5d, 3, 0, g)?, vec![b, seq_q, h, hd])?;
    let k = attn.reshape(attn.slice(qkv_5d, 3, g, 1)?, vec![b, seq_q, h_kv, hd])?;
    let v = attn.reshape(attn.slice(qkv_5d, 3, g + 1, 1)?, vec![b, seq_q, h_kv, hd])?;

    // CRITICAL: 2D split-half RoPE runs strictly BEFORE Q/K RMSNorm (do NOT fuse!).
    let q = attn.rope(q, cos, sin, false, cfg.rope_theta as f32)?;
    let k = attn.rope(k, cos, sin, false, cfg.rope_theta as f32)?;

    if cfg.use_qk_norm {
        let q = attn.rms_norm_weighted("query_layernorm", q, cfg.rms_norm_eps)?;
        let k = attn.rms_norm_weighted("key_layernorm", k, cfg.rms_norm_eps)?;
        Ok((q, k, v))
    } else {
        Ok((q, k, v))
    }
}

/// Record hybrid causal/bidirectional segmented attention over `segments` (with GQA KV expansion
/// and optional explicit `State<'p>` KV cache reads).
#[allow(clippy::too_many_arguments)]
fn segmented_attention_net<'p>(
    net: &Net<'p>,
    q: Value<'p>,
    k_exp: Value<'p>,
    v_exp: Value<'p>,
    s_q: usize,
    prefix_len: usize,
    heads: usize,
    head_dim: usize,
    segments: &[AttnSegment],
    state_reads: &[State<'p>],
) -> AuthorResult<Value<'p>> {
    // Single-token incremental decode fast path: 1 query attends densely to `0..prefix_len + 1`.
    if s_q == 1 && prefix_len > 0 {
        let params = AttentionParams {
            heads,
            kv_heads: heads,
            head_dim,
            mask: AttentionMask::Dense,
            scale: None,
        };
        return net.attention_with_state("decode_attn", q, k_exp, v_exp, params, state_reads, &[]);
    }

    let default_seg = [AttnSegment {
        start: 0,
        end: s_q,
        bidirectional: false,
    }];
    let segs = if segments.is_empty() {
        &default_seg[..]
    } else {
        segments
    };

    let mut outs = Vec::with_capacity(segs.len());
    for (idx, &seg) in segs.iter().enumerate() {
        let seg_len = seg.end.saturating_sub(seg.start);
        if seg_len == 0 {
            continue;
        }
        let q_seg = if seg.start == 0 && seg_len == s_q {
            q
        } else {
            net.slice(q, 1, seg.start, seg_len)?
        };
        let k_end = prefix_len + seg.end;
        let k_total = net.shape(k_exp)?[1];
        let (k_seg, v_seg) = if k_end == k_total {
            (k_exp, v_exp)
        } else {
            (net.slice(k_exp, 1, 0, k_end)?, net.slice(v_exp, 1, 0, k_end)?)
        };
        let params = AttentionParams {
            heads,
            kv_heads: heads,
            head_dim,
            mask: if seg.bidirectional {
                AttentionMask::Dense
            } else {
                AttentionMask::Causal
            },
            scale: None,
        };
        let out_seg = net.attention_with_state(
            &format!("seg_attn_{idx}"),
            q_seg,
            k_seg,
            v_seg,
            params,
            state_reads,
            &[],
        )?;
        outs.push(out_seg);
    }

    if outs.len() == 1 {
        Ok(outs[0])
    } else {
        net.concat(&outs, 1)
    }
}

/// Standalone graph recorder for KV-group interleaved `qkv_proj` + 2D RoPE strictly BEFORE
/// Q/K RMSNorm (used for direct numerical parity testing).
pub fn record_hunyuan_qkv_rope_norm_graph(
    layer_prefix: &str,
    batch: usize,
    seq_len: usize,
    cfg: &HunyuanImage3Config,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let half_hd = cfg.attention_head_dim / 2;
    let descs = [
        ("x", TensorDesc::contiguous(vec![batch, seq_len, cfg.hidden_size], dtype)),
        ("cos", TensorDesc::contiguous(vec![seq_len, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![seq_len, half_hd], DType::F32)),
    ];
    Net::record_multi(&descs, resolver, |net, ins| {
        let attn = if layer_prefix.is_empty() {
            net.sub("self_attn")
        } else {
            net.sub(layer_prefix).sub("self_attn")
        };
        let (q, k, v) = project_qkv_rope_norm_net(&attn, ins[0], ins[1], ins[2], cfg)?;
        Ok(vec![q, k, v])
    })
}

/// Standalone graph recorder for hybrid segmented attention (used for direct 4D mask parity tests).
#[allow(clippy::too_many_arguments)]
pub fn record_hunyuan_segmented_attention_graph(
    batch: usize,
    seq_q: usize,
    seq_k: usize,
    q_offset: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    segments: &[AttnSegment],
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        ("q", TensorDesc::contiguous(vec![batch, seq_q, heads, head_dim], dtype)),
        ("k", TensorDesc::contiguous(vec![batch, seq_k, kv_heads, head_dim], dtype)),
        ("v", TensorDesc::contiguous(vec![batch, seq_k, kv_heads, head_dim], dtype)),
    ];
    let groups = heads / kv_heads;
    Net::record(&descs, resolver, |net, ins| {
        let k_exp = expand_kv_heads(net, ins[1], batch, seq_k, kv_heads, groups, head_dim)?;
        let v_exp = expand_kv_heads(net, ins[2], batch, seq_k, kv_heads, groups, head_dim)?;
        segmented_attention_net(
            net,
            ins[0],
            k_exp,
            v_exp,
            seq_q,
            q_offset,
            heads,
            head_dim,
            segments,
            &[],
        )
    })
}

/// Record ONE MoE decoder layer's dense + router graph (`model.layers.{layer_idx}`):
/// `input_layernorm -> qkv_proj -> 2D RoPE -> Q/K RMSNorm -> KV State -> GQA segmented attn ->
/// o_proj + residual -> post_attention_layernorm -> shared_mlp + residual -> mlp.gate.wg (F32)`.
///
/// Inputs:
/// - `hidden`: `[B, s_q, D]`
/// - `cos`, `sin`: `[s_q, head_dim / 2]` F32
/// - If `prefix_len > 0`: `k_prev`, `v_prev`: `[B, prefix_len, H_kv, head_dim]`
///
/// Outputs:
/// - `[h_plus_shared [B, s_q, D], xn2 [B, s_q, D], router_logits_f32 [B, s_q, E], k_new [B, s_q, H_kv, head_dim], v_new [B, s_q, H_kv, head_dim]]`
#[allow(clippy::too_many_arguments)]
pub fn record_hunyuan_layer_dense_graph(
    layer_idx: usize,
    batch: usize,
    s_q: usize,
    prefix_len: usize,
    segments: &[AttnSegment],
    cfg: &HunyuanImage3Config,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let d = cfg.hidden_size;
    let h = cfg.num_attention_heads;
    let h_kv = cfg.num_key_value_heads;
    let g = cfg.num_key_value_groups();
    let hd = cfg.attention_head_dim;
    let shared_inter = cfg.shared_intermediate_size();

    let mut descs = vec![
        ("hidden".to_owned(), TensorDesc::contiguous(vec![batch, s_q, d], dtype)),
        ("cos".to_owned(), TensorDesc::contiguous(vec![s_q, hd / 2], DType::F32)),
        ("sin".to_owned(), TensorDesc::contiguous(vec![s_q, hd / 2], DType::F32)),
    ];
    if prefix_len > 0 {
        let kv_desc = TensorDesc::contiguous(vec![batch, prefix_len, h_kv, hd], dtype);
        descs.push(("k_prev".to_owned(), kv_desc.clone()));
        descs.push(("v_prev".to_owned(), kv_desc));
    }
    let desc_refs: Vec<(&str, TensorDesc)> = descs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();

    Net::record_multi(&desc_refs, resolver, |net, ins| {
        let hidden = ins[0];
        let cos = ins[1];
        let sin = ins[2];
        let ln = net.sub("model").sub("layers").sub(layer_idx.to_string());

        let xn = ln.rms_norm_weighted("input_layernorm", hidden, cfg.rms_norm_eps)?;
        let attn = ln.sub("self_attn");
        let (q, k_new, v_new) = project_qkv_rope_norm_net(&attn, xn, cos, sin, cfg)?;

        let total_k = prefix_len + s_q;
        let (k_full, v_full) = if prefix_len > 0 {
            (
                attn.concat(&[ins[3], k_new], 1)?,
                attn.concat(&[ins[4], v_new], 1)?,
            )
        } else {
            (k_new, v_new)
        };

        // Explicit versioned `State<'p>` KV cache lifecycle (`#5338`).
        let kv_full_desc = TensorDesc::contiguous(vec![batch, total_k, h_kv, hd], dtype);
        let k_state = attn.declare_state(format!("kv.l{layer_idx}.k"), StateKind::KvCache, kv_full_desc.clone());
        let v_state = attn.declare_state(format!("kv.l{layer_idx}.v"), StateKind::KvCache, kv_full_desc);
        let (k_committed, _) = attn.state_out(&format!("kv.l{layer_idx}.k.commit"), k_full, k_state)?;
        let (v_committed, _) = attn.state_out(&format!("kv.l{layer_idx}.v.commit"), v_full, v_state)?;
        let _ = (attn.state_in(k_state)?, attn.state_in(v_state)?);

        let k_exp = expand_kv_heads(&attn, k_committed, batch, total_k, h_kv, g, hd)?;
        let v_exp = expand_kv_heads(&attn, v_committed, batch, total_k, h_kv, g, hd)?;
        let attn_out = segmented_attention_net(
            &attn,
            q,
            k_exp,
            v_exp,
            s_q,
            prefix_len,
            h,
            hd,
            segments,
            &[k_state, v_state],
        )?;
        let flat = attn.reshape(attn_out, vec![batch, s_q, h * hd])?;
        let attn_delta = attn.linear("o_proj", flat, d)?;
        let h_after_attn = ln.add(hidden, attn_delta)?;

        let xn2 = ln.rms_norm_weighted("post_attention_layernorm", h_after_attn, cfg.rms_norm_eps)?;
        let mlp = ln.sub("mlp");
        let sh = mlp.sub("shared_mlp");
        let gu = sh.linear("gate_and_up_proj", xn2, 2 * shared_inter)?;
        // Hunyuan-Image-3 `gate_and_up_proj` layout is `[up | gate]` -> `silu_mul(gate, up)`.
        let up = sh.slice(gu, 2, 0, shared_inter)?;
        let gate = sh.slice(gu, 2, shared_inter, shared_inter)?;
        let act = sh.silu_mul(gate, up)?;
        let shared_delta = sh.linear("down_proj", act, d)?;
        let h_plus_shared = ln.add(h_after_attn, shared_delta)?;

        let router_out = mlp.sub("gate").linear("wg", xn2, cfg.num_experts)?;
        let router_logits_f32 = if dtype == DType::F32 {
            router_out
        } else {
            mlp.cast(router_out, DType::F32)?
        };

        Ok(vec![h_plus_shared, xn2, router_logits_f32, k_new, v_new])
    })
}

/// Record ONE individual MoE expert (`model.layers.{layer_idx}.mlp.experts.{expert_idx}`) as a
/// single streamed `block_named` region so at most ONE expert (`~72 MiB`) ever enters VRAM!
///
/// Input: `x [num_tokens, hidden_size]`. Output: `[num_tokens, hidden_size]`.
pub fn record_hunyuan_expert_graph(
    layer_idx: usize,
    expert_idx: usize,
    num_tokens: usize,
    cfg: &HunyuanImage3Config,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let d = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let descs = [("x", TensorDesc::contiguous(vec![num_tokens, d], dtype))];
    let block_name = format!("model.layers.{layer_idx}.mlp.experts.{expert_idx}");
    Net::record(&descs, resolver, |net, ins| {
        net.block_named(&block_name, |blk| {
            let gu = blk.linear("gate_and_up_proj", ins[0], 2 * inter)?;
            // Hunyuan-Image-3 `[up | gate]` layout -> `silu_mul(gate, up)`.
            let up = blk.slice(gu, 1, 0, inter)?;
            let gate = blk.slice(gu, 1, inter, inter)?;
            let act = blk.silu_mul(gate, up)?;
            blk.linear("down_proj", act, d)
        })
    })
}

/// Record `model.ln_f -> lm_head -> F32 logits` for next-token prediction.
/// Input: `last_hidden [B, hidden_size]`. Output: `logits_f32 [B, vocab_size] F32`.
pub fn record_hunyuan_lm_head_graph(
    batch: usize,
    cfg: &HunyuanImage3Config,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "last_hidden",
        TensorDesc::contiguous(vec![batch, cfg.hidden_size], dtype),
    )];
    Net::record(&descs, resolver, |net, ins| {
        let normed = net
            .sub("model")
            .rms_norm_weighted("ln_f", ins[0], cfg.rms_norm_eps)?;
        let logits = net.linear("lm_head", normed, cfg.vocab_size)?;
        if dtype == DType::F32 {
            Ok(logits)
        } else {
            net.cast(logits, DType::F32)
        }
    })
}
