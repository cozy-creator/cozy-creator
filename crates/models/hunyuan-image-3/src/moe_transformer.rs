//! 32-layer 83B 64-expert MoE Transformer (`HunyuanImage3Transformer`) with `ExpertBank` dynamic
//! per-expert dynamic streaming, KV-group interleaved QKV, 2D RoPE strictly BEFORE Q/K RMSNorm,
//! and hybrid causal/bidirectional segment attention (zero 4D mask kernel!).
//!
//! Strictly `#![forbid(unsafe_code)]`.

use std::ops::Range;

use strassen::nn::moe::{moe_for_each_token_chunk_from_logits, moe_router_logits_f32};
use strassen::nn::{
    Attention, AttnSpec, KvCacheOp, Linear, MoeRouting, RMSNorm, RopeLayout, RopeTable,
    UlyssesMode, add_in_place, cat, contiguous, copy_into, embedding_lookup,
    has_moe_grouped_gemm_swiglu, moe_combine_scatter_add_device, moe_gather_rows_device,
    moe_grouped_gemm_ptrs_bf16, moe_grouped_gemm_swiglu_ptrs_bf16,
};
use strassen::ctx::StepCtx;
use strassen::tensor::{DType, Tensor};
use strassen::weights::{ExpertBank, PinnedModule, WeightLoader, WeightTensor};
use strassen::{Error, Result};
use strassen_components::hires::ntk_by_parts_effective_pos;

use crate::config::HunyuanImage3Config;

/// NTK-by-parts low-frequency ramp lower bound (`alpha`) for HunyuanImage 3.0's 2D RoPE.
pub const HUNYUAN_ROPE_NTK_ALPHA: f64 = 1.0;

/// NTK-by-parts high-frequency ramp upper bound (`beta`) for HunyuanImage 3.0's 2D RoPE.
pub const HUNYUAN_ROPE_NTK_BETA: f64 = 8.0;

/// Token chunk size bounding per-layer MoE activation scratch (`[chunk * K, D]`,
/// `[chunk * K, inter_dim]`) so 1 MP and 4 MP stay inside the 6 GiB VMM budget while
/// full-sequence FP32 router logits are computed once across all `num_tokens`.
const MOE_TOKEN_CHUNK: usize = 1024;

/// Number of upcoming active experts prefetched asynchronously ahead of execution.
const EXPERT_PREFETCH_LOOKAHEAD: usize = 4;

/// One contiguous attention segment inside a multimodal prefix or denoise sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// One 2D image slice descriptor for [`build_2d_rope`]: `(token_slice, (grid_h, grid_w))`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopeImageSlice {
    pub range: Range<usize>,
    pub grid_hw: (usize, usize),
}

/// Build Hunyuan-Image-3's 2D multimodal RoPE table (`SplitHalf`, FP32 `[seq_len, head_dim/2]`):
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

/// Build a [`RopeTable`] (`RopeLayout::SplitHalf`) from Hunyuan-Image-3's 2D positions.
pub fn build_2d_rope_table(
    ctx: &StepCtx,
    seq_len: usize,
    head_dim: usize,
    base: f64,
    image_slices: &[RopeImageSlice],
) -> Result<RopeTable> {
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(Error::Config(format!(
            "build_2d_rope_table requires head_dim divisible by 4, got {head_dim}"
        )));
    }
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let theta: Vec<f64> = (0..half)
        .map(|k| 1.0 / base.powf((2 * k) as f64 / (head_dim as f64)))
        .collect();
    let positions = build_2d_rope_positions(seq_len, image_slices);

    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);
    for &(y, x) in &positions {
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
    let cos = ctx.from_host_f32(&cos_vals, [seq_len, half])?;
    let sin = ctx.from_host_f32(&sin_vals, [seq_len, half])?;
    RopeTable::from_cos_sin(cos, sin, head_dim, RopeLayout::SplitHalf)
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

/// Build a [`RopeTable`] (`RopeLayout::SplitHalf`) from Hunyuan-Image-3's 2D positions,
/// optionally applying anchored 2D NTK-by-parts scaling to the final (generated) image slice
/// relative to a 1 MP base grid `base_gen_hw = Some((base_h, base_w))`.
///
/// - When `base_gen_hw` is `None`, `image_slices` is empty, or the generated image grid equals
///   `base_gen_hw`, delegates directly to [`build_2d_rope_table`] (bit-exact match).
/// - Otherwise, text and reference slices stay identical to [`build_2d_rope_table`], while the
///   generated image slice `(gen_h, gen_w)` at offset `L` anchors its origin
///   `beta_y = L + (base_w * base_h - base_h) / 2`, `beta_x = L + (base_w * base_h - base_w) / 2`
///   to the 1 MP base grid so the text-to-image offset stays invariant, and scales ONLY
///   intra-image `(r, c)` per frequency band via [`ntk_by_parts_effective_pos`] (`alpha = 1.0`,
///   `beta = 8.0`).
pub fn build_2d_rope_table_scaled(
    ctx: &StepCtx,
    seq_len: usize,
    head_dim: usize,
    base: f64,
    image_slices: &[RopeImageSlice],
    base_gen_hw: Option<(usize, usize)>,
) -> Result<RopeTable> {
    let Some((base_h, base_w)) = base_gen_hw else {
        return build_2d_rope_table(ctx, seq_len, head_dim, base, image_slices);
    };
    if image_slices.is_empty() || base_h == 0 || base_w == 0 {
        return build_2d_rope_table(ctx, seq_len, head_dim, base, image_slices);
    }
    let last_idx = image_slices.len() - 1;
    let (gen_h, gen_w) = image_slices[last_idx].grid_hw;
    if gen_h == base_h && gen_w == base_w {
        return build_2d_rope_table(ctx, seq_len, head_dim, base, image_slices);
    }
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(Error::Config(format!(
            "build_2d_rope_table_scaled requires head_dim divisible by 4, got {head_dim}"
        )));
    }

    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let theta: Vec<f64> = (0..half)
        .map(|k| 1.0 / base.powf((2 * k) as f64 / (head_dim as f64)))
        .collect();

    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);
    let mut emitted = 0usize;
    let mut last_pos = 0usize;

    for (idx, slice) in image_slices.iter().enumerate() {
        let l = slice.range.start;
        if last_pos < l {
            for p in last_pos..l {
                if emitted >= seq_len {
                    break;
                }
                push_2d_rope_int_pos(&mut cos_vals, &mut sin_vals, &theta, quarter, p as i64, p as i64);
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
                        cos_vals.push(ay.cos() as f32);
                        cos_vals.push(ax.cos() as f32);
                        sin_vals.push(ay.sin() as f32);
                        sin_vals.push(ax.sin() as f32);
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
                    push_2d_rope_int_pos(&mut cos_vals, &mut sin_vals, &theta, quarter, yv, xv);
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
            push_2d_rope_int_pos(&mut cos_vals, &mut sin_vals, &theta, quarter, p as i64, p as i64);
            emitted += 1;
        }
    }

    let cos = ctx.from_host_f32(&cos_vals, [seq_len, half])?;
    let sin = ctx.from_host_f32(&sin_vals, [seq_len, half])?;
    RopeTable::from_cos_sin(cos, sin, head_dim, RopeLayout::SplitHalf)
}

/// SwiGLU MLP block (`gate_and_up_proj [2*inter, hidden]`, `down_proj [hidden, inter]`) used for
/// both `shared_mlp` and every routed `HunyuanExpert`.
///
/// Layout: `gate_and_up_proj` outputs `[up | gate]`, so SwiGLU computes `up * silu(gate)` ->
/// `down_proj.forward_with_swiglu_prologue(ctx, &gate_up, false)`!
#[derive(Debug, Clone)]
pub struct HunyuanExpert {
    pub gate_and_up_proj: Linear,
    pub down_proj: Linear,
}

impl HunyuanExpert {
    pub fn load(wl: &WeightLoader, hidden_size: usize, intermediate_size: usize) -> Result<Self> {
        Ok(Self {
            gate_and_up_proj: wl.linear("gate_and_up_proj", hidden_size, 2 * intermediate_size)?,
            down_proj: wl.linear("down_proj", intermediate_size, hidden_size)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let gate_up = self.gate_and_up_proj.forward(ctx, x)?;
        self.down_proj
            .forward_with_swiglu_prologue(ctx, &gate_up, false)
    }
}

/// Persistent per-layer KV cache (`[B, max_cache_len, num_kv_heads, head_dim]` BF16) used across
/// `think` autoregressive decode tokens and `paint` denoising steps.
pub struct HunyuanKvCache {
    pub keys: Vec<Tensor>,
    pub values: Vec<Tensor>,
    pub max_cache_len: usize,
    pub seq_len: usize,
}

impl HunyuanKvCache {
    pub fn allocate(
        ctx: &StepCtx,
        num_layers: usize,
        batch_size: usize,
        max_cache_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: DType,
    ) -> Result<Self> {
        let mut keys = Vec::with_capacity(num_layers);
        let mut values = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            keys.push(ctx.alloc_persistent([batch_size, max_cache_len, num_kv_heads, head_dim], dtype)?);
            values.push(ctx.alloc_persistent([batch_size, max_cache_len, num_kv_heads, head_dim], dtype)?);
        }
        Ok(Self {
            keys,
            values,
            max_cache_len,
            seq_len: 0,
        })
    }
}

/// Routing statistics collected across layers during a `think` or `paint` stage.
/// Separates measured active expert counts (streamed route) from theoretical upper bounds on
/// zero-D2H full-bank grouped BF16 layers.
#[derive(Debug, Clone, Default)]
pub struct RoutingStats {
    pub forwards: usize,
    /// Total measured per-layer active expert invocations (streamed/host-scheduled layers only).
    pub total_expert_invocations: usize,
    pub total_routed_tokens: usize,
    /// Measured per-layer active expert counts (excludes unmeasured zero-D2H grouped layers).
    pub per_layer_active_counts: Vec<usize>,
    /// Layers executed via the zero-D2H full-bank grouped BF16 path.
    pub grouped_full_bank_layers: usize,
    /// Sum of `min(num_tokens * top_k, num_experts)` upper bounds across zero-D2H grouped layers.
    pub grouped_upper_bound_expert_invocations: usize,
    /// Per-layer active-expert upper bounds for zero-D2H grouped layers.
    pub per_layer_grouped_upper_bounds: Vec<usize>,
}

impl RoutingStats {
    pub fn record(&mut self, layer_idx: usize, routing: &MoeRouting) {
        let active = routing.counts.iter().filter(|&&c| c > 0).count();
        self.record_layer(layer_idx, routing.num_tokens * routing.top_k, active);
    }

    /// Record exact measured per-layer active expert routing telemetry.
    pub fn record_layer(&mut self, layer_idx: usize, routed_tokens: usize, active_experts: usize) {
        if layer_idx == 0 { self.forwards += 1; }
        self.total_expert_invocations += active_experts;
        self.total_routed_tokens += routed_tokens;
        self.per_layer_active_counts.push(active_experts);
    }

    /// Record a zero-D2H full-bank grouped layer strictly in the upper-bound counters without
    /// fabricating a measured active-expert count.
    pub fn record_grouped_layer_upper_bound(&mut self, layer_idx: usize, routed_tokens: usize, max_active_experts: usize) {
        if layer_idx == 0 { self.forwards += 1; }
        self.total_routed_tokens += routed_tokens;
        self.grouped_full_bank_layers += 1;
        self.grouped_upper_bound_expert_invocations += max_active_experts;
        self.per_layer_grouped_upper_bounds.push(max_active_experts);
    }

    pub fn mean_active_experts_per_layer(&self) -> f64 {
        if self.per_layer_active_counts.is_empty() { 0.0 }
        else { self.per_layer_active_counts.iter().sum::<usize>() as f64 / (self.per_layer_active_counts.len() as f64) }
    }

    pub fn mean_grouped_upper_bound_per_layer(&self) -> f64 {
        if self.per_layer_grouped_upper_bounds.is_empty() { 0.0 }
        else { self.per_layer_grouped_upper_bounds.iter().sum::<usize>() as f64 / (self.per_layer_grouped_upper_bounds.len() as f64) }
    }
}

/// Dense weights for one decoder layer (stays permanently pinned in `decoder_dense`).
#[derive(Debug, Clone)]
pub struct HunyuanDecoderLayerDense {
    pub layer_idx: usize,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
    pub qkv_proj: Linear,
    pub o_proj: Linear,
    pub query_layernorm: RMSNorm,
    pub key_layernorm: RMSNorm,
    pub gate_wg: WeightTensor,
    pub shared_mlp: HunyuanExpert,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub num_kv_groups: usize,
    pub head_dim: usize,
    pub moe_topk: usize,
    pub use_qk_norm: bool,
}

impl HunyuanDecoderLayerDense {
    pub fn load(wl: &WeightLoader, cfg: &HunyuanImage3Config, layer_idx: usize) -> Result<Self> {
        let d = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let attn = wl.pp("self_attn");
        let mlp = wl.pp("mlp");
        Ok(Self {
            layer_idx,
            input_layernorm: wl.rms_norm("input_layernorm", d, eps)?,
            post_attention_layernorm: wl.rms_norm("post_attention_layernorm", d, eps)?,
            qkv_proj: attn.linear("qkv_proj", d, cfg.qkv_out_dim())?,
            o_proj: attn.linear("o_proj", cfg.num_attention_heads * cfg.attention_head_dim, d)?,
            query_layernorm: attn.rms_norm("query_layernorm", cfg.attention_head_dim, eps)?,
            key_layernorm: attn.rms_norm("key_layernorm", cfg.attention_head_dim, eps)?,
            gate_wg: mlp
                .pp("gate")
                .pp("wg")
                .tensor("weight", [cfg.num_experts, d])?,
            shared_mlp: HunyuanExpert::load(
                &mlp.pp("shared_mlp"),
                d,
                cfg.shared_intermediate_size(),
            )?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            num_kv_groups: cfg.num_key_value_groups(),
            head_dim: cfg.attention_head_dim,
            moe_topk: cfg.moe_topk,
            use_qk_norm: cfg.use_qk_norm,
        })
    }

    /// Split KV-group interleaved `qkv` (`[B, S, num_kv_heads * (num_kv_groups + 2) * head_dim]`)
    /// into `(q [B, S, H, D], k [B, S, H_kv, D], v [B, S, H_kv, D])`, apply 2D RoPE strictly
    /// BEFORE Q/K RMSNorm!
    pub fn project_qkv_rope_norm(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        rope: &RopeTable,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, s, _) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let mut q_out = ctx.alloc([b, s, self.num_heads, self.head_dim], x.dtype())?;
        let mut k_out = ctx.alloc([b, s, self.num_kv_heads, self.head_dim], x.dtype())?;
        let mut v_out = ctx.alloc([b, s, self.num_kv_heads, self.head_dim], x.dtype())?;
        ctx.scope(|ps| {
            let qkv = self.qkv_proj.forward(ps, x)?;
            let qkv_5d = qkv.view([
                b,
                s,
                self.num_kv_heads,
                self.num_kv_groups + 2,
                self.head_dim,
            ])?;
            let parts = qkv_5d.split(&[self.num_kv_groups, 1, 1], 3)?;
            ps.scope(|cs| {
                let q = parts[0].contiguous(cs)?.view([b, s, self.num_heads, self.head_dim])?;
                copy_into(cs, &q, &mut q_out)
            })?;
            ps.scope(|cs| {
                let k = parts[1].contiguous(cs)?.view([b, s, self.num_kv_heads, self.head_dim])?;
                copy_into(cs, &k, &mut k_out)
            })?;
            ps.scope(|cs| {
                let v = parts[2].contiguous(cs)?.view([b, s, self.num_kv_heads, self.head_dim])?;
                copy_into(cs, &v, &mut v_out)
            })
        })?;

        // CRITICAL: 2D RoPE runs strictly BEFORE Q/K RMSNorm (do NOT fuse!).
        rope.apply_qk_in_place(ctx, &mut q_out, &mut k_out, None, None)?;

        if self.use_qk_norm {
            ctx.scope(|ns| {
                let qn = self.query_layernorm.forward(ns, &q_out)?;
                copy_into(ns, &qn, &mut q_out)?;
                let kn = self.key_layernorm.forward(ns, &k_out)?;
                copy_into(ns, &kn, &mut k_out)
            })?;
        }

        Ok((q_out, k_out, v_out))
    }

    /// Run attention for either:
    /// - Full/prefill pass (`write_offset == 0`, `segments` partitioning `0..S_q`)
    /// - Incremental decode (`write_offset > 0`, `segments` partitioning `0..S_q` relative to
    ///   `write_offset`, attending over cached `0..write_offset + seg.end`).
    #[allow(clippy::too_many_arguments)]
    fn forward_attention(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        rope: &RopeTable,
        kv_cache: Option<(&mut Tensor, &mut Tensor, usize)>,
        segments: &[AttnSegment],
    ) -> Result<Tensor> {
        let (b, s_q, _) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let flat = ctx.scoped_out([b, s_q, self.num_heads * self.head_dim], x.dtype(), |as_ctx, dst| {
            let (q, k, v) = {
                let mut q_out = as_ctx.alloc([b, s_q, self.num_heads, self.head_dim], x.dtype())?;
                let mut k_out = as_ctx.alloc([b, s_q, self.num_kv_heads, self.head_dim], x.dtype())?;
                let mut v_out = as_ctx.alloc([b, s_q, self.num_kv_heads, self.head_dim], x.dtype())?;
                as_ctx.scope(|ps| {
                    // Scope `xn` strictly around `qkv_proj` via `scoped_out` + `forward_into` so
                    // the `[B, S, hidden]` pre-norm buffer is reclaimed before `parts[0].contiguous`
                    // allocates `[B, S, H, D]` (saves 132 MiB peak activation scratch at 4 MP).
                    let qkv_dim = self.num_kv_heads * (self.num_kv_groups + 2) * self.head_dim;
                    let qkv = ps.scoped_out([b, s_q, qkv_dim], x.dtype(), |qs, qkv_dst| {
                        let xn = self.input_layernorm.forward(qs, x)?;
                        self.qkv_proj.forward_into(qs, &xn, qkv_dst)
                    })?;
                    let qkv_5d = qkv.view([
                        b,
                        s_q,
                        self.num_kv_heads,
                        self.num_kv_groups + 2,
                        self.head_dim,
                    ])?;
                    let parts = qkv_5d.split(&[self.num_kv_groups, 1, 1], 3)?;
                    ps.scope(|cs| {
                        let q = parts[0].contiguous(cs)?.view([b, s_q, self.num_heads, self.head_dim])?;
                        copy_into(cs, &q, &mut q_out)
                    })?;
                    ps.scope(|cs| {
                        let k = parts[1].contiguous(cs)?.view([b, s_q, self.num_kv_heads, self.head_dim])?;
                        copy_into(cs, &k, &mut k_out)
                    })?;
                    ps.scope(|cs| {
                        let v = parts[2].contiguous(cs)?.view([b, s_q, self.num_kv_heads, self.head_dim])?;
                        copy_into(cs, &v, &mut v_out)
                    })
                })?;
                rope.apply_qk_in_place(as_ctx, &mut q_out, &mut k_out, None, None)?;
                if self.use_qk_norm {
                    as_ctx.scope(|ns| {
                        let qn = self.query_layernorm.forward(ns, &q_out)?;
                        copy_into(ns, &qn, &mut q_out)
                    })?;
                    as_ctx.scope(|ns| {
                        let kn = self.key_layernorm.forward(ns, &k_out)?;
                        copy_into(ns, &kn, &mut k_out)
                    })?;
                }
                (q_out, k_out, v_out)
            };
            let attn = Attention::gqa(self.num_heads, self.num_kv_heads, self.head_dim)?;

            let attn_out = match kv_cache {
                Some((k_cache, v_cache, write_offset)) => {
                    // Write current K/V into persistent cache at `[.., write_offset .. write_offset + s_q]`.
                    let mut k_slot = k_cache.narrow(1, write_offset, s_q)?;
                    let mut v_slot = v_cache.narrow(1, write_offset, s_q)?;
                    // Note: narrow on dim 1 of [B, max_len, H_kv, D] is non-contiguous when B > 1;
                    // copy per batch item cleanly (B is 1 for Distil/think, 2 for Base Instruct CFG).
                    if b == 1 {
                        copy_into(as_ctx, &k, &mut k_slot)?;
                        copy_into(as_ctx, &v, &mut v_slot)?;
                    } else {
                        for bi in 0..b {
                            let k_b = k.narrow(0, bi, 1)?;
                            let v_b = v.narrow(0, bi, 1)?;
                            let mut ks_b = k_cache.narrow(0, bi, 1)?.narrow(1, write_offset, s_q)?;
                            let mut vs_b = v_cache.narrow(0, bi, 1)?.narrow(1, write_offset, s_q)?;
                            copy_into(as_ctx, &k_b, &mut ks_b)?;
                            copy_into(as_ctx, &v_b, &mut vs_b)?;
                        }
                    }

                    // Single-token decode fast path: 1 query attends to `0..write_offset + 1`.
                    if s_q == 1 {
                        let k_full = k_cache.narrow(1, 0, write_offset + 1)?.contiguous(as_ctx)?;
                        let v_full = v_cache.narrow(1, 0, write_offset + 1)?.contiguous(as_ctx)?;
                        attn.forward(
                            as_ctx,
                            &q,
                            &k_full,
                            &v_full,
                            AttnSpec::new()
                                .with_layer(self.layer_idx)
                                .with_causal(false)
                                .with_ulysses(UlyssesMode::Disabled)
                                .with_exact_layer(true),
                        )?
                    } else {
                        let total_k = write_offset + s_q;
                        let k_narrow = k_cache.narrow(1, 0, total_k)?;
                        let v_narrow = v_cache.narrow(1, 0, total_k)?;
                        let (k_full, v_full) = if b == 1 {
                            (k_narrow, v_narrow)
                        } else {
                            (k_narrow.contiguous(as_ctx)?, v_narrow.contiguous(as_ctx)?)
                        };
                        run_segmented_attention(
                            as_ctx,
                            &attn,
                            self.layer_idx,
                            &q,
                            &k_full,
                            &v_full,
                            write_offset,
                            segments,
                        )?
                    }
                }
                None => run_segmented_attention(
                    as_ctx,
                    &attn,
                    self.layer_idx,
                    &q,
                    &k,
                    &v,
                    0,
                    segments,
                )?,
            };
            let view_3d = attn_out.view([b, s_q, self.num_heads * self.head_dim])?;
            copy_into(as_ctx, &view_3d, dst)
        })?;
        self.o_proj.forward(ctx, &flat)
    }

    /// Execute `shared_mlp` + sparse top-k routed `ExpertBank` MoE for this layer.
    ///
    /// Routes via Strassen's device-side router (`moe_router_logits_f32` once across the full
    /// sequence + per-chunk `moe_route_topk_from_logits_device`), taking the zero-D2H full-bank
    /// grouped BF16 SwiGLU path ONLY when [`ExpertBank::can_pin_full_layer_bank`] admits it
    /// (already GPU-resident or explicitly admitted within VRAM headroom); otherwise streams
    /// only active experts via `ExpertBank::with_expert`.
    fn forward_moe(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        experts: &ExpertBank<HunyuanExpert>,
        stats: Option<&mut RoutingStats>,
    ) -> Result<Tensor> {
        self.forward_moe_with_chunk(ctx, x, experts, stats, MOE_TOKEN_CHUNK)
    }

    fn forward_moe_with_chunk(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        experts: &ExpertBank<HunyuanExpert>,
        stats: Option<&mut RoutingStats>,
        max_chunk_tokens: usize,
    ) -> Result<Tensor> {
        let (b, s, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let num_tokens = b * s;
        let num_experts = experts.experts_per_layer().max(1);
        let max_active_experts = num_tokens.saturating_mul(self.moe_topk).min(num_experts);
        let avg_tokens = num_tokens
            .saturating_mul(self.moe_topk)
            .div_ceil(max_active_experts.max(1));
        let inter = experts
            .get(self.layer_idx, 0)
            .map_or(self.shared_mlp.down_proj.in_features, |e| e.down_proj.in_features);
        ctx.declare_dynamic_bound(strassen::plan::DynamicBound::MaxActiveExperts {
            routed_experts: self.moe_topk,
            max_active_experts,
            bytes_per_expert: (avg_tokens as u64)
                .saturating_mul((2 * inter + d) as u64)
                .saturating_mul(2),
        });

        let out = ctx.scoped_out([b, s, d], x.dtype(), |s_ctx, dst| {
            let shared = self.shared_mlp.forward(s_ctx, x)?;
            copy_into(s_ctx, &shared, dst)
        })?;
        if num_tokens == 0 {
            return Ok(out);
        }

        let x_flat = x
            .view([num_tokens, d])
            .or_else(|_| contiguous(ctx, x)?.view([num_tokens, d]))?;
        let out_flat = out.view([num_tokens, d])?;

        // Scope full-sequence router logits `[T, E]` (FP32) so they are freed immediately when
        // this MoE layer finishes, while computing the router GEMM ONCE at full `M = num_tokens`
        // so token chunking never changes cuBLASLt algorithm selection or near-tie top-k routing.
        ctx.scope(|rs| {
            let logits_full = moe_router_logits_f32(rs, &x_flat, &self.gate_wg)?;

            // Hot path: fuse all BF16 experts' `gate_and_up_proj + SwiGLU` (`gate_first = false`
            // for Hunyuan-Image-3's `[up | gate]` layout) + `down_proj` into persistent grouped
            // GEMM launches using device-resident `MoeRoutingDevice` — ZERO D2H readback and
            // ONE layer-level pin across all chunks.
            let all_experts_grouped_bf16 = x_flat.dtype() == DType::Bf16
                && (0..num_experts).all(|exp_id| {
                    experts.get(self.layer_idx, exp_id).is_some_and(|exp| {
                        exp.gate_and_up_proj.is_unquantized_bf16_no_lora(rs)
                            && exp.down_proj.is_unquantized_bf16_no_lora(rs)
                            && exp.gate_and_up_proj.bias.is_none()
                            && exp.down_proj.bias.is_none()
                    })
                });

            if has_moe_grouped_gemm_swiglu(rs)
                && all_experts_grouped_bf16
                && self.try_forward_moe_grouped_bf16(
                    rs,
                    &x_flat,
                    &logits_full,
                    &out_flat,
                    experts,
                    num_experts,
                    max_active_experts,
                    max_chunk_tokens,
                )?
            {
                if let Some(st) = stats {
                    st.record_grouped_layer_upper_bound(
                        self.layer_idx,
                        num_tokens * self.moe_topk,
                        max_active_experts,
                    );
                }
                return Ok(());
            }

            // Streamed / quantized / tight-VRAM / CPU / DryRun fallback: routing, gather, and
            // combine still run through the device-side MoE ops; only the compact `(E + 1) * 4`
            // expert offset schedule drives `ExpertBank::with_expert` streaming.
            let mut seen_active = vec![false; num_experts];
            moe_for_each_token_chunk_from_logits(
                rs,
                &x_flat,
                &logits_full,
                self.moe_topk,
                max_chunk_tokens,
                |cs, range, x_sub, routing| {
                    let schedule = routing.active_expert_schedule(cs)?;
                    if schedule.is_empty() {
                        return Ok(());
                    }
                    let active_ids: Vec<usize> = schedule.iter().map(|&(e, _, _)| e).collect();
                    for &exp_id in &active_ids {
                        seen_active[exp_id] = true;
                    }
                    let initial_prefetch = active_ids.len().min(EXPERT_PREFETCH_LOOKAHEAD);
                    let _ = experts.prefetch(cs, self.layer_idx, &active_ids[..initial_prefetch]);

                    let selected = moe_gather_rows_device(cs, x_sub, routing)?;
                    let total_tokens = routing.num_tokens * routing.top_k;
                    let all_exp_out = cs.alloc([total_tokens, d], selected.dtype())?;
                    for (pos_in_active, &(exp_id, start, count)) in schedule.iter().enumerate() {
                        if let Some(&ahead_id) =
                            active_ids.get(pos_in_active + EXPERT_PREFETCH_LOOKAHEAD)
                        {
                            let _ = experts.prefetch(cs, self.layer_idx, &[ahead_id]);
                        }
                        let x_exp = selected.narrow(0, start, count)?;
                        let mut dst = all_exp_out.narrow(0, start, count)?;
                        cs.scope(|es| {
                            let y_exp = experts.with_expert(es, self.layer_idx, exp_id, |exp| {
                                exp.forward(es, &x_exp)
                            })?;
                            copy_into(es, &y_exp, &mut dst)
                        })?;
                    }
                    let routed = moe_combine_scatter_add_device(cs, &all_exp_out, routing)?;
                    let mut dst = out_flat.narrow(0, range.start, range.len())?;
                    add_in_place(cs, &mut dst, &routed)
                },
            )?;
            if let Some(st) = stats {
                let active_count = seen_active.iter().filter(|&&b| b).count();
                st.record_layer(self.layer_idx, num_tokens * self.moe_topk, active_count);
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Execute routed MoE FFN 100% device-side with persistent BF16 grouped GEMMs
    /// (`moe_grouped_gemm_swiglu_ptrs_bf16` + `moe_grouped_gemm_ptrs_bf16`) and zero D2H copies.
    ///
    /// Guards full-bank pinning via [`ExpertBank::can_pin_full_layer_bank`]: returns `Ok(false)`
    /// cleanly without pinning/evicting unless already GPU-resident or explicitly admitted in VRAM.
    #[allow(clippy::too_many_arguments)]
    fn try_forward_moe_grouped_bf16(
        &self,
        ctx: &StepCtx,
        x_flat: &Tensor,
        logits_full: &Tensor,
        out_flat: &Tensor,
        experts: &ExpertBank<HunyuanExpert>,
        num_experts: usize,
        max_active_experts: usize,
        max_chunk_tokens: usize,
    ) -> Result<bool> {
        if !experts.can_pin_full_layer_bank(ctx, self.layer_idx, max_active_experts)? { return Ok(false); }
        let d = x_flat.dim(1)?;
        let all_expert_ids: Vec<usize> = (0..num_experts).collect();
        let ran =
            experts.try_with_experts_pinned(ctx, self.layer_idx, &all_expert_ids, |pinned| {
                let mut gate_up_ws: Vec<Option<&WeightTensor>> = vec![None; num_experts];
                let mut down_ws: Vec<Option<&WeightTensor>> = vec![None; num_experts];
                for &(exp_id, exp) in pinned {
                    gate_up_ws[exp_id] = Some(&exp.gate_and_up_proj.weight);
                    down_ws[exp_id] = Some(&exp.down_proj.weight);
                }
                let inter_dim = pinned[0].1.down_proj.in_features;

                moe_for_each_token_chunk_from_logits(
                    ctx,
                    x_flat,
                    logits_full,
                    self.moe_topk,
                    max_chunk_tokens,
                    |cs, range, x_sub, routing| {
                        let selected = moe_gather_rows_device(cs, x_sub, routing)?;
                        // Hunyuan-Image-3 `gate_and_up_proj` is `[up | gate]` => `gate_first = false`.
                        let swiglu_out = moe_grouped_gemm_swiglu_ptrs_bf16(
                            cs,
                            &selected,
                            &gate_up_ws,
                            None,
                            &routing.expert_offsets,
                            inter_dim,
                            false,
                        )?;
                        let exp_out = moe_grouped_gemm_ptrs_bf16(
                            cs,
                            &swiglu_out,
                            &down_ws,
                            None,
                            &routing.expert_offsets,
                            d,
                        )?;
                        let routed = moe_combine_scatter_add_device(cs, &exp_out, routing)?;
                        let mut dst = out_flat.narrow(0, range.start, range.len())?;
                        add_in_place(cs, &mut dst, &routed)
                    },
                )
            })?;
        Ok(ran.is_some())
    }
}

/// Execute hybrid causal/bidirectional attention over `segments` (relative to `q_offset` into
/// `k_full`/`v_full`) with zero 4D mask kernel!
#[allow(clippy::too_many_arguments)]
pub fn run_segmented_attention(
    ctx: &StepCtx,
    attn: &Attention,
    layer_idx: usize,
    q: &Tensor,
    k_full: &Tensor,
    v_full: &Tensor,
    q_offset: usize,
    segments: &[AttnSegment],
) -> Result<Tensor> {
    let (b, s_q, num_heads, head_dim) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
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

    let mut seg_outs = Vec::with_capacity(segs.len());
    for &seg in segs {
        let seg_len = seg.end.saturating_sub(seg.start);
        if seg_len == 0 {
            continue;
        }
        let out_seg = ctx.scoped_out([b, seg_len, num_heads, head_dim], q.dtype(), |s, out| {
            let mut q_seg = q.narrow(1, seg.start, seg_len)?;
            let k_end = q_offset + seg.end;
            let mut k_seg = k_full.narrow(1, 0, k_end)?;
            let mut v_seg = v_full.narrow(1, 0, k_end)?;
            // `narrow(1, ...)` produces a non-contiguous batch stride when `b > 1` (Base Instruct
            // CFG batch=2); materialize contiguous slices inside this segment scope so every CUDA
            // SDPA backend (including scalar/fallback paths) reads batch 1 with exact strides.
            if b > 1 {
                q_seg = q_seg.contiguous(s)?;
                k_seg = k_seg.contiguous(s)?;
                v_seg = v_seg.contiguous(s)?;
            }
            let seg_res = attn.forward(
                s,
                &q_seg,
                &k_seg,
                &v_seg,
                AttnSpec::new()
                    .with_layer(layer_idx)
                    .with_causal(!seg.bidirectional)
                    .with_ulysses(UlyssesMode::Disabled),
            )?;
            copy_into(s, &seg_res, out)
        })?;
        seg_outs.push(out_seg);
    }

    if seg_outs.len() == 1 {
        Ok(seg_outs.into_iter().next().unwrap())
    } else {
        let refs: Vec<&Tensor> = seg_outs.iter().collect();
        cat(ctx, &refs, 1)
    }
}

/// All always-pinned decoder dense weights (`289` keys = 32 layers × 9 + `model.ln_f`).
#[derive(Debug, Clone)]
pub struct HunyuanDecoderDense {
    pub layers: Vec<HunyuanDecoderLayerDense>,
    pub ln_f: RMSNorm,
}

/// Complete 32-layer MoE transformer backbone with:
/// - Pinned `decoder_dense` (289 keys, ~2.38 GiB INT8)
/// - Streamed `experts: ExpertBank<HunyuanExpert>` (2,048 individual per-expert streaming regions)
/// - Stage-scoped `wte` (`model.wte.weight`) & `lm_head` (`lm_head.weight`)
pub struct HunyuanImage3Transformer {
    pub config: HunyuanImage3Config,
    pub wte: PinnedModule<WeightTensor>,
    pub decoder_dense: PinnedModule<HunyuanDecoderDense>,
    pub experts: ExpertBank<HunyuanExpert>,
    pub lm_head: PinnedModule<Linear>,
}

impl HunyuanImage3Transformer {
    pub fn load(wl: &WeightLoader, cfg: &HunyuanImage3Config) -> Result<Self> {
        let wte = wl.stage_group("hunyuan_wte", |g| {
            g.pp("model")
                .pp("wte")
                .tensor("weight", [cfg.vocab_size, cfg.hidden_size])
        })?;

        let decoder_dense = wl.pinned_group("hunyuan_decoder_dense", |g| {
            let m = g.pp("model");
            let layers_wl = m.pp("layers");
            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for i in 0..cfg.num_hidden_layers {
                layers.push(HunyuanDecoderLayerDense::load(
                    &layers_wl.pp(i.to_string()),
                    cfg,
                    i,
                )?);
            }
            let ln_f = m.rms_norm("ln_f", cfg.hidden_size, cfg.rms_norm_eps)?;
            Ok(HunyuanDecoderDense { layers, ln_f })
        })?;

        let experts = wl.expert_bank(
            cfg.num_hidden_layers,
            cfg.num_experts,
            |l, e| format!("hunyuan_l{l}_e{e}"),
            |l, e, loader| {
                HunyuanExpert::load(
                    &loader
                        .pp("model")
                        .pp("layers")
                        .pp(l.to_string())
                        .pp("mlp")
                        .pp("experts")
                        .pp(e.to_string()),
                    cfg.hidden_size,
                    cfg.moe_intermediate_size,
                )
            },
        )?;

        let lm_head = wl.stage_group("hunyuan_lm_head", |g| {
            g.linear("lm_head", cfg.hidden_size, cfg.vocab_size)
        })?;

        Ok(Self {
            config: cfg.clone(),
            wte,
            decoder_dense,
            experts,
            lm_head,
        })
    }

    /// Stage-scoped token embedding lookup (`[B, S]` -> `[B, S, hidden_size]` BF16).
    /// Unpins `wte` immediately after lookup so VRAM is free during denoising!
    pub fn embed_tokens(&self, ctx: &StepCtx, batch_ids: &[&[u32]]) -> Result<Tensor> {
        if batch_ids.is_empty() {
            return Err(Error::Config("embed_tokens requires batch_size >= 1".into()));
        }
        let seq_len = batch_ids[0].len();
        for (bi, row) in batch_ids.iter().enumerate() {
            if row.len() != seq_len {
                return Err(Error::Config(format!(
                    "embed_tokens batch[{bi}] len {} != {seq_len}",
                    row.len()
                )));
            }
        }
        self.wte.with_pinned(ctx, |w| {
            let mut flat_ids = Vec::with_capacity(batch_ids.len() * seq_len);
            for row in batch_ids {
                flat_ids.extend_from_slice(row);
            }
            let emb = embedding_lookup(ctx, w, &flat_ids)?;
            emb.view([batch_ids.len(), seq_len, self.config.hidden_size])
        })
    }

    /// Forward all 32 MoE decoder layers (WITHOUT `ln_f`, matching `HunyuanImage3Model.forward`
    /// where `ln_f` is applied only on the text logits path).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hidden(
        &self,
        ctx: &StepCtx,
        inputs_embeds: &Tensor,
        rope: &RopeTable,
        mut kv_cache: Option<&mut HunyuanKvCache>,
        write_offset: usize,
        segments: &[AttnSegment],
        mut stats: Option<&mut RoutingStats>,
    ) -> Result<Tensor> {
        self.decoder_dense.with_pinned(ctx, |dense| {
            let mut hidden = ctx.alloc(inputs_embeds.dim_vec(), inputs_embeds.dtype())?;
            copy_into(ctx, inputs_embeds, &mut hidden)?;
            let s_q = hidden.dim(1)?;
            for (layer_idx, layer) in dense.layers.iter().enumerate() {
                ctx.check_cancelled()?;
                ctx.scope(|s| {
                    let kv_layer = kv_cache.as_deref_mut().map(|c| {
                        let k = &mut c.keys[layer_idx];
                        let v = &mut c.values[layer_idx];
                        (k, v, write_offset)
                    });
                    let attn_delta = layer.forward_attention(s, &hidden, rope, kv_layer, segments)?;
                    add_in_place(s, &mut hidden, &attn_delta)?;
                    Ok(())
                })?;

                ctx.scope(|s| {
                    let xn2 = layer.post_attention_layernorm.forward(s, &hidden)?;
                    let moe_delta =
                        layer.forward_moe(s, &xn2, &self.experts, stats.as_deref_mut())?;
                    add_in_place(s, &mut hidden, &moe_delta)?;
                    Ok(())
                })?;
            }
            if let Some(cache) = kv_cache {
                cache.seq_len = write_offset + s_q;
            }
            Ok(hidden)
        })
    }

    /// Compute next-token FP32 logits `[B, vocab_size]` from the last hidden state position
    /// (`ln_f(h[:, -1:]) -> lm_head`), pinning `lm_head` only for this projection.
    pub fn project_last_logits(&self, ctx: &StepCtx, hidden_states: &Tensor) -> Result<Vec<f32>> {
        let (b, s, d) = (
            hidden_states.dim(0)?,
            hidden_states.dim(1)?,
            hidden_states.dim(2)?,
        );
        let last = hidden_states.narrow(1, s - 1, 1)?.contiguous(ctx)?.view([b, d])?;
        let normed = self
            .decoder_dense
            .with_pinned(ctx, |dense| dense.ln_f.forward(ctx, &last))?;
        let logits = self
            .lm_head
            .with_pinned(ctx, |head| head.forward(ctx, &normed))?;
        ctx.to_host_f32(&logits)
    }

    /// Execute one real values-free Hunyuan-Image-3 MoE forward step on `Engine::dry_run` (`cr-415`),
    /// recording real GQA attention, MoE routing/expert ops, and `DynamicBound::MaxActiveExperts`.
    pub fn dry_run_step(
        cfg: &HunyuanImage3Config,
        ctx: &StepCtx,
        batch: u32,
        seq_tokens: usize,
        loader: &WeightLoader,
    ) -> Result<()> {
        let b = batch.max(1) as usize;
        let seq = seq_tokens.max(1);
        let transformer = Self::load(loader, cfg)?;
        let inputs = ctx.alloc_persistent([b, seq, cfg.hidden_size], DType::Bf16)?;
        let mut kv_cache = HunyuanKvCache::allocate(
            ctx,
            cfg.num_hidden_layers,
            b,
            seq,
            cfg.num_key_value_heads,
            cfg.attention_head_dim,
            DType::Bf16,
        )?;
        let rope = RopeTable::from_1d(
            ctx,
            seq,
            cfg.attention_head_dim,
            cfg.rope_theta,
            RopeLayout::SplitHalf,
        )?;
        let segs = [AttnSegment {
            start: 0,
            end: seq,
            bidirectional: true,
        }];
        let _ = transformer.forward_hidden(ctx, &inputs, &rope, Some(&mut kv_cache), 0, &segs, None)?;
        Ok(())
    }

    /// Forward helper for `KvCacheOp::Append` reference check (no-op re-export).
    #[allow(dead_code)]
    fn _keep_kv_cache_import() {
        let _ = std::mem::size_of::<KvCacheOp<'static>>();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};

    use super::*;

    #[test]
    fn forward_moe_device_router_grouped_and_chunked_match_streamed_reference() {
        let mut cfg = HunyuanImage3Config::tiny(true);
        cfg.num_hidden_layers = 1;
        cfg.hidden_size = 16;
        cfg.intermediate_size = 8;
        cfg.moe_intermediate_size = 8;
        cfg.num_experts = 8;
        cfg.moe_topk = 2;

        let engine = Engine::cpu(SmArch::Sm89);
        let wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 41);
        let transformer = HunyuanImage3Transformer::load(&wl, &cfg).unwrap();
        let ctx = StepCtx::with_engine(engine, 2 * 1024 * 1024).unwrap();

        let (b, s, d) = (1usize, 7usize, cfg.hidden_size);
        let x_vals: Vec<f32> = (0..b * s * d).map(|i| ((i as f32) * 0.23).sin() * 0.5).collect();
        let x = ctx.from_host_f32_as_bf16(&x_vals, [b, s, d]).unwrap();

        transformer
            .decoder_dense
            .with_pinned(&ctx, |dense| {
                let layer = &dense.layers[0];

                // 1. Streamed device-routed path: unchunked vs chunked (chunk=3 -> 3+3+1) must be
                //    bit-identical and record routing stats across ALL chunks.
                let mut stats_full = RoutingStats::default();
                let out_full = layer.forward_moe_with_chunk(
                    &ctx,
                    &x,
                    &transformer.experts,
                    Some(&mut stats_full),
                    64,
                )?;
                let mut stats_chunk = RoutingStats::default();
                let out_chunk = layer.forward_moe_with_chunk(
                    &ctx,
                    &x,
                    &transformer.experts,
                    Some(&mut stats_chunk),
                    3,
                )?;

                let full_v = ctx.to_host_f32(&out_full)?;
                let chunk_v = ctx.to_host_f32(&out_chunk)?;
                assert_eq!(
                    chunk_v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    full_v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "chunked and unchunked forward_moe outputs must be bit-identical"
                );
                assert_eq!(stats_chunk.forwards, 1);
                assert_eq!(stats_chunk.total_routed_tokens, s * cfg.moe_topk);
                assert_eq!(
                    stats_chunk.total_expert_invocations,
                    stats_full.total_expert_invocations
                );

                // 2. Direct zero-D2H grouped BF16 SwiGLU pipeline (used on CUDA hot path) matches
                //    both chunked vs unchunked bit-for-bit and agrees with streamed BF16 reference.
                let x_flat = x.view([b * s, d])?;
                let logits = moe_router_logits_f32(&ctx, &x_flat, &layer.gate_wg)?;
                let run_grouped = |chunk: usize| -> Result<Vec<f32>> {
                    let out = ctx.scoped_out([b, s, d], DType::Bf16, |sc, dst| {
                        let shared = layer.shared_mlp.forward(sc, &x)?;
                        copy_into(sc, &shared, dst)
                    })?;
                    let out_flat = out.view([b * s, d])?;
                    let max_active = (b * s * cfg.moe_topk).min(cfg.num_experts);
                    assert!(layer.try_forward_moe_grouped_bf16(
                        &ctx,
                        &x_flat,
                        &logits,
                        &out_flat,
                        &transformer.experts,
                        cfg.num_experts,
                        max_active,
                        chunk,
                    )?);
                    ctx.to_host_f32(&out)
                };
                let grp_full = run_grouped(64)?;
                let grp_chunk = run_grouped(3)?;
                assert_eq!(
                    grp_chunk.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    grp_full.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "grouped device MoE chunked vs unchunked must be bit-identical"
                );
                let max_diff = full_v
                    .iter()
                    .zip(grp_full.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 2e-2,
                    "grouped BF16 SwiGLU vs streamed BF16 MoE max_diff={max_diff}"
                );
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn grouped_bf16_full_bank_guard_rejects_tight_budget_and_partial_active() {
        // 1. Canonical 64-expert Hunyuan-Image-3 (64 × 72 MiB = 4,608 MiB/layer) rejects full-bank
        //    pin under the default 6 GiB budget for both 1-token (8 active) and 64 active experts.
        let distil_t = HunyuanImage3Transformer::load(&WeightLoader::manifest(), &HunyuanImage3Config::distil()).unwrap();
        let default_ctx = StepCtx::new(64 * 1024);
        assert_eq!(distil_t.experts.layer_bytes(0).unwrap(), 64 * 72 * 1024 * 1024);
        assert!(!distil_t.experts.can_pin_full_layer_bank(&default_ctx, 0, 8).unwrap());
        assert!(!distil_t.experts.can_pin_full_layer_bank(&default_ctx, 0, 64).unwrap());

        // 2. Tiny runnable model: 1-token decode (max_active=2 < 8) rejects full-bank grouped pin
        //    and routes to streamed execution; full active count (8) fits budget and is eligible.
        let mut cfg = HunyuanImage3Config::tiny(true);
        (cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.moe_intermediate_size, cfg.num_experts, cfg.moe_topk) = (1, 16, 8, 8, 8, 2);
        let engine = Engine::cpu(SmArch::Sm89);
        let transformer = HunyuanImage3Transformer::load(&WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 53), &cfg).unwrap();
        let ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
        let x1 = ctx.from_host_f32_as_bf16(&vec![0.25f32; cfg.hidden_size], [1, 1, cfg.hidden_size]).unwrap();

        transformer.decoder_dense.with_pinned(&ctx, |dense| {
            let (layer, x_flat) = (&dense.layers[0], x1.view([1, cfg.hidden_size])?);
            let logits = moe_router_logits_f32(&ctx, &x_flat, &layer.gate_wg)?;
            let out_buf = ctx.alloc([1, cfg.hidden_size], DType::Bf16)?;
            assert!(!layer.try_forward_moe_grouped_bf16(&ctx, &x_flat, &logits, &out_buf, &transformer.experts, cfg.num_experts, cfg.moe_topk, 64)?);
            assert_eq!(transformer.experts.total_runs(), 0);

            let mut stats = RoutingStats::default();
            let _ = layer.forward_moe_with_chunk(&ctx, &x1, &transformer.experts, Some(&mut stats), 64)?;
            assert_eq!((stats.total_expert_invocations, stats.grouped_full_bank_layers, transformer.experts.total_runs()), (cfg.moe_topk, 0, cfg.moe_topk as u64));
            assert_eq!(stats.per_layer_active_counts, vec![cfg.moe_topk]);
            assert!(transformer.experts.can_pin_full_layer_bank(&ctx, 0, cfg.num_experts)?);
            Ok(())
        }).unwrap();

        // 3. RoutingStats separates zero-D2H grouped upper bounds from measured active counts.
        let mut s = RoutingStats::default();
        s.record_grouped_layer_upper_bound(0, 8192, 64);
        assert_eq!((s.forwards, s.total_routed_tokens, s.total_expert_invocations, s.grouped_full_bank_layers, s.grouped_upper_bound_expert_invocations), (1, 8192, 0, 1, 64));
        assert_eq!((s.mean_active_experts_per_layer(), s.mean_grouped_upper_bound_per_layer()), (0.0, 64.0));
    }
}
