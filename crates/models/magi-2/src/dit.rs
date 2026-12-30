//! MAGI-2 Diffusion Transformer (`Magi2Transformer`) and 1080p Refiner (`Magi2Refiner`).
//!
//! Implements every architectural block verbatim against `SandAI-org/MAGI-2/inference/model/magi2.py`,
//! `SandAI-org/MAGI-2-preview/inference/model/magi2_preview.py`, and
//! `SandAI-org/MAGI-2-preview/inference/model/magi2_refiner.py`:
//! - `PreAdapter` & `PostAdapter` (video / audio / text projections + channel `0..64` time overwrite)
//! - `HyperConnection` (`mHC` 4-stream Sinkhorn-Knopp doubly-stochastic mixing, `20` iterations)
//! - `MagiAttention` (GQA 64Q/8KV or MHA 24Q/24KV, per-modality Q/K RMSNorm, partial `FourierRope`,
//!   learned zero-value `sinks`, sigmoid output gate `linear_g`, 3D local block-window for Refiner)
//! - `MagiDenseMlp` (`mm_layers`: 3 modality-specific `swiglu7` MLPs)
//! - `MagiMoE` (optional `split_linear`/`merge_linear`, `16`/`12` heads × `256` experts, sigmoid +
//!   `expert_bias` + L1-norm × `route_scale` top-K router, `1` shared + `3` modality experts,
//!   head-tiled low-VRAM execution loop)
//! - Clean Strassen `Ops<'g>` graph builders (`record_swiglu7_ops`, `record_attention_ops`,
//!   `record_dense_mlp_ops`, `record_refiner_ops`) AND explicit Phase-1 kernel hooks
//!   ([`Magi2KernelHooks`]) ready to plug directly into `DitMoeStreamer` and fused `mhc` /
//!   `swiglu7` / `sinks` CUDA kernels.

use serde::{Deserialize, Serialize};
use strassen::prelude::*;

use crate::config::{
    LocalWindowAttnConfig, Magi2Config, Magi2Error, MhcConfig, MhcStyle, MoeConfig,
    MoeExpertLayout, NUM_MODALITY, Result, SwiGlu7Layout,
};
use crate::context::{ForwardContext, Modality, inject_time_features_inplace};
use crate::rope::{FourierRope, apply_rope_f32, apply_rope_ops};

/// Clamped SwiGLU7 constants verbatim from `magi2.py` & `magi2_preview.py`.
pub const SWIGLU7_ALPHA: f32 = 1.702;
pub const SWIGLU7_LIMIT: f32 = 7.0;
pub const SWIGLU7_BIAS: f32 = 1.0;

/// Default RMSNorm epsilon used across MAGI-2 (`1e-6`).
pub const MAGI2_NORM_EPS: f32 = 1e-6;

/// Phase-1 CUDA kernel integration seams for `Magi2Transformer` & `Magi2Refiner`.
///
/// Allows Phase 2A to run cleanly today on CPU & CUDA via portable Strassen `Ops<'g>` and
/// seamlessly switch to Phase 1's fused `strassen-kernels` (`mhc_sinkhorn20_4x4`,
/// `moe_topk_sigmoid_biased`, `swiglu7` + ConvRot-256 quantizer, fused `sinks` + sigmoid gate)
/// and 3-tier `DitMoeStreamer` without altering caller signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Magi2KernelHooks {
    /// Use fused zero-value attention sink + sigmoid output gate epilogue when available;
    /// otherwise uses exact virtual-key `Bias::Key` attention sinks.
    pub fused_attention_sinks: bool,
    /// Use fused `mhc_sinkhorn20_4x4` + stream mixing kernel when available.
    pub fused_mhc_sinkhorn: bool,
    /// Use fused `swiglu7` (+ ConvRot-256 activation quantization) kernel when available.
    pub fused_swiglu7: bool,
    /// Number of MoE heads evaluated per low-VRAM tile (`1` minimizes activation VRAM for 6 GiB
    /// caps; `None` defaults to all heads when VRAM is ample).
    pub moe_head_tile_size: Option<usize>,
    /// Enable Phase-1 3-tier `DitMoeStreamer` (VRAM / `PinnedHostBudget` / `io_uring O_DIRECT`).
    pub enable_dit_moe_streamer: bool,
}

impl Default for Magi2KernelHooks {
    fn default() -> Self {
        Self {
            fused_attention_sinks: false,
            fused_mhc_sinkhorn: false,
            fused_swiglu7: false,
            moe_head_tile_size: None,
            enable_dit_moe_streamer: false,
        }
    }
}

impl Magi2KernelHooks {
    /// Low-VRAM (6 GiB cap) profile: tiles MoE heads 1 at a time to keep intermediate buffers
    /// bounded (`<= 5.12 GiB` peak even at Flagship 720p 5s).
    pub fn low_vram_6gib() -> Self {
        Self {
            moe_head_tile_size: Some(1),
            enable_dit_moe_streamer: true,
            ..Self::default()
        }
    }
}

// ============================================================================
// Pure-Rust Reference Primitives (Bit-Exact Upstream Math & Kernel Oracle)
// ============================================================================

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

/// Clamped `swiglu7_pair` in FP32 verbatim from `magi2.py:100-103`:
/// `gate.clamp(max=7.0) * sigmoid(1.702 * gate) * (linear.clamp(-7.0, 7.0) + 1.0)`.
#[inline]
pub fn swiglu7_scalar(gate: f32, linear: f32) -> f32 {
    let g = gate.min(SWIGLU7_LIMIT);
    let u = linear.clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT);
    g * sigmoid_f32(SWIGLU7_ALPHA * g) * (u + SWIGLU7_BIAS)
}

/// Apply `swiglu7` over `[rows, 2 * dim]` -> `[rows, dim]` for either `SplitHalves` (Flagship)
/// or `Interleaved` (Preview / Refiner).
pub fn swiglu7_f32(x: &[f32], rows: usize, dim: usize, layout: SwiGlu7Layout) -> Result<Vec<f32>> {
    if x.len() != rows * 2 * dim {
        return Err(Magi2Error::Shape(format!(
            "swiglu7_f32 len {} != {rows} * 2 * {dim}",
            x.len()
        )));
    }
    let mut out = vec![0.0_f32; rows * dim];
    match layout {
        SwiGlu7Layout::SplitHalves => {
            for r in 0..rows {
                let row = &x[r * 2 * dim..(r + 1) * 2 * dim];
                let dst = &mut out[r * dim..(r + 1) * dim];
                for j in 0..dim {
                    dst[j] = swiglu7_scalar(row[j], row[dim + j]);
                }
            }
        }
        SwiGlu7Layout::Interleaved => {
            for r in 0..rows {
                let row = &x[r * 2 * dim..(r + 1) * 2 * dim];
                let dst = &mut out[r * dim..(r + 1) * dim];
                for j in 0..dim {
                    dst[j] = swiglu7_scalar(row[2 * j], row[2 * j + 1]);
                }
            }
        }
    }
    Ok(out)
}

/// Per-modality (or unscaled) RMSNorm over last dimension `dim`, supporting both direct scaling
/// (`weight`, Flagship) and zero-centered scaling (`1 + weight`, Preview / Refiner).
pub fn rms_norm_f32(
    x: &[f32],
    weight: Option<&[f32]>,
    sizes: &[usize; NUM_MODALITY],
    dim: usize,
    eps: f32,
    zero_centered: bool,
) -> Result<Vec<f32>> {
    if dim == 0 || !x.len().is_multiple_of(dim) {
        return Err(Magi2Error::Shape(format!(
            "rms_norm_f32 len {} incompatible with dim {dim}",
            x.len()
        )));
    }
    let total_rows = x.len() / dim;
    let total_tokens: usize = sizes.iter().sum();
    let per_token_groups = if total_tokens > 0 && total_rows.is_multiple_of(total_tokens) {
        total_rows / total_tokens
    } else {
        1
    };

    let num_mod_w = match weight {
        Some(w) => {
            if !w.len().is_multiple_of(dim) {
                return Err(Magi2Error::Shape(format!(
                    "rms_norm weight len {} not divisible by dim {dim}",
                    w.len()
                )));
            }
            w.len() / dim
        }
        None => 0,
    };

    let mut out = vec![0.0_f32; x.len()];
    for r in 0..total_rows {
        let tok = r / per_token_groups;
        let mod_idx = if num_mod_w > 1 {
            if tok < sizes[0] {
                0
            } else if tok < sizes[0] + sizes[1] {
                1
            } else {
                2
            }
        } else {
            0
        };
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mean_sq = src.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv_rms = (mean_sq + eps).sqrt().recip();
        match weight {
            Some(w) => {
                let w_slice = &w[mod_idx * dim..(mod_idx + 1) * dim];
                for j in 0..dim {
                    let scale = if zero_centered {
                        1.0_f32 + w_slice[j]
                    } else {
                        w_slice[j]
                    };
                    dst[j] = src[j] * inv_rms * scale;
                }
            }
            None => {
                for j in 0..dim {
                    dst[j] = src[j] * inv_rms;
                }
            }
        }
    }
    Ok(out)
}

/// Bias-free per-modality linear `[num_modality * out_features, in_features]` applied over
/// modality-sorted rows (`sizes`), verbatim from `magi2.py::GroupedLinear`.
pub fn grouped_linear_f32(
    x: &[f32],
    weight: &[f32],
    in_features: usize,
    out_features: usize,
    num_modality: usize,
    sizes: &[usize; NUM_MODALITY],
) -> Result<Vec<f32>> {
    if !x.len().is_multiple_of(in_features) {
        return Err(Magi2Error::Shape(format!(
            "grouped_linear_f32 input len {} not divisible by in_features {in_features}",
            x.len()
        )));
    }
    let rows = x.len() / in_features;
    if weight.len() != num_modality * out_features * in_features {
        return Err(Magi2Error::Shape(format!(
            "grouped_linear_f32 weight len {} != {num_modality}*{out_features}*{in_features}",
            weight.len()
        )));
    }
    let mut out = vec![0.0_f32; rows * out_features];
    if num_modality == 1 {
        matmul_nt_f32(x, weight, &mut out, rows, out_features, in_features);
        return Ok(out);
    }
    let mut row_start = 0usize;
    for (m, &sz) in sizes.iter().enumerate() {
        if sz == 0 {
            continue;
        }
        let w_off = m * out_features * in_features;
        matmul_nt_f32(
            &x[row_start * in_features..(row_start + sz) * in_features],
            &weight[w_off..w_off + out_features * in_features],
            &mut out[row_start * out_features..(row_start + sz) * out_features],
            sz,
            out_features,
            in_features,
        );
        row_start += sz;
    }
    Ok(out)
}

fn matmul_nt_f32(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        let o_row = &mut out[r * n..(r + 1) * n];
        for c in 0..n {
            let b_row = &b[c * k..(c + 1) * k];
            let mut acc = 0.0_f32;
            for j in 0..k {
                acc += a_row[j] * b_row[j];
            }
            o_row[c] = acc;
        }
    }
}

fn linear_bias_f32(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_features];
    matmul_nt_f32(x, weight, &mut out, rows, out_features, in_features);
    if let Some(b) = bias {
        for r in 0..rows {
            for c in 0..out_features {
                out[r * out_features + c] += b[c];
            }
        }
    }
    out
}

/// Sinkhorn-Knopp doubly-stochastic projection of `[T, n, n]` logits (Flagship row-softmax init).
pub fn sinkhorn_knopp_f32(logits: &[f32], rows: usize, n: usize, iters: usize, eps: f32) -> Result<Vec<f32>> {
    sinkhorn_knopp_with_mode_f32(logits, rows, n, iters, eps, true)
}

/// Sinkhorn-Knopp doubly-stochastic projection of `[T, n, n]` logits verbatim from:
/// - `row_softmax_init = true` (`magi2.py::HyperConnection`): `softmax(logits, dim=-1) + eps`
/// - `row_softmax_init = false` (`magi2_preview.py:1681`): `exp(logits - amax(dim=(-2, -1)))`
/// followed by `iters` iterations of column normalization (`dim=-2`) then row normalization (`dim=-1`).
pub fn sinkhorn_knopp_with_mode_f32(
    logits: &[f32],
    rows: usize,
    n: usize,
    iters: usize,
    eps: f32,
    row_softmax_init: bool,
) -> Result<Vec<f32>> {
    if logits.len() != rows * n * n {
        return Err(Magi2Error::Shape(format!(
            "sinkhorn_knopp_f32 len {} != {rows}*{n}*{n}",
            logits.len()
        )));
    }
    let mut out = vec![0.0_f32; logits.len()];
    let mut mat = vec![0.0_f32; n * n];
    let mut col_sums = vec![0.0_f32; n];
    for t in 0..rows {
        let src = &logits[t * n * n..(t + 1) * n * n];
        if row_softmax_init {
            // Flagship: initial row-wise softmax + eps
            for i in 0..n {
                let row = &src[i * n..(i + 1) * n];
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f32;
                for j in 0..n {
                    let e = (row[j] - max_v).exp();
                    mat[i * n + j] = e;
                    sum += e;
                }
                let inv = 1.0_f32 / sum;
                for j in 0..n {
                    mat[i * n + j] = mat[i * n + j] * inv + eps;
                }
            }
        } else {
            // Preview: global max across all n*n entries
            let gmax = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for k in 0..(n * n) {
                mat[k] = (src[k] - gmax).exp();
            }
        }
        for _ in 0..iters {
            // Column norm (dim = -2)
            col_sums.fill(0.0);
            for i in 0..n {
                for j in 0..n {
                    col_sums[j] += mat[i * n + j];
                }
            }
            for i in 0..n {
                for j in 0..n {
                    mat[i * n + j] /= col_sums[j] + eps;
                }
            }
            // Row norm (dim = -1)
            for i in 0..n {
                let row_sum: f32 = mat[i * n..(i + 1) * n].iter().sum();
                let inv = 1.0_f32 / (row_sum + eps);
                for j in 0..n {
                    mat[i * n + j] *= inv;
                }
            }
        }
        out[t * n * n..(t + 1) * n * n].copy_from_slice(&mat);
    }
    Ok(out)
}

/// 3D block-window neighborhood predicate for `Magi2Refiner` (`block_t=8, block_hw=4, radius=2`).
///
/// Two video tokens `(t0, h0, w0)` and `(t1, h1, w1)` attend to each other when their 3D block
/// coordinates `(t / block_t, h / block_hw, w / block_hw)` lie within `(r_t, r_h, r_w)`.
#[inline]
pub fn refiner_3d_block_window_visible(
    a: [usize; 3],
    b: [usize; 3],
    cfg: &LocalWindowAttnConfig,
) -> bool {
    let bt = cfg.block_t_size.max(1);
    let bs = cfg.block_size.max(1);
    let dt = (a[0] / bt).abs_diff(b[0] / bt);
    let dh = (a[1] / bs).abs_diff(b[1] / bs);
    let dw = (a[2] / bs).abs_diff(b[2] / bs);
    dt <= cfg.block_t_radius && dh <= cfg.block_h_radius && dw <= cfg.block_w_radius
}

/// GQA/MHA softmax attention with optional learned zero-value `sinks` and optional 3D local window
/// mask, verbatim from `magi2.py::attention_with_sinks`:
///
/// For every valid query row `i < valid` and head `h`, virtual sink keys carry logits `sinks[s, h]`
/// and value `0`, which rescales standard attention by `exp(lse) / (exp(lse) + sum_s exp(sinks[s, h]))`
/// (equivalently `sigmoid(lse - sink)` for 1 sink token). Padding rows `valid..seq` output zeros.
#[allow(clippy::too_many_arguments)]
pub fn attention_with_sinks_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sinks: Option<&[f32]>,
    sink_token_num: usize,
    seq: usize,
    valid: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    video_grid_coords: Option<&[[usize; 3]]>,
    local_window: Option<&LocalWindowAttnConfig>,
) -> Result<Vec<f32>> {
    if q.len() != seq * heads_q * head_dim
        || k.len() != seq * heads_kv * head_dim
        || v.len() != seq * heads_kv * head_dim
    {
        return Err(Magi2Error::Shape(
            "attention_with_sinks_f32 Q/K/V shape mismatch".into(),
        ));
    }
    let heads_per_kv = heads_q / heads_kv;
    let scale = (head_dim as f32).sqrt().recip();
    let mut out = vec![0.0_f32; q.len()];
    let mut logits = vec![0.0_f32; valid];

    for h in 0..heads_q {
        let kvh = h / heads_per_kv;
        for qi in 0..valid {
            let q_base = (qi * heads_q + h) * head_dim;
            let mut max_l = f32::NEG_INFINITY;
            for (ki, slot) in logits.iter_mut().enumerate() {
                if let (Some(coords), Some(lw)) = (video_grid_coords, local_window) {
                    if qi < coords.len()
                        && ki < coords.len()
                        && !refiner_3d_block_window_visible(coords[qi], coords[ki], lw)
                    {
                        *slot = f32::NEG_INFINITY;
                        continue;
                    }
                }
                let k_base = (ki * heads_kv + kvh) * head_dim;
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q[q_base + d] * k[k_base + d];
                }
                let s = dot * scale;
                *slot = s;
                if s > max_l {
                    max_l = s;
                }
            }
            // Include virtual zero-value sink logits directly in the exact log-sum-exp!
            if let Some(s_buf) = sinks {
                for st in 0..sink_token_num {
                    let sl = s_buf[st * heads_q + h];
                    if sl > max_l {
                        max_l = sl;
                    }
                }
            }
            let mut denom = 0.0_f32;
            for slot in &mut logits {
                if slot.is_finite() {
                    *slot = (*slot - max_l).exp();
                    denom += *slot;
                } else {
                    *slot = 0.0;
                }
            }
            if let Some(s_buf) = sinks {
                for st in 0..sink_token_num {
                    denom += (s_buf[st * heads_q + h] - max_l).exp();
                }
            }
            let inv_denom = if denom > 0.0 { 1.0_f32 / denom } else { 0.0 };
            let o_base = (qi * heads_q + h) * head_dim;
            for (ki, &w_unnorm) in logits.iter().enumerate() {
                let prob = w_unnorm * inv_denom;
                if prob == 0.0 {
                    continue;
                }
                let v_base = (ki * heads_kv + kvh) * head_dim;
                for d in 0..head_dim {
                    out[o_base + d] += prob * v[v_base + d];
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Layer & Model Weight Containers (Flagship 482B, Preview 114B, Refiner 7B)
// ============================================================================

/// `HyperConnection` (`mHC`) weights for one branch (attention or MLP).
#[derive(Debug, Clone)]
pub struct HyperConnectionWeights {
    pub num_stream: usize,
    pub hidden_size: usize,
    pub num_modality: usize,
    pub style: MhcStyle,
    pub sinkhorn_iters: usize,
    pub sinkhorn_eps: f32,
    /// Flagship: `[num_modality * (2n + n^2), n*c]`. Preview: `[2n + n^2, n*c]`.
    pub proj_weight: Vec<f32>,
    /// `[2n + n^2]` (`pre[n], post[n], res[n*n]`).
    pub bias: Vec<f32>,
    /// Optional Preview zero-centered `mhc_norm.weight [num_modality * n * c]`.
    pub norm_weight: Option<Vec<f32>>,
    /// Preview affine scales `[alpha_pre, alpha_post, alpha_res]` (all `1.0` for Flagship).
    pub alphas: [f32; 3],
}

impl HyperConnectionWeights {
    /// Mix `n` residual streams `s [T, n, c]` into branch input `[T, c]` and return
    /// `(h_post [T, n], h_res [T, n, n], branch_in [T, c])`.
    pub fn pre(
        &self,
        streams: &[f32],
        ctx: &ForwardContext,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let rows = ctx.total_rows();
        let (n, c) = (self.num_stream, self.hidden_size);
        let width = n * c;
        let out_dim = 2 * n + n * n;

        let normed = match self.style {
            MhcStyle::Flagship => rms_norm_f32(streams, None, &ctx.sizes, width, MAGI2_NORM_EPS, false)?,
            MhcStyle::PreviewAffine => rms_norm_f32(
                streams,
                self.norm_weight.as_deref(),
                &ctx.sizes,
                width,
                MAGI2_NORM_EPS,
                true,
            )?,
            MhcStyle::None => {
                return Err(Magi2Error::Config(
                    "HyperConnectionWeights::pre called when mHC is disabled".into(),
                ));
            }
        };

        let proj_mod = match self.style {
            MhcStyle::Flagship => self.num_modality,
            MhcStyle::PreviewAffine => 1,
            MhcStyle::None => 1,
        };
        let mut h = grouped_linear_f32(&normed, &self.proj_weight, width, out_dim, proj_mod, &ctx.sizes)?;
        let matmul_scale = match self.style {
            MhcStyle::Flagship => 1.0_f32,
            MhcStyle::PreviewAffine => (width as f32).sqrt().recip(),
            MhcStyle::None => 1.0_f32,
        };

        let mut h_post = vec![0.0_f32; rows * n];
        let mut res_logits = vec![0.0_f32; rows * n * n];
        let mut mixed = vec![0.0_f32; rows * c];

        for t in 0..rows {
            let row = &mut h[t * out_dim..(t + 1) * out_dim];
            // Pre weights -> sigmoid -> mix streams into branch input
            for s in 0..n {
                let pre_logit = row[s] * matmul_scale * self.alphas[0] + self.bias[s];
                let w = sigmoid_f32(pre_logit);
                let src = &streams[(t * n + s) * c..(t * n + s + 1) * c];
                let dst = &mut mixed[t * c..(t + 1) * c];
                for j in 0..c {
                    dst[j] += w * src[j];
                }
            }
            // Post weights -> 2 * sigmoid
            for s in 0..n {
                let post_logit = row[n + s] * matmul_scale * self.alphas[1] + self.bias[n + s];
                h_post[t * n + s] = 2.0_f32 * sigmoid_f32(post_logit);
            }
            // Residual mixing logits
            for k in 0..(n * n) {
                res_logits[t * n * n + k] =
                    row[2 * n + k] * matmul_scale * self.alphas[2] + self.bias[2 * n + k];
            }
        }

        let h_res = sinkhorn_knopp_with_mode_f32(
            &res_logits,
            rows,
            n,
            self.sinkhorn_iters,
            self.sinkhorn_eps,
            self.style == MhcStyle::Flagship,
        )?;
        Ok((h_post, h_res, mixed))
    }

    /// Update `n` residual streams: `s_new[t, i, c] = sum_j h_res[t, i, j] * s[t, j, c] + h_post[t, i] * out[t, c]`.
    pub fn post(
        streams: &[f32],
        branch_out: &[f32],
        h_post: &[f32],
        h_res: &[f32],
        rows: usize,
        n: usize,
        c: usize,
    ) -> Vec<f32> {
        let mut next = vec![0.0_f32; rows * n * c];
        for t in 0..rows {
            let out_row = &branch_out[t * c..(t + 1) * c];
            for i in 0..n {
                let dst = &mut next[(t * n + i) * c..(t * n + i + 1) * c];
                let post_g = h_post[t * n + i];
                for j in 0..n {
                    let r_ij = h_res[(t * n + i) * n + j];
                    let s_j = &streams[(t * n + j) * c..(t * n + j + 1) * c];
                    for k in 0..c {
                        dst[k] += r_ij * s_j[k];
                    }
                }
                for k in 0..c {
                    dst[k] += post_g * out_row[k];
                }
            }
        }
        next
    }
}

/// `MagiAttention` weights for one transformer layer.
#[derive(Debug, Clone)]
pub struct MagiAttentionWeights {
    pub hidden_size: usize,
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub head_dim: usize,
    pub num_modality: usize,
    pub zero_centered_norm: bool,
    pub sink_token_num: usize,
    pub pre_norm: Vec<f32>,
    pub linear_g: Option<Vec<f32>>,
    pub linear_qkv: Vec<f32>,
    pub linear_proj: Vec<f32>,
    pub sinks: Option<Vec<f32>>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

impl MagiAttentionWeights {
    /// Forward pass verbatim from `magi2.py::Attention::forward` (and Refiner local window).
    pub fn forward(
        &self,
        x: &[f32],
        rope: &[f32],
        ctx: &ForwardContext,
        video_grid_coords: Option<&[[usize; 3]]>,
        local_window: Option<&LocalWindowAttnConfig>,
    ) -> Result<Vec<f32>> {
        let rows = ctx.total_rows();
        let (c, hq, hkv, d) = (
            self.hidden_size,
            self.num_heads_q,
            self.num_heads_kv,
            self.head_dim,
        );
        let q_size = hq * d;
        let kv_size = hkv * d;

        let x_norm = rms_norm_f32(
            x,
            Some(&self.pre_norm),
            &ctx.sizes,
            c,
            MAGI2_NORM_EPS,
            self.zero_centered_norm,
        )?;
        let gate_logits = match &self.linear_g {
            Some(wg) => Some(grouped_linear_f32(
                &x_norm,
                wg,
                c,
                hq,
                self.num_modality,
                &ctx.sizes,
            )?),
            None => None,
        };
        let qkv = grouped_linear_f32(
            &x_norm,
            &self.linear_qkv,
            c,
            q_size + 2 * kv_size,
            self.num_modality,
            &ctx.sizes,
        )?;

        let total_qkv = q_size + 2 * kv_size;
        let mut q = vec![0.0_f32; rows * q_size];
        let mut k = vec![0.0_f32; rows * kv_size];
        let mut v = vec![0.0_f32; rows * kv_size];
        for r in 0..rows {
            let row = &qkv[r * total_qkv..(r + 1) * total_qkv];
            q[r * q_size..(r + 1) * q_size].copy_from_slice(&row[..q_size]);
            k[r * kv_size..(r + 1) * kv_size].copy_from_slice(&row[q_size..q_size + kv_size]);
            v[r * kv_size..(r + 1) * kv_size]
                .copy_from_slice(&row[q_size + kv_size..q_size + 2 * kv_size]);
        }

        // Norms run in modality-sorted order; RoPE and SDPA run in sequence order (`inv_perm`).
        let q_n = rms_norm_f32(
            &q,
            Some(&self.q_norm),
            &ctx.sizes,
            d,
            MAGI2_NORM_EPS,
            self.zero_centered_norm,
        )?;
        let k_n = rms_norm_f32(
            &k,
            Some(&self.k_norm),
            &ctx.sizes,
            d,
            MAGI2_NORM_EPS,
            self.zero_centered_norm,
        )?;
        let q_seq = apply_rope_f32(&ctx.inv_permute_rows_f32(&q_n, q_size)?, rope, rows, hq, d)?;
        let k_seq = apply_rope_f32(&ctx.inv_permute_rows_f32(&k_n, kv_size)?, rope, rows, hkv, d)?;
        let v_seq = ctx.inv_permute_rows_f32(&v, kv_size)?;

        let attn_seq = attention_with_sinks_f32(
            &q_seq,
            &k_seq,
            &v_seq,
            self.sinks.as_deref(),
            self.sink_token_num,
            rows,
            ctx.valid,
            hq,
            hkv,
            d,
            video_grid_coords,
            local_window,
        )?;

        // Re-permute back to modality order and apply sigmoid output gate `linear_g`.
        let mut attn_mod = ctx.permute_rows_f32(&attn_seq, q_size)?;
        if let Some(g) = gate_logits {
            for r in 0..rows {
                for h in 0..hq {
                    let s = sigmoid_f32(g[r * hq + h]);
                    let base = (r * hq + h) * d;
                    for j in 0..d {
                        attn_mod[base + j] *= s;
                    }
                }
            }
        }
        grouped_linear_f32(
            &attn_mod,
            &self.linear_proj,
            q_size,
            c,
            self.num_modality,
            &ctx.sizes,
        )
    }
}

/// Dense SwiGLU7 MLP (`mm_layers`, 1 or 3 modalities).
#[derive(Debug, Clone)]
pub struct MagiDenseMlpWeights {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_modality: usize,
    pub zero_centered_norm: bool,
    pub swiglu7_layout: SwiGlu7Layout,
    pub pre_norm: Vec<f32>,
    pub gate_up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

impl MagiDenseMlpWeights {
    pub fn forward(&self, x: &[f32], ctx: &ForwardContext) -> Result<Vec<f32>> {
        let rows = ctx.total_rows();
        let x_n = rms_norm_f32(
            x,
            Some(&self.pre_norm),
            &ctx.sizes,
            self.hidden_size,
            MAGI2_NORM_EPS,
            self.zero_centered_norm,
        )?;
        let gu = grouped_linear_f32(
            &x_n,
            &self.gate_up_proj,
            self.hidden_size,
            2 * self.intermediate_size,
            self.num_modality,
            &ctx.sizes,
        )?;
        let act = swiglu7_f32(&gu, rows, self.intermediate_size, self.swiglu7_layout)?;
        grouped_linear_f32(
            &act,
            &self.down_proj,
            self.intermediate_size,
            self.hidden_size,
            self.num_modality,
            &ctx.sizes,
        )
    }
}

/// Multi-Head MoE (`MagiMoE`) weights matching both Flagship 482B (`PackedGateUp`, 16 heads)
/// and Preview 114B (`SeparateGateUp`, 12 heads).
#[derive(Debug, Clone)]
pub struct MagiMoEWeights {
    pub hidden_size: usize,
    pub moe_hidden_size: usize,
    pub num_heads: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub route_norm: bool,
    pub expert_intermediate: usize,
    pub shared_intermediate: usize,
    pub modality_intermediate: usize,
    pub zero_centered_norm: bool,
    pub swiglu7_layout: SwiGlu7Layout,
    pub expert_layout: MoeExpertLayout,
    pub pre_norm: Vec<f32>,
    pub split_linear: Option<Vec<f32>>,
    pub merge_linear: Option<Vec<f32>>,
    /// `[num_heads * num_experts, d_head]` FP32 router weights.
    pub router_weight: Vec<f32>,
    /// `[num_heads * num_experts]` FP32 expert bias (steers top-K selection ONLY, never weights!).
    pub router_expert_bias: Vec<f32>,
    /// `[num_heads * num_experts, 2 * expert_intermediate, d_head]` (gate rows `:f`, up rows `f:`).
    pub w_gate_up: Vec<f32>,
    /// `[num_heads * num_experts, d_head, expert_intermediate]`.
    pub w_down: Vec<f32>,
    pub shared_gate_up_proj: Vec<f32>,
    pub shared_down_proj: Vec<f32>,
    pub modality_gate_up_proj: Vec<f32>,
    pub modality_down_proj: Vec<f32>,
}

impl MagiMoEWeights {
    /// Forward pass with head-tiled low-VRAM execution loop (`head_tile_size`).
    ///
    /// Notice that tiling across MoE heads `0..num_heads` in tiles of `head_tile_size` produces
    /// **bit-for-bit identical** output to full-width execution because every head routes and
    /// sums independently over its disjoint `d_head` slice!
    pub fn forward(
        &self,
        x: &[f32],
        ctx: &ForwardContext,
        head_tile_size: Option<usize>,
    ) -> Result<Vec<f32>> {
        let rows = ctx.total_rows();
        let c = self.hidden_size;
        let mid = self.moe_hidden_size;
        let d_head = mid / self.num_heads;
        let f = self.expert_intermediate;
        let tile = head_tile_size.unwrap_or(self.num_heads).clamp(1, self.num_heads);

        let x_n = rms_norm_f32(
            x,
            Some(&self.pre_norm),
            &ctx.sizes,
            c,
            MAGI2_NORM_EPS,
            self.zero_centered_norm,
        )?;

        // 1. Optional split_linear (`6144 -> 8192` Flagship, `3072 -> 3072` Preview)
        let moe_in = match &self.split_linear {
            Some(w) => grouped_linear_f32(&x_n, w, c, mid, 1, &ctx.sizes)?,
            None => x_n.clone(),
        };

        // 2. Head-tiled multi-head routed MoE loop (low-VRAM friendly!)
        let mut moe_out = vec![0.0_f32; rows * mid];
        let mut scores = vec![0.0_f32; self.num_experts];
        let mut biased = vec![0.0_f32; self.num_experts];
        let mut act_buf = vec![0.0_f32; f];

        for h_start in (0..self.num_heads).step_by(tile) {
            let h_end = (h_start + tile).min(self.num_heads);
            for h in h_start..h_end {
                let r_head_base = h * self.num_experts;
                for t in 0..rows {
                    let x_h = &moe_in[t * mid + h * d_head..t * mid + (h + 1) * d_head];
                    // Sigmoid router + expert_bias (bias steers selection, NOT gathered weights!)
                    for e in 0..self.num_experts {
                        let rw_off = (r_head_base + e) * d_head;
                        let mut dot = 0.0_f32;
                        for j in 0..d_head {
                            dot += x_h[j] * self.router_weight[rw_off + j];
                        }
                        let sc = sigmoid_f32(dot);
                        scores[e] = sc;
                        biased[e] = sc + self.router_expert_bias[r_head_base + e];
                    }
                    // Deterministic top-K by biased score (tie-break by lower expert index)
                    let mut order: Vec<usize> = (0..self.num_experts).collect();
                    order.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]).then_with(|| a.cmp(&b)));
                    order.truncate(self.top_k);

                    let mut probs: Vec<f32> = order.iter().map(|&e| scores[e]).collect();
                    if self.route_norm {
                        let l1: f32 = probs.iter().map(|v| v.abs()).sum();
                        let denom = l1.max(1e-12);
                        for p in &mut probs {
                            *p = (*p / denom) * self.route_scale;
                        }
                    } else {
                        for p in &mut probs {
                            *p *= self.route_scale;
                        }
                    }

                    let dst = &mut moe_out[t * mid + h * d_head..t * mid + (h + 1) * d_head];
                    for (&e, &prob) in order.iter().zip(probs.iter()) {
                        let global_e = r_head_base + e;
                        let gu_off = global_e * (2 * f * d_head);
                        let dn_off = global_e * (d_head * f);
                        for j in 0..f {
                            let g_row = &self.w_gate_up[gu_off + j * d_head..gu_off + (j + 1) * d_head];
                            let u_row = &self.w_gate_up
                                [gu_off + (f + j) * d_head..gu_off + (f + j + 1) * d_head];
                            let (mut gv, mut uv) = (0.0_f32, 0.0_f32);
                            for k in 0..d_head {
                                gv += x_h[k] * g_row[k];
                                uv += x_h[k] * u_row[k];
                            }
                            act_buf[j] = swiglu7_scalar(gv, uv);
                        }
                        for o in 0..d_head {
                            let dn_row = &self.w_down[dn_off + o * f..dn_off + (o + 1) * f];
                            let mut acc = 0.0_f32;
                            for j in 0..f {
                                acc += act_buf[j] * dn_row[j];
                            }
                            dst[o] += prob * acc;
                        }
                    }
                }
            }
        }

        // 3. Optional merge_linear (`8192 -> 6144` Flagship, `3072 -> 3072` Preview)
        let routed = match &self.merge_linear {
            Some(w) => grouped_linear_f32(&moe_out, w, mid, c, 1, &ctx.sizes)?,
            None => moe_out,
        };

        // 4. Shared expert (1 expert across all tokens)
        let sh_gu = grouped_linear_f32(
            &x_n,
            &self.shared_gate_up_proj,
            c,
            2 * self.shared_intermediate,
            1,
            &ctx.sizes,
        )?;
        let sh_act = swiglu7_f32(&sh_gu, rows, self.shared_intermediate, self.swiglu7_layout)?;
        let shared = grouped_linear_f32(
            &sh_act,
            &self.shared_down_proj,
            self.shared_intermediate,
            c,
            1,
            &ctx.sizes,
        )?;

        // 5. Modality-specific experts (3 experts, 1 per modality slice)
        let mod_gu = grouped_linear_f32(
            &x_n,
            &self.modality_gate_up_proj,
            c,
            2 * self.modality_intermediate,
            NUM_MODALITY,
            &ctx.sizes,
        )?;
        let mod_act = swiglu7_f32(&mod_gu, rows, self.modality_intermediate, self.swiglu7_layout)?;
        let specific = grouped_linear_f32(
            &mod_act,
            &self.modality_down_proj,
            self.modality_intermediate,
            c,
            NUM_MODALITY,
            &ctx.sizes,
        )?;

        let mut total = routed;
        for i in 0..total.len() {
            total[i] += shared[i] + specific[i];
        }
        Ok(total)
    }
}

/// MLP branch inside one MAGI-2 transformer layer.
#[derive(Debug, Clone)]
pub enum MagiLayerMlp {
    Dense(MagiDenseMlpWeights),
    MoE(MagiMoEWeights),
}

/// One MAGI-2 transformer layer (Attention + Dense/MoE MLP + optional 4-stream `mHC`).
#[derive(Debug, Clone)]
pub struct MagiTransformerLayer {
    pub layer_idx: usize,
    pub attention: MagiAttentionWeights,
    pub mlp: MagiLayerMlp,
    pub mhc_attn: Option<HyperConnectionWeights>,
    pub mhc_mlp: Option<HyperConnectionWeights>,
}

/// `PreAdapter` weights (`video_embedder`, `audio_embedder`, `text_embedder`).
#[derive(Debug, Clone)]
pub struct PreAdapterWeights {
    pub width: usize,
    pub video_in_channels: usize,
    pub audio_in_channels: usize,
    pub text_in_channels: usize,
    pub video_weight: Vec<f32>,
    pub video_bias: Vec<f32>,
    pub audio_weight: Vec<f32>,
    pub audio_bias: Vec<f32>,
    pub text_weight: Vec<f32>,
    pub text_bias: Vec<f32>,
}

impl PreAdapterWeights {
    pub fn forward(&self, x: &[f32], text: &[f32], modality: &[u8]) -> Result<Vec<f32>> {
        let rows = modality.len();
        let x_cols = self.video_in_channels.max(self.audio_in_channels);
        if x.len() != rows * x_cols {
            return Err(Magi2Error::Shape(format!(
                "PreAdapter x len {} != {rows}*{x_cols}",
                x.len()
            )));
        }
        let text_rows = modality.iter().filter(|&&m| m == Modality::Text as u8).count();
        if text.len() != text_rows * self.text_in_channels {
            return Err(Magi2Error::Shape(format!(
                "PreAdapter text len {} != text_rows({text_rows})*{}",
                text.len(),
                self.text_in_channels
            )));
        }
        let mut out = vec![0.0_f32; rows * self.width];
        let mut text_cursor = 0usize;
        for (r, &m) in modality.iter().enumerate() {
            let dst = &mut out[r * self.width..(r + 1) * self.width];
            match Modality::from_u8(m)? {
                Modality::Video => {
                    let row = &x[r * x_cols..r * x_cols + self.video_in_channels];
                    let proj = linear_bias_f32(
                        row,
                        &self.video_weight,
                        Some(&self.video_bias),
                        1,
                        self.video_in_channels,
                        self.width,
                    );
                    dst.copy_from_slice(&proj);
                }
                Modality::Audio => {
                    let row = &x[r * x_cols..r * x_cols + self.audio_in_channels];
                    let proj = linear_bias_f32(
                        row,
                        &self.audio_weight,
                        Some(&self.audio_bias),
                        1,
                        self.audio_in_channels,
                        self.width,
                    );
                    dst.copy_from_slice(&proj);
                }
                Modality::Text => {
                    let row = &text[text_cursor * self.text_in_channels
                        ..(text_cursor + 1) * self.text_in_channels];
                    text_cursor += 1;
                    let proj = linear_bias_f32(
                        row,
                        &self.text_weight,
                        Some(&self.text_bias),
                        1,
                        self.text_in_channels,
                        self.width,
                    );
                    dst.copy_from_slice(&proj);
                }
            }
        }
        Ok(out)
    }
}

/// `PostAdapter` weights (`final_linear_video`, `final_linear_audio`, plus optional Preview/Refiner
/// `final_norm_video` / `final_norm_audio`).
#[derive(Debug, Clone)]
pub struct PostAdapterWeights {
    pub width: usize,
    pub video_out_channels: usize,
    pub audio_out_channels: usize,
    pub zero_centered_norm: bool,
    pub final_norm_video: Option<Vec<f32>>,
    pub final_norm_audio: Option<Vec<f32>>,
    pub final_linear_video: Vec<f32>,
    pub final_linear_audio: Vec<f32>,
}

impl PostAdapterWeights {
    pub fn out_dim(&self) -> usize {
        self.video_out_channels.max(self.audio_out_channels)
    }

    pub fn forward(&self, x: &[f32], modality: &[u8]) -> Result<Vec<f32>> {
        let rows = modality.len();
        if x.len() != rows * self.width {
            return Err(Magi2Error::Shape(format!(
                "PostAdapter x len {} != {rows}*{}",
                x.len(),
                self.width
            )));
        }
        let out_dim = self.out_dim();
        let mut out = vec![0.0_f32; rows * out_dim];
        let one_row = [1, 0, 0];
        for (r, &m) in modality.iter().enumerate() {
            let src = &x[r * self.width..(r + 1) * self.width];
            match Modality::from_u8(m)? {
                Modality::Video => {
                    let normed = rms_norm_f32(
                        src,
                        self.final_norm_video.as_deref(),
                        &one_row,
                        self.width,
                        MAGI2_NORM_EPS,
                        self.zero_centered_norm,
                    )?;
                    let y = linear_bias_f32(
                        &normed,
                        &self.final_linear_video,
                        None,
                        1,
                        self.width,
                        self.video_out_channels,
                    );
                    out[r * out_dim..r * out_dim + self.video_out_channels].copy_from_slice(&y);
                }
                Modality::Audio => {
                    let normed = rms_norm_f32(
                        src,
                        self.final_norm_audio.as_deref(),
                        &one_row,
                        self.width,
                        MAGI2_NORM_EPS,
                        self.zero_centered_norm,
                    )?;
                    let y = linear_bias_f32(
                        &normed,
                        &self.final_linear_audio,
                        None,
                        1,
                        self.width,
                        self.audio_out_channels,
                    );
                    out[r * out_dim..r * out_dim + self.audio_out_channels].copy_from_slice(&y);
                }
                Modality::Text => {}
            }
        }
        Ok(out)
    }
}

/// Complete MAGI-2 Diffusion Transformer supporting both `Flagship482B` and `Preview114B`.
#[derive(Debug, Clone)]
pub struct Magi2Transformer {
    pub config: Magi2Config,
    pub hooks: Magi2KernelHooks,
    pub rope: FourierRope,
    pub pre_adapter: PreAdapterWeights,
    pub layers: Vec<MagiTransformerLayer>,
    pub post_adapter: PostAdapterWeights,
}

impl Magi2Transformer {
    /// Deterministic toy-weight constructor for CPU invariant and end-to-end forward testing.
    pub fn from_deterministic_seed(config: Magi2Config, seed: u64) -> Result<Self> {
        config.validate()?;
        let rope = FourierRope::new(config.rope_input_dim(), config.use_multimodal_rope)?;
        let mut rng = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_w = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            u * scale
        };
        let mut make_vec = |len: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|_| next_w(scale)).collect()
        };

        let width = config.residual_width();
        let c = config.hidden_size;
        let d = config.head_dim;
        let hq = config.num_heads_q;
        let hkv = config.num_heads_kv;
        let q_size = hq * d;
        let kv_size = hkv * d;

        let pre_adapter = PreAdapterWeights {
            width,
            video_in_channels: config.video_in_channels,
            audio_in_channels: config.audio_in_channels,
            text_in_channels: config.text_in_channels,
            video_weight: make_vec(width * config.video_in_channels, 0.05),
            video_bias: make_vec(width, 0.01),
            audio_weight: make_vec(width * config.audio_in_channels, 0.05),
            audio_bias: make_vec(width, 0.01),
            text_weight: make_vec(width * config.text_in_channels, 0.05),
            text_bias: make_vec(width, 0.01),
        };

        let norm_init = if config.zero_centered_rms_norm { 0.0_f32 } else { 1.0_f32 };
        let post_adapter = PostAdapterWeights {
            width,
            video_out_channels: config.video_in_channels,
            audio_out_channels: config.audio_in_channels,
            zero_centered_norm: config.zero_centered_rms_norm,
            final_norm_video: config
                .post_adapter_weighted_norm
                .then(|| vec![norm_init; width]),
            final_norm_audio: config
                .post_adapter_weighted_norm
                .then(|| vec![norm_init; width]),
            final_linear_video: make_vec(config.video_in_channels * width, 0.05),
            final_linear_audio: make_vec(config.audio_in_channels * width, 0.05),
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_idx in 0..config.num_layers {
            let num_mod = if config.is_mm_layer(layer_idx) {
                NUM_MODALITY
            } else {
                1
            };
            let attention = MagiAttentionWeights {
                hidden_size: c,
                num_heads_q: hq,
                num_heads_kv: hkv,
                head_dim: d,
                num_modality: num_mod,
                zero_centered_norm: config.zero_centered_rms_norm,
                sink_token_num: config.sink_token_num,
                pre_norm: vec![norm_init; num_mod * c],
                linear_g: config
                    .enable_attn_gating
                    .then(|| make_vec(num_mod * hq * c, 0.05)),
                linear_qkv: make_vec(num_mod * (q_size + 2 * kv_size) * c, 0.05),
                linear_proj: make_vec(num_mod * c * q_size, 0.05),
                sinks: (config.sink_token_num > 0)
                    .then(|| make_vec(config.sink_token_num * hq, 0.1)),
                q_norm: vec![norm_init; num_mod * d],
                k_norm: vec![norm_init; num_mod * d],
            };

            let mlp = if let Some(moe) = config.moe.as_ref().filter(|_| config.is_moe_layer(layer_idx))
            {
                let mid = moe.moe_hidden_size(c);
                let d_head = mid / moe.num_heads;
                let total_e = moe.num_heads * moe.num_experts;
                MagiLayerMlp::MoE(MagiMoEWeights {
                    hidden_size: c,
                    moe_hidden_size: mid,
                    num_heads: moe.num_heads,
                    num_experts: moe.num_experts,
                    top_k: moe.top_k,
                    route_scale: moe.route_scale,
                    route_norm: moe.route_norm,
                    expert_intermediate: moe.expert_intermediate_size,
                    shared_intermediate: moe.shared_expert_intermediate_size,
                    modality_intermediate: moe.modality_specific_expert_intermediate_size,
                    zero_centered_norm: config.zero_centered_rms_norm,
                    swiglu7_layout: config.swiglu7_layout,
                    expert_layout: moe.expert_layout,
                    pre_norm: vec![norm_init; NUM_MODALITY * c],
                    split_linear: moe
                        .has_split_merge_linear
                        .then(|| make_vec(mid * c, 0.05)),
                    merge_linear: moe
                        .has_split_merge_linear
                        .then(|| make_vec(c * mid, 0.05)),
                    router_weight: make_vec(total_e * d_head, 0.1),
                    router_expert_bias: make_vec(total_e, 0.02),
                    w_gate_up: make_vec(total_e * 2 * moe.expert_intermediate_size * d_head, 0.05),
                    w_down: make_vec(total_e * d_head * moe.expert_intermediate_size, 0.05),
                    shared_gate_up_proj: make_vec(2 * moe.shared_expert_intermediate_size * c, 0.05),
                    shared_down_proj: make_vec(c * moe.shared_expert_intermediate_size, 0.05),
                    modality_gate_up_proj: make_vec(
                        NUM_MODALITY * 2 * moe.modality_specific_expert_intermediate_size * c,
                        0.05,
                    ),
                    modality_down_proj: make_vec(
                        NUM_MODALITY * c * moe.modality_specific_expert_intermediate_size,
                        0.05,
                    ),
                })
            } else {
                MagiLayerMlp::Dense(MagiDenseMlpWeights {
                    hidden_size: c,
                    intermediate_size: config.intermediate_size,
                    num_modality: num_mod,
                    zero_centered_norm: config.zero_centered_rms_norm,
                    swiglu7_layout: config.swiglu7_layout,
                    pre_norm: vec![norm_init; num_mod * c],
                    gate_up_proj: make_vec(num_mod * 2 * config.intermediate_size * c, 0.05),
                    down_proj: make_vec(num_mod * c * config.intermediate_size, 0.05),
                })
            };

            let make_hc = |mhc: &MhcConfig, make_vec: &mut dyn FnMut(usize, f32) -> Vec<f32>| {
                if !mhc.enable || mhc.style == MhcStyle::None {
                    return None;
                }
                let n = mhc.num_stream;
                let hc_out = 2 * n + n * n;
                let proj_mod = match mhc.style {
                    MhcStyle::Flagship => num_mod,
                    MhcStyle::PreviewAffine | MhcStyle::None => 1,
                };
                Some(HyperConnectionWeights {
                    num_stream: n,
                    hidden_size: c,
                    num_modality: num_mod,
                    style: mhc.style,
                    sinkhorn_iters: mhc.sinkhorn_iters,
                    sinkhorn_eps: mhc.sinkhorn_eps,
                    proj_weight: make_vec(proj_mod * hc_out * width, 0.05),
                    bias: make_vec(hc_out, 0.01),
                    norm_weight: (mhc.style == MhcStyle::PreviewAffine)
                        .then(|| vec![0.0; num_mod * width]),
                    alphas: match mhc.style {
                        MhcStyle::PreviewAffine => [mhc.alpha_init; 3],
                        MhcStyle::Flagship | MhcStyle::None => [1.0; 3],
                    },
                })
            };

            let mhc_attn = make_hc(&config.mhc, &mut make_vec);
            let mhc_mlp = make_hc(&config.mhc, &mut make_vec);
            layers.push(MagiTransformerLayer {
                layer_idx,
                attention,
                mlp,
                mhc_attn,
                mhc_mlp,
            });
        }

        Ok(Self {
            config,
            hooks: Magi2KernelHooks::default(),
            rope,
            pre_adapter,
            layers,
            post_adapter,
        })
    }

    /// Run one full denoising forward pass `[L, max(video_c, audio_c)]`, verbatim from
    /// `magi2.py::Magi2Transformer::forward`.
    pub fn forward(
        &self,
        x: &[f32],
        text: &[f32],
        coords: &[f32],
        modality: &[u8],
        time_features: &[f32],
        valid: usize,
    ) -> Result<Vec<f32>> {
        let rows = modality.len();
        let width = self.config.residual_width();
        let rope_feats = self.rope.forward(coords)?;
        let mut hidden = self.pre_adapter.forward(x, text, modality)?;
        let time_dim = time_features.len() / rows.max(1);
        if time_dim > 0 {
            inject_time_features_inplace(&mut hidden, rows, width, time_features, time_dim)?;
        }

        let ctx = ForwardContext::new(modality, valid)?;
        hidden = ctx.permute_rows_f32(&hidden, width)?;
        let n = self.config.mhc.num_stream;
        let c = self.config.hidden_size;

        for layer in &self.layers {
            if let (Some(hc_attn), Some(hc_mlp)) = (&layer.mhc_attn, &layer.mhc_mlp) {
                let (h_post, h_res, attn_in) = hc_attn.pre(&hidden, &ctx)?;
                let attn_out = layer.attention.forward(&attn_in, &rope_feats, &ctx, None, None)?;
                hidden = HyperConnectionWeights::post(&hidden, &attn_out, &h_post, &h_res, rows, n, c);

                let (h_post, h_res, mlp_in) = hc_mlp.pre(&hidden, &ctx)?;
                let mlp_out = match &layer.mlp {
                    MagiLayerMlp::Dense(m) => m.forward(&mlp_in, &ctx)?,
                    MagiLayerMlp::MoE(m) => m.forward(&mlp_in, &ctx, self.hooks.moe_head_tile_size)?,
                };
                hidden = HyperConnectionWeights::post(&hidden, &mlp_out, &h_post, &h_res, rows, n, c);
            } else {
                let attn_out = layer.attention.forward(&hidden, &rope_feats, &ctx, None, None)?;
                for i in 0..hidden.len() {
                    hidden[i] += attn_out[i];
                }
                let mlp_out = match &layer.mlp {
                    MagiLayerMlp::Dense(m) => m.forward(&hidden, &ctx)?,
                    MagiLayerMlp::MoE(m) => m.forward(&hidden, &ctx, self.hooks.moe_head_tile_size)?,
                };
                for i in 0..hidden.len() {
                    hidden[i] += mlp_out[i];
                }
            }
        }

        hidden = ctx.inv_permute_rows_f32(&hidden, width)?;
        self.post_adapter.forward(&hidden, modality)
    }
}

/// Dense 1080p MAGI-2 Refiner (`Magi2Refiner`, 30 dense layers, 3D local block-window attention,
/// standard residual without `mHC`).
#[derive(Debug, Clone)]
pub struct Magi2Refiner {
    pub inner: Magi2Transformer,
}

impl Magi2Refiner {
    pub fn from_deterministic_seed(config: Magi2Config, seed: u64) -> Result<Self> {
        if config.moe.is_some() || config.mhc.enable {
            return Err(Magi2Error::Config(
                "Magi2Refiner expects dense layers (moe=None) and standard residuals (mhc.enable=false)"
                    .into(),
            ));
        }
        Ok(Self {
            inner: Magi2Transformer::from_deterministic_seed(config, seed)?,
        })
    }

    /// Run one Refiner forward pass with 3D local block-window attention over `video_grid_coords`.
    pub fn forward(
        &self,
        x: &[f32],
        text: &[f32],
        coords: &[f32],
        modality: &[u8],
        video_grid_coords: &[[usize; 3]],
        valid: usize,
    ) -> Result<Vec<f32>> {
        let _rows = modality.len();
        let width = self.inner.config.residual_width();
        let rope_feats = self.inner.rope.forward(coords)?;
        let mut hidden = self.inner.pre_adapter.forward(x, text, modality)?;
        let ctx = ForwardContext::new(modality, valid)?;
        hidden = ctx.permute_rows_f32(&hidden, width)?;

        for layer in &self.inner.layers {
            let lw = self
                .inner
                .config
                .local_window
                .as_ref()
                .filter(|_| self.inner.config.is_local_attn_layer(layer.layer_idx));
            let attn_out = layer
                .attention
                .forward(&hidden, &rope_feats, &ctx, Some(video_grid_coords), lw)?;
            for i in 0..hidden.len() {
                hidden[i] += attn_out[i];
            }
            let mlp_out = match &layer.mlp {
                MagiLayerMlp::Dense(m) => m.forward(&hidden, &ctx)?,
                MagiLayerMlp::MoE(_) => unreachable!("refiner has dense layers only"),
            };
            for i in 0..hidden.len() {
                hidden[i] += mlp_out[i];
            }
        }
        hidden = ctx.inv_permute_rows_f32(&hidden, width)?;
        self.inner.post_adapter.forward(&hidden, modality)
    }
}

// ============================================================================
// Portable Strassen `Ops<'g>` Graph Builders (CPU + CUDA Ready)
// ============================================================================

/// Record clamped `swiglu7` inside a Strassen [`Ops<'g>`] graph (`x: [rows, 2*dim]`, `one: [1, 1]`
/// scalar `1.0` F32). Executes cleanly on both CPU and CUDA.
pub fn record_swiglu7_ops<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    one: Value<'g>,
    layout: SwiGlu7Layout,
) -> strassen::prelude::Result<Value<'g>> {
    let shape = ops.shape(x)?;
    let dtype = ops.dtype(x)?;
    let (rows, dim) = (shape[0], shape[1] / 2);
    let (gate, up) = match layout {
        SwiGlu7Layout::SplitHalves => (
            ops.slice(x, 1, 0, dim)?,
            ops.slice(x, 1, dim, dim)?,
        ),
        SwiGlu7Layout::Interleaved => {
            let pairs = ops.reshape(x, [rows, dim, 2])?;
            (
                ops.reshape(ops.slice(pairs, 2, 0, 1)?, [rows, dim])?,
                ops.reshape(ops.slice(pairs, 2, 1, 1)?, [rows, dim])?,
            )
        }
    };
    let gate_f32 = ops.cast_if_needed(gate, DType::F32)?;
    let up_f32 = ops.cast_if_needed(up, DType::F32)?;
    let g_clamped = ops.clamp(gate_f32, -1.0e30_f32, SWIGLU7_LIMIT)?;
    let u_clamped = ops.clamp(up_f32, -SWIGLU7_LIMIT, SWIGLU7_LIMIT)?;
    let sig = ops.sigmoid(ops.scale(g_clamped, SWIGLU7_ALPHA)?)?;
    let u_plus_one = ops.add(u_clamped, ops.expand(one, &[rows, dim])?)?;
    let y = ops.mul(ops.mul(g_clamped, sig)?, u_plus_one)?;
    ops.cast_if_needed(y, dtype)
}

/// Apply per-modality RMSNorm in Strassen [`Ops<'g>`] over modality-sorted `[rows, dim]` rows.
pub fn record_modality_rms_norm_ops<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    ctx: &ForwardContext,
    num_modality: usize,
    zero_centered: bool,
) -> strassen::prelude::Result<Value<'g>> {
    let apply_one = |key: &str, val: Value<'g>| {
        if zero_centered {
            ops.rms_norm_zero_centered(key, val, MAGI2_NORM_EPS)
        } else {
            ops.rms_norm_weighted(key, val, MAGI2_NORM_EPS)
        }
    };
    if num_modality == 1 {
        return apply_one(name, x);
    }
    let mut parts = Vec::with_capacity(NUM_MODALITY);
    let mut start = 0usize;
    for (m, &sz) in ctx.sizes.iter().enumerate() {
        if sz > 0 {
            let chunk = ops.slice(x, 0, start, sz)?;
            parts.push(apply_one(&format!("{name}.m{m}"), chunk)?);
            start += sz;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        ops.concat(&parts, 0)
    }
}

/// Apply per-modality bias-free linear in Strassen [`Ops<'g>`] over modality-sorted rows.
pub fn record_modality_linear_ops<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    out_features: usize,
    ctx: &ForwardContext,
    num_modality: usize,
) -> strassen::prelude::Result<Value<'g>> {
    if num_modality == 1 {
        return ops.linear(name, x, out_features);
    }
    let mut parts = Vec::with_capacity(NUM_MODALITY);
    let mut start = 0usize;
    for (m, &sz) in ctx.sizes.iter().enumerate() {
        if sz > 0 {
            let chunk = ops.slice(x, 0, start, sz)?;
            parts.push(ops.linear(&format!("{name}.m{m}"), chunk, out_features)?);
            start += sz;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        ops.concat(&parts, 0)
    }
}

/// Record exact MAGI-2 attention with zero-value learned `sinks` and sigmoid output gate
/// (`linear_g`) inside a Strassen [`Ops<'g>`] graph.
///
/// Virtual-key sink math: appending `sink_token_num` zero rows to `K` and `V` and supplying
/// `[1, H_q, valid + sink_token_num]` `Bias::Key` (zero on real keys `0..valid`, `sinks` on
/// virtual keys) is mathematically bit-equivalent to `sigmoid(lse - sink) * Attn(Q, K, V)` on
/// both CPU and CUDA until Phase 1's fused `attention_with_sinks` epilogue lands.
#[allow(clippy::too_many_arguments)]
pub fn record_attention_ops<'g>(
    ops: &Ops<'g>,
    cfg: &Magi2Config,
    layer_idx: usize,
    x: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    ctx: &ForwardContext,
    perm_idx: Option<Value<'g>>,
    inv_perm_idx: Option<Value<'g>>,
) -> strassen::prelude::Result<Value<'g>> {
    let num_mod = if cfg.is_mm_layer(layer_idx) {
        NUM_MODALITY
    } else {
        1
    };
    let rows = ctx.total_rows();
    let (c, hq, hkv, d) = (cfg.hidden_size, cfg.num_heads_q, cfg.num_heads_kv, cfg.head_dim);
    let q_size = hq * d;
    let kv_size = hkv * d;

    let x_n = record_modality_rms_norm_ops(
        ops,
        "pre_norm",
        x,
        ctx,
        num_mod,
        cfg.zero_centered_rms_norm,
    )?;
    let gate_logits = if cfg.enable_attn_gating {
        Some(record_modality_linear_ops(
            ops, "linear_g", x_n, hq, ctx, num_mod,
        )?)
    } else {
        None
    };
    let qkv = record_modality_linear_ops(
        ops,
        "linear_qkv",
        x_n,
        q_size + 2 * kv_size,
        ctx,
        num_mod,
    )?;
    let q = ops.reshape(ops.slice(qkv, 1, 0, q_size)?, [rows, hq, d])?;
    let k = ops.reshape(ops.slice(qkv, 1, q_size, kv_size)?, [rows, hkv, d])?;
    let v = ops.reshape(ops.slice(qkv, 1, q_size + kv_size, kv_size)?, [rows, hkv, d])?;

    let q_n = record_modality_rms_norm_ops(ops, "q_norm", q, ctx, num_mod, cfg.zero_centered_rms_norm)?;
    let k_n = record_modality_rms_norm_ops(ops, "k_norm", k, ctx, num_mod, cfg.zero_centered_rms_norm)?;

    let q_seq = ops.reshape(ctx.inv_permute_ops(ops, q_n, inv_perm_idx)?, [1, rows, hq, d])?;
    let k_seq = ops.reshape(ctx.inv_permute_ops(ops, k_n, inv_perm_idx)?, [1, rows, hkv, d])?;
    let v_seq = ops.reshape(ctx.inv_permute_ops(ops, v, inv_perm_idx)?, [1, rows, hkv, d])?;

    let q_rot = apply_rope_ops(ops, q_seq, cos, sin)?;
    let k_rot = apply_rope_ops(ops, k_seq, cos, sin)?;

    let valid = ctx.valid;
    let q_v = ops.slice(q_rot, 1, 0, valid)?;
    let k_v = ops.slice(k_rot, 1, 0, valid)?;
    let v_v = ops.slice(v_seq, 1, 0, valid)?;

    let attn_valid = if cfg.sink_token_num > 0 {
        let sk = cfg.sink_token_num;
        let k_ext = ops.pad(k_v, &[(0, 0), (0, sk), (0, 0), (0, 0)])?;
        let v_ext = ops.pad(v_v, &[(0, 0), (0, sk), (0, 0), (0, 0)])?;
        let sinks_raw = ops.weight_tensor_cast("sinks", &[sk, hq], DType::F32)?;
        let sinks_1hs = ops.permute(ops.reshape(sinks_raw, [1, sk, hq])?, &[0, 2, 1])?;
        let bias = ops.pad(sinks_1hs, &[(0, 0), (0, 0), (valid, 0)])?;
        let mut params = Attn::new(hq, hkv, d);
        params.bias = Some(Bias::Key(bias));
        ops.attention(q_v, &[(k_ext, v_ext)], &params)?
    } else {
        ops.attention(q_v, &[(k_v, v_v)], &Attn::new(hq, hkv, d))?
    };

    let attn_full = if valid < rows {
        ops.pad(attn_valid, &[(0, 0), (0, rows - valid), (0, 0), (0, 0)])?
    } else {
        attn_valid
    };
    let attn_3d = ops.reshape(attn_full, [rows, hq, d])?;
    let mut attn_mod = ctx.permute_ops(ops, attn_3d, perm_idx)?;

    if let Some(g) = gate_logits {
        let gate = ops.sigmoid(g)?;
        let gate_exp = ops.expand(ops.reshape(gate, [rows, hq, 1])?, &[rows, hq, d])?;
        attn_mod = ops.mul(attn_mod, gate_exp)?;
    }
    let flat = ops.reshape(attn_mod, [rows, q_size])?;
    record_modality_linear_ops(ops, "linear_proj", flat, c, ctx, num_mod)
}

/// Record dense SwiGLU7 MLP (`mm_layers` or `Magi2Refiner` layers) inside a Strassen [`Ops<'g>`] graph.
pub fn record_dense_mlp_ops<'g>(
    ops: &Ops<'g>,
    cfg: &Magi2Config,
    layer_idx: usize,
    x: Value<'g>,
    one: Value<'g>,
    ctx: &ForwardContext,
) -> strassen::prelude::Result<Value<'g>> {
    let num_mod = if cfg.is_mm_layer(layer_idx) {
        NUM_MODALITY
    } else {
        1
    };
    let x_n = record_modality_rms_norm_ops(
        ops,
        "pre_norm",
        x,
        ctx,
        num_mod,
        cfg.zero_centered_rms_norm,
    )?;
    let gu = record_modality_linear_ops(
        ops,
        "gate_up_proj",
        x_n,
        2 * cfg.intermediate_size,
        ctx,
        num_mod,
    )?;
    let act = record_swiglu7_ops(ops, gu, one, cfg.swiglu7_layout)?;
    record_modality_linear_ops(ops, "down_proj", act, cfg.hidden_size, ctx, num_mod)
}

/// Record the complete `Magi2Refiner` forward pass (dense layers with standard residuals,
/// contiguous `[video | audio | text]` sequence layout) inside a single portable Strassen
/// [`Ops<'g>`] graph executing on both CPU and CUDA.
#[allow(clippy::too_many_arguments)]
pub fn record_refiner_ops<'g>(
    ops: &Ops<'g>,
    cfg: &Magi2Config,
    video_x: Value<'g>,
    audio_x: Value<'g>,
    text_x: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
    one: Value<'g>,
    ctx: &ForwardContext,
) -> strassen::prelude::Result<(Value<'g>, Value<'g>)> {
    let c = cfg.hidden_size;
    let pre = ops.sub("pre_adapter");
    let v_emb = pre.linear_bias("video_embedder", video_x, c)?;
    let a_emb = pre.linear_bias("audio_embedder", audio_x, c)?;
    let t_emb = pre.linear_bias("text_embedder", text_x, c)?;
    let mut h = ops.concat(&[v_emb, a_emb, t_emb], 0)?;

    for layer_idx in 0..cfg.num_layers {
        h = ops.block(layer_idx, "block.layers", |b| {
            let attn_out = record_attention_ops(
                &b.sub("attention"),
                cfg,
                layer_idx,
                h,
                cos,
                sin,
                ctx,
                None,
                None,
            )?;
            let h1 = b.add(h, attn_out)?;
            let mlp_out = record_dense_mlp_ops(&b.sub("mlp"), cfg, layer_idx, h1, one, ctx)?;
            b.add(h1, mlp_out)
        })?;
    }

    let post = ops.sub("post_adapter");
    let v_rows = ctx.sizes[0];
    let a_rows = ctx.sizes[1];
    let h_v = ops.slice(h, 0, 0, v_rows)?;
    let h_a = ops.slice(h, 0, v_rows, a_rows)?;
    let h_vn = if cfg.post_adapter_weighted_norm {
        if cfg.zero_centered_rms_norm {
            post.rms_norm_zero_centered("final_norm_video", h_v, MAGI2_NORM_EPS)?
        } else {
            post.rms_norm_weighted("final_norm_video", h_v, MAGI2_NORM_EPS)?
        }
    } else {
        post.rms_norm("final_norm_video", h_v, MAGI2_NORM_EPS)?
    };
    let h_an = if cfg.post_adapter_weighted_norm {
        if cfg.zero_centered_rms_norm {
            post.rms_norm_zero_centered("final_norm_audio", h_a, MAGI2_NORM_EPS)?
        } else {
            post.rms_norm_weighted("final_norm_audio", h_a, MAGI2_NORM_EPS)?
        }
    } else {
        post.rms_norm("final_norm_audio", h_a, MAGI2_NORM_EPS)?
    };
    let out_v = post.linear("final_linear_video", h_vn, cfg.video_in_channels)?;
    let out_a = post.linear("final_linear_audio", h_an, cfg.audio_in_channels)?;
    Ok((out_v, out_a))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::author::CheckpointWeightStore;
    use strassen_model::{HostAuthorSession, LocalRunHarness};

    use super::*;
    use crate::config::{DataProxyConfig, Magi2EvalConfig, Magi2Variant};
    use crate::context::build_step_time_features;
    use crate::rope::{ReferenceCoordSpecs, build_grid_coords_3axis, build_multimodal_coords};

    fn tiny_flagship_config() -> Magi2Config {
        Magi2Config {
            variant: Magi2Variant::Flagship482B,
            num_layers: 3,
            hidden_size: 32,
            head_dim: 16,
            num_heads_q: 2,
            num_heads_kv: 1,
            video_in_channels: 4,
            audio_in_channels: 6,
            text_in_channels: 8,
            intermediate_size: 24,
            mm_layers: vec![0, 2],
            use_multimodal_rope: true,
            sink_token_num: 1,
            enable_attn_gating: true,
            zero_centered_rms_norm: false,
            post_adapter_weighted_norm: false,
            swiglu7_layout: SwiGlu7Layout::SplitHalves,
            mhc: MhcConfig::flagship(),
            moe: Some(MoeConfig {
                num_experts: 6,
                top_k: 2,
                route_scale: 5.16,
                num_heads: 4,
                moe_layers: vec![1],
                expert_intermediate_size: 12,
                shared_expert_intermediate_size: 12,
                modality_specific_expert_intermediate_size: 12,
                split_merge_intermediate_size: Some(48),
                has_split_merge_linear: true,
                route_norm: true,
                expert_layout: MoeExpertLayout::PackedGateUp,
            }),
            local_window: None,
            eval: Magi2EvalConfig {
                data_proxy: DataProxyConfig {
                    time_channel_dim: 8,
                    ..DataProxyConfig::flagship_482b()
                },
                ..Magi2EvalConfig::flagship_482b()
            },
        }
    }

    fn tiny_preview_config() -> Magi2Config {
        Magi2Config {
            variant: Magi2Variant::Preview114B,
            num_layers: 3,
            hidden_size: 32,
            head_dim: 16,
            num_heads_q: 2,
            num_heads_kv: 2,
            video_in_channels: 4,
            audio_in_channels: 6,
            text_in_channels: 8,
            intermediate_size: 24,
            mm_layers: vec![0, 2],
            use_multimodal_rope: false,
            sink_token_num: 1,
            enable_attn_gating: true,
            zero_centered_rms_norm: true,
            post_adapter_weighted_norm: true,
            swiglu7_layout: SwiGlu7Layout::Interleaved,
            mhc: MhcConfig::preview(),
            moe: Some(MoeConfig {
                num_experts: 6,
                top_k: 2,
                route_scale: 4.9,
                num_heads: 2,
                moe_layers: vec![1],
                expert_intermediate_size: 12,
                shared_expert_intermediate_size: 12,
                modality_specific_expert_intermediate_size: 12,
                split_merge_intermediate_size: None,
                has_split_merge_linear: true,
                route_norm: true,
                expert_layout: MoeExpertLayout::SeparateGateUp,
            }),
            local_window: None,
            eval: Magi2EvalConfig {
                data_proxy: DataProxyConfig {
                    time_channel_dim: 8,
                    ..DataProxyConfig::preview_114b()
                },
                ..Magi2EvalConfig::preview_114b()
            },
        }
    }

    #[test]
    fn sinkhorn_knopp_20_iters_produces_doubly_stochastic_4x4_matrices() {
        let logits = vec![
            0.3, -1.2, 0.7, 2.1, -0.5, 0.9, -0.2, 0.4, 1.5, -0.8, 0.1, -1.1, 0.2, 0.6, -0.9, 1.3,
        ];
        let m = sinkhorn_knopp_f32(&logits, 1, 4, 20, 1e-12).unwrap();
        for i in 0..4 {
            let row_sum: f32 = (0..4).map(|j| m[i * 4 + j]).sum();
            let col_sum: f32 = (0..4).map(|j| m[j * 4 + i]).sum();
            assert!((row_sum - 1.0).abs() < 1e-5, "row {i} sum={row_sum}");
            assert!((col_sum - 1.0).abs() < 1e-5, "col {i} sum={col_sum}");
            for j in 0..4 {
                assert!(m[i * 4 + j] > 0.0);
            }
        }
    }

    #[test]
    fn toy_flagship_and_preview_end_to_end_forward_deterministic_and_head_tiling_exact() {
        // 1. Flagship-topology (4-stream mHC, GQA 2Q/1KV, 4-axis RoPE, split/merge MoE, SplitHalves)
        let f_cfg = tiny_flagship_config();
        let mut flagship = Magi2Transformer::from_deterministic_seed(f_cfg.clone(), 7).unwrap();
        // Sequence: 4 video + 2 audio + 3 text + 1 pad = 10 rows
        let modality = [0u8, 0, 0, 0, 1, 1, 2, 2, 2, 2];
        let coords = build_multimodal_coords(
            &f_cfg.eval.data_proxy,
            [2, 1, 2],
            12.5,
            4,
            2,
            3,
            &ReferenceCoordSpecs::default(),
            1,
        )
        .unwrap();
        let x: Vec<f32> = (0..10 * 6).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let text: Vec<f32> = (0..4 * 8).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let tf = build_step_time_features(8, &[0.0, 0.875], 2, 2, 0.75, 9, 10).unwrap();

        let out_full = flagship.forward(&x, &text, &coords, &modality, &tf, 9).unwrap();
        assert_eq!(out_full.len(), 10 * 6);
        assert!(out_full.iter().all(|v| v.is_finite()));
        // Text & padding rows (rows 6..10) output strictly zeros from PostAdapter.
        assert!(out_full[6 * 6..].iter().all(|&v| v == 0.0));
        // Head-tiled low-VRAM execution (`head_tile_size = 1`) must be bit-identical!
        flagship.hooks.moe_head_tile_size = Some(1);
        let out_tiled = flagship.forward(&x, &text, &coords, &modality, &tf, 9).unwrap();
        assert_eq!(out_full, out_tiled);

        // 2. Preview-topology (PreviewAffine mHC, MHA 2Q/2KV, 3-axis RoPE, Interleaved SwiGLU7)
        let p_cfg = tiny_preview_config();
        let preview = Magi2Transformer::from_deterministic_seed(p_cfg, 19).unwrap();
        let coords3 = build_grid_coords_3axis([10, 1, 1], [10, 1, 1], None).unwrap();
        let p_out = preview.forward(&x, &text, &coords3, &modality, &tf, 9).unwrap();
        assert_eq!(p_out.len(), 10 * 6);
        assert!(p_out.iter().all(|v| v.is_finite()));
        assert!(p_out[6 * 6..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn strassen_ops_refiner_and_virtual_key_sinks_match_reference() {
        let cfg = Magi2Config {
            variant: Magi2Variant::Refiner7B,
            num_layers: 1,
            hidden_size: 16,
            head_dim: 8,
            num_heads_q: 2,
            num_heads_kv: 1,
            video_in_channels: 4,
            audio_in_channels: 6,
            text_in_channels: 8,
            intermediate_size: 12,
            mm_layers: vec![0],
            use_multimodal_rope: false,
            sink_token_num: 1, // exercise exact virtual-key attention sinks in Ops<'g>!
            enable_attn_gating: true,
            zero_centered_rms_norm: true,
            post_adapter_weighted_norm: true,
            swiglu7_layout: SwiGlu7Layout::Interleaved,
            mhc: MhcConfig::disabled(),
            moe: None,
            local_window: None,
            eval: Magi2EvalConfig::refiner_7b(),
        };
        let model = Magi2Transformer::from_deterministic_seed(cfg.clone(), 101).unwrap();

        // Mount exact same weights into Strassen CheckpointWeightStore!
        let store = Arc::new(CheckpointWeightStore::new());
        let slot = "model";
        let (c, hq, hkv, d, q_sz, kv_sz) = (16, 2, 1, 8, 16, 8);
        store
            .insert_f32(slot, "pre_adapter.video_embedder.weight", [c, 4], &model.pre_adapter.video_weight)
            .unwrap();
        store
            .insert_f32(slot, "pre_adapter.video_embedder.bias", [c], &model.pre_adapter.video_bias)
            .unwrap();
        store
            .insert_f32(slot, "pre_adapter.audio_embedder.weight", [c, 6], &model.pre_adapter.audio_weight)
            .unwrap();
        store
            .insert_f32(slot, "pre_adapter.audio_embedder.bias", [c], &model.pre_adapter.audio_bias)
            .unwrap();
        store
            .insert_f32(slot, "pre_adapter.text_embedder.weight", [c, 8], &model.pre_adapter.text_weight)
            .unwrap();
        store
            .insert_f32(slot, "pre_adapter.text_embedder.bias", [c], &model.pre_adapter.text_bias)
            .unwrap();

        let l0 = &model.layers[0];
        let a = &l0.attention;
        let MagiLayerMlp::Dense(m) = &l0.mlp else { unreachable!() };
        let qkv_out = q_sz + 2 * kv_sz;
        for mo in 0..NUM_MODALITY {
            let pfx = "block.layers.0";
            store
                .insert_f32(slot, format!("{pfx}.attention.pre_norm.m{mo}.weight"), [c], &a.pre_norm[mo * c..(mo + 1) * c])
                .unwrap();
            let wg = a.linear_g.as_ref().unwrap();
            store
                .insert_f32(slot, format!("{pfx}.attention.linear_g.m{mo}.weight"), [hq, c], &wg[mo * hq * c..(mo + 1) * hq * c])
                .unwrap();
            store
                .insert_f32(slot, format!("{pfx}.attention.linear_qkv.m{mo}.weight"), [qkv_out, c], &a.linear_qkv[mo * qkv_out * c..(mo + 1) * qkv_out * c])
                .unwrap();
            store
                .insert_f32(slot, format!("{pfx}.attention.linear_proj.m{mo}.weight"), [c, q_sz], &a.linear_proj[mo * c * q_sz..(mo + 1) * c * q_sz])
                .unwrap();
            store
                .insert_f32(slot, format!("{pfx}.attention.q_norm.m{mo}.weight"), [d], &a.q_norm[mo * d..(mo + 1) * d])
                .unwrap();
            store
                .insert_f32(slot, format!("{pfx}.attention.k_norm.m{mo}.weight"), [d], &a.k_norm[mo * d..(mo + 1) * d])
                .unwrap();
            store
                .insert_f32(slot, format!("{pfx}.mlp.pre_norm.m{mo}.weight"), [c], &m.pre_norm[mo * c..(mo + 1) * c])
                .unwrap();
            store
                .insert_f32(slot, format!("{pfx}.mlp.gate_up_proj.m{mo}.weight"), [2 * 12, c], &m.gate_up_proj[mo * 24 * c..(mo + 1) * 24 * c])
                .unwrap();
            store
                .insert_f32(slot, format!("{pfx}.mlp.down_proj.m{mo}.weight"), [c, 12], &m.down_proj[mo * c * 12..(mo + 1) * c * 12])
                .unwrap();
        }
        store
            .insert_f32(slot, "block.layers.0.attention.sinks", [1, hq], a.sinks.as_ref().unwrap())
            .unwrap();
        store
            .insert_f32(slot, "post_adapter.final_norm_video.weight", [c], model.post_adapter.final_norm_video.as_ref().unwrap())
            .unwrap();
        store
            .insert_f32(slot, "post_adapter.final_norm_audio.weight", [c], model.post_adapter.final_norm_audio.as_ref().unwrap())
            .unwrap();
        store
            .insert_f32(slot, "post_adapter.final_linear_video.weight", [4, c], &model.post_adapter.final_linear_video)
            .unwrap();
        store
            .insert_f32(slot, "post_adapter.final_linear_audio.weight", [6, c], &model.post_adapter.final_linear_audio)
            .unwrap();

        // Inputs: 2 video + 2 audio + 2 text = 6 rows (identity ForwardContext)
        let modality = [0u8, 0, 1, 1, 2, 2];
        let ctx = ForwardContext::new(&modality, 6).unwrap();
        let coords = build_grid_coords_3axis([6, 1, 1], [6, 1, 1], None).unwrap();
        let v_in: Vec<f32> = (0..2 * 4).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let a_in: Vec<f32> = (0..2 * 6).map(|i| (i as f32 - 3.0) * 0.1).collect();
        let t_in: Vec<f32> = (0..2 * 8).map(|i| (i as f32 - 5.0) * 0.05).collect();

        let mut x_ref = vec![0.0_f32; 6 * 6];
        for r in 0..2 {
            x_ref[r * 6..r * 6 + 4].copy_from_slice(&v_in[r * 4..(r + 1) * 4]);
        }
        for r in 0..2 {
            x_ref[(2 + r) * 6..(2 + r) * 6 + 6].copy_from_slice(&a_in[r * 6..(r + 1) * 6]);
        }
        let ref_out = model.forward(&x_ref, &t_in, &coords, &modality, &[], 6).unwrap();

        let (cos_ht, sin_ht) = model.rope.host_cos_sin_tensors(&coords).unwrap();
        let mut harness = LocalRunHarness::new();
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), store).unwrap();
        let (ops_v, ops_a) = {
            let mut env = harness.env();
            host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let vt = req.import(HostTensor::from_f32(&v_in, [2, 4])?).await?;
                    let at = req.import(HostTensor::from_f32(&a_in, [2, 6])?).await?;
                    let tt = req.import(HostTensor::from_f32(&t_in, [2, 8])?).await?;
                    let cost = req.import(cos_ht).await?;
                    let sint = req.import(sin_ht).await?;
                    let one = req.import(HostTensor::from_f32(&[1.0_f32], [1, 1])?).await?;
                    let inputs = vec![vt, at, tt, cost, sint, one];
                    let outs = req
                        .compute_many(&inputs, |ops, xs| {
                            let (ov, oa) = record_refiner_ops(
                                ops, &cfg, xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], &ctx,
                            )?;
                            Ok(vec![ov, oa])
                        })
                        .await?;
                    Ok((
                        req.readback(&outs[0]).await?.to_f32()?,
                        req.readback(&outs[1]).await?.to_f32()?,
                    ))
                })
            })
            .unwrap()
        };

        assert_eq!(ops_v.len(), 2 * 4);
        assert_eq!(ops_a.len(), 2 * 6);
        for r in 0..2 {
            for j in 0..4 {
                let diff = (ops_v[r * 4 + j] - ref_out[r * 6 + j]).abs();
                assert!(diff < 1e-4, "video[{r},{j}] diff={diff}");
            }
            for j in 0..6 {
                let diff = (ops_a[r * 6 + j] - ref_out[(2 + r) * 6 + j]).abs();
                assert!(diff < 1e-4, "audio[{r},{j}] diff={diff}");
            }
        }
    }
}
