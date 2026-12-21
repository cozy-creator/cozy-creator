//! Default **`PixelUMM`** 36-layer Qwen3-8B 1-step DMD2 pixel decoder (`DecoderKind::PixelUmm`)
//! authored cleanly on `strassen::author::Net` + `strassen::exec::CudaExecBackend` +
//! `OomStepDownRunner` (`#![forbid(unsafe_code)]`).
//!
//! # Upstream Provenance & Licensing
//! Upstream `nv-tlabs/PixelUMM` decoder **code** is Apache 2.0, while fine-tuned PixelUMM
//! weights (`tencent/Hy-Nomas/VAE/PixelUMM_FT*`, `tencent/Hy-Nomas-Diffusers/decoder`) carry
//! NVIDIA One-Way Noncommercial terms. Matching upstream `tencent/Hy-Nomas`, Hy-Nomas defaults
//! to `PixelUMM` (`DecoderKind::PixelUmm`) and keeps Apache/MIT [`crate::dcae_v::DcaeVDecoder`]
//! available as an explicit option (`DecoderKind::DcAeV`).
//!
//! ## Exact Architecture (`476` tensors canonical, ZERO `Permute` / ZERO `row_bias`)
//! - Tubelet patchify/unpatchify on host: `TUBELET = (4, 16, 16)`, `TUBE_DIM = 3072`.
//! - `cond_proj` 2×2 spatial expansion via 2 `slice` + 1 `concat` (zero `Permute`).
//! - 36 Qwen3-8B transformer layers (`hidden=4096, intermediate=12288 SwiGLU, 32Q/8KV GQA,
//!   head_dim=128, RMSNorm eps=1e-6`):
//!   - **Split FP32 QK-Norm:** `q_norm_t (64)` on `[:64]` + `q_norm_hw (64)` on `[64:]` (and
//!     `k_norm_t`/`k_norm_hw`), weights promoted to `WeightEncoding::F32` so `rms_norm_f32` runs
//!     strictly in FP32 on both CPU and CUDA.
//!   - **SenseNova split-half 3D MRoPE:** sections `(64, 32, 32)` (`[T | H | W]`),
//!     `rope_theta_t = 1_000_000.0`, `rope_theta_hw = 10_000.0`, computed strictly in FP32 and cast
//!     back once.
//!   - **`3×3` sliding-tile spatial local attention:** pure `reshape` + `slice` + `attention(Dense)`
//!     + `concat` over `[B, nt, nh, nw, H*D]` (zero `row_bias`, zero `moe_gather_rows`).
//! - DMD2 1-step (or multi-step) decode with `10`-latent / `5`-overlap cosine temporal windowing.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::DType;
use strassen::author::{
    AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver, WeightSlot,
    compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, ExecError, HardwareBudget,
    OpGraph, OpKind, PlanLadder, TensorDesc, WeightByteSource, WeightEncoding,
};
use strassen::models::ExpectedTensor;
use strassen::{Error, Result};
use tensorfs::format::Body;
use tensorfs::store::Checkpoint;

use crate::dit::{
    cozy_dtype_to_strassen, encoding_for_dtype, execute_plan_with_stepdown, repeat_axis,
    synthetic_vals,
};

/// Canonical PixelUMM tubelet `(pT, pH, pW) = (4, 16, 16)`.
pub const PIXELUMM_TUBELET: (usize, usize, usize) = (4, 16, 16);
/// Canonical PixelUMM tubelet flattened RGB dimension (`4 * 16 * 16 * 3 = 3072`).
pub const PIXELUMM_TUBE_DIM: usize = 4 * 16 * 16 * 3;
/// Canonical DMD2 denoising schedule (`num_steps = 1` uses pure `N(0, I)` at `t = 0.999` -> direct `x_0`).
pub const PIXELUMM_DENOISING_STEPS: [f32; 4] = [0.999, 0.866, 0.634, 0.342];

/// Configuration for the default [`PixelUmmDecoder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PixelUmmConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub latent_channels: usize,
    pub tubelet: (usize, usize, usize),
    pub rms_norm_eps: f32,
    pub rope_theta_t: f64,
    pub rope_theta_hw: f64,
    /// Spatial local attention tile size in pixels (`128` canonical -> `8` tokens when `pH=pW=16`; `0` = full attention).
    pub local_attention_tile_pixels: usize,
    pub denoising_step_list: Vec<f32>,
    pub num_steps: usize,
    pub temporal_window_latents: usize,
    pub temporal_overlap_latents: usize,
    pub seed: u64,
}

impl Default for PixelUmmConfig {
    fn default() -> Self {
        Self::qwen3_8b()
    }
}

impl PixelUmmConfig {
    /// Canonical 36-layer Qwen3-8B PixelUMM decoder (`476` tensors).
    pub fn qwen3_8b() -> Self {
        Self {
            hidden_size: 4096,
            intermediate_size: 12288,
            num_layers: 36,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            latent_channels: 32,
            tubelet: PIXELUMM_TUBELET,
            rms_norm_eps: 1e-6,
            rope_theta_t: 1_000_000.0,
            rope_theta_hw: 10_000.0,
            local_attention_tile_pixels: 128,
            denoising_step_list: PIXELUMM_DENOISING_STEPS.to_vec(),
            num_steps: 1,
            temporal_window_latents: 10,
            temporal_overlap_latents: 5,
            seed: 42,
        }
    }

    /// Tiny synthetic PixelUMM config for fast CPU unit & E2E tests (`tubelet = (2, 2, 2)`).
    pub fn tiny_test() -> Self {
        Self {
            hidden_size: 32,
            intermediate_size: 48,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            latent_channels: 4,
            tubelet: (2, 2, 2),
            rms_norm_eps: 1e-6,
            rope_theta_t: 1_000_000.0,
            rope_theta_hw: 10_000.0,
            local_attention_tile_pixels: 4,
            denoising_step_list: PIXELUMM_DENOISING_STEPS.to_vec(),
            num_steps: 1,
            temporal_window_latents: 4,
            temporal_overlap_latents: 2,
            seed: 42,
        }
    }

    #[inline]
    pub fn tube_dim(&self) -> usize {
        self.tubelet.0 * self.tubelet.1 * self.tubelet.2 * 3
    }

    /// SenseNova 3D MRoPE sections `(head_dim/2, head_dim/4, head_dim/4)` (`(64, 32, 32)` canonical).
    #[inline]
    pub fn rope_sections(&self) -> (usize, usize, usize) {
        (self.head_dim / 2, self.head_dim / 4, self.head_dim / 4)
    }

    /// Spatial tile width in tokens (`local_attention_tile_pixels / tubelet.1`).
    #[inline]
    pub fn local_attention_tile_tokens(&self) -> usize {
        if self.local_attention_tile_pixels == 0 || self.tubelet.1 == 0 {
            0
        } else {
            (self.local_attention_tile_pixels / self.tubelet.1).max(1)
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "PixelUmmConfig head_dim ({}) must be a positive multiple of 4",
                self.head_dim
            )));
        }
        if self.num_heads == 0
            || self.num_kv_heads == 0
            || !self.num_heads.is_multiple_of(self.num_kv_heads)
        {
            return Err(Error::Config(format!(
                "PixelUmmConfig num_heads ({}) must be divisible by num_kv_heads ({})",
                self.num_heads, self.num_kv_heads
            )));
        }
        if self.temporal_window_latents == 0
            || self.temporal_overlap_latents >= self.temporal_window_latents
        {
            return Err(Error::Config(format!(
                "PixelUmmConfig overlap ({}) must be < window ({})",
                self.temporal_overlap_latents, self.temporal_window_latents
            )));
        }
        Ok(())
    }
}

/// Precomputed `3×3` sliding-tile spatial local attention layout for grid `(nt, nh, nw)`.
#[derive(Debug, Clone)]
pub struct PixelUmmTileLayout {
    pub grid: (usize, usize, usize),
    pub tile_tokens: usize,
    pub tiles_h: usize,
    pub tiles_w: usize,
    /// `true` when `tiles_h > 3 || tiles_w > 3` (activates `3×3` sliding-tile local attention).
    pub use_local: bool,
    /// Per tile `(th * tiles_w + tw)`: flat token indices in `(t, h, w)` order belonging to this tile.
    pub tile_token_indices: Vec<Vec<usize>>,
    /// Per tile `(th * tiles_w + tw)`: flat token indices of the clamped `3×3` spatial neighborhood across all `T`.
    pub neighborhood_token_indices: Vec<Vec<usize>>,
}

impl PixelUmmTileLayout {
    pub fn build(grid: (usize, usize, usize), tile_tokens: usize) -> Self {
        let (nt, nh, nw) = grid;
        if tile_tokens == 0 {
            return Self {
                grid,
                tile_tokens: 0,
                tiles_h: 1,
                tiles_w: 1,
                use_local: false,
                tile_token_indices: Vec::new(),
                neighborhood_token_indices: Vec::new(),
            };
        }
        let tiles_h = nh.div_ceil(tile_tokens);
        let tiles_w = nw.div_ceil(tile_tokens);
        if tiles_h <= 3 && tiles_w <= 3 {
            return Self {
                grid,
                tile_tokens,
                tiles_h,
                tiles_w,
                use_local: false,
                tile_token_indices: Vec::new(),
                neighborhood_token_indices: Vec::new(),
            };
        }

        let num_tiles = tiles_h * tiles_w;
        let mut tile_token_indices = vec![Vec::new(); num_tiles];
        for t in 0..nt {
            for h in 0..nh {
                let th = h / tile_tokens;
                for w in 0..nw {
                    let tw = w / tile_tokens;
                    let flat = (t * nh + h) * nw + w;
                    tile_token_indices[th * tiles_w + tw].push(flat);
                }
            }
        }

        let mut neighborhood_token_indices = Vec::with_capacity(num_tiles);
        for th in 0..tiles_h {
            let ch = th.clamp(1, tiles_h.saturating_sub(2).max(1));
            let h_lo = ch.saturating_sub(1);
            let h_hi = (ch + 1).min(tiles_h - 1);
            for tw in 0..tiles_w {
                let cw = tw.clamp(1, tiles_w.saturating_sub(2).max(1));
                let w_lo = cw.saturating_sub(1);
                let w_hi = (cw + 1).min(tiles_w - 1);
                let mut neigh = Vec::new();
                for nth in h_lo..=h_hi {
                    for ntw in w_lo..=w_hi {
                        neigh.extend_from_slice(&tile_token_indices[nth * tiles_w + ntw]);
                    }
                }
                neighborhood_token_indices.push(neigh);
            }
        }

        Self {
            grid,
            tile_tokens,
            tiles_h,
            tiles_w,
            use_local: true,
            tile_token_indices,
            neighborhood_token_indices,
        }
    }
}

/// Patchify RGB video `[B, 3, T, H, W]` FP32 into `[B, (T/pT)*(H/pH)*(W/pW), pT*pH*pW*3]`
/// (token order `T, H, W`; tubelet values `(pt, ph, pw, 3)`).
pub fn pixelumm_patchify_f32(
    video: &[f32],
    shape: [usize; 5],
    tubelet: (usize, usize, usize),
) -> Result<Vec<f32>> {
    let [b, c, t, h, w] = shape;
    let (pt, ph, pw) = tubelet;
    if c != 3 || !t.is_multiple_of(pt) || !h.is_multiple_of(ph) || !w.is_multiple_of(pw) {
        return Err(Error::Config(format!(
            "pixelumm_patchify_f32 expects [B, 3, T, H, W] divisible by {tubelet:?}, got {shape:?}"
        )));
    }
    if video.len() != b * c * t * h * w {
        return Err(Error::Config(format!(
            "pixelumm_patchify_f32 len {} != expected {}",
            video.len(),
            b * c * t * h * w
        )));
    }
    let (nt, nh, nw) = (t / pt, h / ph, w / pw);
    let tube_dim = pt * ph * pw * 3;
    let mut out = vec![0.0_f32; b * nt * nh * nw * tube_dim];
    for bi in 0..b {
        for ti in 0..nt {
            for hi in 0..nh {
                for wi in 0..nw {
                    let tok_base = (((bi * nt + ti) * nh + hi) * nw + wi) * tube_dim;
                    let mut k = 0usize;
                    for dt in 0..pt {
                        let gt = ti * pt + dt;
                        for dh in 0..ph {
                            let gh = hi * ph + dh;
                            for dw in 0..pw {
                                let gw = wi * pw + dw;
                                for ci in 0..3 {
                                    let src = ((((bi * 3 + ci) * t + gt) * h + gh) * w) + gw;
                                    out[tok_base + k] = video[src];
                                    k += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Unpatchify `[B, nt*nh*nw, pT*pH*pW*3]` FP32 back into RGB video `[B, 3, nt*pT, nh*pH, nw*pW]`
/// (exact inverse of [`pixelumm_patchify_f32`]).
pub fn pixelumm_unpatchify_f32(
    tokens: &[f32],
    batch: usize,
    grid: (usize, usize, usize),
    tubelet: (usize, usize, usize),
) -> Result<Vec<f32>> {
    let (nt, nh, nw) = grid;
    let (pt, ph, pw) = tubelet;
    let tube_dim = pt * ph * pw * 3;
    let expected = batch * nt * nh * nw * tube_dim;
    if tokens.len() != expected {
        return Err(Error::Config(format!(
            "pixelumm_unpatchify_f32 len {} != expected {expected}",
            tokens.len()
        )));
    }
    let (t, h, w) = (nt * pt, nh * ph, nw * pw);
    let mut out = vec![0.0_f32; batch * 3 * t * h * w];
    for bi in 0..batch {
        for ti in 0..nt {
            for hi in 0..nh {
                for wi in 0..nw {
                    let tok_base = (((bi * nt + ti) * nh + hi) * nw + wi) * tube_dim;
                    let mut k = 0usize;
                    for dt in 0..pt {
                        let gt = ti * pt + dt;
                        for dh in 0..ph {
                            let gh = hi * ph + dh;
                            for dw in 0..pw {
                                let gw = wi * pw + dw;
                                for ci in 0..3 {
                                    let dst = ((((bi * 3 + ci) * t + gt) * h + gh) * w) + gw;
                                    out[dst] = tokens[tok_base + k];
                                    k += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Compute SenseNova 3D MRoPE `(cos, sin)` tables (`[N, head_dim]` FP32, laid out `[T | H | W]`,
/// with `angles = cat([half_angles, half_angles])` per section matching `pixelumm_decoder/model.py`).
pub fn compute_sensenova_mrope_tables(
    grid: (usize, usize, usize),
    sections: (usize, usize, usize),
    rope_theta_t: f64,
    rope_theta_hw: f64,
) -> (Vec<f32>, Vec<f32>) {
    let (nt, nh, nw) = grid;
    let (dt, dh, dw) = sections;
    let head_dim = dt + dh + dw;
    let n = nt * nh * nw;

    let make_inv_freq = |dim: usize, theta: f64| -> Vec<f64> {
        (0..dim / 2)
            .map(|i| theta.powf(-((2 * i) as f64) / (dim as f64)))
            .collect()
    };
    let inv_t = make_inv_freq(dt, rope_theta_t);
    let inv_h = make_inv_freq(dh, rope_theta_hw);
    let inv_w = make_inv_freq(dw, rope_theta_hw);

    let mut cos = vec![0.0_f32; n * head_dim];
    let mut sin = vec![0.0_f32; n * head_dim];

    let mut idx = 0usize;
    for t in 0..nt {
        let tf = t as f64;
        for h in 0..nh {
            let hf = h as f64;
            for w in 0..nw {
                let wf = w as f64;
                let base = idx * head_dim;
                let mut off = 0usize;
                for (pos, inv, sec_d) in [(tf, &inv_t, dt), (hf, &inv_h, dh), (wf, &inv_w, dw)] {
                    let half = sec_d / 2;
                    for (k, &f) in inv.iter().enumerate() {
                        let a = pos * f;
                        let c = a.cos() as f32;
                        let s = a.sin() as f32;
                        cos[base + off + k] = c;
                        cos[base + off + half + k] = c;
                        sin[base + off + k] = s;
                        sin[base + off + half + k] = s;
                    }
                    off += sec_d;
                }
                idx += 1;
            }
        }
    }
    (cos, sin)
}

/// Extract per-section half `(cos, sin)` tables `[N, dt/2]`, `[N, dh/2]`, `[N, dw/2]` from the full
/// `[N, head_dim]` SenseNova table.
fn pack_sensenova_half_tables(
    n: usize,
    cos_full: &[f32],
    sin_full: &[f32],
    sections: (usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let (dt, dh, dw) = sections;
    let hd = dt + dh + dw;
    let half_total = hd / 2;
    let mut cos_h = Vec::with_capacity(n * half_total);
    let mut sin_h = Vec::with_capacity(n * half_total);
    for s in 0..n {
        let base = s * hd;
        for &(off, sec_d) in &[(0, dt), (dt, dh), (dt + dh, dw)] {
            let half = sec_d / 2;
            cos_h.extend_from_slice(&cos_full[base + off..base + off + half]);
            sin_h.extend_from_slice(&sin_full[base + off..base + off + half]);
        }
    }
    (cos_h, sin_h)
}

/// Apply PixelUMM's split FP32 QK-norm (`norm_t` on `[:half]` + `norm_hw` on `[half:]`)
/// followed by SenseNova split-half 3D MRoPE `(dt, dh, dw)` strictly in FP32 (CPU reference).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn apply_split_fp32_qk_norm_and_mrope_cpu_ref(
    x: &mut [f32],
    batch: usize,
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    norm_t_w: &[f32],
    norm_hw_w: &[f32],
    eps: f32,
    cos: &[f32],
    sin: &[f32],
    sections: (usize, usize, usize),
) {
    let half_d = head_dim / 2;
    let (dt, dh, dw) = sections;
    let eps64 = f64::from(eps);

    for b in 0..batch {
        for s in 0..seq_len {
            let cs_base = s * head_dim;
            for h in 0..heads {
                let base = ((b * seq_len + s) * heads + h) * head_dim;
                let slice = &mut x[base..base + head_dim];

                let mut ss_t = 0.0_f64;
                for &val in &slice[..half_d] {
                    let v = f64::from(val);
                    ss_t += v * v;
                }
                let inv_t = (1.0_f64 / ((ss_t / (half_d as f64)) + eps64).sqrt()) as f32;
                for i in 0..half_d {
                    slice[i] = slice[i] * inv_t * norm_t_w[i];
                }

                let mut ss_hw = 0.0_f64;
                for i in 0..half_d {
                    let v = f64::from(slice[half_d + i]);
                    ss_hw += v * v;
                }
                let inv_hw = (1.0_f64 / ((ss_hw / (half_d as f64)) + eps64).sqrt()) as f32;
                for i in 0..half_d {
                    slice[half_d + i] = slice[half_d + i] * inv_hw * norm_hw_w[i];
                }

                let mut off = 0usize;
                for sec_d in [dt, dh, dw] {
                    let half = sec_d / 2;
                    for i in 0..half {
                        let x0 = slice[off + i];
                        let x1 = slice[off + half + i];
                        let c0 = cos[cs_base + off + i];
                        let s0 = sin[cs_base + off + i];
                        let c1 = cos[cs_base + off + half + i];
                        let s1 = sin[cs_base + off + half + i];
                        slice[off + i] = x0 * c0 - x1 * s0;
                        slice[off + half + i] = x1 * c1 + x0 * s1;
                    }
                    off += sec_d;
                }
            }
        }
    }
}

/// Cosine blend weight for temporal overlap frame `i in 1..=overlap`:
/// `w(i) = 0.5 - 0.5 * cos(pi * i / (overlap + 1))`.
#[inline]
pub fn pixelumm_cosine_blend_weight(step_1based: usize, overlap: usize) -> f32 {
    let theta = std::f64::consts::PI * (step_1based as f64) / ((overlap + 1) as f64);
    (0.5 - 0.5 * theta.cos()) as f32
}

// ============================================================================
// Pure `strassen::author::Net` Forward Mathematics (ZERO `Permute`, ZERO `row_bias`)
// ============================================================================

/// Apply split FP32 RMSNorm (`norm_t` on `[:half_d]`, `norm_hw` on `[half_d:]`) + SenseNova
/// split-half 3D MRoPE `(dt, dh, dw)` in exact FP32 inside `Net`.
#[allow(clippy::too_many_arguments)]
fn apply_split_fp32_qk_norm_mrope_net<'p>(
    attn: &Net<'p>,
    x_4d: Value<'p>,
    norm_t_name: &str,
    norm_hw_name: &str,
    eps: f32,
    cos_half: Value<'p>,
    sin_half: Value<'p>,
    sections: (usize, usize, usize),
) -> AuthorResult<Value<'p>> {
    let desc = attn.desc(x_4d)?;
    let act_dtype = desc.dtype;
    let [b, seq_len, heads, head_dim] = [desc.shape[0], desc.shape[1], desc.shape[2], desc.shape[3]];
    let half_d = head_dim / 2;
    let (dt, dh, dw) = sections;

    let x_f32 = if act_dtype == DType::F32 {
        x_4d
    } else {
        attn.cast(x_4d, DType::F32)?
    };

    // 1. Split FP32 RMSNorm (`rms_norm_f32` with F32 weights).
    let x_t = attn.slice(x_f32, 3, 0, half_d)?;
    let n_t = attn.rms_norm_weighted(norm_t_name, x_t, eps)?;
    let x_hw = attn.slice(x_f32, 3, half_d, half_d)?;
    let n_hw = attn.rms_norm_weighted(norm_hw_name, x_hw, eps)?;
    let normed = attn.concat(&[n_t, n_hw], 3)?;

    // 2. Per-section split-half 3D MRoPE in FP32 with strict equal-shape binary ops.
    let mut parts = Vec::with_capacity(3);
    let mut x_off = 0usize;
    let mut cs_off = 0usize;
    for sec_d in [dt, dh, dw] {
        if sec_d == 0 {
            continue;
        }
        let half = sec_d / 2;
        let x0 = attn.slice(normed, 3, x_off, half)?;
        let x1 = attn.slice(normed, 3, x_off + half, half)?;

        let c_s = attn.reshape(attn.slice(cos_half, 1, cs_off, half)?, [1, seq_len, 1, half])?;
        let s_s = attn.reshape(attn.slice(sin_half, 1, cs_off, half)?, [1, seq_len, 1, half])?;
        let c_b = repeat_axis(attn, repeat_axis(attn, c_s, 0, b)?, 2, heads)?;
        let s_b = repeat_axis(attn, repeat_axis(attn, s_s, 0, b)?, 2, heads)?;

        let y0 = attn.subtract(attn.mul(x0, c_b)?, attn.mul(x1, s_b)?)?;
        let y1 = attn.add(attn.mul(x1, c_b)?, attn.mul(x0, s_b)?)?;
        parts.push(attn.concat(&[y0, y1], 3)?);
        x_off += sec_d;
        cs_off += half;
    }
    let rot_f32 = if parts.len() == 1 {
        parts[0]
    } else {
        attn.concat(&parts, 3)?
    };
    if act_dtype == DType::F32 {
        Ok(rot_f32)
    } else {
        attn.cast(rot_f32, act_dtype)
    }
}

/// Expand GQA `[B, S, num_kv_heads, head_dim]` -> `[B, S, num_heads, head_dim]` via `concat`
/// so `cuda_bind.rs` sees `kv_heads == heads`.
fn expand_gqa_kv<'p>(
    net: &Net<'p>,
    kv: Value<'p>,
    num_heads: usize,
    num_kv_heads: usize,
) -> AuthorResult<Value<'p>> {
    if num_heads == num_kv_heads {
        return Ok(kv);
    }
    let sh = net.shape(kv)?;
    let (b, s, hd) = (sh[0], sh[1], sh[3]);
    let groups = num_heads / num_kv_heads;
    let r5 = net.reshape(kv, [b, s, num_kv_heads, 1, hd])?;
    let rep = repeat_axis(net, r5, 3, groups)?;
    net.reshape(rep, [b, s, num_heads, hd])
}

/// Complete single-recording `PixelUMM` forward on `strassen::author::Net`.
#[allow(clippy::too_many_arguments)]
pub fn pixelumm_forward<'p>(
    net: &Net<'p>,
    cfg: &PixelUmmConfig,
    grid: (usize, usize, usize),
    patches: Value<'p>,
    lat_last: Value<'p>,
    cos_half: Value<'p>,
    sin_half: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let (nt, nh, nw) = grid;
    let (lh, lw) = (nh / 2, nw / 2);
    let seq_len = nt * nh * nw;
    let b = net.shape(patches)?[0];
    let d = cfg.hidden_size;
    let ff = cfg.intermediate_size;
    let q_dim = cfg.num_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let tube_dim = cfg.tube_dim();
    let sections = cfg.rope_sections();
    let tile_tokens = cfg.local_attention_tile_tokens();
    let tile_layout = PixelUmmTileLayout::build(grid, tile_tokens);

    let dec = net.sub("decoder");

    // 1. Prologue: embed(patches) + 2x2 spatially expanded cond_proj(lat_last) (ZERO Permute!).
    let emb = dec.linear_bias("embed", patches, d)?;
    let cond_raw = dec.linear_bias("cond_proj", lat_last, 4 * d)?;
    let cond5 = dec.reshape(cond_raw, [b * nt, lh, lw, 2, 2 * d])?;
    let row0 = dec.reshape(dec.slice(cond5, 3, 0, 1)?, [b * nt, lh, 1, lw * 2, d])?;
    let row1 = dec.reshape(dec.slice(cond5, 3, 1, 1)?, [b * nt, lh, 1, lw * 2, d])?;
    let cond = dec.reshape(dec.concat(&[row0, row1], 2)?, [b, seq_len, d])?;
    let mut x = dec.add(emb, cond)?;

    // 2. 36 Qwen3-8B layers.
    for layer_idx in 0..cfg.num_layers {
        x = dec.block(layer_idx, "layers", |blk| {
            let h = blk.rms_norm_weighted("input_norm", x, cfg.rms_norm_eps)?;
            let attn = blk.sub("attn");
            let q_raw = attn.reshape(
                attn.linear("q_proj", h, q_dim)?,
                [b, seq_len, cfg.num_heads, cfg.head_dim],
            )?;
            let k_raw = attn.reshape(
                attn.linear("k_proj", h, kv_dim)?,
                [b, seq_len, cfg.num_kv_heads, cfg.head_dim],
            )?;
            let v_raw = attn.reshape(
                attn.linear("v_proj", h, kv_dim)?,
                [b, seq_len, cfg.num_kv_heads, cfg.head_dim],
            )?;

            let q = apply_split_fp32_qk_norm_mrope_net(
                &attn,
                q_raw,
                "q_norm_t",
                "q_norm_hw",
                cfg.rms_norm_eps,
                cos_half,
                sin_half,
                sections,
            )?;
            let k = apply_split_fp32_qk_norm_mrope_net(
                &attn,
                k_raw,
                "k_norm_t",
                "k_norm_hw",
                cfg.rms_norm_eps,
                cos_half,
                sin_half,
                sections,
            )?;
            let k_exp = expand_gqa_kv(&attn, k, cfg.num_heads, cfg.num_kv_heads)?;
            let v_exp = expand_gqa_kv(&attn, v_raw, cfg.num_heads, cfg.num_kv_heads)?;

            let attn_out = if !tile_layout.use_local {
                let ao = attn.attention(
                    q,
                    k_exp,
                    v_exp,
                    AttentionParams {
                        heads: cfg.num_heads,
                        kv_heads: cfg.num_heads,
                        head_dim: cfg.head_dim,
                        mask: AttentionMask::Dense,
                        scale: None,
                    },
                )?;
                attn.reshape(ao, [b, seq_len, q_dim])?
            } else {
                // Exact 3x3 sliding-tile spatial local attention via pure reshape+slice+concat!
                let q5 = attn.reshape(q, [b, nt, nh, nw, q_dim])?;
                let k5 = attn.reshape(k_exp, [b, nt, nh, nw, q_dim])?;
                let v5 = attn.reshape(v_exp, [b, nt, nh, nw, q_dim])?;
                let th_count = tile_layout.tiles_h;
                let tw_count = tile_layout.tiles_w;
                let mut h_strips = Vec::with_capacity(th_count);

                for th in 0..th_count {
                    let h0 = th * tile_tokens;
                    let h_len = tile_tokens.min(nh - h0);
                    let ch = th.clamp(1, th_count.saturating_sub(2).max(1));
                    let nh_lo = ch.saturating_sub(1) * tile_tokens;
                    let nh_hi = (((ch + 1).min(th_count - 1) + 1) * tile_tokens).min(nh);
                    let nh_len = nh_hi - nh_lo;

                    let q_h = attn.slice(q5, 2, h0, h_len)?;
                    let k_h = attn.slice(k5, 2, nh_lo, nh_len)?;
                    let v_h = attn.slice(v5, 2, nh_lo, nh_len)?;

                    let mut w_tiles = Vec::with_capacity(tw_count);
                    for tw in 0..tw_count {
                        let w0 = tw * tile_tokens;
                        let w_len = tile_tokens.min(nw - w0);
                        let cw = tw.clamp(1, tw_count.saturating_sub(2).max(1));
                        let nw_lo = cw.saturating_sub(1) * tile_tokens;
                        let nw_hi = (((cw + 1).min(tw_count - 1) + 1) * tile_tokens).min(nw);
                        let nw_len = nw_hi - nw_lo;

                        let qt = attn.reshape(
                            attn.slice(q_h, 3, w0, w_len)?,
                            [b, nt * h_len * w_len, cfg.num_heads, cfg.head_dim],
                        )?;
                        let kt = attn.reshape(
                            attn.slice(k_h, 3, nw_lo, nw_len)?,
                            [b, nt * nh_len * nw_len, cfg.num_heads, cfg.head_dim],
                        )?;
                        let vt = attn.reshape(
                            attn.slice(v_h, 3, nw_lo, nw_len)?,
                            [b, nt * nh_len * nw_len, cfg.num_heads, cfg.head_dim],
                        )?;
                        let ot = attn.attention(
                            qt,
                            kt,
                            vt,
                            AttentionParams {
                                heads: cfg.num_heads,
                                kv_heads: cfg.num_heads,
                                head_dim: cfg.head_dim,
                                mask: AttentionMask::Dense,
                                scale: None,
                            },
                        )?;
                        w_tiles.push(attn.reshape(ot, [b, nt, h_len, w_len, q_dim])?);
                    }
                    let strip = if w_tiles.len() == 1 {
                        w_tiles[0]
                    } else {
                        attn.concat(&w_tiles, 3)?
                    };
                    h_strips.push(strip);
                }
                let grid_out = if h_strips.len() == 1 {
                    h_strips[0]
                } else {
                    attn.concat(&h_strips, 2)?
                };
                attn.reshape(grid_out, [b, seq_len, q_dim])?
            };

            let proj = attn.linear("o_proj", attn_out, d)?;
            let x = blk.add(x, proj)?;

            let h2 = blk.rms_norm_weighted("post_attn_norm", x, cfg.rms_norm_eps)?;
            let mlp = blk.sub("mlp");
            let gate = mlp.linear("gate_proj", h2, ff)?;
            let up = mlp.linear("up_proj", h2, ff)?;
            let swi = mlp.silu_mul(gate, up)?;
            let mlp_out = mlp.linear("down_proj", swi, d)?;
            blk.add(x, mlp_out)
        })?;
    }

    // 3. Epilogue: final_norm -> head.norm -> head.linear.
    let h = dec.rms_norm_weighted("final_norm", x, cfg.rms_norm_eps)?;
    let head = dec.sub("head");
    let h = head.rms_norm_weighted("norm", h, cfg.rms_norm_eps)?;
    head.linear_bias("linear", h, tube_dim)
}

pub fn record_pixelumm_graph(
    cfg: &PixelUmmConfig,
    batch: usize,
    nt: usize,
    lh: usize,
    lw: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let grid = (nt, lh * 2, lw * 2);
    let seq_len = nt * (lh * 2) * (lw * 2);
    let descs = [
        (
            "patches",
            TensorDesc::contiguous(vec![batch, seq_len, cfg.tube_dim()], dtype),
        ),
        (
            "lat_last",
            TensorDesc::contiguous(vec![batch, nt * lh * lw, cfg.latent_channels], dtype),
        ),
        (
            "cos_half",
            TensorDesc::contiguous(vec![seq_len, cfg.head_dim / 2], DType::F32),
        ),
        (
            "sin_half",
            TensorDesc::contiguous(vec![seq_len, cfg.head_dim / 2], DType::F32),
        ),
    ];
    Net::record(&descs, resolver, |net, ins| {
        pixelumm_forward(net, cfg, grid, ins[0], ins[1], ins[2], ins[3])
    })
}

fn is_pixelumm_f32_qk_norm_key(key: &str) -> bool {
    key.ends_with(".q_norm_t.weight")
        || key.ends_with(".q_norm_hw.weight")
        || key.ends_with(".k_norm_t.weight")
        || key.ends_with(".k_norm_hw.weight")
}

struct ManifestProbeResolver;
impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        if is_pixelumm_f32_qk_norm_key(key) {
            Ok(WeightMeta::new(4, WeightEncoding::F32))
        } else {
            Ok(WeightMeta::new(2, WeightEncoding::Bf16))
        }
    }
    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

/// Derive all 476 canonical `PixelUMM` `ExpectedTensor` entries directly from ONE recording of
/// [`pixelumm_forward`].
pub fn derive_pixelumm_manifest(cfg: &PixelUmmConfig) -> Result<Vec<ExpectedTensor>> {
    cfg.validate()?;
    let graph = record_pixelumm_graph(cfg, 1, 1, 1, 1, DType::Bf16, &ManifestProbeResolver)
        .map_err(|e| Error::Config(e.to_string()))?;
    let (mut shapes, mut keys, mut seen) = (BTreeMap::new(), Vec::new(), BTreeSet::new());
    let mut record = |key: &str, shape: Vec<u64>| {
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
            shapes.insert(key.to_owned(), shape);
        }
    };
    for node in &graph.nodes {
        match &node.op {
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                record(&weight.key, vec![*out_features as u64, *in_features as u64]);
                if let Some(b) = bias {
                    record(&b.key, vec![*out_features as u64]);
                }
            }
            OpKind::RmsNorm {
                weight: Some(w), ..
            } => {
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0);
                record(&w.key, vec![dim as u64]);
            }
            _ => {}
        }
    }
    Ok(keys
        .into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: key.contains(".layers.")
                && (key.ends_with(".q_proj.weight")
                    || key.ends_with(".o_proj.weight")
                    || key.ends_with(".gate_proj.weight")
                    || key.ends_with(".up_proj.weight")
                    || key.ends_with(".down_proj.weight")),
            optional: false,
            key,
        })
        .collect())
}

// ============================================================================
// PixelUMM WeightByteSource & Executable `PixelUmmDecoder`
// ============================================================================

enum PixelUmmBaseStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, (String, DType)>,
    },
    Memory {
        bytes: BTreeMap<String, Vec<u8>>,
        src_dtype: DType,
    },
}

struct PixelUmmWeightSource {
    base: PixelUmmBaseStore,
    target_dtype: DType,
}

impl WeightByteSource for PixelUmmWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let (raw, raw_dt) = match &self.base {
            PixelUmmBaseStore::Checkpoint {
                checkpoint,
                component,
                key_map,
            } => {
                let (phys, dt) = key_map
                    .get(key)
                    .map(|(k, d)| (k.as_str(), *d))
                    .unwrap_or((key, self.target_dtype));
                let data = checkpoint.read(component, phys).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{phys})"),
                    detail: e.to_string(),
                })?;
                (data, dt)
            }
            PixelUmmBaseStore::Memory { bytes, src_dtype } => {
                let data = bytes.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                (data, *src_dtype)
            }
        };
        let desired_dt = if is_pixelumm_f32_qk_norm_key(key) {
            DType::F32
        } else {
            self.target_dtype
        };
        if raw_dt == desired_dt {
            return Ok(raw);
        }
        let vals = decode_f32_slice(&raw, raw_dt).map_err(|e| ExecError::Backend {
            context: format!("decode({key})"),
            detail: e.to_string(),
        })?;
        encode_f32_slice(&vals, desired_dt).map_err(|e| ExecError::Backend {
            context: format!("encode({key})"),
            detail: e.to_string(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PixelUmmPlanKey {
    batch: usize,
    nt: usize,
    lh: usize,
    lw: usize,
    dtype: DType,
}

/// Default 36-layer Qwen3-8B `PixelUMM` 1-step DMD2 decoder (`476` tensors;
/// upstream weights carry NVIDIA One-Way Noncommercial terms) on `CudaExecBackend`.
pub struct PixelUmmDecoder {
    pub config: PixelUmmConfig,
    pub compute_dtype: DType,
    pub hw_budget: HardwareBudget,
    resolver: MemoryWeightResolver,
    backend: CudaExecBackend,
    plans: HashMap<PixelUmmPlanKey, (OpGraph, PlanLadder)>,
}

impl PixelUmmDecoder {
    /// Load from a TensorFS checkpoint component (`"decoder"`, `"vae"`, or `"model"`).
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        config: PixelUmmConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let compute_dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };
        let comp = checkpoint
            .component(component)
            .map_err(|e| Error::Config(format!("checkpoint missing `{component}` component: {e}")))?;
        let base_enc = encoding_for_dtype(compute_dtype)?;
        let mut resolver = MemoryWeightResolver::new();
        let mut key_map = BTreeMap::new();
        for t in &comp.tensors {
            let canon = strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
            let src_dt = match &t.body {
                Body::Data(_) => match cozy_dtype_to_strassen(&t.dtype) {
                    Some(dt) => dt,
                    None => continue,
                },
                Body::Encoded { .. } => {
                    return Err(Error::Unsupported(format!(
                        "PixelUMM strassen::author path requires dense weights; tensor `{}` is encoded",
                        t.key
                    )));
                }
            };
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let enc = if is_pixelumm_f32_qk_norm_key(&canon) {
                WeightEncoding::F32
            } else {
                base_enc
            };
            let bpe = if enc == WeightEncoding::F32 { 4 } else { compute_dtype.byte_size() as u64 };
            let bytes: u64 = shape.iter().map(|&d| d as u64).product::<u64>() * bpe;
            if resolver
                .insert_shaped(WeightSlot::DEFAULT, &canon, shape, enc)
                .is_err()
            {
                resolver.insert(WeightSlot::DEFAULT, &canon, bytes, enc);
            }
            key_map.insert(canon, (t.key.clone(), src_dt));
        }
        let source: Arc<dyn WeightByteSource> = Arc::new(PixelUmmWeightSource {
            base: PixelUmmBaseStore::Checkpoint {
                checkpoint,
                component: component.to_owned(),
                key_map,
            },
            target_dtype: compute_dtype,
        });
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(source);
        Ok(Self {
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            plans: HashMap::new(),
        })
    }

    /// Construct from a host byte map (for tests & offline fixtures).
    pub fn from_host_bytes(
        engine: Arc<Engine>,
        config: PixelUmmConfig,
        weights: BTreeMap<String, Vec<u8>>,
        src_dtype: DType,
        compute_dtype: DType,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let expected = derive_pixelumm_manifest(&config)?;
        let base_enc = encoding_for_dtype(compute_dtype)?;
        let mut resolver = MemoryWeightResolver::new();
        for exp in &expected {
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            let enc = if is_pixelumm_f32_qk_norm_key(&exp.key) {
                WeightEncoding::F32
            } else {
                base_enc
            };
            resolver
                .insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, enc)
                .map_err(|e| Error::Config(e.to_string()))?;
        }
        let source: Arc<dyn WeightByteSource> = Arc::new(PixelUmmWeightSource {
            base: PixelUmmBaseStore::Memory {
                bytes: weights,
                src_dtype,
            },
            target_dtype: compute_dtype,
        });
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(source);
        Ok(Self {
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            plans: HashMap::new(),
        })
    }

    /// Construct with deterministic synthetic weights.
    pub fn synthetic(
        engine: Arc<Engine>,
        config: PixelUmmConfig,
        seed: u64,
        compute_dtype: DType,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let expected = derive_pixelumm_manifest(&config)?;
        let mut map = BTreeMap::new();
        for (idx, t) in expected.iter().enumerate() {
            let numel: usize = t.shape.iter().map(|&d| d as usize).product();
            let vals = synthetic_vals(&t.key, idx, numel, seed);
            let enc =
                encode_f32_slice(&vals, compute_dtype).map_err(|e| Error::Config(e.to_string()))?;
            map.insert(t.key.clone(), enc);
        }
        Self::from_host_bytes(engine, config, map, compute_dtype, compute_dtype, hw_budget)
    }

    pub fn release_ephemera(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    /// Single PixelUMM network pass `forward(latent [B, C_lat, L, h, w], xt [B, 3, pT*L, 2*pH*h, 2*pW*w]) -> x0` in FP32.
    pub fn forward_window_f32(
        &mut self,
        latent_f32: &[f32],
        latent_shape: [usize; 5],
        xt_f32: &[f32],
    ) -> Result<Vec<f32>> {
        let [b, c_lat, nt, lh, lw] = latent_shape;
        if c_lat != self.config.latent_channels {
            return Err(Error::Config(format!(
                "PixelUmmDecoder latent channels {c_lat} != configured {}",
                self.config.latent_channels
            )));
        }
        let (pt, ph, pw) = self.config.tubelet;
        let nh = lh * 2;
        let nw = lw * 2;
        let grid = (nt, nh, nw);
        let seq_len = nt * nh * nw;
        let out_shape = [b, 3, nt * pt, nh * ph, nw * pw];

        let patches_f32 = pixelumm_patchify_f32(xt_f32, out_shape, self.config.tubelet)?;
        let patches_bytes = encode_f32_slice(&patches_f32, self.compute_dtype)
            .map_err(|e| Error::Config(e.to_string()))?;

        // Transpose latent `[B, C_lat, nt, lh, lw] -> [B, nt*lh*lw, C_lat]`.
        let n_lat = nt * lh * lw;
        let mut lat_last_f32 = vec![0.0_f32; b * n_lat * c_lat];
        for bi in 0..b {
            for pos in 0..n_lat {
                let dst = (bi * n_lat + pos) * c_lat;
                for ci in 0..c_lat {
                    lat_last_f32[dst + ci] = latent_f32[(bi * c_lat + ci) * n_lat + pos];
                }
            }
        }
        let lat_last_bytes = encode_f32_slice(&lat_last_f32, self.compute_dtype)
            .map_err(|e| Error::Config(e.to_string()))?;

        let sections = self.config.rope_sections();
        let (cos_full, sin_full) = compute_sensenova_mrope_tables(
            grid,
            sections,
            self.config.rope_theta_t,
            self.config.rope_theta_hw,
        );
        let (cos_h, sin_h) = pack_sensenova_half_tables(seq_len, &cos_full, &sin_full, sections);
        let cos_bytes =
            encode_f32_slice(&cos_h, DType::F32).map_err(|e| Error::Config(e.to_string()))?;
        let sin_bytes =
            encode_f32_slice(&sin_h, DType::F32).map_err(|e| Error::Config(e.to_string()))?;

        let pkey = PixelUmmPlanKey {
            batch: b,
            nt,
            lh,
            lw,
            dtype: self.compute_dtype,
        };
        if !self.plans.contains_key(&pkey) {
            let graph = record_pixelumm_graph(
                &self.config,
                b,
                nt,
                lh,
                lw,
                self.compute_dtype,
                &self.resolver,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                .map_err(|e| Error::Runtime(format!("PixelUMM plan failed: {e}")))?;
            self.plans.insert(pkey, (graph, ladder));
        }
        let (graph, ladder) = &self.plans[&pkey];
        let mut inputs = BTreeMap::new();
        inputs.insert(graph.inputs[0], patches_bytes);
        inputs.insert(graph.inputs[1], lat_last_bytes);
        inputs.insert(graph.inputs[2], cos_bytes);
        inputs.insert(graph.inputs[3], sin_bytes);

        let (exec_out, _) =
            execute_plan_with_stepdown(&mut self.backend, graph, ladder, &inputs, false)
                .map_err(|e| Error::Runtime(format!("PixelUMM exec failed: {e}")))?;
        let out_patches = decode_f32_slice(&exec_out.outputs[&graph.outputs[0]], self.compute_dtype)
            .map_err(|e| Error::Config(e.to_string()))?;
        pixelumm_unpatchify_f32(&out_patches, b, grid, self.config.tubelet)
    }

    /// Full DMD2 decode with `temporal_window_latents = 10` / `temporal_overlap_latents = 5`
    /// cosine temporal windowing and deterministic per-latent-frame initial noise, returning
    /// `[B, 3, total_t*pT, lh*2*pH, lw*2*pW]` FP32.
    pub fn decode_f32(&mut self, latents_f32: &[f32], latent_shape: [usize; 5]) -> Result<Vec<f32>> {
        let [b, c_lat, total_t, lh, lw] = latent_shape;
        let (pt, ph, pw) = self.config.tubelet;
        let out_h = lh * 2 * ph;
        let out_w = lw * 2 * pw;
        let out_t = total_t * pt;

        let win = self.config.temporal_window_latents.max(1);
        let ov = self.config.temporal_overlap_latents.min(win.saturating_sub(1));
        let stride = (win - ov).max(1);

        if total_t <= win {
            return self.decode_dmd2_window_f32(latents_f32, latent_shape, 0);
        }

        let mut starts: Vec<usize> = (0..=total_t - win).step_by(stride).collect();
        let tail = total_t - win;
        if starts.last().copied() != Some(tail) {
            starts.push(tail);
        }

        let frame_elems = out_h * out_w;
        let lat_hw = lh * lw;
        let mut out_buf = vec![0.0_f32; b * 3 * out_t * frame_elems];
        let mut written_frames = 0usize;

        for start in starts {
            let end = start + win;
            let mut sub_lat = vec![0.0_f32; b * c_lat * win * lat_hw];
            for bi in 0..b {
                for ci in 0..c_lat {
                    for ti in 0..win {
                        let src = ((bi * c_lat + ci) * total_t + (start + ti)) * lat_hw;
                        let dst = ((bi * c_lat + ci) * win + ti) * lat_hw;
                        sub_lat[dst..dst + lat_hw].copy_from_slice(&latents_f32[src..src + lat_hw]);
                    }
                }
            }
            let win_vals =
                self.decode_dmd2_window_f32(&sub_lat, [b, c_lat, win, lh, lw], start)?;
            let win_frames = (end - start) * pt;
            let dst_frame_start = start * pt;
            let overlap_frames = written_frames.saturating_sub(dst_frame_start);

            for bi in 0..b {
                for ci in 0..3 {
                    for fi in 0..win_frames {
                        let global_f = dst_frame_start + fi;
                        let src_base = ((bi * 3 + ci) * win_frames + fi) * frame_elems;
                        let dst_base = ((bi * 3 + ci) * out_t + global_f) * frame_elems;
                        if fi < overlap_frames {
                            let w = pixelumm_cosine_blend_weight(fi + 1, overlap_frames);
                            let inv_w = 1.0 - w;
                            for px in 0..frame_elems {
                                out_buf[dst_base + px] =
                                    inv_w * out_buf[dst_base + px] + w * win_vals[src_base + px];
                            }
                        } else {
                            out_buf[dst_base..dst_base + frame_elems]
                                .copy_from_slice(&win_vals[src_base..src_base + frame_elems]);
                        }
                    }
                }
            }
            written_frames = written_frames.max(dst_frame_start + win_frames);
        }

        Ok(out_buf)
    }

    fn decode_dmd2_window_f32(
        &mut self,
        latents_f32: &[f32],
        latent_shape: [usize; 5],
        global_lat_start: usize,
    ) -> Result<Vec<f32>> {
        let [b, _, nt, lh, lw] = latent_shape;
        let (pt, ph, pw) = self.config.tubelet;
        let out_h = lh * 2 * ph;
        let out_w = lw * 2 * pw;

        let mut x_cur = deterministic_window_noise(
            self.config.seed,
            global_lat_start,
            b,
            nt,
            pt,
            out_h,
            out_w,
        );
        let steps = self
            .config
            .num_steps
            .max(1)
            .min(self.config.denoising_step_list.len().max(1));

        for step in 0..steps {
            let x0 = self.forward_window_f32(latents_f32, latent_shape, &x_cur)?;
            if step + 1 == steps {
                return Ok(x0);
            }
            let t_cur = self.config.denoising_step_list[step].max(1e-6);
            let t_next = self.config.denoising_step_list[step + 1];
            let ratio = t_next / t_cur;
            let one_minus = 1.0 - ratio;
            for (xc, &x0v) in x_cur.iter_mut().zip(x0.iter()) {
                *xc = ratio * *xc + one_minus * x0v;
            }
        }
        unreachable!("steps >= 1 always returns on final iteration")
    }
}

// ============================================================================
// Internal helpers
// ============================================================================

fn deterministic_window_noise(
    seed: u64,
    global_lat_start: usize,
    b: usize,
    nt: usize,
    pt: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    let out_t = nt * pt;
    let hw = h * w;
    let mut out = vec![0.0_f32; b * 3 * out_t * hw];
    for bi in 0..b {
        for li in 0..nt {
            let mut state = splitmix64(
                seed ^ ((global_lat_start + li) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (bi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
            );
            for ci in 0..3 {
                for sub_t in 0..pt {
                    let fi = li * pt + sub_t;
                    let base = ((bi * 3 + ci) * out_t + fi) * hw;
                    let mut i = 0;
                    while i < hw {
                        let (g0, g1) = next_box_muller(&mut state);
                        out[base + i] = g0;
                        if i + 1 < hw {
                            out[base + i + 1] = g1;
                        }
                        i += 2;
                    }
                }
            }
        }
    }
    out
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn next_box_muller(state: &mut u64) -> (f32, f32) {
    *state = splitmix64(*state);
    let u1 = (((*state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
    *state = splitmix64(*state);
    let u2 = ((*state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = 2.0 * std::f64::consts::PI * u2;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

#[cfg(test)]
mod unit_tests {
    use strassen::SmArch;
    use strassen::exec::OomStepDownRunner;

    use super::*;
    use crate::dit::default_hw_budget;

    #[test]
    fn author_split_fp32_qk_norm_and_mrope_matches_cpu_ref() {
        let engine = Engine::cpu(SmArch::Sm89);
        let grid = (2usize, 2usize, 2usize);
        let seq_len = grid.0 * grid.1 * grid.2;
        let sections = (16usize, 8usize, 8usize);
        let head_dim = sections.0 + sections.1 + sections.2;
        let half_d = head_dim / 2;
        let (b, nh, nkv) = (1usize, 4usize, 2usize);
        let eps = 1e-6_f32;

        let qnt: Vec<f32> = (0..half_d).map(|i| 0.9 + (i as f32) * 0.01).collect();
        let qnhw: Vec<f32> = (0..half_d).map(|i| 1.1 - (i as f32) * 0.01).collect();
        let knt: Vec<f32> = (0..half_d).map(|i| 0.95 + (i as f32) * 0.005).collect();
        let knhw: Vec<f32> = (0..half_d).map(|i| 1.05 - (i as f32) * 0.005).collect();

        let mut mem = BTreeMap::new();
        let mut resolver = MemoryWeightResolver::new();
        for (name, vals) in [
            ("q_norm_t.weight", &qnt),
            ("q_norm_hw.weight", &qnhw),
            ("k_norm_t.weight", &knt),
            ("k_norm_hw.weight", &knhw),
        ] {
            resolver
                .insert_shaped(WeightSlot::DEFAULT, name, vec![half_d], WeightEncoding::F32)
                .unwrap();
            mem.insert(name.to_owned(), encode_f32_slice(vals, DType::F32).unwrap());
        }
        let source: Arc<dyn WeightByteSource> = Arc::new(PixelUmmWeightSource {
            base: PixelUmmBaseStore::Memory {
                bytes: mem,
                src_dtype: DType::F32,
            },
            target_dtype: DType::F32,
        });
        let mut backend = CudaExecBackend::new(Arc::clone(&engine));
        backend.bind_weight_source(source);

        let q_vals: Vec<f32> = (0..(b * seq_len * nh * head_dim))
            .map(|i| ((i as f32) * 0.19).sin())
            .collect();
        let k_vals: Vec<f32> = (0..(b * seq_len * nkv * head_dim))
            .map(|i| ((i as f32) * 0.27).cos())
            .collect();
        let (mrope_cos, mrope_sin) =
            compute_sensenova_mrope_tables(grid, sections, 1_000_000.0, 10_000.0);
        let (cos_h, sin_h) = pack_sensenova_half_tables(seq_len, &mrope_cos, &mrope_sin, sections);

        let graph = Net::record_multi(
            &[
                ("q", TensorDesc::contiguous(vec![b, seq_len, nh, head_dim], DType::F32)),
                ("k", TensorDesc::contiguous(vec![b, seq_len, nkv, head_dim], DType::F32)),
                ("cos", TensorDesc::contiguous(vec![seq_len, head_dim / 2], DType::F32)),
                ("sin", TensorDesc::contiguous(vec![seq_len, head_dim / 2], DType::F32)),
            ],
            &resolver,
            |net, ins| {
                let qr = apply_split_fp32_qk_norm_mrope_net(
                    net, ins[0], "q_norm_t", "q_norm_hw", eps, ins[2], ins[3], sections,
                )?;
                let kr = apply_split_fp32_qk_norm_mrope_net(
                    net, ins[1], "k_norm_t", "k_norm_hw", eps, ins[2], ins[3], sections,
                )?;
                Ok(vec![qr, kr])
            },
        )
        .unwrap();
        let budget = default_hw_budget(&engine, None, None);
        let ladder = compile_plan_for(&graph, &backend, &budget).unwrap();
        let mut inputs = BTreeMap::new();
        inputs.insert(graph.inputs[0], encode_f32_slice(&q_vals, DType::F32).unwrap());
        inputs.insert(graph.inputs[1], encode_f32_slice(&k_vals, DType::F32).unwrap());
        inputs.insert(graph.inputs[2], encode_f32_slice(&cos_h, DType::F32).unwrap());
        inputs.insert(graph.inputs[3], encode_f32_slice(&sin_h, DType::F32).unwrap());
        let (out, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
        let got_q = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32).unwrap();
        let got_k = decode_f32_slice(&out.outputs[&graph.outputs[1]], DType::F32).unwrap();

        let mut ref_q = q_vals;
        let mut ref_k = k_vals;
        apply_split_fp32_qk_norm_and_mrope_cpu_ref(
            &mut ref_q, b, seq_len, nh, head_dim, &qnt, &qnhw, eps, &mrope_cos, &mrope_sin, sections,
        );
        apply_split_fp32_qk_norm_and_mrope_cpu_ref(
            &mut ref_k, b, seq_len, nkv, head_dim, &knt, &knhw, eps, &mrope_cos, &mrope_sin, sections,
        );

        for (i, (&g, &r)) in got_q.iter().zip(ref_q.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-5, "Q mismatch at {i}: got {g} vs {r}");
        }
        for (i, (&g, &r)) in got_k.iter().zip(ref_k.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-5, "K mismatch at {i}: got {g} vs {r}");
        }
    }
}
