//! Pure `strassen::author::Net` implementation of `SteppeH3VideoTransformer`
//! (`H3VideoMultistepStudentTransformer` / `H3VideoUpscalerTransformer`) backed by
//! `strassen::exec::CudaExecBackend` + `OomStepDownRunner` + `compile_plan_for`.
//!
//! Every recorded `OpGraph` stays strictly inside `strassen::exec::cuda_bind`'s `kernel_domain`
//! (`Linear`, `Conv2d`, `GroupNorm`, `LayerNorm`, `RmsNorm`, `QkNormRope`, `Attention` with
//! `heads == kv_heads`, `SiluMul`, equal-shape `Elementwise`, `Reshape`, `Slice`, `Concat`) with
//! zero implicit broadcasting, zero `Permute`, zero `PixelShuffle`, and zero `WeightConst`.
//!
//! Preserves every exact architectural detail from `TensorForger/Steppe-H3-Video`:
//! - `ConditioningEncoder` with FP32 sinusoidal embeddings (`half_dim = 128`, NOT `half_dim - 1`),
//!   learned `null_hff`, `mode_embedding [3, 512]`, optional `guidance_projection` (4-step student),
//!   and unweighted `RMSNorm(512, eps = dtype.eps)`.
//! - `SourceEncoder` with 2 `PlainResidualBlock`s, `PixelShuffle(2)` spatial upsampler, and
//!   `(before, after)` 1×1 `temporal_correction` + `output`.
//! - 16 DiT blocks with exact modulation chunk order (`chunks[0..3]` 2D attn, `chunks[3..6]`
//!   temporal conv, **`chunks[6..9]` FFN**, **`chunks[9..12]` 3D spatiotemporal attn** — even
//!   though spatiotemporal attn executes 3rd before FFN!).
//! - Circular shifted `8×8` windows (`shift = 4` on odd blocks, no attention mask).
//! - Interleaved 2D axial RoPE (16 pairs/axis) and 3D axial RoPE (10 pairs/axis + 2 unrotated
//!   pairs with `cos=1, sin=0`), `ROPE_BASE = 100.0`.
//! - Exact block-level spatial tiling (`SpatialTilingConfig`) with 1-pixel FFN depthwise-conv halo.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver,
    WeightSlot, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, ExecError, ExecOutput,
    HardwareBudget, OomStepDownRunner, OpGraph, OpKind, PlanError, PlanLadder, ResidencyMode,
    StepDownAttempt, StepDownOutcome, StepDownReceipt, TensorDesc, ValId, WeightByteSource,
    WeightEncoding,
};
use strassen::tensor::{DType, Layout};
use strassen::weights::WeightLoader;
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::config::{
    STEPPE_NUM_MODES, STEPPE_NUM_PHASES, SteppeH3VideoConfig, SteppeUpscaleMode,
    TemporalInterpStep, temporal_interpolation,
};
use crate::{Result, SteppeH3VideoError};

pub(crate) const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

// ============================================================================
// Spatial Tiling Config, Residual Stats & Prepared Source Bundle
// ============================================================================

/// Block-level spatial tiling geometry (`0` = untiled along that axis).
///
/// When enabled (`tile_rows > 0` or `tile_cols > 0`), both non-zero dimensions must be positive
/// multiples of `config.window_size` (`8`). Because 2D window attention, temporal conv, and 3D
/// spatiotemporal window attention are independent across `8×8` windows, and the FFN 3×3 depthwise
/// conv uses an exact 1-pixel neighbor halo (zero-padded only at true image boundaries), tiled
/// execution is mathematically identical to untiled execution while slashing peak VRAM!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SpatialTilingConfig {
    /// Height of each spatial tile in target latent rows (`0` = full height).
    pub tile_rows: usize,
    /// Width of each spatial tile in target latent columns (`0` = full width).
    pub tile_cols: usize,
}

impl SpatialTilingConfig {
    /// Disable spatial tiling (full frame per block).
    pub const fn untiled() -> Self {
        Self {
            tile_rows: 0,
            tile_cols: 0,
        }
    }

    /// Construct a validated tile geometry.
    pub fn new(tile_rows: usize, tile_cols: usize) -> Self {
        Self {
            tile_rows,
            tile_cols,
        }
    }

    /// Consumer-GPU-friendly default (`32 × 48` target latent tiles = `4 × 6` `8×8` windows,
    /// keeping 1536p + 48fps peak activation scratch well under 2 GiB).
    pub const fn consumer_gpu_default() -> Self {
        Self {
            tile_rows: 32,
            tile_cols: 48,
        }
    }

    /// Resolve effective `(tile_h, tile_w)` for target spatial grid `(h, w)` and `window_size`.
    pub fn resolve(&self, h: usize, w: usize, window_size: usize) -> Result<(usize, usize)> {
        let th = if self.tile_rows == 0 || self.tile_rows >= h {
            h
        } else {
            if !self.tile_rows.is_multiple_of(window_size) {
                return Err(SteppeH3VideoError::Config(format!(
                    "SpatialTilingConfig::tile_rows ({}) must be a multiple of window_size ({window_size})",
                    self.tile_rows
                )));
            }
            self.tile_rows
        };
        let tw = if self.tile_cols == 0 || self.tile_cols >= w {
            w
        } else {
            if !self.tile_cols.is_multiple_of(window_size) {
                return Err(SteppeH3VideoError::Config(format!(
                    "SpatialTilingConfig::tile_cols ({}) must be a multiple of window_size ({window_size})",
                    self.tile_cols
                )));
            }
            self.tile_cols
        };
        Ok((th, tw))
    }

    #[inline]
    pub fn is_active_for(&self, h: usize, w: usize) -> bool {
        (self.tile_rows > 0 && self.tile_rows < h) || (self.tile_cols > 0 && self.tile_cols < w)
    }
}

/// Host-side FP32 residual mean/std statistics for the 3 upscale modes (`[3, in_channels]`).
#[derive(Debug, Clone)]
pub struct SteppeResidualStats {
    pub in_channels: usize,
    /// Flattened `[3, in_channels]` FP32 residual mean.
    pub mean: Vec<f32>,
    /// Flattened `[3, in_channels]` FP32 residual std.
    pub std: Vec<f32>,
}

impl SteppeResidualStats {
    /// Extract `(mean, std)` slices for `mode`.
    pub fn for_mode(&self, mode: SteppeUpscaleMode) -> (&[f32], &[f32]) {
        let start = mode.mode_id() * self.in_channels;
        let end = start + self.in_channels;
        (&self.mean[start..end], &self.std[start..end])
    }
}

/// Precomputed source encoder features & aligned source latents reused across all Euler steps
/// (and both pos/neg CFG passes) for a given source latent window.
#[derive(Debug, Clone)]
pub struct PreparedSteppeSource {
    /// Target batch, frames, padded height, padded width.
    pub batch: usize,
    pub t_target: usize,
    pub h_pad_target: usize,
    pub w_pad_target: usize,
    pub mode: SteppeUpscaleMode,
    /// Aligned source latent `[B, in_channels, T_target, H_pad_target, W_pad_target]` in FP32.
    pub aligned_source_f32: Vec<f32>,
    /// Precomputed source encoder feature map + per-frame phase bias `[B*T_target, width, H_pad_target, W_pad_target]`
    /// (NCHW) encoded in working `act_dtype`.
    pub source_plus_phase_bytes: Vec<u8>,
    pub act_dtype: DType,
}

// ============================================================================
// Pure Host Geometry, Sinusoidal Embeddings & Axial 2D/3D RoPE Tables
// ============================================================================

/// Exact Steppe sinusoidal embedding (`FREQUENCY_DIM = 256`, denominator `half_dim = dim / 2`,
/// NOT `half_dim - 1`): `[sin(val * scale * freqs), cos(val * scale * freqs)]`.
pub fn sinusoidal_embedding(val: f32, scale: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let log_base = 10_000.0_f32.ln();
    let scaled = val * scale;
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-log_base * (i as f32) / (half as f32)).exp();
        let angle = scaled * freq;
        out[i] = angle.sin();
        out[half + i] = angle.cos();
    }
    out
}

/// Build the interleaved 2D axial RoPE `(cos, sin)` tables (`[window_size * window_size, head_dim / 2]` FP32,
/// `ROPE_BASE = 100.0`).
///
/// For canonical `head_dim = 64`: 32 pairs -> 16 pairs for `row in 0..8`, 16 pairs for `col in 0..8`,
/// `freq[k] = rope_base ** (-k / 16.0)`.
pub fn compute_rope_2d_cos_sin(
    window_size: usize,
    head_dim: usize,
    rope_base: f64,
) -> (Vec<f32>, Vec<f32>) {
    let total_pairs = head_dim / 2;
    let per_axis = total_pairs / 2;
    let freqs: Vec<f64> = (0..per_axis)
        .map(|k| rope_base.powf(-(k as f64) / (per_axis as f64)))
        .collect();
    let seq_len = window_size * window_size;
    let mut cos_vals = Vec::with_capacity(seq_len * total_pairs);
    let mut sin_vals = Vec::with_capacity(seq_len * total_pairs);
    for r in 0..window_size {
        for col in 0..window_size {
            for &f in &freqs {
                let a = (r as f64) * f;
                cos_vals.push(a.cos() as f32);
                sin_vals.push(a.sin() as f32);
            }
            for &f in &freqs {
                let a = (col as f64) * f;
                cos_vals.push(a.cos() as f32);
                sin_vals.push(a.sin() as f32);
            }
            for _ in (2 * per_axis)..total_pairs {
                cos_vals.push(1.0);
                sin_vals.push(0.0);
            }
        }
    }
    (cos_vals, sin_vals)
}

/// Build the interleaved 3D axial RoPE `(cos, sin)` tables (`[t * window_size * window_size, head_dim / 2]`
/// FP32, `ROPE_BASE = 100.0`).
///
/// For canonical `head_dim = 64`: 32 pairs -> `per_axis = 32 / 3 = 10` pairs per axis
/// (`frame`, `row`, `col`), `freq[k] = rope_base ** (-k / 10.0)`, and the remaining 2 pairs
/// (channels `60..64`) are padded with angle `0` (`cos = 1.0, sin = 0.0`, unrotated).
pub fn compute_rope_3d_cos_sin(
    t: usize,
    window_size: usize,
    head_dim: usize,
    rope_base: f64,
) -> (Vec<f32>, Vec<f32>) {
    let total_pairs = head_dim / 2;
    let per_axis = total_pairs / 3;
    let freqs: Vec<f64> = (0..per_axis)
        .map(|k| rope_base.powf(-(k as f64) / (per_axis as f64)))
        .collect();
    let seq_len = t * window_size * window_size;
    let mut cos_vals = Vec::with_capacity(seq_len * total_pairs);
    let mut sin_vals = Vec::with_capacity(seq_len * total_pairs);
    for fi in 0..t {
        for r in 0..window_size {
            for col in 0..window_size {
                for &f in &freqs {
                    let a = (fi as f64) * f;
                    cos_vals.push(a.cos() as f32);
                    sin_vals.push(a.sin() as f32);
                }
                for &f in &freqs {
                    let a = (r as f64) * f;
                    cos_vals.push(a.cos() as f32);
                    sin_vals.push(a.sin() as f32);
                }
                for &f in &freqs {
                    let a = (col as f64) * f;
                    cos_vals.push(a.cos() as f32);
                    sin_vals.push(a.sin() as f32);
                }
                for _ in (3 * per_axis)..total_pairs {
                    cos_vals.push(1.0);
                    sin_vals.push(0.0);
                }
            }
        }
    }
    (cos_vals, sin_vals)
}

/// Circular 2D spatial roll on 4D `[N, H, W, C]` along `(H, W)` by `(shift_h, shift_w)`.
///
/// Exact equivalent of `torch.roll(x, shifts=(shift_h, shift_w), dims=(1, 2))`.
pub fn roll_hw_f32(
    x: &[f32],
    shape: [usize; 4],
    shift_h: isize,
    shift_w: isize,
) -> Result<Vec<f32>> {
    let [n, h, w, c] = shape;
    let expected = n * h * w * c;
    if x.len() != expected || h == 0 || w == 0 {
        return Err(SteppeH3VideoError::Geometry(format!(
            "roll_hw_f32 invalid buffer len {} for shape {shape:?}",
            x.len()
        )));
    }
    let sh = ((-shift_h).rem_euclid(h as isize)) as usize;
    let sw = ((-shift_w).rem_euclid(w as isize)) as usize;
    if sh == 0 && sw == 0 {
        return Ok(x.to_vec());
    }
    let mut out = vec![0.0_f32; expected];
    for ni in 0..n {
        for r in 0..h {
            let sr = (r + sh) % h;
            for col in 0..w {
                let sc = (col + sw) % w;
                let src_off = ((ni * h + sr) * w + sc) * c;
                let dst_off = ((ni * h + r) * w + col) * c;
                out[dst_off..dst_off + c].copy_from_slice(&x[src_off..src_off + c]);
            }
        }
    }
    Ok(out)
}

/// Bottom/right replicate padding on 5D `[B, C, T, H, W]`.
pub fn replicate_pad_2d_f32(
    src: &[f32],
    shape: [usize; 5],
    pad_h: usize,
    pad_w: usize,
) -> Result<Vec<f32>> {
    let [b, c, t, h, w] = shape;
    let expected = b * c * t * h * w;
    if src.len() != expected || h == 0 || w == 0 {
        return Err(SteppeH3VideoError::Geometry(format!(
            "replicate_pad_2d_f32 invalid buffer len {} for shape {shape:?}",
            src.len()
        )));
    }
    if pad_h == 0 && pad_w == 0 {
        return Ok(src.to_vec());
    }
    let hp = h + pad_h;
    let wp = w + pad_w;
    let mut out = vec![0.0_f32; b * c * t * hp * wp];
    for bi in 0..b {
        for ci in 0..c {
            for ti in 0..t {
                let src_plane = ((bi * c + ci) * t + ti) * h * w;
                let dst_plane = ((bi * c + ci) * t + ti) * hp * wp;
                for y in 0..hp {
                    let sy = y.min(h - 1);
                    let s_row = src_plane + sy * w;
                    let d_row = dst_plane + y * wp;
                    out[d_row..d_row + w].copy_from_slice(&src[s_row..s_row + w]);
                    if pad_w > 0 {
                        let last = src[s_row + w - 1];
                        out[d_row + w..d_row + wp].fill(last);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Align a 5D source latent `[B, C, T_s, h, w]` to target `[B, C, T_t, H_t, W_t]`:
/// 1. If `T_t != T_s`, linear temporal resampling using exact H3 `latent_time_centers`.
/// 2. If `(H_t, W_t) != (h, w)`, PyTorch-exact 2D bilinear upsampling (`align_corners = false`).
pub fn align_source_f32(
    src: &[f32],
    shape: [usize; 5],
    t_target: usize,
    h_target: usize,
    w_target: usize,
) -> Result<Vec<f32>> {
    let [b, c, t_s, h_s, w_s] = shape;
    let expected = b * c * t_s * h_s * w_s;
    if src.len() != expected || t_s == 0 || h_s == 0 || w_s == 0 || t_target == 0 || h_target == 0 || w_target == 0 {
        return Err(SteppeH3VideoError::Geometry(format!(
            "align_source_f32 invalid len {} for shape {shape:?} -> ({t_target}, {h_target}, {w_target})",
            src.len()
        )));
    }

    let time_aligned = if t_target == t_s {
        src.to_vec()
    } else {
        let steps = temporal_interpolation(t_s, t_target)?;
        resample_time_5d_f32(src, b, c, t_s, h_s, w_s, &steps)
    };

    if h_target == h_s && w_target == w_s {
        return Ok(time_aligned);
    }

    let mut out = vec![0.0_f32; b * c * t_target * h_target * w_target];
    let scale_y = (h_s as f32) / (h_target as f32);
    let scale_x = (w_s as f32) / (w_target as f32);
    let y_taps: Vec<(usize, usize, f32)> = (0..h_target)
        .map(|oy| {
            let sy = ((oy as f32) + 0.5) * scale_y - 0.5;
            let sy_clamped = sy.clamp(0.0, (h_s - 1) as f32);
            let y0 = sy_clamped.floor() as usize;
            let y1 = (y0 + 1).min(h_s - 1);
            (y0, y1, sy_clamped - (y0 as f32))
        })
        .collect();
    let x_taps: Vec<(usize, usize, f32)> = (0..w_target)
        .map(|ox| {
            let sx = ((ox as f32) + 0.5) * scale_x - 0.5;
            let sx_clamped = sx.clamp(0.0, (w_s - 1) as f32);
            let x0 = sx_clamped.floor() as usize;
            let x1 = (x0 + 1).min(w_s - 1);
            (x0, x1, sx_clamped - (x0 as f32))
        })
        .collect();

    let in_hw = h_s * w_s;
    let out_hw = h_target * w_target;
    for plane_idx in 0..(b * c * t_target) {
        let src_p = &time_aligned[plane_idx * in_hw..(plane_idx + 1) * in_hw];
        let dst_p = &mut out[plane_idx * out_hw..(plane_idx + 1) * out_hw];
        for (oy, &(y0, y1, wy)) in y_taps.iter().enumerate() {
            let r0 = &src_p[y0 * w_s..(y0 + 1) * w_s];
            let r1 = &src_p[y1 * w_s..(y1 + 1) * w_s];
            let wy0 = 1.0 - wy;
            let dst_row = &mut dst_p[oy * w_target..(oy + 1) * w_target];
            for (ox, &(x0, x1, wx)) in x_taps.iter().enumerate() {
                let wx0 = 1.0 - wx;
                let top = r0[x0] * wx0 + r0[x1] * wx;
                let bot = r1[x0] * wx0 + r1[x1] * wx;
                dst_row[ox] = top * wy0 + bot * wy;
            }
        }
    }
    Ok(out)
}

fn resample_time_5d_f32(
    src: &[f32],
    b: usize,
    c: usize,
    t_s: usize,
    h: usize,
    w: usize,
    steps: &[TemporalInterpStep],
) -> Vec<f32> {
    let hw = h * w;
    let t_t = steps.len();
    let mut out = vec![0.0_f32; b * c * t_t * hw];
    for bi in 0..b {
        for ci in 0..c {
            let src_bc = (bi * c + ci) * t_s * hw;
            let dst_bc = (bi * c + ci) * t_t * hw;
            for (ti, step) in steps.iter().enumerate() {
                let s0 = &src[src_bc + step.first * hw..src_bc + (step.first + 1) * hw];
                let s1 = &src[src_bc + step.second * hw..src_bc + (step.second + 1) * hw];
                let dst = &mut out[dst_bc + ti * hw..dst_bc + (ti + 1) * hw];
                if step.weight <= 0.0 {
                    dst.copy_from_slice(s0);
                } else if step.weight >= 1.0 {
                    dst.copy_from_slice(s1);
                } else {
                    let w0 = 1.0 - step.weight;
                    let w1 = step.weight;
                    for ((d, &a), &bv) in dst.iter_mut().zip(s0.iter()).zip(s1.iter()) {
                        *d = a * w0 + bv * w1;
                    }
                }
            }
        }
    }
    out
}

/// Pure-Rust 2D PixelShuffle on NCHW `[N, C * r * r, H, W] -> [N, C, H * r, W * r]`.
pub(crate) fn pixel_shuffle_2d_f32(
    src: &[f32],
    n: usize,
    c_in: usize,
    h: usize,
    w: usize,
    r: usize,
) -> Result<Vec<f32>> {
    let r2 = r * r;
    if r == 0 || !c_in.is_multiple_of(r2) || src.len() != n * c_in * h * w {
        return Err(SteppeH3VideoError::Geometry(format!(
            "pixel_shuffle_2d_f32 invalid shape [{n}, {c_in}, {h}, {w}] factor={r}"
        )));
    }
    let c_out = c_in / r2;
    let oh = h * r;
    let ow = w * r;
    let mut out = vec![0.0_f32; n * c_out * oh * ow];
    for ni in 0..n {
        for oc in 0..c_out {
            for dy in 0..r {
                for dx in 0..r {
                    let ic = (oc * r + dy) * r + dx;
                    let src_base = (ni * c_in + ic) * h * w;
                    let dst_base = (ni * c_out + oc) * oh * ow;
                    for y in 0..h {
                        let s_row = src_base + y * w;
                        let d_row = dst_base + (y * r + dy) * ow + dx;
                        for x in 0..w {
                            out[d_row + x * r] = src[s_row + x];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

pub(crate) fn ncthw_to_btchw_f32(
    src: &[f32],
    b: usize,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0_f32; b * t * c * hw];
    for bi in 0..b {
        for ti in 0..t {
            for ci in 0..c {
                let s_off = ((bi * c + ci) * t + ti) * hw;
                let d_off = ((bi * t + ti) * c + ci) * hw;
                out[d_off..d_off + hw].copy_from_slice(&src[s_off..s_off + hw]);
            }
        }
    }
    out
}

pub(crate) fn nchw_to_nhwc_f32(src: &[f32], n: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0_f32; n * hw * c];
    for ni in 0..n {
        for ci in 0..c {
            let s_plane = (ni * c + ci) * hw;
            let d_base = ni * hw * c + ci;
            for p in 0..hw {
                out[d_base + p * c] = src[s_plane + p];
            }
        }
    }
    out
}

pub(crate) fn bthwc_to_ncthw_f32(
    src: &[f32],
    b: usize,
    t: usize,
    h: usize,
    w: usize,
    c: usize,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0_f32; b * c * t * hw];
    for bi in 0..b {
        for ti in 0..t {
            let s_frame = (bi * t + ti) * hw * c;
            for ci in 0..c {
                let d_plane = ((bi * c + ci) * t + ti) * hw;
                for p in 0..hw {
                    out[d_plane + p] = src[s_frame + p * c + ci];
                }
            }
        }
    }
    out
}

// ============================================================================
// Pure `strassen::author::Net` Helpers (100% Inside `cuda_bind.rs` Domain)
// ============================================================================

/// Replicate `x` along `axis` `count` times via `O(log2(count))` `concat` so every elementwise
/// op operates on exact equal shapes (no implicit broadcasting, `#5324`).
fn repeat_axis<'p>(net: &Net<'p>, x: Value<'p>, axis: usize, count: usize) -> AuthorResult<Value<'p>> {
    if count <= 1 {
        return Ok(x);
    }
    let (mut parts, mut cur, mut rem) = (Vec::new(), x, count);
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], axis)?;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, axis)
    }
}

/// Broadcast `[B, C]` modulation vector to `[B * T, H, W, C]`.
fn broadcast_bc_to_bthwc<'p>(
    net: &Net<'p>,
    v: Value<'p>,
    batch: usize,
    t: usize,
    h: usize,
    w: usize,
) -> AuthorResult<Value<'p>> {
    let c = net.shape(v)?[1];
    let r = net.reshape(v, [batch, 1, 1, 1, c])?;
    let rt = repeat_axis(net, r, 1, t)?;
    let r4 = net.reshape(rt, [batch * t, 1, 1, c])?;
    let rh = repeat_axis(net, r4, 1, h)?;
    repeat_axis(net, rh, 2, w)
}

/// Broadcast `[1, C]` vector to `[N, H, W, C]`.
fn broadcast_1c_to_nhwc<'p>(
    net: &Net<'p>,
    row: Value<'p>,
    n: usize,
    h: usize,
    w: usize,
) -> AuthorResult<Value<'p>> {
    let c = net.shape(row)?[1];
    let r = net.reshape(row, [1, 1, 1, c])?;
    let rn = repeat_axis(net, r, 0, n)?;
    let rh = repeat_axis(net, rn, 1, h)?;
    repeat_axis(net, rh, 2, w)
}

/// Circular 2D spatial roll on `[BT, H, W, C]` using only `Slice` + `Concat`.
fn roll_hw_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    shift_h: isize,
    shift_w: isize,
) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let (h, w) = (shape[1], shape[2]);
    let sh = ((-shift_h).rem_euclid(h as isize)) as usize;
    let sw = ((-shift_w).rem_euclid(w as isize)) as usize;
    let y = if sh == 0 {
        x
    } else {
        let top = net.slice(x, 1, sh, h - sh)?;
        let bot = net.slice(x, 1, 0, sh)?;
        net.concat(&[top, bot], 1)?
    };
    if sw == 0 {
        Ok(y)
    } else {
        let left = net.slice(y, 2, sw, w - sw)?;
        let right = net.slice(y, 2, 0, sw)?;
        net.concat(&[left, right], 2)
    }
}

/// Partition `[BT, H, W, C]` into `win × win` spatial windows `[BT * n_wh * n_ww, win * win, C]`
/// using strictly `Reshape` + `Slice` + `Concat` (100% inside `cuda_bind.rs`).
fn window_partition_net<'p>(net: &Net<'p>, x: Value<'p>, win: usize) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let (bt, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
    let n_wh = h / win;
    let n_ww = w / win;
    let win_toks = win * win;
    if n_ww == 1 {
        return net.reshape(x, [bt * n_wh, win_toks, c]);
    }
    let x4 = net.reshape(x, [bt * n_wh, win, n_ww, win * c])?;
    let mut cols = Vec::with_capacity(n_ww);
    for cw in 0..n_ww {
        let sl = net.slice(x4, 2, cw, 1)?;
        cols.push(net.reshape(sl, [bt * n_wh, 1, win_toks, c])?);
    }
    let cat = net.concat(&cols, 1)?;
    net.reshape(cat, [bt * n_wh * n_ww, win_toks, c])
}

/// Inverse of [`window_partition_net`]: `[BT * n_wh * n_ww, win * win, C] -> [BT, H, W, C]`.
fn window_unpartition_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    bt: usize,
    h: usize,
    w: usize,
    win: usize,
) -> AuthorResult<Value<'p>> {
    let c = net.shape(x)?[2];
    let n_wh = h / win;
    let n_ww = w / win;
    if n_ww == 1 {
        return net.reshape(x, [bt, h, w, c]);
    }
    let x4 = net.reshape(x, [bt * n_wh, n_ww, win, win * c])?;
    let mut cols = Vec::with_capacity(n_ww);
    for cw in 0..n_ww {
        let sl = net.slice(x4, 1, cw, 1)?;
        cols.push(net.reshape(sl, [bt * n_wh, win, 1, win * c])?);
    }
    let cat = net.concat(&cols, 2)?;
    net.reshape(cat, [bt, h, w, c])
}

/// Transpose `[B * T * n_win, win_toks, C] -> [B * n_win, T * win_toks, C]` without `Permute`.
fn transpose_bt_nwin_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    b: usize,
    t: usize,
    n_win: usize,
    win_toks: usize,
    c: usize,
) -> AuthorResult<Value<'p>> {
    if t == 1 || n_win == 1 {
        return net.reshape(x, [b * n_win, t * win_toks, c]);
    }
    let wc = win_toks * c;
    let x4 = net.reshape(x, [b, t, n_win, wc])?;
    if b == 1 && t <= n_win {
        let mut frames = Vec::with_capacity(t);
        for ti in 0..t {
            let sl = net.slice(x4, 1, ti, 1)?;
            frames.push(net.reshape(sl, [1, n_win, 1, wc])?);
        }
        let cat = net.concat(&frames, 2)?;
        net.reshape(cat, [n_win, t * win_toks, c])
    } else {
        let mut wins = Vec::with_capacity(n_win);
        for wi in 0..n_win {
            let sl = net.slice(x4, 2, wi, 1)?;
            wins.push(net.reshape(sl, [b, 1, t, wc])?);
        }
        let cat = net.concat(&wins, 1)?;
        net.reshape(cat, [b * n_win, t * win_toks, c])
    }
}

/// Inverse of [`transpose_bt_nwin_net`]: `[B * n_win, T * win_toks, C] -> [B * T * n_win, win_toks, C]`.
fn untranspose_b_nwin_t_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    b: usize,
    t: usize,
    n_win: usize,
    win_toks: usize,
    c: usize,
) -> AuthorResult<Value<'p>> {
    if t == 1 || n_win == 1 {
        return net.reshape(x, [b * t * n_win, win_toks, c]);
    }
    let wc = win_toks * c;
    let x4 = net.reshape(x, [b, n_win, t, wc])?;
    let mut frames = Vec::with_capacity(t);
    for ti in 0..t {
        let sl = net.slice(x4, 2, ti, 1)?;
        frames.push(net.reshape(sl, [b, 1, n_win, wc])?);
    }
    let cat = net.concat(&frames, 1)?;
    net.reshape(cat, [b * t * n_win, win_toks, c])
}

/// Affine-less LayerNorm + AdaLN modulation `LayerNorm(x) * (1 + scale) + shift` on `[B*T, H, W, C]`.
#[allow(clippy::too_many_arguments)]
fn steppe_adaln_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    shift_bc: Value<'p>,
    scale_bc: Value<'p>,
    ones_bc: Value<'p>,
    batch: usize,
    t: usize,
    h: usize,
    w: usize,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let ln_x = net.layer_norm("ln", x, eps, false)?;
    let one_plus_scale =
        broadcast_bc_to_bthwc(net, net.add(ones_bc, scale_bc)?, batch, t, h, w)?;
    let shift_bcast = broadcast_bc_to_bthwc(net, shift_bc, batch, t, h, w)?;
    net.add(net.mul(ln_x, one_plus_scale)?, shift_bcast)
}

/// Zero-padded bidirectional 3-tap `(-1, 0, +1)` depthwise temporal convolution on `[B*T, H, W, C]`
/// with `tw_3c: [3, C]` and `zeros_1c: [1, C]`.
#[allow(clippy::too_many_arguments)]
fn steppe_temporal_conv_3tap_net<'p>(
    net: &Net<'p>,
    value: Value<'p>,
    tw_3c: Value<'p>,
    zeros_1c: Value<'p>,
    batch: usize,
    t: usize,
    h: usize,
    w: usize,
    c: usize,
) -> AuthorResult<Value<'p>> {
    let bt = batch * t;
    let w1 = broadcast_1c_to_nhwc(net, net.slice(tw_3c, 0, 1, 1)?, bt, h, w)?;
    let mut mixed = net.mul(value, w1)?;
    if t > 1 {
        let val_5d = net.reshape(value, [batch, t, h, w, c])?;
        let zero_frame = net.reshape(
            broadcast_1c_to_nhwc(net, zeros_1c, batch, h, w)?,
            [batch, 1, h, w, c],
        )?;

        let left_shifted = net.reshape(
            net.concat(&[zero_frame, net.slice(val_5d, 1, 0, t - 1)?], 1)?,
            [bt, h, w, c],
        )?;
        let w0 = broadcast_1c_to_nhwc(net, net.slice(tw_3c, 0, 0, 1)?, bt, h, w)?;
        mixed = net.add(mixed, net.mul(left_shifted, w0)?)?;

        let right_shifted = net.reshape(
            net.concat(&[net.slice(val_5d, 1, 1, t - 1)?, zero_frame], 1)?,
            [bt, h, w, c],
        )?;
        let w2 = broadcast_1c_to_nhwc(net, net.slice(tw_3c, 0, 2, 1)?, bt, h, w)?;
        mixed = net.add(mixed, net.mul(right_shifted, w2)?)?;
    }
    Ok(mixed)
}

/// Exact zero-padded 3×3 depthwise convolution directly on NHWC `[BT, H, W, F]` using strictly
/// `Slice`, `Concat`, `Mul`, and `Add` (`taps_9f: [9, F]`, `bias_1f: [1, F]`, `zeros_1f: [1, F]`).
fn depthwise_conv3x3_nhwc_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    taps_9f: Value<'p>,
    bias_1f: Value<'p>,
    zeros_1f: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let (bt, h, w) = (shape[0], shape[1], shape[2]);

    let zero_row = if h > 1 {
        Some(broadcast_1c_to_nhwc(net, zeros_1f, bt, 1, w)?)
    } else {
        None
    };
    let zero_col = if w > 1 {
        Some(broadcast_1c_to_nhwc(net, zeros_1f, bt, h, 1)?)
    } else {
        None
    };

    let v_up = zero_row
        .map(|zr| net.concat(&[zr, net.slice(x, 1, 0, h - 1)?], 1))
        .transpose()?;
    let v_dn = zero_row
        .map(|zr| net.concat(&[net.slice(x, 1, 1, h - 1)?, zr], 1))
        .transpose()?;
    let v_slices = [v_up, Some(x), v_dn];

    let mut acc = broadcast_1c_to_nhwc(net, bias_1f, bt, h, w)?;
    for (ky, vy_opt) in v_slices.into_iter().enumerate() {
        let Some(vy) = vy_opt else { continue };
        let h_left = zero_col
            .map(|zc| net.concat(&[zc, net.slice(vy, 2, 0, w - 1)?], 2))
            .transpose()?;
        let h_right = zero_col
            .map(|zc| net.concat(&[net.slice(vy, 2, 1, w - 1)?, zc], 2))
            .transpose()?;
        let h_slices = [h_left, Some(vy), h_right];
        for (kx, vx_opt) in h_slices.into_iter().enumerate() {
            let Some(vx) = vx_opt else { continue };
            let tap = net.slice(taps_9f, 0, ky * 3 + kx, 1)?;
            let w_bcast = broadcast_1c_to_nhwc(net, tap, bt, h, w)?;
            acc = net.add(acc, net.mul(vx, w_bcast)?)?;
        }
    }
    Ok(acc)
}

// ============================================================================
// Pure `strassen::author::Net` Model Subgraphs
// ============================================================================

/// Conditioning encoder forward (`[1, condition_dim]`):
/// `RMSNorm(sigma_proj(sin_sigma) + hff_or_null + mode_emb [+ guidance_proj(sin_guidance)])`.
#[allow(clippy::too_many_arguments)]
pub fn steppe_conditioning_forward<'p>(
    net: &Net<'p>,
    cfg: &SteppeH3VideoConfig,
    sigma_sin: Value<'p>,
    hff_in: Value<'p>,
    mode_emb: Value<'p>,
    guidance_sin: Option<Value<'p>>,
    has_hff: bool,
    act_dtype: DType,
) -> AuthorResult<Value<'p>> {
    let ce = net.sub("conditioning");
    let proj_mlp = |sub: &Net<'p>, x: Value<'p>| -> AuthorResult<Value<'p>> {
        let h = sub.silu(sub.linear_bias("0", x, cfg.condition_dim)?)?;
        sub.linear_bias("2", h, cfg.condition_dim)
    };
    let mut cond = proj_mlp(&ce.sub("sigma_projection"), sigma_sin)?;
    let hff_emb = if has_hff {
        proj_mlp(&ce.sub("hff_projection"), hff_in)?
    } else {
        hff_in
    };
    cond = ce.add(cond, hff_emb)?;
    cond = ce.add(cond, mode_emb)?;
    if let Some(g_sin) = guidance_sin {
        let g_emb = proj_mlp(&ce.sub("guidance_projection"), g_sin)?;
        cond = ce.add(cond, g_emb)?;
    }
    let rms_eps = match act_dtype {
        DType::Bf16 => 7.8125e-3_f32, // 2^-7 = torch.finfo(torch.bfloat16).eps
        _ => f32::EPSILON,
    };
    ce.rms_norm("cond_rms", cond, rms_eps)
}

/// Source encoder stage 1 (`input_conv` + `PlainResidualBlock`s + optional `upsample_norm` + `upsample`).
pub fn steppe_source_backbone_forward<'p>(
    net: &Net<'p>,
    cfg: &SteppeH3VideoConfig,
    x_nchw: Value<'p>,
    spatial: bool,
) -> AuthorResult<Value<'p>> {
    let se = net.sub("source_encoder");
    let mut h = se.conv2d("input_conv", x_nchw, cfg.width, [3, 3], [1, 1], [1, 1])?;
    for b in 0..cfg.source_encoder_blocks {
        let blk = se.sub(format!("blocks.{b}"));
        let y = blk.silu(blk.group_norm("norm_first", h, cfg.source_encoder_groups, cfg.norm_eps)?)?;
        let y = blk.conv2d("conv_first", y, cfg.width, [3, 3], [1, 1], [1, 1])?;
        let y = blk.silu(blk.group_norm("norm_second", y, cfg.source_encoder_groups, cfg.norm_eps)?)?;
        let y = blk.conv2d("conv_second", y, cfg.width, [3, 3], [1, 1], [1, 1])?;
        h = blk.add(h, y)?;
    }
    if spatial {
        let up = se.silu(se.group_norm("upsample_norm", h, cfg.source_encoder_groups, cfg.norm_eps)?)?;
        h = se.conv2d("upsample", up, cfg.width * 4, [3, 3], [1, 1], [1, 1])?;
    }
    Ok(h)
}

/// Source encoder stage 2 (`[temporal_correction] -> output`).
pub fn steppe_source_head_forward<'p>(
    net: &Net<'p>,
    cfg: &SteppeH3VideoConfig,
    blended_nchw: Value<'p>,
    pair_nchw: Option<Value<'p>>,
) -> AuthorResult<Value<'p>> {
    let se = net.sub("source_encoder");
    let feat = match pair_nchw {
        Some(pair) => {
            let corr = se.conv2d("temporal_correction", pair, cfg.width, [1, 1], [1, 1], [0, 0])?;
            se.add(blended_nchw, corr)?
        }
        None => blended_nchw,
    };
    se.conv2d("output", feat, cfg.width, [1, 1], [1, 1], [0, 0])
}

/// Denoiser stem (`input_conv(cat([noisy, aligned])) + source_features_plus_phase`, NCHW).
pub fn steppe_stem_forward<'p>(
    net: &Net<'p>,
    cfg: &SteppeH3VideoConfig,
    stacked_nchw: Value<'p>,
    source_plus_phase_nchw: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let stem = net.conv2d("input_conv", stacked_nchw, cfg.width, [3, 3], [1, 1], [1, 1])?;
    net.add(stem, source_plus_phase_nchw)
}

/// Mixing sublayers 1..3 of one `SteppeBlock` on `[B*T, H, W, C]`:
/// - Sublayer 1 (`chunks[0..3]`): 2D `8×8` window self-attention with interleaved 2D RoPE + QK-RMSNorm.
/// - Sublayer 2 (`chunks[3..6]`): Bidirectional 3-tap gated depthwise temporal convolution.
/// - Sublayer 3 (`chunks[9..12]`, spatiotemporal blocks only): 3D `8×8 × T` window attention.
#[allow(clippy::too_many_arguments)]
fn steppe_block_mixing_forward<'p>(
    blk: &Net<'p>,
    mut tokens: Value<'p>,
    mod_all: Value<'p>,
    ones_bc: Value<'p>,
    zeros_1c: Value<'p>,
    tw_3c: Value<'p>,
    cos_2d: Value<'p>,
    sin_2d: Value<'p>,
    cos_3d: Option<Value<'p>>,
    sin_3d: Option<Value<'p>>,
    cfg: &SteppeH3VideoConfig,
    block_idx: usize,
    batch: usize,
    t: usize,
) -> AuthorResult<Value<'p>> {
    let shape = blk.shape(tokens)?;
    let (bt, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
    let win = cfg.window_size;
    let win_toks = win * win;
    let n_win = (h / win) * (w / win);
    let heads = cfg.num_heads();
    let hd = cfg.head_dim;

    let chunk = |idx: usize| blk.slice(mod_all, 1, idx * c, c);
    let (shift_attn, scale_attn, gate_attn) = (chunk(0)?, chunk(1)?, chunk(2)?);
    let (shift_temp, scale_temp, gate_temp) = (chunk(3)?, chunk(4)?, chunk(5)?);

    // 1. 2D Window Self-Attention (8×8 windows, 64 tokens/window)
    let x_mod1 = steppe_adaln_net(blk, tokens, shift_attn, scale_attn, ones_bc, batch, t, h, w, cfg.norm_eps)?;
    let windows = window_partition_net(blk, x_mod1, win)?;
    let n_batch = bt * n_win;
    let qkv = blk.linear_bias("qkv", windows, 3 * c)?;
    let q = blk.reshape(blk.slice(qkv, 2, 0, c)?, [n_batch, win_toks, heads, hd])?;
    let k = blk.reshape(blk.slice(qkv, 2, c, c)?, [n_batch, win_toks, heads, hd])?;
    let v = blk.reshape(blk.slice(qkv, 2, 2 * c, c)?, [n_batch, win_toks, heads, hd])?;
    let (q, k) = blk.qk_norm_rope_named(q, k, cos_2d, sin_2d, "query_norm", "key_norm", cfg.norm_eps, true)?;
    let sdpa = blk.attention(
        q,
        k,
        v,
        AttentionParams {
            heads,
            kv_heads: heads,
            head_dim: hd,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let proj = blk.linear_bias("attention_output", blk.reshape(sdpa, [n_batch, win_toks, c])?, c)?;
    let attn_out = window_unpartition_net(blk, proj, bt, h, w, win)?;
    let g_attn = broadcast_bc_to_bthwc(blk, gate_attn, batch, t, h, w)?;
    tokens = blk.add(tokens, blk.mul(attn_out, g_attn)?)?;

    // 2. Bidirectional Gated Depthwise 3-Tap Temporal Convolution
    let x_mod2 = steppe_adaln_net(blk, tokens, shift_temp, scale_temp, ones_bc, batch, t, h, w, cfg.norm_eps)?;
    let tp = blk.sub("temporal");
    let projected = tp.linear_bias("input", x_mod2, 2 * c)?;
    let gate = tp.slice(projected, 3, 0, c)?;
    let value = tp.slice(projected, 3, c, c)?;
    let mixed = steppe_temporal_conv_3tap_net(&tp, value, tw_3c, zeros_1c, batch, t, h, w, c)?;
    let gated = tp.silu_mul(gate, mixed)?;
    let temp_out = tp.linear_bias("output", gated, c)?;
    let g_temp = broadcast_bc_to_bthwc(blk, gate_temp, batch, t, h, w)?;
    tokens = blk.add(tokens, blk.mul(temp_out, g_temp)?)?;

    // 3. 3D Spatiotemporal Window Attention (`chunks[9..12]`, blocks 3, 7, 11, 15)
    if cfg.is_spatiotemporal_block(block_idx) {
        let (Some(c3), Some(s3)) = (cos_3d, sin_3d) else {
            return Err(AuthorError::InvalidOp {
                op: format!("blocks.{block_idx}.spatiotemporal"),
                detail: "spatiotemporal block requires 3D RoPE cos/sin tables".to_owned(),
            });
        };
        let (shift_st, scale_st, gate_st) = (chunk(9)?, chunk(10)?, chunk(11)?);
        let x_mod3 = steppe_adaln_net(blk, tokens, shift_st, scale_st, ones_bc, batch, t, h, w, cfg.norm_eps)?;
        let win_2d = window_partition_net(blk, x_mod3, win)?;
        let win_3d = transpose_bt_nwin_net(blk, win_2d, batch, t, n_win, win_toks, c)?;
        let st_batch = batch * n_win;
        let st_seq = t * win_toks;
        let st = blk.sub("spatiotemporal");
        let st_qkv = st.linear_bias("qkv", win_3d, 3 * c)?;
        let st_q = st.reshape(st.slice(st_qkv, 2, 0, c)?, [st_batch, st_seq, heads, hd])?;
        let st_k = st.reshape(st.slice(st_qkv, 2, c, c)?, [st_batch, st_seq, heads, hd])?;
        let st_v = st.reshape(st.slice(st_qkv, 2, 2 * c, c)?, [st_batch, st_seq, heads, hd])?;
        let (st_q, st_k) = st.qk_norm_rope_named(
            st_q,
            st_k,
            c3,
            s3,
            "query_norm",
            "key_norm",
            cfg.norm_eps,
            true,
        )?;
        let st_sdpa = st.attention(
            st_q,
            st_k,
            st_v,
            AttentionParams {
                heads,
                kv_heads: heads,
                head_dim: hd,
                mask: AttentionMask::Dense,
                scale: None,
            },
        )?;
        let st_proj = st.linear_bias("output", st.reshape(st_sdpa, [st_batch, st_seq, c])?, c)?;
        let back_2d = untranspose_b_nwin_t_net(blk, st_proj, batch, t, n_win, win_toks, c)?;
        let st_out = window_unpartition_net(blk, back_2d, bt, h, w, win)?;
        let g_st = broadcast_bc_to_bthwc(blk, gate_st, batch, t, h, w)?;
        tokens = blk.add(tokens, blk.mul(st_out, g_st)?)?;
    }

    Ok(tokens)
}

/// Sublayer 4 (`chunks[6..9]`): Depthwise 3×3 conv + `gelu_tanh` FFN with optional exact halo crop.
#[allow(clippy::too_many_arguments)]
fn steppe_block_ffn_core_forward<'p>(
    blk: &Net<'p>,
    halo_in: Value<'p>,
    core_tokens: Value<'p>,
    mod_all: Value<'p>,
    ones_bc: Value<'p>,
    zeros_1f: Value<'p>,
    ffn_taps_9f: Value<'p>,
    ffn_bias_1f: Value<'p>,
    cfg: &SteppeH3VideoConfig,
    batch: usize,
    t: usize,
    crop_top: usize,
    core_h: usize,
    crop_left: usize,
    core_w: usize,
) -> AuthorResult<Value<'p>> {
    let halo_shape = blk.shape(halo_in)?;
    let (h_halo, w_halo, c) = (halo_shape[1], halo_shape[2], cfg.width);
    let ffn_dim = cfg.ffn_dim();

    let shift_ffn = blk.slice(mod_all, 1, 6 * c, c)?;
    let scale_ffn = blk.slice(mod_all, 1, 7 * c, c)?;
    let gate_ffn = blk.slice(mod_all, 1, 8 * c, c)?;

    let x_mod = steppe_adaln_net(
        blk,
        halo_in,
        shift_ffn,
        scale_ffn,
        ones_bc,
        batch,
        t,
        h_halo,
        w_halo,
        cfg.norm_eps,
    )?;
    let h_lin = blk.linear_bias("feed_forward_input", x_mod, ffn_dim)?;
    let h_conv = depthwise_conv3x3_nhwc_net(blk, h_lin, ffn_taps_9f, ffn_bias_1f, zeros_1f)?;
    let h_cropped = if crop_top == 0 && crop_left == 0 && h_halo == core_h && w_halo == core_w {
        h_conv
    } else {
        let r_sl = blk.slice(h_conv, 1, crop_top, core_h)?;
        blk.slice(r_sl, 2, crop_left, core_w)?
    };
    let h_act = blk.gelu(h_cropped)?;
    let ffn_out = blk.linear_bias("feed_forward_output", h_act, c)?;
    let g_ffn = broadcast_bc_to_bthwc(blk, gate_ffn, batch, t, core_h, core_w)?;
    blk.add(core_tokens, blk.mul(ffn_out, g_ffn)?)
}

/// Final `output_modulation` + AdaLN LayerNorm + `output` projection (`[BT, H, W, C] -> [BT, H, W, 24]`).
fn steppe_head_forward<'p>(
    net: &Net<'p>,
    cfg: &SteppeH3VideoConfig,
    tokens: Value<'p>,
    cond: Value<'p>,
    ones_bc: Value<'p>,
    batch: usize,
    t: usize,
) -> AuthorResult<Value<'p>> {
    let shape = net.shape(tokens)?;
    let (h, w, c) = (shape[1], shape[2], cfg.width);
    let out_mod = net
        .sub("output_modulation")
        .linear_bias("1", net.silu(cond)?, 2 * c)?;
    let shift_out = net.slice(out_mod, 1, 0, c)?;
    let scale_out = net.slice(out_mod, 1, c, c)?;
    let normed = steppe_adaln_net(net, tokens, shift_out, scale_out, ones_bc, batch, t, h, w, cfg.norm_eps)?;
    net.linear_bias("output", normed, cfg.in_channels)
}

/// Complete single-recording untiled forward over all `depth` `SteppeBlock`s (`net.block`) + head.
#[allow(clippy::too_many_arguments)]
pub fn steppe_blocks_and_head_forward<'p>(
    net: &Net<'p>,
    cfg: &SteppeH3VideoConfig,
    mut tokens: Value<'p>,
    cond: Value<'p>,
    ones_bc: Value<'p>,
    zeros_1c: Value<'p>,
    zeros_1f: Value<'p>,
    cos_2d: Value<'p>,
    sin_2d: Value<'p>,
    cos_3d: Option<Value<'p>>,
    sin_3d: Option<Value<'p>>,
    temp_weights: Value<'p>,
    ffn_conv_taps: Value<'p>,
    ffn_conv_biases: Value<'p>,
    batch: usize,
    t: usize,
) -> AuthorResult<Value<'p>> {
    let shape = net.shape(tokens)?;
    let (h, w, c) = (shape[1], shape[2], cfg.width);
    let ffn_dim = cfg.ffn_dim();

    for idx in 0..cfg.depth {
        let tw_3c = net.reshape(net.slice(temp_weights, 0, idx, 1)?, [3, c])?;
        let taps_9f = net.reshape(net.slice(ffn_conv_taps, 0, idx, 1)?, [9, ffn_dim])?;
        let bias_1f = net.reshape(net.slice(ffn_conv_biases, 0, idx, 1)?, [1, ffn_dim])?;
        let cur = tokens;
        tokens = net.block(idx, "blocks", |blk| {
            let num_sub = cfg.block_sublayers(idx);
            let mod_all = blk
                .sub("modulation")
                .linear_bias("1", blk.silu(cond)?, 3 * num_sub * c)?;
            let shift = cfg.block_shift(idx) as isize;
            let working = if shift != 0 {
                roll_hw_net(blk, cur, -shift, -shift)?
            } else {
                cur
            };
            let mixed = steppe_block_mixing_forward(
                blk, working, mod_all, ones_bc, zeros_1c, tw_3c, cos_2d, sin_2d, cos_3d, sin_3d,
                cfg, idx, batch, t,
            )?;
            let restored = if shift != 0 {
                roll_hw_net(blk, mixed, shift, shift)?
            } else {
                mixed
            };
            steppe_block_ffn_core_forward(
                blk, restored, restored, mod_all, ones_bc, zeros_1f, taps_9f, bias_1f, cfg, batch,
                t, 0, h, 0, w,
            )
        })?;
    }

    steppe_head_forward(net, cfg, tokens, cond, ones_bc, batch, t)
}

// ============================================================================
// Graph Recorders & Single-Source-of-Truth Manifest Derivation (377 / 373)
// ============================================================================

/// Record [`steppe_conditioning_forward`] into an immutable [`OpGraph`].
pub fn record_steppe_conditioning_graph(
    cfg: &SteppeH3VideoConfig,
    has_hff: bool,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let mut descs = vec![
        ("sigma_sin", TensorDesc::contiguous(vec![1, cfg.frequency_dim], act_dtype)),
        (
            "hff_in",
            TensorDesc::contiguous(
                vec![1, if has_hff { cfg.frequency_dim } else { cfg.condition_dim }],
                act_dtype,
            ),
        ),
        ("mode_emb", TensorDesc::contiguous(vec![1, cfg.condition_dim], act_dtype)),
    ];
    if cfg.guided {
        descs.push((
            "guidance_sin",
            TensorDesc::contiguous(vec![1, cfg.frequency_dim], act_dtype),
        ));
    }
    Net::record(&descs, resolver, |net, ins| {
        let g = cfg.guided.then(|| ins[3]);
        steppe_conditioning_forward(net, cfg, ins[0], ins[1], ins[2], g, has_hff, act_dtype)
    })
}

/// Record [`steppe_source_backbone_forward`] into an immutable [`OpGraph`].
pub fn record_steppe_source_backbone_graph(
    cfg: &SteppeH3VideoConfig,
    chunk_n: usize,
    h_src: usize,
    w_src: usize,
    spatial: bool,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "src",
        TensorDesc::new(vec![chunk_n, cfg.in_channels, h_src, w_src], act_dtype, Layout::Nchw),
    )];
    Net::record(&descs, resolver, |net, ins| {
        steppe_source_backbone_forward(net, cfg, ins[0], spatial)
    })
}

/// Record [`steppe_source_head_forward`] into an immutable [`OpGraph`].
pub fn record_steppe_source_head_graph(
    cfg: &SteppeH3VideoConfig,
    chunk_n: usize,
    h_t: usize,
    w_t: usize,
    temporal: bool,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let mut descs = vec![(
        "blended",
        TensorDesc::new(vec![chunk_n, cfg.width, h_t, w_t], act_dtype, Layout::Nchw),
    )];
    if temporal {
        descs.push((
            "pair",
            TensorDesc::new(vec![chunk_n, cfg.width * 2, h_t, w_t], act_dtype, Layout::Nchw),
        ));
    }
    Net::record(&descs, resolver, |net, ins| {
        let pair = temporal.then(|| ins[1]);
        steppe_source_head_forward(net, cfg, ins[0], pair)
    })
}

/// Record [`steppe_stem_forward`] into an immutable [`OpGraph`].
pub fn record_steppe_stem_graph(
    cfg: &SteppeH3VideoConfig,
    bt: usize,
    h: usize,
    w: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        (
            "stacked",
            TensorDesc::new(vec![bt, cfg.in_channels * 2, h, w], act_dtype, Layout::Nchw),
        ),
        (
            "source_plus_phase",
            TensorDesc::new(vec![bt, cfg.width, h, w], act_dtype, Layout::Nchw),
        ),
    ];
    Net::record(&descs, resolver, |net, ins| {
        steppe_stem_forward(net, cfg, ins[0], ins[1])
    })
}

/// Record complete untiled [`steppe_blocks_and_head_forward`] into ONE immutable [`OpGraph`].
#[allow(clippy::too_many_arguments)]
pub fn record_steppe_blocks_and_head_graph(
    cfg: &SteppeH3VideoConfig,
    batch: usize,
    t: usize,
    h: usize,
    w: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let win_toks = cfg.window_size * cfg.window_size;
    let half_hd = cfg.head_dim / 2;
    let has_st = (0..cfg.depth).any(|i| cfg.is_spatiotemporal_block(i));
    let mut descs = vec![
        ("tokens", TensorDesc::contiguous(vec![batch * t, h, w, cfg.width], act_dtype)),
        ("cond", TensorDesc::contiguous(vec![batch, cfg.condition_dim], act_dtype)),
        ("ones_bc", TensorDesc::contiguous(vec![batch, cfg.width], act_dtype)),
        ("zeros_1c", TensorDesc::contiguous(vec![1, cfg.width], act_dtype)),
        ("zeros_1f", TensorDesc::contiguous(vec![1, cfg.ffn_dim()], act_dtype)),
        ("cos_2d", TensorDesc::contiguous(vec![win_toks, half_hd], DType::F32)),
        ("sin_2d", TensorDesc::contiguous(vec![win_toks, half_hd], DType::F32)),
        ("temp_weights", TensorDesc::contiguous(vec![cfg.depth, 3, cfg.width], act_dtype)),
        ("ffn_conv_taps", TensorDesc::contiguous(vec![cfg.depth, 9, cfg.ffn_dim()], act_dtype)),
        ("ffn_conv_biases", TensorDesc::contiguous(vec![cfg.depth, cfg.ffn_dim()], act_dtype)),
    ];
    if has_st {
        descs.push(("cos_3d", TensorDesc::contiguous(vec![t * win_toks, half_hd], DType::F32)));
        descs.push(("sin_3d", TensorDesc::contiguous(vec![t * win_toks, half_hd], DType::F32)));
    }
    Net::record(&descs, resolver, |net, ins| {
        let (c3, s3) = if has_st {
            (Some(ins[10]), Some(ins[11]))
        } else {
            (None, None)
        };
        steppe_blocks_and_head_forward(
            net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], ins[6], c3, s3, ins[7],
            ins[8], ins[9], batch, t,
        )
    })
}

pub(crate) fn record_steppe_block_mod_graph(
    cfg: &SteppeH3VideoConfig,
    block_idx: usize,
    batch: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [("cond", TensorDesc::contiguous(vec![batch, cfg.condition_dim], act_dtype))];
    Net::record(&descs, resolver, |net, ins| {
        net.block(block_idx, "blocks", |blk| {
            let num_sub = cfg.block_sublayers(block_idx);
            blk.sub("modulation")
                .linear_bias("1", blk.silu(ins[0])?, 3 * num_sub * cfg.width)
        })
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_steppe_block_mixing_graph(
    cfg: &SteppeH3VideoConfig,
    block_idx: usize,
    batch: usize,
    t: usize,
    th: usize,
    tw: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let win_toks = cfg.window_size * cfg.window_size;
    let half_hd = cfg.head_dim / 2;
    let is_st = cfg.is_spatiotemporal_block(block_idx);
    let mod_dim = 3 * cfg.block_sublayers(block_idx) * cfg.width;
    let mut descs = vec![
        ("tile", TensorDesc::contiguous(vec![batch * t, th, tw, cfg.width], act_dtype)),
        ("mod_all", TensorDesc::contiguous(vec![batch, mod_dim], act_dtype)),
        ("ones_bc", TensorDesc::contiguous(vec![batch, cfg.width], act_dtype)),
        ("zeros_1c", TensorDesc::contiguous(vec![1, cfg.width], act_dtype)),
        ("tw_3c", TensorDesc::contiguous(vec![3, cfg.width], act_dtype)),
        ("cos_2d", TensorDesc::contiguous(vec![win_toks, half_hd], DType::F32)),
        ("sin_2d", TensorDesc::contiguous(vec![win_toks, half_hd], DType::F32)),
    ];
    if is_st {
        descs.push(("cos_3d", TensorDesc::contiguous(vec![t * win_toks, half_hd], DType::F32)));
        descs.push(("sin_3d", TensorDesc::contiguous(vec![t * win_toks, half_hd], DType::F32)));
    }
    Net::record(&descs, resolver, |net, ins| {
        let (c3, s3) = if is_st {
            (Some(ins[7]), Some(ins[8]))
        } else {
            (None, None)
        };
        net.block(block_idx, "blocks", |blk| {
            steppe_block_mixing_forward(
                blk, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], ins[6], c3, s3, cfg,
                block_idx, batch, t,
            )
        })
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_steppe_block_ffn_graph(
    cfg: &SteppeH3VideoConfig,
    block_idx: usize,
    batch: usize,
    t: usize,
    halo_h: usize,
    halo_w: usize,
    crop_top: usize,
    core_h: usize,
    crop_left: usize,
    core_w: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let mod_dim = 3 * cfg.block_sublayers(block_idx) * cfg.width;
    let descs = [
        ("halo_in", TensorDesc::contiguous(vec![batch * t, halo_h, halo_w, cfg.width], act_dtype)),
        ("core_in", TensorDesc::contiguous(vec![batch * t, core_h, core_w, cfg.width], act_dtype)),
        ("mod_all", TensorDesc::contiguous(vec![batch, mod_dim], act_dtype)),
        ("ones_bc", TensorDesc::contiguous(vec![batch, cfg.width], act_dtype)),
        ("zeros_1f", TensorDesc::contiguous(vec![1, cfg.ffn_dim()], act_dtype)),
        ("taps_9f", TensorDesc::contiguous(vec![9, cfg.ffn_dim()], act_dtype)),
        ("bias_1f", TensorDesc::contiguous(vec![1, cfg.ffn_dim()], act_dtype)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        net.block(block_idx, "blocks", |blk| {
            steppe_block_ffn_core_forward(
                blk, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], ins[6], cfg, batch, t,
                crop_top, core_h, crop_left, core_w,
            )
        })
    })
}

pub(crate) fn record_steppe_head_graph(
    cfg: &SteppeH3VideoConfig,
    batch: usize,
    t: usize,
    h: usize,
    w: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        ("tokens", TensorDesc::contiguous(vec![batch * t, h, w, cfg.width], act_dtype)),
        ("cond", TensorDesc::contiguous(vec![batch, cfg.condition_dim], act_dtype)),
        ("ones_bc", TensorDesc::contiguous(vec![batch, cfg.width], act_dtype)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        steppe_head_forward(net, cfg, ins[0], ins[1], ins[2], batch, t)
    })
}

struct ManifestProbeResolver;
impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }
    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

/// Derive the exact `(key, shape, dtype)` tensor list (`377` tensors for 4-step, `373` for base)
/// directly from our single-source-of-truth `strassen::author::Net` recordings.
pub fn derive_steppe_manifest_from_author_forward(
    cfg: &SteppeH3VideoConfig,
) -> Result<Vec<(String, Vec<usize>, DType)>> {
    cfg.validate()?;
    let win = cfg.window_size;
    let probe = ManifestProbeResolver;
    let g_cond = record_steppe_conditioning_graph(cfg, true, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_src_b = record_steppe_source_backbone_graph(cfg, 1, win / 2, win / 2, true, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_src_h = record_steppe_source_head_graph(cfg, 1, win, win, true, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_stem = record_steppe_stem_graph(cfg, 1, win, win, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_body = record_steppe_blocks_and_head_graph(cfg, 1, 1, win, win, DType::Bf16, &probe)
        .map_err(map_author_err)?;

    let mut entries: Vec<(String, Vec<usize>, DType)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut record = |key: &str, shape: Vec<usize>, dtype: DType| {
        if seen.insert(key.to_owned()) {
            entries.push((key.to_owned(), shape, dtype));
        }
    };

    for graph in [&g_cond, &g_src_b, &g_src_h, &g_stem, &g_body] {
        for node in &graph.nodes {
            match &node.op {
                OpKind::Linear {
                    in_features,
                    out_features,
                    weight,
                    bias,
                } => {
                    record(&weight.key, vec![*out_features, *in_features], DType::Bf16);
                    if let Some(b) = bias {
                        record(&b.key, vec![*out_features], DType::Bf16);
                    }
                }
                OpKind::Conv2d {
                    in_channels,
                    out_channels,
                    kernel,
                    groups,
                    weight,
                    bias,
                    ..
                } => {
                    record(
                        &weight.key,
                        vec![*out_channels, in_channels / groups, kernel[0], kernel[1]],
                        DType::Bf16,
                    );
                    if let Some(b) = bias {
                        record(&b.key, vec![*out_channels], DType::Bf16);
                    }
                }
                OpKind::GroupNorm { weight, bias, .. } => {
                    let ch = graph
                        .value_desc(node.inputs[0])
                        .and_then(|d| d.shape.get(1).copied())
                        .unwrap_or(0);
                    if let Some(w) = weight {
                        record(&w.key, vec![ch], DType::Bf16);
                    }
                    if let Some(b) = bias {
                        record(&b.key, vec![ch], DType::Bf16);
                    }
                }
                OpKind::QkNormRope {
                    head_dim,
                    q_weight,
                    k_weight,
                    ..
                } => {
                    record(&q_weight.key, vec![*head_dim], DType::Bf16);
                    record(&k_weight.key, vec![*head_dim], DType::Bf16);
                }
                _ => {}
            }
        }
    }

    // Host-gathered lookup tables, per-block temporal & depthwise-FFN kernels, and FP32 residual stats.
    record("conditioning.null_hff", vec![cfg.condition_dim], DType::Bf16);
    record(
        "conditioning.mode_embedding.weight",
        vec![STEPPE_NUM_MODES, cfg.condition_dim],
        DType::Bf16,
    );
    record(
        "phase_embedding.weight",
        vec![STEPPE_NUM_PHASES, cfg.width],
        DType::Bf16,
    );
    for i in 0..cfg.depth {
        record(&format!("blocks.{i}.temporal.weight"), vec![3, cfg.width], DType::Bf16);
        record(
            &format!("blocks.{i}.feed_forward_conv.weight"),
            vec![cfg.ffn_dim(), 1, 3, 3],
            DType::Bf16,
        );
        record(
            &format!("blocks.{i}.feed_forward_conv.bias"),
            vec![cfg.ffn_dim()],
            DType::Bf16,
        );
    }
    record("residual_mean", vec![STEPPE_NUM_MODES, cfg.in_channels], DType::F32);
    record("residual_std", vec![STEPPE_NUM_MODES, cfg.in_channels], DType::F32);

    Ok(entries)
}

// ============================================================================
// Unified `SteppeWeightSource` & `SteppeH3VideoTransformer`
// ============================================================================

#[derive(Debug, Clone)]
enum StoredWeightBytes {
    Bf16(Vec<u8>),
    F32(Vec<u8>),
}

impl StoredWeightBytes {
    fn as_dtype_bytes(&self, target: DType) -> std::result::Result<Vec<u8>, ExecError> {
        match (self, target) {
            (Self::Bf16(b), DType::Bf16) | (Self::F32(b), DType::F32) => Ok(b.clone()),
            (Self::Bf16(b), DType::F32) => {
                let vals = decode_f32_slice(b, DType::Bf16).map_err(|e| ExecError::Backend {
                    context: "steppe weight bf16->f32".to_owned(),
                    detail: e.to_string(),
                })?;
                encode_f32_slice(&vals, DType::F32).map_err(|e| ExecError::Backend {
                    context: "steppe weight encode f32".to_owned(),
                    detail: e.to_string(),
                })
            }
            (Self::F32(b), DType::Bf16) => {
                let vals = decode_f32_slice(b, DType::F32).map_err(|e| ExecError::Backend {
                    context: "steppe weight f32->bf16".to_owned(),
                    detail: e.to_string(),
                })?;
                encode_f32_slice(&vals, DType::Bf16).map_err(|e| ExecError::Backend {
                    context: "steppe weight encode bf16".to_owned(),
                    detail: e.to_string(),
                })
            }
            (_, other) => Err(ExecError::Backend {
                context: "steppe weight dtype".to_owned(),
                detail: format!("unsupported Steppe target dtype {other}"),
            }),
        }
    }
}

/// Weight byte source backing `CudaExecBackend` for `Steppe-H3-Video` (supports both live
/// TensorFS checkpoints and deterministic in-memory / synthetic maps).
#[derive(Debug)]
pub struct SteppeWeightSource {
    weights: BTreeMap<String, StoredWeightBytes>,
    target_dtype: DType,
}

impl SteppeWeightSource {
    pub(crate) fn for_dtype(&self, target_dtype: DType) -> Arc<Self> {
        Arc::new(Self {
            weights: self.weights.clone(),
            target_dtype,
        })
    }
}

impl WeightByteSource for SteppeWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let entry = self
            .weights
            .get(key)
            .ok_or_else(|| ExecError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })?;
        entry.as_dtype_bytes(self.target_dtype)
    }
}

/// Small host-gathered Steppe embeddings and per-block depthwise kernel tables.
#[derive(Debug, Clone)]
pub(crate) struct SteppeHostParams {
    pub(crate) null_hff: Vec<f32>,
    pub(crate) mode_embedding: Vec<f32>,
    pub(crate) phase_embedding: Vec<f32>,
    /// Stacked `[depth, 3, width]` temporal 3-tap weights.
    pub(crate) temporal_weights: Vec<f32>,
    /// Stacked `[depth, 9, ffn_dim]` transposed from checkpoint `[ffn_dim, 1, 3, 3]`.
    pub(crate) ffn_conv_taps: Vec<f32>,
    /// Stacked `[depth, ffn_dim]` depthwise FFN biases.
    pub(crate) ffn_conv_biases: Vec<f32>,
}

/// Complete 259.9M `Steppe-H3-Video` shifted-window DiT upscaler on `strassen::author`.
#[derive(Debug, Clone)]
pub struct SteppeH3VideoTransformer {
    config: SteppeH3VideoConfig,
    shapes: BTreeMap<String, Vec<usize>>,
    source: Arc<SteppeWeightSource>,
    host_params: SteppeHostParams,
    residual_stats: SteppeResidualStats,
}

fn synthetic_steppe_values(key: &str, t_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    if key == "residual_mean" {
        return vec![0.0_f32; numel];
    }
    if key == "residual_std" {
        return vec![1.0_f32; numel];
    }
    let is_norm = (key.ends_with(".query_norm.weight")
        || key.ends_with(".key_norm.weight")
        || key.ends_with(".norm_first.weight")
        || key.ends_with(".norm_second.weight")
        || key.ends_with(".upsample_norm.weight"))
        && !key.contains("modulation");
    (0..numel)
        .map(|i| {
            if is_norm {
                1.0 + (((seed as usize + t_idx * 17 + i * 7) % 19) as f32 - 9.0) * 0.01
            } else {
                let h = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add((t_idx as u64 + 1).wrapping_mul(1442695040888963407))
                    .wrapping_add((i as u64).wrapping_mul(2654435761));
                (((h >> 16) % 199) as f32 - 99.0) * 0.0025
            }
        })
        .collect()
}

fn transpose_depthwise_3x3_to_9f(raw_f133: &[f32], ffn_dim: usize) -> Vec<f32> {
    let mut taps = vec![0.0_f32; 9 * ffn_dim];
    for f in 0..ffn_dim {
        for k in 0..9 {
            taps[k * ffn_dim + f] = raw_f133[f * 9 + k];
        }
    }
    taps
}

impl SteppeH3VideoTransformer {
    /// Load every weight tensor in exact checkpoint key alignment (`377` tensors for `4step`,
    /// `373` tensors for `base`) from a `WeightLoader` (supports live TensorFS checkpoints,
    /// host byte maps, synthetic loaders, and dry-run manifest recording with zero GPU allocs).
    pub fn load(config: SteppeH3VideoConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let manifest = derive_steppe_manifest_from_author_forward(&config)?;

        // Register every declared tensor onto `loader` so `WeightLoader::manifest()` produces
        // the exact 377/373 tensor inventory and checkpoint loaders validate all required keys.
        let mut registered = Vec::with_capacity(manifest.len());
        let mut keys = Vec::with_capacity(manifest.len());
        for (key, shape, dtype) in &manifest {
            let wt = loader.tensor_dtype(key, shape.as_slice(), *dtype)?;
            keys.push(key.clone());
            registered.push(wt);
        }

        // Parallel live checkpoint read when `loader` wraps a live TensorFS `Checkpoint`;
        // otherwise use host-mapped bytes or deterministic synthetic values.
        let batch_f32 = loader.read_checkpoint_weights_f32_batch(&keys);
        let synth_seed = loader.synthetic_seed();

        let mut f32_map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for (idx, ((key, shape, _dtype), wt)) in manifest.iter().zip(registered.iter()).enumerate() {
            let numel: usize = shape.iter().product();
            let vals = if let Some(ref batch) = batch_f32 {
                batch[idx].clone()
            } else if let Some(host_vals) = wt.host_f32() {
                Some(host_vals)
            } else {
                synth_seed.map(|seed| synthetic_steppe_values(key, idx, numel, seed))
            };
            if let Some(v) = vals {
                f32_map.insert(key.clone(), v);
            }
        }

        Self::from_f32_map(config, manifest, f32_map)
    }

    /// Load directly from a TensorFS `cozytensors/1` [`Checkpoint`] component (`"upscaler"` /
    /// `"transformer"` / `"latent_upscaler"`).
    pub fn from_checkpoint(checkpoint: &Checkpoint, component: &str) -> Result<Self> {
        let comp = checkpoint
            .component(component)
            .map_err(|e| SteppeH3VideoError::Config(format!("missing component `{component}`: {e}")))?;
        let config = SteppeH3VideoConfig::from_component(comp)?;
        let manifest = derive_steppe_manifest_from_author_forward(&config)?;

        let mut dtypes: BTreeMap<String, CozyDtype> = BTreeMap::new();
        for t in &comp.tensors {
            dtypes.insert(t.key.clone(), t.dtype.clone());
        }
        let mut f32_map = BTreeMap::new();
        for (key, _shape, _dt) in &manifest {
            let raw = checkpoint.read(component, key).map_err(|e| {
                SteppeH3VideoError::Config(format!("failed reading `{component}/{key}`: {e}"))
            })?;
            let src_dt = match dtypes.get(key) {
                Some(CozyDtype::F32) => DType::F32,
                Some(CozyDtype::F16) => DType::Fp16,
                Some(CozyDtype::BF16) | None => DType::Bf16,
                Some(other) => {
                    return Err(SteppeH3VideoError::Config(format!(
                        "unsupported Steppe weight dtype {other:?} for `{key}`"
                    )));
                }
            };
            let vals = decode_f32_slice(&raw, src_dt).map_err(map_author_err)?;
            f32_map.insert(key.clone(), vals);
        }

        Self::from_f32_map(config, manifest, f32_map)
    }

    /// Construct a deterministic synthetic [`SteppeH3VideoTransformer`] for fast offline tests.
    pub fn synthetic(config: SteppeH3VideoConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let manifest = derive_steppe_manifest_from_author_forward(&config)?;
        let mut f32_map = BTreeMap::new();
        for (idx, (key, shape, _)) in manifest.iter().enumerate() {
            let numel: usize = shape.iter().product();
            f32_map.insert(key.clone(), synthetic_steppe_values(key, idx, numel, seed));
        }
        Self::from_f32_map(config, manifest, f32_map)
    }

    fn from_f32_map(
        config: SteppeH3VideoConfig,
        manifest: Vec<(String, Vec<usize>, DType)>,
        mut f32_map: BTreeMap<String, Vec<f32>>,
    ) -> Result<Self> {
        let mut shapes = BTreeMap::new();
        let mut stored = BTreeMap::new();

        let take_or_zeros = |map: &mut BTreeMap<String, Vec<f32>>, key: &str, len: usize, fill: f32| -> Vec<f32> {
            map.remove(key).unwrap_or_else(|| vec![fill; len])
        };

        let residual_mean = take_or_zeros(
            &mut f32_map,
            "residual_mean",
            STEPPE_NUM_MODES * config.in_channels,
            0.0,
        );
        let residual_std = take_or_zeros(
            &mut f32_map,
            "residual_std",
            STEPPE_NUM_MODES * config.in_channels,
            1.0,
        );
        let null_hff = take_or_zeros(&mut f32_map, "conditioning.null_hff", config.condition_dim, 0.0);
        let mode_embedding = take_or_zeros(
            &mut f32_map,
            "conditioning.mode_embedding.weight",
            STEPPE_NUM_MODES * config.condition_dim,
            0.0,
        );
        let phase_embedding = take_or_zeros(
            &mut f32_map,
            "phase_embedding.weight",
            STEPPE_NUM_PHASES * config.width,
            0.0,
        );

        let mut temporal_weights = Vec::with_capacity(config.depth * 3 * config.width);
        let mut ffn_conv_taps = Vec::with_capacity(config.depth * 9 * config.ffn_dim());
        let mut ffn_conv_biases = Vec::with_capacity(config.depth * config.ffn_dim());
        for i in 0..config.depth {
            let tw = take_or_zeros(
                &mut f32_map,
                &format!("blocks.{i}.temporal.weight"),
                3 * config.width,
                0.0,
            );
            temporal_weights.extend_from_slice(&tw);
            let fw = take_or_zeros(
                &mut f32_map,
                &format!("blocks.{i}.feed_forward_conv.weight"),
                config.ffn_dim() * 9,
                0.0,
            );
            ffn_conv_taps.extend_from_slice(&transpose_depthwise_3x3_to_9f(&fw, config.ffn_dim()));
            let fb = take_or_zeros(
                &mut f32_map,
                &format!("blocks.{i}.feed_forward_conv.bias"),
                config.ffn_dim(),
                0.0,
            );
            ffn_conv_biases.extend_from_slice(&fb);
        }

        for (key, shape, dtype) in manifest {
            shapes.insert(key.clone(), shape);
            if let Some(vals) = f32_map.remove(&key) {
                let bytes = match dtype {
                    DType::F32 => StoredWeightBytes::F32(
                        encode_f32_slice(&vals, DType::F32).map_err(map_author_err)?,
                    ),
                    _ => StoredWeightBytes::Bf16(
                        encode_f32_slice(&vals, DType::Bf16).map_err(map_author_err)?,
                    ),
                };
                stored.insert(key, bytes);
            }
        }

        Ok(Self {
            config: config.clone(),
            shapes,
            source: Arc::new(SteppeWeightSource {
                weights: stored,
                target_dtype: DType::Bf16,
            }),
            host_params: SteppeHostParams {
                null_hff,
                mode_embedding,
                phase_embedding,
                temporal_weights,
                ffn_conv_taps,
                ffn_conv_biases,
            },
            residual_stats: SteppeResidualStats {
                in_channels: config.in_channels,
                mean: residual_mean,
                std: residual_std,
            },
        })
    }

    #[inline]
    pub fn config(&self) -> &SteppeH3VideoConfig {
        &self.config
    }

    /// Borrow FP32 `residual_mean` and `residual_std` buffers (`[3, in_channels]`).
    #[inline]
    pub fn residual_stats(&self) -> &SteppeResidualStats {
        &self.residual_stats
    }

    pub(crate) fn host_params(&self) -> &SteppeHostParams {
        &self.host_params
    }

    pub(crate) fn weight_source_for_dtype(&self, target_dtype: DType) -> Arc<SteppeWeightSource> {
        self.source.for_dtype(target_dtype)
    }

    /// Build a [`MemoryWeightResolver`] matching `act_dtype` for recording Steppe graphs.
    pub fn build_resolver(&self, act_dtype: DType) -> Result<MemoryWeightResolver> {
        let encoding = encoding_for_dtype(act_dtype)?;
        let mut resolver = MemoryWeightResolver::new();
        for (key, shape) in &self.shapes {
            resolver
                .insert_shaped(WeightSlot::DEFAULT, key, shape.clone(), encoding)
                .map_err(map_author_err)?;
        }
        Ok(resolver)
    }
}

pub(crate) fn encoding_for_dtype(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        other => Err(SteppeH3VideoError::Config(format!(
            "unsupported Steppe activation/weight dtype {other}"
        ))),
    }
}

pub(crate) fn default_hw_budget(
    engine: &Engine,
    usable_hint: Option<u64>,
    vram_cap_bytes: Option<u64>,
) -> HardwareBudget {
    let usable_vram_bytes = usable_hint
        .or_else(|| engine.mem_info().map(|(_, total)| total))
        .unwrap_or(DEFAULT_FALLBACK_VRAM_BYTES);
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: 4,
        block_compute_ms_hint: 5.0,
    }
}

pub(crate) fn execute_plan_with_stepdown(
    backend: &mut CudaExecBackend,
    graph: &OpGraph,
    ladder: &PlanLadder,
    inputs: &BTreeMap<ValId, Vec<u8>>,
    allow_graph_capture: bool,
) -> std::result::Result<(ExecOutput, StepDownReceipt), ExecError> {
    if allow_graph_capture
        && backend.config().enable_cuda_graphs
        && backend.engine().is_cuda()
        && let Some(primary) = ladder.plans.first()
        && primary.residency_mode == ResidencyMode::FullResident
    {
        match backend.execute_plan_with_graph_capture(graph, primary, inputs) {
            Ok(out) => {
                return Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                ));
            }
            Err(ExecError::OutOfMemory { .. }) if ladder.plans.len() > 1 => {
                backend.drain_and_release_ephemeral();
                let remaining = PlanLadder {
                    graph_fingerprint: ladder.graph_fingerprint,
                    min_floor_bytes: ladder.min_floor_bytes,
                    effective_cap_bytes: ladder.effective_cap_bytes,
                    plans: ladder.plans[1..].to_vec(),
                };
                let (out, mut receipt) = OomStepDownRunner::run(graph, &remaining, backend, inputs)?;
                receipt.winning_tier_index += 1;
                receipt.step_downs += 1;
                return Ok((out, receipt));
            }
            Err(err) => return Err(err),
        }
    }
    OomStepDownRunner::run(graph, ladder, backend, inputs)
}

pub(crate) fn map_author_err(err: AuthorError) -> SteppeH3VideoError {
    match err {
        AuthorError::Cancelled => SteppeH3VideoError::Strassen(strassen::Error::Cancelled),
        AuthorError::Strassen(e) => SteppeH3VideoError::Strassen(e),
        other => SteppeH3VideoError::Config(other.to_string()),
    }
}

pub(crate) fn map_plan_err(err: PlanError) -> SteppeH3VideoError {
    match err {
        PlanError::InfeasibleFloor { .. } => {
            SteppeH3VideoError::Strassen(strassen::Error::OutOfMemory(err.to_string()))
        }
        other => SteppeH3VideoError::Strassen(strassen::Error::Schedule(other.to_string())),
    }
}

pub(crate) fn map_exec_err(err: ExecError) -> SteppeH3VideoError {
    match err {
        ExecError::OutOfMemory {
            location,
            requested_bytes,
            available_bytes,
        } => SteppeH3VideoError::Strassen(strassen::Error::OutOfMemory(format!(
            "{location}: requested {requested_bytes} B > available {available_bytes} B"
        ))),
        ExecError::LadderExhausted { last_error, .. } => {
            SteppeH3VideoError::Strassen(strassen::Error::OutOfMemory(last_error))
        }
        other => SteppeH3VideoError::Strassen(strassen::Error::Kernel(other.to_string())),
    }
}
