//! Default **`PixelUMM`** 36-layer Qwen3-8B 1-step DMD2 pixel decoder
//! (`DecoderKind::PixelUmm`, `#![forbid(unsafe_code)]`).
//!
//! # Upstream Provenance & Licensing
//! Upstream `nv-tlabs/PixelUMM` decoder **code** is Apache 2.0, while fine-tuned PixelUMM
//! weights (`tencent/Hy-Nomas/VAE/PixelUMM_FT*`, `tencent/Hy-Nomas-Diffusers/decoder`) carry
//! NVIDIA One-Way Noncommercial terms. Matching upstream `tencent/Hy-Nomas`, Hy-Nomas defaults
//! to `PixelUMM` (`DecoderKind::PixelUmm`) and keeps Apache/MIT [`crate::dcae_v::DcaeVDecoder`]
//! available as an explicit option (`DecoderKind::DcAeV`).
//!
//! ## Exact Architecture (`476` tensors canonical)
//! - Tubelet patchify: `TUBELET = (4, 16, 16)`, `TUBE_DIM = 4 * 16 * 16 * 3 = 3072`.
//!   Each DC-AE-V latent cell `(4, 32, 32)` maps to `1 × 2 × 2` tubelets (`cond_proj: 32 -> 4*D`).
//! - Token fusion: `tokens = embed(patchify(x_t)) + cond_proj(latent)` (**no timestep input**;
//!   noise level is inferred directly from `x_t`!).
//! - 36 Qwen3-8B transformer layers (`hidden=4096, intermediate=12288 SwiGLU, 32Q/8KV GQA,
//!   head_dim=128, RMSNorm eps=1e-6`):
//!   - **Split FP32 QK-Norm:** `q_norm_t (64)` on `q[..., :64]` + `q_norm_hw (64)` on `q[..., 64:]`
//!     (and `k_norm_t` / `k_norm_hw`), strictly computed in **FP32**.
//!   - **SenseNova split-half 3D MRoPE:** sections `(64, 32, 32)` (`[T | H | W]`),
//!     `rope_theta_t = 1_000_000.0`, `rope_theta_hw = 10_000.0`, split-half `_rotate_half` within
//!     each section in FP32, then cast back to BF16/model dtype.
//!   - **`3×3` sliding-tile spatial local attention (ZERO `row_bias` on CUDA!):**
//!     `local_attention_tile_pixels = 128` (`tile = 8` tokens). When the spatial token plane
//!     exceeds `3×3` tiles, each query tile `(th, tw)` gathers K/V exclusively from its clamped
//!     `3×3` neighboring spatial tiles `[ch-1..=ch+1] × [cw-1..=cw+1]` across all `T` frames and
//!     runs exact unmasked GQA `Attention::forward`!
//! - Output head: `final_norm -> head.norm -> head.linear (D -> TUBE_DIM) -> unpatchify`.
//! - DMD2 1-step (or multi-step) decode (`denoising_step_list = [0.999, 0.866, 0.634, 0.342]`)
//!   with `temporal_window_latents = 10`, `temporal_overlap_latents = 5`, cosine overlap blend
//!   `w(i) = 0.5 - 0.5 * cos(pi * i / (overlap + 1))`.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{self, Attention, AttnSpec, Linear, RMSNorm, RopeLayout, RopeTable};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};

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
            local_attention_tile_pixels: 4, // tile = 2 tokens so >= 4 tiles triggers 3x3 local attn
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

/// Patchify RGB video `[B, 3, T, H, W]` into `[B, (T/pT)*(H/pH)*(W/pW), pT*pH*pW*3]`
/// (token order `T, H, W`; tubelet values `(pt, ph, pw, 3)`, max rank <= 6).
pub fn pixelumm_patchify(
    ctx: &StepCtx,
    video: &Tensor,
    tubelet: (usize, usize, usize),
) -> Result<Tensor> {
    let (b, c, t, h, w) = (
        video.dim(0)?,
        video.dim(1)?,
        video.dim(2)?,
        video.dim(3)?,
        video.dim(4)?,
    );
    let (pt, ph, pw) = tubelet;
    if c != 3 || !t.is_multiple_of(pt) || !h.is_multiple_of(ph) || !w.is_multiple_of(pw) {
        return Err(Error::Config(format!(
            "pixelumm_patchify expects [B, 3, T, H, W] divisible by {tubelet:?}, got {:?}",
            video.shape()
        )));
    }
    let nt = t / pt;
    let nh = h / ph;
    let nw = w / pw;
    let tube_dim = pt * ph * pw * 3;
    // Stage 1 (rank 6): [B, 3, nt, pt, H, W] -> [B, nt, H, W, pt, 3]
    let s1 = video
        .contiguous(ctx)?
        .view([b, 3, nt, pt, h, w])?
        .permute(&[0, 2, 4, 5, 3, 1])?
        .contiguous(ctx)?;
    // Stage 2 (rank 6): [B*nt, nh, ph, nw, pw, pt*3] -> [B*nt, nh, nw, ph, pw, pt*3]
    let s2 = s1
        .view([b * nt, nh, ph, nw, pw, pt * 3])?
        .permute(&[0, 1, 3, 2, 4, 5])?
        .contiguous(ctx)?;
    // Stage 3 (rank 4): [B*nt*nh*nw, ph*pw, pt, 3] -> [B*nt*nh*nw, pt, ph*pw, 3]
    s2.view([b * nt * nh * nw, ph * pw, pt, 3])?
        .permute(&[0, 2, 1, 3])?
        .contiguous(ctx)?
        .view([b, nt * nh * nw, tube_dim])
}

/// Unpatchify `[B, nt*nh*nw, pT*pH*pW*3]` back into RGB video `[B, 3, nt*pT, nh*pH, nw*pW]`
/// (exact inverse of [`pixelumm_patchify`], max rank <= 6).
pub fn pixelumm_unpatchify(
    ctx: &StepCtx,
    tokens: &Tensor,
    grid: (usize, usize, usize),
    tubelet: (usize, usize, usize),
) -> Result<Tensor> {
    let (b, count, dim) = (tokens.dim(0)?, tokens.dim(1)?, tokens.dim(2)?);
    let (nt, nh, nw) = grid;
    let (pt, ph, pw) = tubelet;
    let tube_dim = pt * ph * pw * 3;
    if count != nt * nh * nw || dim != tube_dim {
        return Err(Error::Config(format!(
            "pixelumm_unpatchify shape {:?} does not match grid {grid:?} & tube_dim {tube_dim}",
            tokens.shape()
        )));
    }
    // Stage 1 (rank 4): [B*nt*nh*nw, pt, ph*pw, 3] -> [B*nt*nh*nw, ph*pw, pt, 3]
    let s1 = tokens
        .contiguous(ctx)?
        .view([b * nt * nh * nw, pt, ph * pw, 3])?
        .permute(&[0, 2, 1, 3])?
        .contiguous(ctx)?;
    // Stage 2 (rank 6): [B*nt, nh, nw, ph, pw, pt*3] -> [B*nt, nh, ph, nw, pw, pt*3]
    let s2 = s1
        .view([b * nt, nh, nw, ph, pw, pt * 3])?
        .permute(&[0, 1, 3, 2, 4, 5])?
        .contiguous(ctx)?;
    // Stage 3 (rank 6): [B, nt, H, W, pt, 3] -> [B, 3, nt, pt, H, W] -> [B, 3, nt*pt, H, W]
    s2.view([b, nt, nh * ph, nw * pw, pt, 3])?
        .permute(&[0, 5, 1, 4, 2, 3])?
        .contiguous(ctx)?
        .view([b, 3, nt * pt, nh * ph, nw * pw])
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

/// Apply PixelUMM's split FP32 QK-norm (`norm_t` on `[:half]` + `norm_hw` on `[half:]`)
/// followed by SenseNova split-half 3D MRoPE `(dt, dh, dw)` strictly in FP32!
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

                // 1. Split FP32 RMSNorm: [:half_d] with norm_t, [half_d:] with norm_hw.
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

                // 2. Per-section split-half MRoPE in FP32.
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

/// Device-resident 3-axis SenseNova split-half 3D MRoPE tables (`[T | H | W]`), built once per
/// `PixelUmmDecoder::forward_window` and reused across all 36 layers with zero host syncs.
struct PixelUmmMropeTables {
    rope_t: Option<RopeTable>,
    rope_h: Option<RopeTable>,
    rope_w: Option<RopeTable>,
    sections: (usize, usize, usize),
}

impl PixelUmmMropeTables {
    fn from_host_tables(
        ctx: &StepCtx,
        seq_len: usize,
        mrope_cos: &[f32],
        mrope_sin: &[f32],
        sections: (usize, usize, usize),
    ) -> Result<Self> {
        let (dt, dh, dw) = sections;
        let head_dim = dt + dh + dw;
        let build_axis = |off: usize, sec_d: usize| -> Result<Option<RopeTable>> {
            if sec_d == 0 {
                return Ok(None);
            }
            let half = sec_d / 2;
            let mut cos_sec = Vec::with_capacity(seq_len * half);
            let mut sin_sec = Vec::with_capacity(seq_len * half);
            for s_idx in 0..seq_len {
                let base = s_idx * head_dim + off;
                cos_sec.extend_from_slice(&mrope_cos[base..base + half]);
                sin_sec.extend_from_slice(&mrope_sin[base..base + half]);
            }
            let cos_t = ctx.from_host_f32(&cos_sec, [seq_len, half])?;
            let sin_t = ctx.from_host_f32(&sin_sec, [seq_len, half])?;
            Ok(Some(RopeTable::from_cos_sin(
                cos_t,
                sin_t,
                sec_d,
                RopeLayout::SplitHalf,
            )?))
        };
        Ok(Self {
            rope_t: build_axis(0, dt)?,
            rope_h: build_axis(dt, dh)?,
            rope_w: build_axis(dt + dh, dw)?,
            sections,
        })
    }
}

/// Apply PixelUMM split FP32 RMSNorm (`[:half_d]` with `norm_t_w`, `[half_d:]` with `norm_hw_w`)
/// natively on device (CUDA & CPU) without host readbacks.
fn apply_split_fp32_rmsnorm(
    ctx: &StepCtx,
    x_4d_f32: &Tensor,
    norm_t_w: &WeightTensor,
    norm_hw_w: &WeightTensor,
    eps: f32,
) -> Result<Tensor> {
    let (b, seq_len, heads, head_dim) = (
        x_4d_f32.dim(0)?,
        x_4d_f32.dim(1)?,
        x_4d_f32.dim(2)?,
        x_4d_f32.dim(3)?,
    );
    let half_d = head_dim / 2;
    let rows = b * seq_len * heads;
    ctx.scoped_out([b, seq_len, heads, head_dim], DType::F32, |s, dst| {
        let rms = RMSNorm::no_affine(half_d, eps);

        let x_t = nn::contiguous(s, &x_4d_f32.narrow(3, 0, half_d)?)?;
        let n_t = rms.forward(s, &x_t)?;
        let wt_f32 = nn::to_dtype(s, norm_t_w.as_tensor(), DType::F32)?;
        let scaled_t = nn::mul_spatial_gate_nchw(
            s,
            &n_t.view([1, rows, 1, half_d])?,
            &wt_f32.view([1, 1, 1, half_d])?,
        )?
        .view([b, seq_len, heads, half_d])?;

        let x_hw = nn::contiguous(s, &x_4d_f32.narrow(3, half_d, half_d)?)?;
        let n_hw = rms.forward(s, &x_hw)?;
        let whw_f32 = nn::to_dtype(s, norm_hw_w.as_tensor(), DType::F32)?;
        let scaled_hw = nn::mul_spatial_gate_nchw(
            s,
            &n_hw.view([1, rows, 1, half_d])?,
            &whw_f32.view([1, 1, 1, half_d])?,
        )?
        .view([b, seq_len, heads, half_d])?;

        let combined = nn::cat(s, &[&scaled_t, &scaled_hw], 3)?;
        nn::copy_into(s, &combined, dst)
    })
}

/// Apply SenseNova per-section split-half 3D MRoPE `(dt, dh, dw)` in FP32 natively on device.
fn apply_sensenova_mrope_f32(
    ctx: &StepCtx,
    q_normed: &Tensor,
    k_normed: &Tensor,
    mrope: &PixelUmmMropeTables,
) -> Result<(Tensor, Tensor)> {
    let (dt, dh, dw) = mrope.sections;
    let specs = [
        (0usize, dt, mrope.rope_t.as_ref()),
        (dt, dh, mrope.rope_h.as_ref()),
        (dt + dh, dw, mrope.rope_w.as_ref()),
    ];
    let mut q_parts: Vec<Tensor> = Vec::with_capacity(3);
    let mut k_parts: Vec<Tensor> = Vec::with_capacity(3);
    for (off, sec_d, rope_opt) in specs {
        if sec_d == 0 {
            continue;
        }
        let mut qs = nn::contiguous(ctx, &q_normed.narrow(3, off, sec_d)?)?;
        let mut ks = nn::contiguous(ctx, &k_normed.narrow(3, off, sec_d)?)?;
        if let Some(rope) = rope_opt {
            rope.apply_qk_with_suffix_in_place(ctx, &mut qs, Some(&mut ks), 0)?;
        }
        q_parts.push(qs);
        k_parts.push(ks);
    }
    let q_refs: Vec<&Tensor> = q_parts.iter().collect();
    let k_refs: Vec<&Tensor> = k_parts.iter().collect();
    let q_rot = nn::cat(ctx, &q_refs, 3)?;
    let k_rot = nn::cat(ctx, &k_refs, 3)?;
    Ok((q_rot, k_rot))
}

/// Cosine blend weight for temporal overlap frame `i in 1..=overlap`:
/// `w(i) = 0.5 - 0.5 * cos(pi * i / (overlap + 1))`.
#[inline]
pub fn pixelumm_cosine_blend_weight(step_1based: usize, overlap: usize) -> f32 {
    let theta = std::f64::consts::PI * (step_1based as f64) / ((overlap + 1) as f64);
    (0.5 - 0.5 * theta.cos()) as f32
}

/// Pinned shared modules of `PixelUMMDecoder` (`8` tensors).
pub struct PixelUmmPinned {
    pub embed: Linear,
    pub cond_proj: Linear,
    pub final_norm: RMSNorm,
    pub head_norm: RMSNorm,
    pub head_linear: Linear,
}

/// One of the 36 Qwen3-8B `PixelUMM` transformer layers (`13` tensors).
#[derive(Debug, Clone)]
pub struct PixelUmmLayer {
    pub layer_idx: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_sections: (usize, usize, usize),
    pub input_norm: RMSNorm,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub q_norm_t: WeightTensor,
    pub q_norm_hw: WeightTensor,
    pub k_norm_t: WeightTensor,
    pub k_norm_hw: WeightTensor,
    pub post_attn_norm: RMSNorm,
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl PixelUmmLayer {
    fn load(loader: &WeightLoader, layer_idx: usize, cfg: &PixelUmmConfig) -> Result<Self> {
        let d = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let half_hd = cfg.head_dim / 2;
        let attn = loader.pp("attn");
        let mlp = loader.pp("mlp");
        Ok(Self {
            layer_idx,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_sections: cfg.rope_sections(),
            input_norm: loader.rms_norm("input_norm", d, cfg.rms_norm_eps)?,
            q_proj: attn.linear("q_proj", d, q_dim)?,
            k_proj: attn.linear_no_quant("k_proj", d, kv_dim)?,
            v_proj: attn.linear_no_quant("v_proj", d, kv_dim)?,
            o_proj: attn.linear("o_proj", q_dim, d)?,
            q_norm_t: attn.tensor("q_norm_t.weight", [half_hd])?,
            q_norm_hw: attn.tensor("q_norm_hw.weight", [half_hd])?,
            k_norm_t: attn.tensor("k_norm_t.weight", [half_hd])?,
            k_norm_hw: attn.tensor("k_norm_hw.weight", [half_hd])?,
            post_attn_norm: loader.rms_norm("post_attn_norm", d, cfg.rms_norm_eps)?,
            gate_proj: mlp.linear("gate_proj", d, ff)?,
            up_proj: mlp.linear("up_proj", d, ff)?,
            down_proj: mlp.linear("down_proj", ff, d)?,
        })
    }

    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        mrope: &PixelUmmMropeTables,
        tile_layout: &PixelUmmTileLayout,
    ) -> Result<()> {
        let (b, seq_len, _d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let dtype = x.dtype();
        let q_dim = self.num_heads * self.head_dim;

        // Scope 1: Attention sub-block (reclaims Q/K/V/attn/proj scratch before SwiGLU MLP!).
        ctx.scope(|s| {
            let h = self.input_norm.forward(s, x)?;
            let q_raw = self.q_proj.forward(s, &h)?;
            let k_raw = self.k_proj.forward(s, &h)?;
            let v_raw = self
                .v_proj
                .forward(s, &h)?
                .view([b, seq_len, self.num_kv_heads, self.head_dim])?;

            // Split FP32 QK-norm + SenseNova split-half 3D MRoPE on device -> cast to model dtype.
            let q_4d_f32 = nn::to_dtype(s, &q_raw, DType::F32)?
                .view([b, seq_len, self.num_heads, self.head_dim])?;
            let k_4d_f32 = nn::to_dtype(s, &k_raw, DType::F32)?
                .view([b, seq_len, self.num_kv_heads, self.head_dim])?;
            let q_normed = apply_split_fp32_rmsnorm(
                s,
                &q_4d_f32,
                &self.q_norm_t,
                &self.q_norm_hw,
                self.rms_norm_eps,
            )?;
            let k_normed = apply_split_fp32_rmsnorm(
                s,
                &k_4d_f32,
                &self.k_norm_t,
                &self.k_norm_hw,
                self.rms_norm_eps,
            )?;
            let (q_rot_f32, k_rot_f32) = apply_sensenova_mrope_f32(s, &q_normed, &k_normed, mrope)?;
            let q = nn::to_dtype(s, &q_rot_f32, dtype)?;
            let k = nn::to_dtype(s, &k_rot_f32, dtype)?;

            let attn = Attention::gqa(self.num_heads, self.num_kv_heads, self.head_dim)?;

            // Full GQA or exact 3×3 sliding-tile spatial local attention (ZERO row_bias, ZERO host sync!).
            let attn_out = if !tile_layout.use_local {
                attn.forward(
                    s,
                    &q,
                    &k,
                    &v_raw,
                    AttnSpec::new()
                        .with_layer(self.layer_idx)
                        .with_exact_layer(true),
                )?
                .view([b, seq_len, q_dim])?
            } else {
                let q_tok_stride = self.num_heads * self.head_dim;
                let kv_tok_stride = self.num_kv_heads * self.head_dim;
                let out_3d = s.alloc([b, seq_len, q_tok_stride], dtype)?;
                let q_3d = q.view([b, seq_len, q_tok_stride])?;
                let k_3d = k.view([b, seq_len, kv_tok_stride])?;
                let v_3d = nn::contiguous(s, &v_raw)?.view([b, seq_len, kv_tok_stride])?;

                for bi in 0..b {
                    let q_2d = q_3d.narrow(0, bi, 1)?.squeeze(0)?;
                    let k_2d = k_3d.narrow(0, bi, 1)?.squeeze(0)?;
                    let v_2d = v_3d.narrow(0, bi, 1)?.squeeze(0)?;
                    let mut out_2d = out_3d.narrow(0, bi, 1)?.squeeze(0)?;

                    for (tile_idx, q_indices) in tile_layout.tile_token_indices.iter().enumerate() {
                        let kv_indices = &tile_layout.neighborhood_token_indices[tile_idx];
                        let q_len = q_indices.len();
                        let kv_len = kv_indices.len();
                        if q_len == 0 || kv_len == 0 {
                            continue;
                        }
                        s.scope(|ts| {
                            let qt = nn::moe_gather_rows(ts, &q_2d, q_indices)?
                                .view([1, q_len, self.num_heads, self.head_dim])?;
                            let kt = nn::moe_gather_rows(ts, &k_2d, kv_indices)?
                                .view([1, kv_len, self.num_kv_heads, self.head_dim])?;
                            let vt = nn::moe_gather_rows(ts, &v_2d, kv_indices)?
                                .view([1, kv_len, self.num_kv_heads, self.head_dim])?;
                            let o_sub = attn
                                .forward(
                                    ts,
                                    &qt,
                                    &kt,
                                    &vt,
                                    AttnSpec::new()
                                        .with_layer(self.layer_idx)
                                        .with_exact_layer(true),
                                )?
                                .view([q_len, q_tok_stride])?;
                            nn::scatter_rows_in_place(ts, &mut out_2d, q_indices, &o_sub)
                        })?;
                    }
                }
                out_3d
            };

            let proj = self.o_proj.forward(s, &attn_out)?;
            nn::add_in_place(s, x, &proj)
        })?;

        // Scope 2: Post-attention RMSNorm + SwiGLU MLP (reclaims gate/up/swi/mlp_out immediately!).
        ctx.scope(|s| {
            let h2 = self.post_attn_norm.forward(s, x)?;
            let gate = self.gate_proj.forward(s, &h2)?;
            let up = self.up_proj.forward(s, &h2)?;
            let swi = nn::swiglu_split(s, &gate, &up)?;
            let mlp_out = self.down_proj.forward(s, &swi)?;
            nn::add_in_place(s, x, &mlp_out)
        })
    }
}

/// Default 36-layer Qwen3-8B `PixelUMM` 1-step DMD2 decoder (`476` tensors;
/// upstream weights carry NVIDIA One-Way Noncommercial terms).
pub struct PixelUmmDecoder {
    pub config: PixelUmmConfig,
    pub pinned: PinnedModule<PixelUmmPinned>,
    pub layers: StreamedBlocks<PixelUmmLayer>,
}

impl PixelUmmDecoder {
    /// Load (or dry-run manifest) all `476` canonical `decoder.*` tensors of `PixelUMMDecoder`.
    pub fn load(config: &PixelUmmConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let dec = loader.pp("decoder");
        let d = config.hidden_size;
        let tube_dim = config.tube_dim();
        let pinned = dec.pinned_group("pixelumm_pinned", |g| {
            Ok(PixelUmmPinned {
                embed: g.linear_bias_no_quant("embed", tube_dim, d)?,
                cond_proj: g.linear_bias_no_quant("cond_proj", config.latent_channels, 4 * d)?,
                final_norm: g.rms_norm("final_norm", d, config.rms_norm_eps)?,
                head_norm: g.rms_norm("head.norm", d, config.rms_norm_eps)?,
                head_linear: g.linear_bias_no_quant("head.linear", d, tube_dim)?,
            })
        })?;
        let layers = dec.streamed_blocks(
            config.num_layers,
            |i| format!("decoder.layers.{i}"),
            |i, g| PixelUmmLayer::load(&g.pp(format!("layers.{i}")), i, config),
        )?;
        Ok(Self {
            config: config.clone(),
            pinned,
            layers,
        })
    }

    /// Single PixelUMM network pass `forward(latent [B, C_lat, L, h, w], xt [B, 3, pT*L, 2*pH*h, 2*pW*w]) -> x0`.
    pub fn forward_window(&mut self, ctx: &mut StepCtx, latent: &Tensor, xt: &Tensor) -> Result<Tensor> {
        let (b, c_lat, nt, lh, lw) = (
            latent.dim(0)?,
            latent.dim(1)?,
            latent.dim(2)?,
            latent.dim(3)?,
            latent.dim(4)?,
        );
        if c_lat != self.config.latent_channels {
            return Err(Error::Config(format!(
                "PixelUmmDecoder latent channels {c_lat} != configured {}",
                self.config.latent_channels
            )));
        }
        let nh = lh * 2;
        let nw = lw * 2;
        let d = self.config.hidden_size;
        let grid = (nt, nh, nw);

        let sections = self.config.rope_sections();
        let (mrope_cos, mrope_sin) = compute_sensenova_mrope_tables(
            grid,
            sections,
            self.config.rope_theta_t,
            self.config.rope_theta_hw,
        );
        let mrope =
            PixelUmmMropeTables::from_host_tables(ctx, nt * nh * nw, &mrope_cos, &mrope_sin, sections)?;
        let tile_layout =
            PixelUmmTileLayout::build(grid, self.config.local_attention_tile_tokens());

        let dtype = xt.dtype();
        let (pt, ph, pw) = self.config.tubelet;

        // 1. Scoped prologue: patchify x_t -> embed + cond_proj(latent) expanded 2×2 in space.
        let mut tokens = self.pinned.with_pinned(ctx, |p| {
            ctx.scoped_out([b, nt * nh * nw, d], dtype, |s, out| {
                let patches = pixelumm_patchify(s, xt, self.config.tubelet)?;
                let mut emb = p.embed.forward(s, &patches)?;

                // latent: [B, C_lat, nt, lh, lw] -> [B, nt*lh*lw, C_lat] -> linear(4*D)
                // -> [B*nt, lh, lw, 2, 2, D] (rank 6) -> permute(0,1,3,2,4,5) -> [B, nt*nh*nw, D]
                let lat_last = latent
                    .permute(&[0, 2, 3, 4, 1])?
                    .contiguous(s)?
                    .view([b, nt * lh * lw, c_lat])?;
                let cond = p
                    .cond_proj
                    .forward(s, &lat_last)?
                    .view([b * nt, lh, lw, 2, 2, d])?
                    .permute(&[0, 1, 3, 2, 4, 5])?
                    .contiguous(s)?
                    .view([b, nt * nh * nw, d])?;
                nn::add_in_place(s, &mut emb, &cond)?;
                nn::copy_into(s, &emb, out)
            })
        })?;

        // 2. Stream all 36 Qwen3-8B layers (attention & MLP each run in separate `ctx.scope`s).
        let _plan_guard = ctx.engine().denoise_plan_guard();
        self.layers.for_each(ctx, None, |s, _idx, blk| {
            blk.forward_in_place(s, &mut tokens, &mrope, &tile_layout)
        })?;
        drop(_plan_guard);

        // 3. Scoped epilogue: final_norm -> head.norm -> head.linear -> unpatchify.
        self.pinned.with_pinned(ctx, |p| {
            ctx.scoped_out([b, 3, nt * pt, nh * ph, nw * pw], dtype, |s, out| {
                let h = p.final_norm.forward(s, &tokens)?;
                let h = p.head_norm.forward(s, &h)?;
                let out_patches = p.head_linear.forward(s, &h)?;
                let vid = pixelumm_unpatchify(s, &out_patches, grid, self.config.tubelet)?;
                nn::copy_into(s, &vid, out)
            })
        })
    }

    /// Full DMD2 decode with `temporal_window_latents = 10` / `temporal_overlap_latents = 5`
    /// cosine temporal windowing and deterministic per-latent-frame initial noise.
    pub fn decode(&mut self, ctx: &mut StepCtx, latents: &Tensor) -> Result<Tensor> {
        let (b, _, total_t, lh, lw) = (
            latents.dim(0)?,
            latents.dim(1)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        let (pt, ph, pw) = self.config.tubelet;
        let out_h = lh * 2 * ph;
        let out_w = lw * 2 * pw;
        let out_t = total_t * pt;
        let dtype = latents.dtype();

        let win = self.config.temporal_window_latents.max(1);
        let ov = self.config.temporal_overlap_latents.min(win.saturating_sub(1));
        let stride = (win - ov).max(1);

        if total_t <= win {
            return self.decode_dmd2_window(ctx, latents, 0);
        }

        // Mirror upstream `streaming.py::_window_starts(total_t, win, stride)`:
        // every window has exact full length `win` (`[tail, total_t)` for the final window)
        // so non-stride-multiple durations never invoke out-of-distribution short windows.
        let mut starts: Vec<usize> = (0..=total_t - win).step_by(stride).collect();
        let tail = total_t - win;
        if starts.last().copied() != Some(tail) {
            starts.push(tail);
        }

        let frame_elems = out_h * out_w;
        let mut out_buf = vec![0.0_f32; b * 3 * out_t * frame_elems];
        let mut written_frames = 0usize;

        for start in starts {
            let end = start + win;
            let win_vals = ctx.scope_mut(|s| {
                let sub_lat = latents.narrow(2, start, end - start)?.contiguous(s)?;
                let win_vid = self.decode_dmd2_window(s, &sub_lat, start)?;
                s.to_host_f32(&win_vid)
            })?;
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

        match dtype {
            DType::Bf16 => ctx.from_host_f32_as_bf16(&out_buf, [b, 3, out_t, out_h, out_w]),
            DType::F32 => ctx.from_host_f32(&out_buf, [b, 3, out_t, out_h, out_w]),
            other => {
                let t = ctx.from_host_f32(&out_buf, [b, 3, out_t, out_h, out_w])?;
                nn::to_dtype(ctx, &t, other)
            }
        }
    }

    fn decode_dmd2_window(
        &mut self,
        ctx: &mut StepCtx,
        latents: &Tensor,
        global_lat_start: usize,
    ) -> Result<Tensor> {
        let (b, _, nt, lh, lw) = (
            latents.dim(0)?,
            latents.dim(1)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        let (pt, ph, pw) = self.config.tubelet;
        let out_t = nt * pt;
        let out_h = lh * 2 * ph;
        let out_w = lw * 2 * pw;
        let dtype = latents.dtype();

        // Deterministic per-latent-frame Gaussian noise so overlapping windows match on shared frames.
        let noise = deterministic_window_noise(
            self.config.seed,
            global_lat_start,
            b,
            nt,
            pt,
            out_h,
            out_w,
        );
        let mut x_dev = ctx.from_host_f32(&noise, [b, 3, out_t, out_h, out_w])?;
        let steps = self
            .config
            .num_steps
            .max(1)
            .min(self.config.denoising_step_list.len().max(1));

        for step in 0..steps {
            if step + 1 == steps {
                let x_t = nn::to_dtype(ctx, &x_dev, dtype)?;
                return self.forward_window(ctx, latents, &x_t);
            }
            let t_cur = self.config.denoising_step_list[step].max(1e-6);
            let t_next = self.config.denoising_step_list[step + 1];
            let ratio = t_next / t_cur;
            ctx.scope_mut(|s| {
                let x_t = nn::to_dtype(s, &x_dev, dtype)?;
                let x0 = self.forward_window(s, latents, &x_t)?;
                let x0_f32 = nn::to_dtype(s, &x0, DType::F32)?;
                // x_next = x0 + ratio * (x - x0) = ratio * x + (1 - ratio) * x0.
                nn::scale_in_place(s, &mut x_dev, ratio)?;
                nn::euler_step_in_place(s, &mut x_dev, &x0_f32, 1.0 - ratio)
            })?;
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
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};

    use super::*;

    #[test]
    fn device_split_fp32_qk_norm_and_mrope_matches_cpu_ref() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
        let wl = WeightLoader::synthetic_on(engine, QuantLane::Bf16, 77);

        let grid = (2usize, 2usize, 2usize);
        let seq_len = grid.0 * grid.1 * grid.2;
        let sections = (16usize, 8usize, 8usize);
        let head_dim = sections.0 + sections.1 + sections.2;
        let half_d = head_dim / 2;
        let (b, nh, nkv) = (1usize, 4usize, 2usize);
        let eps = 1e-6_f32;

        let qnt = wl.tensor("q_norm_t.weight", [half_d]).unwrap();
        let qnhw = wl.tensor("q_norm_hw.weight", [half_d]).unwrap();
        let knt = wl.tensor("k_norm_t.weight", [half_d]).unwrap();
        let knhw = wl.tensor("k_norm_hw.weight", [half_d]).unwrap();

        let q_vals: Vec<f32> = (0..(b * seq_len * nh * head_dim))
            .map(|i| ((i as f32) * 0.19).sin())
            .collect();
        let k_vals: Vec<f32> = (0..(b * seq_len * nkv * head_dim))
            .map(|i| ((i as f32) * 0.27).cos())
            .collect();

        let (mrope_cos, mrope_sin) =
            compute_sensenova_mrope_tables(grid, sections, 1_000_000.0, 10_000.0);
        let mrope =
            PixelUmmMropeTables::from_host_tables(&ctx, seq_len, &mrope_cos, &mrope_sin, sections)
                .unwrap();

        let q_t = ctx.from_host_f32(&q_vals, [b, seq_len, nh, head_dim]).unwrap();
        let k_t = ctx.from_host_f32(&k_vals, [b, seq_len, nkv, head_dim]).unwrap();
        let q_normed = apply_split_fp32_rmsnorm(&ctx, &q_t, &qnt, &qnhw, eps).unwrap();
        let k_normed = apply_split_fp32_rmsnorm(&ctx, &k_t, &knt, &knhw, eps).unwrap();
        let (q_rot, k_rot) = apply_sensenova_mrope_f32(&ctx, &q_normed, &k_normed, &mrope).unwrap();
        let got_q = ctx.to_host_f32(&q_rot).unwrap();
        let got_k = ctx.to_host_f32(&k_rot).unwrap();

        let mut ref_q = q_vals;
        let mut ref_k = k_vals;
        apply_split_fp32_qk_norm_and_mrope_cpu_ref(
            &mut ref_q,
            b,
            seq_len,
            nh,
            head_dim,
            &ctx.to_host_f32(qnt.as_tensor()).unwrap(),
            &ctx.to_host_f32(qnhw.as_tensor()).unwrap(),
            eps,
            &mrope_cos,
            &mrope_sin,
            sections,
        );
        apply_split_fp32_qk_norm_and_mrope_cpu_ref(
            &mut ref_k,
            b,
            seq_len,
            nkv,
            head_dim,
            &ctx.to_host_f32(knt.as_tensor()).unwrap(),
            &ctx.to_host_f32(knhw.as_tensor()).unwrap(),
            eps,
            &mrope_cos,
            &mrope_sin,
            sections,
        );

        for (i, (&g, &r)) in got_q.iter().zip(ref_q.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-5, "Q mismatch at {i}: got {g} vs {r}");
        }
        for (i, (&g, &r)) in got_k.iter().zip(ref_k.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-5, "K mismatch at {i}: got {g} vs {r}");
        }
    }
}
