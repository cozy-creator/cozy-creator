//! Pure-Rust Strassen `v1::nn` implementation of `SteppeH3VideoTransformer`
//! (`H3VideoMultistepStudentTransformer` / `H3VideoUpscalerTransformer`).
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
//! - Exact block-level spatial tiling (`SpatialTilingConfig`) with 1-pixel FFN depthwise-conv halo
//!   and `StepGraph` CUDA graph capture support.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::v1::graph::{GraphKey, StepGraph, geometry_hash};
use strassen::nn::{
    Attention, AttnSpec, Conv2d, Conv2dConfig, GroupNorm, LayerNorm, Linear, RMSNorm, RopeLayout,
    RopeTable, UlyssesMode, add_in_place, broadcast_channel_add_in_place, cat, contiguous,
    copy_into, gate_residual_in_place, gelu_tanh, interpolate_2d_bilinear, mul, pixel_shuffle_2d,
    scale_in_place, silu, to_dtype, to_layout, window_partition_shift, window_unpartition_unshift,
};
use strassen::v1::tensor::{DType, Layout, Tensor};
use strassen::v1::weights::{WeightLoader, WeightTensor};

use crate::config::{
    STEPPE_NUM_MODES, STEPPE_NUM_PHASES, SteppeH3VideoConfig, SteppeUpscaleMode,
    TemporalInterpStep, temporal_interpolation,
};
use crate::{Result, SteppeH3VideoError};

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

/// Dedicated CUDA [`StepGraph`] slot namespace (`"ST"`) for Steppe-H3-Video so captured
/// block graphs never collide with primary DiT / VAE graphs using `slot_namespace = 0`.
pub const STEPPE_GRAPH_SLOT_NAMESPACE: u16 = 0x5354;

/// Persistent per-window buffers & [`StepGraph`] state reused across all Euler denoising steps
/// so CUDA Graph capture/replay observes identical GPU virtual addresses on every step.
#[derive(Debug)]
pub struct SteppeGraphState {
    pub graph: StepGraph,
    pub tokens_buf: Tensor,
    pub cond_buf: Tensor,
    pub geometry_hash: u64,
}

impl SteppeGraphState {
    /// Allocate fixed-VA persistent `tokens_buf` and `cond_buf` for one window geometry using the
    /// dedicated [`STEPPE_GRAPH_SLOT_NAMESPACE`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &StepCtx,
        enabled: bool,
        batch: usize,
        t: usize,
        h: usize,
        w: usize,
        width: usize,
        condition_dim: usize,
        tile_h: usize,
        tile_w: usize,
        act_dtype: DType,
    ) -> Result<Self> {
        Self::with_slot_namespace(
            ctx,
            enabled,
            STEPPE_GRAPH_SLOT_NAMESPACE,
            batch,
            t,
            h,
            w,
            width,
            condition_dim,
            tile_h,
            tile_w,
            act_dtype,
        )
    }

    /// Allocate fixed-VA persistent `tokens_buf` and `cond_buf` with an explicit CUDA graph
    /// `slot_namespace` override.
    #[allow(clippy::too_many_arguments)]
    pub fn with_slot_namespace(
        ctx: &StepCtx,
        enabled: bool,
        slot_namespace: u16,
        batch: usize,
        t: usize,
        h: usize,
        w: usize,
        width: usize,
        condition_dim: usize,
        tile_h: usize,
        tile_w: usize,
        act_dtype: DType,
    ) -> Result<Self> {
        let tokens_buf = ctx.alloc_persistent([batch * t, h, w, width], act_dtype)?;
        let cond_buf = ctx.alloc_persistent([batch, condition_dim], act_dtype)?;
        let geom_hash = geometry_hash(&[batch, t, h, w, tile_h, tile_w, width, act_dtype.byte_size()]);
        Ok(Self {
            graph: StepGraph::with_slot_namespace(enabled && ctx.engine().is_cuda(), slot_namespace),
            tokens_buf,
            cond_buf,
            geometry_hash: geom_hash,
        })
    }
}

/// Precomputed source encoder features & aligned source latents reused across all Euler steps
/// (and both pos/neg CFG passes) for a given source latent window.
///
/// All tensors are stored in persistent engine memory so they safely survive `ctx.begin_step()`.
#[derive(Debug, Clone)]
pub struct PreparedSteppeSource {
    /// Target batch, frames, padded height, padded width.
    pub batch: usize,
    pub t_target: usize,
    pub h_pad_target: usize,
    pub w_pad_target: usize,
    pub mode: SteppeUpscaleMode,
    /// Aligned source latent `[B, in_channels, T_target, H_pad_target, W_pad_target]` in working dtype.
    pub aligned_source: Tensor,
    /// Precomputed source encoder feature map `[B*T_target, width, H_pad_target, W_pad_target]` (NCHW).
    pub source_features: Tensor,
    /// Precomputed per-frame phase bias `[B*T_target, width]` gathered from `phase_embedding[t % 5]`.
    pub phase_bias: Tensor,
}

// ============================================================================
// Conditioning Encoder
// ============================================================================

#[derive(Debug, Clone)]
struct ConditioningProjection {
    fc0: Linear,
    fc2: Linear,
}

impl ConditioningProjection {
    fn load(pp: &WeightLoader, freq_dim: usize, cond_dim: usize) -> Result<Self> {
        Ok(Self {
            fc0: pp.linear_bias_no_quant("0", freq_dim, cond_dim)?,
            fc2: pp.linear_bias_no_quant("2", cond_dim, cond_dim)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let h = self.fc0.forward(ctx, x)?;
        let h = silu(ctx, &h)?;
        Ok(self.fc2.forward(ctx, &h)?)
    }
}

#[derive(Debug, Clone)]
struct ConditioningEncoder {
    sigma_projection: ConditioningProjection,
    hff_projection: ConditioningProjection,
    guidance_projection: Option<ConditioningProjection>,
    null_hff: WeightTensor,
    mode_embedding: WeightTensor,
    condition_dim: usize,
    frequency_dim: usize,
}

impl ConditioningEncoder {
    fn load(cfg: &SteppeH3VideoConfig, pp: &WeightLoader) -> Result<Self> {
        let sigma_projection = ConditioningProjection::load(
            &pp.pp("sigma_projection"),
            cfg.frequency_dim,
            cfg.condition_dim,
        )?;
        let hff_projection = ConditioningProjection::load(
            &pp.pp("hff_projection"),
            cfg.frequency_dim,
            cfg.condition_dim,
        )?;
        let guidance_projection = if cfg.guided {
            Some(ConditioningProjection::load(
                &pp.pp("guidance_projection"),
                cfg.frequency_dim,
                cfg.condition_dim,
            )?)
        } else {
            None
        };
        let null_hff = pp.tensor("null_hff", [cfg.condition_dim])?;
        let mode_embedding =
            pp.pp("mode_embedding")
                .tensor("weight", [STEPPE_NUM_MODES, cfg.condition_dim])?;
        Ok(Self {
            sigma_projection,
            hff_projection,
            guidance_projection,
            null_hff,
            mode_embedding,
            condition_dim: cfg.condition_dim,
            frequency_dim: cfg.frequency_dim,
        })
    }

    /// Encode `(sigma, hff, mode, guidance)` -> `[1, condition_dim]` in `act_dtype`.
    ///
    /// Wrapped in `ctx.scoped_out` so conditional vs null-HFF branches always leave the caller's
    /// scratch cursor identically positioned (critical for deterministic `StepGraph` replay).
    fn encode(
        &self,
        ctx: &StepCtx,
        sigma: f32,
        hff: Option<f32>,
        mode: SteppeUpscaleMode,
        guidance: f32,
        act_dtype: DType,
    ) -> Result<Tensor> {
        if act_dtype != DType::Bf16 && act_dtype != DType::F32 {
            return Err(SteppeH3VideoError::Config(format!(
                "unsupported Steppe activation dtype {act_dtype}"
            )));
        }
        let sigma_vals = sinusoidal_embedding(sigma, 1000.0, self.frequency_dim);
        let hff_vals = hff
            .filter(|&v| v >= 0.0)
            .map(|v| sinusoidal_embedding(v, 1000.0, self.frequency_dim));
        let guidance_vals = if self.guidance_projection.is_some() {
            Some(sinusoidal_embedding(guidance - 1.0, 500.0, self.frequency_dim))
        } else {
            None
        };

        let out = ctx.scoped_out([1, self.condition_dim], act_dtype, |s, out| {
            let upload_1d = |vals: &[f32]| -> strassen::Result<Tensor> {
                match act_dtype {
                    DType::Bf16 => s.from_host_f32_as_bf16(vals, [1, vals.len()]),
                    _ => s.from_host_f32(vals, [1, vals.len()]),
                }
            };

            let sigma_sin = upload_1d(&sigma_vals)?;
            let mut cond = self
                .sigma_projection
                .forward(s, &sigma_sin)
                .map_err(map_to_strassen_err)?;

            let hff_emb = match &hff_vals {
                Some(vals) => {
                    let hff_sin = upload_1d(vals)?;
                    self.hff_projection
                        .forward(s, &hff_sin)
                        .map_err(map_to_strassen_err)?
                }
                None => {
                    let null_t = to_dtype(s, self.null_hff.as_tensor(), act_dtype)?;
                    null_t.view([1, self.condition_dim])?
                }
            };
            add_in_place(s, &mut cond, &hff_emb)?;

            let mode_row = self
                .mode_embedding
                .as_tensor()
                .narrow(0, mode.mode_id(), 1)?;
            let mode_emb = to_dtype(s, &contiguous(s, &mode_row)?, act_dtype)?;
            add_in_place(s, &mut cond, &mode_emb)?;

            if let (Some(gproj), Some(g_vals)) = (&self.guidance_projection, &guidance_vals) {
                let g_sin = upload_1d(g_vals)?;
                let g_emb = gproj.forward(s, &g_sin).map_err(map_to_strassen_err)?;
                add_in_place(s, &mut cond, &g_emb)?;
            }

            // PyTorch `F.rms_norm(cond, (condition_dim,))` default `eps = torch.finfo(dtype).eps`.
            let rms_eps = match act_dtype {
                DType::Bf16 => 7.8125e-3_f32, // 2^-7 = torch.finfo(torch.bfloat16).eps
                _ => f32::EPSILON,
            };
            let norm = RMSNorm::no_affine(self.condition_dim, rms_eps);
            let normed = norm.forward(s, &cond)?;
            copy_into(s, &normed, out)
        })?;
        Ok(out)
    }
}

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

// ============================================================================
// Source Encoder
// ============================================================================

#[derive(Debug, Clone)]
struct PlainResidualBlock {
    norm_first: GroupNorm,
    conv_first: Conv2d,
    norm_second: GroupNorm,
    conv_second: Conv2d,
}

impl PlainResidualBlock {
    fn load(cfg: &SteppeH3VideoConfig, pp: &WeightLoader) -> Result<Self> {
        let conv_cfg = Conv2dConfig::new(cfg.width, cfg.width, (3, 3)).with_padding((1, 1));
        Ok(Self {
            norm_first: pp.group_norm("norm_first", cfg.source_encoder_groups, cfg.width, cfg.norm_eps)?,
            conv_first: pp.conv2d("conv_first", conv_cfg)?,
            norm_second: pp.group_norm("norm_second", cfg.source_encoder_groups, cfg.width, cfg.norm_eps)?,
            conv_second: pp.conv2d("conv_second", conv_cfg)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let mut out = contiguous(ctx, x)?.with_layout(Layout::Nchw);
        ctx.scope(|s| {
            let h = self.norm_first.forward_silu(s, &out)?;
            let h = self.conv_first.forward(s, &h)?;
            let h = self.norm_second.forward_silu(s, &h)?;
            let h = self.conv_second.forward(s, &h)?;
            add_in_place(s, &mut out, &h)
        })?;
        Ok(out)
    }
}

#[derive(Debug, Clone)]
struct SourceEncoder {
    input_conv: Conv2d,
    blocks: Vec<PlainResidualBlock>,
    upsample_norm: GroupNorm,
    upsample: Conv2d,
    temporal_correction: Conv2d,
    output: Conv2d,
    width: usize,
}

impl SourceEncoder {
    fn load(cfg: &SteppeH3VideoConfig, pp: &WeightLoader) -> Result<Self> {
        let input_conv = pp.conv2d(
            "input_conv",
            Conv2dConfig::new(cfg.in_channels, cfg.width, (3, 3)).with_padding((1, 1)),
        )?;
        let mut blocks = Vec::with_capacity(cfg.source_encoder_blocks);
        for b in 0..cfg.source_encoder_blocks {
            blocks.push(PlainResidualBlock::load(cfg, &pp.pp(format!("blocks.{b}")))?);
        }
        let upsample_norm = pp.group_norm(
            "upsample_norm",
            cfg.source_encoder_groups,
            cfg.width,
            cfg.norm_eps,
        )?;
        let upsample = pp.conv2d(
            "upsample",
            Conv2dConfig::new(cfg.width, cfg.width * 4, (3, 3)).with_padding((1, 1)),
        )?;
        let temporal_correction = pp.conv2d(
            "temporal_correction",
            Conv2dConfig::new(cfg.width * 2, cfg.width, (1, 1)),
        )?;
        let output = pp.conv2d(
            "output",
            Conv2dConfig::new(cfg.width, cfg.width, (1, 1)),
        )?;
        Ok(Self {
            input_conv,
            blocks,
            upsample_norm,
            upsample,
            temporal_correction,
            output,
            width: cfg.width,
        })
    }

    /// Encode padded source `[B, in_channels, T_s, h, w]` -> `[B*T_t, width, H_t, W_t]` (NCHW).
    fn encode(
        &self,
        ctx: &StepCtx,
        src: &Tensor,
        mode: SteppeUpscaleMode,
        t_target: usize,
    ) -> Result<Tensor> {
        let (b, c, t_s, h, w) = (
            src.dim(0)?,
            src.dim(1)?,
            src.dim(2)?,
            src.dim(3)?,
            src.dim(4)?,
        );
        let h_t = if mode.is_spatial() { h * 2 } else { h };
        let w_t = if mode.is_spatial() { w * 2 } else { w };

        // Fold [B, C, T_s, h, w] -> [B*T_s, C, h, w]
        let btchw = contiguous(ctx, &src.permute(&[0, 2, 1, 3, 4])?)?
            .view([b * t_s, c, h, w])?
            .with_layout(Layout::Nchw);

        // Encode frames in small chunks (4 frames at a time) so the 4*width PixelShuffle conv
        // never blows up VRAM on long 37-frame clips!
        const FRAME_CHUNK: usize = 4;
        let total_src = b * t_s;
        let mut frame_chunks = Vec::with_capacity(total_src.div_ceil(FRAME_CHUNK));
        let mut f0 = 0usize;
        while f0 < total_src {
            let chunk_n = (total_src - f0).min(FRAME_CHUNK);
            let encoded_chunk = ctx.scoped_out([chunk_n, self.width, h_t, w_t], btchw.dtype(), |s, out| {
                let x_sub = contiguous(s, &btchw.narrow(0, f0, chunk_n)?)?.with_layout(Layout::Nchw);
                let mut f = self.input_conv.forward(s, &x_sub)?;
                for blk in &self.blocks {
                    f = blk.forward(s, &f)?;
                }
                if mode.is_spatial() {
                    let h_up = self.upsample_norm.forward_silu(s, &f)?;
                    let h_up = self.upsample.forward(s, &h_up)?;
                    f = pixel_shuffle_2d(s, &h_up, 2)?;
                }
                copy_into(s, &f, out)
            })?;
            frame_chunks.push(encoded_chunk.with_layout(Layout::Nchw));
            f0 += chunk_n;
        }
        let encoded_src = if frame_chunks.len() == 1 {
            frame_chunks.into_iter().next().unwrap()
        } else {
            let refs: Vec<&Tensor> = frame_chunks.iter().collect();
            cat(ctx, &refs, 0)?.with_layout(Layout::Nchw)
        };

        if !mode.is_temporal() {
            // Apply 1x1 output conv in small chunks to bound scratch.
            let mut out_chunks = Vec::with_capacity(total_src.div_ceil(FRAME_CHUNK));
            let mut idx = 0usize;
            while idx < total_src {
                let chunk_n = (total_src - idx).min(FRAME_CHUNK);
                let out_c = ctx.scoped_out([chunk_n, self.width, h_t, w_t], encoded_src.dtype(), |s, out| {
                    let sub = contiguous(s, &encoded_src.narrow(0, idx, chunk_n)?)?.with_layout(Layout::Nchw);
                    let y = self.output.forward(s, &sub)?;
                    copy_into(s, &y, out)
                })?;
                out_chunks.push(out_c.with_layout(Layout::Nchw));
                idx += chunk_n;
            }
            return if out_chunks.len() == 1 {
                Ok(out_chunks.into_iter().next().unwrap())
            } else {
                let refs: Vec<&Tensor> = out_chunks.iter().collect();
                Ok(cat(ctx, &refs, 0)?.with_layout(Layout::Nchw))
            };
        }

        // Temporal path: per target frame, interpolate (before, after), add 1x1 temporal_correction([before, after]),
        // then apply 1x1 output conv (inside ctx.scope so 2*width pair buffer is only 1 frame!).
        let interp_steps = temporal_interpolation(t_s, t_target)?;
        let mut out_frames = Vec::with_capacity(b * t_target);
        for bi in 0..b {
            let b_base = bi * t_s;
            for step in &interp_steps {
                let out_frame = ctx.scoped_out([1, self.width, h_t, w_t], encoded_src.dtype(), |s, out| {
                    let before = contiguous(s, &encoded_src.narrow(0, b_base + step.first, 1)?)?
                        .with_layout(Layout::Nchw);
                    let after = contiguous(s, &encoded_src.narrow(0, b_base + step.second, 1)?)?
                        .with_layout(Layout::Nchw);
                    let mut blended = blend_pair(s, &before, &after, step.weight)?;
                    let pair = cat(s, &[&before, &after], 1)?.with_layout(Layout::Nchw);
                    let corr = self.temporal_correction.forward(s, &pair)?;
                    add_in_place(s, &mut blended, &corr)?;
                    let y = self.output.forward(s, &blended)?;
                    copy_into(s, &y, out)
                })?;
                out_frames.push(out_frame.with_layout(Layout::Nchw));
            }
        }
        let refs: Vec<&Tensor> = out_frames.iter().collect();
        Ok(cat(ctx, &refs, 0)?.with_layout(Layout::Nchw))
    }
}

/// Compute `before * (1.0 - weight) + after * weight` on device.
fn blend_pair(ctx: &StepCtx, before: &Tensor, after: &Tensor, weight: f32) -> strassen::Result<Tensor> {
    if weight <= 0.0 {
        return Ok(contiguous(ctx, before)?.with_layout(before.layout()));
    }
    if weight >= 1.0 {
        return Ok(contiguous(ctx, after)?.with_layout(after.layout()));
    }
    let mut lhs = contiguous(ctx, before)?.with_layout(before.layout());
    scale_in_place(ctx, &mut lhs, 1.0 - weight)?;
    let mut rhs = contiguous(ctx, after)?.with_layout(after.layout());
    scale_in_place(ctx, &mut rhs, weight)?;
    add_in_place(ctx, &mut lhs, &rhs)?;
    Ok(lhs)
}

// ============================================================================
// Transformer Block
// ============================================================================

#[derive(Debug, Clone)]
struct SpatiotemporalAttention {
    qkv: Linear,
    query_norm: RMSNorm,
    key_norm: RMSNorm,
    output: Linear,
}

impl SpatiotemporalAttention {
    fn load(cfg: &SteppeH3VideoConfig, pp: &WeightLoader) -> Result<Self> {
        Ok(Self {
            qkv: pp.linear_bias("qkv", cfg.width, cfg.width * 3)?,
            query_norm: pp.rms_norm("query_norm", cfg.head_dim, cfg.norm_eps)?,
            key_norm: pp.rms_norm("key_norm", cfg.head_dim, cfg.norm_eps)?,
            output: pp.linear_bias("output", cfg.width, cfg.width)?,
        })
    }
}

#[derive(Debug, Clone)]
struct SteppeBlock {
    index: usize,
    shifted: bool,
    shift: usize,
    window_size: usize,
    width: usize,
    num_heads: usize,
    head_dim: usize,
    norm_eps: f32,
    modulation: Linear,
    qkv: Linear,
    query_norm: RMSNorm,
    key_norm: RMSNorm,
    attention_output: Linear,
    temporal_input: Linear,
    temporal_weight: WeightTensor,
    temporal_output: Linear,
    feed_forward_input: Linear,
    feed_forward_conv: Conv2d,
    feed_forward_output: Linear,
    spatiotemporal: Option<SpatiotemporalAttention>,
}

impl SteppeBlock {
    fn load(cfg: &SteppeH3VideoConfig, index: usize, pp: &WeightLoader) -> Result<Self> {
        let is_st = cfg.is_spatiotemporal_block(index);
        let num_sublayers = cfg.block_sublayers(index);
        let mod_out = 3 * num_sublayers * cfg.width;
        let ffn_dim = cfg.ffn_dim();

        let modulation = pp.pp("modulation").linear_bias("1", cfg.condition_dim, mod_out)?;
        let qkv = pp.linear_bias("qkv", cfg.width, cfg.width * 3)?;
        let query_norm = pp.rms_norm("query_norm", cfg.head_dim, cfg.norm_eps)?;
        let key_norm = pp.rms_norm("key_norm", cfg.head_dim, cfg.norm_eps)?;
        let attention_output = pp.linear_bias("attention_output", cfg.width, cfg.width)?;

        let tp = pp.pp("temporal");
        let temporal_input = tp.linear_bias("input", cfg.width, cfg.width * 2)?;
        let temporal_weight = tp.tensor("weight", [3, cfg.width])?;
        let temporal_output = tp.linear_bias("output", cfg.width, cfg.width)?;

        let feed_forward_input = pp.linear_bias("feed_forward_input", cfg.width, ffn_dim)?;
        let feed_forward_conv = pp.conv2d(
            "feed_forward_conv",
            Conv2dConfig::new(ffn_dim, ffn_dim, (3, 3))
                .with_padding((1, 1))
                .with_groups(ffn_dim),
        )?;
        let feed_forward_output = pp.linear_bias("feed_forward_output", ffn_dim, cfg.width)?;

        let spatiotemporal = if is_st {
            Some(SpatiotemporalAttention::load(cfg, &pp.pp("spatiotemporal"))?)
        } else {
            None
        };

        Ok(Self {
            index,
            shifted: cfg.is_shifted_block(index),
            shift: cfg.block_shift(index),
            window_size: cfg.window_size,
            width: cfg.width,
            num_heads: cfg.num_heads(),
            head_dim: cfg.head_dim,
            norm_eps: cfg.norm_eps,
            modulation,
            qkv,
            query_norm,
            key_norm,
            attention_output,
            temporal_input,
            temporal_weight,
            temporal_output,
            feed_forward_input,
            feed_forward_conv,
            feed_forward_output,
            spatiotemporal,
        })
    }

    /// Execute one Steppe DiT block on `tokens: [B*T, H, W, C]`, updating `tokens` in-place.
    ///
    /// Supports both untiled fast path and exact zero-seam spatial tiling (`tiling`).
    #[allow(clippy::too_many_arguments)]
    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        tokens: &mut Tensor,
        cond: &Tensor,
        rope_2d: &RopeTable,
        rope_3d: Option<&RopeTable>,
        batch: usize,
        t: usize,
        h: usize,
        w: usize,
        tiling: SpatialTilingConfig,
    ) -> Result<()> {
        let c = self.width;
        let ln = LayerNorm::no_affine(c, self.norm_eps);

        // Compute AdaLN modulation chunks:
        // CRITICAL ORDER:
        //   chunks[0..3]  -> 2D window attention (shift, scale, gate)
        //   chunks[3..6]  -> bidirectional temporal conv (shift, scale, gate)
        //   chunks[6..9]  -> FFN (shift, scale, gate)            [executes LAST!]
        //   chunks[9..12] -> 3D spatiotemporal attn (shift, scale, gate) [executes 3rd!]
        let mod_act = silu(ctx, cond)?;
        let mod_all = self.modulation.forward(ctx, &mod_act)?;
        let chunk = |idx: usize| -> Result<Tensor> {
            Ok(contiguous(ctx, &mod_all.narrow(1, idx * c, c)?)?)
        };
        let (shift_attn, scale_attn, gate_attn) = (chunk(0)?, chunk(1)?, chunk(2)?);
        let (shift_temp, scale_temp, gate_temp) = (chunk(3)?, chunk(4)?, chunk(5)?);
        let (shift_ffn, scale_ffn, gate_ffn) = (chunk(6)?, chunk(7)?, chunk(8)?);
        let st_mods = if self.spatiotemporal.is_some() {
            Some((chunk(9)?, chunk(10)?, chunk(11)?))
        } else {
            None
        };

        let (tile_h, tile_w) = tiling.resolve(h, w, self.window_size)?;
        let is_tiled = tile_h < h || tile_w < w;

        // 1. Optional circular roll (-shift, -shift) before the 3 mixing sublayers.
        let mut working = if self.shifted {
            let s = self.shift as isize;
            roll_hw(ctx, tokens, -s, -s)?
        } else {
            tokens.clone()
        };

        // 2. Mixing sublayers (2D window attn, 3-tap temporal conv, optional 3D ST window attn).
        if !is_tiled {
            self.run_mixing_sublayers(
                ctx,
                &mut working,
                &ln,
                &shift_attn,
                &scale_attn,
                &gate_attn,
                &shift_temp,
                &scale_temp,
                &gate_temp,
                st_mods.as_ref(),
                rope_2d,
                rope_3d,
                batch,
                t,
                h,
                w,
            )?;
        } else {
            let mut row_strips = Vec::with_capacity(h.div_ceil(tile_h));
            let mut r0 = 0usize;
            while r0 < h {
                let th = (h - r0).min(tile_h);
                let mut col_tiles = Vec::with_capacity(w.div_ceil(tile_w));
                let mut c0 = 0usize;
                while c0 < w {
                    let tw = (w - c0).min(tile_w);
                    let updated_tile = ctx.scoped_out([batch * t, th, tw, c], working.dtype(), |s, out| {
                        let mut tile = contiguous(s, &working.narrow(1, r0, th)?.narrow(2, c0, tw)?)?;
                        self.run_mixing_sublayers(
                            s,
                            &mut tile,
                            &ln,
                            &shift_attn,
                            &scale_attn,
                            &gate_attn,
                            &shift_temp,
                            &scale_temp,
                            &gate_temp,
                            st_mods.as_ref(),
                            rope_2d,
                            rope_3d,
                            batch,
                            t,
                            th,
                            tw,
                        )
                        .map_err(map_to_strassen_err)?;
                        copy_into(s, &tile, out)
                    })?;
                    col_tiles.push(updated_tile);
                    c0 += tw;
                }
                let strip = if col_tiles.len() == 1 {
                    col_tiles.into_iter().next().unwrap()
                } else {
                    let refs: Vec<&Tensor> = col_tiles.iter().collect();
                    cat(ctx, &refs, 2)?
                };
                row_strips.push(strip);
                r0 += th;
            }
            working = if row_strips.len() == 1 {
                row_strips.into_iter().next().unwrap()
            } else {
                let refs: Vec<&Tensor> = row_strips.iter().collect();
                cat(ctx, &refs, 1)?
            };
        }

        // 3. Unroll (+shift, +shift) back to original spatial grid BEFORE FFN depthwise conv!
        if self.shifted {
            let s = self.shift as isize;
            let unrolled = roll_hw(ctx, &working, s, s)?;
            copy_into(ctx, &unrolled, tokens)?;
        } else if is_tiled {
            copy_into(ctx, &working, tokens)?;
        }

        // 4. Sublayer 4: Depthwise-conv GELU FFN (exact 1-pixel halo when spatially tiled).
        if !is_tiled {
            let ffn_out = ctx.scoped_out([batch * t, h, w, c], tokens.dtype(), |s, out| {
                let y = self.run_ffn_core(s, tokens, &ln, &shift_ffn, &scale_ffn, 0, h, 0, w)?;
                copy_into(s, &y, out)
            })?;
            gate_residual_in_place(ctx, tokens, &ffn_out, Some(&gate_ffn))?;
        } else {
            let mut row_strips = Vec::with_capacity(h.div_ceil(tile_h));
            let mut r0 = 0usize;
            while r0 < h {
                let r1 = (r0 + tile_h).min(h);
                let th = r1 - r0;
                let hr0 = r0.saturating_sub(1);
                let hr1 = (r1 + 1).min(h);
                let crop_top = r0 - hr0;

                let mut col_tiles = Vec::with_capacity(w.div_ceil(tile_w));
                let mut c0 = 0usize;
                while c0 < w {
                    let c1 = (c0 + tile_w).min(w);
                    let tw = c1 - c0;
                    let hc0 = c0.saturating_sub(1);
                    let hc1 = (c1 + 1).min(w);
                    let crop_left = c0 - hc0;

                    let updated_tile = ctx.scoped_out([batch * t, th, tw, c], tokens.dtype(), |s, out| {
                        let halo_in = contiguous(
                            s,
                            &tokens.narrow(1, hr0, hr1 - hr0)?.narrow(2, hc0, hc1 - hc0)?,
                        )?;
                        let ffn_tile = self.run_ffn_core(
                            s,
                            &halo_in,
                            &ln,
                            &shift_ffn,
                            &scale_ffn,
                            crop_top,
                            th,
                            crop_left,
                            tw,
                        )?;
                        let mut core = contiguous(s, &tokens.narrow(1, r0, th)?.narrow(2, c0, tw)?)?;
                        gate_residual_in_place(s, &mut core, &ffn_tile, Some(&gate_ffn))?;
                        copy_into(s, &core, out)
                    })?;
                    col_tiles.push(updated_tile);
                    c0 += tw;
                }
                let strip = if col_tiles.len() == 1 {
                    col_tiles.into_iter().next().unwrap()
                } else {
                    let refs: Vec<&Tensor> = col_tiles.iter().collect();
                    cat(ctx, &refs, 2)?
                };
                row_strips.push(strip);
                r0 += th;
            }
            let assembled = if row_strips.len() == 1 {
                row_strips.into_iter().next().unwrap()
            } else {
                let refs: Vec<&Tensor> = row_strips.iter().collect();
                cat(ctx, &refs, 1)?
            };
            copy_into(ctx, &assembled, tokens)?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mixing_sublayers(
        &self,
        ctx: &StepCtx,
        tokens: &mut Tensor,
        ln: &LayerNorm,
        shift_attn: &Tensor,
        scale_attn: &Tensor,
        gate_attn: &Tensor,
        shift_temp: &Tensor,
        scale_temp: &Tensor,
        gate_temp: &Tensor,
        st_mods: Option<&(Tensor, Tensor, Tensor)>,
        rope_2d: &RopeTable,
        rope_3d: Option<&RopeTable>,
        batch: usize,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let bt = batch * t;
        let c = self.width;
        let win = self.window_size;
        let win_toks = win * win;
        let n_win = (h / win) * (w / win);

        // Sublayer 1: 2D Window Self-Attention (8×8 windows, 64 tokens/window).
        let attn_out = ctx.scoped_out([bt, h, w, c], tokens.dtype(), |s, out| {
            let x_mod = ln.forward_adaln(s, tokens, shift_attn, scale_attn)?;
            let x_3d = x_mod.view([bt, h * w, c])?;
            let windows = window_partition_shift(s, &x_3d, h, w, h, w, win, win, 0, 0)?;
            let n_batch = bt * n_win;
            let qkv = self.qkv.forward(s, &windows)?; // [N_win_total, 64, 3*C]
            let (mut q, mut k, v) = split_qkv_bshd(s, &qkv, n_batch, win_toks, self.num_heads, self.head_dim)?;
            rope_2d.apply_qk_in_place(s, &mut q, &mut k, Some(&self.query_norm), Some(&self.key_norm))?;
            let sdpa = Attention::new(self.num_heads, self.head_dim).forward(
                s,
                &q,
                &k,
                &v,
                AttnSpec::new()
                    .with_layer(self.index)
                    .with_ulysses(UlyssesMode::Disabled),
            )?;
            let sdpa_flat = sdpa.view([n_batch, win_toks, c])?;
            let proj = self.attention_output.forward(s, &sdpa_flat)?;
            let unpart = window_unpartition_unshift(s, &proj, bt, h, w, h, w, win, win, 0, 0)?;
            let unpart_4d = unpart.view([bt, h, w, c])?;
            copy_into(s, &unpart_4d, out)
        })?;
        gate_residual_in_place(ctx, tokens, &attn_out, Some(gate_attn))?;

        // Sublayer 2: Bidirectional Gated Depthwise 3-Tap Temporal Convolution.
        let temp_out = ctx.scoped_out([bt, h, w, c], tokens.dtype(), |s, out| {
            let x_mod = ln.forward_adaln(s, tokens, shift_temp, scale_temp)?;
            let projected = self.temporal_input.forward(s, &x_mod)?; // [B*T, H, W, 2*C]
            let gate = contiguous(s, &projected.narrow(3, 0, c)?)?;
            let value = contiguous(s, &projected.narrow(3, c, c)?)?;
            let tw = to_dtype(s, self.temporal_weight.as_tensor(), value.dtype())?;
            let mixed = depthwise_temporal_conv_3tap(s, &value, &tw, batch, t, h, w, c)?;
            let gate_act = silu(s, &gate)?;
            let gated = mul(s, &mixed, &gate_act)?;
            let y = self.temporal_output.forward(s, &gated)?;
            copy_into(s, &y, out)
        })?;
        gate_residual_in_place(ctx, tokens, &temp_out, Some(gate_temp))?;

        // Sublayer 3 (blocks 3, 7, 11, 15 only): Full 3D Spatiotemporal Window Attention (8×8 × T).
        if let (Some(st), Some((shift_st, scale_st, gate_st))) = (&self.spatiotemporal, st_mods) {
            let r3d = rope_3d.ok_or_else(|| {
                SteppeH3VideoError::Config(format!(
                    "block {} requires 3D RoPE table for spatiotemporal attention",
                    self.index
                ))
            })?;
            let st_out = ctx.scoped_out([bt, h, w, c], tokens.dtype(), |s, out| {
                let x_mod = ln.forward_adaln(s, tokens, shift_st, scale_st)?;
                let x_3d = x_mod.view([bt, h * w, c])?;
                // Partition each frame into [B*T*n_win, 64, C], then transpose to [B*n_win, T*64, C].
                let win_2d = window_partition_shift(s, &x_3d, h, w, h, w, win, win, 0, 0)?;
                let win_5d = win_2d.view([batch, t, n_win, win_toks, c])?;
                let win_3d = contiguous(s, &win_5d.permute(&[0, 2, 1, 3, 4])?)?
                    .view([batch * n_win, t * win_toks, c])?;
                let st_batch = batch * n_win;
                let st_seq = t * win_toks;
                let qkv = st.qkv.forward(s, &win_3d)?;
                let (mut q, mut k, v) =
                    split_qkv_bshd(s, &qkv, st_batch, st_seq, self.num_heads, self.head_dim)?;
                r3d.apply_qk_in_place(s, &mut q, &mut k, Some(&st.query_norm), Some(&st.key_norm))?;
                let sdpa = Attention::new(self.num_heads, self.head_dim).forward(
                    s,
                    &q,
                    &k,
                    &v,
                    AttnSpec::new()
                        .with_layer(self.index)
                        .with_ulysses(UlyssesMode::Disabled),
                )?;
                let sdpa_flat = sdpa.view([st_batch, st_seq, c])?;
                let proj = st.output.forward(s, &sdpa_flat)?;
                // Inverse transpose [B, n_win, T, 64, C] -> [B, T, n_win, 64, C] -> [B*T*n_win, 64, C].
                let back_5d = proj.view([batch, n_win, t, win_toks, c])?;
                let back_2d = contiguous(s, &back_5d.permute(&[0, 2, 1, 3, 4])?)?
                    .view([bt * n_win, win_toks, c])?;
                let unpart = window_unpartition_unshift(s, &back_2d, bt, h, w, h, w, win, win, 0, 0)?;
                let unpart_4d = unpart.view([bt, h, w, c])?;
                copy_into(s, &unpart_4d, out)
            })?;
            gate_residual_in_place(ctx, tokens, &st_out, Some(gate_st))?;
        }

        Ok(())
    }

    /// Execute FFN core (`LN_adaln -> linear_in -> depthwise 3×3 conv -> crop halo -> gelu_tanh -> linear_out`).
    #[allow(clippy::too_many_arguments)]
    fn run_ffn_core(
        &self,
        ctx: &StepCtx,
        halo_in: &Tensor,
        ln: &LayerNorm,
        shift_ffn: &Tensor,
        scale_ffn: &Tensor,
        crop_top: usize,
        core_h: usize,
        crop_left: usize,
        core_w: usize,
    ) -> strassen::Result<Tensor> {
        let x_mod = ln.forward_adaln(ctx, halo_in, shift_ffn, scale_ffn)?;
        let h_lin = self.feed_forward_input.forward(ctx, &x_mod)?; // [N, H_halo, W_halo, ffn_dim]
        let h_nchw = to_layout(ctx, &h_lin.with_layout(Layout::Nhwc), Layout::Nchw)?;
        let h_conv = self.feed_forward_conv.forward(ctx, &h_nchw)?;
        let h_cropped = if crop_top == 0
            && crop_left == 0
            && h_conv.dim(2)? == core_h
            && h_conv.dim(3)? == core_w
        {
            h_conv
        } else {
            contiguous(
                ctx,
                &h_conv
                    .narrow(2, crop_top, core_h)?
                    .narrow(3, crop_left, core_w)?,
            )?
            .with_layout(Layout::Nchw)
        };
        let h_nhwc = to_layout(ctx, &h_cropped, Layout::Nhwc)?;
        let h_act = gelu_tanh(ctx, &h_nhwc)?;
        self.feed_forward_output.forward(ctx, &h_act)
    }
}

/// Split `[B, S, 3 * H * D]` fused QKV output into contiguous `(Q, K, V)` of shape `[B, S, H, D]`.
fn split_qkv_bshd(
    ctx: &StepCtx,
    qkv: &Tensor,
    batch: usize,
    seq: usize,
    num_heads: usize,
    head_dim: usize,
) -> strassen::Result<(Tensor, Tensor, Tensor)> {
    let width = num_heads * head_dim;
    let q = contiguous(ctx, &qkv.narrow(2, 0, width)?)?
        .view([batch, seq, num_heads, head_dim])?
        .with_layout(Layout::Bshd);
    let k = contiguous(ctx, &qkv.narrow(2, width, width)?)?
        .view([batch, seq, num_heads, head_dim])?
        .with_layout(Layout::Bshd);
    let v = contiguous(ctx, &qkv.narrow(2, 2 * width, width)?)?
        .view([batch, seq, num_heads, head_dim])?
        .with_layout(Layout::Bshd);
    Ok((q, k, v))
}

/// Zero-padded bidirectional 3-tap `(-1, 0, +1)` depthwise temporal convolution on `[B*T, H, W, C]`
/// with weight `[3, C]`:
/// `mixed[b, t] = w[1] * value[b, t] + (w[0] * value[b, t-1] if t > 0) + (w[2] * value[b, t+1] if t+1 < T)`.
#[allow(clippy::too_many_arguments)]
fn depthwise_temporal_conv_3tap(
    ctx: &StepCtx,
    value: &Tensor,
    weight: &Tensor,
    batch: usize,
    t: usize,
    h: usize,
    w: usize,
    c: usize,
) -> strassen::Result<Tensor> {
    let w0 = contiguous(ctx, &weight.narrow(0, 0, 1)?)?; // [1, C]
    let w1 = contiguous(ctx, &weight.narrow(0, 1, 1)?)?; // [1, C]
    let w2 = contiguous(ctx, &weight.narrow(0, 2, 1)?)?; // [1, C]

    // Initialize `mixed` to exact zeros (safe under CUDA Graph capture; `value` is finite).
    let mut mixed = ctx.alloc_like(value)?;
    copy_into(ctx, value, &mut mixed)?;
    scale_in_place(ctx, &mut mixed, 0.0)?;

    // Center tap (t -> t) across all frames in one fused kernel launch.
    gate_residual_in_place(ctx, &mut mixed, value, Some(&w1))?;

    if t > 1 {
        let mixed_5d = mixed.view([batch, t, h, w, c])?;
        let val_5d = value.view([batch, t, h, w, c])?;
        for bi in 0..batch {
            let m_b = mixed_5d.narrow(0, bi, 1)?.view([t, h, w, c])?;
            let v_b = val_5d.narrow(0, bi, 1)?.view([t, h, w, c])?;
            // Left tap: mixed[1..T] += w0 * value[0..T-1]
            let mut dst_right = m_b.narrow(0, 1, t - 1)?;
            let src_left = v_b.narrow(0, 0, t - 1)?;
            gate_residual_in_place(ctx, &mut dst_right, &src_left, Some(&w0))?;
            // Right tap: mixed[0..T-1] += w2 * value[1..T]
            let mut dst_left = m_b.narrow(0, 0, t - 1)?;
            let src_right = v_b.narrow(0, 1, t - 1)?;
            gate_residual_in_place(ctx, &mut dst_left, &src_right, Some(&w2))?;
        }
    }

    Ok(mixed)
}

// ============================================================================
// Complete `SteppeH3VideoTransformer`
// ============================================================================

/// Complete 259.9M `Steppe-H3-Video` shifted-window DiT upscaler on `strassen::v1`.
#[derive(Debug, Clone)]
pub struct SteppeH3VideoTransformer {
    config: SteppeH3VideoConfig,
    conditioning: ConditioningEncoder,
    source_encoder: SourceEncoder,
    phase_embedding: WeightTensor,
    input_conv: Conv2d,
    blocks: Vec<SteppeBlock>,
    output_modulation: Linear,
    output: Linear,
    residual_mean: WeightTensor,
    residual_std: WeightTensor,
}

impl SteppeH3VideoTransformer {
    /// Load every weight tensor in exact checkpoint key alignment (`377` tensors for `4step`,
    /// `373` tensors for `base`).
    pub fn load(config: SteppeH3VideoConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let conditioning = ConditioningEncoder::load(&config, &loader.pp("conditioning"))?;
        let source_encoder = SourceEncoder::load(&config, &loader.pp("source_encoder"))?;
        let phase_embedding = loader
            .pp("phase_embedding")
            .tensor("weight", [STEPPE_NUM_PHASES, config.width])?;
        let input_conv = loader.conv2d(
            "input_conv",
            Conv2dConfig::new(config.in_channels * 2, config.width, (3, 3)).with_padding((1, 1)),
        )?;
        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            blocks.push(SteppeBlock::load(
                &config,
                i,
                &loader.pp(format!("blocks.{i}")),
            )?);
        }
        let output_modulation = loader.pp("output_modulation").linear_bias_no_quant(
            "1",
            config.condition_dim,
            config.width * 2,
        )?;
        let output = loader.linear_bias_no_quant("output", config.width, config.in_channels)?;
        let residual_mean =
            loader.tensor_dtype("residual_mean", [STEPPE_NUM_MODES, config.in_channels], DType::F32)?;
        let residual_std =
            loader.tensor_dtype("residual_std", [STEPPE_NUM_MODES, config.in_channels], DType::F32)?;

        Ok(Self {
            config,
            conditioning,
            source_encoder,
            phase_embedding,
            input_conv,
            blocks,
            output_modulation,
            output,
            residual_mean,
            residual_std,
        })
    }

    #[inline]
    pub fn config(&self) -> &SteppeH3VideoConfig {
        &self.config
    }

    /// Read FP32 `residual_mean` and `residual_std` buffers (`[3, in_channels]`) to host.
    pub fn read_residual_stats(&self, ctx: &StepCtx) -> Result<SteppeResidualStats> {
        let mean = ctx.to_host_f32(self.residual_mean.as_tensor())?;
        let std = ctx.to_host_f32(self.residual_std.as_tensor())?;
        let expected = STEPPE_NUM_MODES * self.config.in_channels;
        if mean.len() != expected || std.len() != expected {
            return Err(SteppeH3VideoError::Config(format!(
                "residual stats length mismatch: mean={}, std={}, expected={expected}",
                mean.len(),
                std.len()
            )));
        }
        Ok(SteppeResidualStats {
            in_channels: self.config.in_channels,
            mean,
            std,
        })
    }

    /// Precompute source encoder features, aligned source latents, and frame phase biases once
    /// before the Euler denoising loop.
    pub fn prepare_source(
        &self,
        ctx: &StepCtx,
        padded_source: &Tensor,
        mode: SteppeUpscaleMode,
        t_target: usize,
    ) -> Result<PreparedSteppeSource> {
        let (batch, c, _t_s, h_src, w_src) = (
            padded_source.dim(0)?,
            padded_source.dim(1)?,
            padded_source.dim(2)?,
            padded_source.dim(3)?,
            padded_source.dim(4)?,
        );
        if c != self.config.in_channels {
            return Err(SteppeH3VideoError::Geometry(format!(
                "expected {} latent channels, got {c}",
                self.config.in_channels
            )));
        }
        let h_pad_target = if mode.is_spatial() { h_src * 2 } else { h_src };
        let w_pad_target = if mode.is_spatial() { w_src * 2 } else { w_src };
        if !h_pad_target.is_multiple_of(self.config.window_size)
            || !w_pad_target.is_multiple_of(self.config.window_size)
        {
            return Err(SteppeH3VideoError::Geometry(format!(
                "padded target spatial size ({h_pad_target}, {w_pad_target}) must be divisible by window_size ({})",
                self.config.window_size
            )));
        }

        // Copy precomputed tensors into persistent engine storage so they survive `ctx.begin_step()`
        // across all Euler denoising steps!
        let (aligned_source, source_features, phase_bias) = ctx.scope(|s| {
            let aligned_tmp =
                align_source_tensor(s, padded_source, t_target, h_pad_target, w_pad_target)
                    .map_err(map_to_strassen_err)?;
            let mut aligned_persist = s.alloc_persistent(
                [batch, c, t_target, h_pad_target, w_pad_target],
                aligned_tmp.dtype(),
            )?;
            copy_into(s, &aligned_tmp, &mut aligned_persist)?;

            let feat_tmp = self
                .source_encoder
                .encode(s, padded_source, mode, t_target)
                .map_err(map_to_strassen_err)?;
            let mut feat_persist = s
                .alloc_persistent(
                    [batch * t_target, self.config.width, h_pad_target, w_pad_target],
                    feat_tmp.dtype(),
                )?
                .with_layout(Layout::Nchw);
            copy_into(s, &feat_tmp, &mut feat_persist)?;

            // Gather `phase_embedding[frame_idx % 5]` for each of the `batch * t_target` frames.
            let phase_w = to_dtype(s, self.phase_embedding.as_tensor(), padded_source.dtype())?;
            let mut phase_rows = Vec::with_capacity(batch * t_target);
            for _bi in 0..batch {
                for ti in 0..t_target {
                    phase_rows.push(contiguous(
                        s,
                        &phase_w.narrow(0, ti % STEPPE_NUM_PHASES, 1)?,
                    )?);
                }
            }
            let phase_refs: Vec<&Tensor> = phase_rows.iter().collect();
            let phase_tmp = cat(s, &phase_refs, 0)?;
            let mut phase_persist =
                s.alloc_persistent([batch * t_target, self.config.width], phase_tmp.dtype())?;
            copy_into(s, &phase_tmp, &mut phase_persist)?;

            Ok((aligned_persist, feat_persist, phase_persist))
        })?;

        Ok(PreparedSteppeSource {
            batch,
            t_target,
            h_pad_target,
            w_pad_target,
            mode,
            aligned_source,
            source_features,
            phase_bias,
        })
    }

    /// Execute one velocity prediction pass `v_theta(noisy_residual, prepared_source, sigma, hff, guidance)`.
    ///
    /// Supports both direct eager execution and `SteppeGraphState` per-block CUDA Graph capture/replay!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity(
        &self,
        ctx: &mut StepCtx,
        noisy_residual: &Tensor,
        prepared: &PreparedSteppeSource,
        sigma: f32,
        hff: Option<f32>,
        guidance: f32,
        tiling: SpatialTilingConfig,
        rope_2d: &RopeTable,
        rope_3d: Option<&RopeTable>,
        graph_state: Option<&mut SteppeGraphState>,
    ) -> Result<Tensor> {
        let act_dtype = noisy_residual.dtype();
        let batch = prepared.batch;
        let t = prepared.t_target;
        let h = prepared.h_pad_target;
        let w = prepared.w_pad_target;
        let c = self.config.width;
        let in_c = self.config.in_channels;

        let (tile_h, tile_w) = tiling.resolve(h, w, self.config.window_size)?;
        let live_geom_hash =
            geometry_hash(&[batch, t, h, w, tile_h, tile_w, c, act_dtype.byte_size()]);

        // Helper closure building the input stem `[B*T, H, W, width]` inside a scratch scope.
        let build_stem = |s: &StepCtx, out: &mut Tensor| -> strassen::Result<()> {
            let stacked = cat(s, &[noisy_residual, &prepared.aligned_source], 1)?; // [B, 48, T, H, W]
            let folded = contiguous(s, &stacked.permute(&[0, 2, 1, 3, 4])?)?
                .view([batch * t, in_c * 2, h, w])?
                .with_layout(Layout::Nchw);
            let mut stem = self.input_conv.forward(s, &folded)?;
            add_in_place(s, &mut stem, &prepared.source_features)?;
            broadcast_channel_add_in_place(s, &mut stem, &prepared.phase_bias)?;
            let nhwc = to_layout(s, &stem.with_layout(Layout::Nchw), Layout::Nhwc)?;
            copy_into(s, &nhwc, out)
        };

        // Helper closure running the output head `[B, 24, T, H, W]`.
        let run_output_head = |s: &StepCtx, tok: &Tensor, cnd: &Tensor, out: &mut Tensor| -> strassen::Result<()> {
            let out_mod = self.output_modulation.forward(s, &silu(s, cnd)?)?;
            let shift_out = contiguous(s, &out_mod.narrow(1, 0, c)?)?;
            let scale_out = contiguous(s, &out_mod.narrow(1, c, c)?)?;
            let ln = LayerNorm::no_affine(c, self.config.norm_eps);
            let normed = ln.forward_adaln(s, tok, &shift_out, &scale_out)?;
            let vel_nhwc = self.output.forward(s, &normed)?; // [B*T, H, W, 24]
            let vel_5d = vel_nhwc.view([batch, t, h, w, in_c])?;
            let vel_ncthw = contiguous(s, &vel_5d.permute(&[0, 4, 1, 2, 3])?)?;
            copy_into(s, &vel_ncthw, out)
        };

        // Graph-captured path: keep `cond` + `tokens` setup strictly inside `ctx.scope` so
        // `gs.graph.run` always enters at a deterministic scratch cursor (e.g. 0) across both
        // conditional (`pos`) and null-HFF (`neg`) CFG passes, and invalidate/reallocate on any
        // geometry, tiling, or dtype change.
        if let Some(gs) = graph_state
            && gs.graph.is_enabled()
        {
            let expected_tok_shape = [batch * t, h, w, c];
            let expected_cond_shape = [batch, self.config.condition_dim];
            if live_geom_hash != gs.geometry_hash
                || gs.tokens_buf.shape() != expected_tok_shape
                || gs.tokens_buf.dtype() != act_dtype
                || gs.cond_buf.shape() != expected_cond_shape
                || gs.cond_buf.dtype() != act_dtype
            {
                gs.graph.invalidate_all();
                gs.tokens_buf = ctx.alloc_persistent(expected_tok_shape, act_dtype)?;
                gs.cond_buf = ctx.alloc_persistent(expected_cond_shape, act_dtype)?;
                gs.geometry_hash = live_geom_hash;
            }

            ctx.scope(|s| {
                let cond_single = self
                    .conditioning
                    .encode(s, sigma, hff, prepared.mode, guidance, act_dtype)
                    .map_err(map_to_strassen_err)?;
                let cond = if batch == 1 {
                    cond_single
                } else {
                    let refs: Vec<&Tensor> = (0..batch).map(|_| &cond_single).collect();
                    cat(s, &refs, 0)?
                };
                copy_into(s, &cond, &mut gs.cond_buf)?;
                build_stem(s, &mut gs.tokens_buf)
            })?;

            for blk in &self.blocks {
                let key = GraphKey::new(blk.index, 0, live_geom_hash);
                let tokens_buf = &mut gs.tokens_buf;
                let cond_buf = &gs.cond_buf;
                gs.graph.run(ctx, key, |s| {
                    s.scope(|sc| {
                        blk.forward_in_place(
                            sc,
                            tokens_buf,
                            cond_buf,
                            rope_2d,
                            rope_3d,
                            batch,
                            t,
                            h,
                            w,
                            tiling,
                        )
                        .map_err(map_to_strassen_err)
                    })
                })?;
            }

            let velocity = ctx.scoped_out([batch, in_c, t, h, w], act_dtype, |s, out| {
                run_output_head(s, &gs.tokens_buf, &gs.cond_buf, out)
            })?;
            return Ok(velocity);
        }

        // Eager path:
        // 1. Conditioning vector `[B, condition_dim]` (broadcast `[1, cond_dim]` if batch > 1).
        let cond_single =
            self.conditioning
                .encode(ctx, sigma, hff, prepared.mode, guidance, act_dtype)?;
        let cond = if batch == 1 {
            cond_single
        } else {
            let refs: Vec<&Tensor> = (0..batch).map(|_| &cond_single).collect();
            cat(ctx, &refs, 0)?
        };

        // 2. Input stem: cat([noisy_residual, aligned_source], dim=C) -> fold [B*T, 2*24, H, W]
        //    -> input_conv + source_features + phase_embedding -> NHWC [B*T, H, W, width].
        let mut tokens = ctx.scoped_out([batch * t, h, w, c], act_dtype, build_stem)?;

        // 3. 16 Transformer blocks (eager).
        for blk in &self.blocks {
            ctx.scope(|s| {
                blk.forward_in_place(
                    s,
                    &mut tokens,
                    &cond,
                    rope_2d,
                    rope_3d,
                    batch,
                    t,
                    h,
                    w,
                    tiling,
                )
                .map_err(map_to_strassen_err)
            })?;
        }

        // 4. Output head: output_modulation(cond) -> LN_adaln(tokens) -> output -> [B, 24, T, H, W].
        let velocity = ctx.scoped_out([batch, in_c, t, h, w], act_dtype, |s, out| {
            run_output_head(s, &tokens, &cond, out)
        })?;

        Ok(velocity)
    }
}

fn map_to_strassen_err(err: SteppeH3VideoError) -> strassen::Error {
    match err {
        SteppeH3VideoError::Strassen(e) => e,
        other => strassen::Error::Config(other.to_string()),
    }
}

// ============================================================================
// Geometric & RoPE Primitives
// ============================================================================

/// Circular 2D spatial roll on 4D `[N, H, W, C]` along `(H, W)` by `(shift_h, shift_w)`.
///
/// Exact equivalent of `torch.roll(x, shifts=(shift_h, shift_w), dims=(1, 2))` using device `cat`.
pub fn roll_hw(ctx: &StepCtx, x: &Tensor, shift_h: isize, shift_w: isize) -> Result<Tensor> {
    if x.ndim() != 4 {
        return Err(SteppeH3VideoError::Geometry(format!(
            "roll_hw expects 4D [N, H, W, C], got {:?}",
            x.shape()
        )));
    }
    let h = x.dim(1)?;
    let w = x.dim(2)?;
    let sh = ((-shift_h).rem_euclid(h as isize)) as usize;
    let sw = ((-shift_w).rem_euclid(w as isize)) as usize;

    let y = if sh == 0 {
        x.clone()
    } else {
        let top = x.narrow(1, sh, h - sh)?;
        let bot = x.narrow(1, 0, sh)?;
        cat(ctx, &[&top, &bot], 1)?
    };
    if sw == 0 {
        Ok(contiguous(ctx, &y)?)
    } else {
        let left = y.narrow(2, sw, w - sw)?;
        let right = y.narrow(2, 0, sw)?;
        Ok(cat(ctx, &[&left, &right], 2)?)
    }
}

/// Bottom/right replicate padding on 5D `[B, C, T, H, W]`.
pub fn replicate_pad_2d(ctx: &StepCtx, x: &Tensor, pad_h: usize, pad_w: usize) -> Result<Tensor> {
    if x.ndim() != 5 {
        return Err(SteppeH3VideoError::Geometry(format!(
            "replicate_pad_2d expects 5D [B, C, T, H, W], got {:?}",
            x.shape()
        )));
    }
    if pad_h == 0 && pad_w == 0 {
        return Ok(contiguous(ctx, x)?);
    }
    let h = x.dim(3)?;
    let w = x.dim(4)?;
    let padded_h = if pad_h == 0 {
        x.clone()
    } else {
        let last_row = x.narrow(3, h - 1, 1)?;
        let mut parts = Vec::with_capacity(1 + pad_h);
        parts.push(x);
        for _ in 0..pad_h {
            parts.push(&last_row);
        }
        cat(ctx, &parts, 3)?
    };
    if pad_w == 0 {
        Ok(padded_h)
    } else {
        let last_col = padded_h.narrow(4, w - 1, 1)?;
        let mut parts = Vec::with_capacity(1 + pad_w);
        parts.push(&padded_h);
        for _ in 0..pad_w {
            parts.push(&last_col);
        }
        Ok(cat(ctx, &parts, 4)?)
    }
}

/// Align a 5D source latent `[B, C, T_s, h, w]` to target `[B, C, T_t, H_t, W_t]`:
/// 1. If `T_t != T_s`, linear temporal resampling using exact H3 `latent_time_centers`.
/// 2. If `(H_t, W_t) != (h, w)`, 2D bilinear upsampling (`align_corners = false`).
pub fn align_source_tensor(
    ctx: &StepCtx,
    src: &Tensor,
    t_target: usize,
    h_target: usize,
    w_target: usize,
) -> Result<Tensor> {
    if src.ndim() != 5 {
        return Err(SteppeH3VideoError::Geometry(format!(
            "align_source_tensor expects 5D [B, C, T, H, W], got {:?}",
            src.shape()
        )));
    }
    let (b, c, t_s, h_s, w_s) = (
        src.dim(0)?,
        src.dim(1)?,
        src.dim(2)?,
        src.dim(3)?,
        src.dim(4)?,
    );

    let time_aligned = if t_target == t_s {
        contiguous(ctx, src)?
    } else {
        let steps = temporal_interpolation(t_s, t_target)?;
        resample_time_5d(ctx, src, &steps)?
    };

    if h_target == h_s && w_target == w_s {
        return Ok(time_aligned);
    }

    // Fold [B, C, T_t, h_s, w_s] -> [B*T_t, C, h_s, w_s] -> bilinear -> [B, C, T_t, H_t, W_t].
    let folded = contiguous(ctx, &time_aligned.permute(&[0, 2, 1, 3, 4])?)?
        .view([b * t_target, c, h_s, w_s])?
        .with_layout(Layout::Nchw);
    let upsampled = interpolate_2d_bilinear(ctx, &folded, h_target, w_target, false)?;
    let unfolded = upsampled
        .view([b, t_target, c, h_target, w_target])?
        .permute(&[0, 2, 1, 3, 4])?;
    Ok(contiguous(ctx, &unfolded)?)
}

fn resample_time_5d(
    ctx: &StepCtx,
    src: &Tensor,
    steps: &[TemporalInterpStep],
) -> Result<Tensor> {
    let mut frames = Vec::with_capacity(steps.len());
    for step in steps {
        let before = contiguous(ctx, &src.narrow(2, step.first, 1)?)?;
        let after = contiguous(ctx, &src.narrow(2, step.second, 1)?)?;
        frames.push(blend_pair(ctx, &before, &after, step.weight)?);
    }
    let refs: Vec<&Tensor> = frames.iter().collect();
    Ok(cat(ctx, &refs, 2)?)
}

/// Build the interleaved 2D axial RoPE table for `window_size × window_size` windows (`ROPE_BASE = 100.0`).
///
/// For canonical `head_dim = 64`: 32 pairs -> 16 pairs for `row in 0..8`, 16 pairs for `col in 0..8`,
/// `freq[k] = rope_base ** (-k / 16.0)`.
pub fn build_rope_2d(
    ctx: &StepCtx,
    window_size: usize,
    head_dim: usize,
    rope_base: f64,
) -> Result<RopeTable> {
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
            // Pad any leftover pairs (if total_pairs is odd) with angle 0 (cos=1, sin=0).
            for _ in (2 * per_axis)..total_pairs {
                cos_vals.push(1.0);
                sin_vals.push(0.0);
            }
        }
    }
    let cos = ctx.from_host_f32(&cos_vals, [seq_len, total_pairs])?;
    let sin = ctx.from_host_f32(&sin_vals, [seq_len, total_pairs])?;
    Ok(RopeTable::from_cos_sin(
        cos,
        sin,
        head_dim,
        RopeLayout::Interleaved,
    )?)
}

/// Build the interleaved 3D axial RoPE table for `(t, window_size, window_size)` spatiotemporal
/// windows (`ROPE_BASE = 100.0`).
///
/// For canonical `head_dim = 64`: 32 pairs -> `per_axis = 32 / 3 = 10` pairs per axis
/// (`frame`, `row`, `col`), `freq[k] = rope_base ** (-k / 10.0)`, and the remaining 2 pairs
/// (channels `60..64`) are padded with angle `0` (`cos = 1.0, sin = 0.0`, unrotated).
pub fn build_rope_3d(
    ctx: &StepCtx,
    t: usize,
    window_size: usize,
    head_dim: usize,
    rope_base: f64,
) -> Result<RopeTable> {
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
    let cos = ctx.from_host_f32(&cos_vals, [seq_len, total_pairs])?;
    let sin = ctx.from_host_f32(&sin_vals, [seq_len, total_pairs])?;
    Ok(RopeTable::from_cos_sin(
        cos,
        sin,
        head_dim,
        RopeLayout::Interleaved,
    )?)
}
