//! `FlashVSR` (200-tensor 32M-parameter GQA streaming decoder) on `strassen::v1`.
//!
//! Upscales each low-resolution frame `[B, 3, H, W]` (`H, W` multiples of 4) by 4× as a predicted
//! residual over bicubic interpolation (`interpolate_2d_bicubic(frame, 4×) + pixel_shuffle_2d(..., 16)`),
//! attending locally via half-open truncated 2D GQA [`local_attention`] to two endpoint keyframe
//! [`FlashCondition`]s and up to `history_frames` (`1`) prior decoded frames ([`FlashHistory`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use strassen::ctx::StepCtx;
use strassen::graph::{StepGraph, geometry_hash};
use strassen::nn::{
    self, Conv2d, Conv2dConfig, Linear, RMSNorm, RopeLayout, RopeTable,
};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::attention::{
    SpatialWindow, add_broadcast_token_bias, local_attention, persist_tensor,
};
use crate::config::{FLASH_ENCODER_SCALE, FlashVsrConfig};

static NEXT_FLASH_CONDITION_ID: AtomicU64 = AtomicU64::new(1);

/// One keyframe latent primed through every `FlashVSR` block: persistent normalized, unrotated
/// `(k, v)` tensors `[B, H*W, kv_heads, head_dim]` per block.
#[derive(Debug, Clone)]
pub struct FlashCondition {
    id: u64,
    kv: Vec<(Tensor, Tensor)>,
    height: usize,
    width: usize,
}

impl FlashCondition {
    /// Monotonic identifier used by [`FlashDecodeCache`] to skip redundant D2D copies when the
    /// same `(start, end)` endpoint conditions are reused across all frames of a window.
    #[inline]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
    /// Number of transformer layers stored in this condition.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.kv.len()
    }

    /// Spatial latent grid height (`H_lr / 4`).
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Spatial latent grid width (`W_lr / 4`).
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Borrow persistent unrotated `(k, v)` for block `idx`.
    pub fn kv(&self, idx: usize) -> Result<(&Tensor, &Tensor)> {
        self.kv
            .get(idx)
            .map(|(k, v)| (k, v))
            .ok_or_else(|| Error::Config(format!("FlashCondition missing block {idx}")))
    }
}

/// Previous decoded frame(s)' normalized, unrotated `(k, v)` per `FlashVSR` block
/// (`[B, frames * H * W, kv_heads, head_dim]`), empty at the start of every streaming window.
#[derive(Debug, Clone, Default)]
pub struct FlashHistory {
    kv: Vec<(Tensor, Tensor)>,
    frames: usize,
    height: usize,
    width: usize,
}

impl FlashHistory {
    /// Empty history used at the beginning of each streaming window.
    pub fn empty() -> Self {
        Self::default()
    }

    /// True when no prior video frame is stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frames == 0 || self.kv.is_empty()
    }

    /// Number of historical frames stored (`0` or `1` in canonical `FlashVSR`).
    #[inline]
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Spatial grid `(height, width)` of stored history tokens.
    #[inline]
    pub fn grid(&self) -> (usize, usize) {
        (self.height, self.width)
    }

    /// Borrow persistent unrotated `(k, v)` for block `idx`.
    pub fn kv(&self, idx: usize) -> Result<(&Tensor, &Tensor)> {
        self.kv
            .get(idx)
            .map(|(k, v)| (k, v))
            .ok_or_else(|| Error::Config(format!("FlashHistory missing block {idx}")))
    }
}

/// Build `FlashVSR`'s 3D interleaved RoPE table (`spans = [16, 24, 24]`, `theta = 10000.0`) for
/// signed temporal frame indices `frames` (e.g., `[0]`, `[0, 0, -1, 0]`) and spatial `(0..h, 0..w)`.
pub fn build_flash_rope_table(
    ctx: &StepCtx,
    rope_spans: [usize; 3],
    theta: f64,
    height: usize,
    width: usize,
    frames: &[isize],
) -> Result<RopeTable> {
    let frames_f32: Vec<f32> = frames.iter().map(|&t| t as f32).collect();
    strassen_components::rope::build_3d_grid_rope(
        ctx,
        &frames_f32,
        height,
        width,
        rope_spans,
        theta,
        RopeLayout::Interleaved,
    )
}

/// Grouped-query attention module (`8Q / 2KV`, `head_dim = 64`) with K-norm & V-norm (NO Q-norm!).
#[derive(Debug)]
pub struct FlashAttention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub condition_key: Linear,
    pub condition_value: Linear,
    pub key_norm: RMSNorm,
    pub value_norm: RMSNorm,
    pub output: Linear,
}

impl FlashAttention {
    fn load(loader: &WeightLoader, cfg: &FlashVsrConfig) -> Result<Self> {
        let a = loader.pp("attention");
        let kv_dim = cfg.kv_dim()?;
        let query = a.linear_bias("query", cfg.dim, cfg.dim)?;
        let key = a.linear_bias("key", cfg.dim, kv_dim)?;
        let value = a.linear_bias("value", cfg.dim, kv_dim)?;
        let condition_key = a.linear_bias("condition_key", cfg.dim, kv_dim)?;
        let condition_value = a.linear_bias("condition_value", cfg.dim, kv_dim)?;
        // Per-head K-norm and V-norm only (NO Q-norm in FlashVSR!).
        let key_norm = a.rms_norm("key_norm", cfg.head_dim, cfg.norm_eps)?;
        let value_norm = a.rms_norm("value_norm", cfg.head_dim, cfg.norm_eps)?;
        let output = a.linear_bias("output", cfg.dim, cfg.dim)?;
        Ok(Self {
            heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: cfg.head_dim,
            query,
            key,
            value,
            condition_key,
            condition_value,
            key_norm,
            value_norm,
            output,
        })
    }

    /// Project `x` `[B, N, dim]` to unrotated:
    /// - `q`: `[B, N, heads, head_dim]` (un-normalized!)
    /// - `k`: `[B, N, kv_heads, head_dim]` (`key_norm`-normalized)
    /// - `v`: `[B, N, kv_heads, head_dim]` (`value_norm`-normalized)
    fn project(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        condition: bool,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, n) = (x.dim(0)?, x.dim(1)?);
        let (k_proj, v_proj) = if condition {
            (&self.condition_key, &self.condition_value)
        } else {
            (&self.key, &self.value)
        };
        let prep = Linear::prepare_int8_input(ctx, x, &[&self.query, k_proj, v_proj])?;
        let q = self
            .query
            .forward_prepared(ctx, &prep)?
            .view([b, n, self.heads, self.head_dim])?;
        let k_raw = k_proj
            .forward_prepared(ctx, &prep)?
            .view([b, n, self.kv_heads, self.head_dim])?;
        let v_raw = v_proj
            .forward_prepared(ctx, &prep)?
            .view([b, n, self.kv_heads, self.head_dim])?;
        let k = self.key_norm.forward(ctx, &k_raw)?;
        let v = self.value_norm.forward(ctx, &v_raw)?;
        Ok((q, k, v))
    }

    fn out_proj(&self, ctx: &StepCtx, y: &Tensor) -> Result<Tensor> {
        let (b, n) = (y.dim(0)?, y.dim(1)?);
        let dim = self.heads * self.head_dim;
        let flat = nn::contiguous(ctx, y)?.view([b, n, dim])?;
        self.output.forward(ctx, &flat)
    }
}

/// Bias-free SwiGLU feed-forward block (`gate_up_proj` + `down`).
#[derive(Debug)]
pub struct FlashSwiGlu {
    pub gate_up_proj: Linear,
    pub down: Linear,
}

impl FlashSwiGlu {
    fn load(loader: &WeightLoader, cfg: &FlashVsrConfig) -> Result<Self> {
        let ff = loader.pp("feed_forward");
        let two_hidden = cfg
            .hidden
            .checked_mul(2)
            .ok_or_else(|| Error::Config("FlashSwiGlu 2 * hidden overflow".into()))?;
        let gate_up_proj = ff.linear("gate_up_proj", cfg.dim, two_hidden)?;
        let down = ff.linear("down", cfg.hidden, cfg.dim)?;
        Ok(Self { gate_up_proj, down })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let gu = self.gate_up_proj.forward(ctx, x)?;
        self.down.forward_with_swiglu_prologue(ctx, &gu, true)
    }
}

/// One `FlashVSR` transformer block (`backbone.blocks.{i}`, 18 tensors).
#[derive(Debug)]
pub struct FlashBlock {
    pub attention_norm: RMSNorm,
    pub attention: FlashAttention,
    pub feed_forward_norm: RMSNorm,
    pub feed_forward: FlashSwiGlu,
}

impl FlashBlock {
    fn load(loader: &WeightLoader, cfg: &FlashVsrConfig) -> Result<Self> {
        let attention_norm = loader.rms_norm("attention_norm", cfg.dim, cfg.norm_eps)?;
        let attention = FlashAttention::load(loader, cfg)?;
        let feed_forward_norm = loader.rms_norm("feed_forward_norm", cfg.dim, cfg.norm_eps)?;
        let feed_forward = FlashSwiGlu::load(loader, cfg)?;
        Ok(Self {
            attention_norm,
            attention,
            feed_forward_norm,
            feed_forward,
        })
    }
}

/// Low-resolution RGB frame encoder (`lr_encoder`: three 3×3 convs with strides 2, 2, 1 + 1×1 + RMSNorm).
#[derive(Debug)]
pub struct FlashLrEncoder {
    pub conv0: Conv2d,
    pub conv2: Conv2d,
    pub conv4: Conv2d,
    pub conv6: Conv2d,
    pub norm: RMSNorm,
}

impl FlashLrEncoder {
    fn load(loader: &WeightLoader, cfg: &FlashVsrConfig) -> Result<Self> {
        let lr = loader.pp("lr_encoder");
        let layers = lr.pp("layers");
        let [c0, c1, c2] = cfg.encoder_channels;
        let conv0 = layers.conv2d(
            "0",
            Conv2dConfig::new(3, c0, (3, 3))
                .with_stride((2, 2))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        let conv2 = layers.conv2d(
            "2",
            Conv2dConfig::new(c0, c1, (3, 3))
                .with_stride((2, 2))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        let conv4 = layers.conv2d(
            "4",
            Conv2dConfig::new(c1, c2, (3, 3))
                .with_stride((1, 1))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        let conv6 = layers.conv2d(
            "6",
            Conv2dConfig::new(c2, cfg.dim, (1, 1))
                .with_stride((1, 1))
                .with_padding((0, 0))
                .with_bias(true),
        )?;
        let norm = lr.rms_norm("norm", cfg.dim, cfg.norm_eps)?;
        Ok(Self {
            conv0,
            conv2,
            conv4,
            conv6,
            norm,
        })
    }

    /// Encode `[B, 3, H, W]` (`H, W` multiples of 4) -> `[B, (H/4)*(W/4), dim]` using native NHWC
    /// cuDNN 9 Tensor Core convolutions + zero-copy flatten (`[B, th, tw, dim] -> [B, th*tw, dim]`).
    fn forward(&self, ctx: &StepCtx, frame: &Tensor) -> Result<(Tensor, usize, usize)> {
        let batch = frame.dim(0)?;
        let x = frame.to_layout(ctx, Layout::Nhwc)?;
        let x = nn::silu(ctx, &self.conv0.forward(ctx, &x)?)?.with_layout(Layout::Nhwc);
        let x = nn::silu(ctx, &self.conv2.forward(ctx, &x)?)?.with_layout(Layout::Nhwc);
        let x = nn::silu(ctx, &self.conv4.forward(ctx, &x)?)?.with_layout(Layout::Nhwc);
        let x = self.conv6.forward(ctx, &x)?;
        let (th, tw, dim) = (x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let tokens = th
            .checked_mul(tw)
            .ok_or_else(|| Error::Config("FlashLrEncoder th * tw overflow".into()))?;
        let flat = x.view([batch, tokens, dim])?;
        let out = self.norm.forward(ctx, &flat)?;
        Ok((out, th, tw))
    }
}

/// Keyframe latent encoder (`condition_encoder`: 1×1 conv + RMSNorm).
#[derive(Debug)]
pub struct FlashConditionEncoder {
    pub projection: Conv2d,
    pub norm: RMSNorm,
}

impl FlashConditionEncoder {
    fn load(loader: &WeightLoader, cfg: &FlashVsrConfig) -> Result<Self> {
        let ce = loader.pp("condition_encoder");
        let projection = ce.conv2d(
            "projection",
            Conv2dConfig::new(cfg.condition_channels, cfg.dim, (1, 1))
                .with_stride((1, 1))
                .with_padding((0, 0))
                .with_bias(true),
        )?;
        let norm = ce.rms_norm("norm", cfg.dim, cfg.norm_eps)?;
        Ok(Self { projection, norm })
    }

    /// Encode `[B, condition_channels, h, w]` -> `[B, h*w, dim]` via zero-transpose 1×1 NHWC conv.
    fn forward(&self, ctx: &StepCtx, latent: &Tensor) -> Result<Tensor> {
        let (batch, h, w) = (latent.dim(0)?, latent.dim(2)?, latent.dim(3)?);
        let lat_nhwc = latent.to_layout(ctx, Layout::Nhwc)?;
        let x = self.projection.forward(ctx, &lat_nhwc)?;
        let dim = x.dim(3)?;
        let tokens = h
            .checked_mul(w)
            .ok_or_else(|| Error::Config("FlashConditionEncoder h * w overflow".into()))?;
        let flat = x.view([batch, tokens, dim])?;
        self.norm.forward(ctx, &flat)
    }
}

/// Pinned non-block shared modules of `FlashVSR` (20 tensors).
#[derive(Debug)]
pub struct FlashShared {
    pub lr_encoder: FlashLrEncoder,
    pub condition_encoder: FlashConditionEncoder,
    pub video_type_embedding: WeightTensor,
    pub condition_type_embedding: WeightTensor,
    pub spatial_head: Linear,
    pub residual_projection: Linear,
    /// Training-only direct-RGB head registered for exact 200/200 checkpoint bijection (skipped at inference).
    pub condition_rgb_projection: Linear,
}

/// Complete 200-tensor `FlashVSR` streaming decoder.
#[derive(Debug)]
pub struct FlashVsr {
    pub config: FlashVsrConfig,
    pub shared: PinnedModule<FlashShared>,
    pub blocks: StreamedBlocks<FlashBlock>,
}

impl FlashVsr {
    /// Load `FlashVSR` weights through `strassen::v1::weights::WeightLoader` (exact 200 tensors
    /// for [`FlashVsrConfig::canonical`], BF16-ready on CUDA).
    pub fn load(loader: &WeightLoader, config: &FlashVsrConfig) -> Result<Self> {
        config.validate()?;
        let res_channels = config.residual_out_channels()?;

        let shared = loader.pinned_group("flash_shared", |l| {
            let lr_encoder = FlashLrEncoder::load(l, config)?;
            let condition_encoder = FlashConditionEncoder::load(l, config)?;
            let video_type_embedding = l.tensor("video_type_embedding", [1, 1, config.dim])?;
            let condition_type_embedding =
                l.tensor("condition_type_embedding", [1, 1, config.dim])?;
            let spatial_head =
                l.pp("spatial_head")
                    .linear_bias_no_quant("0", config.dim, config.spatial_head_dim)?;
            let residual_projection = l.linear_bias_no_quant(
                "residual_projection",
                config.spatial_head_dim,
                res_channels,
            )?;
            let condition_rgb_projection = l.linear_bias_no_quant(
                "condition_rgb_projection",
                config.spatial_head_dim,
                res_channels,
            )?;
            Ok(FlashShared {
                lr_encoder,
                condition_encoder,
                video_type_embedding,
                condition_type_embedding,
                spatial_head,
                residual_projection,
                condition_rgb_projection,
            })
        })?;

        let blocks = loader.streamed_blocks(
            config.depth,
            |i| format!("backbone.blocks.{i}"),
            |i, l| FlashBlock::load(&l.pp(format!("backbone.blocks.{i}")), config),
        )?;

        Ok(Self {
            config: config.clone(),
            shared,
            blocks,
        })
    }

    /// Prime one keyframe latent `[B, condition_channels, h, w]` through all `FlashVSR` blocks,
    /// returning its persistent normalized, unrotated [`FlashCondition`] K/V pairs.
    pub fn condition(&mut self, ctx: &mut StepCtx, latent: &Tensor) -> Result<FlashCondition> {
        latent.validate_live()?;
        if latent.ndim() != 4 {
            return Err(Error::Config(format!(
                "FlashVsr::condition expects 4D [B, C, H, W] latent, got {:?}",
                latent.shape()
            )));
        }
        let (batch, c, h, w) = (latent.dim(0)?, latent.dim(1)?, latent.dim(2)?, latent.dim(3)?);
        if batch == 0 || h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "FlashVsr::condition requires positive batch/height/width, got {:?}",
                latent.shape()
            )));
        }
        if c != self.config.condition_channels {
            return Err(Error::Config(format!(
                "FlashVsr::condition latent channels {c} != configured {}",
                self.config.condition_channels
            )));
        }
        let tokens = h
            .checked_mul(w)
            .ok_or_else(|| Error::Config("FlashVsr::condition h * w overflow".into()))?;
        let dtype = latent.dtype();
        let dim = self.config.dim;

        let cond_kv = ctx.scope_mut(|cond_ctx| {
            let mut x = cond_ctx.alloc([batch, tokens, dim], dtype)?;
            self.shared.with_pinned(cond_ctx, |shared| {
                let encoded = shared.condition_encoder.forward(cond_ctx, latent)?;
                let typed = add_broadcast_token_bias(
                    cond_ctx,
                    &encoded,
                    shared.condition_type_embedding.as_tensor(),
                )?;
                nn::copy_into(cond_ctx, &typed, &mut x)
            })?;

            let rope = build_flash_rope_table(
                cond_ctx,
                self.config.rope_spans,
                self.config.rope_theta,
                h,
                w,
                &[0],
            )?;
            let cond_windows = [self.config.cond_window];
            let mut cond_kv: Vec<(Tensor, Tensor)> = Vec::with_capacity(self.config.depth);

            self.blocks.for_each(cond_ctx, None, |s, _idx, block| {
                s.scope(|bs| {
                    let h_norm = block.attention_norm.forward(bs, &x)?;
                    let (mut q, mut k, v) = block.attention.project(bs, &h_norm, true)?;
                    // Persist unrotated normalized (k, v) before applying RoPE.
                    cond_kv.push((persist_tensor(bs, &k)?, persist_tensor(bs, &v)?));

                    rope.apply_in_place(bs, &mut q, None)?;
                    rope.apply_in_place(bs, &mut k, None)?;
                    let y = local_attention(bs, &q, &k, &v, h, w, &cond_windows)?;
                    let attn_out = block.attention.out_proj(bs, &y)?;
                    nn::add_in_place(bs, &mut x, &attn_out)?;

                    let ff_in = block.feed_forward_norm.forward(bs, &x)?;
                    let ff_out = block.feed_forward.forward(bs, &ff_in)?;
                    nn::add_in_place(bs, &mut x, &ff_out)?;
                    Ok(())
                })
            })?;

            Ok(cond_kv)
        })?;

        Ok(FlashCondition {
            id: NEXT_FLASH_CONDITION_ID.fetch_add(1, Ordering::Relaxed),
            kv: cond_kv,
            height: h,
            width: w,
        })
    }

    /// Prime one keyframe latent `[B, condition_channels, h, w]` through all `FlashVSR` blocks
    /// using a reusable [`FlashConditionCache`] (fixed-VA persistent `x`, `out_kv`, cached 3D
    /// RoPE, and `StepGraph` CUDA graph capture/replay across keyframes & warm requests).
    pub fn condition_cached(
        &mut self,
        ctx: &mut StepCtx,
        latent: &Tensor,
        cache: &mut FlashConditionCache,
    ) -> Result<FlashCondition> {
        latent.validate_live()?;
        if latent.ndim() != 4 {
            return Err(Error::Config(format!(
                "FlashVsr::condition_cached expects 4D [B, C, H, W] latent, got {:?}",
                latent.shape()
            )));
        }
        let (batch, c, h, w) = (latent.dim(0)?, latent.dim(1)?, latent.dim(2)?, latent.dim(3)?);
        if batch == 0 || h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "FlashVsr::condition_cached requires positive batch/height/width, got {:?}",
                latent.shape()
            )));
        }
        if c != self.config.condition_channels {
            return Err(Error::Config(format!(
                "FlashVsr::condition_cached latent channels {c} != configured {}",
                self.config.condition_channels
            )));
        }
        let _tokens = h
            .checked_mul(w)
            .ok_or_else(|| Error::Config("FlashVsr::condition_cached h * w overflow".into()))?;
        let dtype = latent.dtype();
        let dim = self.config.dim;

        let key = FlashConditionKey { batch, h, w, dtype };
        cache.ensure_state(ctx, &self.config, key)?;
        let state = cache
            .state
            .as_mut()
            .expect("FlashConditionState ensured above");

        // 1. Encode keyframe latent into fixed-VA `state.x` inside a bounded scratch scope so
        //    the scratch cursor entering `for_each_with_geometry` is invariant across calls.
        self.shared.with_pinned(ctx, |shared| {
            ctx.scope(|s| {
                let encoded = shared.condition_encoder.forward(s, latent)?;
                let typed = add_broadcast_token_bias(
                    s,
                    &encoded,
                    shared.condition_type_embedding.as_tensor(),
                )?;
                nn::copy_into(s, &typed, &mut state.x)
            })
        })?;

        // 2. Execute all `depth` blocks through `StepGraph` over fixed-VA `state.x` & `state.out_kv`.
        let cond_windows = [self.config.cond_window];
        let arena_id = ctx.scratch().arena_id();
        let geom = geometry_hash(&[
            (arena_id & 0xffff_ffff) as usize,
            (arena_id >> 32) as usize,
            ctx.scratch().capacity_bytes(),
            ctx.scratch().cursor(),
            batch,
            h,
            w,
            dim,
            self.config.depth,
        ]);

        let state_x = &mut state.x;
        let out_kv = &mut state.out_kv;
        let rope = &state.rope;
        let graph = &mut state.graph;

        self.blocks
            .for_each_with_geometry(ctx, geom, Some(graph), |s, block_idx, block| {
                s.scope(|bs| {
                    let h_norm = block.attention_norm.forward(bs, state_x)?;
                    let (mut q, mut k, v) = block.attention.project(bs, &h_norm, true)?;
                    // Copy unrotated normalized `(k, v)` into fixed-VA `out_kv` (zero alloc inside graph).
                    nn::copy_into(bs, &k, &mut out_kv[block_idx].0)?;
                    nn::copy_into(bs, &v, &mut out_kv[block_idx].1)?;

                    rope.apply_in_place(bs, &mut q, None)?;
                    rope.apply_in_place(bs, &mut k, None)?;
                    let y = local_attention(bs, &q, &k, &v, h, w, &cond_windows)?;
                    let attn_out = block.attention.out_proj(bs, &y)?;
                    nn::add_in_place(bs, state_x, &attn_out)?;

                    let ff_in = block.feed_forward_norm.forward(bs, state_x)?;
                    let ff_out = block.feed_forward.forward(bs, &ff_in)?;
                    nn::add_in_place(bs, state_x, &ff_out)?;
                    Ok(())
                })
            })?;

        // 3. Copy fixed-VA `state.out_kv` into independent persistent `FlashCondition` tensors
        //    outside graph capture so `start_cond` and `end_cond` coexist safely.
        let mut cond_kv: Vec<(Tensor, Tensor)> = Vec::with_capacity(self.config.depth);
        for (k, v) in &state.out_kv {
            cond_kv.push((persist_tensor(ctx, k)?, persist_tensor(ctx, v)?));
        }

        Ok(FlashCondition {
            id: NEXT_FLASH_CONDITION_ID.fetch_add(1, Ordering::Relaxed),
            kv: cond_kv,
            height: h,
            width: w,
        })
    }

    /// Execute one streaming frame decode using a reusable [`FlashDecodeCache`] (fixed-VA
    /// persistent buffers, cached 3D RoPE tables, zero per-frame `cuMemAlloc`/`cuMemFree`
    /// history churn, and `StepGraph` CUDA graph capture/replay across frames `1..N`).
    ///
    /// Returns `(upscaled_4x [B, 3, 4*H, 4*W], next_hist_frames)`. Pass `prev_state_key` from the
    /// prior frame in the same streaming window (or `None` at window start) so the prior frame's
    /// history K/V is copied directly via async D2D into fixed-VA `hist_in_kv`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_cached(
        &mut self,
        ctx: &mut StepCtx,
        frame: &Tensor,
        start: &FlashCondition,
        end: &FlashCondition,
        hist_frames: usize,
        prev_key: Option<FlashDecodeKey>,
        cache: &mut FlashDecodeCache,
    ) -> Result<(Tensor, usize, FlashDecodeKey)> {
        frame.validate_live()?;
        if frame.ndim() != 4 {
            return Err(Error::Config(format!(
                "FlashVsr::decode_cached expects 4D [B, 3, H, W] frame, got {:?}",
                frame.shape()
            )));
        }
        let (batch, c, h, w) = (frame.dim(0)?, frame.dim(1)?, frame.dim(2)?, frame.dim(3)?);
        if batch == 0 || c != 3 {
            return Err(Error::Config(format!(
                "FlashVsr::decode_cached expects [B>=1, 3, H, W] frame, got {:?}",
                frame.shape()
            )));
        }
        if h == 0
            || w == 0
            || !h.is_multiple_of(FLASH_ENCODER_SCALE)
            || !w.is_multiple_of(FLASH_ENCODER_SCALE)
        {
            return Err(Error::Config(format!(
                "FlashVsr::decode_cached frame spatial dims ({h}, {w}) must be positive multiples of {FLASH_ENCODER_SCALE}"
            )));
        }
        let th = h / FLASH_ENCODER_SCALE;
        let tw = w / FLASH_ENCODER_SCALE;
        let tokens = th
            .checked_mul(tw)
            .ok_or_else(|| Error::Config("FlashVsr::decode_cached th * tw overflow".into()))?;
        if start.num_blocks() != self.config.depth
            || end.num_blocks() != self.config.depth
            || start.height() != th
            || start.width() != tw
            || end.height() != th
            || end.width() != tw
        {
            return Err(Error::Config(format!(
                "FlashVsr::decode_cached condition mismatch: expected depth={} grid=({th},{tw})",
                self.config.depth,
            )));
        }

        let dtype = frame.dtype();
        let dim = self.config.dim;
        let keep_hist = self.config.history_frames;
        let next_hist_frames = (hist_frames + 1).min(keep_hist);
        let key = FlashDecodeKey {
            batch,
            th,
            tw,
            hist_frames,
            dtype,
        };

        // Ensure fixed-VA persistent state exists for this `(batch, th, tw, hist_frames, dtype)`.
        cache.ensure_state(ctx, &self.config, key, next_hist_frames)?;

        // Copy prior frame's `hist_out_kv` -> current `hist_in_kv` with ZERO `cuMemAlloc` churn.
        if hist_frames > 0 {
            let pk = prev_key.ok_or_else(|| {
                Error::Config("FlashVsr::decode_cached hist_frames > 0 requires prev_key".into())
            })?;
            cache.transfer_history(ctx, pk, key)?;
        }

        let state = cache
            .states
            .get_mut(&key)
            .expect("FlashDecodeState ensured above");

        // Copy endpoint conditions only when `(start, end)` change (once per 16-frame window!).
        if state.loaded_cond_ids != Some((start.id(), end.id())) {
            for i in 0..self.config.depth {
                let (sk, sv) = start.kv(i)?;
                let (ek, ev) = end.kv(i)?;
                nn::copy_into(ctx, sk, &mut state.start_kv[i].0)?;
                nn::copy_into(ctx, sv, &mut state.start_kv[i].1)?;
                nn::copy_into(ctx, ek, &mut state.end_kv[i].0)?;
                nn::copy_into(ctx, ev, &mut state.end_kv[i].1)?;
            }
            state.loaded_cond_ids = Some((start.id(), end.id()));
        }

        // 1. Encode LR frame -> fixed-VA `state.x`.
        self.shared.with_pinned(ctx, |shared| {
            ctx.scope(|s| {
                let (encoded, enc_th, enc_tw) = shared.lr_encoder.forward(s, frame)?;
                if enc_th != th || enc_tw != tw {
                    return Err(Error::Config(format!(
                        "FlashVsr::decode_cached lr_encoder grid ({enc_th}, {enc_tw}) != ({th}, {tw})"
                    )));
                }
                let typed = add_broadcast_token_bias(
                    s,
                    &encoded,
                    shared.video_type_embedding.as_tensor(),
                )?;
                nn::copy_into(s, &typed, &mut state.x)
            })
        })?;

        // 2. Run all `depth` transformer blocks through `StepGraph` over fixed-VA persistent state.
        let mut windows: Vec<SpatialWindow> = Vec::with_capacity(2 + hist_frames + 1);
        windows.push(self.config.cond_window);
        windows.push(self.config.cond_window);
        for _ in 0..=hist_frames {
            windows.push(self.config.video_window);
        }
        let arena_id = ctx.scratch().arena_id();
        let geom = geometry_hash(&[
            (arena_id & 0xffff_ffff) as usize,
            (arena_id >> 32) as usize,
            ctx.scratch().capacity_bytes(),
            ctx.scratch().cursor(),
            batch,
            th,
            tw,
            hist_frames,
            dim,
            self.config.depth,
        ]);

        let state_x = &mut state.x;
        let start_kv = &state.start_kv;
        let end_kv = &state.end_kv;
        let hist_in_kv = &state.hist_in_kv;
        let hist_out_kv = &mut state.hist_out_kv;
        let q_rope = &state.q_rope;
        let k_rope = &state.k_rope;
        let graph = &mut state.graph;

        self.blocks
            .for_each_with_geometry(ctx, geom, Some(graph), |s, block_idx, block| {
                s.scope(|bs| {
                    let h_norm = block.attention_norm.forward(bs, state_x)?;
                    let (mut q, k_cur, v_cur) = block.attention.project(bs, &h_norm, false)?;

                    let (k_vid, v_vid) = if hist_frames > 0 {
                        let (ref hk, ref hv) = hist_in_kv[block_idx];
                        (nn::cat(bs, &[hk, &k_cur], 1)?, nn::cat(bs, &[hv, &v_cur], 1)?)
                    } else {
                        (k_cur, v_cur)
                    };

                    if next_hist_frames > 0 {
                        let keep_tokens = next_hist_frames * tokens;
                        let vid_len = k_vid.dim(1)?;
                        let start_tok = vid_len - keep_tokens;
                        let k_tail = k_vid.narrow(1, start_tok, keep_tokens)?;
                        let v_tail = v_vid.narrow(1, start_tok, keep_tokens)?;
                        nn::copy_into(bs, &k_tail, &mut hist_out_kv[block_idx].0)?;
                        nn::copy_into(bs, &v_tail, &mut hist_out_kv[block_idx].1)?;
                    }

                    let (ref sk, ref sv) = start_kv[block_idx];
                    let (ref ek, ref ev) = end_kv[block_idx];
                    let mut k_all = nn::cat(bs, &[sk, ek, &k_vid], 1)?;
                    let v_all = nn::cat(bs, &[sv, ev, &v_vid], 1)?;

                    q_rope.apply_in_place(bs, &mut q, None)?;
                    k_rope.apply_in_place(bs, &mut k_all, None)?;

                    let y = local_attention(bs, &q, &k_all, &v_all, th, tw, &windows)?;
                    let attn_out = block.attention.out_proj(bs, &y)?;
                    nn::add_in_place(bs, state_x, &attn_out)?;

                    let ff_in = block.feed_forward_norm.forward(bs, state_x)?;
                    let ff_out = block.feed_forward.forward(bs, &ff_in)?;
                    nn::add_in_place(bs, state_x, &ff_out)?;
                    Ok(())
                })
            })?;

        // 3. Residual output head: GPU bicubic_4x(frame) + pixel_shuffle_2d(residual, 16).
        let scale = self.config.upscale_factor;
        let shuffle = self.config.shuffle_factor()?;
        let res_channels = self.config.residual_out_channels()?;
        let out_h = h
            .checked_mul(scale)
            .ok_or_else(|| Error::Config("FlashVsr output height overflow".into()))?;
        let out_w = w
            .checked_mul(scale)
            .ok_or_else(|| Error::Config("FlashVsr output width overflow".into()))?;

        let upscaled = self.shared.with_pinned(ctx, |shared| {
            ctx.scoped_out([batch, 3, out_h, out_w], dtype, |s, out| {
                let sp = nn::silu(s, &shared.spatial_head.forward(s, &state.x)?)?;
                let res_tok = shared.residual_projection.forward(s, &sp)?;
                let res_nchw = nn::contiguous(s, &res_tok.transpose(1, 2)?)?
                    .view([batch, res_channels, th, tw])?;
                let residual = nn::pixel_shuffle_2d(s, &res_nchw, shuffle)?;
                let mut bicubic = if s.engine().is_dry_run() {
                    s.alloc([batch, 3, out_h, out_w], frame.dtype())?
                        .with_layout(Layout::Nchw)
                } else {
                    nn::interpolate_2d_bicubic(s, frame, out_h, out_w, false)?
                };
                nn::add_in_place(s, &mut bicubic, &residual)?;
                nn::copy_into(s, &bicubic, out)
            })
            .map(|t| t.with_layout(Layout::Nchw))
        })?;

        Ok((upscaled, next_hist_frames, key))
    }

    /// Upscale one low-resolution frame `[B, 3, H, W]` (`H, W` positive multiples of 4) by
    /// `upscale_factor` (`4×`), conditioned on endpoint keyframes `(start, end)` and previous
    /// frame `history`.
    ///
    /// Output is `interpolate_2d_bicubic(frame, 4×) + pixel_shuffle_2d(residual, 16)` in
    /// `[B, 3, H * 4, W * 4]`, paired with the updated [`FlashHistory`] for the next frame.
    pub fn decode(
        &mut self,
        ctx: &mut StepCtx,
        frame: &Tensor,
        start: &FlashCondition,
        end: &FlashCondition,
        history: &FlashHistory,
    ) -> Result<(Tensor, FlashHistory)> {
        frame.validate_live()?;
        if frame.ndim() != 4 {
            return Err(Error::Config(format!(
                "FlashVsr::decode expects 4D [B, 3, H, W] frame, got {:?}",
                frame.shape()
            )));
        }
        let (batch, c, h, w) = (frame.dim(0)?, frame.dim(1)?, frame.dim(2)?, frame.dim(3)?);
        if batch == 0 || c != 3 {
            return Err(Error::Config(format!(
                "FlashVsr::decode expects [B>=1, 3, H, W] frame, got {:?}",
                frame.shape()
            )));
        }
        if h == 0
            || w == 0
            || !h.is_multiple_of(FLASH_ENCODER_SCALE)
            || !w.is_multiple_of(FLASH_ENCODER_SCALE)
        {
            return Err(Error::Config(format!(
                "FlashVsr::decode frame spatial dims ({h}, {w}) must be positive multiples of {FLASH_ENCODER_SCALE}"
            )));
        }
        let th = h / FLASH_ENCODER_SCALE;
        let tw = w / FLASH_ENCODER_SCALE;
        let tokens = th
            .checked_mul(tw)
            .ok_or_else(|| Error::Config("FlashVsr::decode th * tw overflow".into()))?;
        if start.num_blocks() != self.config.depth
            || end.num_blocks() != self.config.depth
            || start.height() != th
            || start.width() != tw
            || end.height() != th
            || end.width() != tw
        {
            return Err(Error::Config(format!(
                "FlashVsr::decode condition mismatch: expected depth={} grid=({th},{tw}), got start=(depth={},grid=({},{})) end=(depth={},grid=({},{}))",
                self.config.depth,
                start.num_blocks(),
                start.height(),
                start.width(),
                end.num_blocks(),
                end.height(),
                end.width()
            )));
        }
        if !history.is_empty()
            && (history.kv.len() != self.config.depth || history.grid() != (th, tw))
        {
            return Err(Error::Config(format!(
                "FlashVsr::decode history mismatch: expected depth={} grid=({th},{tw}), got depth={} grid={:?}",
                self.config.depth,
                history.kv.len(),
                history.grid()
            )));
        }

        let dtype = frame.dtype();
        let dim = self.config.dim;
        let hist_frames = history.frames();
        let keep_hist = self.config.history_frames;

        // 1. Encode LR frame -> [B, th*tw, dim] + video_type_embedding.
        let mut x = ctx.alloc([batch, tokens, dim], dtype)?;
        self.shared.with_pinned(ctx, |shared| {
            let (encoded, enc_th, enc_tw) = shared.lr_encoder.forward(ctx, frame)?;
            if enc_th != th || enc_tw != tw {
                return Err(Error::Config(format!(
                    "FlashVsr::decode lr_encoder grid ({enc_th}, {enc_tw}) != ({th}, {tw})"
                )));
            }
            let typed = add_broadcast_token_bias(
                ctx,
                &encoded,
                shared.video_type_embedding.as_tensor(),
            )?;
            nn::copy_into(ctx, &typed, &mut x)
        })?;

        // 2. Build 3D RoPE tables: q at [0]; k at [0, 0, -hist_frames, ..., -1, 0].
        let q_rope = build_flash_rope_table(
            ctx,
            self.config.rope_spans,
            self.config.rope_theta,
            th,
            tw,
            &[0],
        )?;
        let mut k_frame_indices: Vec<isize> = Vec::with_capacity(2 + hist_frames + 1);
        k_frame_indices.push(0);
        k_frame_indices.push(0);
        for t in -(hist_frames as isize)..=0 {
            k_frame_indices.push(t);
        }
        let k_rope = build_flash_rope_table(
            ctx,
            self.config.rope_spans,
            self.config.rope_theta,
            th,
            tw,
            &k_frame_indices,
        )?;

        let mut windows: Vec<SpatialWindow> = Vec::with_capacity(2 + hist_frames + 1);
        windows.push(self.config.cond_window);
        windows.push(self.config.cond_window);
        for _ in 0..=hist_frames {
            windows.push(self.config.video_window);
        }

        // 3. Streamed transformer blocks with bounded per-block scratch via `s.scope(...)`.
        let next_hist_frames = (hist_frames + 1).min(keep_hist);
        let mut made_hist: Vec<(Tensor, Tensor)> = if next_hist_frames > 0 {
            Vec::with_capacity(self.config.depth)
        } else {
            Vec::new()
        };

        self.blocks.for_each(ctx, None, |s, block_idx, block| {
            s.scope(|bs| {
                let h_norm = block.attention_norm.forward(bs, &x)?;
                let (mut q, k_cur, v_cur) = block.attention.project(bs, &h_norm, false)?;

                let (k_vid, v_vid) = if !history.is_empty() {
                    let (hk, hv) = history.kv(block_idx)?;
                    (nn::cat(bs, &[hk, &k_cur], 1)?, nn::cat(bs, &[hv, &v_cur], 1)?)
                } else {
                    (k_cur, v_cur)
                };

                if next_hist_frames > 0 {
                    let keep_tokens = next_hist_frames
                        .checked_mul(tokens)
                        .ok_or_else(|| Error::Config("FlashVsr history token overflow".into()))?;
                    let vid_len = k_vid.dim(1)?;
                    let start_tok = vid_len - keep_tokens;
                    let k_tail = k_vid.narrow(1, start_tok, keep_tokens)?;
                    let v_tail = v_vid.narrow(1, start_tok, keep_tokens)?;
                    made_hist.push((persist_tensor(bs, &k_tail)?, persist_tensor(bs, &v_tail)?));
                }

                let (sk, sv) = start.kv(block_idx)?;
                let (ek, ev) = end.kv(block_idx)?;
                let mut k_all = nn::cat(bs, &[sk, ek, &k_vid], 1)?;
                let v_all = nn::cat(bs, &[sv, ev, &v_vid], 1)?;

                q_rope.apply_in_place(bs, &mut q, None)?;
                k_rope.apply_in_place(bs, &mut k_all, None)?;

                let y = local_attention(bs, &q, &k_all, &v_all, th, tw, &windows)?;
                let attn_out = block.attention.out_proj(bs, &y)?;
                nn::add_in_place(bs, &mut x, &attn_out)?;

                let ff_in = block.feed_forward_norm.forward(bs, &x)?;
                let ff_out = block.feed_forward.forward(bs, &ff_in)?;
                nn::add_in_place(bs, &mut x, &ff_out)?;
                Ok(())
            })
        })?;

        // 4. Residual output head: bicubic_4x(frame) + pixel_shuffle_2d(residual_proj(silu(spatial_head(x))), 16).
        let scale = self.config.upscale_factor;
        let shuffle = self.config.shuffle_factor()?;
        let res_channels = self.config.residual_out_channels()?;
        let out_h = h
            .checked_mul(scale)
            .ok_or_else(|| Error::Config("FlashVsr output height overflow".into()))?;
        let out_w = w
            .checked_mul(scale)
            .ok_or_else(|| Error::Config("FlashVsr output width overflow".into()))?;

        let upscaled = self.shared.with_pinned(ctx, |shared| {
            ctx.scoped_out([batch, 3, out_h, out_w], dtype, |s, out| {
                let sp = nn::silu(s, &shared.spatial_head.forward(s, &x)?)?;
                let res_tok = shared.residual_projection.forward(s, &sp)?;
                let res_nchw = nn::contiguous(s, &res_tok.transpose(1, 2)?)?
                    .view([batch, res_channels, th, tw])?;
                let residual = nn::pixel_shuffle_2d(s, &res_nchw, shuffle)?;
                let mut bicubic = if s.engine().is_dry_run() {
                    s.alloc([batch, 3, out_h, out_w], frame.dtype())?
                        .with_layout(Layout::Nchw)
                } else {
                    nn::interpolate_2d_bicubic(s, frame, out_h, out_w, false)?
                };
                nn::add_in_place(s, &mut bicubic, &residual)?;
                nn::copy_into(s, &bicubic, out)
            })
            .map(|t| t.with_layout(Layout::Nchw))
        })?;

        let next_history = if next_hist_frames > 0 {
            FlashHistory {
                kv: made_hist,
                frames: next_hist_frames,
                height: th,
                width: tw,
            }
        } else {
            FlashHistory::empty()
        };

        Ok((upscaled, next_history))
    }
}

/// Exclusive `StepGraph` slot-namespace ranges for RelayVSR caches sharing one `Engine`:
/// - `FlashDecodeCache`: `0x0000..0x4000`
/// - `FlashConditionCache`: `0x4000..0x8000`
/// - `WanKeyframeCache`: `0x8000..0xFFFF`
const FLASH_DECODE_NS_LIMIT: u16 = 0x4000;
const FLASH_CONDITION_NS_BASE: u16 = 0x4000;
const FLASH_CONDITION_NS_LIMIT: u16 = 0x8000;

/// Geometry key for a cached fixed-VA [`FlashConditionCache`] entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlashConditionKey {
    pub batch: usize,
    pub h: usize,
    pub w: usize,
    pub dtype: DType,
}

/// Field declaration order is safety-critical: `graph` MUST drop before persistent tensors so
/// `cuGraphExecDestroy` always runs before freeing any device VAs baked into the graph.
#[derive(Debug)]
struct FlashConditionState {
    graph: StepGraph,
    key: FlashConditionKey,
    x: Tensor,
    out_kv: Vec<(Tensor, Tensor)>,
    rope: RopeTable,
}

/// Persistent fixed-VA state & `StepGraph` cache for [`FlashVsr::condition_cached`].
///
/// Retains one fixed-VA state for the active `(batch, h, w, dtype)` geometry so repeated keyframe
/// conditioning calls (within a video and across warm requests) capture and replay `FlashVSR`'s
/// transformer blocks via CUDA graphs with zero per-block `cuMemAlloc` churn.
#[derive(Debug)]
pub struct FlashConditionCache {
    state: Option<FlashConditionState>,
    use_graphs: bool,
    next_slot_namespace: u16,
}

impl FlashConditionCache {
    /// Create a fresh condition cache with CUDA graph capture controlled by `use_graphs`.
    pub fn new(use_graphs: bool) -> Self {
        Self {
            state: None,
            use_graphs,
            next_slot_namespace: FLASH_CONDITION_NS_BASE,
        }
    }

    /// True when no persistent condition state is currently allocated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.state.is_none()
    }

    /// Return the unique `StepGraph` slot namespace assigned to `key`, if currently cached.
    pub fn slot_namespace(&self, key: &FlashConditionKey) -> Option<u16> {
        self.state
            .as_ref()
            .filter(|st| &st.key == key)
            .map(|st| st.graph.slot_namespace())
    }

    /// Return aggregate `StepGraph` statistics for `key`, if currently cached.
    pub fn graph_stats(&self, key: &FlashConditionKey) -> Option<strassen::graph::GraphStats> {
        self.state
            .as_ref()
            .filter(|st| &st.key == key)
            .map(|st| st.graph.stats())
    }

    /// Invalidate any captured `StepGraph` and release all persistent condition buffers cleanly.
    pub fn clear(&mut self) {
        if let Some(ref mut st) = self.state {
            st.graph.invalidate_all();
        }
        self.state = None;
        self.next_slot_namespace = FLASH_CONDITION_NS_BASE;
    }

    fn ensure_state(
        &mut self,
        ctx: &StepCtx,
        cfg: &FlashVsrConfig,
        key: FlashConditionKey,
    ) -> Result<()> {
        if let Some(ref st) = self.state
            && st.key == key
            && st.graph.is_enabled() == self.use_graphs
        {
            return Ok(());
        }
        if self.state.is_some() {
            if ctx.engine().is_cuda() {
                ctx.engine().sync_compute()?;
            }
            self.clear();
        }

        let tokens = key.h * key.w;
        let x = ctx.alloc_persistent([key.batch, tokens, cfg.dim], key.dtype)?;
        let mut out_kv = Vec::with_capacity(cfg.depth);
        for _ in 0..cfg.depth {
            out_kv.push((
                ctx.alloc_persistent([key.batch, tokens, cfg.kv_heads, cfg.head_dim], key.dtype)?,
                ctx.alloc_persistent([key.batch, tokens, cfg.kv_heads, cfg.head_dim], key.dtype)?,
            ));
        }
        let rope = ctx.scope(|s| {
            let r = build_flash_rope_table(
                s,
                cfg.rope_spans,
                cfg.rope_theta,
                key.h,
                key.w,
                &[0],
            )?;
            strassen_components::rope::persist_rope(s, &r)
        })?;

        let ns = self.next_slot_namespace;
        let next_ns = ns.checked_add(1).ok_or_else(|| {
            Error::Schedule("FlashConditionCache exhausted StepGraph slot namespaces".into())
        })?;
        if next_ns > FLASH_CONDITION_NS_LIMIT {
            return Err(Error::Schedule(
                "FlashConditionCache exhausted StepGraph slot namespace range".into(),
            ));
        }
        self.next_slot_namespace = next_ns;

        self.state = Some(FlashConditionState {
            graph: StepGraph::with_slot_namespace(self.use_graphs, ns),
            key,
            x,
            out_kv,
            rope,
        });
        Ok(())
    }
}

/// Geometry + history-depth key for a cached fixed-VA [`FlashDecodeState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlashDecodeKey {
    pub batch: usize,
    pub th: usize,
    pub tw: usize,
    pub hist_frames: usize,
    pub dtype: DType,
}

/// Field declaration order is safety-critical: `graph` MUST drop before persistent tensors so
/// `cuGraphExecDestroy` always runs before freeing any device VAs baked into the graph.
#[derive(Debug)]
struct FlashDecodeState {
    graph: StepGraph,
    x: Tensor,
    start_kv: Vec<(Tensor, Tensor)>,
    end_kv: Vec<(Tensor, Tensor)>,
    hist_in_kv: Vec<(Tensor, Tensor)>,
    hist_out_kv: Vec<(Tensor, Tensor)>,
    q_rope: RopeTable,
    k_rope: RopeTable,
    loaded_cond_ids: Option<(u64, u64)>,
}

/// Per-stream reusable fixed-VA persistent state & `StepGraph` cache for [`FlashVsr::decode_cached`].
///
/// Holds at most one persistent state per `(batch, th, tw, hist_frames, dtype)` for the active
/// video geometry (typically 2 total: `hist_frames = 0` for window starts and `hist_frames = 1`
/// for frames `1..N`), eliminating all per-frame `cuMemAlloc`/`cuMemFree` history churn, per-frame
/// RoPE rebuilds, redundant endpoint condition copies, and eager CUDA launch overhead across
/// frames `1..N` and across warm pipeline invokes.
#[derive(Debug)]
pub struct FlashDecodeCache {
    states: HashMap<FlashDecodeKey, FlashDecodeState>,
    use_graphs: bool,
    next_slot_namespace: u16,
}

impl FlashDecodeCache {
    /// Create a fresh decode cache with CUDA graph capture controlled by `use_graphs`.
    pub fn new(use_graphs: bool) -> Self {
        Self {
            states: HashMap::new(),
            use_graphs,
            next_slot_namespace: 0,
        }
    }

    /// True when no persistent decode states are currently cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Invalidate all captured `StepGraph`s and release persistent decode buffers cleanly.
    pub fn clear(&mut self) {
        for st in self.states.values_mut() {
            st.graph.invalidate_all();
        }
        self.states.clear();
        self.next_slot_namespace = 0;
    }

    /// Return the unique `StepGraph` slot namespace assigned to `key`, if allocated.
    pub fn slot_namespace(&self, key: &FlashDecodeKey) -> Option<u16> {
        self.states.get(key).map(|st| st.graph.slot_namespace())
    }

    /// Return aggregate `StepGraph` statistics for `key`, if allocated.
    pub fn graph_stats(&self, key: &FlashDecodeKey) -> Option<strassen::graph::GraphStats> {
        self.states.get(key).map(|st| st.graph.stats())
    }

    fn ensure_state(
        &mut self,
        ctx: &StepCtx,
        cfg: &FlashVsrConfig,
        key: FlashDecodeKey,
        next_hist_frames: usize,
    ) -> Result<()> {
        if let Some(existing) = self.states.get(&key)
            && existing.graph.is_enabled() == self.use_graphs
        {
            return Ok(());
        }
        // If resolution/batch/dtype changed across warm calls, evict stale resolution states so
        // persistent VRAM stays bounded to one active video geometry.
        if let Some(first_key) = self.states.keys().next().copied()
            && (first_key.batch != key.batch
                || first_key.th != key.th
                || first_key.tw != key.tw
                || first_key.dtype != key.dtype)
        {
            if ctx.engine().is_cuda() {
                ctx.engine().sync_compute()?;
            }
            self.clear();
        }
        let tokens = key.th * key.tw;
        let x = ctx.alloc_persistent([key.batch, tokens, cfg.dim], key.dtype)?;

        let mut start_kv = Vec::with_capacity(cfg.depth);
        let mut end_kv = Vec::with_capacity(cfg.depth);
        let mut hist_in_kv = Vec::with_capacity(if key.hist_frames > 0 { cfg.depth } else { 0 });
        let mut hist_out_kv = Vec::with_capacity(if next_hist_frames > 0 { cfg.depth } else { 0 });

        for _ in 0..cfg.depth {
            start_kv.push((
                ctx.alloc_persistent([key.batch, tokens, cfg.kv_heads, cfg.head_dim], key.dtype)?,
                ctx.alloc_persistent([key.batch, tokens, cfg.kv_heads, cfg.head_dim], key.dtype)?,
            ));
            end_kv.push((
                ctx.alloc_persistent([key.batch, tokens, cfg.kv_heads, cfg.head_dim], key.dtype)?,
                ctx.alloc_persistent([key.batch, tokens, cfg.kv_heads, cfg.head_dim], key.dtype)?,
            ));
            if key.hist_frames > 0 {
                let h_tok = key.hist_frames * tokens;
                hist_in_kv.push((
                    ctx.alloc_persistent([key.batch, h_tok, cfg.kv_heads, cfg.head_dim], key.dtype)?,
                    ctx.alloc_persistent([key.batch, h_tok, cfg.kv_heads, cfg.head_dim], key.dtype)?,
                ));
            }
            if next_hist_frames > 0 {
                let nh_tok = next_hist_frames * tokens;
                hist_out_kv.push((
                    ctx.alloc_persistent(
                        [key.batch, nh_tok, cfg.kv_heads, cfg.head_dim],
                        key.dtype,
                    )?,
                    ctx.alloc_persistent(
                        [key.batch, nh_tok, cfg.kv_heads, cfg.head_dim],
                        key.dtype,
                    )?,
                ));
            }
        }

        let (q_rope, k_rope) = ctx.scope(|s| {
            let qr = build_flash_rope_table(
                s,
                cfg.rope_spans,
                cfg.rope_theta,
                key.th,
                key.tw,
                &[0],
            )?;
            let mut k_frame_indices: Vec<isize> = Vec::with_capacity(2 + key.hist_frames + 1);
            k_frame_indices.push(0);
            k_frame_indices.push(0);
            for t in -(key.hist_frames as isize)..=0 {
                k_frame_indices.push(t);
            }
            let kr = build_flash_rope_table(
                s,
                cfg.rope_spans,
                cfg.rope_theta,
                key.th,
                key.tw,
                &k_frame_indices,
            )?;
            let qr_p = strassen_components::rope::persist_rope(s, &qr)?;
            let kr_p = strassen_components::rope::persist_rope(s, &kr)?;
            Ok((qr_p, kr_p))
        })?;

        let ns = self.next_slot_namespace;
        let next_ns = ns.checked_add(1).ok_or_else(|| {
            Error::Schedule("FlashDecodeCache exhausted u16 StepGraph slot namespaces".into())
        })?;
        if next_ns > FLASH_DECODE_NS_LIMIT {
            return Err(Error::Schedule(
                "FlashDecodeCache exhausted StepGraph slot namespace range".into(),
            ));
        }
        self.next_slot_namespace = next_ns;

        self.states.insert(
            key,
            FlashDecodeState {
                graph: StepGraph::with_slot_namespace(self.use_graphs, ns),
                x,
                start_kv,
                end_kv,
                hist_in_kv,
                hist_out_kv,
                q_rope,
                k_rope,
                loaded_cond_ids: None,
            },
        );
        Ok(())
    }

    fn transfer_history(
        &mut self,
        ctx: &StepCtx,
        prev_key: FlashDecodeKey,
        next_key: FlashDecodeKey,
    ) -> Result<()> {
        if prev_key == next_key {
            let st = self.states.get_mut(&next_key).ok_or_else(|| {
                Error::Config("FlashDecodeCache missing state for in-place history transfer".into())
            })?;
            for (dst, src) in st.hist_in_kv.iter_mut().zip(st.hist_out_kv.iter()) {
                nn::copy_into(ctx, &src.0, &mut dst.0)?;
                nn::copy_into(ctx, &src.1, &mut dst.1)?;
            }
            return Ok(());
        }
        let prev_out: Vec<(Tensor, Tensor)> = self
            .states
            .get(&prev_key)
            .ok_or_else(|| {
                Error::Config("FlashDecodeCache missing prev_key state for history transfer".into())
            })?
            .hist_out_kv
            .clone();
        let next_st = self.states.get_mut(&next_key).ok_or_else(|| {
            Error::Config("FlashDecodeCache missing next_key state for history transfer".into())
        })?;
        for (dst, src) in next_st.hist_in_kv.iter_mut().zip(prev_out.iter()) {
            nn::copy_into(ctx, &src.0, &mut dst.0)?;
            nn::copy_into(ctx, &src.1, &mut dst.1)?;
        }
        Ok(())
    }
}
