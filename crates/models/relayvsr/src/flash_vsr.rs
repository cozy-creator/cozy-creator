//! `FlashVSR` (200-tensor 32M-parameter GQA streaming decoder) on `strassen::v1`.
//!
//! Upscales each low-resolution frame `[B, 3, H, W]` (`H, W` multiples of 4) by 4× as a predicted
//! residual over bicubic interpolation (`interpolate_2d_bicubic(frame, 4×) + pixel_shuffle_2d(..., 16)`),
//! attending locally via half-open truncated 2D GQA [`local_attention`] to two endpoint keyframe
//! [`FlashCondition`]s and up to `history_frames` (`1`) prior decoded frames ([`FlashHistory`]).

use strassen::v1::ctx::StepCtx;
use strassen::v1::nn::{
    self, Conv2d, Conv2dConfig, Linear, RMSNorm, RopeLayout, RopeTable,
};
use strassen::v1::tensor::{Layout, Tensor};
use strassen::v1::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::attention::{
    SpatialWindow, add_broadcast_token_bias, local_attention, persist_tensor,
};
use crate::config::{FLASH_ENCODER_SCALE, FlashVsrConfig};

/// One keyframe latent primed through every `FlashVSR` block: persistent normalized, unrotated
/// `(k, v)` tensors `[B, H*W, kv_heads, head_dim]` per block.
#[derive(Debug, Clone)]
pub struct FlashCondition {
    kv: Vec<(Tensor, Tensor)>,
    height: usize,
    width: usize,
}

impl FlashCondition {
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
    let total = frames
        .len()
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| Error::Config("build_flash_rope_table token count overflow".into()))?;
    let mut positions = Vec::with_capacity(total);
    for &t in frames {
        let tf = t as f32;
        for y in 0..height {
            let yf = y as f32;
            for x in 0..width {
                positions.push(vec![tf, yf, x as f32]);
            }
        }
    }
    RopeTable::from_nd_axes(ctx, &positions, &rope_spans, theta, RopeLayout::Interleaved)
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
        let q = self
            .query
            .forward(ctx, x)?
            .view([b, n, self.heads, self.head_dim])?;
        let (k_proj, v_proj) = if condition {
            (&self.condition_key, &self.condition_value)
        } else {
            (&self.key, &self.value)
        };
        let k_raw = k_proj
            .forward(ctx, x)?
            .view([b, n, self.kv_heads, self.head_dim])?;
        let v_raw = v_proj
            .forward(ctx, x)?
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
        let gated = nn::swiglu(ctx, &gu, true)?;
        self.down.forward(ctx, &gated)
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

    /// Encode `[B, 3, H, W]` (`H, W` multiples of 4) -> `[B, (H/4)*(W/4), dim]`.
    fn forward(&self, ctx: &StepCtx, frame: &Tensor) -> Result<(Tensor, usize, usize)> {
        let batch = frame.dim(0)?;
        let x = nn::silu(ctx, &self.conv0.forward(ctx, frame)?)?;
        let x = nn::silu(ctx, &self.conv2.forward(ctx, &x)?)?;
        let x = nn::silu(ctx, &self.conv4.forward(ctx, &x)?)?;
        let x = self.conv6.forward(ctx, &x)?;
        let (dim, th, tw) = (x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let tokens = th
            .checked_mul(tw)
            .ok_or_else(|| Error::Config("FlashLrEncoder th * tw overflow".into()))?;
        let flat = nn::contiguous(ctx, &x.view([batch, dim, tokens])?.transpose(1, 2)?)?;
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

    /// Encode `[B, condition_channels, h, w]` -> `[B, h*w, dim]`.
    fn forward(&self, ctx: &StepCtx, latent: &Tensor) -> Result<Tensor> {
        let (batch, h, w) = (latent.dim(0)?, latent.dim(2)?, latent.dim(3)?);
        let x = self.projection.forward(ctx, latent)?;
        let dim = x.dim(1)?;
        let tokens = h
            .checked_mul(w)
            .ok_or_else(|| Error::Config("FlashConditionEncoder h * w overflow".into()))?;
        let flat = nn::contiguous(ctx, &x.view([batch, dim, tokens])?.transpose(1, 2)?)?;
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
            kv: cond_kv,
            height: h,
            width: w,
        })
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
                let mut bicubic = nn::interpolate_2d_bicubic(s, frame, out_h, out_w, false)?;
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
