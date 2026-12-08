//! Krea 2 denoising pipeline (`Krea2Pipeline`), `Krea2ShiftSchedule` (`generate` 52 steps /
//! guidance 3.5, `generate_turbo` 8 steps / guidance 0.0), Krea CFG (`krea_cfg_combine`),
//! 2×2 latent patch packing/unpacking, and shared 194-tensor `AutoencoderKLQwenImage` VAE hookup.

use qwen_image_2::QwenImage2Error;
use qwen_image_2::vae::{
    DecodedImage, QwenImage21Vae, QwenImage21VaeConfig, RowStripConfig, denormalize_latents_nchw,
    postprocess_decoded_tensor,
};
use serde::{Deserialize, Serialize};
use strassen::v1::ctx::StepCtx;
use strassen::v1::graph::{GraphStats, StepGraph};
use strassen::v1::nn;
use strassen::v1::scheduler::{Krea2ShiftSchedule, krea_cfg_combine};
use strassen::v1::tensor::{DType, Layout, Tensor};
use strassen::{Error, Result};

use crate::config::{
    KREA2_MAX_GUIDANCE, KREA2_PIXEL_STRIDE, KREA2_RAW_DEFAULT_GUIDANCE, KREA2_RAW_DEFAULT_STEPS,
    KREA2_TURBO_DEFAULT_GUIDANCE, KREA2_TURBO_DEFAULT_STEPS,
};
use crate::model::{Krea2ForwardConditioning, Krea2Transformer2DModel, build_krea2_rope};

/// Shared 194-tensor RGB 8× `AutoencoderKLQwenImage` VAE type reused from `qwen-image-2`.
pub type Krea2Vae = QwenImage21Vae;

/// Canonical 194-tensor lone-frame RGB `AutoencoderKLQwenImage` VAE configuration for Krea 2.
pub fn krea2_vae_config() -> QwenImage21VaeConfig {
    QwenImage21VaeConfig::qwen_image_rgb()
}

fn map_vae_err(err: QwenImage2Error) -> Error {
    match err {
        QwenImage2Error::Config(msg) | QwenImage2Error::Layout(msg) | QwenImage2Error::Pdd(msg) => {
            Error::Config(msg)
        }
        QwenImage2Error::OutputIntegrity(msg) => Error::Kernel(msg),
        QwenImage2Error::Executor(e) => e,
        QwenImage2Error::Io(e) => Error::Io(e),
        QwenImage2Error::Json(e) => Error::Json(e),
    }
}

/// Pack `[B, C, H_lat, W_lat]` NCHW VAE latents into Krea 2 DiT patch tokens
/// `[B, (H_lat / p) * (W_lat / p), C * p * p]` (`p = 2` -> `16` ch to `64` ch).
///
/// Exact inverse of [`unpack_krea2_latents`], matching `packages/krea-2/krea_2/model.py` and
/// Diffusers `Krea2Pipeline._pack_latents` via GPU-native 6D view + permute + strided copy.
pub fn pack_krea2_latents(ctx: &StepCtx, z_nchw: &Tensor, patch_size: usize) -> Result<Tensor> {
    z_nchw.validate_live()?;
    if z_nchw.ndim() != 4 {
        return Err(Error::Config(format!(
            "pack_krea2_latents expects 4D [B, C, H_lat, W_lat], got {:?}",
            z_nchw.shape()
        )));
    }
    if patch_size == 0 {
        return Err(Error::Config("pack_krea2_latents patch_size must be >= 1".into()));
    }
    let (b, c, h_lat, w_lat) = (z_nchw.dim(0)?, z_nchw.dim(1)?, z_nchw.dim(2)?, z_nchw.dim(3)?);
    if h_lat == 0 || w_lat == 0 || !h_lat.is_multiple_of(patch_size) || !w_lat.is_multiple_of(patch_size) {
        return Err(Error::Config(format!(
            "pack_krea2_latents spatial dims ({h_lat}, {w_lat}) must be non-zero multiples of patch_size {patch_size}"
        )));
    }
    let rows = h_lat / patch_size;
    let cols = w_lat / patch_size;
    let packed_c = c
        .checked_mul(patch_size)
        .and_then(|v| v.checked_mul(patch_size))
        .ok_or_else(|| Error::Config("pack_krea2_latents channel count overflow".into()))?;

    ctx.scoped_out([b, rows * cols, packed_c], z_nchw.dtype(), |s, out| {
        let z_c = nn::contiguous(s, z_nchw)?;
        let reshaped = z_c.view([b, c, rows, patch_size, cols, patch_size])?;
        let permuted = reshaped.permute(&[0, 2, 4, 1, 3, 5])?;
        let mut out_6d = out.view([b, rows, cols, c, patch_size, patch_size])?;
        nn::copy_into(s, &permuted, &mut out_6d)
    })
}

/// Unpack Krea 2 DiT patch tokens `[B, grid_h * grid_w, C * p * p]` into NCHW VAE latents
/// `[B, C, grid_h * p, grid_w * p]` (`p = 2` -> `64` ch to `16` ch).
///
/// Matches `packages/krea-2/krea_2/model.py::unpack` and Diffusers `Krea2Pipeline._unpack_latents`
/// via GPU-native 6D view + permute + strided copy.
pub fn unpack_krea2_latents(
    ctx: &StepCtx,
    packed: &Tensor,
    grid_h: usize,
    grid_w: usize,
    patch_size: usize,
) -> Result<Tensor> {
    packed.validate_live()?;
    if packed.ndim() != 3 {
        return Err(Error::Config(format!(
            "unpack_krea2_latents expects 3D [B, S, C_packed], got {:?}",
            packed.shape()
        )));
    }
    if patch_size == 0 || grid_h == 0 || grid_w == 0 {
        return Err(Error::Config(format!(
            "unpack_krea2_latents requires positive grid_h ({grid_h}), grid_w ({grid_w}), and patch_size ({patch_size})"
        )));
    }
    let (b, seq, packed_c) = (packed.dim(0)?, packed.dim(1)?, packed.dim(2)?);
    let expected_seq = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| Error::Config("unpack_krea2_latents grid_h * grid_w overflow".into()))?;
    if seq != expected_seq {
        return Err(Error::Config(format!(
            "unpack_krea2_latents seq_len {seq} != grid_h ({grid_h}) * grid_w ({grid_w}) = {expected_seq}"
        )));
    }
    let p2 = patch_size
        .checked_mul(patch_size)
        .ok_or_else(|| Error::Config("unpack_krea2_latents patch_size^2 overflow".into()))?;
    if packed_c == 0 || !packed_c.is_multiple_of(p2) {
        return Err(Error::Config(format!(
            "unpack_krea2_latents channels {packed_c} must be a positive multiple of patch_size^2 ({p2})"
        )));
    }
    let c = packed_c / p2;
    let h_lat = grid_h * patch_size;
    let w_lat = grid_w * patch_size;

    ctx.scoped_out([b, c, h_lat, w_lat], packed.dtype(), |s, out| {
        let p_c = nn::contiguous(s, packed)?;
        let reshaped = p_c.view([b, grid_h, grid_w, c, patch_size, patch_size])?;
        let permuted = reshaped.permute(&[0, 3, 1, 4, 2, 5])?;
        let mut out_6d = out.view([b, c, grid_h, patch_size, grid_w, patch_size])?;
        nn::copy_into(s, &permuted, &mut out_6d)
    })
    .map(|t| t.with_layout(Layout::Nchw))
}

/// Apply Krea 2 classifier-free guidance velocity combine:
/// `pred = v_cond + guidance * (v_cond - v_uncond)`.
///
/// - When `guidance == 0.0`, returns a contiguous copy of `v_cond`.
/// - On CUDA, dispatches GPU-native `nn::cfg_blend(ctx, v_uncond, v_cond, 1.0 + guidance)`
///   (algebraically identical: `v_uncond + (1 + g) * (v_cond - v_uncond) = v_cond + g * (v_cond - v_uncond)`).
/// - On CPU, executes `strassen::v1::scheduler::krea_cfg_combine` directly in FP32.
pub fn krea_cfg_combine_tensor(
    ctx: &StepCtx,
    v_cond: &Tensor,
    v_uncond: &Tensor,
    guidance: f32,
) -> Result<Tensor> {
    v_cond.validate_live()?;
    v_uncond.validate_live()?;
    if !guidance.is_finite() || !(0.0..=KREA2_MAX_GUIDANCE).contains(&guidance) {
        return Err(Error::Config(format!(
            "Krea 2 guidance must be finite and in [0.0, {KREA2_MAX_GUIDANCE}], got {guidance}"
        )));
    }
    if v_cond.shape() != v_uncond.shape() || v_cond.dtype() != v_uncond.dtype() {
        return Err(Error::Config(format!(
            "krea_cfg_combine_tensor mismatch: v_cond={:?} ({}), v_uncond={:?} ({})",
            v_cond.shape(),
            v_cond.dtype(),
            v_uncond.shape(),
            v_uncond.dtype()
        )));
    }
    if guidance == 0.0 {
        return nn::contiguous(ctx, v_cond);
    }

    if ctx.engine().is_cuda() {
        return nn::cfg_blend(ctx, v_uncond, v_cond, 1.0 + guidance);
    }

    let c_vals = v_cond.to_host_f32(ctx)?;
    let u_vals = v_uncond.to_host_f32(ctx)?;
    let mut combined = vec![0.0f32; c_vals.len()];
    krea_cfg_combine(&c_vals, &u_vals, guidance, &mut combined);
    match v_cond.dtype() {
        DType::Bf16 => ctx.from_host_f32_as_bf16(&combined, v_cond.dim_vec()),
        DType::F32 => ctx.from_host_f32(&combined, v_cond.dim_vec()),
        other => Err(Error::Config(format!(
            "krea_cfg_combine_tensor requires BF16 or F32, got {other}"
        ))),
    }
}

/// Generation regime and sampling parameters for [`Krea2Pipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Krea2GenerateParams {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    /// Krea CFG scale (`pred = v_cond + guidance * (v_cond - v_uncond)`). `0.0` disables negative branch.
    pub guidance: f32,
    /// `false` for Raw (resolution-shifted `mu`), `true` for Turbo (`mu = 1.15`).
    pub distilled: bool,
}

impl Krea2GenerateParams {
    /// Krea 2 Raw defaults (`generate`: 52 steps, guidance 3.5, resolution-shifted schedule).
    pub fn raw(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            steps: KREA2_RAW_DEFAULT_STEPS,
            guidance: KREA2_RAW_DEFAULT_GUIDANCE,
            distilled: false,
        }
    }

    /// Krea 2 Turbo defaults (`generate_turbo`: 8 steps, guidance 0.0, fixed `mu = 1.15`).
    pub fn turbo(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            steps: KREA2_TURBO_DEFAULT_STEPS,
            guidance: KREA2_TURBO_DEFAULT_GUIDANCE,
            distilled: true,
        }
    }

    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    pub fn with_guidance(mut self, guidance: f32) -> Self {
        self.guidance = guidance;
        self
    }

    /// Validate canvas geometry, step count, and Krea CFG guidance scale.
    pub fn validate(&self, pixel_stride: u32) -> Result<()> {
        if pixel_stride == 0 {
            return Err(Error::Config("pixel_stride must be > 0".into()));
        }
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(pixel_stride)
            || !self.height.is_multiple_of(pixel_stride)
        {
            return Err(Error::Config(format!(
                "Krea 2 canvas ({}x{}) must be non-zero multiples of {pixel_stride}",
                self.width, self.height
            )));
        }
        if self.steps == 0 {
            return Err(Error::Config("Krea 2 steps must be >= 1".into()));
        }
        if !self.guidance.is_finite() || !(0.0..=KREA2_MAX_GUIDANCE).contains(&self.guidance) {
            return Err(Error::Config(format!(
                "Krea 2 guidance ({}) must be finite and in [0.0, {KREA2_MAX_GUIDANCE}]",
                self.guidance
            )));
        }
        Ok(())
    }

    /// Compute `(grid_h, grid_w)` in DiT patch tokens for `pixel_stride`.
    #[inline]
    pub fn patch_grid(&self, pixel_stride: u32) -> (usize, usize) {
        (
            (self.height / pixel_stride) as usize,
            (self.width / pixel_stride) as usize,
        )
    }

    /// Build the exact [`Krea2ShiftSchedule`] sigma schedule (`steps + 1` entries from `1.0` to `0.0`).
    pub fn schedule(&self, pixel_stride: u32) -> Result<Vec<f64>> {
        self.validate(pixel_stride)?;
        let (gh, gw) = self.patch_grid(pixel_stride);
        let sched = if self.distilled {
            Krea2ShiftSchedule::turbo()
        } else {
            Krea2ShiftSchedule::raw(gh * gw)
        };
        Ok(sched.sigmas(self.steps))
    }
}

/// Output of [`Krea2Pipeline::denoise`].
#[derive(Debug, Clone)]
pub struct Krea2DenoiseOutput {
    /// Final denoised packed latents `[B, grid_h * grid_w, out_channels]`.
    pub latents: Tensor,
    /// Executed sigma schedule (`steps + 1` entries).
    pub sigmas: Vec<f64>,
    /// Positive-branch `StepGraph` statistics after the denoising run.
    pub pos_graph_stats: GraphStats,
    /// Negative-branch `StepGraph` statistics after the denoising run (when CFG is active).
    pub neg_graph_stats: GraphStats,
}

/// End-to-end output of [`Krea2Pipeline::generate`] (latents + optional decoded image).
#[derive(Debug, Clone)]
pub struct Krea2GenerateOutput {
    pub denoise: Krea2DenoiseOutput,
    /// Decoded RGB8 image when a 194-tensor `AutoencoderKLQwenImage` VAE is attached.
    pub image: Option<DecodedImage>,
}

/// End-to-end Krea 2 inference pipeline combining [`Krea2Transformer2DModel`], dual-branch
/// [`StepGraph`] caching (positive + negative CFG streams), `Krea2ShiftSchedule`, Krea CFG,
/// and optional shared 194-tensor [`AutoencoderKLQwenImage`](Krea2Vae).
pub struct Krea2Pipeline {
    pub transformer: Krea2Transformer2DModel,
    pub vae: Option<Krea2Vae>,
    pos_graph: StepGraph,
    neg_graph: StepGraph,
    graphs_enabled: bool,
}

impl Krea2Pipeline {
    /// Create a new Krea 2 pipeline with optional attached 194-tensor `AutoencoderKLQwenImage`.
    ///
    /// `StepGraph` capture/replay is enabled by default on CUDA and can be toggled explicitly
    /// via [`Self::with_graphs_enabled`].
    pub fn new(transformer: Krea2Transformer2DModel, vae: Option<Krea2Vae>) -> Self {
        Self {
            transformer,
            vae,
            pos_graph: StepGraph::new(true),
            neg_graph: StepGraph::new(true),
            graphs_enabled: true,
        }
    }

    /// Enable or disable per-block [`StepGraph`] capture/replay.
    pub fn with_graphs_enabled(mut self, enabled: bool) -> Self {
        self.graphs_enabled = enabled;
        self.pos_graph = StepGraph::new(enabled);
        self.neg_graph = StepGraph::new(enabled);
        self
    }

    /// Pixel-to-DiT-token stride (`vae_scale_factor * patch_size`, `16` canonically).
    pub fn pixel_stride(&self) -> u32 {
        let vae_scale = self
            .vae
            .as_ref()
            .map_or(KREA2_PIXEL_STRIDE / (self.transformer.config.patch_size.max(1) as u32), |v| {
                v.config.spatial_scale_factor()
            });
        vae_scale * (self.transformer.config.patch_size.max(1) as u32)
    }

    /// Current positive-branch [`StepGraph`] statistics.
    pub fn pos_graph_stats(&self) -> GraphStats {
        self.pos_graph.stats()
    }

    /// Current negative-branch [`StepGraph`] statistics.
    pub fn neg_graph_stats(&self) -> GraphStats {
        self.neg_graph.stats()
    }

    /// Build Krea 2's sigma schedule for `params`.
    pub fn schedule(&self, params: &Krea2GenerateParams) -> Result<Vec<f64>> {
        params.schedule(self.pixel_stride())
    }

    /// Run a single Krea 2 denoising step (positive + optional negative CFG branch via
    /// [`krea_cfg_combine_tensor`]) and update `latents` in-place via Euler integration:
    /// `latents += (sigma_next - sigma) * v_pred`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step(
        &mut self,
        ctx: &mut StepCtx,
        latents: &mut Tensor,
        fused_pos: &Tensor,
        fused_neg: Option<&Tensor>,
        rope_pos: &strassen::v1::nn::RopeTable,
        rope_neg: Option<&strassen::v1::nn::RopeTable>,
        sigma: f64,
        sigma_next: f64,
        guidance: f32,
        cond: &Krea2ForwardConditioning<'_>,
        v_cond_buf: &mut Tensor,
        v_uncond_buf: Option<&mut Tensor>,
    ) -> Result<()> {
        if !guidance.is_finite() || !(0.0..=KREA2_MAX_GUIDANCE).contains(&guidance) {
            return Err(Error::Config(format!(
                "Krea 2 guidance ({guidance}) must be finite and in [0.0, {KREA2_MAX_GUIDANCE}]"
            )));
        }
        let batch = latents.dim(0)?;
        let timesteps = vec![sigma as f32; batch];
        let use_cfg = guidance > 0.0;
        if use_cfg && fused_neg.is_none() {
            return Err(Error::Config(
                "Krea 2 CFG (guidance > 0) requires negative prompt embeddings".into(),
            ));
        }

        let pos_graph = if self.graphs_enabled {
            Some(&mut self.pos_graph)
        } else {
            None
        };
        ctx.begin_step();
        self.transformer.forward_with_fused_text_into(
            ctx,
            latents,
            fused_pos,
            &timesteps,
            rope_pos,
            cond,
            pos_graph,
            v_cond_buf,
        )?;

        let dt = (sigma_next - sigma) as f32;
        if use_cfg {
            let neg_text = fused_neg.expect("validated fused_neg");
            let neg_rope = rope_neg.unwrap_or(rope_pos);
            let neg_buf = v_uncond_buf.ok_or_else(|| {
                Error::Config("Krea 2 CFG requires a persistent v_uncond output buffer".into())
            })?;
            let neg_graph = if self.graphs_enabled {
                Some(&mut self.neg_graph)
            } else {
                None
            };
            ctx.begin_step();
            self.transformer.forward_with_fused_text_into(
                ctx,
                latents,
                neg_text,
                &timesteps,
                neg_rope,
                cond,
                neg_graph,
                neg_buf,
            )?;
            ctx.scope(|s| {
                let pred = krea_cfg_combine_tensor(s, v_cond_buf, neg_buf, guidance)?;
                nn::euler_step_in_place(s, latents, &pred, dt)
            })
        } else {
            nn::euler_step_in_place(ctx, latents, v_cond_buf, dt)
        }
    }

    /// Execute the full Krea 2 multi-step denoising loop:
    /// 1. Pre-fuses positive (and optional negative) tapped text states once before the loop.
    /// 2. Pre-builds 3D interleaved RoPE tables once before the loop.
    /// 3. Runs `params.steps` Euler steps over `Krea2ShiftSchedule` with Krea CFG and `StepGraph`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &mut self,
        ctx: &mut StepCtx,
        initial_latents: &Tensor,
        positive_text: &Tensor,
        negative_text: Option<&Tensor>,
        params: &Krea2GenerateParams,
        cond: &Krea2ForwardConditioning<'_>,
        mut on_step: impl FnMut(usize, usize, f64),
    ) -> Result<Krea2DenoiseOutput> {
        let stride = self.pixel_stride();
        let sigmas = params.schedule(stride)?;
        let (grid_h, grid_w) = params.patch_grid(stride);
        let expected_img_seq = grid_h * grid_w;
        if initial_latents.ndim() != 3 || initial_latents.dim(1)? != expected_img_seq {
            return Err(Error::Config(format!(
                "Krea2Pipeline::denoise latents shape {:?} does not match {}x{} patch grid ({expected_img_seq} tokens)",
                initial_latents.shape(),
                grid_h,
                grid_w
            )));
        }
        let use_cfg = params.guidance > 0.0;
        if use_cfg && negative_text.is_none() {
            return Err(Error::Config(
                "Krea2Pipeline::denoise with guidance > 0 requires negative_text embeddings".into(),
            ));
        }

        let batch = initial_latents.dim(0)?;
        let dtype = initial_latents.dtype();
        let out_c = self.transformer.config.out_channels;

        // Allocate persistent step-invariant state buffers so `ctx.begin_step()` resets transient
        // scratch cleanly to 0 on every step for deterministic `StepGraph` capture & replay.
        let mut latents = ctx.alloc_persistent(initial_latents.dim_vec(), dtype)?;
        nn::copy_into(ctx, initial_latents, &mut latents)?;

        let fused_pos_tmp = self
            .transformer
            .fuse_text(ctx, positive_text, cond.text_row_bias)?;
        let mut fused_pos = ctx.alloc_persistent(fused_pos_tmp.dim_vec(), fused_pos_tmp.dtype())?;
        nn::copy_into(ctx, &fused_pos_tmp, &mut fused_pos)?;

        let rope_pos = {
            let r_tmp = build_krea2_rope(
                ctx,
                &self.transformer.config,
                positive_text.dim(1)?,
                grid_h,
                grid_w,
                &cond.ref_grid_shapes,
            )?;
            persist_rope(ctx, &r_tmp)?
        };

        let (fused_neg, rope_neg) = if use_cfg {
            let neg_in = negative_text.expect("validated negative_text");
            let fused_neg_tmp = self.transformer.fuse_text(ctx, neg_in, cond.text_row_bias)?;
            let mut f_neg =
                ctx.alloc_persistent(fused_neg_tmp.dim_vec(), fused_neg_tmp.dtype())?;
            nn::copy_into(ctx, &fused_neg_tmp, &mut f_neg)?;
            let r_neg_tmp = build_krea2_rope(
                ctx,
                &self.transformer.config,
                neg_in.dim(1)?,
                grid_h,
                grid_w,
                &cond.ref_grid_shapes,
            )?;
            let r_neg = persist_rope(ctx, &r_neg_tmp)?;
            (Some(f_neg), Some(r_neg))
        } else {
            (None, None)
        };

        let mut v_cond_buf = ctx.alloc_persistent([batch, expected_img_seq, out_c], dtype)?;
        let mut v_uncond_buf = if use_cfg {
            Some(ctx.alloc_persistent([batch, expected_img_seq, out_c], dtype)?)
        } else {
            None
        };

        let total_steps = sigmas.len().saturating_sub(1);
        for (step_idx, win) in sigmas.windows(2).enumerate() {
            ctx.check_cancelled()?;
            let step_cond = Krea2ForwardConditioning {
                mode: cond.mode,
                channel_control: cond.channel_control,
                ref_latents: cond.ref_latents,
                ref_grid_shapes: cond.ref_grid_shapes.clone(),
                row_bias: cond.row_bias,
                text_row_bias: cond.text_row_bias,
                step_idx,
                total_steps,
            };
            self.denoise_step(
                ctx,
                &mut latents,
                &fused_pos,
                fused_neg.as_ref(),
                &rope_pos,
                rope_neg.as_ref(),
                win[0],
                win[1],
                params.guidance,
                &step_cond,
                &mut v_cond_buf,
                v_uncond_buf.as_mut(),
            )?;
            on_step(step_idx, total_steps, win[0]);
        }

        Ok(Krea2DenoiseOutput {
            latents,
            sigmas,
            pos_graph_stats: self.pos_graph.stats(),
            neg_graph_stats: self.neg_graph.stats(),
        })
    }

    /// Encode `[B, 3, H, W]` RGB pixels in `[-1, 1]` through the shared 194-tensor
    /// `AutoencoderKLQwenImage` VAE and 2×2 patch-pack to `[B, (H/16)*(W/16), 64]`.
    pub fn encode_image_to_latents(&self, ctx: &StepCtx, pixels_nchw: &Tensor) -> Result<Tensor> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Config("Krea2Pipeline::encode_image_to_latents requires an attached VAE".into())
        })?;
        let patch_size = self.transformer.config.patch_size;
        let z_norm = vae.encode_nchw(ctx, pixels_nchw).map_err(map_vae_err)?;
        pack_krea2_latents(ctx, &z_norm, patch_size)
    }

    /// Unpack 2×2 patched Krea 2 latents `[B, (H/16)*(W/16), 64]`, denormalize with the
    /// 16-channel `AutoencoderKLQwenImage` mean/std, and decode to `[B, 3, H, W]` NCHW pixels.
    pub fn decode_latents_nchw(
        &self,
        ctx: &StepCtx,
        packed_latents: &Tensor,
        width: u32,
        height: u32,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<Tensor> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Config("Krea2Pipeline::decode_latents_nchw requires an attached VAE".into())
        })?;
        let stride = self.pixel_stride();
        if width == 0
            || height == 0
            || !width.is_multiple_of(stride)
            || !height.is_multiple_of(stride)
        {
            return Err(Error::Config(format!(
                "Krea2Pipeline::decode_latents_nchw canvas ({width}x{height}) must be non-zero multiples of {stride}"
            )));
        }
        let grid_h = (height / stride) as usize;
        let grid_w = (width / stride) as usize;
        let patch_size = self.transformer.config.patch_size;
        let b = packed_latents.dim(0)?;
        let out_c = vae.config.out_channels;

        ctx.scoped_out([b, out_c, height as usize, width as usize], packed_latents.dtype(), |s, out| {
            let unpacked = unpack_krea2_latents(s, packed_latents, grid_h, grid_w, patch_size)?;
            let denorm = denormalize_latents_nchw(
                s,
                &unpacked,
                &vae.config.latents_mean,
                &vae.config.latents_std,
            )
            .map_err(map_vae_err)?;
            let decoded = match strip_cfg {
                Some(cfg) => vae.decode_nchw_row_strips(s, &denorm, cfg).map_err(map_vae_err)?,
                None => vae.decode_nchw(s, &denorm).map_err(map_vae_err)?,
            };
            nn::copy_into(s, &decoded, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }

    /// Full decode from packed Krea 2 latents to a validated RGB8 [`DecodedImage`] via the
    /// shared 194-tensor `AutoencoderKLQwenImage` VAE.
    pub fn decode_latents_image(
        &self,
        ctx: &StepCtx,
        packed_latents: &Tensor,
        width: u32,
        height: u32,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<DecodedImage> {
        ctx.scope(|s| {
            let decoded = self.decode_latents_nchw(s, packed_latents, width, height, strip_cfg)?;
            postprocess_decoded_tensor(s, &decoded).map_err(map_vae_err)
        })
    }

    /// End-to-end generation: denoise packed latents and decode to [`DecodedImage`] if a VAE
    /// is attached.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        ctx: &mut StepCtx,
        initial_latents: &Tensor,
        positive_text: &Tensor,
        negative_text: Option<&Tensor>,
        params: &Krea2GenerateParams,
        cond: &Krea2ForwardConditioning<'_>,
        strip_cfg: Option<&RowStripConfig>,
        on_step: impl FnMut(usize, usize, f64),
    ) -> Result<Krea2GenerateOutput> {
        let denoise = self.denoise(
            ctx,
            initial_latents,
            positive_text,
            negative_text,
            params,
            cond,
            on_step,
        )?;
        let image = if self.vae.is_some() {
            Some(self.decode_latents_image(
                ctx,
                &denoise.latents,
                params.width,
                params.height,
                strip_cfg,
            )?)
        } else {
            None
        };
        Ok(Krea2GenerateOutput { denoise, image })
    }
}

/// Copy a scratch-allocated [`nn::RopeTable`] into persistent buffers that survive `ctx.begin_step()`.
fn persist_rope(ctx: &StepCtx, rope: &nn::RopeTable) -> Result<nn::RopeTable> {
    let mut cos_p = ctx.alloc_persistent(rope.cos().dim_vec(), rope.cos().dtype())?;
    let mut sin_p = ctx.alloc_persistent(rope.sin().dim_vec(), rope.sin().dtype())?;
    nn::copy_into(ctx, rope.cos(), &mut cos_p)?;
    nn::copy_into(ctx, rope.sin(), &mut sin_p)?;
    nn::RopeTable::from_cos_sin(cos_p, sin_p, rope.rotary_dim(), rope.layout())
}
