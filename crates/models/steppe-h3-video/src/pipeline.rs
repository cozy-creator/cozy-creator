//! End-to-end `SteppeH3VideoPipeline` supporting both **`SteppeMode::Fast4Step`** (4-step
//! distilled student, `shift = 1.0`, embedded `guidance`) and **`SteppeMode::Base`** (30-step
//! rectified flow, SD3 `shift = 2.0`, optional CFG on HFF), spatial 2× / temporal 2× /
//! spatiotemporal 2×+2× upscaling, exact block-level spatial tiling, and chunk-aligned temporal
//! windowing with optional smooth overlap blending.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::diffusion::{CfgArgs, cfg_blend_slice_f32};
use strassen::engine::Engine;
use strassen::tensor::DType;
use strassen::StepYieldGate;

use crate::config::{
    STEPPE_H3_LATENTS_PER_CHUNK, SteppeH3VideoConfig, SteppeUpscaleMode, pixel_frames_of,
    source_spatial_padding, target_frame_count, validate_source_frames,
};
use crate::model::{
    SpatialTilingConfig, SteppeGraphState, SteppeH3VideoTransformer, align_source_tensor,
    build_rope_2d, build_rope_3d, replicate_pad_2d,
};
use crate::{Result, SteppeH3VideoError};

/// Sampling schedule preset matching the two official `TensorForger/Steppe-H3-Video` checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteppeMode {
    /// 4-step distilled student (`steppe_h3_video_259M_4step.safetensors`):
    /// uniform Euler steps (`steps = 4`, `shift = 1.0`, `hff = None`, `guidance = 1.0` embedded).
    Fast4Step,
    /// 30-step rectified flow base model (`steppe_h3_video_259M_base.safetensors`):
    /// SD3 shifted Euler (`steps = 30`, `shift = 2.0`, optional HFF + CFG).
    Base,
}

impl SteppeMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "4step" | "fast4step" | "fast_4step" | "fast" | "student" | "distilled" => {
                Ok(Self::Fast4Step)
            }
            "base" | "30step" | "flow" | "quality" => Ok(Self::Base),
            other => Err(SteppeH3VideoError::Config(format!(
                "unknown Steppe sampling mode {other:?}; expected fast4step|base"
            ))),
        }
    }

    #[inline]
    pub const fn default_steps(self) -> usize {
        match self {
            Self::Fast4Step => 4,
            Self::Base => 30,
        }
    }

    #[inline]
    pub const fn default_shift(self) -> f64 {
        match self {
            Self::Fast4Step => 1.0,
            Self::Base => 2.0,
        }
    }
}

/// Chunk-aligned temporal windowing configuration for long MiniMax-H3 clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TemporalTilingConfig {
    /// Maximum source latent frames per window (`0` = disabled / full clip at once).
    /// Snapped to multiples of `H3_LATENTS_PER_CHUNK = 5` (e.g. `12` or `17`).
    pub window_frames: usize,
    /// Overlap context in source latent frames between consecutive windows (e.g. `5`).
    pub context_frames: usize,
    /// When `false` (default, matching `ComfyUI-Steppe`), discard overlap frames from the new
    /// window and concatenate cleanly. When `true`, apply smooth linear ramp cross-fading across
    /// the overlapping target frames.
    pub blend_overlap: bool,
}

impl TemporalTilingConfig {
    pub const fn disabled() -> Self {
        Self {
            window_frames: 0,
            context_frames: 0,
            blend_overlap: false,
        }
    }

    /// Consumer-GPU-friendly default (`12` source latents/window with `5`-frame chunk-aligned
    /// context and smooth overlap blending).
    pub const fn consumer_gpu_default() -> Self {
        Self {
            window_frames: 12,
            context_frames: 5,
            blend_overlap: true,
        }
    }
}

/// One planned chunk-aligned temporal window `(src_start..src_end) -> (target_start..target_end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalWindow {
    pub src_start: usize,
    pub src_end: usize,
    pub target_start: usize,
    pub target_end: usize,
    /// Number of leading target frames overlapping the previous window.
    pub keep_from: usize,
}

impl TemporalWindow {
    #[inline]
    pub const fn src_len(&self) -> usize {
        self.src_end - self.src_start
    }

    #[inline]
    pub const fn target_len(&self) -> usize {
        self.target_end - self.target_start
    }
}

/// Plan chunk-aligned temporal windows preserving MiniMax-H3's `2 + 5n` latent grid and
/// `phase_embedding[frame % 5]` alignment (`steppe/sampling.py::temporal_windows`).
pub fn plan_temporal_windows(
    t_src: usize,
    temporal: bool,
    cfg: TemporalTilingConfig,
) -> Result<Vec<TemporalWindow>> {
    validate_source_frames(t_src, temporal)?;
    let t_tgt_total = target_frame_count(t_src, temporal)?;

    if cfg.window_frames == 0 || t_src <= cfg.window_frames {
        return Ok(vec![TemporalWindow {
            src_start: 0,
            src_end: t_src,
            target_start: 0,
            target_end: t_tgt_total,
            keep_from: 0,
        }]);
    }

    let stride = (cfg.window_frames / STEPPE_H3_LATENTS_PER_CHUNK).max(1)
        * STEPPE_H3_LATENTS_PER_CHUNK;
    let mut ends = Vec::new();
    let mut cursor = 2 + stride;
    while cursor < t_src {
        ends.push(cursor);
        cursor += stride;
    }
    ends.push(t_src);

    let scale = if temporal { 2 } else { 1 };
    let min_src = if temporal { 7 } else { 2 };
    let mut windows = Vec::with_capacity(ends.len());
    let mut prev_end = 0usize;
    let mut prev_target_end = 0usize;

    for end in ends {
        let mut first = if prev_end == 0 {
            0
        } else {
            prev_end.saturating_sub(cfg.context_frames.max(1))
        };
        // Snap down to a 5-frame H3 chunk boundary to preserve phase_embedding[frame % 5].
        first -= first % STEPPE_H3_LATENTS_PER_CHUNK;
        if end.saturating_sub(first) < min_src {
            let needed = end.saturating_sub(min_src);
            first = needed - (needed % STEPPE_H3_LATENTS_PER_CHUNK);
        }
        let target_start = scale * first;
        let target_end = target_frame_count(end, temporal)?;
        let keep_from = prev_target_end.saturating_sub(target_start);
        windows.push(TemporalWindow {
            src_start: first,
            src_end: end,
            target_start,
            target_end,
            keep_from,
        });
        prev_end = end;
        prev_target_end = target_end;
    }

    Ok(windows)
}

/// Compute the Steppe rectified-flow sigma schedule:
/// `u = linspace(1.0, 0.0, steps + 1)`, `sigma = shift * u / (1 + (shift - 1) * u)`.
pub fn compute_sigma_schedule(steps: usize, shift: f64) -> Result<Vec<f32>> {
    if steps == 0 {
        return Err(SteppeH3VideoError::Schedule(
            "Steppe sigma schedule requires steps >= 1".into(),
        ));
    }
    if !shift.is_finite() || shift <= 0.0 {
        return Err(SteppeH3VideoError::Schedule(format!(
            "Steppe sigma shift must be positive and finite, got {shift}"
        )));
    }
    Ok(strassen::diffusion::shifted_linear_schedule(steps, shift)
        .into_iter()
        .map(|s| s as f32)
        .collect())
}

/// Complete options for running [`SteppeH3VideoPipeline::upscale`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteppeUpscaleOptions {
    pub upscale_mode: SteppeUpscaleMode,
    pub sampling_mode: SteppeMode,
    /// Number of Euler steps (`None` -> `4` for `Fast4Step`, `30` for `Base`).
    pub steps: Option<usize>,
    /// SD3 sigma shift (`None` -> `1.0` for `Fast4Step`, `2.0` for `Base`).
    pub shift: Option<f64>,
    /// High-frequency factor in `[0.0, 1.0]`, or `None` (or negative) for learned `null_hff`.
    pub hff: Option<f32>,
    /// Guidance scale (`1.0` default; embedded in `Fast4Step`, HFF-CFG in `Base`).
    pub guidance: f32,
    /// Initial Gaussian noise scale (`1.0` default for H3 video).
    pub noise_scale: f32,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Exact block-level spatial tiling config.
    pub spatial_tiling: SpatialTilingConfig,
    /// Chunk-aligned temporal windowing config.
    pub temporal_tiling: TemporalTilingConfig,
    /// Enable per-block `StepGraph` CUDA Graph capture/replay when running on CUDA.
    pub use_cuda_graphs: bool,
}

impl SteppeUpscaleOptions {
    /// Default fast 4-step distilled upscaling options for `upscale_mode`.
    pub fn fast_4step(upscale_mode: SteppeUpscaleMode) -> Self {
        Self {
            upscale_mode,
            sampling_mode: SteppeMode::Fast4Step,
            steps: None,
            shift: None,
            hff: None,
            guidance: 1.0,
            noise_scale: 1.0,
            seed: 42,
            spatial_tiling: SpatialTilingConfig::untiled(),
            temporal_tiling: TemporalTilingConfig::disabled(),
            use_cuda_graphs: true,
        }
    }

    /// Default 30-step base flow upscaling options for `upscale_mode` (optional HFF + CFG).
    pub fn base_30step(upscale_mode: SteppeUpscaleMode) -> Self {
        Self {
            upscale_mode,
            sampling_mode: SteppeMode::Base,
            steps: None,
            shift: None,
            hff: None,
            guidance: 1.0,
            noise_scale: 1.0,
            seed: 42,
            spatial_tiling: SpatialTilingConfig::untiled(),
            temporal_tiling: TemporalTilingConfig::disabled(),
            use_cuda_graphs: true,
        }
    }

    /// Resolve effective `(steps, shift)` and validate against model `guided` capability.
    pub fn resolve_schedule(&self, cfg: &SteppeH3VideoConfig) -> Result<(usize, f64, Vec<f32>)> {
        let steps = self.steps.unwrap_or_else(|| self.sampling_mode.default_steps());
        let shift = self.shift.unwrap_or_else(|| self.sampling_mode.default_shift());
        match self.sampling_mode {
            SteppeMode::Fast4Step => {
                if !cfg.guided {
                    return Err(SteppeH3VideoError::Config(
                        "SteppeMode::Fast4Step requires a guided 4-step checkpoint (`conditioning.guidance_projection` present); use SteppeMode::Base for the 30-step base checkpoint".into(),
                    ));
                }
                if !(1..=4).contains(&steps) {
                    return Err(SteppeH3VideoError::Schedule(format!(
                        "SteppeMode::Fast4Step requires steps in 1..=4, got {steps}"
                    )));
                }
                if (shift - 1.0).abs() > 1e-6 {
                    return Err(SteppeH3VideoError::Schedule(format!(
                        "SteppeMode::Fast4Step requires shift == 1.0, got {shift}"
                    )));
                }
            }
            SteppeMode::Base => {
                if steps == 0 || steps > 200 {
                    return Err(SteppeH3VideoError::Schedule(format!(
                        "SteppeMode::Base requires steps in 1..=200, got {steps}"
                    )));
                }
            }
        }
        if let Some(h) = self.hff
            && h >= 0.0
            && h > 1.0
        {
            return Err(SteppeH3VideoError::Config(format!(
                "Steppe `hff` must be negative/None (null) or in [0.0, 1.0], got {h}"
            )));
        }
        let sigmas = compute_sigma_schedule(steps, shift)?;
        Ok((steps, shift, sigmas))
    }
}

/// Output of [`SteppeH3VideoPipeline::upscale`]: normalized MiniMax-H3 video latents ready for
/// `H3ViTDecoder::decode_video_streaming_rgb8`.
#[derive(Debug, Clone)]
pub struct SteppeUpscaleResult {
    /// Normalized upscaled latents flattened in `[B, C, T_out, H_out, W_out]` order (FP32).
    pub latents_f32: Vec<f32>,
    pub batch: usize,
    pub channels: usize,
    pub t_out: usize,
    pub h_out: usize,
    pub w_out: usize,
    /// Equivalent decoded MiniMax-H3 pixel frame count (`pixel_frames_of(t_out)`).
    pub pixel_frames_out: usize,
    pub mode: SteppeUpscaleMode,
    pub steps: usize,
    pub num_temporal_windows: usize,
}

/// Step-progress callback signature: `(step_1_based, total_steps, progress_0_to_1)`.
pub type SteppeStepCallback<'a> = &'a mut dyn FnMut(usize, usize, f64);

/// Parity-tap callback signature: `(name, step_index, shape, f32_values)`.
pub type SteppeTapCallback<'a> = &'a mut dyn FnMut(&str, Option<usize>, Vec<usize>, &[f32]);

/// Runtime execution hooks for [`SteppeH3VideoPipeline::upscale_with_hooks`].
///
/// Wires Tier-2 [`StepYieldGate`] preemption checkpoints, cooperative cancellation, 1-based step
/// progress callbacks, and optional `cr-420` parity tap recording onto every denoise step without
/// breaking existing [`SteppeH3VideoPipeline::upscale`] callers.
#[derive(Default)]
pub struct SteppeRunHooks<'a> {
    pub yield_gate: Option<Arc<StepYieldGate>>,
    pub cancel: Option<&'a AtomicBool>,
    pub on_step: Option<SteppeStepCallback<'a>>,
    pub on_tap: Option<SteppeTapCallback<'a>>,
}

/// High-level inference runner owning an [`Engine`] and loaded [`SteppeH3VideoTransformer`].
pub struct SteppeH3VideoPipeline {
    engine: Arc<Engine>,
    model: SteppeH3VideoTransformer,
    scratch_bytes: usize,
}

impl SteppeH3VideoPipeline {
    /// Wrap a loaded [`SteppeH3VideoTransformer`] and Strassen [`Engine`].
    pub fn new(engine: Arc<Engine>, model: SteppeH3VideoTransformer) -> Self {
        Self {
            engine,
            model,
            scratch_bytes: 128 * 1024 * 1024,
        }
    }

    /// Load a [`SteppeH3VideoPipeline`] directly from a TensorFS [`tensorfs::store::Checkpoint`]
    /// component on `engine` (isolating `SteppeH3VideoTransformer`'s loader from callers).
    pub fn load_from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<tensorfs::store::Checkpoint>,
        component_name: &str,
        config: SteppeH3VideoConfig,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let loader = strassen::weights::WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                checkpoint,
                component_name,
                strassen::adapter::QuantPolicy::force_bf16(),
            )?;
            let model = SteppeH3VideoTransformer::load(config, &loader)?;
            Ok(Self::new(engine, model))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, checkpoint, component_name, config);
            Err(SteppeH3VideoError::Strassen(strassen::Error::Unsupported(
                "live GPU checkpoint loading requires building with `cuda` feature".into(),
            )))
        }
    }

    pub fn with_scratch_bytes(mut self, scratch_bytes: usize) -> Self {
        self.scratch_bytes = scratch_bytes.max(16 * 1024 * 1024);
        self
    }

    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    #[inline]
    pub fn model(&self) -> &SteppeH3VideoTransformer {
        &self.model
    }

    #[inline]
    pub fn config(&self) -> &SteppeH3VideoConfig {
        self.model.config()
    }

    /// Upscale normalized MiniMax-H3 video latents `src_ncthw_f32` of shape
    /// `[batch, in_channels, t_src, h_src, w_src]` according to `opts`.
    pub fn upscale(
        &self,
        src_ncthw_f32: &[f32],
        shape: [usize; 5],
        opts: &SteppeUpscaleOptions,
    ) -> Result<SteppeUpscaleResult> {
        self.upscale_with_noise(src_ncthw_f32, shape, opts, None)
    }

    /// Upscale normalized MiniMax-H3 video latents with an optional caller-supplied initial
    /// Gaussian noise tensor (shape `[batch, in_channels, t_out, h_pad_out, w_pad_out]`) for
    /// exact deterministic comparisons (e.g. tiled vs untiled numerical equivalence).
    pub fn upscale_with_noise(
        &self,
        src_ncthw_f32: &[f32],
        shape: [usize; 5],
        opts: &SteppeUpscaleOptions,
        initial_noise: Option<&[f32]>,
    ) -> Result<SteppeUpscaleResult> {
        self.upscale_with_hooks(
            src_ncthw_f32,
            shape,
            opts,
            initial_noise,
            SteppeRunHooks::default(),
        )
    }

    /// Upscale normalized MiniMax-H3 video latents with preemption [`StepYieldGate`] checkpoints,
    /// cooperative cancellation, progress reporting, and `cr-420` parity tap recording.
    pub fn upscale_with_hooks(
        &self,
        src_ncthw_f32: &[f32],
        shape: [usize; 5],
        opts: &SteppeUpscaleOptions,
        initial_noise: Option<&[f32]>,
        mut hooks: SteppeRunHooks<'_>,
    ) -> Result<SteppeUpscaleResult> {
        check_steppe_cancelled(&hooks)?;
        let [batch, c, t_src, h_src, w_src] = shape;
        let cfg = self.model.config();
        if batch == 0 || c != cfg.in_channels || t_src == 0 || h_src == 0 || w_src == 0 {
            return Err(SteppeH3VideoError::Geometry(format!(
                "invalid Steppe source latent shape {shape:?} (expected in_channels={})",
                cfg.in_channels
            )));
        }
        let expected_src = batch * c * t_src * h_src * w_src;
        if src_ncthw_f32.len() != expected_src {
            return Err(SteppeH3VideoError::Geometry(format!(
                "source latent length {} != shape {shape:?} ({expected_src})",
                src_ncthw_f32.len()
            )));
        }

        let mode = opts.upscale_mode;
        let (steps, _shift, sigmas) = opts.resolve_schedule(cfg)?;
        let windows = plan_temporal_windows(t_src, mode.is_temporal(), opts.temporal_tiling)?;
        let t_out = target_frame_count(t_src, mode.is_temporal())?;
        let h_out = if mode.is_spatial() { h_src * 2 } else { h_src };
        let w_out = if mode.is_spatial() { w_src * 2 } else { w_src };

        // Bottom/right replicate padding on source so target is a multiple of window_size (8).
        let (pad_h_src, pad_w_src) =
            source_spatial_padding(h_src, w_src, mode.is_spatial(), cfg.window_size);
        let h_pad_src = h_src + pad_h_src;
        let w_pad_src = w_src + pad_w_src;
        let h_pad_out = if mode.is_spatial() { h_pad_src * 2 } else { h_pad_src };
        let w_pad_out = if mode.is_spatial() { w_pad_src * 2 } else { w_pad_src };

        // Validate spatial tiling against padded target dims upfront.
        let (tile_h, tile_w) = opts
            .spatial_tiling
            .resolve(h_pad_out, w_pad_out, cfg.window_size)?;

        // Working activation dtype: BF16 on CUDA, F32 on CPU.
        let act_dtype = if self.engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };

        // Clip-wide initial Gaussian noise `[batch, c, t_out, h_pad_out, w_pad_out]`.
        let noise_numel = batch * c * t_out * h_pad_out * w_pad_out;
        let clip_noise: Vec<f32> = match initial_noise {
            Some(buf) => {
                if buf.len() != noise_numel {
                    return Err(SteppeH3VideoError::Geometry(format!(
                        "initial_noise length {} != expected {noise_numel} ([{batch},{c},{t_out},{h_pad_out},{w_pad_out}])",
                        buf.len()
                    )));
                }
                buf.to_vec()
            }
            None => sample_gaussian_f32(noise_numel, opts.seed, opts.noise_scale),
        };
        if let Some(ref mut on_tap) = hooks.on_tap {
            on_tap(
                "initial_noise",
                None,
                vec![batch, c, t_out, h_pad_out, w_pad_out],
                &clip_noise,
            );
        }

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?;
        let stats = self.model.read_residual_stats(&ctx)?;
        let (res_mean, res_std) = stats.for_mode(mode);

        // Build 2D window RoPE table once for the entire clip.
        let rope_2d = build_rope_2d(&ctx, cfg.window_size, cfg.head_dim, cfg.rope_base)?;
        let has_st_blocks = (0..cfg.depth).any(|i| cfg.is_spatiotemporal_block(i));

        // Assemble final cropped output `[batch, c, t_out, h_out, w_out]`.
        let mut out_full = vec![0.0f32; batch * c * t_out * h_out * w_out];
        let total_global_steps = windows.len().saturating_mul(steps);
        let mut global_step: usize = 0;
        let _yield_loop_guard = hooks.yield_gate.as_ref().map(|g| g.enter_loop());

        for win in &windows {
            check_steppe_cancelled(&hooks)?;
            let t_s_win = win.src_len();
            let t_t_win = win.target_len();

            // Slice source frames `[win.src_start..win.src_end]` and upload + replicate pad.
            let src_win_host = slice_frames_ncthw(
                src_ncthw_f32,
                batch,
                c,
                t_src,
                h_src,
                w_src,
                win.src_start,
                t_s_win,
            );

            ctx.begin_step();
            let src_win_f32 = ctx.from_host_f32(&src_win_host, [batch, c, t_s_win, h_src, w_src])?;
            let padded_src_f32 = replicate_pad_2d(&ctx, &src_win_f32, pad_h_src, pad_w_src)?;
            let aligned_src_f32_tensor =
                align_source_tensor(&ctx, &padded_src_f32, t_t_win, h_pad_out, w_pad_out)?;
            let aligned_src_f32 = ctx.to_host_f32(&aligned_src_f32_tensor)?;

            let padded_src_work = if act_dtype == DType::Bf16 {
                strassen::nn::to_dtype(&ctx, &padded_src_f32, DType::Bf16)?
            } else {
                padded_src_f32
            };

            let prepared = self
                .model
                .prepare_source(&ctx, &padded_src_work, mode, t_t_win)?;

            let rope_3d = if has_st_blocks {
                Some(build_rope_3d(
                    &ctx,
                    t_t_win,
                    cfg.window_size,
                    cfg.head_dim,
                    cfg.rope_base,
                )?)
            } else {
                None
            };

            let mut graph_state = if opts.use_cuda_graphs && self.engine.is_cuda() {
                Some(SteppeGraphState::new(
                    &ctx,
                    true,
                    batch,
                    t_t_win,
                    h_pad_out,
                    w_pad_out,
                    cfg.width,
                    cfg.condition_dim,
                    tile_h,
                    tile_w,
                    act_dtype,
                )?)
            } else {
                None
            };

            // Slice clip-wide noise for this window `[win.target_start..win.target_end]`.
            let mut sample_f32 = slice_frames_ncthw(
                &clip_noise,
                batch,
                c,
                t_out,
                h_pad_out,
                w_pad_out,
                win.target_start,
                t_t_win,
            );

            let eff_hff = opts.hff.filter(|&v| v >= 0.0);
            let run_cfg = opts.sampling_mode == SteppeMode::Base
                && !cfg.guided
                && (opts.guidance - 1.0).abs() > 1e-6
                && eff_hff.is_some();

            // Rectified-flow Euler loop in FP32 latent state.
            for step_idx in 0..steps {
                check_steppe_cancelled(&hooks)?;
                let sigma = sigmas[step_idx];
                let next_sigma = sigmas[step_idx + 1];
                let dt = next_sigma - sigma;

                ctx.begin_step();
                let noisy_dev = match act_dtype {
                    DType::Bf16 => ctx.from_host_f32_as_bf16(
                        &sample_f32,
                        [batch, c, t_t_win, h_pad_out, w_pad_out],
                    )?,
                    _ => ctx.from_host_f32(
                        &sample_f32,
                        [batch, c, t_t_win, h_pad_out, w_pad_out],
                    )?,
                };

                let vel_f32 = if run_cfg {
                    // Base model HFF Classifier-Free Guidance:
                    // v = v_neg(null_hff) + guidance * (v_pos(hff) - v_neg(null_hff))
                    let v_pos_t = self.model.forward_velocity(
                        &mut ctx,
                        &noisy_dev,
                        &prepared,
                        sigma,
                        eff_hff,
                        1.0,
                        opts.spatial_tiling,
                        &rope_2d,
                        rope_3d.as_ref(),
                        graph_state.as_mut(),
                    )?;
                    let v_pos = ctx.to_host_f32(&v_pos_t)?;
                    check_steppe_cancelled(&hooks)?;

                    ctx.begin_step();
                    let noisy_dev_neg = match act_dtype {
                        DType::Bf16 => ctx.from_host_f32_as_bf16(
                            &sample_f32,
                            [batch, c, t_t_win, h_pad_out, w_pad_out],
                        )?,
                        _ => ctx.from_host_f32(
                            &sample_f32,
                            [batch, c, t_t_win, h_pad_out, w_pad_out],
                        )?,
                    };
                    let v_neg_t = self.model.forward_velocity(
                        &mut ctx,
                        &noisy_dev_neg,
                        &prepared,
                        sigma,
                        None,
                        1.0,
                        opts.spatial_tiling,
                        &rope_2d,
                        rope_3d.as_ref(),
                        graph_state.as_mut(),
                    )?;
                    let v_neg = ctx.to_host_f32(&v_neg_t)?;

                    let mut blended = vec![0.0f32; v_pos.len()];
                    cfg_blend_slice_f32(
                        CfgArgs {
                            cond: v_pos.as_slice(),
                            uncond: v_neg.as_slice(),
                            scale: opts.guidance,
                        },
                        &mut blended,
                    )?;
                    blended
                } else {
                    let v_t = self.model.forward_velocity(
                        &mut ctx,
                        &noisy_dev,
                        &prepared,
                        sigma,
                        eff_hff,
                        opts.guidance,
                        opts.spatial_tiling,
                        &rope_2d,
                        rope_3d.as_ref(),
                        graph_state.as_mut(),
                    )?;
                    ctx.to_host_f32(&v_t)?
                };

                for (s_val, &v_val) in sample_f32.iter_mut().zip(vel_f32.iter()) {
                    *s_val += dt * v_val;
                }

                let step_zero_based = global_step;
                global_step = global_step.saturating_add(1);
                if let Some(ref mut on_tap) = hooks.on_tap {
                    on_tap(
                        "denoise_step",
                        Some(step_zero_based),
                        vec![batch, c, t_t_win, h_pad_out, w_pad_out],
                        &sample_f32,
                    );
                }
                if let Some(ref mut on_step) = hooks.on_step {
                    on_step(global_step, total_global_steps, f64::from(sigma));
                }
                check_steppe_cancelled(&hooks)?;
                if let Some(ref gate) = hooks.yield_gate
                    && global_step < total_global_steps
                {
                    let engine = Arc::clone(&self.engine);
                    gate.maybe_yield_at_step_boundary(
                        step_zero_based,
                        hooks.cancel,
                        || {
                            let _ = engine.sync_compute();
                            Ok(engine.reclaim_own_vmm_weights() as u64)
                        },
                        || Ok(()),
                    )?;
                }
            }

            // FP32 residual reconstruction + spatial crop back to (h_out, w_out) + window merge.
            let hw_pad = h_pad_out * w_pad_out;
            let hw_out = h_out * w_out;
            for bi in 0..batch {
                for ci in 0..c {
                    let mean_c = res_mean[ci];
                    let std_c = res_std[ci];
                    let src_bc = (bi * c + ci) * t_t_win * hw_pad;
                    let dst_bc = (bi * c + ci) * t_out * hw_out;

                    for ti in 0..t_t_win {
                        let global_t = win.target_start + ti;
                        if ti < win.keep_from && !opts.temporal_tiling.blend_overlap {
                            continue;
                        }
                        let alpha = if ti < win.keep_from && opts.temporal_tiling.blend_overlap {
                            ((ti + 1) as f32) / ((win.keep_from + 1) as f32)
                        } else {
                            1.0
                        };
                        let src_t_base = src_bc + ti * hw_pad;
                        let dst_t_base = dst_bc + global_t * hw_out;
                        for y in 0..h_out {
                            let src_row = src_t_base + y * w_pad_out;
                            let dst_row = dst_t_base + y * w_out;
                            for x in 0..w_out {
                                let idx = src_row + x;
                                let recon =
                                    aligned_src_f32[idx] + mean_c + std_c * sample_f32[idx];
                                if alpha >= 1.0 {
                                    out_full[dst_row + x] = recon;
                                } else {
                                    out_full[dst_row + x] =
                                        out_full[dst_row + x] * (1.0 - alpha) + recon * alpha;
                                }
                            }
                        }
                    }
                }
            }
        }

        drop(_yield_loop_guard);
        if let Some(ref mut on_tap) = hooks.on_tap {
            on_tap(
                "final_latents",
                None,
                vec![batch, c, t_out, h_out, w_out],
                &out_full,
            );
        }

        let pixel_frames_out = pixel_frames_of(t_out)?;
        Ok(SteppeUpscaleResult {
            latents_f32: out_full,
            batch,
            channels: c,
            t_out,
            h_out,
            w_out,
            pixel_frames_out,
            mode,
            steps,
            num_temporal_windows: windows.len(),
        })
    }
}

fn check_steppe_cancelled(hooks: &SteppeRunHooks<'_>) -> Result<()> {
    if hooks
        .cancel
        .is_some_and(|flag| flag.load(Ordering::Acquire))
    {
        if let Some(ref gate) = hooks.yield_gate {
            gate.cancel();
        }
        return Err(SteppeH3VideoError::Strassen(strassen::Error::Cancelled));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn slice_frames_ncthw(
    buf: &[f32],
    batch: usize,
    c: usize,
    t_total: usize,
    h: usize,
    w: usize,
    t_start: usize,
    t_len: usize,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; batch * c * t_len * hw];
    for bi in 0..batch {
        for ci in 0..c {
            let src_bc = (bi * c + ci) * t_total * hw;
            let dst_bc = (bi * c + ci) * t_len * hw;
            let src_start = src_bc + t_start * hw;
            let copy_len = t_len * hw;
            out[dst_bc..dst_bc + copy_len].copy_from_slice(&buf[src_start..src_start + copy_len]);
        }
    }
    out
}

/// Deterministic Box-Muller standard normal sampler (SplitMix64 PRNG) scaled by `noise_scale`.
pub(crate) fn sample_gaussian_f32(n: usize, seed: u64, noise_scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut next_u01 = || -> f64 {
        let bits = next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    };

    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_u01().max(1e-12);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32 * noise_scale);
        if out.len() < n {
            out.push((r * theta.sin()) as f32 * noise_scale);
        }
    }
    out
}
