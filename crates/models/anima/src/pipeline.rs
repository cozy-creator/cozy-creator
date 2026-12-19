//! End-to-end `AnimaPipeline`: fixed `shift = 3.0` flow-match Euler scheduler, strict-FP32
//! latents, CFG interval `[0.15, 0.70)`, optional FBCache, img2img (`strength = 0.9`),
//! rectified-flow feathered inpainting (`_GROW=16, _FADE=8, _FREED=0.5`), caller LoRAs,
//! `QwenImageRgb` VAE encode/row-strip decode, and lossless WebP / PNG encoding.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use strassen_components::vae::qwen_image::{QwenImage21Vae, RowStripConfig};
use strassen::adapter::{AttentionPolicy, LoraSet};
use strassen::ctx::StepCtx;
use strassen::diffusion::{CfgArgs, cfg_blend_f32_or_bf16, img2img_init};
use strassen::engine::Engine;
use strassen::nn;
use strassen::noise::Noise;
use strassen::graph::StepGraph;
use strassen::tensor::{DType, Layout, Tensor};
use strassen::yield_gate::StepYieldGate;
use strassen::{Error, Result};
use strassen_components::fixture::DeterministicNormalRng;
use strassen_media::image::{
    RgbaImage, check_finite_rgb, f32_chw_to_rgba_u8, rgb8_to_rgba8, rgba8_to_nchw_neg1_1,
    rgba8_to_rgb8,
};
use strassen_media::mask::{
    DEFAULT_INPAINT_BOX_BLUR_PASSES, InpaintFeatherConfig, MaskBlurKernel,
    composite_inpaint_rgb_u8, downsample_mask_area_f32, feather_inpaint_mask_f32,
};

use crate::conditioner::AnimaTextConditioner;
use crate::config::{
    ANIMA_DEFAULT_CFG_INTERVAL_START, ANIMA_DEFAULT_CFG_INTERVAL_STOP, ANIMA_DEFAULT_GUIDANCE,
    ANIMA_DEFAULT_STEPS, ANIMA_DEFAULT_STRENGTH, ANIMA_PATCH_PX, ANIMA_SCHEDULER_SHIFT,
};
use crate::model::{CosmosTransformer3DModel, FirstBlockCacheState, build_cosmos_3d_rope};

/// Re-exported lone-frame RGB `AutoencoderKLQwenImage` (`QwenImageVaeVariant::QwenImageRgb`).
pub type AnimaVae = QwenImage21Vae;

/// Fixed-shift `FlowMatchEulerDiscreteScheduler` schedule matching Anima's `scheduler.json`
/// (`shift = 3.0`, `use_dynamic_shifting = false`).
#[derive(Debug, Clone, PartialEq)]
pub struct AnimaSchedule {
    /// Length `steps + 1`, decreasing from `sigma_0` down to terminal `0.0`.
    sigmas: Vec<f64>,
    pub shift: f64,
}

impl AnimaSchedule {
    /// Build full T2I schedule from `linspace(1.0, 1.0 / steps, steps)` shifted by
    /// `sigma = shift * s / (1 + (shift - 1) * s)` (matching Diffusers `AnimaSetTimestepsStep`).
    pub fn new(steps: usize, shift: f64) -> Self {
        let sigmas = strassen_components::schedule::FlowMatch {
            grid: strassen_components::schedule::FlowMatchGrid::DiffusersLinspace,
            shift: strassen_components::schedule::FlowMatchShift::Rational(shift),
            terminal: None,
            append_zero: true,
            precision: strassen_components::schedule::FlowMatchPrecision::F32,
        }
        .sigmas(steps, 0);
        Self { sigmas, shift }
    }

    /// Slice the schedule for img2img / inpainting according to Diffusers' `get_timesteps(steps, strength)`:
    /// `init_timestep = min(steps * strength, steps)`, `t_start = int(max(steps - init_timestep, 0))`.
    pub fn slice_for_strength(&self, strength: f64) -> Self {
        let total_steps = self.num_steps();
        let clamped = strength.clamp(0.0, 1.0);
        let init_timestep = ((total_steps as f64) * clamped).min(total_steps as f64);
        let t_start = ((total_steps as f64 - init_timestep).max(0.0)) as usize;
        let t_start = t_start.min(total_steps.saturating_sub(1));
        Self {
            sigmas: self.sigmas[t_start..].to_vec(),
            shift: self.shift,
        }
    }

    #[inline]
    pub fn sigmas(&self) -> &[f64] {
        &self.sigmas
    }

    #[inline]
    pub fn num_steps(&self) -> usize {
        self.sigmas.len().saturating_sub(1)
    }
}

/// Exact CFG interval predicate matching Diffusers `ClassifierFreeGuidance._is_cfg_enabled`:
/// active iff `guidance > 1.0` (not close to `1.0`) and
/// `int(start * total_steps) <= step < int(stop * total_steps)`.
#[inline]
pub fn cfg_active_at_step(
    step: usize,
    total_steps: usize,
    guidance: f32,
    interval: (f64, f64),
) -> bool {
    if (guidance - 1.0).abs() <= 1e-6 || interval.0 >= interval.1 || total_steps == 0 {
        return false;
    }
    let start_step = (interval.0 * (total_steps as f64)) as usize;
    let stop_step = (interval.1 * (total_steps as f64)) as usize;
    step >= start_step && step < stop_step
}

/// Optional start picture for img2img (`rgb8` resized to `(width, height)`).
#[derive(Debug, Clone)]
pub struct AnimaStartImage {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub strength: f64,
}

/// Optional pixel-space binary/soft inpaint mask (`1.0` = redraw, `0.0` = keep) at `(width, height)`.
#[derive(Debug, Clone)]
pub struct AnimaInpaintInput {
    pub start: AnimaStartImage,
    /// Raw pixel mask `[height * width]` in `[0.0, 1.0]` (`1.0` redraws).
    pub mask_01: Vec<f32>,
    /// Growth radius in pixels (`ANIMA_INPAINT_GROW_PX = 16`).
    pub grow_px: usize,
    /// Box-blur feather radius in pixels (`ANIMA_INPAINT_FADE_PX = 8`).
    pub fade_px: usize,
    /// Sigma threshold below which the feathered rim joins full redraw (`ANIMA_INPAINT_FREED_SIGMA = 0.5`).
    pub freed_sigma: f32,
}

/// Generation parameters for [`AnimaPipeline::generate`].
#[derive(Debug, Clone)]
pub struct AnimaGenerateParams {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub cfg_interval: (f64, f64),
    pub first_block_cache: f32,
    pub seed: u64,
    pub shift: f64,
    pub start_image: Option<AnimaStartImage>,
    pub inpaint: Option<AnimaInpaintInput>,
}

impl Default for AnimaGenerateParams {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: ANIMA_DEFAULT_STEPS,
            guidance_scale: ANIMA_DEFAULT_GUIDANCE,
            cfg_interval: (ANIMA_DEFAULT_CFG_INTERVAL_START, ANIMA_DEFAULT_CFG_INTERVAL_STOP),
            first_block_cache: 0.0,
            seed: 42,
            shift: ANIMA_SCHEDULER_SHIFT,
            start_image: None,
            inpaint: None,
        }
    }
}

/// Output of [`AnimaPipeline::generate`].
#[derive(Debug, Clone)]
pub struct AnimaOutput {
    /// Decoded uniform `RGBA8` image when VAE is loaded (`A = 255` for 3-channel VAEs, native
    /// `0..=255` alpha for 4-channel `Anima-RGBA` VAEs), else `None`.
    pub image: Option<RgbaImage>,
    /// Final denoised strict-FP32 latents `[1 * C * H_lat * W_lat]`.
    pub latents_f32: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub steps_run: usize,
    pub fb_cache_hits: usize,
    pub cancelled: bool,
}

/// Initial latent noise PRNG selection for Anima (`cr-402` / `cr-420`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnimaNoiseSource {
    /// Existing [`DeterministicNormalRng`] PRNG (default, preserving exact legacy parity).
    #[default]
    DeterministicNormalLegacy,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, `--parity` mode).
    TorchCpu,
}

/// Optional parity-oracle tap snapshots captured during [`AnimaPipeline::generate_with_taps`].
#[derive(Debug, Clone, Default)]
pub struct AnimaParityTaps {
    pub v_step0: Option<(Vec<usize>, Vec<f32>)>,
    pub latent_final: Option<(Vec<usize>, Vec<f32>)>,
}

/// End-to-end executable Anima Base 1.0 pipeline on `strassen::v1`.
#[derive(Debug)]
pub struct AnimaPipeline {
    pub transformer: CosmosTransformer3DModel,
    pub conditioner: AnimaTextConditioner,
    pub vae: Option<AnimaVae>,
    pub loras: Arc<LoraSet>,
    pub attn_policy: AttentionPolicy,
    pub graphs_enabled: bool,
    /// Batch `[cond, uncond]` into a single `B = 2` DiT pass on CFG steps whenever positive and
    /// negative conditioning tensors match in shape/dtype and FBCache is disabled (default `true`).
    pub batched_cfg: bool,
    pub yield_gate: Option<Arc<StepYieldGate>>,
    pub noise_source: AnimaNoiseSource,
}

impl AnimaPipeline {
    pub fn new(
        transformer: CosmosTransformer3DModel,
        conditioner: AnimaTextConditioner,
        vae: Option<AnimaVae>,
    ) -> Self {
        Self {
            transformer,
            conditioner,
            vae,
            loras: LoraSet::empty_arc(),
            attn_policy: AttentionPolicy::auto(),
            graphs_enabled: true,
            batched_cfg: true,
            yield_gate: None,
            noise_source: AnimaNoiseSource::DeterministicNormalLegacy,
        }
    }

    pub fn with_attn_policy(mut self, policy: AttentionPolicy) -> Self {
        self.attn_policy = policy;
        self
    }

    pub fn set_attn_policy(&mut self, policy: AttentionPolicy) {
        self.attn_policy = policy;
    }

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    /// Hot-swap the active runtime [`LoraSet`] in-place without reloading base DiT/VAE weights.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        self.loras = loras;
    }

    pub fn with_graphs_enabled(mut self, enabled: bool) -> Self {
        self.graphs_enabled = enabled;
        self
    }

    pub fn with_batched_cfg(mut self, enabled: bool) -> Self {
        self.batched_cfg = enabled;
        self
    }

    /// Attach a Tier 2 cooperative [`StepYieldGate`] checked between denoise steps.
    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    /// Replace or clear the attached [`StepYieldGate`].
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Select initial latent noise PRNG (`DeterministicNormalLegacy` default vs `TorchCpu` parity).
    pub fn set_noise_source(&mut self, source: AnimaNoiseSource) {
        self.noise_source = source;
    }

    fn sample_latent_noise(&self, seed: u64, len: usize) -> Vec<f32> {
        match self.noise_source {
            AnimaNoiseSource::DeterministicNormalLegacy => {
                DeterministicNormalRng::new(seed).next_gaussian_vec(len)
            }
            AnimaNoiseSource::TorchCpu => Noise::torch_cpu(seed).randn_f32(len),
        }
    }

    /// Spatial pixel stride required by VAE + Cosmos patchify (`vae_scale_factor * patch_size`).
    pub fn pixel_stride(&self) -> u32 {
        let vae_scale = self
            .vae
            .as_ref()
            .map_or(8u32, |v| v.config.spatial_scale_factor());
        let p = self.transformer.config.patch_size[1].max(self.transformer.config.patch_size[2]) as u32;
        (vae_scale * p).max(ANIMA_PATCH_PX / 8 * p)
    }

    /// Run `AnimaTextConditioner` on raw Qwen3-0.6B `FinalNorm` BF16 bytes `[s_src, source_dim]`
    /// and T5 Unigram token IDs, returning a persistent `[1, max(S_t5, min_seq), target_dim]` BF16 tensor.
    pub fn condition_prompt(
        &self,
        ctx: &StepCtx,
        qwen_hidden_bf16: &[u8],
        qwen_seq_len: usize,
        t5_input_ids: &[u32],
    ) -> Result<Tensor> {
        let src_dim = self.conditioner.config.source_dim;
        let expected_bytes = qwen_seq_len * src_dim * 2;
        if qwen_hidden_bf16.len() != expected_bytes {
            return Err(Error::Config(format!(
                "Anima Qwen3 hidden bytes {} != expected {} ({}x{} BF16)",
                qwen_hidden_bf16.len(),
                expected_bytes,
                qwen_seq_len,
                src_dim
            )));
        }
        let src = ctx.from_host_bf16(qwen_hidden_bf16, [1, qwen_seq_len, src_dim])?;
        let cond = self.conditioner.forward(ctx, &src, t5_input_ids)?;
        let c = nn::contiguous(ctx, &cond)?;
        let mut persistent = ctx.alloc_persistent(c.dim_vec(), c.dtype())?;
        nn::copy_into(ctx, &c, &mut persistent)?;
        Ok(persistent)
    }

    /// Execute T2I, img2img, or rectified-flow feathered inpainting end-to-end.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<F>(
        &mut self,
        engine: Arc<Engine>,
        params: &AnimaGenerateParams,
        pos_qwen_bf16: &[u8],
        pos_qwen_seq: usize,
        pos_t5_ids: &[u32],
        neg_inputs: Option<(&[u8], usize, &[u32])>,
        cancel_flag: Option<Arc<AtomicBool>>,
        on_step: F,
    ) -> Result<AnimaOutput>
    where
        F: FnMut(usize, usize),
    {
        self.generate_with_taps(
            engine,
            params,
            pos_qwen_bf16,
            pos_qwen_seq,
            pos_t5_ids,
            neg_inputs,
            cancel_flag,
            None,
            on_step,
        )
    }

    /// Execute T2I, img2img, or rectified-flow feathered inpainting with optional
    /// [`AnimaParityTaps`] capture (`cr-420`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_taps<F>(
        &mut self,
        engine: Arc<Engine>,
        params: &AnimaGenerateParams,
        pos_qwen_bf16: &[u8],
        pos_qwen_seq: usize,
        pos_t5_ids: &[u32],
        neg_inputs: Option<(&[u8], usize, &[u32])>,
        cancel_flag: Option<Arc<AtomicBool>>,
        mut parity_taps: Option<&mut AnimaParityTaps>,
        mut on_step: F,
    ) -> Result<AnimaOutput>
    where
        F: FnMut(usize, usize),
    {
        let vae_scale = self
            .vae
            .as_ref()
            .map_or(8u32, |v| v.config.spatial_scale_factor());
        let ph = self.transformer.config.patch_size[1] as u32;
        let pw = self.transformer.config.patch_size[2] as u32;
        let stride_h = vae_scale * ph;
        let stride_w = vae_scale * pw;
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(stride_w)
            || !params.height.is_multiple_of(stride_h)
        {
            return Err(Error::Config(format!(
                "Anima output {}x{} must be positive multiples of ({stride_w}, {stride_h})",
                params.width, params.height
            )));
        }
        if params.steps == 0 {
            return Err(Error::Config("Anima steps must be >= 1".into()));
        }

        let lat_h = (params.height / vae_scale) as usize;
        let lat_w = (params.width / vae_scale) as usize;
        let lat_c = self.transformer.config.in_channels;
        let lat_numel = lat_c * lat_h * lat_w;

        let mut interval = params.cfg_interval;
        if interval.0 > interval.1 {
            interval = (interval.1, interval.0);
        }

        let scratch_bytes = if engine.is_cuda() {
            512 * 1024 * 1024
        } else {
            64 * 1024 * 1024
        };
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), scratch_bytes)?
            .with_attn_policy(self.attn_policy.clone())
            .with_loras(Arc::clone(&self.loras));
        if let Some(ref flag) = cancel_flag {
            ctx = ctx.with_cancel(Arc::clone(flag));
        }

        // 1. Condition positive (and optional negative) prompt via AnimaTextConditioner.
        ctx.begin_step();
        let pos_embeds =
            self.condition_prompt(&ctx, pos_qwen_bf16, pos_qwen_seq, pos_t5_ids)?;
        let neg_embeds = match neg_inputs {
            Some((neg_q, neg_seq, neg_t5)) if params.guidance_scale > 1.0 && interval.0 < interval.1 => {
                Some(self.condition_prompt(&ctx, neg_q, neg_seq, neg_t5)?)
            }
            _ => None,
        };

        // 2. Build 3D Split-Half NTK RoPE table (persisted across steps).
        let rope_scratch = build_cosmos_3d_rope(&ctx, &self.transformer.config, 1, lat_h, lat_w)?;
        let mut cos_p = ctx.alloc_persistent(rope_scratch.cos().dim_vec(), DType::F32)?;
        let mut sin_p = ctx.alloc_persistent(rope_scratch.sin().dim_vec(), DType::F32)?;
        nn::copy_into(&ctx, rope_scratch.cos(), &mut cos_p)?;
        nn::copy_into(&ctx, rope_scratch.sin(), &mut sin_p)?;
        let rope = strassen::nn::RopeTable::from_cos_sin(
            cos_p,
            sin_p,
            self.transformer.config.attention_head_dim,
            strassen::nn::RopeLayout::SplitHalf,
        )?;

        // 3. Build schedule & initialize strict-FP32 latents (T2I, img2img, or feathered inpaint).
        let full_schedule = AnimaSchedule::new(params.steps, params.shift);
        let noise_f32 = self.sample_latent_noise(params.seed, lat_numel);

        struct InpaintLatentHeld {
            image_latents: Tensor,
            noise: Tensor,
            lat_mask: Tensor,
            lat_inv_mask: Tensor,
            freed_mask: Tensor,
            freed_inv_mask: Tensor,
            freed_sigma: f32,
        }

        let mut inpaint_pixel_mask: Option<(Vec<u8>, Vec<f32>)> = None;
        let mut inpaint_latent_held: Option<InpaintLatentHeld> = None;

        let (schedule, init_latents_f32) = if let Some(ref inp) = params.inpaint {
            let start = &inp.start;
            let image_latents = self.encode_start_image_f32(&ctx, start, lat_c, lat_h, lat_w)?;
            let strength = start.strength.clamp(1e-4, 1.0);
            let sched = full_schedule.slice_for_strength(strength);
            let mut init = vec![0.0_f32; noise_f32.len()];
            img2img_init(&image_latents, &noise_f32, sched.sigmas()[0], &mut init)?;

            let feather_cfg = InpaintFeatherConfig {
                grow_px: inp.grow_px,
                mask_blur: inp.fade_px as f32,
                kernel: MaskBlurKernel::BoxPasses {
                    radius: inp.fade_px,
                    passes: DEFAULT_INPAINT_BOX_BLUR_PASSES,
                },
                preserve_original_mask: true,
            };
            let feathered = feather_inpaint_mask_f32(
                &inp.mask_01,
                params.width as usize,
                params.height as usize,
                &feather_cfg,
            )
            .map_err(|e| Error::Config(format!("inpaint mask feathering failed: {e}")))?;
            let lat_mask = downsample_mask_area_f32(
                &feathered,
                params.width as usize,
                params.height as usize,
                lat_w,
                lat_h,
            )
            .map_err(|e| Error::Config(format!("inpaint mask area downsample failed: {e}")))?;
            let lat_mask_clamped: Vec<f32> = lat_mask.iter().map(|&m| m.clamp(0.0, 1.0)).collect();
            let lat_inv_mask: Vec<f32> = lat_mask_clamped.iter().map(|&m| 1.0 - m).collect();
            let freed_mask: Vec<f32> = lat_mask_clamped
                .iter()
                .map(|&m| if m > 0.0 { 1.0 } else { 0.0 })
                .collect();
            let freed_inv_mask: Vec<f32> = freed_mask.iter().map(|&m| 1.0 - m).collect();

            inpaint_pixel_mask = Some((start.rgb.clone(), feathered));
            inpaint_latent_held = Some(InpaintLatentHeld {
                image_latents: ctx.from_host_f32(&image_latents, [1, lat_c, lat_h, lat_w])?,
                noise: ctx.from_host_f32(&noise_f32, [1, lat_c, lat_h, lat_w])?,
                lat_mask: ctx.from_host_f32(&lat_mask_clamped, [1, 1, lat_h, lat_w])?,
                lat_inv_mask: ctx.from_host_f32(&lat_inv_mask, [1, 1, lat_h, lat_w])?,
                freed_mask: ctx.from_host_f32(&freed_mask, [1, 1, lat_h, lat_w])?,
                freed_inv_mask: ctx.from_host_f32(&freed_inv_mask, [1, 1, lat_h, lat_w])?,
                freed_sigma: inp.freed_sigma,
            });
            (sched, init)
        } else if let Some(ref start) = params.start_image {
            let image_latents = self.encode_start_image_f32(&ctx, start, lat_c, lat_h, lat_w)?;
            let strength = start.strength.clamp(1e-4, 1.0);
            let sched = full_schedule.slice_for_strength(strength);
            let mut init = vec![0.0_f32; noise_f32.len()];
            img2img_init(&image_latents, &noise_f32, sched.sigmas()[0], &mut init)?;
            (sched, init)
        } else {
            (full_schedule, noise_f32)
        };

        let total_steps = schedule.num_steps();
        let sigmas = schedule.sigmas();

        let use_fb = params.first_block_cache > 0.0;
        let mut fb_cond = use_fb.then(|| FirstBlockCacheState::new(params.first_block_cache));
        let mut fb_uncond = use_fb.then(|| FirstBlockCacheState::new(params.first_block_cache));

        // When `pos_embeds` and `neg_embeds` match in shape/dtype (100% of canonical 512-token
        // runs) and FBCache is off, concatenate `[pos_embeds, neg_embeds]` into ONE persistent
        // `[2, S_txt, D]` tensor and run CFG steps as a single `B = 2` DiT forward pass using
        // isolated CUDA Graph slot namespaces (`0` for `B = 1` unguided steps, `1` for `B = 2` CFG
        // steps). Otherwise, fall back to sequential `B = 1` `cond` + `uncond` passes (sharing one
        // persistent staging buffer when shapes match, or dual namespaces when shapes differ).
        // Graphs always drop before `ctx` (no cross-request dangling persistent VAs).
        let embeds_match_shape = neg_embeds
            .as_ref()
            .is_some_and(|neg| neg.shape() == pos_embeds.shape() && neg.dtype() == pos_embeds.dtype());
        let use_batched_cfg = self.batched_cfg && !use_fb && embeds_match_shape;
        let batched_embeds = if use_batched_cfg {
            let neg = neg_embeds.as_ref().expect("checked in embeds_match_shape");
            let cat = nn::cat(&ctx, &[&pos_embeds, neg], 0)?;
            let c = nn::contiguous(&ctx, &cat)?;
            let mut persistent = ctx.alloc_persistent(c.dim_vec(), c.dtype())?;
            nn::copy_into(&ctx, &c, &mut persistent)?;
            Some(persistent)
        } else {
            None
        };
        let share_embeds_staging = !use_batched_cfg && embeds_match_shape;
        let mut active_embeds = if share_embeds_staging {
            Some(ctx.alloc_persistent(pos_embeds.dim_vec(), pos_embeds.dtype())?)
        } else {
            None
        };
        let graphs_active = self.graphs_enabled && engine.is_cuda() && !use_fb;
        let (mut graph_cond, mut graph_uncond) =
            anima_step_graphs(graphs_active, share_embeds_staging);

        // Keep strict-FP32 latents and BF16 transformer input staging resident on device across
        // all denoising steps (zero per-step D2H/H2D stalls and stable VAs for CUDA Graphs).
        let mut latents_dev = ctx.from_host_f32(&init_latents_f32, [1, lat_c, lat_h, lat_w])?;
        let mut lat_bf16_buf = ctx.alloc_persistent([1, lat_c, lat_h, lat_w], DType::Bf16)?;
        let lat_b2_bf16_buf = if use_batched_cfg {
            Some(ctx.alloc_persistent([2, lat_c, lat_h, lat_w], DType::Bf16)?)
        } else {
            None
        };
        let mut cond_f32_buf = if !use_batched_cfg && neg_embeds.is_some() {
            Some(ctx.alloc_persistent([1, lat_c, lat_h, lat_w], DType::F32)?)
        } else {
            None
        };

        // 4. Denoising loop (strict-FP32 Euler integration + CFG interval + rectified-flow inpaint
        //    + Tier 2 StepYieldGate on every step).
        let _plan_guard = ctx.engine().denoise_plan_guard();
        let yield_gate = self.yield_gate.clone();
        let _yield_loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());
        for i in 0..total_steps {
            if let Some(ref flag) = cancel_flag
                && flag.load(std::sync::atomic::Ordering::Relaxed)
            {
                let latents_f32 = ctx.to_host_f32(&latents_dev)?;
                return Ok(AnimaOutput {
                    image: None,
                    latents_f32,
                    width: params.width,
                    height: params.height,
                    steps_run: i,
                    fb_cache_hits: fb_cond.as_ref().map_or(0, |c| c.hits)
                        + fb_uncond.as_ref().map_or(0, |c| c.hits),
                    cancelled: true,
                });
            }

            ctx.begin_step();
            let sigma = sigmas[i];
            let sigma_next = sigmas[i + 1];
            let dt = (sigma_next - sigma) as f32;
            let t_norm = sigma as f32;
            let allow_fb_skip = i > 0 && i + 1 < total_steps;
            let guided = neg_embeds.is_some()
                && cfg_active_at_step(i, total_steps, params.guidance_scale, interval);

            if guided && let Some(ref b2_embeds) = batched_embeds {
                let b2_buf = lat_b2_bf16_buf
                    .as_ref()
                    .expect("allocated when use_batched_cfg");
                ctx.scope(|s| {
                    let lat_bf16 = nn::to_dtype(s, &latents_dev, DType::Bf16)?;
                    let mut slot0 = b2_buf.narrow(0, 0, 1)?;
                    let mut slot1 = b2_buf.narrow(0, 1, 1)?;
                    nn::copy_into(s, &lat_bf16, &mut slot0)?;
                    nn::copy_into(s, &lat_bf16, &mut slot1)
                })?;
                let out_b2 = self.transformer.forward(
                    &mut ctx,
                    b2_buf,
                    t_norm,
                    b2_embeds,
                    &rope,
                    graph_uncond.as_mut(),
                    None,
                    false,
                )?;
                let g = params.guidance_scale;
                let capture_v0 = i == 0 && parity_taps.is_some();
                let v0_host = ctx.scope(|s| {
                    let cond_f32 = nn::to_dtype(s, &out_b2.narrow(0, 0, 1)?, DType::F32)?;
                    let uncond_f32 = nn::to_dtype(s, &out_b2.narrow(0, 1, 1)?, DType::F32)?;
                    let pred = cfg_blend_f32_or_bf16(
                        s,
                        CfgArgs {
                            cond: &cond_f32,
                            uncond: &uncond_f32,
                            scale: g,
                        },
                    )?;
                    let v0 = if capture_v0 {
                        Some(s.to_host_f32(&pred)?)
                    } else {
                        None
                    };
                    nn::euler_step_in_place(s, &mut latents_dev, &pred, dt)?;
                    Ok(v0)
                })?;
                if let (Some(v0), Some(taps)) = (v0_host, parity_taps.as_deref_mut()) {
                    taps.v_step0 = Some((vec![1, lat_c, lat_h, lat_w], v0));
                }
            } else {
                ctx.scope(|s| {
                    let lat_bf16 = nn::to_dtype(s, &latents_dev, DType::Bf16)?;
                    nn::copy_into(s, &lat_bf16, &mut lat_bf16_buf)
                })?;
                if let Some(ref mut staged) = active_embeds {
                    nn::copy_into(&ctx, &pos_embeds, staged)?;
                }
                let cond_embeds = active_embeds.as_ref().unwrap_or(&pos_embeds);
                let cond_out = self.transformer.forward(
                    &mut ctx,
                    &lat_bf16_buf,
                    t_norm,
                    cond_embeds,
                    &rope,
                    graph_cond.as_mut(),
                    fb_cond.as_mut(),
                    allow_fb_skip,
                )?;

                if guided {
                    {
                        let cond_buf = cond_f32_buf
                            .as_mut()
                            .expect("allocated when !use_batched_cfg && neg_embeds.is_some()");
                        ctx.scope(|s| {
                            let cond_f32 = nn::to_dtype(s, &cond_out, DType::F32)?;
                            nn::copy_into(s, &cond_f32, cond_buf)
                        })?;
                    }
                    let neg = neg_embeds.as_ref().expect("checked is_some");
                    ctx.begin_step();
                    if let Some(ref mut staged) = active_embeds {
                        nn::copy_into(&ctx, neg, staged)?;
                    }
                    let (uncond_embeds, uncond_graph) = if let Some(ref staged) = active_embeds {
                        (staged, graph_cond.as_mut())
                    } else {
                        (neg, graph_uncond.as_mut())
                    };
                    let uncond_out = self.transformer.forward(
                        &mut ctx,
                        &lat_bf16_buf,
                        t_norm,
                        uncond_embeds,
                        &rope,
                        uncond_graph,
                        fb_uncond.as_mut(),
                        allow_fb_skip,
                    )?;
                    let g = params.guidance_scale;
                    let cond_buf = cond_f32_buf
                        .as_ref()
                        .expect("allocated when !use_batched_cfg && neg_embeds.is_some()");
                    let capture_v0 = i == 0 && parity_taps.is_some();
                    let v0_host = ctx.scope(|s| {
                        let uncond_f32 = nn::to_dtype(s, &uncond_out, DType::F32)?;
                        let pred = cfg_blend_f32_or_bf16(
                            s,
                            CfgArgs {
                                cond: cond_buf,
                                uncond: &uncond_f32,
                                scale: g,
                            },
                        )?;
                        let v0 = if capture_v0 {
                            Some(s.to_host_f32(&pred)?)
                        } else {
                            None
                        };
                        nn::euler_step_in_place(s, &mut latents_dev, &pred, dt)?;
                        Ok(v0)
                    })?;
                    if let (Some(v0), Some(taps)) = (v0_host, parity_taps.as_deref_mut()) {
                        taps.v_step0 = Some((vec![1, lat_c, lat_h, lat_w], v0));
                    }
                } else {
                    let capture_v0 = i == 0 && parity_taps.is_some();
                    let v0_host = ctx.scope(|s| {
                        let cond_f32 = nn::to_dtype(s, &cond_out, DType::F32)?;
                        let v0 = if capture_v0 {
                            Some(s.to_host_f32(&cond_f32)?)
                        } else {
                            None
                        };
                        nn::euler_step_in_place(s, &mut latents_dev, &cond_f32, dt)?;
                        Ok(v0)
                    })?;
                    if let (Some(v0), Some(taps)) = (v0_host, parity_taps.as_deref_mut()) {
                        taps.v_step0 = Some((vec![1, lat_c, lat_h, lat_w], v0));
                    }
                }
            }

            if let Some(ref held) = inpaint_latent_held {
                let sigma_f32 = sigma_next as f32;
                let (active_mask, active_inv_mask) = if sigma_f32 > held.freed_sigma {
                    (&held.lat_mask, &held.lat_inv_mask)
                } else {
                    (&held.freed_mask, &held.freed_inv_mask)
                };
                ctx.scope(|s| {
                    let mut kept = s.alloc([1, lat_c, lat_h, lat_w], DType::F32)?;
                    nn::copy_into(s, &held.image_latents, &mut kept)?;
                    nn::scale_in_place(s, &mut kept, 1.0 - sigma_f32)?;
                    nn::euler_step_in_place(s, &mut kept, &held.noise, sigma_f32)?;
                    let masked_lat = nn::mul_spatial_gate_nchw(s, &latents_dev, active_mask)?;
                    let masked_kept = nn::mul_spatial_gate_nchw(s, &kept, active_inv_mask)?;
                    nn::copy_into(s, &masked_lat, &mut latents_dev)?;
                    nn::add_in_place(s, &mut latents_dev, &masked_kept)
                })?;
            }

            on_step(i + 1, total_steps);

            if let Some(ref gate) = yield_gate
                && i + 1 < total_steps
            {
                let allow_plan_activate = !graphs_active || i >= 1;
                let eng = Arc::clone(&engine);
                let loras_ref = Arc::clone(&self.loras);
                gate.maybe_yield_at_step_boundary_with(
                    i,
                    cancel_flag.as_deref(),
                    &mut self.transformer,
                    |transformer| {
                        eng.sync_compute()?;
                        transformer.suspend_vmm_plans();
                        Ok(eng.reclaim_own_vmm_weights() as u64)
                    },
                    |transformer| transformer.resume_vmm_plans(&loras_ref, allow_plan_activate),
                )?;
            }
        }
        drop(_yield_loop_guard);

        // Single host readback after all denoising steps complete.
        let latents_f32 = ctx.to_host_f32(&latents_dev)?;
        if let Some(taps) = parity_taps {
            taps.latent_final = Some((vec![1, lat_c, lat_h, lat_w], latents_f32.clone()));
        }

        // 5. Decode denoised latents via QwenImageRgb VAE (adaptive untiled with row-strip OOM fallback).
        drop(_plan_guard);
        let image = if let Some(ref vae) = self.vae {
            let vae_engine = Arc::clone(ctx.engine());
            let vae_dtype = vae.weight_dtype();
            let denorm_f32 = denormalize_latents_nchw_f32(
                &latents_f32,
                lat_c,
                lat_h,
                lat_w,
                &vae.config.latents_mean,
                &vae.config.latents_std,
            )?;
            let free_vram = vae_engine
                .mem_info()
                .map(|(used, total)| total.saturating_sub(used));
            let initial_strip = QwenImage21Vae::select_row_strip_config_for_free_vram(
                params.width,
                params.height,
                free_vram,
            );
            let run_decode_attempt = |strip_cfg: Option<&RowStripConfig>| -> Result<Vec<f32>> {
                let dec_ctx = StepCtx::with_engine(Arc::clone(&vae_engine), 64 * 1024 * 1024)?;
                let z_f32 = dec_ctx.from_host_f32(&denorm_f32, [1, lat_c, lat_h, lat_w])?;
                let z_vae = nn::to_dtype(&dec_ctx, &z_f32, vae_dtype)?.with_layout(Layout::Nchw);
                let decoded_nchw = if let Some(cfg) = strip_cfg {
                    vae.decode_nchw_row_strips(&dec_ctx, &z_vae, cfg)?
                } else {
                    vae.decode_nchw(&dec_ctx, &z_vae)?
                };
                dec_ctx.to_host_f32(&decoded_nchw)
            };
            let decoded_f32 = match run_decode_attempt(initial_strip.as_ref()) {
                Ok(vals) => Ok(vals),
                Err(err) if initial_strip.is_none() && is_vram_oom_error(&err) => {
                    vae_engine.release_ephemeral_buffers();
                    let _ = vae_engine.release_cudnn_scratch();
                    run_decode_attempt(Some(&RowStripConfig::default()))
                }
                Err(err) => Err(err),
            }
            .map_err(|e| Error::Kernel(format!("Anima VAE decode failed: {e}")))?;
            check_finite_rgb(&decoded_f32)
                .map_err(|e| Error::Kernel(format!("Anima VAE decode non-finite pixels: {e}")))?;
            let out_c = vae.config.out_channels;
            let (mut rgba, _stats) =
                f32_chw_to_rgba_u8(&decoded_f32, out_c, params.width, params.height)
                    .map_err(|e| Error::Kernel(format!("Anima VAE pixel conversion failed: {e}")))?;
            if let Some((ref kept_rgb, ref feathered_mask)) = inpaint_pixel_mask {
                let rgb = composite_inpaint_rgb_u8(
                    &rgba8_to_rgb8(&rgba),
                    kept_rgb,
                    feathered_mask,
                    params.width as usize,
                    params.height as usize,
                )
                .map_err(|e| Error::Config(format!("inpaint pixel composite failed: {e}")))?;
                for (dst, src) in rgba
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(rgb.as_chunks::<3>().0)
                {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                }
            }
            Some(RgbaImage {
                width: params.width as usize,
                height: params.height as usize,
                data: rgba,
            })
        } else {
            None
        };

        let fb_cache_hits = fb_cond.as_ref().map_or(0, |c| c.hits)
            + fb_uncond.as_ref().map_or(0, |c| c.hits);

        Ok(AnimaOutput {
            image,
            latents_f32,
            width: params.width,
            height: params.height,
            steps_run: total_steps,
            fb_cache_hits,
            cancelled: false,
        })
    }

    fn encode_start_image_f32(
        &self,
        ctx: &StepCtx,
        start: &AnimaStartImage,
        lat_c: usize,
        lat_h: usize,
        lat_w: usize,
    ) -> Result<Vec<f32>> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Config("Anima img2img / inpaint requires a loaded QwenImageRgb VAE".into())
        })?;
        let w = start.width as usize;
        let h = start.height as usize;
        let hw = w * h;
        if start.rgb.len() != hw * 3 {
            return Err(Error::Config(format!(
                "Anima start image RGB length {} != {} ({}x{}x3)",
                start.rgb.len(),
                hw * 3,
                w,
                h
            )));
        }
        let in_c = vae.config.in_channels;
        let rgba = rgb8_to_rgba8(&start.rgb);
        let nchw = rgba8_to_nchw_neg1_1(&rgba, in_c, start.width, start.height)
            .map_err(|e| Error::Config(format!("Anima start image conversion failed: {e}")))?;
        let pixels_f32 = ctx.from_host_f32(&nchw, [1, in_c, h, w])?;
        let pixels_vae =
            nn::to_dtype(ctx, &pixels_f32, vae.weight_dtype())?.with_layout(Layout::Nchw);
        let z = vae
            .encode_nchw(ctx, &pixels_vae)
            .map_err(|e| Error::Kernel(format!("Anima VAE encode failed: {e}")))?;
        let z_f32 = ctx.to_host_f32(&z)?;
        if z_f32.len() != lat_c * lat_h * lat_w {
            return Err(Error::Config(format!(
                "Anima VAE encoded latent size {} != expected {} ({lat_c}x{lat_h}x{lat_w})",
                z_f32.len(),
                lat_c * lat_h * lat_w
            )));
        }
        Ok(z_f32)
    }
}

/// Build per-request `StepGraph` instances for Anima CFG without engine slot collisions:
/// - Same-shape `pos_embeds` & `neg_embeds`: one shared `StepGraph` (`slot_namespace = 0`) paired
///   with a single persistent `active_embeds` staging buffer.
/// - Mismatched-shape `pos_embeds` & `neg_embeds`: two isolated `StepGraph` instances in distinct
///   engine slot namespaces (`0` for `cond`, `1` for `uncond`).
fn anima_step_graphs(
    graphs_active: bool,
    share_embeds_staging: bool,
) -> (Option<StepGraph>, Option<StepGraph>) {
    if !graphs_active {
        return (None, None);
    }
    if share_embeds_staging {
        (Some(StepGraph::new(true)), None)
    } else {
        (
            Some(StepGraph::with_slot_namespace(true, 0)),
            Some(StepGraph::with_slot_namespace(true, 1)),
        )
    }
}

/// Default img2img strength (`0.9`).
pub const fn default_strength() -> f64 {
    ANIMA_DEFAULT_STRENGTH
}

/// Denormalize standardized NCHW latents `[1, C, H, W]` in strict FP32 prior to calling
/// [`QwenImage21Vae::decode_nchw_row_strips`] (`z_denorm[c] = z[c] * latents_std[c] + latents_mean[c]`),
/// matching Diffusers `AnimaPipeline` and `AutoencoderKLQwenImage::decode`.
pub fn denormalize_latents_nchw_f32(
    latents_f32: &[f32],
    channels: usize,
    lat_h: usize,
    lat_w: usize,
    latents_mean: &[f32],
    latents_std: &[f32],
) -> Result<Vec<f32>> {
    if latents_mean.len() != channels || latents_std.len() != channels {
        return Err(Error::Config(format!(
            "Anima VAE latents_mean ({}) / latents_std ({}) lengths must match latent channels ({channels})",
            latents_mean.len(),
            latents_std.len()
        )));
    }
    let hw = lat_h.checked_mul(lat_w).ok_or_else(|| {
        Error::Config(format!(
            "Anima latent spatial dims ({lat_h}x{lat_w}) overflow usize"
        ))
    })?;
    let expected = channels.checked_mul(hw).ok_or_else(|| {
        Error::Config(format!(
            "Anima latent tensor dims ({channels}x{lat_h}x{lat_w}) overflow usize"
        ))
    })?;
    if latents_f32.len() != expected {
        return Err(Error::Config(format!(
            "Anima latent buffer len {} != expected {} ({channels}x{lat_h}x{lat_w})",
            latents_f32.len(),
            expected
        )));
    }
    let mut denorm = vec![0.0f32; expected];
    for c in 0..channels {
        let mean = latents_mean[c];
        let std = latents_std[c];
        if !mean.is_finite() || !std.is_finite() || std <= 0.0 {
            return Err(Error::Config(format!(
                "Anima VAE invalid latents_mean/std at channel {c}: mean={mean}, std={std}"
            )));
        }
        let base = c * hw;
        for p in 0..hw {
            denorm[base + p] = latents_f32[base + p] * std + mean;
        }
    }
    Ok(denorm)
}

/// Returns `true` when `err` represents a GPU/VRAM out-of-memory failure (either direct
/// `Error::OutOfMemory` or a wrapped CUDA/cuDNN kernel OOM error string).
fn is_vram_oom_error(err: &Error) -> bool {
    if matches!(err, Error::OutOfMemory(_)) {
        return true;
    }
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("cuda_error_out_of_memory") || msg.contains("out of memory")
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;

    use strassen_components::vae::qwen_image::{
        QWEN2_VAE_RMS_NORM_EPS, QwenImage21VaeConfig, QwenImageVaeVariant,
    };
    use serde_json::Value;
    use strassen::{QuantLane, SmArch};
    use strassen::internal::models::{BlockGroupKind, DitArchitecture};
    use strassen::weights::WeightLoader;
    use strassen_media::image::encode_webp_rgba;

    use super::*;
    use crate::config::{
        ANIMA_CONDITIONER_EXPECTED_TENSORS, ANIMA_DIT_EXPECTED_TENSORS, ANIMA_VAE_EXPECTED_TENSORS,
        AnimaConfig, AnimaModel, AnimaTextConditionerConfig, anima_quantizable_for_lane,
        anima_vae_config,
    };
    use crate::model::compute_cosmos_3d_rope_cos_sin;

    #[test]
    fn canonical_manifests_are_bijective_with_tensorfs_anima_json() {
        let dit_cfg = AnimaConfig::canonical();
        let cond_cfg = AnimaTextConditionerConfig::canonical();
        let vae_cfg = anima_vae_config();
        dit_cfg.validate().unwrap();
        cond_cfg.validate().unwrap();
        vae_cfg.validate().unwrap();

        let dit_expected = dit_cfg.expected_tensors();
        let cond_expected = cond_cfg.expected_tensors();
        let vae_expected = AnimaVae::expected_tensors(vae_cfg).unwrap();
        assert_eq!(dit_expected.len(), ANIMA_DIT_EXPECTED_TENSORS);
        assert_eq!(cond_expected.len(), ANIMA_CONDITIONER_EXPECTED_TENSORS);
        assert_eq!(vae_expected.len(), ANIMA_VAE_EXPECTED_TENSORS);

        // Verify block_groups partitions every tensor exactly once: 7 pinned + 28 * 20 streamed.
        let groups = dit_cfg.block_groups();
        assert_eq!(groups.len(), 29);
        assert_eq!(groups[0].kind, BlockGroupKind::PinnedShared);
        assert_eq!(groups[0].tensor_keys.len(), 7);
        for g in &groups[1..] {
            assert_eq!(g.kind, BlockGroupKind::StreamedBlock);
            assert_eq!(g.tensor_keys.len(), 20);
        }
        let group_keys: BTreeSet<&str> = groups
            .iter()
            .flat_map(|g| g.tensor_keys.iter().map(String::as_str))
            .collect();
        assert_eq!(group_keys.len(), ANIMA_DIT_EXPECTED_TENSORS);

        // Verify Loader dry-run manifests match expected_tensors 100% bijectively.
        let dit_loader = WeightLoader::manifest();
        let dit_model = CosmosTransformer3DModel::load(&dit_cfg, &dit_loader).unwrap();
        assert_eq!(dit_model.manifest.weights.len(), ANIMA_DIT_EXPECTED_TENSORS);

        let cond_loader = WeightLoader::manifest();
        let cond_model = AnimaTextConditioner::load(cond_cfg.clone(), &cond_loader).unwrap();
        assert_eq!(
            cond_model.manifest.weights.len(),
            ANIMA_CONDITIONER_EXPECTED_TENSORS
        );

        // Verify bijective match against `crates/tensorfs/families/anima.json`.
        let family_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tensorfs-tools/families/anima.json");
        if family_path.is_file() {
            let root: Value =
                serde_json::from_str(&std::fs::read_to_string(&family_path).unwrap()).unwrap();
            let comps = root.get("components").unwrap().as_object().unwrap();

            let check_bijection = |comp_name: &str, got: &[strassen::internal::models::ExpectedTensor]| {
                let want: BTreeMap<String, Vec<u64>> = comps
                    .get(comp_name)
                    .unwrap()
                    .get("keys")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|pair| {
                        let arr = pair.as_array().unwrap();
                        let k = arr[0].as_str().unwrap().to_owned();
                        let s = arr[1]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_u64().unwrap())
                            .collect();
                        (k, s)
                    })
                    .collect();
                let actual: BTreeMap<String, Vec<u64>> = got
                    .iter()
                    .map(|e| (e.key.clone(), e.shape.clone()))
                    .collect();
                assert_eq!(
                    actual, want,
                    "bijective tensor manifest mismatch for component {comp_name:?}"
                );
            };

            check_bijection("transformer", &dit_expected);
            check_bijection("text_conditioner", &cond_expected);
            check_bijection("vae", &vae_expected);
        }

        // Verify DitArchitecture trait and quant-lane rules.
        let arch = AnimaModel::canonical();
        assert_eq!(arch.family(), "anima");
        assert_eq!(arch.component_name(), "transformer");
        assert_eq!(arch.class_names(), &["CosmosTransformer3DModel"]);

        assert!(anima_quantizable_for_lane(
            "transformer_blocks.0.attn1.to_q.weight",
            QuantLane::Int8ConvRot
        ));
        assert!(anima_quantizable_for_lane(
            "transformer_blocks.27.ff.net.2.weight",
            QuantLane::Int8ConvRot
        ));
        assert!(!anima_quantizable_for_lane(
            "transformer_blocks.0.norm1.linear_1.weight",
            QuantLane::Int8ConvRot
        ));
        assert!(anima_quantizable_for_lane(
            "transformer_blocks.0.norm1.linear_1.weight",
            QuantLane::Fp8Rowwise
        ));
        assert!(!anima_quantizable_for_lane(
            "patch_embed.proj.weight",
            QuantLane::Fp8Rowwise
        ));
    }

    #[test]
    fn cosmos_3d_ntk_rope_values_and_asymmetric_unpatchify_parity() {
        // 1. Verify exact 3D NTK RoPE values against CosmosRotaryPosEmbed formula.
        let (cos, sin) = compute_cosmos_3d_rope_cos_sin(1, 2, 3, 44, 42, 42, [1.0, 4.0, 4.0]);
        assert_eq!(cos.len(), 6 * 64);
        assert_eq!(sin.len(), 6 * 64);

        // Token (t=0, h=0, w=0): all angles 0 -> cos=1, sin=0.
        for i in 0..64 {
            assert!((cos[i] - 1.0).abs() < 1e-6);
            assert!(sin[i].abs() < 1e-6);
        }

        // Token (t=0, h=1, w=2) is index 1*3 + 2 = 5.
        let base = 5 * 64;
        // t-axis (22 dims): t=0 -> cos=1, sin=0.
        for i in 0..22 {
            assert!((cos[base + i] - 1.0).abs() < 1e-6);
            assert!(sin[base + i].abs() < 1e-6);
        }
        // h-axis (21 dims): h=1, theta_h = 10000 * 4^(42/40).
        let theta_hw = 10_000.0f64 * 4.0f64.powf(42.0 / 40.0);
        let h_freq_1 = (1.0 / theta_hw.powf(2.0 / 42.0)) as f32;
        assert!((cos[base + 22] - 1.0f32.cos()).abs() < 1e-6);
        assert!((cos[base + 23] - h_freq_1.cos()).abs() < 1e-6);
        assert!((sin[base + 23] - h_freq_1.sin()).abs() < 1e-6);
        // w-axis (21 dims): w=2.
        let w_freq_1 = (1.0 / theta_hw.powf(2.0 / 42.0)) as f32;
        assert!((cos[base + 43] - 2.0f32.cos()).abs() < 1e-6);
        assert!((sin[base + 44] - (2.0 * w_freq_1).sin()).abs() < 1e-6);

        // 2. Verify asymmetric unpatchify `(p_h=2, p_w=2, p_t=1, C=3)` exact index mapping.
        let engine = Engine::cpu(SmArch::Sm120);
        let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();
        let (hp, wp, ph, pw, c) = (2usize, 3usize, 2usize, 2usize, 3usize);
        let s = hp * wp;
        let d = ph * pw * c;
        let mut raw = vec![0.0f32; s * d];
        for ti in 0..s {
            for kh in 0..ph {
                for kw in 0..pw {
                    for ch in 0..c {
                        let feat = ((kh * pw) + kw) * c + ch;
                        raw[ti * d + feat] = (ti * 100 + kh * 20 + kw * 10 + ch) as f32;
                    }
                }
            }
        }
        let tok = ctx.from_host_f32(&raw, [1, s, d]).unwrap();
        let out = crate::model::unpatchify_cosmos_latents(&ctx, &tok, hp, wp, [1, ph, pw], c)
            .unwrap();
        assert_eq!(out.shape(), &[1, c, hp * ph, wp * pw]);
        let got = ctx.to_host_f32(&out).unwrap();
        let h_lat = hp * ph;
        let w_lat = wp * pw;
        for py in 0..hp {
            for px in 0..wp {
                let ti = py * wp + px;
                for kh in 0..ph {
                    for kw in 0..pw {
                        for ch in 0..c {
                            let y = py * ph + kh;
                            let x = px * pw + kw;
                            let expected = (ti * 100 + kh * 20 + kw * 10 + ch) as f32;
                            let actual = got[(ch * h_lat + y) * w_lat + x];
                            assert_eq!(actual, expected, "mismatch at ch={ch} y={y} x={x}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn schedule_shift_3_and_cfg_interval_match_diffusers() {
        let sched = AnimaSchedule::new(30, 3.0);
        assert_eq!(sched.num_steps(), 30);
        assert_eq!(sched.sigmas().len(), 31);
        assert!((sched.sigmas()[0] - 1.0).abs() < 1e-6);
        assert_eq!(*sched.sigmas().last().unwrap(), 0.0);
        // Check exact shift=3 formula at midpoint s = 0.5 -> 3*0.5 / (1 + 2*0.5) = 0.75.
        let s2 = AnimaSchedule::new(2, 3.0);
        assert!((s2.sigmas()[0] - 1.0).abs() < 1e-6);
        assert!((s2.sigmas()[1] - 0.75).abs() < 1e-6);
        assert_eq!(s2.sigmas()[2], 0.0);

        // Img2img slicing at strength=0.9 on 30 steps -> 27 steps (t_start = 3).
        let sliced = sched.slice_for_strength(0.9);
        assert_eq!(sliced.num_steps(), 27);
        assert_eq!(sliced.sigmas()[0], sched.sigmas()[3]);

        // CFG interval [0.15, 0.70) over 30 steps -> steps 4..21 (17 guided steps).
        let guided_steps: Vec<usize> = (0..30)
            .filter(|&i| cfg_active_at_step(i, 30, 4.5, (0.15, 0.70)))
            .collect();
        assert_eq!(guided_steps, (4..21).collect::<Vec<_>>());
        // Guidance == 1.0 disables CFG everywhere.
        assert!(!(0..30).any(|i| cfg_active_at_step(i, 30, 1.0, (0.15, 0.70))));
    }

    #[test]
    fn tiny_cpu_pipeline_runs_t2i_img2img_inpaint_fbcache_and_webp() {
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = AnimaConfig::tiny_test();
        let cond_cfg = AnimaTextConditionerConfig::tiny_test();

        let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 101);
        let transformer = CosmosTransformer3DModel::load(&dit_cfg, &dit_loader).unwrap();
        let cond_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 102);
        let conditioner = AnimaTextConditioner::load(cond_cfg.clone(), &cond_loader).unwrap();

        let vae_cfg = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 3,
            out_channels: 3,
            z_dim: dit_cfg.in_channels,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, false],
            is_residual: false,
            conv_weights_2d: false,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.0; dit_cfg.in_channels],
            latents_std: vec![1.0; dit_cfg.in_channels],
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 103);
        let vae = AnimaVae::load(vae_cfg, &vae_loader).unwrap();

        let mut pipe =
            AnimaPipeline::new(transformer, conditioner, Some(vae)).with_graphs_enabled(false);
        let stride = pipe.pixel_stride();
        let side = stride * 2; // 16x16 with vae_scale=4, patch=2

        // Prepare dummy Qwen3 BF16 hidden states ([4, 32]) & T5 token IDs.
        let pos_qwen = vec![0u8; 4 * cond_cfg.source_dim * 2];
        let neg_qwen = vec![0u8; 2 * cond_cfg.source_dim * 2];
        let pos_t5 = [3u32, 9, 17, 1];
        let neg_t5 = [3u32, 1];

        // 1. T2I with CFG interval + WebP encode.
        let mut steps_seen = 0usize;
        let t2i = pipe
            .generate(
                Arc::clone(&engine),
                &AnimaGenerateParams {
                    width: side,
                    height: side,
                    steps: 3,
                    guidance_scale: 4.5,
                    cfg_interval: (0.0, 1.0),
                    first_block_cache: 0.0,
                    seed: 7,
                    ..AnimaGenerateParams::default()
                },
                &pos_qwen,
                4,
                &pos_t5,
                Some((&neg_qwen, 2, &neg_t5)),
                None,
                |_, _| steps_seen += 1,
            )
            .unwrap();
        assert_eq!(steps_seen, 3);
        assert!(!t2i.cancelled);
        let img = t2i.image.as_ref().unwrap();
        assert_eq!((img.width, img.height), (side as usize, side as usize));
        assert!(t2i.latents_f32.iter().all(|v| v.is_finite()));
        let webp = encode_webp_rgba(&img.data, side, side).unwrap();
        assert_eq!(&webp[..4], b"RIFF");
        assert_eq!(&webp[8..12], b"WEBP");

        // 2. Img2Img (strength = 0.7) + FBCache enabled.
        let start = AnimaStartImage {
            rgb: vec![128u8; (side * side * 3) as usize],
            width: side,
            height: side,
            strength: 0.7,
        };
        let i2i = pipe
            .generate(
                Arc::clone(&engine),
                &AnimaGenerateParams {
                    width: side,
                    height: side,
                    steps: 4,
                    guidance_scale: 1.0,
                    first_block_cache: 0.5,
                    seed: 11,
                    start_image: Some(start.clone()),
                    ..AnimaGenerateParams::default()
                },
                &pos_qwen,
                4,
                &pos_t5,
                None,
                None,
                |_, _| {},
            )
            .unwrap();
        assert_eq!(i2i.steps_run, 3); // int(4 - 2.8) = 1 -> 3 steps
        assert!(i2i.image.is_some());

        // 3. Feathered inpaint: outside mask pixels stay pinned to start image.
        let mut mask = vec![0.0f32; (side * side) as usize];
        // Small 2x2 redraw square in top-left, 0 grow/fade so bottom-right is strictly kept.
        mask[0] = 1.0;
        mask[1] = 1.0;
        let inp = pipe
            .generate(
                Arc::clone(&engine),
                &AnimaGenerateParams {
                    width: side,
                    height: side,
                    steps: 2,
                    guidance_scale: 1.0,
                    seed: 19,
                    inpaint: Some(AnimaInpaintInput {
                        start: AnimaStartImage {
                            rgb: vec![42u8; (side * side * 3) as usize],
                            width: side,
                            height: side,
                            strength: 1.0,
                        },
                        mask_01: mask,
                        grow_px: 0,
                        fade_px: 0,
                        freed_sigma: 0.5,
                    }),
                    ..AnimaGenerateParams::default()
                },
                &pos_qwen,
                4,
                &pos_t5,
                None,
                None,
                |_, _| {},
            )
            .unwrap();
        let inp_img = inp.image.unwrap();
        let last_px = ((side * side - 1) * 4) as usize;
        assert_eq!(&inp_img.data[last_px..last_px + 4], &[42, 42, 42, 255]);

        // 4. Caller LoRAs shift both transformer AND text_conditioner outputs cleanly.
        use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};
        let d_dit = dit_cfg.hidden_size();
        let d_cond = cond_cfg.model_dim;
        let lora_dit = LoraLayerDelta::new(
            "transformer_blocks.0.attn1.to_q",
            d_dit,
            d_dit,
            2,
            2.0,
            vec![0.25f32; 2 * d_dit],
            vec![0.25f32; d_dit * 2],
            None,
            LoraFormat::DiffusersLora,
        )
        .unwrap();
        let lora_cond = LoraLayerDelta::new(
            "blocks.0.self_attn.q_proj",
            d_cond,
            d_cond,
            2,
            2.0,
            vec![0.25f32; 2 * d_cond],
            vec![0.25f32; d_cond * 2],
            None,
            LoraFormat::DiffusersLora,
        )
        .unwrap();
        let lora_set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "anima-caller-lora",
            LoraFormat::DiffusersLora,
            1.0,
            vec![lora_dit, lora_cond],
        )));
        let base_out = pipe
            .generate(
                Arc::clone(&engine),
                &AnimaGenerateParams {
                    width: side,
                    height: side,
                    steps: 1,
                    guidance_scale: 1.0,
                    seed: 23,
                    ..AnimaGenerateParams::default()
                },
                &pos_qwen,
                4,
                &pos_t5,
                None,
                None,
                |_, _| {},
            )
            .unwrap();
        pipe = pipe.with_loras(lora_set);
        let lora_out = pipe
            .generate(
                Arc::clone(&engine),
                &AnimaGenerateParams {
                    width: side,
                    height: side,
                    steps: 1,
                    guidance_scale: 1.0,
                    seed: 23,
                    ..AnimaGenerateParams::default()
                },
                &pos_qwen,
                4,
                &pos_t5,
                None,
                None,
                |_, _| {},
            )
            .unwrap();
        let max_diff = base_out
            .latents_f32
            .iter()
            .zip(lora_out.latents_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "caller LoRA on transformer + conditioner must shift latents (max_diff={max_diff})"
        );
    }

    #[test]
    fn cosmos_transformer_and_conditioner_strict_prefixed_key_loading() {
        use std::collections::{BTreeMap, BTreeSet};

        use strassen::tensor::{DType, DimVec};

        // 1. Canonical 28-layer CosmosTransformer3DModel manifest MUST match every expected
        //    `transformer_blocks.{0..27}.*` key in `AnimaConfig::canonical().expected_tensors()`.
        let canon_cfg = AnimaConfig::canonical();
        let dit_manifest_loader = WeightLoader::manifest();
        let dit_manifest = CosmosTransformer3DModel::load(&canon_cfg, &dit_manifest_loader)
            .expect("canonical CosmosTransformer3DModel manifest")
            .manifest;
        let actual_dit_keys: BTreeSet<String> = dit_manifest
            .weights
            .iter()
            .map(|w| w.key.clone())
            .collect();
        let expected_dit_keys: BTreeSet<String> = canon_cfg
            .expected_tensors()
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(actual_dit_keys.len(), 567);
        assert_eq!(
            actual_dit_keys, expected_dit_keys,
            "CosmosTransformer3DModel loaded keys must match canonical anima.json 1-to-1"
        );
        assert!(
            !actual_dit_keys.contains("norm1.linear_1.weight"),
            "unprefixed block key must never appear"
        );
        assert!(actual_dit_keys.contains("transformer_blocks.0.norm1.linear_1.weight"));
        assert!(actual_dit_keys.contains("transformer_blocks.27.norm3.linear_2.weight"));

        // 2. Canonical 6-layer AnimaTextConditioner manifest MUST emit all 118 `blocks.{0..5}.*` keys.
        let canon_cond_cfg = AnimaTextConditionerConfig::canonical();
        let cond_manifest_loader = WeightLoader::manifest();
        let cond_manifest = AnimaTextConditioner::load(canon_cond_cfg, &cond_manifest_loader)
            .expect("canonical AnimaTextConditioner manifest")
            .manifest;
        let actual_cond_keys: BTreeSet<String> = cond_manifest
            .weights
            .iter()
            .map(|w| w.key.clone())
            .collect();
        assert_eq!(actual_cond_keys.len(), 118);
        assert!(actual_cond_keys.contains("embed.weight"));
        assert!(actual_cond_keys.contains("blocks.0.self_attn.q_proj.weight"));
        assert!(actual_cond_keys.contains("blocks.5.mlp.2.bias"));
        assert!(actual_cond_keys.contains("out_proj.weight"));
        assert!(actual_cond_keys.contains("norm.weight"));

        // 3. Strict host-bytes-map load (NO synthetic fallback!) for BOTH `CosmosTransformer3DModel`
        //    (`transformer_blocks.{i}.*`) and `AnimaTextConditioner` (`blocks.{i}.*`) + forward pass.
        let engine = Engine::cpu(SmArch::Sm120);
        let tiny_dit_cfg = AnimaConfig {
            in_channels: 16,
            out_channels: 16,
            num_attention_heads: 2,
            attention_head_dim: 12,
            num_layers: 2,
            mlp_ratio: 2.0,
            text_embed_dim: 16,
            adaln_lora_dim: 8,
            patch_size: [1, 2, 2],
            concat_padding_mask: true,
            ..AnimaConfig::canonical()
        };
        let mut dit_map = BTreeMap::new();
        for exp in tiny_dit_cfg.expected_tensors() {
            let shape_usize: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            let dims = DimVec::from_slice(&shape_usize).unwrap();
            let byte_len = dims.byte_len(DType::Bf16).unwrap();
            dit_map.insert(exp.key, (vec![0u8; byte_len], dims, DType::Bf16));
        }
        let strict_dit_loader =
            WeightLoader::from_host_bytes_on_engine(Arc::clone(&engine), dit_map)
                .expect("strict dit host map");
        let mut dit = CosmosTransformer3DModel::load(&tiny_dit_cfg, &strict_dit_loader)
            .expect("strict CosmosTransformer3DModel load from transformer_blocks.{i}.* map");

        let tiny_cond_cfg = AnimaTextConditionerConfig {
            source_dim: 16,
            target_dim: 16,
            model_dim: 16,
            num_layers: 2,
            num_attention_heads: 2,
            mlp_ratio: 2.0,
            target_vocab_size: 32,
            min_sequence_length: 8,
            ..AnimaTextConditionerConfig::canonical()
        };
        let tiny_cond_manifest =
            AnimaTextConditioner::load(tiny_cond_cfg.clone(), &WeightLoader::manifest())
                .unwrap()
                .manifest;
        let mut cond_map = BTreeMap::new();
        for w in &tiny_cond_manifest.weights {
            let byte_len = w.shape.byte_len(DType::Bf16).unwrap();
            cond_map.insert(w.key.clone(), (vec![0u8; byte_len], w.shape, DType::Bf16));
        }
        let strict_cond_loader =
            WeightLoader::from_host_bytes_on_engine(Arc::clone(&engine), cond_map)
                .expect("strict cond host map");
        let cond = AnimaTextConditioner::load(tiny_cond_cfg, &strict_cond_loader)
            .expect("strict AnimaTextConditioner load from blocks.{i}.* map");

        let mut ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();
        let src_hs = ctx.from_host_bf16(&[0u8; 4 * 16 * 2], [1, 4, 16]).unwrap();
        let cond_out = cond.forward(&ctx, &src_hs, &[1, 2, 3]).unwrap();
        assert_eq!(cond_out.shape(), &[1, 8, 16]);
        let lat = ctx.from_host_bf16(&[0u8; 16 * 4 * 4 * 2], [1, 16, 4, 4]).unwrap();
        let rope = crate::build_cosmos_3d_rope(&ctx, &tiny_dit_cfg, 1, 4, 4).unwrap();
        let vel = dit
            .forward(&mut ctx, &lat, 0.5, &cond_out, &rope, None, None, false)
            .unwrap();
        assert_eq!(vel.shape(), &[1, 16, 4, 4]);
    }

    #[test]
    fn anima_generate_denormalizes_latents_before_vae_decode() {
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = AnimaConfig::tiny_test();
        let cond_cfg = AnimaTextConditionerConfig::tiny_test();

        let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 301);
        let transformer = CosmosTransformer3DModel::load(&dit_cfg, &dit_loader).unwrap();
        let cond_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 302);
        let conditioner = AnimaTextConditioner::load(cond_cfg.clone(), &cond_loader).unwrap();

        let lat_c = dit_cfg.in_channels;
        let mean_pattern = [-0.75f32, 0.5, -1.25, 0.9, 0.35, -0.6, 1.1, -0.4];
        let std_pattern = [2.8f32, 1.4, 3.1, 0.6, 2.2, 1.9, 0.85, 2.5];
        let latents_mean: Vec<f32> = (0..lat_c)
            .map(|c| mean_pattern[c % mean_pattern.len()])
            .collect();
        let latents_std: Vec<f32> = (0..lat_c)
            .map(|c| std_pattern[c % std_pattern.len()])
            .collect();

        let vae_cfg = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 3,
            out_channels: 3,
            z_dim: lat_c,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, false],
            is_residual: false,
            conv_weights_2d: false,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: latents_mean.clone(),
            latents_std: latents_std.clone(),
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 303);
        let vae = AnimaVae::load(vae_cfg, &vae_loader).unwrap();

        let mut pipe =
            AnimaPipeline::new(transformer, conditioner, Some(vae)).with_graphs_enabled(false);
        let stride = pipe.pixel_stride();
        let side = stride * 2;
        let vae_scale = pipe.vae.as_ref().unwrap().config.spatial_scale_factor();
        let lat_h = (side / vae_scale) as usize;
        let lat_w = (side / vae_scale) as usize;

        let pos_qwen = vec![0u8; 4 * cond_cfg.source_dim * 2];
        let pos_t5 = [3u32, 9, 17, 1];

        let out = pipe
            .generate(
                Arc::clone(&engine),
                &AnimaGenerateParams {
                    width: side,
                    height: side,
                    steps: 1,
                    guidance_scale: 1.0,
                    seed: 77,
                    ..AnimaGenerateParams::default()
                },
                &pos_qwen,
                4,
                &pos_t5,
                None,
                None,
                |_, _| {},
            )
            .unwrap();
        let got_img = out.image.expect("VAE loaded");

        let decode_to_rgba8 = |lat_slice: &[f32]| -> Vec<u8> {
            let vae_ref = pipe.vae.as_ref().unwrap();
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
            let z_f32 = ctx
                .from_host_f32(lat_slice, [1, lat_c, lat_h, lat_w])
                .unwrap();
            let z_vae = nn::to_dtype(&ctx, &z_f32, vae_ref.weight_dtype())
                .unwrap()
                .with_layout(Layout::Nchw);
            let decoded_nchw = vae_ref
                .decode_nchw_row_strips(&ctx, &z_vae, &RowStripConfig::default())
                .unwrap();
            let decoded_f32 = ctx.to_host_f32(&decoded_nchw).unwrap();
            f32_chw_to_rgba_u8(&decoded_f32, vae_ref.config.out_channels, side, side)
                .unwrap()
                .0
        };

        // 1. `generate` output MUST match explicit denormalized decode byte-for-byte
        //    (while `out.latents_f32` remains standardized).
        let denorm = denormalize_latents_nchw_f32(
            &out.latents_f32,
            lat_c,
            lat_h,
            lat_w,
            &latents_mean,
            &latents_std,
        )
        .unwrap();
        let expected_denorm_rgba = decode_to_rgba8(&denorm);
        assert_eq!(
            got_img.data, expected_denorm_rgba,
            "AnimaPipeline::generate must denormalize latents before VAE decode"
        );

        // 2. Undenormalized decode MUST diverge cleanly from denormalized decode.
        let raw_undenorm_rgba = decode_to_rgba8(&out.latents_f32);
        let max_px_diff = got_img
            .data
            .iter()
            .zip(raw_undenorm_rgba.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_px_diff > 5,
            "denormalized decode must diverge cleanly from undenormalized decode (max_px_diff={max_px_diff})"
        );

        // 3. Length mismatch on latents_mean / latents_std returns an explicit Config error.
        let bad_err = denormalize_latents_nchw_f32(
            &out.latents_f32,
            lat_c,
            lat_h,
            lat_w,
            &latents_mean[..lat_c - 1],
            &latents_std,
        )
        .expect_err("mismatched latents_mean length must fail");
        assert!(matches!(bad_err, Error::Config(_)), "got {bad_err:?}");
    }

    #[test]
    fn anima_cfg_shared_staging_and_dual_namespace_keep_cond_uncond_distinct_past_step_6() {
        // 1. Graph allocation invariants: shared staging uses 1 StepGraph (ns=0); mismatched
        //    shape uses 2 isolated StepGraphs in distinct namespaces (0 vs 1).
        let (g_shared_c, g_shared_u) = anima_step_graphs(true, true);
        assert_eq!(g_shared_c.as_ref().map(StepGraph::slot_namespace), Some(0));
        assert!(g_shared_u.is_none());

        let (g_split_c, g_split_u) = anima_step_graphs(true, false);
        assert_eq!(g_split_c.as_ref().map(StepGraph::slot_namespace), Some(0));
        assert_eq!(g_split_u.as_ref().map(StepGraph::slot_namespace), Some(1));
        let (g_off_c, g_off_u) = anima_step_graphs(false, true);
        assert!(g_off_c.is_none() && g_off_u.is_none());

        // 2. End-to-end 8-step CFG (steps i = 1..7 guided, covering i >= 6) with distinct
        //    pos_embeds vs neg_embeds: `graphs_enabled = true` MUST match `graphs_enabled = false`
        //    AND produce distinct outputs from unguided/identical-negative runs!
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = AnimaConfig::tiny_test();
        let cond_cfg = AnimaTextConditionerConfig::tiny_test();

        let make_pipe = |graphs_enabled: bool| -> AnimaPipeline {
            let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 401);
            let transformer = CosmosTransformer3DModel::load(&dit_cfg, &dit_loader).unwrap();
            let cond_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 402);
            let conditioner = AnimaTextConditioner::load(cond_cfg.clone(), &cond_loader).unwrap();
            AnimaPipeline::new(transformer, conditioner, None).with_graphs_enabled(graphs_enabled)
        };

        let mut pipe_graphs = make_pipe(true);
        let mut pipe_eager = make_pipe(false);
        let side = pipe_graphs.pixel_stride() * 2;

        let pos_qwen_f32: Vec<f32> = (0..4 * cond_cfg.source_dim)
            .map(|i| 0.25 * ((i as f32) * 0.17).sin() + 0.3)
            .collect();
        let neg_qwen_f32: Vec<f32> = (0..4 * cond_cfg.source_dim)
            .map(|i| -0.35 * ((i as f32) * 0.23).cos() - 0.4)
            .collect();
        let encode_bf16 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&strassen::scheduler::f32_to_bf16_bits(v).to_le_bytes());
            }
            out
        };
        let pos_qwen = encode_bf16(&pos_qwen_f32);
        let neg_qwen = encode_bf16(&neg_qwen_f32);
        let pos_t5 = [3u32, 9, 17, 1];
        let neg_t5 = [22u32, 11, 5, 2];

        let params = AnimaGenerateParams {
            width: side,
            height: side,
            steps: 8,
            guidance_scale: 4.0,
            cfg_interval: (0.1, 0.9),
            seed: 515,
            ..AnimaGenerateParams::default()
        };

        // 2a. Same-shape `pos_embeds` & `neg_embeds` (shared persistent staging buffer path).
        let out_graphs = pipe_graphs
            .generate(
                Arc::clone(&engine),
                &params,
                &pos_qwen,
                4,
                &pos_t5,
                Some((&neg_qwen, 4, &neg_t5)),
                None,
                |_, _| {},
            )
            .unwrap();
        let out_eager = pipe_eager
            .generate(
                Arc::clone(&engine),
                &params,
                &pos_qwen,
                4,
                &pos_t5,
                Some((&neg_qwen, 4, &neg_t5)),
                None,
                |_, _| {},
            )
            .unwrap();
        assert_eq!(out_graphs.steps_run, 8);
        assert_eq!(
            out_graphs.latents_f32, out_eager.latents_f32,
            "graphs_enabled=true must match graphs_enabled=false bit-for-bit"
        );

        // Compare against `neg == pos` (what a cond/uncond slot collision collapses to):
        // outputs MUST diverge cleanly!
        let out_same_neg = pipe_eager
            .generate(
                Arc::clone(&engine),
                &params,
                &pos_qwen,
                4,
                &pos_t5,
                Some((&pos_qwen, 4, &pos_t5)),
                None,
                |_, _| {},
            )
            .unwrap();
        let cfg_diff = out_graphs
            .latents_f32
            .iter()
            .zip(out_same_neg.latents_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cfg_diff > 1e-4,
            "distinct pos_embeds vs neg_embeds must produce distinct CFG trajectory (max_diff={cfg_diff})"
        );

        // 2b. Direct step i >= 6 check through the shared persistent staging buffer confirms
        //     distinct `cond` vs `uncond` transformer predictions.
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
        ctx.begin_step();
        let pos_e = pipe_graphs
            .condition_prompt(&ctx, &pos_qwen, 4, &pos_t5)
            .unwrap();
        let neg_e = pipe_graphs
            .condition_prompt(&ctx, &neg_qwen, 4, &neg_t5)
            .unwrap();
        assert_eq!(pos_e.shape(), neg_e.shape());
        let mut staged = ctx
            .alloc_persistent(pos_e.dim_vec(), pos_e.dtype())
            .unwrap();
        let lat_h = (side / 8) as usize;
        let lat_w = (side / 8) as usize;
        let rope_s = build_cosmos_3d_rope(&ctx, &dit_cfg, 1, lat_h, lat_w).unwrap();
        let mut cos_p = ctx
            .alloc_persistent(rope_s.cos().dim_vec(), DType::F32)
            .unwrap();
        let mut sin_p = ctx
            .alloc_persistent(rope_s.sin().dim_vec(), DType::F32)
            .unwrap();
        nn::copy_into(&ctx, rope_s.cos(), &mut cos_p).unwrap();
        nn::copy_into(&ctx, rope_s.sin(), &mut sin_p).unwrap();
        let rope = strassen::nn::RopeTable::from_cos_sin(
            cos_p,
            sin_p,
            dit_cfg.attention_head_dim,
            strassen::nn::RopeLayout::SplitHalf,
        )
        .unwrap();
        let schedule = AnimaSchedule::new(8, params.shift);
        let t_step6 = schedule.sigmas()[6] as f32;
        let lat_in = DeterministicNormalRng::new(777)
            .next_gaussian_vec(dit_cfg.in_channels * lat_h * lat_w);
        ctx.begin_step();
        let lat_t = ctx
            .from_host_f32_as_bf16(&lat_in, [1, dit_cfg.in_channels, lat_h, lat_w])
            .unwrap();
        nn::copy_into(&ctx, &pos_e, &mut staged).unwrap();
        let cond_v = pipe_graphs
            .transformer
            .forward(&mut ctx, &lat_t, t_step6, &staged, &rope, None, None, false)
            .unwrap();
        let cond_v_f32 = ctx.to_host_f32(&cond_v).unwrap();
        ctx.begin_step();
        let lat_tu = ctx
            .from_host_f32_as_bf16(&lat_in, [1, dit_cfg.in_channels, lat_h, lat_w])
            .unwrap();
        nn::copy_into(&ctx, &neg_e, &mut staged).unwrap();
        let uncond_v = pipe_graphs
            .transformer
            .forward(&mut ctx, &lat_tu, t_step6, &staged, &rope, None, None, false)
            .unwrap();
        let uncond_v_f32 = ctx.to_host_f32(&uncond_v).unwrap();
        let step6_diff = cond_v_f32
            .iter()
            .zip(uncond_v_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            step6_diff > 1e-4,
            "step i=6 cond vs uncond via shared staging buffer must stay distinct (max_diff={step6_diff})"
        );

        // 2c. Mismatched-shape `neg_embeds` (`len = 12 > min_sequence_length = 8`) exercises the
        //     dual-namespace fallback cleanly and matches `graphs_enabled = false`.
        let neg_t5_long = [22u32, 11, 5, 2, 7, 13, 19, 23, 29, 3, 6, 9];
        let out_mismatch_g = pipe_graphs
            .generate(
                Arc::clone(&engine),
                &params,
                &pos_qwen,
                4,
                &pos_t5,
                Some((&neg_qwen, 4, &neg_t5_long)),
                None,
                |_, _| {},
            )
            .unwrap();
        let out_mismatch_e = pipe_eager
            .generate(
                Arc::clone(&engine),
                &params,
                &pos_qwen,
                4,
                &pos_t5,
                Some((&neg_qwen, 4, &neg_t5_long)),
                None,
                |_, _| {},
            )
            .unwrap();
        assert_eq!(out_mismatch_g.latents_f32, out_mismatch_e.latents_f32);
    }

    #[test]
    fn anima_pipeline_batched_cfg_matches_unbatched_cfg_exact() {
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = AnimaConfig::tiny_test();
        let cond_cfg = AnimaTextConditionerConfig::tiny_test();

        let make_pipe = |batched_cfg: bool| -> AnimaPipeline {
            let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 511);
            let transformer = CosmosTransformer3DModel::load(&dit_cfg, &dit_loader).unwrap();
            let cond_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 512);
            let conditioner = AnimaTextConditioner::load(cond_cfg.clone(), &cond_loader).unwrap();
            AnimaPipeline::new(transformer, conditioner, None)
                .with_graphs_enabled(false)
                .with_batched_cfg(batched_cfg)
        };

        let mut pipe_batched = make_pipe(true);
        let mut pipe_seq = make_pipe(false);
        assert!(pipe_batched.batched_cfg);
        assert!(!pipe_seq.batched_cfg);

        let side = pipe_batched.pixel_stride() * 2;
        let encode_bf16 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&strassen::scheduler::f32_to_bf16_bits(v).to_le_bytes());
            }
            out
        };
        let pos_qwen = encode_bf16(
            &(0..4 * cond_cfg.source_dim)
                .map(|i| 0.3 * ((i as f32) * 0.13).sin() + 0.2)
                .collect::<Vec<_>>(),
        );
        let neg_qwen = encode_bf16(
            &(0..4 * cond_cfg.source_dim)
                .map(|i| -0.4 * ((i as f32) * 0.19).cos() - 0.25)
                .collect::<Vec<_>>(),
        );
        let pos_t5 = [4u32, 8, 12, 1];
        let neg_t5 = [19u32, 7, 2, 3];

        // 10-step run with canonical CFG interval [0.15, 0.70):
        // step 0 unguided (B=1), steps 1..7 guided (B=2), steps 7..10 unguided (B=1).
        let params = AnimaGenerateParams {
            width: side,
            height: side,
            steps: 10,
            guidance_scale: 4.0,
            cfg_interval: (0.15, 0.70),
            first_block_cache: 0.0,
            seed: 99,
            shift: 3.0,
            start_image: None,
            inpaint: None,
        };

        let out_batched = pipe_batched
            .generate(
                Arc::clone(&engine),
                &params,
                &pos_qwen,
                4,
                &pos_t5,
                Some((&neg_qwen, 4, &neg_t5)),
                None,
                |_, _| {},
            )
            .unwrap();
        let out_seq = pipe_seq
            .generate(
                Arc::clone(&engine),
                &params,
                &pos_qwen,
                4,
                &pos_t5,
                Some((&neg_qwen, 4, &neg_t5)),
                None,
                |_, _| {},
            )
            .unwrap();

        assert_eq!(out_batched.latents_f32.len(), out_seq.latents_f32.len());
        let max_abs_diff = out_batched
            .latents_f32
            .iter()
            .zip(out_seq.latents_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff < 1e-4,
            "batched B=2 CFG drifted from sequential 2x B=1 CFG: max_abs_diff={max_abs_diff}"
        );

        // Also verify CFG actually changed the output compared to unguided (`neg_inputs = None`).
        let out_unguided = pipe_batched
            .generate(
                Arc::clone(&engine),
                &params,
                &pos_qwen,
                4,
                &pos_t5,
                None,
                None,
                |_, _| {},
            )
            .unwrap();
        let cfg_effect = out_batched
            .latents_f32
            .iter()
            .zip(out_unguided.latents_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cfg_effect > 1e-4,
            "batched CFG must visibly differ from unguided pass (max_diff={cfg_effect})"
        );
    }

    #[test]
    fn anima_vram_oom_matcher_detects_direct_and_wrapped_oom() {
        assert!(is_vram_oom_error(&Error::OutOfMemory("alloc failed".into())));
        assert!(is_vram_oom_error(&Error::Kernel(
            "cuMemAlloc_v2 returned CUDA_ERROR_OUT_OF_MEMORY".into()
        )));
        assert!(is_vram_oom_error(&Error::Kernel(
            "cuDNN conv2d failed: Out of Memory".into()
        )));
        assert!(!is_vram_oom_error(&Error::Kernel(
            "shape mismatch in conv2d".into()
        )));
    }
}
