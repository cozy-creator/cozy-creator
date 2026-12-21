//! End-to-end `AnimaPipeline`: fixed `shift = 3.0` flow-match Euler scheduler, strict-FP32
//! latents, CFG interval `[0.15, 0.70)`, optional FBCache, img2img (`strength = 0.9`),
//! rectified-flow feathered inpainting (`_GROW=16, _FADE=8, _FREED=0.5`), caller LoRAs,
//! `QwenImageRgb` VAE encode/row-strip decode, and lossless WebP / PNG encoding, authored cleanly
//! on `strassen::author` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use strassen::adapter::LoraSet;
use strassen::author::encode_f32_slice;
use strassen::ctx::StepCtx;
use strassen::diffusion::img2img_init;
use strassen::engine::Engine;
use strassen::exec::HardwareBudget;
use strassen::nn;
use strassen::noise::Noise;
use strassen::tensor::Layout;
use strassen::yield_gate::StepYieldGate;
use strassen::{Error, Result};
use strassen_components::vae::qwen_image::{QwenImage21Vae, RowStripConfig};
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
use crate::model::{
    CosmosTransformer3DModel, FirstBlockCacheState, encode_cosmos_3d_rope_f32, map_author_err,
};

/// Re-exported lone-frame RGB `AutoencoderKLQwenImage` (`QwenImageVaeVariant::QwenImageRgb`).
pub type AnimaVae = QwenImage21Vae;

/// Fixed-shift `FlowMatchEulerDiscreteScheduler` schedule matching Anima's `scheduler.json`
/// (`shift = 3.0`, `use_dynamic_shifting = false`).
#[derive(Debug, Clone, PartialEq)]
pub struct AnimaSchedule {
    sigmas: Vec<f64>,
    pub shift: f64,
}

impl AnimaSchedule {
    /// Build full T2I schedule from `linspace(1.0, 1.0 / steps, steps)` shifted by
    /// `sigma = shift * s / (1 + (shift - 1) * s)` (matching Diffusers `AnimaSetTimestepsStep`).
    pub fn new(steps: usize, shift: f64) -> Self {
        let sigmas = strassen::diffusion::FlowMatch {
            grid: strassen::diffusion::FlowMatchGrid::DiffusersLinspace,
            shift: strassen::diffusion::FlowMatchShiftKind::Rational(shift),
            terminal: None,
            append_zero: true,
            precision: strassen::diffusion::FlowMatchPrecision::F32,
        }
        .sigmas(steps, 0);
        Self { sigmas, shift }
    }

    /// Slice the schedule for img2img / inpainting according to Diffusers' `get_timesteps(steps, strength)`.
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
    pub mask_01: Vec<f32>,
    pub grow_px: usize,
    pub fade_px: usize,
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
    pub image: Option<RgbaImage>,
    pub latents_f32: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub steps_run: usize,
    pub fb_cache_hits: usize,
    pub cancelled: bool,
}

/// Optional parity-oracle tap snapshots captured during [`AnimaPipeline::generate_with_taps`].
#[derive(Debug, Clone, Default)]
pub struct AnimaParityTaps {
    pub v_step0: Option<(Vec<usize>, Vec<f32>)>,
    pub latent_final: Option<(Vec<usize>, Vec<f32>)>,
}

/// End-to-end executable Anima Base 1.0 pipeline on `strassen::author` + `CudaExecBackend`.
pub struct AnimaPipeline {
    pub transformer: CosmosTransformer3DModel,
    pub conditioner: AnimaTextConditioner,
    pub vae: Option<AnimaVae>,
    pub loras: Arc<LoraSet>,
    /// Batch `[cond, uncond]` into a single `B = 2` DiT pass on CFG steps whenever positive and
    /// negative conditioning tensors match in shape and FBCache is disabled (default `true`).
    pub batched_cfg: bool,
    pub yield_gate: Option<Arc<StepYieldGate>>,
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
            batched_cfg: true,
            yield_gate: None,
        }
    }

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.set_loras(loras);
        self
    }

    /// Hot-swap the active runtime [`LoraSet`] in-place across BOTH transformer AND conditioner.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        self.transformer.set_loras(Arc::clone(&loras));
        self.conditioner.set_loras(Arc::clone(&loras));
        self.loras = loras;
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.transformer.set_hw_budget(hw_budget);
        self.conditioner.set_hw_budget(hw_budget);
    }

    pub fn drain_ephemeral(&mut self) {
        self.transformer.drain_ephemeral();
        self.conditioner.drain_ephemeral();
    }

    pub fn with_batched_cfg(mut self, enabled: bool) -> Self {
        self.batched_cfg = enabled;
        self
    }

    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Spatial pixel stride required by VAE + Cosmos patchify (`vae_scale_factor * patch_size`).
    pub fn pixel_stride(&self) -> u32 {
        let vae_scale = self
            .vae
            .as_ref()
            .map_or(8u32, |v| v.config.spatial_scale_factor());
        let p = self.transformer.config.patch_size[1].max(self.transformer.config.patch_size[2])
            as u32;
        (vae_scale * p).max(ANIMA_PATCH_PX / 8 * p)
    }

    /// Run `AnimaTextConditioner` on raw Qwen3-0.6B `FinalNorm` BF16 bytes `[s_src, source_dim]`
    /// and T5 Unigram token IDs, returning `(bytes, out_seq)` (`[1, out_seq, target_dim]`).
    pub fn condition_prompt(
        &mut self,
        qwen_hidden_bf16: &[u8],
        qwen_seq_len: usize,
        t5_input_ids: &[u32],
    ) -> Result<(Vec<u8>, usize)> {
        self.conditioner
            .forward_bytes(qwen_hidden_bf16, qwen_seq_len, t5_input_ids)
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

    /// Execute T2I, img2img, or rectified-flow feathered inpainting with optional [`AnimaParityTaps`].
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
        let act_dtype = self.transformer.activation_dtype;

        let mut interval = params.cfg_interval;
        if interval.0 > interval.1 {
            interval = (interval.1, interval.0);
        }

        // 1. Condition positive (and optional negative) prompt via AnimaTextConditioner.
        let (pos_embeds, pos_seq) =
            self.condition_prompt(pos_qwen_bf16, pos_qwen_seq, pos_t5_ids)?;
        let neg_embeds = match neg_inputs {
            Some((neg_q, neg_seq, neg_t5))
                if params.guidance_scale > 1.0 && interval.0 < interval.1 =>
            {
                Some(self.condition_prompt(neg_q, neg_seq, neg_t5)?)
            }
            _ => None,
        };

        // 2. Precompute 3D Split-Half NTK RoPE tables & constant `[1, hidden_size]` ones.
        let (cos_bytes, sin_bytes) =
            encode_cosmos_3d_rope_f32(&self.transformer.config, 1, lat_h, lat_w)?;
        let ones_bytes =
            encode_f32_slice(&vec![1.0_f32; self.transformer.config.hidden_size()], act_dtype)
                .map_err(map_author_err)?;

        // 3. Build schedule & initialize strict-FP32 latents (T2I, img2img, or feathered inpaint).
        let full_schedule = AnimaSchedule::new(params.steps, params.shift);
        let noise_f32 = Noise::torch_cpu(params.seed).randn_f32(lat_numel);

        struct InpaintLatentHeld {
            image_latents: Vec<f32>,
            noise: Vec<f32>,
            lat_mask: Vec<f32>,
            freed_mask: Vec<f32>,
            freed_sigma: f32,
        }

        let mut inpaint_pixel_mask: Option<(Vec<u8>, Vec<f32>)> = None;
        let mut inpaint_latent_held: Option<InpaintLatentHeld> = None;

        let (schedule, mut latents_f32) = if let Some(ref inp) = params.inpaint {
            let start = &inp.start;
            let image_latents =
                self.encode_start_image_f32(&engine, start, lat_c, lat_h, lat_w)?;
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
            let freed_mask: Vec<f32> = lat_mask_clamped
                .iter()
                .map(|&m| if m > 0.0 { 1.0 } else { 0.0 })
                .collect();

            inpaint_pixel_mask = Some((start.rgb.clone(), feathered));
            inpaint_latent_held = Some(InpaintLatentHeld {
                image_latents,
                noise: noise_f32,
                lat_mask: lat_mask_clamped,
                freed_mask,
                freed_sigma: inp.freed_sigma,
            });
            (sched, init)
        } else if let Some(ref start) = params.start_image {
            let image_latents =
                self.encode_start_image_f32(&engine, start, lat_c, lat_h, lat_w)?;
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

        let use_batched_cfg = self.batched_cfg
            && !use_fb
            && neg_embeds
                .as_ref()
                .is_some_and(|(_, neg_seq)| *neg_seq == pos_seq);
        let batched_embeds = if use_batched_cfg {
            let (neg_bytes, _) = neg_embeds.as_ref().expect("checked above");
            let mut cat = Vec::with_capacity(pos_embeds.len() + neg_bytes.len());
            cat.extend_from_slice(&pos_embeds);
            cat.extend_from_slice(neg_bytes);
            Some(cat)
        } else {
            None
        };

        // 4. Denoising loop (strict-FP32 Euler + CFG interval + feathered inpaint + StepYieldGate).
        let yield_gate = self.yield_gate.clone();
        let _yield_loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());

        for i in 0..total_steps {
            if let Some(ref flag) = cancel_flag
                && flag.load(Ordering::Acquire)
            {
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

            let sigma = sigmas[i];
            let sigma_next = sigmas[i + 1];
            let dt = (sigma_next - sigma) as f32;
            let t_norm = sigma as f32;
            let allow_fb_skip = i > 0 && i + 1 < total_steps;
            let guided = neg_embeds.is_some()
                && cfg_active_at_step(i, total_steps, params.guidance_scale, interval);

            let lat_bytes = encode_f32_slice(&latents_f32, act_dtype).map_err(map_author_err)?;

            let pred_f32 = if guided && let Some(ref b2_embeds) = batched_embeds {
                let mut lat_b2 = Vec::with_capacity(lat_bytes.len() * 2);
                lat_b2.extend_from_slice(&lat_bytes);
                lat_b2.extend_from_slice(&lat_bytes);
                let out_b2 = self.transformer.forward_f32(
                    &lat_b2,
                    2,
                    lat_h,
                    lat_w,
                    t_norm,
                    b2_embeds,
                    pos_seq,
                    &cos_bytes,
                    &sin_bytes,
                    &ones_bytes,
                    None,
                    false,
                )?;
                let (cond_f32, uncond_f32) = out_b2.split_at(lat_numel);
                let g = params.guidance_scale;
                uncond_f32
                    .iter()
                    .zip(cond_f32.iter())
                    .map(|(&u, &c)| u + g * (c - u))
                    .collect()
            } else {
                let cond_f32 = self.transformer.forward_f32(
                    &lat_bytes,
                    1,
                    lat_h,
                    lat_w,
                    t_norm,
                    &pos_embeds,
                    pos_seq,
                    &cos_bytes,
                    &sin_bytes,
                    &ones_bytes,
                    fb_cond.as_mut(),
                    allow_fb_skip,
                )?;
                if guided {
                    let (neg_bytes, neg_seq) = neg_embeds.as_ref().expect("checked is_some");
                    let uncond_f32 = self.transformer.forward_f32(
                        &lat_bytes,
                        1,
                        lat_h,
                        lat_w,
                        t_norm,
                        neg_bytes,
                        *neg_seq,
                        &cos_bytes,
                        &sin_bytes,
                        &ones_bytes,
                        fb_uncond.as_mut(),
                        allow_fb_skip,
                    )?;
                    let g = params.guidance_scale;
                    uncond_f32
                        .iter()
                        .zip(cond_f32.iter())
                        .map(|(&u, &c)| u + g * (c - u))
                        .collect()
                } else {
                    cond_f32
                }
            };

            if i == 0
                && let Some(taps) = parity_taps.as_deref_mut()
            {
                taps.v_step0 = Some((vec![1, lat_c, lat_h, lat_w], pred_f32.clone()));
            }
            for (x, &v) in latents_f32.iter_mut().zip(pred_f32.iter()) {
                *x += dt * v;
            }

            if let Some(ref held) = inpaint_latent_held {
                let sigma_f32 = sigma_next as f32;
                let active_mask = if sigma_f32 > held.freed_sigma {
                    &held.lat_mask
                } else {
                    &held.freed_mask
                };
                let hw = lat_h * lat_w;
                for c in 0..lat_c {
                    let base = c * hw;
                    for p in 0..hw {
                        let m = active_mask[p];
                        let kept = held.image_latents[base + p] * (1.0 - sigma_f32)
                            + held.noise[base + p] * sigma_f32;
                        latents_f32[base + p] = latents_f32[base + p] * m + kept * (1.0 - m);
                    }
                }
            }

            on_step(i + 1, total_steps);

            if let Some(ref gate) = yield_gate
                && i + 1 < total_steps
            {
                gate.maybe_yield_at_step_boundary_with(
                    i,
                    cancel_flag.as_deref(),
                    &mut self.transformer,
                    |transformer| {
                        transformer.drain_ephemeral();
                        Ok(0)
                    },
                    |_| Ok(()),
                )?;
            }
        }
        drop(_yield_loop_guard);

        if let Some(taps) = parity_taps {
            taps.latent_final = Some((vec![1, lat_c, lat_h, lat_w], latents_f32.clone()));
        }

        // 5. Decode denoised latents via QwenImageRgb VAE using exact halo row-strips.
        let image = if let Some(ref vae) = self.vae {
            let vae_dtype = vae.weight_dtype();
            let denorm_f32 = denormalize_latents_nchw_f32(
                &latents_f32,
                lat_c,
                lat_h,
                lat_w,
                &vae.config.latents_mean,
                &vae.config.latents_std,
            )?;
            let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            let z_f32 = dec_ctx.from_host_f32(&denorm_f32, [1, lat_c, lat_h, lat_w])?;
            let z_vae = nn::to_dtype(&dec_ctx, &z_f32, vae_dtype)?.with_layout(Layout::Nchw);
            let decoded_nchw = vae
                .decode_nchw_row_strips(&dec_ctx, &z_vae, &RowStripConfig::default())
                .map_err(|e| Error::Kernel(format!("Anima VAE decode failed: {e}")))?;
            let decoded_f32 = dec_ctx.to_host_f32(&decoded_nchw)?;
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
        engine: &Arc<Engine>,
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
        if start.rgb.len() != w * h * 3 {
            return Err(Error::Config(format!(
                "Anima start image RGB length {} != {} ({w}x{h}x3)",
                start.rgb.len(),
                w * h * 3
            )));
        }
        let in_c = vae.config.in_channels;
        let rgba = rgb8_to_rgba8(&start.rgb);
        let nchw = rgba8_to_nchw_neg1_1(&rgba, in_c, start.width, start.height)
            .map_err(|e| Error::Config(format!("Anima start image conversion failed: {e}")))?;
        let ctx = StepCtx::with_engine(Arc::clone(engine), 64 * 1024 * 1024)?;
        let pixels_f32 = ctx.from_host_f32(&nchw, [1, in_c, h, w])?;
        let pixels_vae =
            nn::to_dtype(&ctx, &pixels_f32, vae.weight_dtype())?.with_layout(Layout::Nchw);
        let z = vae
            .encode_nchw(&ctx, &pixels_vae)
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

/// Default img2img strength (`0.9`).
pub const fn default_strength() -> f64 {
    ANIMA_DEFAULT_STRENGTH
}

/// Denormalize standardized NCHW latents `[1, C, H, W]` in strict FP32 prior to calling
/// [`QwenImage21Vae::decode_nchw_row_strips`].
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

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;
    use std::sync::RwLock;

    use serde_json::Value;
    use strassen::models::{BlockGroupKind, DitArchitecture};
    use strassen::tensor::DType;
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};
    use strassen_components::fixture::DeterministicNormalRng;
    use strassen_components::vae::qwen_image::{
        QWEN2_VAE_RMS_NORM_EPS, QwenImage21VaeConfig, QwenImageVaeVariant,
    };
    use strassen_media::image::encode_webp_rgba;

    use super::*;
    use crate::conditioner::derive_conditioner_manifest_from_author_forward;
    use crate::config::{
        ANIMA_CONDITIONER_EXPECTED_TENSORS, ANIMA_DIT_EXPECTED_TENSORS, ANIMA_VAE_EXPECTED_TENSORS,
        AnimaConfig, AnimaModel, AnimaTextConditionerConfig, anima_quantizable_for_lane,
        anima_vae_config,
    };
    use crate::model::{
        compute_cosmos_3d_rope_cos_sin, derive_cosmos_manifest_from_author_forward,
        unpatchify_cosmos_latents_f32,
    };

    fn make_synthetic_pipeline(
        engine: Arc<Engine>,
        dit_cfg: &AnimaConfig,
        cond_cfg: &AnimaTextConditionerConfig,
        vae: Option<AnimaVae>,
        seed: u64,
    ) -> AnimaPipeline {
        let shared_loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let transformer = CosmosTransformer3DModel::synthetic(
            Arc::clone(&engine),
            dit_cfg.clone(),
            seed,
            DType::Bf16,
            Arc::clone(&shared_loras),
            false,
        )
        .unwrap();
        let conditioner = AnimaTextConditioner::synthetic(
            engine,
            cond_cfg.clone(),
            seed + 1,
            DType::Bf16,
            shared_loras,
        )
        .unwrap();
        AnimaPipeline::new(transformer, conditioner, vae)
    }

    #[test]
    fn canonical_manifests_are_bijective_with_tensorfs_anima_json() {
        let dit_cfg = AnimaConfig::canonical();
        let cond_cfg = AnimaTextConditionerConfig::canonical();
        let vae_cfg = anima_vae_config();
        dit_cfg.validate().unwrap();
        cond_cfg.validate().unwrap();
        vae_cfg.validate().unwrap();

        let (dit_expected, groups) = derive_cosmos_manifest_from_author_forward(&dit_cfg).unwrap();
        let cond_expected = derive_conditioner_manifest_from_author_forward(&cond_cfg).unwrap();
        let vae_expected = AnimaVae::expected_tensors(vae_cfg).unwrap();
        assert_eq!(dit_expected.len(), ANIMA_DIT_EXPECTED_TENSORS);
        assert_eq!(cond_expected.len(), ANIMA_CONDITIONER_EXPECTED_TENSORS);
        assert_eq!(vae_expected.len(), ANIMA_VAE_EXPECTED_TENSORS);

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

        let family_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tensorfs-tools/families/anima.json");
        if family_path.is_file() {
            let root: Value =
                serde_json::from_str(&std::fs::read_to_string(&family_path).unwrap()).unwrap();
            let comps = root.get("components").unwrap().as_object().unwrap();

            let check_bijection = |comp_name: &str, got: &[strassen::models::ExpectedTensor]| {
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
                let actual: BTreeMap<String, Vec<u64>> =
                    got.iter().map(|e| (e.key.clone(), e.shape.clone())).collect();
                assert_eq!(
                    actual, want,
                    "bijective tensor manifest mismatch for component {comp_name:?}"
                );
            };

            check_bijection("transformer", &dit_expected);
            check_bijection("text_conditioner", &cond_expected);
            check_bijection("vae", &vae_expected);
        }

        let arch = AnimaModel::canonical();
        assert_eq!(arch.family(), "anima");
        assert_eq!(arch.component_name(), "transformer");
        assert_eq!(arch.expected_tensors().len(), ANIMA_DIT_EXPECTED_TENSORS);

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
        let (cos, sin) = compute_cosmos_3d_rope_cos_sin(1, 2, 3, 44, 42, 42, [1.0, 4.0, 4.0]);
        assert_eq!(cos.len(), 6 * 64);
        assert_eq!(sin.len(), 6 * 64);

        for i in 0..64 {
            assert!((cos[i] - 1.0).abs() < 1e-6);
            assert!(sin[i].abs() < 1e-6);
        }

        let base = 5 * 64;
        for i in 0..22 {
            assert!((cos[base + i] - 1.0).abs() < 1e-6);
            assert!(sin[base + i].abs() < 1e-6);
        }
        let theta_hw = 10_000.0f64 * 4.0f64.powf(42.0 / 40.0);
        let h_freq_1 = (1.0 / theta_hw.powf(2.0 / 42.0)) as f32;
        assert!((cos[base + 22] - 1.0f32.cos()).abs() < 1e-6);
        assert!((cos[base + 23] - h_freq_1.cos()).abs() < 1e-6);
        assert!((sin[base + 23] - h_freq_1.sin()).abs() < 1e-6);
        let w_freq_1 = (1.0 / theta_hw.powf(2.0 / 42.0)) as f32;
        assert!((cos[base + 43] - 2.0f32.cos()).abs() < 1e-6);
        assert!((sin[base + 44] - (2.0 * w_freq_1).sin()).abs() < 1e-6);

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
        let got = unpatchify_cosmos_latents_f32(&raw, 1, hp, wp, [1, ph, pw], c).unwrap();
        let (h_lat, w_lat) = (hp * ph, wp * pw);
        for py in 0..hp {
            for px in 0..wp {
                let ti = py * wp + px;
                for kh in 0..ph {
                    for kw in 0..pw {
                        for ch in 0..c {
                            let y = py * ph + kh;
                            let x = px * pw + kw;
                            let expected = (ti * 100 + kh * 20 + kw * 10 + ch) as f32;
                            assert_eq!(got[(ch * h_lat + y) * w_lat + x], expected);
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
        let s2 = AnimaSchedule::new(2, 3.0);
        assert!((s2.sigmas()[0] - 1.0).abs() < 1e-6);
        assert!((s2.sigmas()[1] - 0.75).abs() < 1e-6);
        assert_eq!(s2.sigmas()[2], 0.0);

        let sliced = sched.slice_for_strength(0.9);
        assert_eq!(sliced.num_steps(), 27);
        assert_eq!(sliced.sigmas()[0], sched.sigmas()[3]);

        let guided_steps: Vec<usize> = (0..30)
            .filter(|&i| cfg_active_at_step(i, 30, 4.5, (0.15, 0.70)))
            .collect();
        assert_eq!(guided_steps, (4..21).collect::<Vec<_>>());
        assert!(!(0..30).any(|i| cfg_active_at_step(i, 30, 1.0, (0.15, 0.70))));
    }

    #[test]
    fn tiny_cpu_pipeline_runs_t2i_img2img_inpaint_fbcache_and_webp() {
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = AnimaConfig::tiny_test();
        let cond_cfg = AnimaTextConditionerConfig::tiny_test();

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

        let mut pipe = make_synthetic_pipeline(Arc::clone(&engine), &dit_cfg, &cond_cfg, Some(vae), 101);
        let stride = pipe.pixel_stride();
        let side = stride * 2;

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
                    start_image: Some(start),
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
        assert_eq!(i2i.steps_run, 3);
        assert!(i2i.image.is_some());

        // 3. Feathered inpaint: outside mask pixels stay pinned to start image.
        let mut mask = vec![0.0f32; (side * side) as usize];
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

        // 5. Cooperative cancellation stops cleanly at step 0!
        let cancel = Arc::new(AtomicBool::new(true));
        let cancelled = pipe
            .generate(
                Arc::clone(&engine),
                &AnimaGenerateParams {
                    width: side,
                    height: side,
                    steps: 3,
                    guidance_scale: 1.0,
                    seed: 29,
                    ..AnimaGenerateParams::default()
                },
                &pos_qwen,
                4,
                &pos_t5,
                None,
                Some(cancel),
                |_, _| {},
            )
            .unwrap();
        assert!(cancelled.cancelled);
        assert_eq!(cancelled.steps_run, 0);
        assert!(cancelled.image.is_none());
    }

    #[test]
    fn cosmos_transformer_and_conditioner_strict_prefixed_key_loading() {
        let engine = Engine::cpu(SmArch::Sm120);
        let canon_cfg = AnimaConfig::canonical();
        let (dit_expected, _) = derive_cosmos_manifest_from_author_forward(&canon_cfg).unwrap();
        let actual_dit_keys: BTreeSet<String> = dit_expected.into_iter().map(|w| w.key).collect();
        assert_eq!(actual_dit_keys.len(), 567);
        assert!(!actual_dit_keys.contains("norm1.linear_1.weight"));
        assert!(actual_dit_keys.contains("transformer_blocks.0.norm1.linear_1.weight"));
        assert!(actual_dit_keys.contains("transformer_blocks.27.norm3.linear_2.weight"));

        let canon_cond_cfg = AnimaTextConditionerConfig::canonical();
        let cond_expected = derive_conditioner_manifest_from_author_forward(&canon_cond_cfg).unwrap();
        let actual_cond_keys: BTreeSet<String> = cond_expected.into_iter().map(|w| w.key).collect();
        assert_eq!(actual_cond_keys.len(), 118);
        assert!(actual_cond_keys.contains("embed.weight"));
        assert!(actual_cond_keys.contains("blocks.0.self_attn.q_proj.weight"));
        assert!(actual_cond_keys.contains("blocks.5.mlp.2.bias"));
        assert!(actual_cond_keys.contains("out_proj.weight"));
        assert!(actual_cond_keys.contains("norm.weight"));

        // Strict host-bytes-map load (NO synthetic fallback!) for BOTH transformer and conditioner.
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
            let numel: usize = exp.shape.iter().map(|&d| d as usize).product();
            dit_map.insert(exp.key, vec![0u8; numel * 2]);
        }
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let mut dit = CosmosTransformer3DModel::from_bytes_map(
            Arc::clone(&engine),
            tiny_dit_cfg.clone(),
            dit_map,
            DType::Bf16,
            Arc::clone(&loras),
            false,
        )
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
        let mut cond_map = BTreeMap::new();
        for exp in tiny_cond_cfg.expected_tensors() {
            let numel: usize = exp.shape.iter().map(|&d| d as usize).product();
            cond_map.insert(exp.key, vec![0u8; numel * 2]);
        }
        let mut cond = AnimaTextConditioner::from_bytes_map(
            engine,
            tiny_cond_cfg,
            cond_map,
            DType::Bf16,
            loras,
        )
        .expect("strict AnimaTextConditioner load from blocks.{i}.* map");

        let (cond_out, out_seq) = cond.forward_bytes(&[0u8; 4 * 16 * 2], 4, &[1, 2, 3]).unwrap();
        assert_eq!(out_seq, 8);
        assert_eq!(cond_out.len(), 8 * 16 * 2);
        let (cos_b, sin_b) = encode_cosmos_3d_rope_f32(&tiny_dit_cfg, 1, 4, 4).unwrap();
        let ones_b = encode_f32_slice(&vec![1.0_f32; tiny_dit_cfg.hidden_size()], DType::Bf16).unwrap();
        let vel = dit
            .forward_f32(
                &[0u8; 16 * 4 * 4 * 2],
                1,
                4,
                4,
                0.5,
                &cond_out,
                out_seq,
                &cos_b,
                &sin_b,
                &ones_b,
                None,
                false,
            )
            .unwrap();
        assert_eq!(vel.len(), 16 * 4 * 4);
    }

    #[test]
    fn anima_generate_denormalizes_latents_before_vae_decode() {
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = AnimaConfig::tiny_test();
        let cond_cfg = AnimaTextConditionerConfig::tiny_test();

        let lat_c = dit_cfg.in_channels;
        let mean_pattern = [-0.75f32, 0.5, -1.25, 0.9, 0.35, -0.6, 1.1, -0.4];
        let std_pattern = [2.8f32, 1.4, 3.1, 0.6, 2.2, 1.9, 0.85, 2.5];
        let latents_mean: Vec<f32> = (0..lat_c).map(|c| mean_pattern[c % mean_pattern.len()]).collect();
        let latents_std: Vec<f32> = (0..lat_c).map(|c| std_pattern[c % std_pattern.len()]).collect();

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

        let mut pipe = make_synthetic_pipeline(Arc::clone(&engine), &dit_cfg, &cond_cfg, Some(vae), 301);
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
            let z_f32 = ctx.from_host_f32(lat_slice, [1, lat_c, lat_h, lat_w]).unwrap();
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

        let denorm = denormalize_latents_nchw_f32(
            &out.latents_f32,
            lat_c,
            lat_h,
            lat_w,
            &latents_mean,
            &latents_std,
        )
        .unwrap();
        assert_eq!(got_img.data, decode_to_rgba8(&denorm));

        let raw_undenorm = decode_to_rgba8(&out.latents_f32);
        let max_px_diff = got_img
            .data
            .iter()
            .zip(raw_undenorm.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_px_diff > 5);

        let bad_err = denormalize_latents_nchw_f32(
            &out.latents_f32,
            lat_c,
            lat_h,
            lat_w,
            &latents_mean[..lat_c - 1],
            &latents_std,
        )
        .expect_err("mismatched latents_mean length must fail");
        assert!(matches!(bad_err, Error::Config(_)));
    }

    #[test]
    fn anima_cfg_keeps_cond_uncond_distinct_past_step_6_for_same_and_mismatched_shapes() {
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = AnimaConfig::tiny_test();
        let cond_cfg = AnimaTextConditionerConfig::tiny_test();

        let mut pipe_batched = make_synthetic_pipeline(Arc::clone(&engine), &dit_cfg, &cond_cfg, None, 401);
        let mut pipe_seq = make_synthetic_pipeline(Arc::clone(&engine), &dit_cfg, &cond_cfg, None, 401)
            .with_batched_cfg(false);
        let side = pipe_batched.pixel_stride() * 2;

        let pos_qwen = encode_f32_slice(
            &(0..4 * cond_cfg.source_dim)
                .map(|i| 0.25 * ((i as f32) * 0.17).sin() + 0.3)
                .collect::<Vec<_>>(),
            DType::Bf16,
        )
        .unwrap();
        let neg_qwen = encode_f32_slice(
            &(0..4 * cond_cfg.source_dim)
                .map(|i| -0.35 * ((i as f32) * 0.23).cos() - 0.4)
                .collect::<Vec<_>>(),
            DType::Bf16,
        )
        .unwrap();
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

        let out_b = pipe_batched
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
        let out_s = pipe_seq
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
        assert_eq!(out_b.steps_run, 8);
        let max_diff = out_b
            .latents_f32
            .iter()
            .zip(out_s.latents_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4);

        let out_same_neg = pipe_seq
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
        let cfg_diff = out_b
            .latents_f32
            .iter()
            .zip(out_same_neg.latents_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(cfg_diff > 1e-4);

        // Step i=6 direct check confirms distinct cond vs uncond predictions.
        let (pos_e, pos_seq) = pipe_batched.condition_prompt(&pos_qwen, 4, &pos_t5).unwrap();
        let (neg_e, neg_seq) = pipe_batched.condition_prompt(&neg_qwen, 4, &neg_t5).unwrap();
        assert_eq!(pos_seq, neg_seq);
        let (lat_h, lat_w) = ((side / 8) as usize, (side / 8) as usize);
        let (cos_b, sin_b) = encode_cosmos_3d_rope_f32(&dit_cfg, 1, lat_h, lat_w).unwrap();
        let ones_b = encode_f32_slice(&vec![1.0_f32; dit_cfg.hidden_size()], DType::Bf16).unwrap();
        let schedule = AnimaSchedule::new(8, params.shift);
        let t_step6 = schedule.sigmas()[6] as f32;
        let lat_in = encode_f32_slice(
            &DeterministicNormalRng::new(777)
                .next_gaussian_vec(dit_cfg.in_channels * lat_h * lat_w),
            DType::Bf16,
        )
        .unwrap();
        let cond_v = pipe_batched
            .transformer
            .forward_f32(
                &lat_in, 1, lat_h, lat_w, t_step6, &pos_e, pos_seq, &cos_b, &sin_b, &ones_b, None,
                false,
            )
            .unwrap();
        let uncond_v = pipe_batched
            .transformer
            .forward_f32(
                &lat_in, 1, lat_h, lat_w, t_step6, &neg_e, neg_seq, &cos_b, &sin_b, &ones_b, None,
                false,
            )
            .unwrap();
        let step6_diff = cond_v
            .iter()
            .zip(uncond_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(step6_diff > 1e-4);

        // Mismatched-shape `neg_embeds` (`len = 12 > min_sequence_length = 8`) succeeds cleanly!
        let neg_t5_long = [22u32, 11, 5, 2, 7, 13, 19, 23, 29, 3, 6, 9];
        let out_mismatch_b = pipe_batched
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
        let out_mismatch_s = pipe_seq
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
        assert_eq!(out_mismatch_b.latents_f32, out_mismatch_s.latents_f32);
    }

    #[test]
    fn anima_pipeline_batched_cfg_matches_unbatched_cfg_exact() {
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = AnimaConfig::tiny_test();
        let cond_cfg = AnimaTextConditionerConfig::tiny_test();

        let mut pipe_batched =
            make_synthetic_pipeline(Arc::clone(&engine), &dit_cfg, &cond_cfg, None, 511)
                .with_batched_cfg(true);
        let mut pipe_seq =
            make_synthetic_pipeline(Arc::clone(&engine), &dit_cfg, &cond_cfg, None, 511)
                .with_batched_cfg(false);
        assert!(pipe_batched.batched_cfg);
        assert!(!pipe_seq.batched_cfg);

        let side = pipe_batched.pixel_stride() * 2;
        let pos_qwen = encode_f32_slice(
            &(0..4 * cond_cfg.source_dim)
                .map(|i| 0.3 * ((i as f32) * 0.13).sin() + 0.2)
                .collect::<Vec<_>>(),
            DType::Bf16,
        )
        .unwrap();
        let neg_qwen = encode_f32_slice(
            &(0..4 * cond_cfg.source_dim)
                .map(|i| -0.4 * ((i as f32) * 0.19).cos() - 0.25)
                .collect::<Vec<_>>(),
            DType::Bf16,
        )
        .unwrap();
        let pos_t5 = [4u32, 8, 12, 1];
        let neg_t5 = [19u32, 7, 2, 3];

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

        let max_abs_diff = out_batched
            .latents_f32
            .iter()
            .zip(out_seq.latents_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs_diff < 1e-4, "batched B=2 CFG drifted: {max_abs_diff}");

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
        assert!(cfg_effect > 1e-4);
    }
}
