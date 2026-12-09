//! End-to-end Bria Fibo 2.0 denoising & VAE pipeline (`FlowMatchEulerDiscreteScheduler`,
//! strict-FP32 latents, 2-pass CFG, text-image noise gate `t <= 0.9`, `Flux2Vae`, and `LoraSet`).

use std::sync::Arc;

use strassen_components::vae::autoencoder_kl::{DecodedFlux2Image, Flux2Vae, VaeTileConfig};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::v1::adapter::LoraSet;
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::tensor::Tensor;
use strassen::{Error, Result};
use strassen_components::rope::{persist_rope, persist_tensor};
use strassen_media::image::{RgbImage, encode_png_rgb};

use crate::config::{
    FIBO2_DEV_DEFAULT_GUIDANCE, FIBO2_DEV_DEFAULT_STEPS, FIBO2_PIXEL_STRIDE,
    FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL, FIBO2_TURBO_DEFAULT_GUIDANCE, FIBO2_TURBO_DEFAULT_STEPS,
    fibo2_sigmas_with_terminal,
};
use crate::model::{
    BriaFibo2Transformer2DModel, build_fibo2_image_rope, build_fibo2_joint_rope,
};

/// Generation parameters for [`Fibo2Pipeline::denoise`] / [`Fibo2Pipeline::generate_rgb8`].
#[derive(Debug, Clone)]
pub struct Fibo2GenerateParams {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    /// Noise threshold `t <= text_images_max_noise_level` for enabling T2I `text_render` images
    /// (default `0.9`, matching Diffusers `BriaFibo2Pipeline.text_images_max_noise_level`).
    pub text_images_max_noise_level: f64,
}

impl Fibo2GenerateParams {
    pub fn dev(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: FIBO2_DEV_DEFAULT_STEPS,
            guidance_scale: FIBO2_DEV_DEFAULT_GUIDANCE,
            seed,
            text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
        }
    }

    pub fn edit_turbo(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: FIBO2_TURBO_DEFAULT_STEPS,
            guidance_scale: FIBO2_TURBO_DEFAULT_GUIDANCE,
            seed,
            text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
        }
    }
}

/// Packed BF16 latent tokens for one edit reference image (`[rows * cols, 128]`).
#[derive(Debug, Clone)]
pub struct Fibo2ContextLatent {
    pub tokens_bf16: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
}

/// Six-bundle text conditioning (`[6, seq_len, cap_feat_dim]` tightly packed BF16).
#[derive(Debug, Clone)]
pub struct Fibo2TextBundles {
    /// Tightly-packed BF16 bytes for 6 bundles, each `[seq_len, cap_feat_dim]`.
    pub bundles_bf16: [Vec<u8>; 6],
    pub seq_len: usize,
    pub cap_feat_dim: usize,
}

impl Fibo2TextBundles {
    pub fn validate(&self) -> Result<()> {
        if self.seq_len == 0 || self.cap_feat_dim == 0 {
            return Err(Error::Config(
                "Fibo2TextBundles seq_len and cap_feat_dim must be non-zero".into(),
            ));
        }
        let expected = self.seq_len * self.cap_feat_dim * 2;
        for (i, b) in self.bundles_bf16.iter().enumerate() {
            if b.len() != expected {
                return Err(Error::Config(format!(
                    "Fibo2TextBundles bundle[{i}] byte length {} != expected {expected} ([{}, {}] BF16)",
                    b.len(),
                    self.seq_len,
                    self.cap_feat_dim
                )));
            }
        }
        Ok(())
    }

    /// Upload all 6 bundles to persistent `[1, seq_len, cap_feat_dim]` BF16 tensors.
    pub fn upload(&self, ctx: &StepCtx) -> Result<Vec<Tensor>> {
        self.validate()?;
        let mut out = Vec::with_capacity(6);
        for raw in &self.bundles_bf16 {
            let t = ctx.from_host_bf16(raw, [1, self.seq_len, self.cap_feat_dim])?;
            out.push(persist_tensor(ctx, &t)?);
        }
        Ok(out)
    }
}

/// Complete conditioning bundle passed to [`Fibo2Pipeline::denoise`].
#[derive(Debug, Clone)]
pub struct Fibo2DenoiseConditioning {
    /// Primary prompt bundles (with edit images & text images if any).
    pub prompt: Fibo2TextBundles,
    /// Optional base T2I prompt bundles without `text_render` images (used while
    /// `sigma > text_images_max_noise_level`).
    pub base: Option<Fibo2TextBundles>,
    /// Optional negative prompt bundles (required when `guidance_scale > 1.0`).
    pub negative: Option<Fibo2TextBundles>,
    /// Optional encoded edit reference image latents (0..=5).
    pub context_latents: Vec<Fibo2ContextLatent>,
}

/// Output of [`Fibo2Pipeline::denoise`]: final denoised FP32 packed latent tokens.
#[derive(Debug, Clone)]
pub struct Fibo2DenoiseOutput {
    /// Final denoised packed tokens `[rows * cols, 128]` in FP32.
    pub latents_f32: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub steps_executed: usize,
    pub cancelled: bool,
}

/// Output of [`Fibo2Pipeline::generate_rgb8`] / [`Fibo2Pipeline::generate_png`].
#[derive(Debug, Clone)]
pub struct Fibo2GenerateOutput {
    pub image: DecodedFlux2Image,
    pub png_bytes: Vec<u8>,
    pub steps_executed: usize,
    pub cancelled: bool,
}

/// End-to-end Bria Fibo 2.0 pipeline (transformer + optional `Flux2Vae` + optional caller `LoraSet`).
pub struct Fibo2Pipeline {
    engine: Arc<Engine>,
    transformer: BriaFibo2Transformer2DModel,
    vae: Option<Flux2Vae>,
    tile_config: VaeTileConfig,
    loras: Option<Arc<LoraSet>>,
}

impl Fibo2Pipeline {
    pub fn new(engine: Arc<Engine>, transformer: BriaFibo2Transformer2DModel) -> Self {
        Self {
            engine,
            transformer,
            vae: None,
            tile_config: VaeTileConfig::default(),
            loras: None,
        }
    }

    pub fn with_vae(mut self, vae: Flux2Vae) -> Self {
        self.vae = Some(vae);
        self
    }

    pub fn with_tile_config(mut self, tile_config: VaeTileConfig) -> Self {
        self.tile_config = tile_config;
        self
    }

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = Some(loras);
        self
    }

    pub fn transformer(&self) -> &BriaFibo2Transformer2DModel {
        &self.transformer
    }

    pub fn vae(&self) -> Option<&Flux2Vae> {
        self.vae.as_ref()
    }

    /// Encode preprocessed edit crops through the shared `Flux2Vae` (BN-normalized packed BF16).
    pub fn encode_reference_crops(&self, crops: &[RgbImage]) -> Result<Vec<Fibo2ContextLatent>> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported("Fibo2Pipeline::encode_reference_crops requires a loaded Flux2Vae".into())
        })?;
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), 64 * 1024 * 1024)?;
        let mut out = Vec::with_capacity(crops.len());
        for crop in crops {
            ctx.begin_step();
            let (tokens_bf16, rows, cols) = vae.encode_rgb8_to_tokens(
                &ctx,
                &crop.data,
                crop.width as u32,
                crop.height as u32,
            )?;
            out.push(Fibo2ContextLatent {
                tokens_bf16,
                rows: rows as usize,
                cols: cols as usize,
            });
        }
        Ok(out)
    }

    /// Run Fibo 2.0's `FlowMatchEulerDiscreteScheduler` denoising loop on initial FP32 noise
    /// `initial_latents_f32` (`[rows * cols * patch_channels]`, exact `(c, dy, dx)` patch order).
    ///
    /// - Keeps `latents_f32` in strict FP32 across all steps (`latents += (sigma_next - sigma) * v`).
    /// - Precomputes Perceiver gist tokens & 3D RoPE tables ONCE before the loop.
    /// - Runs 2 separate batch=1 passes when `guidance_scale > 1.0`.
    /// - Switches between `base` and `prompt` at `sigma <= text_images_max_noise_level`.
    pub fn denoise<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        mut latents_f32: Vec<f32>,
        mut on_step: F,
        mut is_cancelled: C,
    ) -> Result<Fibo2DenoiseOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !params.height.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(Error::Config(format!(
                "Fibo2Pipeline dimensions ({}x{}) must be positive multiples of {FIBO2_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let rows = (params.height / FIBO2_PIXEL_STRIDE) as usize;
        let cols = (params.width / FIBO2_PIXEL_STRIDE) as usize;
        let img_tokens = rows * cols;
        let patch_c = self.transformer.config.patch_channels();
        let expected_elems = img_tokens * patch_c;
        if latents_f32.len() != expected_elems {
            return Err(Error::Config(format!(
                "initial_latents_f32 length ({}) != expected {expected_elems} ([{rows}x{cols}, {patch_c}])",
                latents_f32.len()
            )));
        }

        let do_cfg = params.guidance_scale > 1.0;
        if do_cfg && cond.negative.is_none() {
            return Err(Error::Config(
                "Fibo2Pipeline requires negative text bundles when guidance_scale > 1.0".into(),
            ));
        }

        let scratch_bytes = 256 * 1024 * 1024;
        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), scratch_bytes)?;
        if let Some(ref loras) = self.loras {
            ctx = ctx.with_loras(Arc::clone(loras));
        }

        // Upload & persist context reference latents once.
        let mut ctx_tensors = Vec::with_capacity(cond.context_latents.len());
        let mut ctx_grids = Vec::with_capacity(cond.context_latents.len());
        for clat in &cond.context_latents {
            let t = ctx.from_host_bf16(&clat.tokens_bf16, [1, clat.rows * clat.cols, patch_c])?;
            ctx_tensors.push(persist_tensor(&ctx, &t)?);
            ctx_grids.push((clat.rows, clat.cols));
        }
        let ctx_refs: Vec<&Tensor> = ctx_tensors.iter().collect();

        // Precompute Perceiver gist tokens + persistent 3D RoPE tables ONCE before stepping.
        let prompt_bundles = cond.prompt.upload(&ctx)?;
        let prompt_pre = self.transformer.precompute_text(&ctx, &prompt_bundles)?;
        let base_pre = match cond.base {
            Some(ref b) => {
                let bb = b.upload(&ctx)?;
                Some(self.transformer.precompute_text(&ctx, &bb)?)
            }
            None => None,
        };
        let neg_pre = if do_cfg {
            let nb = cond
                .negative
                .as_ref()
                .expect("checked above")
                .upload(&ctx)?;
            Some(self.transformer.precompute_text(&ctx, &nb)?)
        } else {
            None
        };

        let img_rope = persist_rope(
            &ctx,
            &build_fibo2_image_rope(&ctx, &self.transformer.config, rows, cols, &ctx_grids)?,
        )?;
        let prompt_rope = persist_rope(
            &ctx,
            &build_fibo2_joint_rope(
                &ctx,
                &self.transformer.config,
                prompt_pre.num_gist_tokens,
                rows,
                cols,
                &ctx_grids,
            )?,
        )?;
        let base_rope = match base_pre {
            Some(ref bp) => Some(persist_rope(
                &ctx,
                &build_fibo2_joint_rope(
                    &ctx,
                    &self.transformer.config,
                    bp.num_gist_tokens,
                    rows,
                    cols,
                    &ctx_grids,
                )?,
            )?),
            None => None,
        };
        let neg_rope = match neg_pre {
            Some(ref np) => Some(persist_rope(
                &ctx,
                &build_fibo2_joint_rope(
                    &ctx,
                    &self.transformer.config,
                    np.num_gist_tokens,
                    rows,
                    cols,
                    &ctx_grids,
                )?,
            )?),
            None => None,
        };

        let sigmas = fibo2_sigmas_with_terminal(params.steps, img_tokens);
        let total_steps = params.steps.max(1);
        let mut steps_executed = 0usize;

        for step_idx in 0..total_steps {
            if is_cancelled() {
                return Ok(Fibo2DenoiseOutput {
                    latents_f32,
                    rows,
                    cols,
                    steps_executed,
                    cancelled: true,
                });
            }

            let sigma = sigmas[step_idx];
            let next_sigma = sigmas[step_idx + 1];
            let dt = (next_sigma - sigma) as f32;
            let t_f32 = [sigma as f32];

            // T2I text-image noise gate: use `base` while sigma > text_images_max_noise_level.
            let use_base = base_pre.is_some() && sigma > params.text_images_max_noise_level;
            let (active_text, active_rope) = if use_base {
                (
                    base_pre.as_ref().expect("checked"),
                    base_rope.as_ref().expect("checked"),
                )
            } else {
                (&prompt_pre, &prompt_rope)
            };

            ctx.begin_step();
            let hidden_bf16 = ctx.from_host_f32_as_bf16(&latents_f32, [1, img_tokens, patch_c])?;
            let pred_cond_t = self.transformer.forward_tokens(
                &mut ctx,
                &hidden_bf16,
                &ctx_refs,
                &t_f32,
                active_text,
                &img_rope,
                active_rope,
                step_idx,
                total_steps,
            )?;
            let mut vel = ctx.to_host_f32(&pred_cond_t)?;

            if do_cfg {
                ctx.begin_step();
                let hidden_uncond =
                    ctx.from_host_f32_as_bf16(&latents_f32, [1, img_tokens, patch_c])?;
                let pred_uncond_t = self.transformer.forward_tokens(
                    &mut ctx,
                    &hidden_uncond,
                    &ctx_refs,
                    &t_f32,
                    neg_pre.as_ref().expect("checked"),
                    &img_rope,
                    neg_rope.as_ref().expect("checked"),
                    step_idx,
                    total_steps,
                )?;
                let vel_uncond = ctx.to_host_f32(&pred_uncond_t)?;
                let g = params.guidance_scale;
                for (vc, vu) in vel.iter_mut().zip(vel_uncond.iter()) {
                    *vc = *vu + g * (*vc - *vu);
                }
            }

            // Strict FP32 FlowMatch Euler update: x_{i+1} = x_i + (sigma_{i+1} - sigma_i) * v
            for (x, v) in latents_f32.iter_mut().zip(vel.iter()) {
                *x += dt * *v;
            }

            steps_executed += 1;
            on_step(steps_executed, total_steps);
        }

        Ok(Fibo2DenoiseOutput {
            latents_f32,
            rows,
            cols,
            steps_executed,
            cancelled: false,
        })
    }

    /// Decode FP32 packed latent tokens `[rows * cols, 128]` via `Flux2Vae` (BN denorm +
    /// `check_finite_rgb`) and encode RGB8 PNG bytes via `strassen-media::image`.
    pub fn decode_latents_to_png(
        &self,
        latents_f32: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<(DecodedFlux2Image, Vec<u8>)> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported("Fibo2Pipeline::decode_latents_to_png requires a loaded Flux2Vae".into())
        })?;
        let mut tokens_bf16 = Vec::with_capacity(latents_f32.len() * 2);
        for &v in latents_f32 {
            tokens_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), 64 * 1024 * 1024)?;
        let decoded = vae.decode_tokens_to_rgb8(
            &ctx,
            &tokens_bf16,
            rows as u32,
            cols as u32,
            self.tile_config,
        )?;
        let png = encode_png_rgb(&decoded.rgb8, decoded.width, decoded.height)
            .map_err(|e| Error::Kernel(format!("encode PNG failed: {e}")))?;
        Ok((decoded, png))
    }

    /// Full denoise + VAE decode + finite pixel check + PNG encode.
    pub fn generate_png<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Fibo2GenerateOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        let denoise = self.denoise(params, cond, initial_latents_f32, on_step, is_cancelled)?;
        if denoise.cancelled {
            return Ok(Fibo2GenerateOutput {
                image: DecodedFlux2Image {
                    rgb8: Vec::new(),
                    width: params.width,
                    height: params.height,
                    stats: strassen_media::image::PixelIntegrityStats {
                        width: params.width,
                        height: params.height,
                        elements: 0,
                        non_finite: 0,
                        min: 0.0,
                        max: 0.0,
                        mean: 0.0,
                        std: 0.0,
                    },
                },
                png_bytes: Vec::new(),
                steps_executed: denoise.steps_executed,
                cancelled: true,
            });
        }
        let (image, png_bytes) =
            self.decode_latents_to_png(&denoise.latents_f32, denoise.rows, denoise.cols)?;
        Ok(Fibo2GenerateOutput {
            image,
            png_bytes,
            steps_executed: denoise.steps_executed,
            cancelled: false,
        })
    }
}
