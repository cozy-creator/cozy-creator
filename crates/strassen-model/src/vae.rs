//! Unified image VAE contract (`ImageVae`, `VaeHandle`), standard `strassen-components`
//! adapters (`FluxVaeAdapter`, `QwenImageVaeAdapter`, `SdxlAutoencoderKlAdapter`), and
//! [`VaeExecutionHelper`] (pre-decode `trim_for_vae` + graph drop, VRAM-budget spatial tiling,
//! OOM-retry ladder, `[-1, 1]` -> RGB8/RGBA8 conversion, and mid-denoise previews).

#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};
use strassen::{DType, Engine, StepCtx, Tensor, nn, tensor::Layout};
use strassen_components::vae::SharedFlux2VaeHandle;
use strassen_components::vae::autoencoder_kl::{Flux2Vae, VaeConfig, VaeDecoder, VaeEncoder, VaeTileConfig};
use strassen_components::vae::qwen_image::{QwenImage21Vae, RowStripConfig, denormalize_latents_nchw};
use strassen_media::image::{RgbImage, RgbaImage, f32_chw_to_rgb_u8, f32_chw_to_rgba_u8, rgb8_to_nchw_neg1_1, rgba8_to_nchw_neg1_1, rgba8_to_rgb8};
use strassen_media::image_ops::bf16_ncthw_to_rgb8;
use strassen_media::tiling::{centered_linear_ramp_weight, compute_tile_ranges};

use crate::{ctx::RunCtx, error::{ModelError, Result}, preview::PreviewFrame, vram::trim_for_vae};

/// Scalar or per-channel affine normalization metadata for a VAE latent space.
#[derive(Debug, Clone, PartialEq)]
pub enum LatentNorm { Scalar { scale: f32, shift: f32 }, PerChannel { mean: Vec<f32>, std: Vec<f32> } }

/// Model-agnostic image VAE interface operating on 4D `[N, C, H, W]` tensors (`[-1, 1]` pixels).
pub trait ImageVae: Send + Sync {
    fn encode(&self, ctx: &StepCtx, rgb_nchw: &Tensor) -> Result<Tensor>;
    fn decode(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor>;
    fn latent_channels(&self) -> usize;
    fn spatial_downsample(&self) -> usize;
    fn output_channels(&self) -> usize { 3 }
    fn latent_scale_shift(&self) -> (f32, f32) { (1.0, 0.0) }
    fn latent_norm(&self) -> LatentNorm { let (scale, shift) = self.latent_scale_shift(); LatentNorm::Scalar { scale, shift } }
    fn estimate_untiled_decode_bytes(&self, h_lat: usize, w_lat: usize) -> u64 {
        let s = self.spatial_downsample().max(1) as u64;
        (h_lat as u64).saturating_mul(s).saturating_mul((w_lat as u64).saturating_mul(s)).saturating_mul(768).saturating_add(512 * 1024 * 1024)
    }
    fn encode_tiled(&self, ctx: &StepCtx, rgb_nchw: &Tensor, _tile: VaeTileConfig) -> Result<Tensor> { self.encode(ctx, rgb_nchw) }
    fn decode_tiled(&self, ctx: &StepCtx, latents: &Tensor, tile: VaeTileConfig) -> Result<Tensor> { generic_decode_tiled(self, ctx, latents, tile) }
    fn decode_cpu_fallback(&self, _latents_f32: &[f32], _shape: [usize; 4]) -> Option<Result<Vec<f32>>> { None }
}

/// Type-erased handle to any [`ImageVae`] (optionally paired with a dedicated pooled [`Engine`]).
#[derive(Clone)]
pub struct VaeHandle { vae: Arc<dyn ImageVae>, engine: Option<Arc<Engine>> }
impl fmt::Debug for VaeHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VaeHandle").field("latent_channels", &self.vae.latent_channels()).field("spatial_downsample", &self.vae.spatial_downsample())
            .field("output_channels", &self.vae.output_channels()).field("has_engine", &self.engine.is_some()).finish()
    }
}
impl VaeHandle {
    pub fn new(vae: impl ImageVae + 'static) -> Self { Self { vae: Arc::new(vae), engine: None } }
    pub fn from_arc(vae: Arc<dyn ImageVae>) -> Self { Self { vae, engine: None } }
    pub fn with_engine(mut self, engine: Arc<Engine>) -> Self { self.engine = Some(engine); self }
    pub fn from_flux2(vae: Arc<Flux2Vae>) -> Self { Self::new(FluxVaeAdapter::new(vae)) }
    pub fn from_shared_flux2(shared: &SharedFlux2VaeHandle) -> Self { Self::from_flux2(Arc::clone(&shared.vae)).with_engine(Arc::clone(&shared.engine)) }
    pub fn from_qwen_image(vae: Arc<QwenImage21Vae>) -> Self { Self::new(QwenImageVaeAdapter::new(vae)) }
    pub fn from_sdxl(config: VaeConfig, encoder: Option<Arc<VaeEncoder>>, decoder: Option<Arc<VaeDecoder>>) -> Self { Self::new(SdxlAutoencoderKlAdapter::new(config, encoder, decoder)) }
    #[inline] pub fn as_vae(&self) -> &dyn ImageVae { self.vae.as_ref() }
    #[inline] pub fn engine(&self) -> Option<&Arc<Engine>> { self.engine.as_ref() }
}
impl ImageVae for VaeHandle {
    fn encode(&self, ctx: &StepCtx, rgb_nchw: &Tensor) -> Result<Tensor> { self.vae.encode(ctx, rgb_nchw) }
    fn decode(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> { self.vae.decode(ctx, latents) }
    fn encode_tiled(&self, ctx: &StepCtx, rgb_nchw: &Tensor, tile: VaeTileConfig) -> Result<Tensor> { self.vae.encode_tiled(ctx, rgb_nchw, tile) }
    fn decode_tiled(&self, ctx: &StepCtx, latents: &Tensor, tile: VaeTileConfig) -> Result<Tensor> { self.vae.decode_tiled(ctx, latents, tile) }
    fn decode_cpu_fallback(&self, latents_f32: &[f32], shape: [usize; 4]) -> Option<Result<Vec<f32>>> { self.vae.decode_cpu_fallback(latents_f32, shape) }
    fn latent_channels(&self) -> usize { self.vae.latent_channels() }
    fn spatial_downsample(&self) -> usize { self.vae.spatial_downsample() }
    fn output_channels(&self) -> usize { self.vae.output_channels() }
    fn latent_scale_shift(&self) -> (f32, f32) { self.vae.latent_scale_shift() }
    fn latent_norm(&self) -> LatentNorm { self.vae.latent_norm() }
    fn estimate_untiled_decode_bytes(&self, h_lat: usize, w_lat: usize) -> u64 { self.vae.estimate_untiled_decode_bytes(h_lat, w_lat) }
}

/// Ready-made [`ImageVae`] adapter for `Flux2Vae` (`flux-2`, `flux-3-klein`, `moss-image`, `fibo-2`).
#[derive(Debug, Clone)]
pub struct FluxVaeAdapter { vae: Arc<Flux2Vae> }
impl FluxVaeAdapter {
    pub fn new(vae: Arc<Flux2Vae>) -> Self { Self { vae } }
    #[inline] pub fn inner(&self) -> &Arc<Flux2Vae> { &self.vae }
    fn encode_impl(&self, ctx: &StepCtx, rgb_nchw: &Tensor, tile: Option<VaeTileConfig>) -> Result<Tensor> {
        let [n, c, h, w] = expect_4d(rgb_nchw, "FluxVaeAdapter::encode")?;
        if n != 1 || (c != 3 && c != 4) { return Err(ModelError::InvalidInput(format!("FluxVaeAdapter expects [1, 3|4, H, W], got [{n}, {c}, {h}, {w}]"))); }
        let (rgba, _) = f32_chw_to_rgba_u8(&ctx.to_host_f32(rgb_nchw)?, c, w as u32, h as u32)?;
        let (toks, rows, cols) = match tile { Some(t) => self.vae.encode_rgba8_to_tokens_tiled(ctx, &rgba, w as u32, h as u32, t)?, None => self.vae.encode_rgba8_to_tokens(ctx, &rgba, w as u32, h as u32)? };
        let (pc, r, co) = (self.latent_channels(), rows as usize, cols as usize);
        let mut nchw = vec![0u8; pc * r * co * 2];
        for p in 0..(r * co) { for ch in 0..pc { let (s, d) = ((p * pc + ch) * 2, (ch * r * co + p) * 2); nchw[d..d + 2].copy_from_slice(&toks[s..s + 2]); } }
        Ok(ctx.from_host_bf16(&nchw, [1, pc, r, co])?.with_layout(Layout::Nchw))
    }
    fn decode_impl(&self, ctx: &StepCtx, latents: &Tensor, tile: VaeTileConfig) -> Result<Tensor> {
        let [n, c, rows, cols] = expect_4d(latents, "FluxVaeAdapter::decode")?;
        if n != 1 || c != self.latent_channels() { return Err(ModelError::InvalidInput(format!("FluxVaeAdapter::decode expects [1, {}, R, C], got [{n}, {c}, {rows}, {cols}]", self.latent_channels()))); }
        let (host, mut toks) = (ctx.to_host_f32(latents)?, Vec::with_capacity(rows * cols * c * 2));
        for p in 0..(rows * cols) { for ch in 0..c { toks.extend_from_slice(&strassen::diffusion::f32_to_bf16_bits(host[ch * rows * cols + p]).to_le_bytes()); } }
        let (dec, out_c) = (self.vae.decode_tokens_to_rgba8(ctx, &toks, rows as u32, cols as u32, tile)?, self.output_channels());
        Ok(ctx.from_host_f32(&rgba8_to_nchw_neg1_1(&dec.rgba8, out_c, dec.width, dec.height)?, [1, out_c, dec.height as usize, dec.width as usize])?.with_layout(Layout::Nchw))
    }
}
impl ImageVae for FluxVaeAdapter {
    fn encode(&self, ctx: &StepCtx, rgb_nchw: &Tensor) -> Result<Tensor> { self.encode_impl(ctx, rgb_nchw, None) }
    fn encode_tiled(&self, ctx: &StepCtx, rgb_nchw: &Tensor, tile: VaeTileConfig) -> Result<Tensor> { self.encode_impl(ctx, rgb_nchw, Some(tile)) }
    fn decode(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> { let [_, _, r, c] = expect_4d(latents, "FluxVaeAdapter::decode")?; self.decode_impl(ctx, latents, VaeTileConfig::new((r.max(c) * self.vae.config.patch_size).max(32), 0)?) }
    fn decode_tiled(&self, ctx: &StepCtx, latents: &Tensor, tile: VaeTileConfig) -> Result<Tensor> { self.decode_impl(ctx, latents, tile) }
    fn latent_channels(&self) -> usize { self.vae.config.packed_latent_channels() as usize }
    fn spatial_downsample(&self) -> usize { self.vae.patch_px() as usize }
    fn output_channels(&self) -> usize { self.vae.config.out_channels as usize }
    fn latent_scale_shift(&self) -> (f32, f32) { (self.vae.config.scaling_factor as f32, self.vae.config.shift_factor as f32) }
}

/// Ready-made [`ImageVae`] adapter for `QwenImage21Vae` (`qwen-image-2`, `krea-2`, `anima`).
#[derive(Debug, Clone)]
pub struct QwenImageVaeAdapter { vae: Arc<QwenImage21Vae> }
impl QwenImageVaeAdapter {
    pub fn new(vae: Arc<QwenImage21Vae>) -> Self { Self { vae } }
    #[inline] pub fn inner(&self) -> &Arc<QwenImage21Vae> { &self.vae }
    fn strip(tile: VaeTileConfig) -> RowStripConfig { RowStripConfig::with_budget((tile.tile_latent_size as u64).saturating_mul(2 * 1024 * 1024).clamp(64 * 1024 * 1024, 512 * 1024 * 1024)) }
}
impl ImageVae for QwenImageVaeAdapter {
    fn encode(&self, ctx: &StepCtx, rgb_nchw: &Tensor) -> Result<Tensor> { Ok(self.vae.encode_nchw(ctx, rgb_nchw)?) }
    fn encode_tiled(&self, ctx: &StepCtx, rgb_nchw: &Tensor, tile: VaeTileConfig) -> Result<Tensor> { Ok(self.vae.encode_nchw_with_strip_cfg(ctx, rgb_nchw, Some(&Self::strip(tile)))?) }
    fn decode(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> { Ok(self.vae.decode_nchw(ctx, &denormalize_latents_nchw(ctx, latents, &self.vae.config.latents_mean, &self.vae.config.latents_std)?)?) }
    fn decode_tiled(&self, ctx: &StepCtx, latents: &Tensor, tile: VaeTileConfig) -> Result<Tensor> { Ok(self.vae.decode_nchw_row_strips(ctx, &denormalize_latents_nchw(ctx, latents, &self.vae.config.latents_mean, &self.vae.config.latents_std)?, &Self::strip(tile))?) }
    fn latent_channels(&self) -> usize { self.vae.config.z_dim }
    fn spatial_downsample(&self) -> usize { self.vae.config.spatial_scale_factor() as usize }
    fn output_channels(&self) -> usize { self.vae.config.out_channels }
    fn latent_norm(&self) -> LatentNorm { LatentNorm::PerChannel { mean: self.vae.config.latents_mean.clone(), std: self.vae.config.latents_std.clone() } }
    fn estimate_untiled_decode_bytes(&self, h_lat: usize, w_lat: usize) -> u64 { let s = self.vae.config.spatial_scale_factor(); QwenImage21Vae::estimate_untiled_decode_vram_bytes((w_lat as u32).saturating_mul(s), (h_lat as u32).saturating_mul(s)) }
}

/// Ready-made [`ImageVae`] adapter for SDXL / standard Conv2d `AutoencoderKL`.
#[derive(Debug, Clone)]
pub struct SdxlAutoencoderKlAdapter { config: VaeConfig, encoder: Option<Arc<VaeEncoder>>, decoder: Option<Arc<VaeDecoder>> }
impl SdxlAutoencoderKlAdapter {
    pub fn new(config: VaeConfig, encoder: Option<Arc<VaeEncoder>>, decoder: Option<Arc<VaeDecoder>>) -> Self { Self { config, encoder, decoder } }
    #[inline] pub fn config(&self) -> &VaeConfig { &self.config }
}
impl ImageVae for SdxlAutoencoderKlAdapter {
    fn encode(&self, ctx: &StepCtx, rgb_nchw: &Tensor) -> Result<Tensor> { Ok(self.encoder.as_ref().ok_or_else(|| ModelError::Weights("missing SDXL encoder".into()))?.encode_nchw(ctx, rgb_nchw, true)?) }
    fn encode_tiled(&self, ctx: &StepCtx, rgb_nchw: &Tensor, tile: VaeTileConfig) -> Result<Tensor> {
        let enc = self.encoder.as_ref().ok_or_else(|| ModelError::Weights("missing SDXL encoder".into()))?;
        let ([n, _, h, w], s) = (expect_4d(rgb_nchw, "SdxlAutoencoderKlAdapter::encode_tiled")?, self.config.spatial_scale_factor() as usize);
        upload_matching_dtype(ctx, &enc.encode_tiled_to_host_f32(ctx, rgb_nchw, true, tile)?, [n, self.latent_channels(), h / s, w / s], rgb_nchw.dtype())
    }
    fn decode(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> { Ok(self.decoder.as_ref().ok_or_else(|| ModelError::Weights("missing SDXL decoder".into()))?.decode_nchw(ctx, latents, true)?) }
    fn decode_tiled(&self, ctx: &StepCtx, latents: &Tensor, tile: VaeTileConfig) -> Result<Tensor> { Ok(self.decoder.as_ref().ok_or_else(|| ModelError::Weights("missing SDXL decoder".into()))?.decode_tiled(ctx, latents, true, tile)?) }
    fn latent_channels(&self) -> usize { self.config.latent_channels as usize }
    fn spatial_downsample(&self) -> usize { self.config.decoder_spatial_scale_factor() as usize }
    fn output_channels(&self) -> usize { self.config.out_channels as usize }
    fn latent_scale_shift(&self) -> (f32, f32) { (self.config.scaling_factor as f32, self.config.shift_factor as f32) }
}

/// One rung of [`VaeExecutionHelper`]'s automatic OOM-retry decode ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaeTileStep { Untiled, Tiled(VaeTileConfig), SingleBatchTiled(VaeTileConfig), CpuFallback }

/// Automatic VAE execution policy: pre-decode `trim_for_vae` / graph drop, VRAM-budget spatial
/// tiling, OOM-retry ladder, `[-1, 1]` -> RGB8/RGBA8 conversion, and mid-denoise previews.
#[derive(Debug, Clone, Copy)]
pub struct VaeExecutionHelper { pub min_budget_bytes: u64, pub min_free_bytes: u64, pub min_tile_latents: usize, pub preview_every: Option<usize> }
impl Default for VaeExecutionHelper { fn default() -> Self { Self::new() } }
impl VaeExecutionHelper {
    pub const fn new() -> Self { Self { min_budget_bytes: 16 << 30, min_free_bytes: 3 << 30, min_tile_latents: 32, preview_every: Some(4) } }
    pub const fn with_min_tile_latents(mut self, min_tile_latents: usize) -> Self { self.min_tile_latents = min_tile_latents; self }
    pub const fn with_preview_every(mut self, every: Option<usize>) -> Self { self.preview_every = every; self }
    #[inline] pub fn should_emit_preview(&self, step_1based: usize, total_steps: usize) -> bool { self.preview_every.filter(|&n| n > 0).is_some_and(|n| step_1based.is_multiple_of(n) || step_1based == total_steps) }
    pub fn build_ladder(&self, [n, _, h_lat, w_lat]: [usize; 4], vram_budget_bytes: u64, tight_vram: bool) -> Vec<VaeTileStep> {
        let max_side = h_lat.max(w_lat).max(1);
        let min_tile = self.min_tile_latents.max(4).min(max_side);
        let budget_tile = (vram_budget_bytes > 0).then(|| VaeTileConfig::for_vram(vram_budget_bytes));
        let start_tiled = tight_vram || budget_tile.is_some_and(|t| h_lat > t.tile_latent_size || w_lat > t.tile_latent_size);
        let mut steps = if start_tiled { Vec::new() } else { vec![VaeTileStep::Untiled] };
        let mut cur = budget_tile.filter(|t| t.tile_latent_size < max_side).map_or((max_side / 2).max(min_tile), |t| t.tile_latent_size.max(min_tile));
        while cur < max_side || start_tiled {
            if let Ok(cfg) = VaeTileConfig::new(cur.max(2), (cur / 4).min(16).min(cur.saturating_sub(1))) && !steps.contains(&VaeTileStep::Tiled(cfg)) { steps.push(VaeTileStep::Tiled(cfg)); }
            if cur <= min_tile || (cur / 2).max(min_tile) >= cur { break; }
            cur = (cur / 2).max(min_tile);
        }
        if n > 1 && let Ok(cfg) = VaeTileConfig::new(min_tile.max(2), (min_tile / 4).min(8).min(min_tile.saturating_sub(1))) { steps.push(VaeTileStep::SingleBatchTiled(cfg)); }
        steps.push(VaeTileStep::CpuFallback);
        steps
    }
    fn run_oom_ladder<T>(&self, ctx: &mut RunCtx<'_>, ladder: Vec<VaeTileStep>, needed: u64, mut try_step: impl FnMut(&mut RunCtx<'_>, VaeTileStep) -> Option<Result<T>>) -> Result<T> {
        let (engine, mut last_oom) = (Arc::clone(ctx.engine()), None);
        for step in ladder {
            if ctx.is_cancelled() { return Err(ModelError::Cancelled); }
            let Some(res) = try_step(ctx, step) else { continue; };
            match res {
                Ok(v) => return Ok(v),
                Err(ModelError::Strassen(e)) if e.is_oom() => { last_oom = Some(ModelError::Strassen(e)); ctx.relieve_vram_for_decode(&engine, needed, true); let _ = engine.release_cudnn_scratch(); }
                Err(other) => return Err(other),
            }
        }
        Err(last_oom.unwrap_or_else(|| ModelError::Execution("VAE OOM retry ladder exhausted".into())))
    }
    pub fn encode_rgb_image(&self, ctx: &mut RunCtx<'_>, vae: &dyn ImageVae, img: &RgbImage) -> Result<Tensor> {
        img.validate()?;
        let rgb_t = ctx.step_ctx().from_host_f32(&rgb8_to_nchw_neg1_1(&img.data, img.width as u32, img.height as u32)?, [1, 3, img.height, img.width])?.with_layout(Layout::Nchw);
        self.encode_nchw(ctx, vae, &rgb_t)
    }
    pub fn encode_nchw(&self, ctx: &mut RunCtx<'_>, vae: &dyn ImageVae, rgb_nchw: &Tensor) -> Result<Tensor> {
        let ([n, _, h, w], s) = (expect_4d(rgb_nchw, "VaeExecutionHelper::encode_nchw")?, vae.spatial_downsample().max(1));
        let ladder = self.build_ladder([n, vae.latent_channels(), h / s, w / s], effective_vram_budget(ctx), false);
        self.run_oom_ladder(ctx, ladder, self.min_free_bytes, |rc, step| match step {
            VaeTileStep::Untiled => Some(vae.encode(rc.step_ctx(), rgb_nchw)),
            VaeTileStep::Tiled(cfg) | VaeTileStep::SingleBatchTiled(cfg) => Some(vae.encode_tiled(rc.step_ctx(), rgb_nchw, cfg)),
            VaeTileStep::CpuFallback => None,
        })
    }
    pub fn decode_nchw(&self, ctx: &mut RunCtx<'_>, vae: &dyn ImageVae, latents: &Tensor) -> Result<Tensor> { self.decode_nchw_inner(ctx, vae, latents, true) }
    fn decode_nchw_inner(&self, ctx: &mut RunCtx<'_>, vae: &dyn ImageVae, latents: &Tensor, pre_trim: bool) -> Result<Tensor> {
        let shape @ [n, _, h_lat, w_lat] = expect_4d(latents, "VaeExecutionHelper::decode_nchw")?;
        let (engine, needed) = (Arc::clone(ctx.engine()), vae.estimate_untiled_decode_bytes(h_lat, w_lat));
        if pre_trim { ctx.step_ctx_mut().invalidate_graphs(); trim_for_vae(&engine, self.min_budget_bytes, self.min_free_bytes.max(needed)); ctx.release_ephemera_on(&engine); }
        let tight = engine.mem_info().is_some_and(|(u, tot)| tot.saturating_sub(u) < needed);
        if tight { ctx.relieve_vram_for_decode(&engine, needed, false); }
        let ladder = self.build_ladder(shape, effective_vram_budget(ctx), tight);
        self.run_oom_ladder(ctx, ladder, needed, |rc, step| match step {
            VaeTileStep::Untiled => Some(vae.decode(rc.step_ctx(), latents)),
            VaeTileStep::Tiled(cfg) => Some(vae.decode_tiled(rc.step_ctx(), latents, cfg)),
            VaeTileStep::SingleBatchTiled(cfg) => Some((0..n).map(|bi| vae.decode_tiled(rc.step_ctx(), &latents.narrow(0, bi, 1)?.contiguous(rc.step_ctx())?, cfg))
                .collect::<Result<Vec<_>>>().and_then(|ps| Ok(nn::cat(rc.step_ctx(), &ps.iter().collect::<Vec<_>>(), 0)?.with_layout(Layout::Nchw)))),
            VaeTileStep::CpuFallback => match rc.step_ctx().to_host_f32(latents) {
                Ok(host) => vae.decode_cpu_fallback(&host, shape).map(|r| r.and_then(|out| { let s = vae.spatial_downsample().max(1); Ok(rc.step_ctx().from_host_f32(&out, [n, vae.output_channels(), h_lat * s, w_lat * s])?.with_layout(Layout::Nchw)) })),
                Err(e) => Some(Err(e.into())),
            },
        })
    }
    pub fn decode_to_rgb_image(&self, ctx: &mut RunCtx<'_>, vae: &dyn ImageVae, latents: &Tensor) -> Result<RgbImage> { ctx.set_stage_phase("decoding", "peak_decode"); let d = self.decode_nchw(ctx, vae, latents)?; tensor_neg1_1_to_rgb_image(ctx.step_ctx(), &d) }
    pub fn decode_to_rgba_image(&self, ctx: &mut RunCtx<'_>, vae: &dyn ImageVae, latents: &Tensor) -> Result<RgbaImage> { ctx.set_stage_phase("decoding", "peak_decode"); let d = self.decode_nchw(ctx, vae, latents)?; tensor_neg1_1_to_rgba_image(ctx.step_ctx(), &d) }
    pub fn decode_preview(&self, ctx: &mut RunCtx<'_>, vae: &dyn ImageVae, latents: &Tensor, step: usize, total_steps: usize) -> Result<PreviewFrame> {
        let d = self.decode_nchw_inner(ctx, vae, latents, false)?;
        let img = tensor_neg1_1_to_rgb_image(ctx.step_ctx(), &d)?;
        Ok(PreviewFrame { step, total_steps, width: img.width as u32, height: img.height as u32, rgb8: img.data })
    }
}

fn expect_single_image(t: &Tensor, label: &str) -> Result<(usize, usize, usize)> {
    let [n, c, h, w] = expect_4d(t, label)?;
    if n != 1 || (c != 3 && c != 4) { return Err(ModelError::InvalidInput(format!("{label} expects [1, 3|4, H, W], got [{n}, {c}, {h}, {w}]"))); }
    Ok((c, h, w))
}
/// Convert a `[1, 3|4, H, W]` `[-1, 1]` tensor to [`RgbImage`] (BF16 LUT via `strassen_media::image_ops` when BF16 3-ch).
pub fn tensor_neg1_1_to_rgb_image(ctx: &StepCtx, decoded: &Tensor) -> Result<RgbImage> {
    let (c, h, w) = expect_single_image(decoded, "tensor_neg1_1_to_rgb_image")?;
    if c == 3 && decoded.dtype() == DType::Bf16 {
        let raw = ctx.to_host_bytes(decoded)?;
        let bits: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
        if bits.iter().any(|&b| (b & 0x7f80) == 0x7f80) { return Err(ModelError::Execution("VAE decoded non-finite BF16 pixel".into())); }
        return Ok(RgbImage::new(w, h, bf16_ncthw_to_rgb8(&bits, 1, h, w)?)?);
    }
    let host = ctx.to_host_f32(decoded)?;
    Ok(RgbImage::new(w, h, if c == 3 { f32_chw_to_rgb_u8(&host, w as u32, h as u32)?.0 } else { rgba8_to_rgb8(&f32_chw_to_rgba_u8(&host, 4, w as u32, h as u32)?.0) })?)
}
/// Convert a `[1, 3|4, H, W]` `[-1, 1]` tensor to [`RgbaImage`].
pub fn tensor_neg1_1_to_rgba_image(ctx: &StepCtx, decoded: &Tensor) -> Result<RgbaImage> {
    let (c, h, w) = expect_single_image(decoded, "tensor_neg1_1_to_rgba_image")?;
    Ok(RgbaImage::new(w, h, f32_chw_to_rgba_u8(&ctx.to_host_f32(decoded)?, c, w as u32, h as u32)?.0)?)
}
fn generic_decode_tiled<V: ImageVae + ?Sized>(vae: &V, ctx: &StepCtx, latents: &Tensor, tile: VaeTileConfig) -> Result<Tensor> {
    let [n, _, h_lat, w_lat] = expect_4d(latents, "ImageVae::decode_tiled")?;
    if h_lat <= tile.tile_latent_size && w_lat <= tile.tile_latent_size { return vae.decode(ctx, latents); }
    let (scale, out_c) = (vae.spatial_downsample().max(1), vae.output_channels());
    let (out_h, out_w, ys, xs) = (h_lat * scale, w_lat * scale, compute_tile_ranges(h_lat, tile.tile_latent_size, tile.overlap_latents), compute_tile_ranges(w_lat, tile.tile_latent_size, tile.overlap_latents));
    let (mut acc, mut wsum) = (vec![0.0_f64; n * out_c * out_h * out_w], vec![0.0_f64; out_h * out_w]);
    for (yi, &(y0, y1)) in ys.iter().enumerate() {
        let (tov, bov) = (if yi > 0 { ys[yi - 1].1.saturating_sub(y0) * scale } else { 0 }, if yi + 1 < ys.len() { y1.saturating_sub(ys[yi + 1].0) * scale } else { 0 });
        for (xi, &(x0, x1)) in xs.iter().enumerate() {
            let (lov, rov) = (if xi > 0 { xs[xi - 1].1.saturating_sub(x0) * scale } else { 0 }, if xi + 1 < xs.len() { x1.saturating_sub(xs[xi + 1].0) * scale } else { 0 });
            let (tile_rgb, th, tw) = (ctx.to_host_f32(&vae.decode(ctx, &latents.narrow(2, y0, y1 - y0)?.narrow(3, x0, x1 - x0)?.contiguous(ctx)?)?)?, (y1 - y0) * scale, (x1 - x0) * scale);
            for py in 0..th {
                let wy = centered_linear_ramp_weight(py, th, tov, bov);
                for px in 0..tw {
                    let (wt, gy, gx) = (wy * centered_linear_ramp_weight(px, tw, lov, rov), y0 * scale + py, x0 * scale + px);
                    wsum[gy * out_w + gx] += wt;
                    for bi in 0..n { for ci in 0..out_c { acc[((bi * out_c + ci) * out_h + gy) * out_w + gx] += f64::from(tile_rgb[((bi * out_c + ci) * th + py) * tw + px]) * wt; } }
                }
            }
        }
    }
    upload_matching_dtype(ctx, &(0..acc.len()).map(|i| (acc[i] / wsum[i % (out_h * out_w)]) as f32).collect::<Vec<_>>(), [n, out_c, out_h, out_w], latents.dtype())
}
fn expect_4d(t: &Tensor, label: &str) -> Result<[usize; 4]> { match t.shape() { [n, c, h, w] => Ok([*n, *c, *h, *w]), other => Err(ModelError::InvalidInput(format!("{label} expects 4D [N, C, H, W], got {other:?}"))) } }
fn effective_vram_budget(ctx: &RunCtx<'_>) -> u64 { ctx.step_ctx().vram_budget_bytes().max(ctx.engine().vram_budget_bytes()) }
fn upload_matching_dtype(ctx: &StepCtx, data: &[f32], shape: [usize; 4], dtype: DType) -> Result<Tensor> {
    Ok(match dtype { DType::Bf16 => ctx.from_host_f32_as_bf16(data, shape)?, DType::Fp16 => ctx.from_host_f32_as_fp16(data, shape)?, _ => ctx.from_host_f32(data, shape)? }.with_layout(Layout::Nchw))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctx::LocalRunHarness;
    struct LadderVae { max_elems_ok: usize }
    impl ImageVae for LadderVae {
        fn encode(&self, _ctx: &StepCtx, rgb_nchw: &Tensor) -> Result<Tensor> { Ok(rgb_nchw.clone()) }
        fn decode(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> {
            let [n, _, h, w] = expect_4d(latents, "mock")?;
            if n * h * w > self.max_elems_ok { return Err(strassen::Error::OutOfMemory("mock tile oom".into()).into()); }
            Ok(ctx.from_host_f32(&ctx.to_host_f32(latents)?, [n, 3, h, w])?.with_layout(Layout::Nchw))
        }
        fn latent_channels(&self) -> usize { 3 }
        fn spatial_downsample(&self) -> usize { 1 }
    }
    #[test]
    fn vae_helper_oom_ladder_tiling_bf16_lut_and_preview() {
        let (vae, helper) = (VaeHandle::new(LadderVae { max_elems_ok: 16 }), VaeExecutionHelper::new().with_min_tile_latents(4).with_preview_every(Some(2)));
        assert!(!helper.should_emit_preview(1, 4) && helper.should_emit_preview(2, 4) && helper.should_emit_preview(4, 4));
        assert!(matches!(helper.build_ladder([2, 3, 256, 256], 6 * 1024 * 1024 * 1024, false).first(), Some(VaeTileStep::Tiled(_))));
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();
        let lat = ctx.step_ctx().from_host_f32(&[0.5_f32; 3 * 8 * 8], [1, 3, 8, 8]).unwrap();
        let img = helper.decode_to_rgb_image(&mut ctx, &vae, &lat).unwrap();
        assert_eq!((img.width, img.height), (8, 8));
        assert!(img.data.iter().all(|&b| (b as i32 - 191).abs() <= 1));
        let prev = helper.decode_preview(&mut ctx, &vae, &lat, 2, 4).unwrap();
        assert_eq!((prev.step, prev.total_steps, prev.width, prev.height), (2, 4, 8, 8));
        let bf16 = ctx.step_ctx().from_host_f32_as_bf16(&[-1.0_f32; 3 * 2 * 2], [1, 3, 2, 2]).unwrap();
        assert!(tensor_neg1_1_to_rgb_image(ctx.step_ctx(), &bf16).unwrap().data.iter().all(|&b| b == 0));
    }
}
