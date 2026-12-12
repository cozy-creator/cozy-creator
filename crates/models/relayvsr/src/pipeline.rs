//! End-to-end streaming RelayVSR video super-resolution pipeline (`1080p` / `1440p` / `2160p`).
//!
//! Mirrors `packages/relayvsr/relayvsr/{__init__,model}.py`:
//! - Edge-replicate pads each low-resolution RGB8 frame to a multiple of [`FRAME_STRIDE`] (`8`),
//! - Generates one `WanVSR` keyframe latent every `window_size - 1` frames (`window_size = 16`
//!   default) while updating the 4-keyframe unrotated [`KvRingCache`],
//! - Primes each endpoint keyframe latent through [`FlashVsr::condition`],
//! - Streams every frame in the window through [`FlashVsr::decode`] with 1-frame [`FlashHistory`]
//!   (re-decoding each subsequent window's start frame solely to seed `FlashHistory` without
//!   duplicating it in the output stream),
//! - Crops 4× output back to source extent, scales (`area` downscale or `bicubic` upscale) to
//!   `fitted`, and centers onto the target `canvas` (`1080p` / `1440p` / `2160p`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strassen::v1::ctx::StepCtx;
use strassen::v1::nn;
use strassen::v1::tensor::{DType, Layout, Tensor};
use strassen::v1::weights::WeightLoader;
use strassen::{Error, Result};

use crate::attention::{persist_tensor, upload_f32_in_dtype};
use crate::config::{FRAME_STRIDE, RelayVsrConfig};
use crate::flash_vsr::{FlashCondition, FlashConditionCache, FlashDecodeCache, FlashVsr};
use crate::wan_vsr::{KvRingCache, WanKeyframeCache, WanVsr};

/// Minimum allowed streaming window size (`window_size >= 2`).
pub const MIN_WINDOW_SIZE: usize = 2;

/// Maximum allowed streaming window size (`window_size <= 64`).
pub const MAX_WINDOW_SIZE: usize = 64;

/// Default streaming window size (`16`, i.e. a keyframe every `15` frames).
pub const DEFAULT_WINDOW_SIZE: usize = 16;

/// Target output resolution preset matching `relayvsr::Resolution`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Resolution {
    /// `1920 × 1080` (`1080p`).
    #[serde(rename = "1080p")]
    Hd1080p,
    /// `2560 × 1440` (`1440p`).
    #[serde(rename = "1440p")]
    Qhd1440p,
    /// `3840 × 2160` (`2160p`).
    #[serde(rename = "2160p")]
    Uhd2160p,
}

impl Resolution {
    /// Convert to the shared [`strassen_media::ResolutionTier`].
    #[inline]
    pub const fn to_tier(self) -> strassen_media::ResolutionTier {
        match self {
            Self::Hd1080p => strassen_media::ResolutionTier::R1080p,
            Self::Qhd1440p => strassen_media::ResolutionTier::R1440p,
            Self::Uhd2160p => strassen_media::ResolutionTier::R2160p,
        }
    }

    /// Vertical canvas height in pixels (`1080`, `1440`, or `2160`).
    #[inline]
    pub const fn edge(self) -> usize {
        self.canvas_size().1
    }

    /// 16:9 canvas `(width, height)` in pixels.
    #[inline]
    pub const fn canvas_size(self) -> (usize, usize) {
        self.to_tier().canvas()
    }

    /// Canonical label (`"1080p"`, `"1440p"`, `"2160p"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hd1080p => "1080p",
            Self::Qhd1440p => "1440p",
            Self::Uhd2160p => "2160p",
        }
    }
}

/// Optional letterbox aspect ratio canvas (`16:9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AspectRatio {
    #[serde(rename = "16:9")]
    Ratio16x9,
}

/// Options controlling streaming RelayVSR upscaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpscaleOptions {
    /// Target output resolution (`1080p`, `1440p`, or `2160p`).
    pub resolution: Resolution,
    /// Optional 16:9 letterbox canvas; `None` preserves source aspect ratio.
    pub aspect_ratio: Option<AspectRatio>,
    /// Keyframe stride + 1 (`2..=64`, default `16`).
    pub window_size: usize,
    /// Deterministic PRNG seed for `WanVSR` keyframe noise (default `42`).
    pub seed: u64,
}

impl Default for UpscaleOptions {
    fn default() -> Self {
        Self {
            resolution: Resolution::Hd1080p,
            aspect_ratio: None,
            window_size: DEFAULT_WINDOW_SIZE,
            seed: 42,
        }
    }
}

impl UpscaleOptions {
    /// Validate options upfront.
    pub fn validate(&self) -> Result<()> {
        if self.window_size < MIN_WINDOW_SIZE || self.window_size > MAX_WINDOW_SIZE {
            return Err(Error::Config(format!(
                "UpscaleOptions window_size {} must be in {MIN_WINDOW_SIZE}..={MAX_WINDOW_SIZE}",
                self.window_size
            )));
        }
        Ok(())
    }
}

/// Packed 8-bit RGB video frame (`height * width * 3` bytes, row-major HWC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl RgbFrame {
    /// Construct a validated packed RGB8 frame (delegating validation to [`strassen_media::RgbImage`]).
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        let img = strassen_media::RgbImage::new(width, height, rgb)
            .map_err(|e| Error::Config(e.to_string()))?;
        Ok(Self {
            width: img.width,
            height: img.height,
            rgb: img.data,
        })
    }
}

/// Result of end-to-end [`RelayVsrPipeline::upscale_rgb_frames`].
#[derive(Debug, Clone)]
pub struct UpscaleResult {
    pub frames: Vec<RgbFrame>,
    pub warnings: Vec<String>,
    pub keyframes_generated: usize,
}

/// Compute `(fitted, canvas)` output dimensions `(width, height)` for a source frame fitted into
/// `resolution`'s 16:9 canvas (matching `relayvsr::__init__::output_sizes`).
pub fn output_sizes(
    width: usize,
    height: usize,
    resolution: Resolution,
    aspect_ratio: Option<AspectRatio>,
) -> Result<((usize, usize), (usize, usize))> {
    if width == 0 || height == 0 {
        return Err(Error::Config(format!(
            "output_sizes requires positive dimensions, got ({width}, {height})"
        )));
    }
    let canvas = resolution.canvas_size();
    let scale = (canvas.0 as f64 / width as f64).min(canvas.1 as f64 / height as f64);
    let fit_w = (2 * ((width as f64 * scale / 2.0).round() as usize)).max(2);
    let fit_h = (2 * ((height as f64 * scale / 2.0).round() as usize)).max(2);
    let fitted = (fit_w, fit_h);
    let enc_canvas = match aspect_ratio {
        None => fitted,
        Some(AspectRatio::Ratio16x9) => canvas,
    };
    Ok((fitted, enc_canvas))
}

/// Edge-replicate pad an [`RgbFrame`] to multiples of [`FRAME_STRIDE`] (`8`) and normalize into
/// `[1, 3, h_pad, w_pad]` in `[-1.0, 1.0]` (`x / 127.5 - 1.0`).
pub fn frame_rgb8_to_padded_tensor(
    ctx: &StepCtx,
    frame: &RgbFrame,
    dtype: DType,
) -> Result<Tensor> {
    let w = frame.width;
    let h = frame.height;
    if w == 0 || h == 0 {
        return Err(Error::Config(format!(
            "frame_rgb8_to_padded_tensor requires positive dimensions, got ({w}, {h})"
        )));
    }
    let expected_rgb = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor rgb byte length overflow".into()))?;
    if frame.rgb.len() != expected_rgb {
        return Err(Error::Config(format!(
            "frame_rgb8_to_padded_tensor rgb length {} != expected {expected_rgb} for {w}x{h}x3",
            frame.rgb.len()
        )));
    }
    let pad_w = (FRAME_STRIDE - (w % FRAME_STRIDE)) % FRAME_STRIDE;
    let pad_h = (FRAME_STRIDE - (h % FRAME_STRIDE)) % FRAME_STRIDE;
    let out_w = w
        .checked_add(pad_w)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor width overflow".into()))?;
    let out_h = h
        .checked_add(pad_h)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor height overflow".into()))?;
    let plane = out_h
        .checked_mul(out_w)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor area overflow".into()))?;
    let total = plane
        .checked_mul(3)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor numel overflow".into()))?;

    let mut data = vec![0.0f32; total];
    for y in 0..out_h {
        let sy = y.min(h - 1);
        for x in 0..out_w {
            let sx = x.min(w - 1);
            let src_idx = (sy * w + sx) * 3;
            let dst_off = y * out_w + x;
            for c in 0..3 {
                data[c * plane + dst_off] = (frame.rgb[src_idx + c] as f32) / 127.5 - 1.0;
            }
        }
    }
    Ok(upload_f32_in_dtype(ctx, &data, &[1, 3, out_h, out_w], dtype)?.with_layout(Layout::Nchw))
}

/// 2D bilinear interpolation (`F.interpolate(..., mode="bilinear", align_corners=False)`)
/// over 4D NCHW `[B, C, H_in, W_in] -> [B, C, out_h, out_w]`.
///
/// Executes natively on GPU (`nn::interpolate_2d_bilinear`, zero D2H/H2D round-trip) and CPU.
pub fn bilinear_upsample_2d(
    ctx: &StepCtx,
    x: &Tensor,
    out_h: usize,
    out_w: usize,
) -> Result<Tensor> {
    nn::interpolate_2d_bilinear(ctx, x, out_h, out_w, false)
}

#[inline]
fn bicubic_keys_weight_f32(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 1.0 {
        ((1.25 * ax - 2.25) * ax) * ax + 1.0
    } else if ax < 2.0 {
        ((-0.75 * ax + 3.75) * ax - 6.0) * ax + 3.0
    } else {
        0.0
    }
}

/// Rayon-parallelized separable f32 bicubic resize (`align_corners = false`, Keys `a = -0.75`,
/// matching PyTorch `F.interpolate(..., mode="bicubic", align_corners=False)`).
fn resize_bicubic_chw_f32_par(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    let build_taps = |in_len: usize, out_len: usize| -> Vec<([usize; 4], [f32; 4])> {
        let max_i = (in_len - 1) as isize;
        (0..out_len)
            .map(|o| {
                let s = ((o as f32) + 0.5) * (in_len as f32) / (out_len as f32) - 0.5;
                let base = s.floor() as isize;
                let t = s - (base as f32);
                let idx = [
                    (base - 1).clamp(0, max_i) as usize,
                    base.clamp(0, max_i) as usize,
                    (base + 1).clamp(0, max_i) as usize,
                    (base + 2).clamp(0, max_i) as usize,
                ];
                let w = [
                    bicubic_keys_weight_f32(t + 1.0),
                    bicubic_keys_weight_f32(t),
                    bicubic_keys_weight_f32(1.0 - t),
                    bicubic_keys_weight_f32(2.0 - t),
                ];
                (idx, w)
            })
            .collect()
    };
    let x_taps = build_taps(in_w, out_w);
    let y_taps = build_taps(in_h, out_h);

    let in_plane = in_h * in_w;
    let tmp_plane = in_h * out_w;
    let mut tmp = vec![0.0f32; channels * tmp_plane];
    tmp.par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(global_row, dst_row)| {
            let c = global_row / in_h;
            let y = global_row % in_h;
            let src_row = &src[c * in_plane + y * in_w..c * in_plane + (y + 1) * in_w];
            for (ox, slot) in dst_row.iter_mut().enumerate() {
                let (ix, wx) = x_taps[ox];
                *slot = src_row[ix[0]] * wx[0]
                    + src_row[ix[1]] * wx[1]
                    + src_row[ix[2]] * wx[2]
                    + src_row[ix[3]] * wx[3];
            }
        });

    let out_plane = out_h * out_w;
    let mut out = vec![0.0f32; channels * out_plane];
    out.par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(global_row, dst_row)| {
            let c = global_row / out_h;
            let oy = global_row % out_h;
            let (iy, wy) = y_taps[oy];
            let base = c * tmp_plane;
            let r0 = &tmp[base + iy[0] * out_w..base + (iy[0] + 1) * out_w];
            let r1 = &tmp[base + iy[1] * out_w..base + (iy[1] + 1) * out_w];
            let r2 = &tmp[base + iy[2] * out_w..base + (iy[2] + 1) * out_w];
            let r3 = &tmp[base + iy[3] * out_w..base + (iy[3] + 1) * out_w];
            for (ox, slot) in dst_row.iter_mut().enumerate() {
                *slot = r0[ox] * wy[0] + r1[ox] * wy[1] + r2[ox] * wy[2] + r3[ox] * wy[3];
            }
        });
    out
}

/// Crop a padded 4× frame `[1, 3, H_4x_pad, W_4x_pad]` in `[-1, 1]` to `4 × (src_height, src_width)`,
/// scale to `fitted` (`area` if downscaling, `bicubic` if upscaling), quantize to RGB8, and center
/// on a black `canvas` (matching `relayvsr::__init__::finish`).
pub fn finish_frame_to_rgb8(
    ctx: &StepCtx,
    upscaled_4x: &Tensor,
    src_width: usize,
    src_height: usize,
    fitted: (usize, usize),
    canvas: (usize, usize),
) -> Result<RgbFrame> {
    upscaled_4x.validate_live()?;
    if upscaled_4x.ndim() != 4 || upscaled_4x.dim(0)? != 1 || upscaled_4x.dim(1)? != 3 {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 expects [1, 3, H, W], got {:?}",
            upscaled_4x.shape()
        )));
    }
    let crop_h = src_height
        .checked_mul(4)
        .ok_or_else(|| Error::Config("finish_frame_to_rgb8 crop_h overflow".into()))?;
    let crop_w = src_width
        .checked_mul(4)
        .ok_or_else(|| Error::Config("finish_frame_to_rgb8 crop_w overflow".into()))?;
    if crop_h == 0 || crop_w == 0 {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 requires non-zero source dimensions, got ({src_height}, {src_width})"
        )));
    }
    if upscaled_4x.dim(2)? < crop_h || upscaled_4x.dim(3)? < crop_w {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 tensor {:?} smaller than 4x source ({crop_h}, {crop_w})",
            upscaled_4x.shape()
        )));
    }
    if fitted.0 == 0 || fitted.1 == 0 || canvas.0 < fitted.0 || canvas.1 < fitted.1 {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 invalid fitted={fitted:?} / canvas={canvas:?}"
        )));
    }

    let cropped = nn::contiguous(
        ctx,
        &upscaled_4x.narrow(2, 0, crop_h)?.narrow(3, 0, crop_w)?,
    )?;

    let (fit_w, fit_h) = fitted;
    let fitted_f32 = if (crop_w, crop_h) == fitted {
        ctx.to_host_f32(&cropped)?
    } else if fit_w < crop_w {
        let crop_f32 = ctx.to_host_f32(&cropped)?;
        strassen_media::resize::resize_area_chw_f32(&crop_f32, 3, crop_h, crop_w, fit_h, fit_w)
            .map_err(|e| Error::Config(e.to_string()))?
    } else if ctx.engine().is_cuda()
        && crop_w.saturating_mul(fit_w) <= 16_000_000
        && crop_h.saturating_mul(fit_h) <= 16_000_000
    {
        // Fast GPU separable Keys bicubic (cached 1D weight matrices + cuBLASLt linear_f32)
        // followed by a single D2H transfer (exact Keys a = -0.75 parity with host bicubic).
        ctx.scope(|s| {
            let resized = nn::interpolate_2d_bicubic(s, &cropped, fit_h, fit_w, false)?;
            s.to_host_f32(&resized)
        })?
    } else {
        // Host Rayon-parallelized separable f32 bicubic fallback (CPU or >16M weight matrix).
        let crop_f32 = ctx.to_host_f32(&cropped)?;
        resize_bicubic_chw_f32_par(&crop_f32, 3, crop_h, crop_w, fit_h, fit_w)
    };

    let mut rgb = vec![0u8; canvas.0 * canvas.1 * 3];
    let left = (canvas.0 - fit_w) / 2;
    let top = (canvas.1 - fit_h) / 2;
    let plane = fit_h * fit_w;
    let canvas_w = canvas.0;
    let row_bytes = canvas_w * 3;
    let r_plane = &fitted_f32[0..plane];
    let g_plane = &fitted_f32[plane..2 * plane];
    let b_plane = &fitted_f32[2 * plane..3 * plane];
    rgb[top * row_bytes..(top + fit_h) * row_bytes]
        .par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = y * fit_w;
            let dst_slice = &mut dst_row[left * 3..(left + fit_w) * 3];
            for x in 0..fit_w {
                let s = src_row + x;
                let d = x * 3;
                dst_slice[d] = ((r_plane[s] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                dst_slice[d + 1] = ((g_plane[s] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                dst_slice[d + 2] = ((b_plane[s] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            }
        });
    RgbFrame::new(canvas.0, canvas.1, rgb)
}

/// Deterministic zero-dependency Gaussian PRNG (`SplitMix64` + Box-Muller) for keyframe noise.
pub use strassen_components::fixture::DeterministicNormalRng as DeterministicNoiseRng;

/// End-to-end streaming RelayVSR video super-resolution pipeline (`WanVSR` -> `FlashVSR`).
///
/// Retains reusable fixed-VA persistent caches (`FlashDecodeCache`, `FlashConditionCache`,
/// `WanKeyframeCache`) across warm invokes so CUDA graphs, static prompt KVs, and staging
/// buffers survive across requests and release cleanly via [`Self::clear_ephemera`].
///
/// Field declaration order is safety-critical: cached `StepGraph` owners drop BEFORE `wan`/`flash`
/// weights and any owning `Engine`.
#[derive(Debug)]
pub struct RelayVsrPipeline {
    decode_cache: Option<FlashDecodeCache>,
    condition_cache: Option<FlashConditionCache>,
    wan_cache: Option<WanKeyframeCache>,
    pub wan: WanVsr,
    pub flash: FlashVsr,
    pub dtype: DType,
}

fn validate_pipeline_dtype(dtype: DType) -> Result<()> {
    if !matches!(dtype, DType::F32 | DType::Bf16) {
        return Err(Error::Config(format!(
            "RelayVsrPipeline only supports DType::F32 or DType::Bf16, got {dtype}"
        )));
    }
    Ok(())
}

impl RelayVsrPipeline {
    /// Load both `WanVSR` (834 tensors) and `FlashVSR` (200 tensors) through `WeightLoader`s.
    pub fn load(
        wan_loader: &WeightLoader,
        flash_loader: &WeightLoader,
        config: &RelayVsrConfig,
        dtype: DType,
    ) -> Result<Self> {
        validate_pipeline_dtype(dtype)?;
        config.validate()?;
        let wan = WanVsr::load(wan_loader, &config.wan)?;
        let flash = FlashVsr::load(flash_loader, &config.flash)?;
        Ok(Self {
            decode_cache: None,
            condition_cache: None,
            wan_cache: None,
            wan,
            flash,
            dtype,
        })
    }

    /// Construct from already-loaded [`WanVsr`] and [`FlashVsr`] modules.
    pub fn from_modules(wan: WanVsr, flash: FlashVsr, dtype: DType) -> Result<Self> {
        validate_pipeline_dtype(dtype)?;
        if wan.config.out_channels != flash.config.condition_channels {
            return Err(Error::Config(format!(
                "RelayVsrPipeline mismatch: wan.out_channels ({}) != flash.condition_channels ({})",
                wan.config.out_channels, flash.config.condition_channels
            )));
        }
        Ok(Self {
            decode_cache: None,
            condition_cache: None,
            wan_cache: None,
            wan,
            flash,
            dtype,
        })
    }

    /// Release all cached persistent GPU staging buffers and captured `StepGraph`s
    /// (`FlashDecodeCache`, `FlashConditionCache`, `WanKeyframeCache`) cleanly on VRAM pressure
    /// or warm-runner eviction.
    pub fn clear_ephemera(&mut self) {
        if let Some(ref mut c) = self.decode_cache {
            c.clear();
        }
        self.decode_cache = None;
        if let Some(ref mut c) = self.condition_cache {
            c.clear();
        }
        self.condition_cache = None;
        if let Some(ref mut c) = self.wan_cache {
            c.clear();
        }
        self.wan_cache = None;
    }

    /// True when any persistent warm streaming cache (`decode` / `condition` / `wan`) is populated.
    #[inline]
    pub fn has_warm_caches(&self) -> bool {
        self.decode_cache.as_ref().is_some_and(|c| !c.is_empty())
            || self.condition_cache.as_ref().is_some_and(|c| !c.is_empty())
            || self.wan_cache.as_ref().is_some_and(|c| !c.is_empty())
    }

    /// Generate and prime one keyframe condition from a padded LR frame `[1, 3, h_pad, w_pad]`:
    /// `bilinear_4x` -> `WanVSR::keyframe` (updating `ring`) -> `FlashVSR::condition`.
    pub fn make_keyframe_condition(
        &mut self,
        ctx: &mut StepCtx,
        padded_frame: &Tensor,
        ring: &mut KvRingCache,
        rng: &mut DeterministicNoiseRng,
    ) -> Result<FlashCondition> {
        padded_frame.validate_live()?;
        let (b, _, h, w) = (
            padded_frame.dim(0)?,
            padded_frame.dim(1)?,
            padded_frame.dim(2)?,
            padded_frame.dim(3)?,
        );
        let h4 = h
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x height overflow".into()))?;
        let w4 = w
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x width overflow".into()))?;
        let lh = h4 / 16;
        let lw = w4 / 16;
        let noise_numel = b
            .checked_mul(self.wan.config.in_channels)
            .and_then(|v| v.checked_mul(lh))
            .and_then(|v| v.checked_mul(lw))
            .ok_or_else(|| Error::Config("RelayVsrPipeline noise numel overflow".into()))?;
        let noise_vals = rng.next_gaussian_vec(noise_numel);

        let latent = ctx.scope_mut(|s| {
            let frame_cast = nn::to_dtype(s, padded_frame, self.dtype)?;
            let upsampled_4x = bilinear_upsample_2d(s, &frame_cast, h4, w4)?;
            let noise = upload_f32_in_dtype(
                s,
                &noise_vals,
                &[b, self.wan.config.in_channels, lh, lw],
                self.dtype,
            )?;
            let key_latent = self.wan.keyframe(s, &upsampled_4x, &noise, ring)?;
            persist_tensor(s, &key_latent)
        })?;
        self.flash.condition(ctx, &latent)
    }

    /// Cached streaming variant of [`Self::make_keyframe_condition`] using persistent
    /// [`WanKeyframeCache`] and [`FlashConditionCache`] (`StepGraph` capture/replay across
    /// keyframes and warm requests).
    fn make_keyframe_condition_cached(
        &mut self,
        ctx: &mut StepCtx,
        padded_frame: &Tensor,
        rng: &mut DeterministicNoiseRng,
        wan_cache: &mut WanKeyframeCache,
        condition_cache: &mut FlashConditionCache,
    ) -> Result<FlashCondition> {
        padded_frame.validate_live()?;
        let (b, _, h, w) = (
            padded_frame.dim(0)?,
            padded_frame.dim(1)?,
            padded_frame.dim(2)?,
            padded_frame.dim(3)?,
        );
        let h4 = h
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x height overflow".into()))?;
        let w4 = w
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x width overflow".into()))?;
        let lh = h4 / 16;
        let lw = w4 / 16;
        let noise_numel = b
            .checked_mul(self.wan.config.in_channels)
            .and_then(|v| v.checked_mul(lh))
            .and_then(|v| v.checked_mul(lw))
            .ok_or_else(|| Error::Config("RelayVsrPipeline noise numel overflow".into()))?;
        let noise_vals = rng.next_gaussian_vec(noise_numel);

        let latent = ctx.scope_mut(|s| {
            let frame_cast = nn::to_dtype(s, padded_frame, self.dtype)?;
            let upsampled_4x = bilinear_upsample_2d(s, &frame_cast, h4, w4)?;
            let noise = upload_f32_in_dtype(
                s,
                &noise_vals,
                &[b, self.wan.config.in_channels, lh, lw],
                self.dtype,
            )?;
            let key_latent = self.wan.keyframe_cached(s, &upsampled_4x, &noise, wan_cache)?;
            persist_tensor(s, &key_latent)
        })?;
        self.flash.condition_cached(ctx, &latent, condition_cache)
    }

    /// Stream an ordered sequence of already-padded `[1, 3, h_pad, w_pad]` frames (`h_pad, w_pad`
    /// multiples of `FRAME_STRIDE = 8`) through `WanVSR` (`KvRingCache`) and `FlashVSR`
    /// (`FlashHistory`), returning one persistent 4× upscaled tensor `[1, 3, 4*h_pad, 4*w_pad]`
    /// per input frame plus the number of keyframes generated.
    pub fn upscale_padded_tensors(
        &mut self,
        ctx: &mut StepCtx,
        frames: &[Tensor],
        options: &UpscaleOptions,
    ) -> Result<(Vec<Tensor>, usize)> {
        options.validate()?;
        if frames.is_empty() {
            return Ok((Vec::new(), 0));
        }

        let mut outputs: Vec<Tensor> = Vec::with_capacity(frames.len());
        let target_dtype = self.dtype;
        let keyframes_generated = self.stream_windows(
            ctx,
            frames.len(),
            options,
            |s, idx| {
                let cast = nn::to_dtype(s, &frames[idx], target_dtype)?;
                persist_tensor(s, &cast)
            },
            |s, upscaled| {
                outputs.push(persist_tensor(s, upscaled)?);
                Ok(())
            },
        )?;
        Ok((outputs, keyframes_generated))
    }

    /// Shared streaming window state machine: holds at most `O(window_size)` persistent padded LR
    /// frames in flight, generates one `WanVSR` keyframe every `window_size - 1` frames, and
    /// invokes `emit` inline on each decoded 4× frame inside a bounded scratch scope.
    fn stream_windows<LoadFn, EmitFn>(
        &mut self,
        ctx: &mut StepCtx,
        frame_count: usize,
        options: &UpscaleOptions,
        mut load_padded: LoadFn,
        mut emit: EmitFn,
    ) -> Result<usize>
    where
        LoadFn: FnMut(&StepCtx, usize) -> Result<Tensor>,
        EmitFn: FnMut(&StepCtx, &Tensor) -> Result<()>,
    {
        if frame_count == 0 {
            return Ok(0);
        }

        let mut rng = DeterministicNoiseRng::new(options.seed);
        let use_graphs = ctx.engine().is_cuda();
        let mut decode_cache = self
            .decode_cache
            .take()
            .unwrap_or_else(|| FlashDecodeCache::new(use_graphs));
        let mut condition_cache = self
            .condition_cache
            .take()
            .unwrap_or_else(|| FlashConditionCache::new(use_graphs));
        let mut wan_cache = match self.wan_cache.take() {
            Some(mut c) => {
                c.reset_stream();
                c
            }
            None => WanKeyframeCache::new(self.wan.config.ring_keyframes, use_graphs)?,
        };

        let _plan_guard = ctx.engine().denoise_plan_guard();
        let result = (|| -> Result<usize> {
            let mut keyframes_generated = 0usize;

            ctx.check_cancelled()?;
            let mut start_frame = ctx.scope(|s| load_padded(s, 0))?;
            let mut start_cond = self.make_keyframe_condition_cached(
                ctx,
                &start_frame,
                &mut rng,
                &mut wan_cache,
                &mut condition_cache,
            )?;
            keyframes_generated += 1;

            let stride = options.window_size - 1;
            let mut pending: Vec<Tensor> = Vec::with_capacity(stride);
            let mut is_first_window = true;

            for idx in 1..frame_count {
                ctx.check_cancelled()?;
                pending.push(ctx.scope(|s| load_padded(s, idx))?);
                if pending.len() == stride {
                    let end_cond = self.make_keyframe_condition_cached(
                        ctx,
                        pending.last().expect("non-empty pending"),
                        &mut rng,
                        &mut wan_cache,
                        &mut condition_cache,
                    )?;
                    keyframes_generated += 1;
                    self.decode_window_inline(
                        ctx,
                        &start_frame,
                        &pending,
                        &start_cond,
                        &end_cond,
                        is_first_window,
                        &mut decode_cache,
                        &mut emit,
                    )?;
                    is_first_window = false;
                    start_frame = pending.pop().expect("non-empty pending");
                    start_cond = end_cond;
                    pending.clear();
                }
            }

            if !pending.is_empty() || is_first_window {
                let end_cond = if let Some(last) = pending.last() {
                    keyframes_generated += 1;
                    self.make_keyframe_condition_cached(
                        ctx,
                        last,
                        &mut rng,
                        &mut wan_cache,
                        &mut condition_cache,
                    )?
                } else {
                    start_cond.clone()
                };
                self.decode_window_inline(
                    ctx,
                    &start_frame,
                    &pending,
                    &start_cond,
                    &end_cond,
                    is_first_window,
                    &mut decode_cache,
                    &mut emit,
                )?;
            }

            Ok(keyframes_generated)
        })();

        // Persist warm caches back onto `self` on success (or drop cleanly on error).
        if result.is_ok() {
            self.decode_cache = Some(decode_cache);
            self.condition_cache = Some(condition_cache);
            self.wan_cache = Some(wan_cache);
        } else {
            if ctx.engine().is_cuda() {
                let _ = ctx.engine().sync_compute();
            }
            decode_cache.clear();
            condition_cache.clear();
            wan_cache.clear();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_window_inline<EmitFn>(
        &mut self,
        ctx: &mut StepCtx,
        start_frame: &Tensor,
        pending: &[Tensor],
        start_cond: &FlashCondition,
        end_cond: &FlashCondition,
        is_first_window: bool,
        decode_cache: &mut FlashDecodeCache,
        emit: &mut EmitFn,
    ) -> Result<()>
    where
        EmitFn: FnMut(&StepCtx, &Tensor) -> Result<()>,
    {
        let mut hist_frames = 0usize;
        let mut prev_key = None;
        let total_in_window = 1 + pending.len();
        for offset in 0..total_in_window {
            ctx.check_cancelled()?;
            let frame = if offset == 0 {
                start_frame
            } else {
                &pending[offset - 1]
            };
            let (next_hist, next_key) = ctx.scope_mut(|s| {
                let (up, nh, key) = self.flash.decode_cached(
                    s,
                    frame,
                    start_cond,
                    end_cond,
                    hist_frames,
                    prev_key,
                    decode_cache,
                )?;
                if !(offset == 0 && !is_first_window) {
                    emit(s, &up)?;
                }
                Ok((nh, key))
            })?;
            hist_frames = next_hist;
            prev_key = Some(next_key);
        }
        Ok(())
    }

    /// End-to-end RGB8 streaming video super-resolution (`1080p` / `1440p` / `2160p`), matching
    /// `relayvsr::__init__::upscale` (including resolution bypass warning when already large enough)
    /// while finishing each frame inline per window so persistent device memory stays `O(window_size)`.
    pub fn upscale_rgb_frames(
        &mut self,
        ctx: &mut StepCtx,
        frames: &[RgbFrame],
        options: &UpscaleOptions,
    ) -> Result<UpscaleResult> {
        options.validate()?;
        if frames.is_empty() {
            return Ok(UpscaleResult {
                frames: Vec::new(),
                warnings: Vec::new(),
                keyframes_generated: 0,
            });
        }
        let src_w = frames[0].width;
        let src_h = frames[0].height;
        if src_w == 0 || src_h == 0 {
            return Err(Error::Config(format!(
                "upscale_rgb_frames requires positive frame dimensions, got ({src_w}, {src_h})"
            )));
        }
        let expected_rgb = src_w
            .checked_mul(src_h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::Config("upscale_rgb_frames rgb byte length overflow".into()))?;
        for (idx, f) in frames.iter().enumerate() {
            if f.width != src_w || f.height != src_h {
                return Err(Error::Config(format!(
                    "upscale_rgb_frames frame {idx} size ({}, {}) != first frame ({src_w}, {src_h})",
                    f.width, f.height
                )));
            }
            if f.rgb.len() != expected_rgb {
                return Err(Error::Config(format!(
                    "upscale_rgb_frames frame {idx} rgb length {} != expected {expected_rgb}",
                    f.rgb.len()
                )));
            }
        }

        let (fitted, canvas) = output_sizes(src_w, src_h, options.resolution, options.aspect_ratio)?;
        if fitted.0 <= src_w && canvas == fitted {
            return Ok(UpscaleResult {
                frames: frames.to_vec(),
                warnings: vec![format!(
                    "this video is {src_w}x{src_h}, already {}: it comes back as it is",
                    options.resolution.as_str()
                )],
                keyframes_generated: 0,
            });
        }

        let mut finished: Vec<RgbFrame> = Vec::with_capacity(frames.len());
        let target_dtype = self.dtype;
        let keyframes_generated = self.stream_windows(
            ctx,
            frames.len(),
            options,
            |s, idx| {
                let padded = frame_rgb8_to_padded_tensor(s, &frames[idx], target_dtype)?;
                persist_tensor(s, &padded)
            },
            |s, upscaled_4x| {
                let rgb = finish_frame_to_rgb8(s, upscaled_4x, src_w, src_h, fitted, canvas)?;
                finished.push(rgb);
                Ok(())
            },
        )?;

        Ok(UpscaleResult {
            frames: finished,
            warnings: Vec::new(),
            keyframes_generated,
        })
    }
}
