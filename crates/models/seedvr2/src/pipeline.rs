//! End-to-end SeedVR2 7B restoration & streaming video/image upscaling pipeline on
//! `strassen::prelude::Request<'r>`.

use rayon::prelude::*;
use strassen::prelude::*;
use strassen::toolkit::noise::Noise;
use strassen::{Error, Result};

#[inline]
fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * ax;
        (px.sin() / px) * ((px / 3.0).sin() / (px / 3.0))
    }
}

fn lanczos_taps(src_len: usize, dst_len: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = src_len as f64 / dst_len as f64;
    let filter_scale = scale.max(1.0);
    let support = 3.0 * filter_scale;
    (0..dst_len)
        .map(|dst| {
            let center = (dst as f64 + 0.5) * scale - 0.5;
            let lo = (center - support).floor().max(0.0) as isize;
            let hi = (center + support).ceil().min((src_len - 1) as f64) as isize;
            let mut weights = Vec::with_capacity((hi - lo + 1).max(1) as usize);
            let mut sum = 0.0_f64;
            for i in lo..=hi {
                let w = lanczos3((i as f64 - center) / filter_scale);
                weights.push(w);
                sum += w;
            }
            if sum.abs() > 1e-12 {
                for w in &mut weights {
                    *w /= sum;
                }
            }
            (lo as usize, weights)
        })
        .collect()
}

/// Separable Lanczos-3 resizer for packed interleaved channels (`C = 1` alpha or `C = 3` RGB).
pub fn resize_lanczos3_interleaved(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Result<Vec<u8>> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || channels == 0 {
        return Err(Error::Config("resize_lanczos3 requires positive dimensions".into()));
    }
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|n| n.checked_mul(channels))
        .ok_or_else(|| Error::Config("resize_lanczos3 input size overflow".into()))?;
    if src.len() != expected {
        return Err(Error::Config(format!(
            "resize_lanczos3 input len {} != expected {expected} ({src_w}x{src_h}x{channels})",
            src.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }
    let xtaps = lanczos_taps(src_w, dst_w);
    let ytaps = lanczos_taps(src_h, dst_h);

    // Horizontal pass: [src_h, src_w, C] -> [src_h, dst_w, C] f32.
    let mut tmp = vec![0.0_f32; src_h * dst_w * channels];
    tmp.par_chunks_mut(dst_w * channels)
        .enumerate()
        .for_each(|(y, row_out)| {
            let src_row = &src[y * src_w * channels..(y + 1) * src_w * channels];
            for (x, (lo, ws)) in xtaps.iter().enumerate() {
                for c in 0..channels {
                    let mut acc = 0.0_f64;
                    for (k, &w) in ws.iter().enumerate() {
                        acc += f64::from(src_row[(lo + k) * channels + c]) * w;
                    }
                    row_out[x * channels + c] = acc as f32;
                }
            }
        });

    // Vertical pass: [src_h, dst_w, C] -> [dst_h, dst_w, C] u8.
    let mut out = vec![0u8; dst_h * dst_w * channels];
    out.par_chunks_mut(dst_w * channels)
        .enumerate()
        .for_each(|(y, row_out)| {
            let (lo, ws) = &ytaps[y];
            for x in 0..dst_w {
                for c in 0..channels {
                    let mut acc = 0.0_f64;
                    for (k, &w) in ws.iter().enumerate() {
                        acc += f64::from(tmp[(lo + k) * dst_w * channels + x * channels + c]) * w;
                    }
                    row_out[x * channels + c] = acc.round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    Ok(out)
}

use crate::color::{ColorCorrection, correct_frame_chw};
use crate::config::SeedVr2Config;
use crate::dit::{
    DitStaticState, dit_denoise_latent, dit_precompute_static, timestep_transform_latent_noise,
};
use crate::vae::{vae_decode_video, vae_encode_video};

/// Standard SeedVR2 target resolutions (`1080p`, `1440p`, `2160p`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Resolution {
    Hd1080p,
    Qhd1440p,
    Uhd2160p,
}

impl Resolution {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hd1080p => "1080p",
            Self::Qhd1440p => "1440p",
            Self::Uhd2160p => "2160p",
        }
    }

    pub fn edge(self) -> usize {
        match self {
            Self::Hd1080p => 1080,
            Self::Qhd1440p => 1440,
            Self::Uhd2160p => 2160,
        }
    }

    pub fn canvas_size(self) -> (usize, usize) {
        let e = self.edge();
        (e * 16 / 9, e)
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1080p" => Some(Self::Hd1080p),
            "1440p" => Some(Self::Qhd1440p),
            "2160p" => Some(Self::Uhd2160p),
            _ => None,
        }
    }
}

/// Optional target video canvas aspect ratio (`None` preserves source aspect ratio).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AspectRatio {
    Ratio16x9,
    Custom(u32, u32),
}

/// Packed RGB8 frame (`[H, W, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        let expect = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::Config("RgbFrame size overflow".into()))?;
        if width == 0 || height == 0 || rgb.len() != expect {
            return Err(Error::Config(format!(
                "RgbFrame invalid ({width}x{height}, {} bytes != {expect})",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }
}

/// Exact upstream `seedvr2/__init__.py::output_sizes`:
/// returns `(restored_fitted_size, final_even_canvas_size)`.
pub fn output_sizes(
    width: usize,
    height: usize,
    resolution: Resolution,
    aspect_ratio: Option<AspectRatio>,
) -> Result<((usize, usize), (usize, usize))> {
    if width == 0 || height == 0 {
        return Err(Error::Config("output_sizes requires positive dimensions".into()));
    }
    let edge = resolution.edge();
    let canvas = match aspect_ratio {
        None | Some(AspectRatio::Ratio16x9) => (edge * 16 / 9, edge),
        Some(AspectRatio::Custom(aw, ah)) => {
            let cw = (((edge as f64) * (aw as f64) / (ah.max(1) as f64)) / 2.0).round() as usize * 2;
            (cw.max(2), (edge / 2).max(1) * 2)
        }
    };
    let scale = (canvas.0 as f64 / width as f64).min(canvas.1 as f64 / height as f64);
    let rw = (((width as f64 * scale) / 2.0).round() as usize * 2).max(2);
    let rh = (((height as f64 * scale) / 2.0).round() as usize * 2).max(2);
    let fitted = (rw, rh);
    let out_canvas = if aspect_ratio.is_none() { fitted } else { canvas };
    Ok((fitted, out_canvas))
}

/// Exact upstream `seedvr2/__init__.py::picture_size` for `upscale_image`:
/// short side targets `resolution.edge()`, bounded by the pixel count of the 16:9 canvas.
pub fn picture_size(width: usize, height: usize, resolution: Resolution) -> Result<(usize, usize)> {
    if width == 0 || height == 0 {
        return Err(Error::Config("picture_size requires positive dimensions".into()));
    }
    let (cw, ch) = resolution.canvas_size();
    let short_scale = ch as f64 / width.min(height) as f64;
    let area_scale = ((cw as f64 * ch as f64) / (width as f64 * height as f64)).sqrt();
    let scale = short_scale.min(area_scale);
    let out_w = (width as f64 * scale).round_ties_even().max(2.0) as usize;
    let out_h = (height as f64 * scale).round_ties_even().max(2.0) as usize;
    Ok((out_w, out_h))
}

/// Upstream `seedvr2/frames.py::extend`: mirror `count` frames onto one end without repeating the
/// edge frame; if `count >= len`, also repeat the last frame as needed.
pub fn extend_frames<T: Clone>(frames: &[T], count: usize, prepend: bool) -> Vec<T> {
    if count == 0 || frames.is_empty() {
        return frames.to_vec();
    }
    let n = frames.len();
    if count >= n {
        let repeat_n = count - n + 1;
        let last = frames[n - 1].clone();
        let mirror: Vec<T> = frames[1..].iter().rev().cloned().collect();
        let mut out = Vec::with_capacity(n + count);
        if prepend {
            out.resize(repeat_n, last);
            out.extend(mirror);
            out.extend_from_slice(frames);
        } else {
            out.extend_from_slice(frames);
            out.extend(mirror);
            out.resize(n + count, last);
        }
        out
    } else if prepend {
        let mut out = Vec::with_capacity(n + count);
        for item in frames[1..=count].iter().rev() {
            out.push(item.clone());
        }
        out.extend_from_slice(frames);
        out
    } else {
        let mut out = Vec::with_capacity(n + count);
        out.extend_from_slice(frames);
        let start = n - count - 1;
        for item in frames[start..n - 1].iter().rev() {
            out.push(item.clone());
        }
        out
    }
}

/// Upstream `seedvr2/upstream/temporal.py::blend_overlapping_frames`: Hann window crossfade over
/// `[1/3, 2/3]` for `overlap >= 3`, linear `[1..0]` for `overlap < 3`.
pub fn blend_overlapping_frames(prev_tail: &[RgbFrame], cur_head: &[RgbFrame]) -> Vec<RgbFrame> {
    let overlap = prev_tail.len().min(cur_head.len());
    let mut out = Vec::with_capacity(overlap);
    for i in 0..overlap {
        let w_prev = if overlap >= 3 {
            let t = i as f64 / (overlap - 1) as f64;
            let u = ((t - 1.0 / 3.0) / (1.0 / 3.0)).clamp(0.0, 1.0);
            0.5 + 0.5 * (std::f64::consts::PI * u).cos()
        } else if overlap == 2 {
            if i == 0 { 1.0 } else { 0.0 }
        } else {
            1.0
        };
        let w_cur = 1.0 - w_prev;
        let a = &prev_tail[i];
        let b = &cur_head[i];
        let rgb: Vec<u8> = a
            .rgb
            .iter()
            .zip(b.rgb.iter())
            .map(|(&pa, &pb)| {
                let v = f64::from(pa) * w_prev + f64::from(pb) * w_cur;
                v.round().clamp(0.0, 255.0) as u8
            })
            .collect();
        out.push(RgbFrame {
            width: a.width,
            height: a.height,
            rgb,
        });
    }
    out
}

/// Center-letterbox an RGB8 frame onto `(canvas_w, canvas_h)` black canvas.
pub fn letterbox_rgb8(frame: &RgbFrame, canvas_w: usize, canvas_h: usize) -> RgbFrame {
    if frame.width == canvas_w && frame.height == canvas_h {
        return frame.clone();
    }
    let mut out = vec![0u8; canvas_w * canvas_h * 3];
    let left = canvas_w.saturating_sub(frame.width) / 2;
    let top = canvas_h.saturating_sub(frame.height) / 2;
    let copy_w = frame.width.min(canvas_w);
    let copy_h = frame.height.min(canvas_h);
    for y in 0..copy_h {
        let src_off = y * frame.width * 3;
        let dst_off = ((top + y) * canvas_w + left) * 3;
        out[dst_off..dst_off + copy_w * 3]
            .copy_from_slice(&frame.rgb[src_off..src_off + copy_w * 3]);
    }
    RgbFrame {
        width: canvas_w,
        height: canvas_h,
        rgb: out,
    }
}

/// Restoration options for one window (`restore_window`).
#[derive(Debug, Clone, Copy)]
pub struct RestoreOptions {
    pub seed: u64,
    pub color_correction: ColorCorrection,
    pub input_noise_scale: f32,
    pub latent_noise_scale: f32,
}

impl Default for RestoreOptions {
    fn default() -> Self {
        Self {
            seed: 42,
            color_correction: ColorCorrection::Lab,
            input_noise_scale: 0.0,
            latent_noise_scale: 0.0,
        }
    }
}

/// Restore one temporal window of RGB8 frames at `(width, height)` via SeedVR2 7B:
/// temporal mirror extend to `4n+1`, Lanczos3 resize + black-border pad to multiple of 16,
/// causal FP16 VAE encode, 1-step BF16 NaDiT denoise, causal FP16 VAE decode, crop, and
/// colour correction against the resized source frames.
#[allow(clippy::too_many_arguments)]
pub async fn restore_window<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2Config,
    static_state: &DitStaticState<'r>,
    frames: &[RgbFrame],
    width: usize,
    height: usize,
    options: RestoreOptions,
    dit_dtype: DType,
) -> AuthorResult<Vec<RgbFrame>> {
    req.check_cancelled()?;
    if frames.is_empty() {
        return Ok(Vec::new());
    }
    cfg.validate().map_err(AuthorError::Strassen)?;

    let orig_count = frames.len();
    let pad_t = (1usize + 4 - (orig_count % 4)) % 4;
    let padded_frames = extend_frames(frames, pad_t, false);
    let t = padded_frames.len();

    let canvas_w = width.div_ceil(16) * 16;
    let canvas_h = height.div_ceil(16) * 16;
    let left = (canvas_w - width) / 2;
    let top = (canvas_h - height) / 2;

    // Lanczos3 resize each frame to `(width, height)` + centered black-border pad to `(canvas_w, canvas_h)`.
    let mut resized_src_rgb: Vec<Vec<u8>> = Vec::with_capacity(t);
    let mut pixels_cthw = vec![-1.0_f32; 3 * t * canvas_h * canvas_w];
    for (ti, f) in padded_frames.iter().enumerate() {
        req.check_cancelled()?;
        let resized = if f.width == width && f.height == height {
            f.rgb.clone()
        } else {
            resize_lanczos3_interleaved(&f.rgb, f.width, f.height, width, height, 3)
                .map_err(AuthorError::Strassen)?
        };
        for y in 0..height {
            let cy = top + y;
            let src_row = y * width * 3;
            for x in 0..width {
                let cx = left + x;
                let s = src_row + x * 3;
                let r = f32::from(resized[s]) / 127.5 - 1.0;
                let g = f32::from(resized[s + 1]) / 127.5 - 1.0;
                let b = f32::from(resized[s + 2]) / 127.5 - 1.0;
                pixels_cthw[(ti * canvas_h + cy) * canvas_w + cx] = r;
                pixels_cthw[((t + ti) * canvas_h + cy) * canvas_w + cx] = g;
                pixels_cthw[((2 * t + ti) * canvas_h + cy) * canvas_w + cx] = b;
            }
        }
        if ti < orig_count {
            resized_src_rgb.push(resized);
        }
    }

    let mut rng = Noise::torch_cpu(options.seed);
    if options.input_noise_scale > 0.0 {
        let noise = rng.randn_f32(pixels_cthw.len());
        let amp = 0.025 * options.input_noise_scale;
        for (p, n) in pixels_cthw.iter_mut().zip(noise.iter()) {
            *p += *n * amp;
        }
    }

    req.stage("SeedVR2 VAE encode");
    let (mut latent_thwc, t_lat, h_lat, w_lat) =
        vae_encode_video(req, &cfg.vae, &pixels_cthw, t, canvas_h, canvas_w, &mut rng).await?;
    drop(pixels_cthw);

    req.stage("SeedVR2 denoise");
    let noise_thwc = rng.randn_f32(latent_thwc.len());
    if options.latent_noise_scale > 0.0 {
        let extra = rng.randn_f32(latent_thwc.len());
        let t_shift = timestep_transform_latent_noise(
            1000.0 * f64::from(options.latent_noise_scale),
            [h_lat, w_lat, cfg.vae.latent_channels],
            cfg.vae.temporal_downsample_factor,
            cfg.vae.spatial_downsample_factor,
        ) / 1000.0;
        let a = (1.0 - t_shift) as f32;
        let b = t_shift as f32;
        for i in 0..latent_thwc.len() {
            let x_t = noise_thwc[i] * 0.1 + extra[i] * 0.05;
            latent_thwc[i] = a * latent_thwc[i] + b * x_t;
        }
    }
    let restored_latent = dit_denoise_latent(
        req,
        &cfg.dit,
        static_state,
        &latent_thwc,
        &noise_thwc,
        t_lat,
        h_lat,
        w_lat,
        dit_dtype,
    )
    .await?;
    drop(latent_thwc);
    drop(noise_thwc);

    req.stage("SeedVR2 VAE decode");
    let (sample_cthw, t_out, h_out, w_out) =
        vae_decode_video(req, &cfg.vae, &restored_latent, t_lat, h_lat, w_lat).await?;
    drop(restored_latent);
    debug_assert!(t_out >= orig_count && h_out == canvas_h && w_out == canvas_w);

    // Crop, colour-correct against resized source, and quantize to RGB8 (truncating toward zero
    // like `torchvision`'s `to(torch.uint8)`).
    let hw = width * height;
    let mut out_frames = Vec::with_capacity(orig_count);
    for (ti, src_rgb) in resized_src_rgb.iter().enumerate() {
        req.check_cancelled()?;
        let mut res_chw = vec![0.0_f32; 3 * hw];
        let mut src_chw = vec![0.0_f32; 3 * hw];
        for y in 0..height {
            let cy = top + y;
            let row_hw = y * width;
            let row_rgb = row_hw * 3;
            for x in 0..width {
                let cx = left + x;
                let dst_px = row_hw + x;
                for ch in 0..3 {
                    let s_idx = ((ch * t_out + ti) * h_out + cy) * w_out + cx;
                    res_chw[ch * hw + dst_px] = sample_cthw[s_idx].clamp(-1.0, 1.0);
                }
                src_chw[dst_px] = f32::from(src_rgb[row_rgb + x * 3]) / 127.5 - 1.0;
                src_chw[hw + dst_px] = f32::from(src_rgb[row_rgb + x * 3 + 1]) / 127.5 - 1.0;
                src_chw[2 * hw + dst_px] = f32::from(src_rgb[row_rgb + x * 3 + 2]) / 127.5 - 1.0;
            }
        }
        let corrected = correct_frame_chw(&res_chw, &src_chw, height, width, options.color_correction);
        let mut out_rgb = vec![0u8; hw * 3];
        for i in 0..hw {
            for ch in 0..3 {
                let v = ((corrected[ch * hw + i].clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0)
                    .clamp(0.0, 255.0);
                out_rgb[i * 3 + ch] = v as u8;
            }
        }
        out_frames.push(RgbFrame {
            width,
            height,
            rgb: out_rgb,
        });
    }

    Ok(out_frames)
}

/// Full video restoration across temporal windows with optional `batch_size`,
/// `uniform_batch_size`, `temporal_overlap` Hann blending, and `prepend_frames`.
#[allow(clippy::too_many_arguments)]
pub async fn upscale_video_frames<F>(
    req: &mut Request<'_>,
    cfg: &SeedVr2Config,
    frames: &[RgbFrame],
    resolution: Resolution,
    aspect_ratio: Option<AspectRatio>,
    batch_size: Option<usize>,
    uniform_batch_size: bool,
    temporal_overlap: usize,
    prepend_frames: usize,
    options: RestoreOptions,
    dit_dtype: DType,
    mut on_frame: F,
) -> AuthorResult<(usize, usize, Vec<String>)>
where
    F: FnMut(RgbFrame) -> AuthorResult<()>,
{
    if frames.is_empty() {
        return Ok((0, 0, Vec::new()));
    }
    let src_w = frames[0].width;
    let src_h = frames[0].height;
    let ((fit_w, fit_h), (canvas_w, canvas_h)) =
        output_sizes(src_w, src_h, resolution, aspect_ratio).map_err(AuthorError::Strassen)?;

    let mut warnings = Vec::new();
    let mut size = batch_size.unwrap_or(usize::MAX);
    let mut overlap = temporal_overlap;
    if let Some(bs) = batch_size
        && bs % 4 != 1
    {
        size = bs + ((1 + 4 - (bs % 4)) % 4);
        warnings.push(format!("batch_size {bs} runs at {size}: it takes 4n+1"));
    }
    if batch_size.is_some() && overlap >= size {
        warnings.push("temporal_overlap is not below batch_size; using 0, as upstream".into());
        overlap = 0;
    }

    let working: Vec<RgbFrame> = if prepend_frames > 0 {
        extend_frames(frames, prepend_frames, true)
    } else {
        frames.to_vec()
    };

    let static_state = dit_precompute_static(req, &cfg.dit, dit_dtype).await?;
    let total_len = working.len();
    let stride = if size == usize::MAX {
        total_len
    } else {
        size.saturating_sub(overlap).max(1)
    };
    let total_windows = if total_len <= size {
        1
    } else {
        total_len.saturating_sub(overlap).div_ceil(stride).max(1)
    };

    let mut drop_prefix = prepend_frames;
    let mut prev_tail: Vec<RgbFrame> = Vec::new();
    let mut emitted = 0usize;
    let mut pos = 0usize;
    let mut window_idx = 0usize;

    while pos < total_len {
        req.check_cancelled()?;
        let win_end = if size == usize::MAX {
            total_len
        } else {
            (pos + size).min(total_len)
        };
        let mut batch: Vec<RgbFrame> = working[pos..win_end].to_vec();
        let real_len = batch.len();
        let is_last = win_end >= total_len;
        if is_last && uniform_batch_size && size != usize::MAX && real_len < size {
            batch = extend_frames(&batch, size - real_len, false);
        }

        let mut restored = restore_window(
            req,
            cfg,
            &static_state,
            &batch,
            fit_w,
            fit_h,
            options,
            dit_dtype,
        )
        .await?;
        restored.truncate(real_len);

        // Apply overlap crossfade with `prev_tail`.
        if !prev_tail.is_empty() && overlap > 0 {
            let ov = prev_tail.len().min(restored.len());
            let blended = blend_overlapping_frames(&prev_tail[..ov], &restored[..ov]);
            restored[..ov].clone_from_slice(&blended);
        }

        // Hold back trailing `overlap` frames for blending with the next window unless this is the last window.
        let emit_end = if !is_last && overlap > 0 && restored.len() > overlap {
            prev_tail = restored[restored.len() - overlap..].to_vec();
            restored.len() - overlap
        } else {
            prev_tail.clear();
            restored.len()
        };

        for f in restored.into_iter().take(emit_end) {
            if drop_prefix > 0 {
                drop_prefix -= 1;
                continue;
            }
            if emitted < frames.len() {
                on_frame(letterbox_rgb8(&f, canvas_w, canvas_h))?;
                emitted += 1;
            }
        }

        let _ = req.maybe_yield(window_idx, total_windows)?;
        window_idx += 1;
        if is_last {
            break;
        }
        pos += stride;
    }

    Ok((canvas_w, canvas_h, warnings))
}
