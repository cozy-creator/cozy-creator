//! End-to-end SeedVR2 7B restoration & streaming video/image upscaling pipeline on
//! `strassen::prelude::Request<'r>`.

use rayon::prelude::*;
use strassen::prelude::*;
use strassen::toolkit::noise::Noise;
use strassen_media::aspect::{ResolutionTier, fit_video_canvas_by_area};
use strassen_media::color::{ColorCorrection, correct_batch_chw_f32_streaming};
use strassen_media::image::RgbImage;
use strassen_media::resize::{RoundingMode, letterbox_rgb8, resize_lanczos3_rgb8};
use strassen_media::tiling::{TemporalFadeMode, crossfade_rgb8_overlap, mirror_extend_slice};

use crate::config::SeedVr2Config;
use crate::dit::{
    DitStaticState, dit_denoise_latent, dit_precompute_static, timestep_transform_latent_noise,
};
use crate::vae::{vae_decode_video, vae_encode_video};

fn media_err(err: strassen_media::MediaError) -> AuthorError {
    AuthorError::Strassen(strassen::Error::Config(err.to_string()))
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
/// temporal mirror extend to `4n+1`, Lanczos3 resize + edge-replicate pad to multiple of 16,
/// causal FP16 VAE encode, 1-step BF16 NaDiT denoise, causal FP16 VAE decode, crop, and
/// colour correction against the resized source frames.
#[allow(clippy::too_many_arguments)]
pub async fn restore_window<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2Config,
    static_state: &DitStaticState<'r>,
    frames: &[RgbImage],
    width: usize,
    height: usize,
    options: RestoreOptions,
    dit_dtype: DType,
) -> AuthorResult<Vec<RgbImage>> {
    restore_window_with_alpha_mask(
        req,
        cfg,
        static_state,
        frames,
        width,
        height,
        options,
        dit_dtype,
        None,
    )
    .await
}

/// Same as [`restore_window`], additionally accepting an optional target-resolution `alpha_mask`
/// (`[width * height]` `u8`) so colour-correction statistics are computed over `alpha > 0` pixels only.
#[allow(clippy::too_many_arguments)]
pub async fn restore_window_with_alpha_mask<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2Config,
    static_state: &DitStaticState<'r>,
    frames: &[RgbImage],
    width: usize,
    height: usize,
    options: RestoreOptions,
    dit_dtype: DType,
    alpha_mask: Option<&[u8]>,
) -> AuthorResult<Vec<RgbImage>> {
    restore_window_inner(
        req,
        cfg,
        static_state,
        frames,
        frames.len(),
        width,
        height,
        options,
        dit_dtype,
        alpha_mask,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn restore_window_inner<'r>(
    req: &mut Request<'r>,
    cfg: &SeedVr2Config,
    static_state: &DitStaticState<'r>,
    frames: &[RgbImage],
    keep_frames: usize,
    width: usize,
    height: usize,
    options: RestoreOptions,
    dit_dtype: DType,
    alpha_mask: Option<&[u8]>,
) -> AuthorResult<Vec<RgbImage>> {
    req.check_cancelled()?;
    if frames.is_empty() || keep_frames == 0 {
        return Ok(Vec::new());
    }
    cfg.validate().map_err(AuthorError::Strassen)?;

    let orig_count = frames.len();
    let keep_count = keep_frames.min(orig_count);
    let pad_t = (1usize + 4 - (orig_count % 4)) % 4;
    let padded_frames = mirror_extend_slice(frames, pad_t, false);
    let t = padded_frames.len();

    let canvas_w = width.div_ceil(16) * 16;
    let canvas_h = height.div_ceil(16) * 16;
    let left = (canvas_w - width) / 2;
    let top = (canvas_h - height) / 2;

    // Lanczos3 resize each frame to `(width, height)` + centered edge-replicate pad to `(canvas_w, canvas_h)`.
    let mut resized_src_rgb: Vec<Vec<u8>> = Vec::with_capacity(keep_count);
    let mut pixels_cthw = vec![0.0_f32; 3 * t * canvas_h * canvas_w];
    for (ti, f) in padded_frames.iter().enumerate() {
        req.check_cancelled()?;
        let resized = if f.width == width && f.height == height {
            f.data.clone()
        } else {
            resize_lanczos3_rgb8(
                &f.data,
                f.width,
                f.height,
                width,
                height,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(media_err)?
        };
        for cy in 0..canvas_h {
            let sy = cy.saturating_sub(top).min(height - 1);
            let src_row = sy * width * 3;
            for cx in 0..canvas_w {
                let sx = cx.saturating_sub(left).min(width - 1);
                let s = src_row + sx * 3;
                let r = f32::from(resized[s]) / 127.5 - 1.0;
                let g = f32::from(resized[s + 1]) / 127.5 - 1.0;
                let b = f32::from(resized[s + 2]) / 127.5 - 1.0;
                pixels_cthw[(ti * canvas_h + cy) * canvas_w + cx] = r;
                pixels_cthw[((t + ti) * canvas_h + cy) * canvas_w + cx] = g;
                pixels_cthw[((2 * t + ti) * canvas_h + cy) * canvas_w + cx] = b;
            }
        }
        if ti < keep_count {
            resized_src_rgb.push(resized);
        }
    }
    drop(padded_frames);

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
    debug_assert!(t_out >= keep_count && h_out == canvas_h && w_out == canvas_w);

    req.stage("matching colors");
    match_colors(
        req,
        &Decoded { cthw: &sample_cthw, frames: t_out, width: w_out, height: h_out, left, top },
        &resized_src_rgb,
        width,
        height,
        options.color_correction,
        alpha_mask,
    )
}

/// The decoder's video, `[3, frames, height, width]`, and where the picture begins within its border.
pub(crate) struct Decoded<'a> {
    pub cthw: &'a [f32],
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub left: usize,
    pub top: usize,
}

/// Crops each decoded frame, matches colors to its source across the batch (`Lab`, `Hsv`,
/// `WaveletAdaptive`) or per frame (`Wavelet`, `Adain`, `None`), optionally restricting statistics
/// to `alpha_mask` subject pixels, and clamps & rounds cleanly to RGB8 strictly after color
/// matching (`cr-736`). Each frame is counted (`cr-607`).
pub(crate) fn match_colors(
    req: &mut Request<'_>,
    decoded: &Decoded<'_>,
    sources: &[Vec<u8>],
    width: usize,
    height: usize,
    method: ColorCorrection,
    alpha_mask: Option<&[u8]>,
) -> AuthorResult<Vec<RgbImage>> {
    let hw = width * height;
    let n = sources.len();
    let mut out_frames = Vec::with_capacity(n);
    let alpha_masks: Option<Vec<&[u8]>> = alpha_mask.map(|m| vec![m; n]);
    let mut state = (req, &mut out_frames);
    correct_batch_chw_f32_streaming(
        n,
        height,
        width,
        method,
        alpha_masks.as_deref(),
        &mut state,
        |(req, _), ti, res_chw, src_chw| {
            req.check_cancelled()?;
            if hw > 0 {
                let src_rgb = &sources[ti];
                res_chw
                    .par_chunks_mut(width)
                    .zip(src_chw.par_chunks_mut(width))
                    .enumerate()
                    .for_each(|(row, (res, src))| {
                        let (ch, y) = (row / height, row % height);
                        let at = ((ch * decoded.frames + ti) * decoded.height + decoded.top + y)
                            * decoded.width
                            + decoded.left;
                        for x in 0..width {
                            res[x] = decoded.cthw[at + x];
                            src[x] = f32::from(src_rgb[(y * width + x) * 3 + ch]) / 127.5 - 1.0;
                        }
                    });
            }
            Ok::<(), AuthorError>(())
        },
        |(req, out_frames), ti, corrected| {
            req.check_cancelled()?;
            let mut data = vec![0u8; hw * 3];
            if hw > 0 {
                data.par_chunks_mut(width * 3).enumerate().for_each(|(y, out)| {
                    for (k, px) in out.iter_mut().enumerate() {
                        let v = corrected[(k % 3) * hw + y * width + k / 3];
                        *px = ((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                });
            }
            out_frames.push(RgbImage { width, height, data });
            req.count(ti + 1, n, "frames");
            Ok(())
        },
        |(req, _)| req.check_cancelled(),
    )?;

    Ok(out_frames)
}

/// Full video restoration across temporal windows with optional `batch_size`,
/// `uniform_batch_size`, `temporal_overlap` Hann blending, and `prepend_frames`.
#[allow(clippy::too_many_arguments)]
pub async fn upscale_video_frames<F>(
    req: &mut Request<'_>,
    cfg: &SeedVr2Config,
    frames: &[RgbImage],
    resolution: ResolutionTier,
    aspect_ratio: Option<(u32, u32)>,
    batch_size: Option<usize>,
    uniform_batch_size: bool,
    temporal_overlap: usize,
    prepend_frames: usize,
    options: RestoreOptions,
    dit_dtype: DType,
    mut on_frame: F,
) -> AuthorResult<(usize, usize, Vec<String>)>
where
    F: FnMut(RgbImage) -> AuthorResult<()>,
{
    if frames.is_empty() {
        return Ok((0, 0, Vec::new()));
    }
    let src_w = frames[0].width;
    let src_h = frames[0].height;
    let ((fit_w, fit_h), (canvas_w, canvas_h)) =
        fit_video_canvas_by_area(src_w, src_h, resolution, aspect_ratio).map_err(media_err)?;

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

    let working: Vec<RgbImage> = if prepend_frames > 0 {
        mirror_extend_slice(frames, prepend_frames, true)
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
    let mut prev_tail: Vec<RgbImage> = Vec::new();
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
        let mut batch: Vec<RgbImage> = working[pos..win_end].to_vec();
        let real_len = batch.len();
        let is_last = win_end >= total_len;
        if is_last && uniform_batch_size && size != usize::MAX && real_len < size {
            batch = mirror_extend_slice(&batch, size - real_len, false);
        }

        let mut restored = restore_window_inner(
            req,
            cfg,
            &static_state,
            &batch,
            real_len,
            fit_w,
            fit_h,
            options,
            dit_dtype,
            None,
        )
        .await?;
        debug_assert_eq!(restored.len(), real_len);

        // Apply overlap crossfade with `prev_tail`.
        if !prev_tail.is_empty() && overlap > 0 {
            let ov = prev_tail.len().min(restored.len());
            let blended = crossfade_rgb8_overlap(
                &prev_tail[..ov],
                &restored[..ov],
                TemporalFadeMode::HannThird,
            )
            .map_err(media_err)?;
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
                on_frame(letterbox_rgb8(&f, canvas_w, canvas_h).map_err(media_err)?)?;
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
