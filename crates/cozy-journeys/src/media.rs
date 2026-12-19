//! Pure-Rust media verification built on `strassen-media` (zero Python).
//!
//! Catches blank/solid-color renders, broken aspect ratios, no-op copy edits, failed upscales,
//! truncated or blank video segments across the full clip, silent/missing audio tracks, and
//! static/corrupted video streams.
use std::path::Path;

use serde::{Deserialize, Serialize};
use strassen_media::{Mp4Reader, decode_image_file_rgb, probe_file};

/// Owned decoded RGB8 image frame (`width * height * 3` bytes).
#[derive(Clone, Debug)]
pub struct DecodedRgb {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Quantitative stats computed over a decoded RGB image.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageMetrics {
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub file_bytes: u64,
    pub luma_mean: f64,
    pub luma_stddev: f64,
    pub min_channel: u8,
    pub max_channel: u8,
}

/// Quantitative comparison between two decoded RGB images.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageDelta {
    pub mae_0_255: f64,
    pub changed_pixel_fraction: f64,
    pub aspect_ratio_delta: f64,
}

/// Verification requirements for [`verify_mp4`].
#[derive(Clone, Copy, Debug)]
pub struct VideoVerifyOptions {
    /// Minimum total frame count across the entire clip.
    pub min_frames: usize,
    /// Optional `(expected_frames, tolerance)` tight frame-count check (e.g., for `cozy/edit` cuts).
    pub expected_frames: Option<(usize, usize)>,
    /// Require genuine inter-frame motion across the sampled clip.
    pub require_motion: bool,
    /// Require an audio stream with real non-silent PCM energy (e.g. `ltx-2.5` AV output).
    pub require_non_silent_audio: bool,
}

/// Quantitative stats computed over a decoded MP4 video file across the full clip.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoMetrics {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frame_count: usize,
    pub sampled_frames: usize,
    pub duration_s: f64,
    pub has_audio: bool,
    pub audio_samples: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_rms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_peak: Option<f64>,
    pub min_frame_stddev: f64,
    pub median_frame_stddev: f64,
    pub max_frame_stddev: f64,
    pub mean_interframe_mae: f64,
}

/// Decode an image file via `strassen-media` and assert it is non-empty and non-blank.
pub fn verify_image(
    path: &Path,
    min_width: u32,
    min_height: u32,
    min_stddev: f64,
) -> Result<(DecodedRgb, ImageMetrics), String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("stat {}: {e}", path.display()))?;
    if meta.len() == 0 {
        return Err(format!("image {} is 0 bytes", path.display()));
    }
    let header = probe_file(path)
        .ok_or_else(|| format!("unrecognized image header for {}", path.display()))?;
    let (width, height, data) =
        decode_image_file_rgb(path).map_err(|e| format!("decode {}: {e}", path.display()))?;
    let rgb = DecodedRgb {
        width,
        height,
        data,
    };
    let (luma_mean, luma_stddev, min_channel, max_channel) =
        rgb_slice_luma_stats(rgb.width, rgb.height, &rgb.data);
    let metrics = ImageMetrics {
        width: rgb.width,
        height: rgb.height,
        format: format!("{:?}", header.format),
        file_bytes: meta.len(),
        luma_mean,
        luma_stddev,
        min_channel,
        max_channel,
    };
    if rgb.width < min_width || rgb.height < min_height {
        return Err(format!(
            "image {} dimensions {}x{} below minimum {}x{}",
            path.display(),
            rgb.width,
            rgb.height,
            min_width,
            min_height
        ));
    }
    if luma_stddev < min_stddev {
        return Err(format!(
            "image {} appears blank/flat (luma stddev {:.3} < {:.3}, mean {:.2}, range {}..{})",
            path.display(),
            luma_stddev,
            min_stddev,
            luma_mean,
            min_channel,
            max_channel
        ));
    }
    Ok((rgb, metrics))
}

/// Compare two RGB images (resampling `b` with nearest neighbor if sizes differ) to catch no-op edits.
pub fn compare_images(a: &DecodedRgb, b: &DecodedRgb) -> ImageDelta {
    compare_rgb_slices(a.width, a.height, &a.data, b.width, b.height, &b.data)
}

fn compare_rgb_slices(
    aw: u32,
    ah: u32,
    a_data: &[u8],
    bw: u32,
    bh: u32,
    b_data: &[u8],
) -> ImageDelta {
    let ar_a = aw as f64 / ah.max(1) as f64;
    let ar_b = bw as f64 / bh.max(1) as f64;
    let aspect_ratio_delta = (ar_a - ar_b).abs() / ar_a.max(1e-6);

    let w = aw.max(1) as usize;
    let h = ah.max(1) as usize;
    let bwu = bw.max(1) as usize;
    let bhu = bh.max(1) as usize;

    let mut abs_sum = 0u64;
    let mut changed_pixels = 0u64;
    let total_pixels = (w * h) as u64;

    for y in 0..h {
        let by = (y * bhu) / h;
        for x in 0..w {
            let bx = (x * bwu) / w;
            let ai = (y * w + x) * 3;
            let bi = (by * bwu + bx) * 3;
            let dr = (a_data[ai] as i32 - b_data[bi] as i32).unsigned_abs();
            let dg = (a_data[ai + 1] as i32 - b_data[bi + 1] as i32).unsigned_abs();
            let db = (a_data[ai + 2] as i32 - b_data[bi + 2] as i32).unsigned_abs();
            abs_sum += (dr + dg + db) as u64;
            if dr.max(dg).max(db) >= 8 {
                changed_pixels += 1;
            }
        }
    }
    let mae_0_255 = abs_sum as f64 / (total_pixels.max(1) * 3) as f64;
    let changed_pixel_fraction = changed_pixels as f64 / total_pixels.max(1) as f64;
    ImageDelta {
        mae_0_255,
        changed_pixel_fraction,
        aspect_ratio_delta,
    }
}

/// Probe and inspect frames across the **entire** MP4 clip (start, middle, and end) via
/// `strassen-media::Mp4Reader`, asserting per-frame/median non-blank variance, full-clip frame
/// count, motion, and (when required) non-silent decoded audio energy.
pub fn verify_mp4(path: &Path, opts: VideoVerifyOptions) -> Result<VideoMetrics, String> {
    let probe = Mp4Reader::probe(path).map_err(|e| format!("probe mp4 {}: {e}", path.display()))?;
    let fps = probe.fps();
    let probed_total = probe.frame_count.map(|n| n as usize).or_else(|| {
        probe.duration_secs.and_then(|d| {
            if d.is_finite() && d > 0.0 && fps > 0.0 {
                Some((d * fps).round() as usize)
            } else {
                None
            }
        })
    });

    // Decode all frames for typical short clips (<= 120 frames, e.g. up to 5s @ 24fps) so we get
    // exact decoded frame counts and inspect start/middle/end without truncation; for longer clips,
    // sample uniform windows spanning 0%, 25%, 50%, 75%, and the final frames of the clip.
    let (total_frame_count, sampled_width, sampled_height, sampled_frames): (
        usize,
        u32,
        u32,
        Vec<Vec<u8>>,
    ) = if probed_total.is_none_or(|n| n <= 120) {
        let (_, decoded) = Mp4Reader::probe_and_read_video_frames_rgb8(path, 0, None)
            .map_err(|e| format!("decode full mp4 {}: {e}", path.display()))?;
        let total = decoded.frame_count;
        let indices = uniform_sample_indices(total, 24);
        let frames: Vec<Vec<u8>> = indices
            .into_iter()
            .filter_map(|i| decoded.frame(i).map(<[u8]>::to_vec))
            .collect();
        (total, decoded.width, decoded.height, frames)
    } else {
        let est_total = probed_total.unwrap_or(120);
        let window_len = 4usize;
        let mut starts = vec![
            0usize,
            est_total / 4,
            est_total / 2,
            (est_total * 3) / 4,
            est_total.saturating_sub(window_len),
        ];
        starts.sort_unstable();
        starts.dedup();
        let mut frames = Vec::new();
        let mut w = probe.width;
        let mut h = probe.height;
        let mut highest_seen = 0usize;
        for start in starts {
            let chunk = Mp4Reader::read_video_frames_rgb8(path, start, Some(window_len))
                .map_err(|e| format!("decode mp4 {} window@{start}: {e}", path.display()))?;
            if chunk.frame_count == 0 {
                return Err(format!(
                    "mp4 {} returned 0 decoded frames at clip window start={start} (probed total={est_total})",
                    path.display()
                ));
            }
            w = chunk.width;
            h = chunk.height;
            highest_seen = highest_seen.max(start + chunk.frame_count);
            for i in 0..chunk.frame_count {
                if let Some(f) = chunk.frame(i) {
                    frames.push(f.to_vec());
                }
            }
        }
        (est_total.max(highest_seen), w, h, frames)
    };

    if total_frame_count < opts.min_frames {
        return Err(format!(
            "mp4 {} total frame count {} < minimum {}",
            path.display(),
            total_frame_count,
            opts.min_frames
        ));
    }
    if let Some((expected, tol)) = opts.expected_frames
        && total_frame_count.abs_diff(expected) > tol
    {
        return Err(format!(
            "mp4 {} frame count {} outside expected {} ± {} frames",
            path.display(),
            total_frame_count,
            expected,
            tol
        ));
    }
    if sampled_frames.is_empty() {
        return Err(format!("mp4 {} decoded 0 inspectable frames", path.display()));
    }

    let mut stddevs = Vec::with_capacity(sampled_frames.len());
    for frame in &sampled_frames {
        let (_, std, _, _) = rgb_slice_luma_stats(sampled_width, sampled_height, frame);
        stddevs.push(std);
    }
    stddevs.sort_by(|a, b| a.total_cmp(b));
    let min_std = *stddevs.first().unwrap_or(&0.0);
    let max_std = *stddevs.last().unwrap_or(&0.0);
    let median_std = if stddevs.len() % 2 == 1 {
        stddevs[stddevs.len() / 2]
    } else {
        let hi = stddevs.len() / 2;
        0.5 * (stddevs[hi - 1] + stddevs[hi])
    };
    if median_std < 5.0 || min_std < 2.0 {
        return Err(format!(
            "mp4 {} contains blank/flat frames across clip (min stddev {:.3} < 2.0 or median stddev {:.3} < 5.0, max {:.3}, sampled {} frames)",
            path.display(),
            min_std,
            median_std,
            max_std,
            sampled_frames.len()
        ));
    }

    let mut inter_sum = 0.0_f64;
    let mut inter_count = 0usize;
    for pair in sampled_frames.windows(2) {
        let delta = compare_rgb_slices(
            sampled_width,
            sampled_height,
            &pair[0],
            sampled_width,
            sampled_height,
            &pair[1],
        );
        inter_sum += delta.mae_0_255;
        inter_count += 1;
    }
    let mean_interframe_mae = if inter_count > 0 {
        inter_sum / inter_count as f64
    } else {
        0.0
    };
    if opts.require_motion && inter_count > 0 && mean_interframe_mae <= 0.15 {
        return Err(format!(
            "mp4 {} appears frozen/static across clip (mean inter-frame MAE {:.4} <= 0.15)",
            path.display(),
            mean_interframe_mae
        ));
    }

    let duration_s = probe
        .duration_secs
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or_else(|| {
            if fps > 0.0 {
                total_frame_count as f64 / fps
            } else {
                0.0
            }
        });
    if duration_s <= 0.0 {
        return Err(format!(
            "mp4 {} reported non-positive duration",
            path.display()
        ));
    }

    // Audio track presence & real non-silent PCM energy verification.
    if opts.require_non_silent_audio && !probe.has_audio {
        return Err(format!(
            "mp4 {} is missing required audio track (expected non-silent AV output)",
            path.display()
        ));
    }
    let (audio_samples, audio_rms, audio_peak) = if probe.has_audio {
        let pcm = Mp4Reader::read_audio_stereo_f32(path, 16_000, None, None)
            .map_err(|e| format!("decode audio track of {}: {e}", path.display()))?;
        let n = pcm.left.len().min(pcm.right.len());
        if n == 0 {
            if opts.require_non_silent_audio {
                return Err(format!(
                    "mp4 {} audio track decoded 0 PCM samples",
                    path.display()
                ));
            }
            (0, None, None)
        } else {
            let mut sum_sq = 0.0_f64;
            let mut peak = 0.0_f64;
            for (&l, &r) in pcm.left[..n].iter().zip(&pcm.right[..n]) {
                let lf = f64::from(l);
                let rf = f64::from(r);
                if lf.is_finite() {
                    sum_sq += lf * lf;
                    peak = peak.max(lf.abs());
                }
                if rf.is_finite() {
                    sum_sq += rf * rf;
                    peak = peak.max(rf.abs());
                }
            }
            let rms = (sum_sq / (2 * n) as f64).sqrt();
            if opts.require_non_silent_audio {
                if n < 1600 {
                    return Err(format!(
                        "mp4 {} audio track too short ({n} samples @ 16kHz < 1600)",
                        path.display()
                    ));
                }
                let audio_duration_s = n as f64 / 16_000.0;
                if duration_s >= 0.5 && audio_duration_s < duration_s * 0.5 {
                    return Err(format!(
                        "mp4 {} audio track truncated ({audio_duration_s:.3}s < 50% of video duration {duration_s:.3}s)",
                        path.display()
                    ));
                }
                if peak < 1e-3 || rms < 1e-4 {
                    return Err(format!(
                        "mp4 {} audio track appears silent (rms={rms:.6}, peak={peak:.6})",
                        path.display()
                    ));
                }
            }
            (n, Some(rms), Some(peak))
        }
    } else {
        (0, None, None)
    };

    Ok(VideoMetrics {
        width: sampled_width,
        height: sampled_height,
        fps,
        frame_count: total_frame_count,
        sampled_frames: sampled_frames.len(),
        duration_s,
        has_audio: probe.has_audio,
        audio_samples,
        audio_rms,
        audio_peak,
        min_frame_stddev: min_std,
        median_frame_stddev: median_std,
        max_frame_stddev: max_std,
        mean_interframe_mae,
    })
}

/// Uniformly pick up to `max_samples` frame indices spanning `[0 .. total - 1]`,
/// always including the first (`0`), middle (`total / 2`), and the final 4 frames
/// (`total.saturating_sub(4) .. total`) so black/flat/corrupt tail frames are always caught.
fn uniform_sample_indices(total: usize, max_samples: usize) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    if total <= max_samples {
        return (0..total).collect();
    }
    let last = total - 1;
    let steps = max_samples.saturating_sub(1).max(1);
    let mut out = Vec::with_capacity(max_samples + 5);
    for i in 0..=steps {
        out.push((i * last) / steps);
    }
    out.push(total / 2);
    for tail in total.saturating_sub(4)..total {
        out.push(tail);
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn rgb_slice_luma_stats(width: u32, height: u32, data: &[u8]) -> (f64, f64, u8, u8) {
    let pixels = (width as usize).saturating_mul(height as usize);
    if pixels == 0 || data.len() < pixels * 3 {
        return (0.0, 0.0, 0, 0);
    }
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut min_c = 255u8;
    let mut max_c = 0u8;
    for &[r, g, b] in data[..pixels * 3].as_chunks::<3>().0 {
        min_c = min_c.min(r).min(g).min(b);
        max_c = max_c.max(r).max(g).max(b);
        let y = 0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64;
        sum += y;
        sum_sq += y * y;
    }
    let n = pixels as f64;
    let mean = sum / n;
    let variance = (sum_sq / n - mean * mean).max(0.0);
    (mean, variance.sqrt(), min_c, max_c)
}
