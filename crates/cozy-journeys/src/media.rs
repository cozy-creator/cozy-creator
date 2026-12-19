//! Pure-Rust media verification built on `strassen-media` (zero Python).
//!
//! Catches blank/solid-color renders, broken aspect ratios, no-op copy edits, failed upscales,
//! and static/corrupted video streams.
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

/// Quantitative stats computed over a decoded MP4 video file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoMetrics {
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    pub duration_s: f64,
    pub has_audio: bool,
    pub min_frame_stddev: f64,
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

/// Probe and decode up to 64 frames of an MP4 via `strassen-media::Mp4Reader`.
pub fn verify_mp4(
    path: &Path,
    min_frames: usize,
    require_motion: bool,
) -> Result<VideoMetrics, String> {
    let (probe, decoded) = Mp4Reader::probe_and_read_video_frames_rgb8(path, 0, Some(64))
        .map_err(|e| format!("decode mp4 {}: {e}", path.display()))?;
    if decoded.frame_count < min_frames {
        return Err(format!(
            "mp4 {} decoded {} frames < minimum {min_frames}",
            path.display(),
            decoded.frame_count
        ));
    }
    let mut min_std = f64::INFINITY;
    let mut max_std = 0.0_f64;
    for idx in 0..decoded.frame_count {
        if let Some(frame) = decoded.frame(idx) {
            let (_, std, _, _) = rgb_slice_luma_stats(decoded.width, decoded.height, frame);
            min_std = min_std.min(std);
            max_std = max_std.max(std);
        }
    }
    if max_std < 3.0 {
        return Err(format!(
            "mp4 {} frames appear blank/flat (max luma stddev {:.3} < 3.0)",
            path.display(),
            max_std
        ));
    }
    let mut inter_sum = 0.0_f64;
    let mut inter_count = 0usize;
    for idx in 1..decoded.frame_count {
        if let (Some(prev), Some(curr)) = (decoded.frame(idx - 1), decoded.frame(idx)) {
            let delta = compare_rgb_slices(
                decoded.width,
                decoded.height,
                prev,
                decoded.width,
                decoded.height,
                curr,
            );
            inter_sum += delta.mae_0_255;
            inter_count += 1;
        }
    }
    let mean_interframe_mae = if inter_count > 0 {
        inter_sum / inter_count as f64
    } else {
        0.0
    };
    if require_motion && inter_count > 0 && mean_interframe_mae <= 0.15 {
        return Err(format!(
            "mp4 {} appears frozen/static (mean inter-frame MAE {:.4} <= 0.15)",
            path.display(),
            mean_interframe_mae
        ));
    }
    let duration_s = probe
        .duration_secs
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or_else(|| {
            if probe.fps_num > 0 && probe.fps_den > 0 {
                let fps = probe.fps_num as f64 / probe.fps_den as f64;
                decoded.frame_count as f64 / fps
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
    Ok(VideoMetrics {
        width: probe.width,
        height: probe.height,
        frame_count: decoded.frame_count,
        duration_s,
        has_audio: probe.has_audio,
        min_frame_stddev: if min_std.is_finite() { min_std } else { 0.0 },
        max_frame_stddev: max_std,
        mean_interframe_mae,
    })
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
