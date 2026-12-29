//! Shared canvas fitting, cover-cropping, video canvas resolution, and explicit size
//! snapping/clamping rules (`cr-357`, `cr-366`).

use crate::resize::{
    RoundingMode, bilinear_interpolate_planes_f32, center_crop_rgb_u8, resize_cover_crop_rgb8, resize_lanczos3_rgb8,
};
use crate::{MediaError, Result};

/// Declarative grid, side-bound, and optional aspect-bound rule for snapping/clamping
/// image and video dimensions (`cr-366`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SizeRule {
    /// Required spatial multiple in pixels (e.g. `16`, `32`, `64`).
    pub grid: u32,
    /// Minimum allowed side in pixels (rounded up to a multiple of `grid`).
    pub min_side: u32,
    /// Maximum allowed side in pixels (rounded down to a multiple of `grid`).
    pub max_side: u32,
    /// Optional minimum width/height aspect ratio clamp.
    pub min_aspect: Option<f64>,
    /// Optional maximum width/height aspect ratio clamp.
    pub max_aspect: Option<f64>,
}

impl SizeRule {
    /// Create a size rule with grid multiple and `[min_side..=max_side]` pixel bounds.
    #[inline]
    pub const fn new(grid: u32, min_side: u32, max_side: u32) -> Self {
        Self {
            grid,
            min_side,
            max_side,
            min_aspect: None,
            max_aspect: None,
        }
    }

    /// Attach inclusive `[min_aspect..=max_aspect]` width/height ratio bounds.
    #[inline]
    pub const fn with_aspect_bounds(mut self, min_aspect: f64, max_aspect: f64) -> Self {
        self.min_aspect = Some(min_aspect);
        self.max_aspect = Some(max_aspect);
        self
    }

    /// Return `(grid, min_aligned, max_aligned)` guaranteed to be valid positive multiples of `grid`.
    #[inline]
    pub fn effective_bounds(&self) -> (u32, u32, u32) {
        let grid = self.grid.max(1);
        let min_aligned = self
            .min_side
            .max(grid)
            .div_ceil(grid)
            .saturating_mul(grid);
        let max_aligned = ((self.max_side / grid).saturating_mul(grid)).max(min_aligned);
        (grid, min_aligned, max_aligned)
    }

    /// Snap and clamp an explicit `(width, height)` (`u64` to prevent `u64 as u32` truncation!)
    /// onto `self.grid` within `[min_side..=max_side]`.
    ///
    /// Returns `(snapped_w, snapped_h, warning)` where `warning` is `Some(...)` iff either
    /// dimension changed.
    pub fn snap_explicit_size(&self, width: u64, height: u64) -> (u32, u32, Option<String>) {
        let (grid, min_aligned, max_aligned) = self.effective_bounds();
        let snap_axis = |raw: u64| -> u32 {
            let clamped = raw.clamp(u64::from(min_aligned), u64::from(max_aligned)) as u32;
            let g = f64::from(grid);
            let snapped = ((f64::from(clamped) / g).round() as u32).saturating_mul(grid);
            snapped.clamp(min_aligned, max_aligned)
        };
        let snapped_w = snap_axis(width);
        let snapped_h = snap_axis(height);
        let warning = if u64::from(snapped_w) != width || u64::from(snapped_h) != height {
            Some(format!(
                "adjusted requested size {width}x{height} to {snapped_w}x{snapped_h} (grid {grid}, bounds {min_aligned}..={max_aligned})"
            ))
        } else {
            None
        };
        (snapped_w, snapped_h, warning)
    }

    /// Fit `(aspect_w : aspect_h)` to `target_area` pixels, clamping aspect if configured and
    /// snapping both sides onto `self.grid` inside `[min_side..=max_side]`.
    pub fn fit_aspect_at_area(&self, aspect_w: f64, aspect_h: f64, target_area: f64) -> (u32, u32) {
        let (grid, min_aligned, max_aligned) = self.effective_bounds();
        let mut ratio = aspect_w / aspect_h;
        if let Some(min_ar) = self.min_aspect {
            ratio = ratio.max(min_ar);
        }
        if let Some(max_ar) = self.max_aspect {
            ratio = ratio.min(max_ar);
        }
        let g = f64::from(grid);
        let snap_f = |v: f64| -> u32 {
            (((v / g).round() as u32).saturating_mul(grid)).clamp(min_aligned, max_aligned)
        };
        (
            snap_f((target_area * ratio).sqrt()),
            snap_f((target_area / ratio).sqrt()),
        )
    }
}

/// Video canvas sizing rule for [`video_canvas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoCanvasRule {
    pub size: SizeRule,
    pub default_width: u32,
    pub default_height: u32,
    /// Optional explicit target pixel area; defaults to `default_width * default_height`.
    pub target_area: Option<f64>,
}

impl VideoCanvasRule {
    /// Construct a video canvas rule from its grid/side rule and default `(width, height)`.
    #[inline]
    pub const fn new(size: SizeRule, default_width: u32, default_height: u32) -> Self {
        Self {
            size,
            default_width,
            default_height,
            target_area: None,
        }
    }

    /// Override the target pixel area used when fitting an aspect ratio or first frame.
    #[inline]
    pub const fn with_target_area(mut self, area: f64) -> Self {
        self.target_area = Some(area);
        self
    }
}

/// Resolve a video canvas `(width, height)` using one shared policy (`cr-357`):
/// 1. Explicit `aspect_ratio` if positive and finite.
/// 2. Otherwise `first_frame` dimensions if positive (preserving portrait/landscape shape).
/// 3. Otherwise `rule.default_width x rule.default_height`.
pub fn video_canvas(
    rule: VideoCanvasRule,
    aspect_ratio: Option<(f64, f64)>,
    first_frame: Option<(u32, u32)>,
) -> (u32, u32) {
    let target_aspect = if let Some((aw, ah)) = aspect_ratio
        && aw.is_finite()
        && ah.is_finite()
        && aw > 0.0
        && ah > 0.0
    {
        Some((aw, ah))
    } else if let Some((fw, fh)) = first_frame
        && fw > 0
        && fh > 0
    {
        Some((f64::from(fw), f64::from(fh)))
    } else {
        None
    };

    let Some((aw, ah)) = target_aspect else {
        return (rule.default_width, rule.default_height);
    };
    let area = rule
        .target_area
        .unwrap_or_else(|| f64::from(rule.default_width) * f64::from(rule.default_height));
    rule.size.fit_aspect_at_area(aw, ah, area)
}

/// Uniformly scale an RGB8 image (`src_w x src_h`) to cover `(dst_w, dst_h)` without aspect-ratio
/// distortion, then center-crop to exact `(dst_w, dst_h)` (`cr-357`).
///
/// Never stretches or squashes media.
pub fn cover(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(MediaError::Geometry(format!(
            "fit::cover requires positive dimensions: {src_w}x{src_h} -> {dst_w}x{dst_h}"
        )));
    }
    resize_cover_crop_rgb8(
        src,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        RoundingMode::HalfAwayFromZero,
    )
}

fn cover_nearest_four(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Result<Vec<u8>> {
    let scale = (f64::from(dst_h) / f64::from(src_h)).max(f64::from(dst_w) / f64::from(src_w));
    let scaled = |side: u32| (f64::from(side) * scale).ceil() as u32;
    let (width, height) = (scaled(src_w), scaled(src_h));
    let planes: Vec<f32> = (0..3).flat_map(|colour| src.iter().skip(colour).step_by(3).map(|&value| f32::from(value))).collect();
    let made = bilinear_interpolate_planes_f32(&planes, 3, src_h as usize, src_w as usize, height as usize, width as usize, false)?;
    let pixels = width as usize * height as usize;
    let packed: Vec<u8> = (0..pixels).flat_map(|at| [0, 1, 2].map(|colour| made[colour * pixels + at].round() as u8)).collect();
    center_crop_rgb_u8(&packed, width, height, dst_w, dst_h)
}

/// Center-crop an RGB8 image to stay within `[1 / max_ratio ..= max_ratio]` aspect ratio when
/// needed, then uniformly scale & center-crop via [`cover`] to `(dst_w, dst_h)`.
pub fn cover_within_aspect(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    max_ratio: u32,
) -> Result<Vec<u8>> {
    let (cw, ch) = clamp_aspect_dims(src_w, src_h, max_ratio.max(1));
    if cw != src_w || ch != src_h {
        let cropped = center_crop_rgb_u8(src, src_w, src_h, cw, ch)?;
        cover(&cropped, cw, ch, dst_w, dst_h)
    } else {
        cover(src, src_w, src_h, dst_w, dst_h)
    }
}

/// How a frame is brought to another shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameFit {
    /// Scaled evenly until it fills the shape, then its edges cropped.
    Cover,
    /// [`Self::Cover`], first cropped to a ratio within `1/n..=n`.
    CoverWithin(u32),
    /// Scaled to the shape itself, all of it kept: scaled back, every pixel is where it was.
    Stretch,
    /// [`Self::Cover`] by the four nearest pixels alone, unsmoothed, as PyTorch's `interpolate` does: for a model trained on that.
    CoverNearestFour,
}

/// Cap a reference video's `(src_w, src_h)` to at most the canvas envelope defined by
/// `(max_w, max_h)` — short-edge `min(max_w, max_h)` and pixel area `max_w * max_h` —
/// preserving aspect ratio and snapping both axes to `multiple` (ties-to-even, clamped
/// `>= multiple`), **never upscaling** inputs already within the capped canvas area.
///
/// Matches upstream ComfyUI `nodes_minimax_h3.py::adapt_canvas` downscale-only semantics:
/// - 4K 16:9 (`3840×2160`) with `(1344, 768, 32)` → `(1344, 768)`
/// - 1080p 16:9 (`1920×1080`) with `(1344, 768, 32)` → `(1344, 768)`
/// - 720p 16:9 (`1280×720`) with `(1344, 768, 32)` → `(1280, 704)` (never upscaled)
/// - 480p (`640×480`) with `(1344, 768, 32)` → `(640, 480)` (unchanged)
/// - 9:16 portrait (`1080×1920`) with `(1344, 768, 32)` → `(768, 1344)`
/// - Square (`2048×2048`) with `(1344, 768, 32)` → `(768, 768)`; (`512×512`) → `(512, 512)`
#[inline]
pub fn cap_reference_video_size(
    src_w: u32,
    src_h: u32,
    max_w: u32,
    max_h: u32,
    multiple: u32,
) -> (u32, u32) {
    let m = multiple.max(1);
    if src_w == 0 || src_h == 0 || max_w == 0 || max_h == 0 {
        return (m, m);
    }
    let mf = f64::from(m);
    let snap = |v: f64| -> u32 {
        let cells = (v / mf).round_ties_even().max(1.0) as u32;
        cells.saturating_mul(m)
    };

    let short_cap = f64::from(max_w.min(max_h));
    let max_area = f64::from(max_w) * f64::from(max_h);
    let ratio = f64::from(src_w) / f64::from(src_h);
    let (mut nom_w, mut nom_h) = if ratio >= 1.0 {
        (short_cap * ratio, short_cap)
    } else {
        (short_cap, short_cap / ratio)
    };
    let nom_area = nom_w * nom_h;
    if nom_area > max_area {
        let scale = (max_area / nom_area).sqrt();
        nom_w *= scale;
        nom_h *= scale;
    }
    let mut cap_w = snap(nom_w);
    let mut cap_h = snap(nom_h);
    let max_long_at_min_short =
        (((max_area / mf) / mf).floor().max(1.0) as u32).saturating_mul(m);
    if nom_h < mf {
        cap_w = cap_w.min(max_long_at_min_short);
    }
    if nom_w < mf {
        cap_h = cap_h.min(max_long_at_min_short);
    }

    let src_area = u64::from(src_w) * u64::from(src_h);
    let cap_area = u64::from(cap_w) * u64::from(cap_h);
    if src_area < cap_area {
        let (sw, sh) = (snap(f64::from(src_w)), snap(f64::from(src_h)));
        if u64::from(sw) * u64::from(sh) <= cap_area {
            return (sw, sh);
        }
    }
    (cap_w, cap_h)
}

/// Cap `(src_w, src_h)` via [`cap_reference_video_size`] (applying `fit`'s aspect clamp first when
/// [`FrameFit::CoverWithin`] is used) and fit the packed RGB8 frames named by `frame_indices` to
/// that capped size in one call.
///
/// Returns `((dst_w, dst_h), fitted_rgb8)` so video model crates (`minimax-h3`, `ltx-2-5`, etc.)
/// can prepare 4K/1080p → `<= 768p` reference clips without duplicating downscale-only sizing.
pub fn fit_capped_reference_rgb8_frames(
    raw_frames: &[u8],
    num_frames: usize,
    frame_indices: &[usize],
    src_size: (u32, u32),
    max_canvas: (u32, u32),
    multiple: u32,
    fit: FrameFit,
) -> Result<((u32, u32), Vec<u8>)> {
    let (src_w, src_h) = src_size;
    if src_w == 0 || src_h == 0 || max_canvas.0 == 0 || max_canvas.1 == 0 {
        return Err(MediaError::Geometry(format!(
            "fit_capped_reference_rgb8_frames requires positive dimensions: {src_w}x{src_h} cap {}x{}",
            max_canvas.0, max_canvas.1
        )));
    }
    let (eff_w, eff_h) = match fit {
        FrameFit::CoverWithin(max_ratio) => clamp_aspect_dims(src_w, src_h, max_ratio.max(1)),
        FrameFit::Cover | FrameFit::Stretch | FrameFit::CoverNearestFour => (src_w, src_h),
    };
    let mut dst_size = cap_reference_video_size(eff_w, eff_h, max_canvas.0, max_canvas.1, multiple);
    if let FrameFit::CoverWithin(max_ratio) = fit {
        // Re-clamp post-snap so grid rounding never pushes aspect ratio outside `[1/k, k]`.
        dst_size = clamp_aspect_dims(dst_size.0, dst_size.1, max_ratio.max(1));
    }
    let fitted = fit_resampled_rgb8_frames(
        raw_frames,
        num_frames,
        frame_indices,
        src_size,
        dst_size,
        fit,
    )?;
    Ok((dst_size, fitted))
}

/// Fit the packed RGB8 frames that `frame_indices` names to `dst_size`, one after another.
pub fn fit_resampled_rgb8_frames(
    raw_frames: &[u8],
    num_frames: usize,
    frame_indices: &[usize],
    src_size: (u32, u32),
    dst_size: (u32, u32),
    fit: FrameFit,
) -> Result<Vec<u8>> {
    let (src_w, src_h) = src_size;
    let (dst_w, dst_h) = dst_size;
    let src_frame_len = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("video frame dimensions overflow".into()))?;
    let expected_len = num_frames
        .checked_mul(src_frame_len)
        .ok_or_else(|| MediaError::Geometry("video buffer length overflow".into()))?;
    if raw_frames.len() != expected_len {
        return Err(MediaError::Geometry(format!(
            "video RGB buffer length {} != expected {} ({num_frames} frames of {src_w}x{src_h}x3)",
            raw_frames.len(),
            expected_len
        )));
    }
    let dst_frame_len = (dst_w as usize)
        .checked_mul(dst_h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("output video frame dimensions overflow".into()))?;
    let total_dst = frame_indices
        .len()
        .checked_mul(dst_frame_len)
        .ok_or_else(|| MediaError::Geometry("output video buffer length overflow".into()))?;
    let mut resized = Vec::with_capacity(total_dst);
    let mut last_fitted: Option<(usize, Vec<u8>)> = None;
    for &src_idx in frame_indices {
        if src_idx >= num_frames {
            return Err(MediaError::Geometry(format!(
                "frame index {src_idx} out of bounds for {num_frames} frames"
            )));
        }
        if let Some((prev_idx, ref prev_buf)) = last_fitted
            && prev_idx == src_idx
        {
            resized.extend_from_slice(prev_buf);
            continue;
        }
        let slice = &raw_frames[src_idx * src_frame_len..(src_idx + 1) * src_frame_len];
        let fitted = match fit {
            FrameFit::Cover => cover(slice, src_w, src_h, dst_w, dst_h)?,
            FrameFit::CoverNearestFour => cover_nearest_four(slice, src_w, src_h, dst_w, dst_h)?,
            FrameFit::CoverWithin(max_r) => {
                cover_within_aspect(slice, src_w, src_h, dst_w, dst_h, max_r)?
            }
            FrameFit::Stretch => resize_lanczos3_rgb8(
                slice,
                src_w as usize,
                src_h as usize,
                dst_w as usize,
                dst_h as usize,
                RoundingMode::HalfAwayFromZero,
            )?,
        };
        resized.extend_from_slice(&fitted);
        last_fitted = Some((src_idx, fitted));
    }
    Ok(resized)
}

/// Causal video VAE frame-count grid `stride * n + offset` (e.g. `17n + 5` for MiniMax-H3,
/// `8n + 1` for LTX-2.5, `4n + 1` for Kandinsky-6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameGrid {
    pub stride: u32,
    pub offset: u32,
    pub min_frames: u32,
    pub max_frames: u32,
}

impl FrameGrid {
    #[inline]
    pub const fn new(stride: u32, offset: u32, min_frames: u32, max_frames: u32) -> Self {
        Self {
            stride,
            offset,
            min_frames,
            max_frames,
        }
    }

    /// Snap `frames` *up* onto the smallest `stride * n + offset >= frames` (`n >= 0`).
    #[inline]
    pub const fn snap_up(&self, frames: u32) -> u32 {
        if self.stride == 0 {
            return frames;
        }
        let base = if frames < self.offset {
            self.offset
        } else {
            frames
        };
        let off = self.offset % self.stride;
        let rem = (off + self.stride - (base % self.stride)) % self.stride;
        base.saturating_add(rem)
    }

    /// Snap `frames` *down* onto the largest `stride * n + offset <= frames` with `n >= min_chunks`.
    #[inline]
    pub const fn snap_down(&self, frames: u32, min_chunks: u32) -> u32 {
        if self.stride == 0 {
            return frames;
        }
        let chunks = frames.saturating_sub(self.offset) / self.stride;
        let k = if chunks < min_chunks {
            min_chunks
        } else {
            chunks
        };
        k.saturating_mul(self.stride).saturating_add(self.offset)
    }

    /// Clamp an already-aligned frame count into `[self.min_frames..=self.max_frames]`.
    #[inline]
    pub const fn clamp_aligned(&self, aligned: u32) -> u32 {
        if aligned < self.min_frames {
            self.min_frames
        } else if aligned > self.max_frames {
            self.max_frames
        } else {
            aligned
        }
    }

    /// Snap `frames` up onto the grid and clamp into `[self.min_frames..=self.max_frames]`.
    #[inline]
    pub const fn align_clamped(&self, frames: u32) -> u32 {
        self.clamp_aligned(self.snap_up(frames))
    }
}

/// How many frames a clip of `num_frames` at `src_fps` has at `target_fps`.
pub fn resample_frame_count_at_fps(
    num_frames: usize,
    src_fps: f64,
    target_fps: u32,
) -> Option<usize> {
    if num_frames == 0 || target_fps == 0 {
        return None;
    }
    if !src_fps.is_finite() || src_fps <= 0.0 {
        return Some(num_frames);
    }
    Some(((num_frames as f64) / src_fps * f64::from(target_fps)).round().max(1.0) as usize)
}

/// Clamp `(width, height)` so its aspect ratio stays within `[1 / max_ratio ..= max_ratio]`.
#[inline]
pub const fn clamp_aspect_dims(width: u32, height: u32, max_ratio: u32) -> (u32, u32) {
    let max_w = max_ratio.saturating_mul(height);
    let max_h = max_ratio.saturating_mul(width);
    (
        if width < max_w { width } else { max_w },
        if height < max_h { height } else { max_h },
    )
}

/// Sample video frame indices uniformly from `num_frames` at `fps` onto `sample_fps`
/// (banker-rounded, deduplicated) and compute midpoint timestamps for each `temporal_patch` block
/// (padding a trailing partial block by repeating the last timestamp).
pub fn sample_uniform_video_frames(
    num_frames: usize,
    fps: f64,
    sample_fps: f64,
    temporal_patch: usize,
) -> Result<(Vec<usize>, Vec<f64>)> {
    if !fps.is_finite()
        || !sample_fps.is_finite()
        || fps <= 0.0
        || sample_fps <= 0.0
        || temporal_patch == 0
    {
        return Err(MediaError::Config(
            "fps, sample_fps, and temporal_patch must be positive".into(),
        ));
    }
    let stride = fps / sample_fps;
    let mut indices = Vec::new();
    let mut cursor = 0.0_f64;
    while (cursor.round_ties_even() as usize) < num_frames {
        let idx = cursor.round_ties_even() as usize;
        if indices.last().copied() != Some(idx) {
            indices.push(idx);
        }
        cursor += stride;
    }
    if indices.len() < temporal_patch {
        let minimum = (((temporal_patch - 1) as f64) * stride).round_ties_even() as usize + 1;
        return Err(MediaError::Geometry(format!(
            "a reference video must run at least {minimum} frames at {fps} fps for {sample_fps} fps sampling with temporal_patch={temporal_patch}, got {num_frames}"
        )));
    }
    let mut timestamps: Vec<f64> = (0..indices.len())
        .map(|i| (i as f64) / sample_fps)
        .collect();
    let rem = timestamps.len() % temporal_patch;
    if rem != 0 {
        let last = *timestamps.last().expect("non-empty timestamps");
        timestamps.extend(std::iter::repeat_n(last, temporal_patch - rem));
    }
    let block_timestamps = timestamps
        .chunks_exact(temporal_patch)
        .map(|chunk| (chunk[0] + chunk[temporal_patch - 1]) / 2.0)
        .collect();
    Ok((indices, block_timestamps))
}

/// Streaming frame-chunk window slicer selecting `[prefix_frames .. delivery_end)` out of
/// `sample_frames` total decoded frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeliveredFrameSlicer {
    pub prefix_frames: u32,
    pub delivery_end: u32,
    pub sample_frames: u32,
    pub seen: u32,
    pub delivered: u32,
}

impl DeliveredFrameSlicer {
    #[inline]
    pub const fn new(prefix_frames: u32, delivery_end: u32, sample_frames: u32) -> Self {
        Self {
            prefix_frames,
            delivery_end,
            sample_frames,
            seen: 0,
            delivered: 0,
        }
    }

    /// Given a decoded chunk of `chunk_frames`, return the local `[start..end)` range to emit.
    pub fn push_range(&mut self, chunk_frames: u32) -> std::ops::Range<usize> {
        let start = self.prefix_frames.saturating_sub(self.seen).min(chunk_frames);
        let end = self
            .delivery_end
            .saturating_sub(self.seen)
            .min(chunk_frames)
            .max(start);
        self.seen = self.seen.saturating_add(chunk_frames);
        self.delivered = self.delivered.saturating_add(end - start);
        (start as usize)..(end as usize)
    }

    /// Verify exact sampled & delivered frame counts at stream end.
    pub fn finish(&self) -> Result<u32> {
        let expected = self.delivery_end.saturating_sub(self.prefix_frames);
        if self.seen != self.sample_frames || self.delivered != expected {
            return Err(MediaError::Geometry(format!(
                "streamed frame count mismatch: seen {} (expected {}), delivered {} (expected {})",
                self.seen, self.sample_frames, self.delivered, expected
            )));
        }
        Ok(self.delivered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_grid_aspect_clamp_and_slicer_invariants() {
        let h3 = FrameGrid::new(17, 5, 124, 362);
        assert_eq!(h3.snap_up(1), 5);
        assert_eq!(h3.snap_up(120), 124);
        assert_eq!(h3.snap_up(360), 362);
        assert_eq!(h3.snap_down(38, 1), 22);
        assert_eq!(h3.snap_down(39, 1), 39);
        assert_eq!(h3.align_clamped(50), 124);
        assert_eq!(h3.align_clamped(500), 362);

        let ltx = FrameGrid::new(8, 1, 9, 257);
        assert_eq!(ltx.snap_up(1), 1);
        assert_eq!(ltx.snap_up(2), 9);
        assert_eq!(ltx.snap_up(121), 121);

        assert_eq!(resample_frame_count_at_fps(120, 24.0, 24), Some(120));
        assert_eq!(resample_frame_count_at_fps(150, 30.0, 24), Some(120));
        assert_eq!(resample_frame_count_at_fps(0, 24.0, 24), None);

        assert_eq!(clamp_aspect_dims(4000, 100, 4), (400, 100));

        let (idx, ts) = sample_uniform_video_frames(36, 24.0, 2.0, 2).unwrap();
        assert_eq!(idx, vec![0, 12, 24]);
        assert_eq!(ts.len(), 2);
        assert!((ts[0] - 0.25).abs() < 1e-9);
        assert!((ts[1] - 1.0).abs() < 1e-9);

        let mut slicer = DeliveredFrameSlicer::new(22, 146, 158);
        assert_eq!(slicer.push_range(30), 22..30);
        assert_eq!(slicer.push_range(128), 0..116);
        assert_eq!(slicer.finish().unwrap(), 124);
    }

    #[test]
    fn size_rule_snaps_clamps_and_avoids_u32_truncation() {
        let flux2 = SizeRule::new(16, 64, 4096);
        let (w, h, warn) = flux2.snap_explicit_size(1000, 1000);
        assert_eq!((w, h), (1008, 1008));
        assert!(warn.is_some());
        assert!(warn.unwrap().contains("1000x1000"));

        let qwen = SizeRule::new(32, 64, 4096);
        let (w, h, warn) = qwen.snap_explicit_size(1000, 1000);
        assert_eq!((w, h), (992, 992));
        assert!(warn.is_some());

        let (w, h, warn) = flux2.snap_explicit_size(5000, 1000);
        assert_eq!((w, h), (4096, 1008));
        assert!(warn.is_some());

        // u64 values above u32::MAX must clamp cleanly to max_side, never truncate to 0!
        let (w, h, warn) = flux2.snap_explicit_size(1u64 << 32, u64::MAX);
        assert_eq!((w, h), (4096, 4096));
        assert!(warn.is_some());

        // Already valid aligned size produces no warning.
        let (w, h, warn) = flux2.snap_explicit_size(1024, 1024);
        assert_eq!((w, h), (1024, 1024));
        assert!(warn.is_none());
    }

    #[test]
    fn video_canvas_inherits_portrait_first_frame_and_honors_explicit_aspect() {
        let ltx_720 = VideoCanvasRule::new(
            SizeRule::new(64, 64, 4096).with_aspect_bounds(0.5, 2.0),
            1280,
            704,
        );
        // No aspect ratio, no first frame -> default landscape.
        assert_eq!(video_canvas(ltx_720, None, None), (1280, 704));
        // Portrait 1080x1920 first frame, no aspect ratio -> portrait 9:16!
        let (w, h) = video_canvas(ltx_720, None, Some((1080, 1920)));
        assert_eq!((w, h), (704, 1280));
        assert!(h > w);
        // Explicit aspect_ratio overrides first frame.
        let (w, h) = video_canvas(ltx_720, Some((16.0, 9.0)), Some((1080, 1920)));
        assert!(w > h);
    }

    #[test]
    fn cover_preserves_aspect_without_stretching() {
        // 200x100 image: left 50 cols red, center 100 cols green, right 50 cols blue.
        let mut src = vec![0u8; 200 * 100 * 3];
        for y in 0..100 {
            for x in 0..200 {
                let idx = (y * 200 + x) * 3;
                if x < 50 {
                    src[idx] = 255;
                } else if x < 150 {
                    src[idx + 1] = 255;
                } else {
                    src[idx + 2] = 255;
                }
            }
        }
        // Cover-crop into 100x100 square -> must keep ONLY the center 100x100 green square!
        let out = cover(&src, 200, 100, 100, 100).unwrap();
        assert_eq!(out.len(), 100 * 100 * 3);
        let center_px = &out[(50 * 100 + 50) * 3..(50 * 100 + 50) * 3 + 3];
        let edge_px = &out[(50 * 100 + 2) * 3..(50 * 100 + 2) * 3 + 3];
        assert!(center_px[1] > 240 && center_px[0] < 10 && center_px[2] < 10);
        assert!(edge_px[1] > 240 && edge_px[0] < 10 && edge_px[2] < 10);

        // Aspect clamp + resampled frame fitting with duplicate-index caching.
        let wide = vec![128u8; 64 * 8 * 3]; // 8:1 aspect -> clamps to 32x8 at max_ratio=4
        let clamped = cover_within_aspect(&wide, 64, 8, 16, 8, 4).unwrap();
        assert_eq!(clamped.len(), 16 * 8 * 3);

        let mut two_frames = vec![10u8; 8 * 8 * 3];
        two_frames.extend(vec![200u8; 8 * 8 * 3]);
        let resampled =
            fit_resampled_rgb8_frames(&two_frames, 2, &[0, 0, 1], (8, 8), (4, 4), FrameFit::Cover).unwrap();
        assert_eq!(resampled.len(), 3 * 4 * 4 * 3);
        assert_eq!(&resampled[..4 * 4 * 3], &resampled[4 * 4 * 3..2 * 4 * 4 * 3]);
        assert!(resampled[2 * 4 * 4 * 3] > 180);
        assert!(fit_resampled_rgb8_frames(&two_frames, 2, &[2], (8, 8), (4, 4), FrameFit::Cover).is_err());
    }

    /// The numbers are those of `resize_and_center_crop` in Lightricks' `ltx_pipelines`, rounded.
    #[test]
    fn a_frame_by_its_four_nearest_pixels_is_pytorchs() {
        let picture: Vec<u8> = (0..7).flat_map(|y| (0..10).flat_map(move |x| (0..3).map(move |c| ((x * x * 7 + y * 31 + c * 50) % 256) as u8))).collect();
        let fitted = |size| fit_resampled_rgb8_frames(&picture, 1, &[0], (10, 7), size, FrameFit::CoverNearestFour).unwrap();
        assert_eq!(fitted((4, 2)), [26, 76, 126, 96, 146, 196, 125, 69, 97, 178, 100, 86, 98, 148, 198, 168, 218, 12, 70, 120, 170, 59, 109, 159]);
        assert_eq!(fitted((3, 4)), [
            40, 90, 140, 107, 157, 207, 180, 113, 56, 94, 144, 194, 162, 212, 80, 160, 61, 111, 148, 198, 248, 216, 116, 60, 65, 115, 165, 202, 92, 46, 99, 64, 114, 119, 169, 166,
        ]);
    }

    #[test]
    fn cap_reference_video_size_downscales_only_and_matches_adapt_canvas() {
        // 4K and 1080p 16:9 cap cleanly to 1344x768.
        assert_eq!(cap_reference_video_size(3840, 2160, 1344, 768, 32), (1344, 768));
        assert_eq!(cap_reference_video_size(1920, 1080, 1344, 768, 32), (1344, 768));
        // Order-independent max canvas bounds.
        assert_eq!(cap_reference_video_size(1920, 1080, 768, 1344, 32), (1344, 768));

        // 720p 16:9 is NEVER upscaled to 1344x768 (720/32 = 22.5 -> ties-to-even 22 * 32 = 704).
        assert_eq!(cap_reference_video_size(1280, 720, 1344, 768, 32), (1280, 704));
        assert_eq!(cap_reference_video_size(720, 1280, 1344, 768, 32), (704, 1280));

        // 480p stays unchanged when already aligned, or snaps to nearest multiple without upscaling.
        assert_eq!(cap_reference_video_size(640, 480, 1344, 768, 32), (640, 480));
        assert_eq!(cap_reference_video_size(854, 480, 1344, 768, 32), (864, 480));

        // 9:16 portrait 1080x1920 caps to 768x1344.
        assert_eq!(cap_reference_video_size(1080, 1920, 1344, 768, 32), (768, 1344));

        // Square: oversized downscales to 768x768; smaller stays un-upscaled.
        assert_eq!(cap_reference_video_size(2048, 2048, 1344, 768, 32), (768, 768));
        assert_eq!(cap_reference_video_size(1024, 1024, 1344, 768, 32), (768, 768));
        assert_eq!(cap_reference_video_size(512, 512, 1344, 768, 32), (512, 512));

        // Minimum multiple clamp and zero-dimension safety.
        assert_eq!(cap_reference_video_size(16, 12, 1344, 768, 32), (32, 32));
        assert_eq!(cap_reference_video_size(1, 1, 1344, 768, 32), (32, 32));
        assert_eq!(cap_reference_video_size(0, 720, 1344, 768, 32), (32, 32));

        // Extreme unclamped aspect ratios stay strictly within max_w * max_h even when the short
        // edge clamps up to `multiple`.
        let (ext_w, ext_h) = cap_reference_video_size(100_000, 10, 1344, 768, 32);
        assert_eq!((ext_w, ext_h), (32_256, 32));
        assert!(u64::from(ext_w) * u64::from(ext_h) <= 1344 * 768);
        let (ext_tw, ext_th) = cap_reference_video_size(10, 100_000, 1344, 768, 32);
        assert_eq!((ext_tw, ext_th), (32, 32_256));
        assert!(u64::from(ext_tw) * u64::from(ext_th) <= 1344 * 768);

        // Reusable across non-H3 canvases (e.g. LTX-2.5 1280x704 grid 64).
        assert_eq!(cap_reference_video_size(3840, 2160, 1280, 704, 64), (1280, 704));
        assert_eq!(cap_reference_video_size(640, 448, 1280, 704, 64), (640, 448));

        // Combined frame-prep helper downscales oversized input, preserves smaller input, and
        // enforces strict post-snap aspect ratio bounds under `FrameFit::CoverWithin`.
        let big = vec![96u8; 128 * 64 * 3];
        let (big_dst, big_out) = fit_capped_reference_rgb8_frames(
            &big,
            1,
            &[0],
            (128, 64),
            (64, 32),
            16,
            FrameFit::Cover,
        )
        .unwrap();
        assert_eq!(big_dst, (64, 32));
        assert_eq!(big_out.len(), 64 * 32 * 3);

        let small = vec![42u8; 48 * 32 * 3];
        let (small_dst, small_out) = fit_capped_reference_rgb8_frames(
            &small,
            1,
            &[0],
            (48, 32),
            (1344, 768),
            16,
            FrameFit::CoverWithin(4),
        )
        .unwrap();
        assert_eq!(small_dst, (48, 32));
        assert_eq!(small_out.len(), 48 * 32 * 3);

        let skinny = vec![77u8; 256 * 47 * 3];
        let (skinny_dst, skinny_out) = fit_capped_reference_rgb8_frames(
            &skinny,
            1,
            &[0],
            (256, 47),
            (1344, 768),
            32,
            FrameFit::CoverWithin(4),
        )
        .unwrap();
        assert_eq!(skinny_dst, (128, 32));
        assert!(skinny_dst.0 <= skinny_dst.1 * 4);
        assert_eq!(skinny_out.len(), 128 * 32 * 3);
    }
}
