//! Shared canvas fitting, cover-cropping, video canvas resolution, and explicit size
//! snapping/clamping rules (`cr-357`, `cr-366`).

use crate::resize::{RoundingMode, resize_cover_crop_rgb8};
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

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
