//! Aspect-ratio parsing, grid-aligned canvas snapping/fitting, short-edge bounding, and
//! standard 1080p/1440p/2160p resolution tier sizing.

use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

/// Binary megapixel (`1 << 20 = 1_048_576` pixels).
pub const BINARY_MEGAPIXEL: f64 = (1u32 << 20) as f64;

/// Default output canvas area in binary megapixels (`4.0 MP`, e.g. `2048×2048` for `1:1`)
/// across all Cozy image generation and editing models (Owner decision 2026-12-18).
pub const DEFAULT_IMAGE_MEGAPIXELS: f64 = 4.0;

/// Parse a `W:H` aspect-ratio string into positive finite `(w, h)` components.
pub fn parse_aspect_pair(raw: &str) -> Result<(f64, f64)> {
    let Some((ws, hs)) = raw.split_once(':') else {
        return Err(MediaError::Config(format!(
            "invalid `aspect_ratio` {raw:?}; expected `W:H`"
        )));
    };
    let w: f64 = ws
        .trim()
        .parse()
        .map_err(|_| MediaError::Config(format!("invalid `aspect_ratio` width in {raw:?}")))?;
    let h: f64 = hs
        .trim()
        .parse()
        .map_err(|_| MediaError::Config(format!("invalid `aspect_ratio` height in {raw:?}")))?;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Err(MediaError::Config(format!(
            "`aspect_ratio` {raw:?} components must be finite and positive"
        )));
    }
    Ok((w, h))
}

/// Resolve a `W:H` aspect-ratio string to canonical ~1 MP 32-px-aligned `(width, height)`
/// dimensions (using the exact 9-entry preset table plus dynamic 1024² fallback).
pub fn resolve_standard_aspect_ratio(raw: &str) -> Result<(u32, u32)> {
    match raw {
        "1:1" => Ok((1024, 1024)),
        "16:9" => Ok((1344, 768)),
        "9:16" => Ok((768, 1344)),
        "4:3" => Ok((1152, 896)),
        "3:4" => Ok((896, 1152)),
        "3:2" => Ok((1216, 832)),
        "2:3" => Ok((832, 1216)),
        "21:9" => Ok((1536, 640)),
        "9:21" => Ok((640, 1536)),
        other => {
            let (w, h) = parse_aspect_pair(other)?;
            let target_area = 1024.0 * 1024.0;
            let scale = (target_area / (w * h)).sqrt();
            let round32 = |v: f64| (((v / 32.0).round() as u32).max(2) * 32).clamp(64, 4096);
            Ok((round32(w * scale), round32(h * scale)))
        }
    }
}

/// Round `v` to the nearest positive multiple of `multiple` (minimum `1 * multiple`).
#[inline]
pub fn snap_to_multiple(v: u32, multiple: u32) -> u32 {
    let m = multiple.max(1);
    let rounded = ((f64::from(v) / f64::from(m)).round() as u32).max(1);
    rounded.saturating_mul(m)
}

/// Grid & aspect/area envelope specification for aspect-ratio canvas snapping (`minimax-h3-image`,
/// `p-h3-image`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AspectGridSpec {
    pub grid: u32,
    pub min_side: u32,
    pub max_side: u32,
    pub min_megapixels: f64,
    pub max_megapixels: f64,
    pub min_aspect: f64,
    pub max_aspect: f64,
}

impl AspectGridSpec {
    /// Validate that grid, side, megapixel, and aspect bounds are well-formed.
    pub fn validate(&self) -> Result<()> {
        if self.grid == 0 || self.min_side == 0 || self.min_side > self.max_side {
            return Err(MediaError::Config(format!(
                "invalid AspectGridSpec grid={} side bounds [{}..={}]",
                self.grid, self.min_side, self.max_side
            )));
        }
        if !self.min_megapixels.is_finite()
            || !self.max_megapixels.is_finite()
            || self.min_megapixels <= 0.0
            || self.min_megapixels > self.max_megapixels
        {
            return Err(MediaError::Config(format!(
                "invalid AspectGridSpec megapixel bounds [{}..={}]",
                self.min_megapixels, self.max_megapixels
            )));
        }
        if !self.min_aspect.is_finite()
            || !self.max_aspect.is_finite()
            || self.min_aspect <= 0.0
            || self.min_aspect > self.max_aspect
        {
            return Err(MediaError::Config(format!(
                "invalid AspectGridSpec aspect bounds [{}..={}]",
                self.min_aspect, self.max_aspect
            )));
        }
        Ok(())
    }

    /// Snap `(aspect_w, aspect_h)` at `megapixels` (binary `1 << 20` MP) onto `self.grid`,
    /// refusing out-of-range megapixels or aspect ratios.
    pub fn snap_canvas(&self, aspect_w: f64, aspect_h: f64, megapixels: f64) -> Result<(u32, u32)> {
        self.validate()?;
        if !aspect_w.is_finite() || !aspect_h.is_finite() || aspect_w <= 0.0 || aspect_h <= 0.0 {
            return Err(MediaError::Config(format!(
                "aspect ratio ({aspect_w}:{aspect_h}) must be positive and finite"
            )));
        }
        if !megapixels.is_finite()
            || megapixels < self.min_megapixels
            || megapixels > self.max_megapixels
        {
            return Err(MediaError::Config(format!(
                "megapixels ({megapixels}) must be in [{}..={}]",
                self.min_megapixels, self.max_megapixels
            )));
        }
        let ratio = aspect_w / aspect_h;
        if ratio < self.min_aspect - 1e-9 || ratio > self.max_aspect + 1e-9 {
            return Err(MediaError::Config(format!(
                "aspect ratio ({ratio:.4}) outside [{:.4}..={:.4}]",
                self.min_aspect, self.max_aspect
            )));
        }
        Ok(self.snap_clamped(ratio, megapixels))
    }

    /// Clamp `(aspect_w / aspect_h)` and `megapixels` into `[min..=max]` and snap onto `self.grid`.
    pub fn fit_canvas(&self, aspect_w: f64, aspect_h: f64, megapixels: f64) -> Result<(u32, u32)> {
        self.validate()?;
        if !aspect_w.is_finite() || !aspect_h.is_finite() || aspect_w <= 0.0 || aspect_h <= 0.0 {
            return Err(MediaError::Config(format!(
                "aspect ratio ({aspect_w}:{aspect_h}) must be positive and finite"
            )));
        }
        if !megapixels.is_finite() || megapixels <= 0.0 {
            return Err(MediaError::Config(format!(
                "megapixels ({megapixels}) must be positive and finite"
            )));
        }
        let ratio = (aspect_w / aspect_h).clamp(self.min_aspect, self.max_aspect);
        let mp = megapixels.clamp(self.min_megapixels, self.max_megapixels);
        Ok(self.snap_clamped(ratio, mp))
    }

    #[inline]
    fn snap_clamped(&self, ratio: f64, megapixels: f64) -> (u32, u32) {
        let pixels = megapixels * BINARY_MEGAPIXEL;
        let g = f64::from(self.grid);
        let w = ((((pixels * ratio).sqrt() / g).round_ties_even() as u32) * self.grid)
            .clamp(self.min_side, self.max_side);
        let h = ((((pixels / ratio).sqrt() / g).round_ties_even() as u32) * self.grid)
            .clamp(self.min_side, self.max_side);
        (w, h)
    }
}

/// If `min(width, height)` lies in `[edges.0, edges.1]`, returns `(width, height)` unchanged;
/// otherwise scales proportionally to the nearer bound with both sides snapped to `grid`.
pub fn bound_short_edge(
    width: u32,
    height: u32,
    edges: (u32, u32),
    grid: u32,
) -> Result<(u32, u32)> {
    if width == 0 || height == 0 {
        return Err(MediaError::Geometry(format!(
            "bound_short_edge requires positive dimensions, got ({width}x{height})"
        )));
    }
    if edges.0 == 0 || edges.0 > edges.1 || grid == 0 {
        return Err(MediaError::Config(format!(
            "bound_short_edge invalid edges {edges:?} or grid {grid}"
        )));
    }
    let short = width.min(height);
    if short >= edges.0 && short <= edges.1 {
        return Ok((width, height));
    }
    let target = if short < edges.0 { edges.0 } else { edges.1 };
    let scale = f64::from(target) / f64::from(short);
    let g = f64::from(grid);
    let w = (((f64::from(width) * scale / g).round_ties_even() as u32) * grid).max(grid);
    let h = (((f64::from(height) * scale / g).round_ties_even() as u32) * grid).max(grid);
    Ok((w, h))
}

/// Scale `(width, height)` at its own ratio into `[low_pixels..=high_pixels]`, rounding both sides
/// to `grid`.
pub fn size_in_range(
    width: u32,
    height: u32,
    low_pixels: u64,
    high_pixels: u64,
    grid: u32,
) -> Result<(u32, u32)> {
    if width == 0 || height == 0 || low_pixels == 0 || low_pixels > high_pixels || grid == 0 {
        return Err(MediaError::Geometry(format!(
            "size_in_range invalid args: ({width}x{height}), [{low_pixels}..={high_pixels}], grid={grid}"
        )));
    }
    let area = f64::from(width) * f64::from(height);
    let clamped = area.clamp(low_pixels as f64, high_pixels as f64);
    let scale = (clamped / area).sqrt();
    let g = f64::from(grid);
    let w = (((f64::from(width) * scale / g).round_ties_even() as u32) * grid).max(grid);
    let h = (((f64::from(height) * scale / g).round_ties_even() as u32) * grid).max(grid);
    Ok((w, h))
}

/// Resize `(width, height)` to approximately `target_pixels` on `grid`, keeping the size unchanged
/// if already on-grid and within ±20% of `target_pixels`.
pub fn size_at_area(
    width: u32,
    height: u32,
    target_pixels: u64,
    grid: u32,
) -> Result<(u32, u32)> {
    if width == 0 || height == 0 || target_pixels == 0 || grid == 0 {
        return Err(MediaError::Geometry(format!(
            "size_at_area invalid args: ({width}x{height}), target={target_pixels}, grid={grid}"
        )));
    }
    let area = f64::from(width) * f64::from(height);
    let tp = target_pixels as f64;
    if width.is_multiple_of(grid)
        && height.is_multiple_of(grid)
        && (0.8 * tp..=1.2 * tp).contains(&area)
    {
        return Ok((width, height));
    }
    let ratio = f64::from(width) / f64::from(height);
    let g = f64::from(grid);
    let w = ((((tp * ratio).sqrt() / g).round_ties_even() as u32) * grid).max(grid);
    let h = ((((tp / ratio).sqrt() / g).round_ties_even() as u32) * grid).max(grid);
    Ok((w, h))
}

/// Standard 16:9 output resolution tier (`1080p`, `1440p`, `2160p`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolutionTier {
    /// 16:9 HD canvas (`1920 × 1080`).
    #[serde(rename = "1080p")]
    R1080p,
    /// 16:9 QHD canvas (`2560 × 1440`).
    #[serde(rename = "1440p")]
    R1440p,
    /// 16:9 UHD canvas (`3840 × 2160`).
    #[serde(rename = "2160p")]
    R2160p,
}

impl ResolutionTier {
    /// Parse `"1080p"`, `"1440p"`, or `"2160p"` (trimmed, ASCII case-insensitive).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1080p" => Some(Self::R1080p),
            "1440p" => Some(Self::R1440p),
            "2160p" => Some(Self::R2160p),
            _ => None,
        }
    }

    /// Canonical string label (`"1080p"`, `"1440p"`, or `"2160p"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::R1080p => "1080p",
            Self::R1440p => "1440p",
            Self::R2160p => "2160p",
        }
    }

    /// Short-edge height in pixels (`1080`, `1440`, or `2160`).
    #[inline]
    pub const fn edge(self) -> usize {
        self.canvas().1
    }

    /// 16:9 canvas `(width, height)` bounding output short side and total pixel area.
    #[inline]
    pub const fn canvas(self) -> (usize, usize) {
        match self {
            Self::R1080p => (1920, 1080),
            Self::R1440p => (2560, 1440),
            Self::R2160p => (3840, 2160),
        }
    }
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Parse optional `"W:H"` aspect string into reduced `(u32, u32)` within `[min_ratio..=max_ratio]`.
///
/// Empty/whitespace strings and `"preserve"` (case-insensitive) return `Ok(None)`.
pub fn parse_reduced_aspect_ratio(
    raw: &str,
    min_ratio: f64,
    max_ratio: f64,
) -> Result<Option<(u32, u32)>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("preserve") {
        return Ok(None);
    }
    if !min_ratio.is_finite()
        || !max_ratio.is_finite()
        || min_ratio <= 0.0
        || min_ratio > max_ratio
    {
        return Err(MediaError::Config(format!(
            "invalid aspect ratio bounds [{min_ratio}..={max_ratio}]"
        )));
    }
    let (aw, ah) = parse_aspect_pair(trimmed)?;
    let ratio = aw / ah;
    if !ratio.is_finite() || ratio < min_ratio || ratio > max_ratio {
        return Err(MediaError::Config(format!(
            "unsupported `aspect_ratio` {raw:?} (ratio {ratio:.3} must be in {min_ratio}..={max_ratio})"
        )));
    }
    let (norm_w, norm_h) = if aw <= 10_000.0 && ah <= 10_000.0 {
        (aw, ah)
    } else {
        (ratio, 1.0)
    };
    let w_scaled = (norm_w * 1000.0).round() as u64;
    let h_scaled = (norm_h * 1000.0).round() as u64;
    let g = gcd_u64(w_scaled.max(1), h_scaled.max(1));
    let w_u32 = u32::try_from((w_scaled / g).max(1))
        .map_err(|_| MediaError::Config(format!("`aspect_ratio` {raw:?} width overflows u32")))?;
    let h_u32 = u32::try_from((h_scaled / g).max(1))
        .map_err(|_| MediaError::Config(format!("`aspect_ratio` {raw:?} height overflows u32")))?;
    Ok(Some((w_u32, h_u32)))
}

/// Return `((fit_w, fit_h), (canvas_w, canvas_h))` with even H.264-safe dimensions.
///
/// Auto-rotates the 16:9 tier box to 9:16 for portrait sources (when `aspect_ratio` is `None`)
/// or portrait target aspect ratios (`aw < ah`), and fits wide ratios inside the landscape tier
/// box (e.g. at 1080p: `21:9` -> `1920×822`, `4:1` -> `1920×480`, `9:16` -> `1080×1920`).
pub fn fit_video_canvas(
    width: usize,
    height: usize,
    tier: ResolutionTier,
    aspect_ratio: Option<(u32, u32)>,
) -> Result<((usize, usize), (usize, usize))> {
    if width == 0 || height == 0 {
        return Err(MediaError::Config(format!(
            "fit_video_canvas requires positive dimensions, got ({width}, {height})"
        )));
    }
    if let Some((aw, ah)) = aspect_ratio
        && (aw == 0 || ah == 0)
    {
        return Err(MediaError::Config(format!(
            "fit_video_canvas requires positive aspect ratio parts, got {aw}:{ah}"
        )));
    }

    let base_canvas = tier.canvas();
    match aspect_ratio {
        None => {
            let (box_w, box_h) = if width >= height {
                base_canvas
            } else {
                (base_canvas.1, base_canvas.0)
            };
            let scale = (box_w as f64 / width as f64).min(box_h as f64 / height as f64);
            let fitted = (round_even(width as f64 * scale), round_even(height as f64 * scale));
            Ok((fitted, fitted))
        }
        Some((aw, ah)) => {
            let (box_w, box_h) = if aw >= ah {
                base_canvas
            } else {
                (base_canvas.1, base_canvas.0)
            };
            let c_scale = (box_w as f64 / f64::from(aw)).min(box_h as f64 / f64::from(ah));
            let (cw, ch) = (
                round_even(f64::from(aw) * c_scale),
                round_even(f64::from(ah) * c_scale),
            );
            Ok((fit_inside(width, height, (cw, ch)), (cw, ch)))
        }
    }
}

/// The longest side that hardware decoders for H.264 take, by their makers' figures.
const H264_LONGEST_SIDE: f64 = 4096.0;

/// [`fit_video_canvas`] with SeedVR2's sizes: an `aspect_ratio` wider than 16:9 or taller than 9:16 keeps `tier`'s number of
/// pixels, as upstream's `NaResize(mode="area")` does (at 1080p `21:9` -> `2200×942`, `4:1` -> `2880×720`), up to 4096 on the
/// longer side (at 2160p `21:9` -> `4096×1756`).
pub fn fit_video_canvas_by_area(
    width: usize,
    height: usize,
    tier: ResolutionTier,
    aspect_ratio: Option<(u32, u32)>,
) -> Result<((usize, usize), (usize, usize))> {
    let boxed = fit_video_canvas(width, height, tier, aspect_ratio)?;
    let (tier_w, tier_h) = tier.canvas();
    match aspect_ratio.map(|(aw, ah)| (f64::from(aw), f64::from(ah))) {
        Some((aw, ah)) if aw.max(ah) / aw.min(ah) > tier_w as f64 / tier_h as f64 => {
            let scale = ((tier_w * tier_h) as f64 / (aw * ah)).sqrt().min(H264_LONGEST_SIDE / aw.max(ah));
            let canvas = (round_even(aw * scale), round_even(ah * scale));
            Ok((fit_inside(width, height, canvas), canvas))
        }
        _ => Ok(boxed),
    }
}

fn round_even(v: f64) -> usize {
    (2 * ((v / 2.0).round() as usize)).max(2)
}

/// The largest even size of `width`:`height`'s shape inside `canvas`.
fn fit_inside(width: usize, height: usize, canvas: (usize, usize)) -> (usize, usize) {
    let scale = (canvas.0 as f64 / width as f64).min(canvas.1 as f64 / height as f64);
    let side = |side: usize, limit: usize| round_even(side as f64 * scale).min(limit);
    (side(width, canvas.0), side(height, canvas.1))
}

/// Output `(width, height)` preserving aspect ratio with short side at `resolution`'s edge,
/// capped to the pixel area of that resolution's 16:9 canvas (e.g., 21:9 at 2160p -> `4399 × 1885`).
pub fn picture_size(
    width: usize,
    height: usize,
    resolution: ResolutionTier,
) -> Result<(usize, usize)> {
    if width == 0 || height == 0 {
        return Err(MediaError::Config(format!(
            "picture_size requires positive dimensions, got {width}x{height}"
        )));
    }
    let (cw, ch) = resolution.canvas();
    let w = width as f64;
    let h = height as f64;
    let short_scale = (ch as f64) / w.min(h);
    let area_scale = (((cw as f64) * (ch as f64)) / (w * h)).sqrt();
    let scale = short_scale.min(area_scale);
    let out_w = (w * scale).round_ties_even().max(2.0) as usize;
    let out_h = (h * scale).round_ties_even().max(2.0) as usize;
    Ok((out_w, out_h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_resolve_aspect_ratios() {
        assert_eq!(parse_aspect_pair("16:9").unwrap(), (16.0, 9.0));
        assert_eq!(parse_aspect_pair(" 2.39 : 1 ").unwrap(), (2.39, 1.0));
        assert!(parse_aspect_pair("16x9").is_err());
        assert!(parse_aspect_pair("0:9").is_err());
        assert!(parse_aspect_pair("NaN:1").is_err());

        assert_eq!(parse_reduced_aspect_ratio("", 0.25, 4.0).unwrap(), None);
        assert_eq!(parse_reduced_aspect_ratio("preserve", 0.25, 4.0).unwrap(), None);
        assert_eq!(parse_reduced_aspect_ratio("32:18", 0.25, 4.0).unwrap(), Some((16, 9)));
        assert_eq!(parse_reduced_aspect_ratio("2.39:1", 0.25, 4.0).unwrap(), Some((239, 100)));
        assert!(parse_reduced_aspect_ratio("5:1", 0.25, 4.0).is_err());
        assert!(parse_reduced_aspect_ratio("1:5", 0.25, 4.0).is_err());

        assert_eq!(resolve_standard_aspect_ratio("16:9").unwrap(), (1344, 768));
        assert_eq!(resolve_standard_aspect_ratio("1:1").unwrap(), (1024, 1024));
        let (w, h) = resolve_standard_aspect_ratio("5:4").unwrap();
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert_eq!(snap_to_multiple(1, 32), 32);
        assert_eq!(snap_to_multiple(50, 32), 64);
    }

    #[test]
    fn grid_spec_bounds_and_resolution_tiers() {
        let spec = AspectGridSpec {
            grid: 32,
            min_side: 512,
            max_side: 8192,
            min_megapixels: 4.0,
            max_megapixels: 20.0,
            min_aspect: 9.0 / 21.0,
            max_aspect: 21.0 / 9.0,
        };
        assert_eq!(spec.snap_canvas(1.0, 1.0, 16.0).unwrap(), (4096, 4096));
        assert!(spec.snap_canvas(1.0, 1.0, 2.0).is_err());
        assert_eq!(spec.fit_canvas(10.0, 1.0, 1.0).unwrap().0 % 32, 0);

        assert_eq!(bound_short_edge(1200, 1600, (1024, 2048), 32).unwrap(), (1200, 1600));
        assert_eq!(bound_short_edge(512, 1024, (1024, 2048), 32).unwrap(), (1024, 2048));
        assert_eq!(picture_size(21, 9, ResolutionTier::R2160p).unwrap(), (4399, 1885));
        assert_eq!(picture_size(16, 9, ResolutionTier::R1080p).unwrap(), (1920, 1080));
        assert_eq!(picture_size(225, 225, ResolutionTier::R2160p).unwrap(), (2160, 2160));
        assert_eq!(picture_size(900, 1600, ResolutionTier::R2160p).unwrap(), (2160, 3840));

        assert_eq!(ResolutionTier::parse("1080p"), Some(ResolutionTier::R1080p));
        assert_eq!(ResolutionTier::parse(" 1440P "), Some(ResolutionTier::R1440p));
        assert_eq!(ResolutionTier::parse("2160p"), Some(ResolutionTier::R2160p));
        assert_eq!(ResolutionTier::parse("720p"), None);
        assert_eq!(ResolutionTier::R1080p.as_str(), "1080p");
        assert_eq!(ResolutionTier::R1440p.edge(), 1440);
        assert_eq!(ResolutionTier::R2160p.edge(), 2160);

        // Video canvas fitting: auto-rotates 16:9 tier box to 9:16 for portrait sources/canvases,
        // and keeps wide CinemaScope/panoramic aspect ratios bounded to the tier's long edge.
        assert_eq!(
            fit_video_canvas(480, 270, ResolutionTier::R1080p, None).unwrap(),
            ((1920, 1080), (1920, 1080))
        );
        assert_eq!(
            fit_video_canvas(480, 480, ResolutionTier::R1080p, Some((16, 9))).unwrap(),
            ((1080, 1080), (1920, 1080))
        );
        assert!(fit_video_canvas(0, 270, ResolutionTier::R1080p, None).is_err());
        assert!(fit_video_canvas(480, 270, ResolutionTier::R1080p, Some((16, 0))).is_err());
        // Portrait source rotates the tier box to 9:16.
        assert_eq!(
            fit_video_canvas(270, 480, ResolutionTier::R1080p, None).unwrap(),
            ((1080, 1920), (1080, 1920))
        );
        // Custom portrait 9:16 canvas rotates the tier box to 9:16.
        assert_eq!(
            fit_video_canvas(480, 270, ResolutionTier::R1080p, Some((9, 16))).unwrap(),
            ((1080, 608), (1080, 1920))
        );
        // Wide custom ratios stay bounded to the 1080p long edge (1920).
        assert_eq!(
            fit_video_canvas(480, 270, ResolutionTier::R1080p, Some((21, 9))).unwrap(),
            ((1462, 822), (1920, 822))
        );
        assert_eq!(
            fit_video_canvas(480, 270, ResolutionTier::R1080p, Some((4, 1))).unwrap(),
            ((854, 480), (1920, 480))
        );
        // By area only what is wider or taller than the tier, and only where a ratio is asked for.
        let (hd, uhd) = (ResolutionTier::R1080p, ResolutionTier::R2160p);
        for (source, tier, ratio, fitted, canvas) in [
            ((480, 270), hd, (21, 9), (1674, 942), (2200, 942)),
            ((480, 270), hd, (4, 1), (1280, 720), (2880, 720)),
            ((270, 480), hd, (1, 4), (720, 1280), (720, 2880)),
            ((480, 270), ResolutionTier::R1440p, (4, 1), (1706, 960), (3840, 960)),
            ((480, 270), uhd, (21, 9), (3122, 1756), (4096, 1756)),
            ((480, 270), uhd, (4, 1), (1820, 1024), (4096, 1024)),
            ((270, 480), uhd, (1, 4), (1024, 1820), (1024, 4096)),
        ] {
            assert_eq!(fit_video_canvas_by_area(source.0, source.1, tier, Some(ratio)).unwrap(), (fitted, canvas), "{tier:?} {ratio:?}");
        }
        for ratio in [None, Some((16, 9)), Some((4, 3)), Some((1, 1)), Some((3, 4)), Some((9, 16))] {
            for (w, h) in [(832, 480), (480, 832), (960, 240)] {
                assert_eq!(fit_video_canvas_by_area(w, h, hd, ratio).unwrap(), fit_video_canvas(w, h, hd, ratio).unwrap(), "{ratio:?}");
            }
        }
    }
}
