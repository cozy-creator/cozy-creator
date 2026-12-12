//! Tight reference face-crop extraction, Pass-2 zoomed detailer tile planning, and
//! landmark-aware soft feathered elliptical alpha mask generation.
//!
//! Strictly `#![forbid(unsafe_code)]`; uses `strassen-media` Lanczos-3 / bilinear resampling
//! and separable Gaussian blur primitives.

use std::f32::consts::PI;

use serde::{Deserialize, Serialize};
use strassen_media::{
    CropRegion, RgbImage, RoundingMode, crop_rgb_u8, gaussian_blur_mask_separable_f32,
    resize_bilinear_rgb8, resize_lanczos3_rgb8,
};

use crate::detector::DetectedFace;
use crate::{FaceDetailerError, Result};

/// Resampling filter used when resizing cropped face regions and zoomed tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResampleFilter {
    /// High-acuity separable Lanczos-3 resampling (default for facial detail preservation).
    #[default]
    Lanczos3,
    /// Fast bilinear resampling.
    Bilinear,
}

pub(crate) fn resize_rgb_image(
    image: &RgbImage,
    dst_w: usize,
    dst_h: usize,
    filter: ResampleFilter,
) -> Result<RgbImage> {
    if dst_w == 0 || dst_h == 0 {
        return Err(FaceDetailerError::Geometry(format!(
            "target resize dimensions must be non-zero, got {dst_w}x{dst_h}"
        )));
    }
    if image.width == dst_w && image.height == dst_h {
        return Ok(image.clone());
    }
    let data = match filter {
        ResampleFilter::Lanczos3 => resize_lanczos3_rgb8(
            &image.data,
            image.width,
            image.height,
            dst_w,
            dst_h,
            RoundingMode::HalfAwayFromZero,
        )?,
        ResampleFilter::Bilinear => resize_bilinear_rgb8(
            &image.data,
            image.width,
            image.height,
            dst_w,
            dst_h,
            RoundingMode::HalfAwayFromZero,
        )?,
    };
    Ok(RgbImage::new(dst_w, dst_h, data)?)
}

/// Snap a positive dimension to the nearest positive multiple of `grid` (minimum `grid`).
#[inline]
pub(crate) fn snap_dim_to_grid(dim: usize, grid: usize) -> usize {
    if grid <= 1 {
        return dim.max(1);
    }
    let rounded = ((dim + grid / 2) / grid).max(1) * grid;
    rounded.max(grid)
}

fn validate_face_geometry(face: &DetectedFace) -> Result<()> {
    for &v in &face.bbox {
        if !v.is_finite() {
            return Err(FaceDetailerError::Geometry(format!(
                "face bbox contains non-finite coordinate: {:?}",
                face.bbox
            )));
        }
    }
    if face.width() <= 0.0 || face.height() <= 0.0 {
        return Err(FaceDetailerError::Geometry(format!(
            "face bbox must have positive width and height, got {:?}",
            face.bbox
        )));
    }
    Ok(())
}

/// Compute a head-and-hair-inclusive square [`CropRegion`] safely clamped inside
/// `(img_w, img_h)`. Shifts inward before shrinking so boundary faces keep full framing.
fn compute_padded_square_region(
    img_w: usize,
    img_h: usize,
    face: &DetectedFace,
    padding_ratio: f32,
    top_expand: f32,
    bottom_expand: f32,
) -> Result<CropRegion> {
    if img_w == 0 || img_h == 0 {
        return Err(FaceDetailerError::Geometry(format!(
            "image dimensions must be non-zero, got {img_w}x{img_h}"
        )));
    }
    validate_face_geometry(face)?;

    let bw = face.width();
    let bh = face.height();
    let cx = 0.5 * (face.bbox[0] + face.bbox[2]);
    let raw_y1 = face.bbox[1] - top_expand * bh;
    let raw_y2 = face.bbox[3] + bottom_expand * bh;
    let cy_adj = 0.5 * (raw_y1 + raw_y2);
    let vert_span = (raw_y2 - raw_y1).max(bh);
    let side = (bw.max(bh) * padding_ratio).max(vert_span).max(1.0);

    let desired_side = side.round().max(1.0) as usize;
    let min_img_dim = img_w.min(img_h);

    // Keep an exact square whenever the square fits within the image and covers the face.
    let (crop_w, crop_h) = if desired_side <= min_img_dim {
        (desired_side, desired_side)
    } else if (min_img_dim as f32) >= bw.max(bh) {
        (min_img_dim, min_img_dim)
    } else {
        (desired_side.min(img_w), desired_side.min(img_h))
    };

    let max_x0 = img_w.saturating_sub(crop_w);
    let max_y0 = img_h.saturating_sub(crop_h);

    let x0 = ((cx - 0.5 * crop_w as f32).round() as isize).clamp(0, max_x0 as isize) as usize;
    let y0 = ((cy_adj - 0.5 * crop_h as f32).round() as isize).clamp(0, max_y0 as isize) as usize;

    Ok(CropRegion {
        x: x0,
        y: y0,
        width: crop_w,
        height: crop_h,
    })
}

/// Remap a [`DetectedFace`] from source image coordinates into a cropped & resized patch.
pub(crate) fn remap_face_to_region(
    face: &DetectedFace,
    region: CropRegion,
    dst_w: usize,
    dst_h: usize,
) -> DetectedFace {
    let sx = (dst_w as f32) / (region.width.max(1) as f32);
    let sy = (dst_h as f32) / (region.height.max(1) as f32);
    let ox = region.x as f32;
    let oy = region.y as f32;

    let mut landmarks = [[0.0_f32; 2]; 5];
    for (i, lm) in face.landmarks.iter().enumerate() {
        landmarks[i] = [
            ((lm[0] - ox) * sx).clamp(0.0, dst_w as f32),
            ((lm[1] - oy) * sy).clamp(0.0, dst_h as f32),
        ];
    }

    DetectedFace {
        bbox: [
            ((face.bbox[0] - ox) * sx).clamp(0.0, dst_w as f32),
            ((face.bbox[1] - oy) * sy).clamp(0.0, dst_h as f32),
            ((face.bbox[2] - ox) * sx).clamp(0.0, dst_w as f32),
            ((face.bbox[3] - oy) * sy).clamp(0.0, dst_h as f32),
        ],
        score: face.score,
        landmarks,
    }
}

// ============================================================================
// Tight Reference Face-Crop Extraction (Strategy A)
// ============================================================================

/// Configuration for [`extract_reference_face_crop`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceCropConfig {
    /// Square padding factor relative to `max(bbox_w, bbox_h)` (default `1.6`).
    pub padding_ratio: f32,
    /// Extra upward margin as a fraction of bbox height to include hair & forehead (default `0.45`).
    pub top_expand: f32,
    /// Extra downward margin as a fraction of bbox height to include chin & upper neck (default `0.25`).
    pub bottom_expand: f32,
    /// Optional clean target resolution for the longest side (e.g. `Some(512)` or `Some(768)`).
    pub target_size: Option<usize>,
    /// Model pixel alignment grid (e.g. `16` or `32` px; `1` disables grid snapping).
    pub grid: usize,
    /// Resampling kernel used when resizing the extracted crop.
    pub filter: ResampleFilter,
}

impl Default for ReferenceCropConfig {
    fn default() -> Self {
        Self {
            padding_ratio: 1.6,
            top_expand: 0.45,
            bottom_expand: 0.25,
            target_size: Some(512),
            grid: 16,
            filter: ResampleFilter::Lanczos3,
        }
    }
}

impl ReferenceCropConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.padding_ratio.is_finite() || self.padding_ratio < 1.0 {
            return Err(FaceDetailerError::Config(format!(
                "ReferenceCropConfig padding_ratio must be finite and >= 1.0, got {}",
                self.padding_ratio
            )));
        }
        if !self.top_expand.is_finite()
            || self.top_expand < 0.0
            || !self.bottom_expand.is_finite()
            || self.bottom_expand < 0.0
        {
            return Err(FaceDetailerError::Config(
                "ReferenceCropConfig top_expand and bottom_expand must be finite and >= 0.0".into(),
            ));
        }
        if self.grid == 0 {
            return Err(FaceDetailerError::Config(
                "ReferenceCropConfig grid must be >= 1".into(),
            ));
        }
        if let Some(t) = self.target_size
            && t == 0
        {
            return Err(FaceDetailerError::Config(
                "ReferenceCropConfig target_size must be >= 1 when set".into(),
            ));
        }
        Ok(())
    }
}

/// Output of [`extract_reference_face_crop`].
#[derive(Debug, Clone)]
pub struct ReferenceFaceCrop {
    /// Cropped and optionally resized RGB8 reference portrait.
    pub image: RgbImage,
    /// Pixel rectangle extracted from the source reference image.
    pub source_region: CropRegion,
    /// Original detection in source image pixel coordinates.
    pub face: DetectedFace,
    /// Remapped detection in `image` pixel coordinates.
    pub face_in_crop: DetectedFace,
}

/// Extract a tight, head-and-hair-inclusive padded square face crop from a reference image.
pub fn extract_reference_face_crop(
    image: &RgbImage,
    face: &DetectedFace,
    cfg: &ReferenceCropConfig,
) -> Result<ReferenceFaceCrop> {
    cfg.validate()?;
    let source_region = compute_padded_square_region(
        image.width,
        image.height,
        face,
        cfg.padding_ratio,
        cfg.top_expand,
        cfg.bottom_expand,
    )?;

    let cropped_bytes = crop_rgb_u8(&image.data, image.width, image.height, source_region)?;
    let cropped = RgbImage::new(source_region.width, source_region.height, cropped_bytes)?;

    let (dst_w, dst_h) = match cfg.target_size {
        Some(target) => {
            let max_src = source_region.width.max(source_region.height) as f64;
            let scale = (target as f64) / max_src;
            let raw_w = ((source_region.width as f64) * scale).round().max(1.0) as usize;
            let raw_h = ((source_region.height as f64) * scale).round().max(1.0) as usize;
            (
                snap_dim_to_grid(raw_w, cfg.grid),
                snap_dim_to_grid(raw_h, cfg.grid),
            )
        }
        None => (
            snap_dim_to_grid(source_region.width, cfg.grid),
            snap_dim_to_grid(source_region.height, cfg.grid),
        ),
    };

    let final_image = resize_rgb_image(&cropped, dst_w, dst_h, cfg.filter)?;
    let face_in_crop = remap_face_to_region(face, source_region, dst_w, dst_h);

    Ok(ReferenceFaceCrop {
        image: final_image,
        source_region,
        face: face.clone(),
        face_in_crop,
    })
}

// ============================================================================
// Soft Feathered Elliptical / Landmark-Aware Face Mask Generator
// ============================================================================

/// Feather transition profile for [`generate_feathered_face_mask`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FeatherFalloff {
    /// Smooth C1 raised-cosine transition from `1.0` (inner core) to `0.0` (outer boundary).
    #[default]
    RaisedCosine,
    /// Raised-cosine transition followed by separable Gaussian smoothing (with border clamped to `0.0`).
    RaisedCosineWithGaussian { sigma: f32 },
}

/// Configuration for [`generate_feathered_face_mask`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceMaskConfig {
    /// Extra upward coverage over face height for hair & forehead (default `0.35`).
    pub hair_expand: f32,
    /// Extra lateral coverage over face width for ears & cheeks (default `0.20`).
    pub side_expand: f32,
    /// Extra downward coverage over face height for chin & jawline (default `0.15`).
    pub chin_expand: f32,
    /// Normalized elliptical radius where alpha stays strictly `1.0` (in `(0.0, 1.0)`, default `0.58`).
    pub inner_ratio: f32,
    /// Minimum guaranteed zero-alpha border margin in pixels (`>= 1` on tiles `>= 3px`, default `4`).
    pub border_margin_px: usize,
    /// Align the mask ellipse orientation to the inter-ocular eye angle when landmarks are valid.
    pub use_landmark_rotation: bool,
    /// Radial feathering falloff curve.
    pub falloff: FeatherFalloff,
}

impl Default for FaceMaskConfig {
    fn default() -> Self {
        Self {
            hair_expand: 0.35,
            side_expand: 0.20,
            chin_expand: 0.15,
            inner_ratio: 0.58,
            border_margin_px: 4,
            use_landmark_rotation: true,
            falloff: FeatherFalloff::RaisedCosine,
        }
    }
}

impl FaceMaskConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.inner_ratio.is_finite() || self.inner_ratio <= 0.0 || self.inner_ratio >= 1.0 {
            return Err(FaceDetailerError::Config(format!(
                "FaceMaskConfig inner_ratio must be in (0.0, 1.0), got {}",
                self.inner_ratio
            )));
        }
        if !self.hair_expand.is_finite()
            || self.hair_expand < 0.0
            || !self.side_expand.is_finite()
            || self.side_expand < 0.0
            || !self.chin_expand.is_finite()
            || self.chin_expand < 0.0
        {
            return Err(FaceDetailerError::Config(
                "FaceMaskConfig expand parameters must be finite and >= 0.0".into(),
            ));
        }
        if let FeatherFalloff::RaisedCosineWithGaussian { sigma } = self.falloff
            && (!sigma.is_finite() || sigma < 0.0)
        {
            return Err(FaceDetailerError::Config(format!(
                "FaceMaskConfig Gaussian sigma must be finite and >= 0.0, got {sigma}"
            )));
        }
        Ok(())
    }
}

/// Smooth single-channel `[0.0, 1.0]` feathered alpha mask in row-major `(height * width)` order.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatheredMask {
    pub width: usize,
    pub height: usize,
    /// Row-major alpha values in `[0.0, 1.0]` (`width * height`).
    pub data: Vec<f32>,
}

impl FeatheredMask {
    /// Read alpha value at `(x, y)`.
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    /// Resize this mask smoothly with bilinear interpolation while enforcing a `0.0` outer border
    /// when `dst_w >= 3 && dst_h >= 3`.
    pub fn resize_bilinear(&self, dst_w: usize, dst_h: usize) -> Result<Self> {
        if self.width == 0
            || self.height == 0
            || self.width.checked_mul(self.height) != Some(self.data.len())
        {
            return Err(FaceDetailerError::Geometry(format!(
                "source FeatheredMask is invalid: {}x{} with data len {}",
                self.width,
                self.height,
                self.data.len()
            )));
        }
        if dst_w == 0 || dst_h == 0 {
            return Err(FaceDetailerError::Geometry(format!(
                "mask target dimensions must be non-zero, got {dst_w}x{dst_h}"
            )));
        }
        if self.width == dst_w && self.height == dst_h {
            return Ok(self.clone());
        }
        let mut out = vec![0.0_f32; dst_w * dst_h];
        let sx = (self.width as f32) / (dst_w as f32);
        let sy = (self.height as f32) / (dst_h as f32);
        for y in 0..dst_h {
            let src_y = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (self.height - 1) as f32);
            let y0 = src_y.floor() as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let fy = src_y - y0 as f32;
            for x in 0..dst_w {
                let src_x = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (self.width - 1) as f32);
                let x0 = src_x.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let fx = src_x - x0 as f32;

                let v00 = self.data[y0 * self.width + x0];
                let v10 = self.data[y0 * self.width + x1];
                let v01 = self.data[y1 * self.width + x0];
                let v11 = self.data[y1 * self.width + x1];
                let top = v00 + (v10 - v00) * fx;
                let bot = v01 + (v11 - v01) * fx;
                out[y * dst_w + x] = (top + (bot - top) * fy).clamp(0.0, 1.0);
            }
        }
        if dst_w >= 3 && dst_h >= 3 {
            zero_mask_border(&mut out, dst_w, dst_h);
        }
        Ok(Self {
            width: dst_w,
            height: dst_h,
            data: out,
        })
    }
}

fn zero_mask_border(mask: &mut [f32], width: usize, height: usize) {
    if width == 0 || height == 0 {
        return;
    }
    for x in 0..width {
        mask[x] = 0.0;
        mask[(height - 1) * width + x] = 0.0;
    }
    for y in 0..height {
        mask[y * width] = 0.0;
        mask[y * width + (width - 1)] = 0.0;
    }
}

/// Generate a smooth elliptical, landmark-aware `[0.0, 1.0]` feathered alpha mask for a face inside
/// a tile of size `(width, height)`.
///
/// Guarantees:
/// - Interior core around the face center has `alpha == 1.0`.
/// - All four tile border edges have `alpha == 0.0` (zero rectangular composite seams).
/// - Smooth raised-cosine monotonic radial falloff (with optional Gaussian refinement).
pub fn generate_feathered_face_mask(
    width: usize,
    height: usize,
    face_in_tile: &DetectedFace,
    cfg: &FaceMaskConfig,
) -> Result<FeatheredMask> {
    cfg.validate()?;
    if width == 0 || height == 0 {
        return Err(FaceDetailerError::Geometry(format!(
            "mask dimensions must be non-zero, got {width}x{height}"
        )));
    }
    validate_face_geometry(face_in_tile)?;

    // Merge bbox with any valid landmarks inside the tile so chin/eyes/mouth are always covered.
    let mut min_x = face_in_tile.bbox[0];
    let mut min_y = face_in_tile.bbox[1];
    let mut max_x = face_in_tile.bbox[2];
    let mut max_y = face_in_tile.bbox[3];
    let mut valid_landmarks = true;
    for lm in &face_in_tile.landmarks {
        if lm[0].is_finite()
            && lm[1].is_finite()
            && lm[0] >= 0.0
            && lm[0] <= width as f32
            && lm[1] >= 0.0
            && lm[1] <= height as f32
        {
            min_x = min_x.min(lm[0]);
            min_y = min_y.min(lm[1]);
            max_x = max_x.max(lm[0]);
            max_y = max_y.max(lm[1]);
        } else {
            valid_landmarks = false;
        }
    }

    let fw = (max_x - min_x).max(1.0);
    let fh = (max_y - min_y).max(1.0);

    let ex1 = min_x - cfg.side_expand * fw;
    let ex2 = max_x + cfg.side_expand * fw;
    let ey1 = min_y - cfg.hair_expand * fh;
    let ey2 = max_y + cfg.chin_expand * fh;

    let margin_x = if width >= 3 {
        cfg.border_margin_px.max(1).min((width - 1) / 2) as f32
    } else {
        0.0
    };
    let margin_y = if height >= 3 {
        cfg.border_margin_px.max(1).min((height - 1) / 2) as f32
    } else {
        0.0
    };

    let lo_x = margin_x;
    let hi_x = ((width - 1) as f32 - margin_x).max(lo_x);
    let lo_y = margin_y;
    let hi_y = ((height - 1) as f32 - margin_y).max(lo_y);

    let cx = (0.5 * (ex1 + ex2)).clamp(lo_x, hi_x);
    let cy = (0.5 * (ey1 + ey2)).clamp(lo_y, hi_y);

    // Optional head-roll angle from eye landmarks (invariant to swapped eye ordering).
    let theta = if cfg.use_landmark_rotation && valid_landmarks {
        let re = face_in_tile.landmarks[0];
        let le = face_in_tile.landmarks[1];
        let dx = le[0] - re[0];
        let dy = le[1] - re[1];
        let eye_dist = (dx * dx + dy * dy).sqrt();
        if eye_dist > 0.1 * fw && dx.abs() > 1e-3 {
            let raw_angle = if dx >= 0.0 {
                dy.atan2(dx)
            } else {
                (-dy).atan2(-dx)
            };
            raw_angle.clamp(-35.0_f32.to_radians(), 35.0_f32.to_radians())
        } else {
            0.0
        }
    } else {
        0.0
    };
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    // Clamp semi-axes so the rotated outer ellipse stays strictly inside the zero-alpha border.
    let max_avail_x = (cx - lo_x).min(hi_x - cx).max(0.5);
    let max_avail_y = (cy - lo_y).min(hi_y - cy).max(0.5);
    let mut rx = (0.5 * (ex2 - ex1)).max(1.0);
    let mut ry = (0.5 * (ey2 - ey1)).max(1.0);

    // Bounding-box half-extents of a rotated ellipse:
    //   bx = sqrt((rx*cos)^2 + (ry*sin)^2), by = sqrt((rx*sin)^2 + (ry*cos)^2).
    let bx = (rx * cos_t).hypot(ry * sin_t);
    let by = (rx * sin_t).hypot(ry * cos_t);
    let shrink_x = if bx > max_avail_x {
        max_avail_x / bx
    } else {
        1.0
    };
    let shrink_y = if by > max_avail_y {
        max_avail_y / by
    } else {
        1.0
    };
    let shrink = shrink_x.min(shrink_y);
    rx = (rx * shrink).max(0.5);
    ry = (ry * shrink).max(0.5);

    let inner = cfg.inner_ratio;
    let denom = 1.0 - inner;
    let mut data = vec![0.0_f32; width * height];

    for y in 0..height {
        let dy = y as f32 - cy;
        let row = y * width;
        for x in 0..width {
            let dx = x as f32 - cx;
            let u = dx * cos_t + dy * sin_t;
            let v = -dx * sin_t + dy * cos_t;
            let r = ((u / rx) * (u / rx) + (v / ry) * (v / ry)).sqrt();
            let alpha = if r <= inner {
                1.0
            } else if r >= 1.0 {
                0.0
            } else {
                let t = (r - inner) / denom;
                0.5 * (1.0 + (PI * t).cos())
            };
            data[row + x] = alpha;
        }
    }

    if let FeatherFalloff::RaisedCosineWithGaussian { sigma } = cfg.falloff
        && sigma > 0.0
    {
        data = gaussian_blur_mask_separable_f32(&data, width, height, sigma)?;
    }

    if width >= 3 && height >= 3 {
        zero_mask_border(&mut data, width, height);
    }

    Ok(FeatheredMask {
        width,
        height,
        data,
    })
}

// ============================================================================
// Pass-2 Zoomed `FaceDetailer` Tile Planner & Extractor
// ============================================================================

/// Configuration for [`plan_detailer_tile`] and [`extract_detailer_tile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetailerTileConfig {
    /// Context square multiplier around `max(bbox_w, bbox_h)` (default `2.2`).
    pub context_scale: f32,
    /// Extra upward margin as a fraction of bbox height (default `0.40`).
    pub top_expand: f32,
    /// Extra downward margin as a fraction of bbox height (default `0.30`).
    pub bottom_expand: f32,
    /// Target zoomed square resolution for small faces (e.g. `512`–`1024`, default `512`).
    pub detail_size: usize,
    /// When `true`, only zoom up when the face tile is smaller than `detail_size`; larger tiles
    /// stay at their native resolution (up to `max_detail_size`).
    pub upscale_only_when_smaller: bool,
    /// Optional upper cap on the zoomed tile dimension (default `Some(1024)`).
    pub max_detail_size: Option<usize>,
    /// Model pixel alignment grid (e.g. `16` or `32` px; default `16`).
    pub grid: usize,
    /// Resampling kernel used to scale the extracted tile to work resolution.
    pub filter: ResampleFilter,
    /// Soft feathered mask parameters for this tile.
    pub mask: FaceMaskConfig,
}

impl Default for DetailerTileConfig {
    fn default() -> Self {
        Self {
            context_scale: 2.2,
            top_expand: 0.40,
            bottom_expand: 0.30,
            detail_size: 512,
            upscale_only_when_smaller: true,
            max_detail_size: Some(1024),
            grid: 16,
            filter: ResampleFilter::Lanczos3,
            mask: FaceMaskConfig::default(),
        }
    }
}

impl DetailerTileConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.context_scale.is_finite() || self.context_scale < 1.0 {
            return Err(FaceDetailerError::Config(format!(
                "DetailerTileConfig context_scale must be finite and >= 1.0, got {}",
                self.context_scale
            )));
        }
        if !self.top_expand.is_finite()
            || self.top_expand < 0.0
            || !self.bottom_expand.is_finite()
            || self.bottom_expand < 0.0
        {
            return Err(FaceDetailerError::Config(
                "DetailerTileConfig top_expand and bottom_expand must be finite and >= 0.0".into(),
            ));
        }
        if self.detail_size == 0 || self.grid == 0 {
            return Err(FaceDetailerError::Config(
                "DetailerTileConfig detail_size and grid must be >= 1".into(),
            ));
        }
        if let Some(max_sz) = self.max_detail_size
            && max_sz < self.detail_size
        {
            return Err(FaceDetailerError::Config(format!(
                "DetailerTileConfig max_detail_size ({max_sz}) must be >= detail_size ({})",
                self.detail_size
            )));
        }
        self.mask.validate()?;
        Ok(())
    }
}

/// Geometry plan for one Pass-2 zoomed `FaceDetailer` tile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetailerTilePlan {
    /// Exact source rectangle on the generated canvas.
    pub source_region: CropRegion,
    /// Grid-snapped working tile width fed into the diffusion refiner.
    pub work_width: usize,
    /// Grid-snapped working tile height fed into the diffusion refiner.
    pub work_height: usize,
    /// Horizontal scale ratio (`work_width / source_region.width`).
    pub scale_x: f32,
    /// Vertical scale ratio (`work_height / source_region.height`).
    pub scale_y: f32,
    /// Face bounding box and landmarks mapped into `(work_width, work_height)` coordinates.
    pub face_in_tile: DetectedFace,
    /// `true` when the tile was zoomed up relative to its native canvas pixel size.
    pub was_zoomed: bool,
}

/// Materialized Pass-2 tile image + feathered mask + plan ready for a [`crate::pipeline::FaceRefiner`].
#[derive(Debug, Clone)]
pub struct DetailerTile {
    pub tile_image: RgbImage,
    pub mask: FeatheredMask,
    pub plan: DetailerTilePlan,
}

/// Plan the zoomed square tile and grid-snapped working resolution for a detected face in a
/// generated canvas of size `(canvas_w, canvas_h)`.
pub fn plan_detailer_tile(
    canvas_w: usize,
    canvas_h: usize,
    face: &DetectedFace,
    cfg: &DetailerTileConfig,
) -> Result<DetailerTilePlan> {
    cfg.validate()?;
    let source_region = compute_padded_square_region(
        canvas_w,
        canvas_h,
        face,
        cfg.context_scale,
        cfg.top_expand,
        cfg.bottom_expand,
    )?;

    let max_src = source_region.width.max(source_region.height);
    let desired_long = if max_src < cfg.detail_size || !cfg.upscale_only_when_smaller {
        cfg.detail_size
    } else if let Some(max_sz) = cfg.max_detail_size {
        max_src.min(max_sz)
    } else {
        max_src
    };

    let scale = (desired_long as f64) / (max_src as f64);
    let raw_w = ((source_region.width as f64) * scale).round().max(1.0) as usize;
    let raw_h = ((source_region.height as f64) * scale).round().max(1.0) as usize;

    let work_width = snap_dim_to_grid(raw_w, cfg.grid);
    let work_height = snap_dim_to_grid(raw_h, cfg.grid);
    let scale_x = (work_width as f32) / (source_region.width as f32);
    let scale_y = (work_height as f32) / (source_region.height as f32);
    let face_in_tile = remap_face_to_region(face, source_region, work_width, work_height);
    let was_zoomed = work_width > source_region.width || work_height > source_region.height;

    Ok(DetailerTilePlan {
        source_region,
        work_width,
        work_height,
        scale_x,
        scale_y,
        face_in_tile,
        was_zoomed,
    })
}

/// Extract a zoomed [`DetailerTile`] (resized RGB8 crop + soft feathered mask) from `canvas`.
pub fn extract_detailer_tile(
    canvas: &RgbImage,
    plan: &DetailerTilePlan,
    cfg: &DetailerTileConfig,
) -> Result<DetailerTile> {
    cfg.validate()?;
    let cropped_bytes = crop_rgb_u8(&canvas.data, canvas.width, canvas.height, plan.source_region)?;
    let cropped = RgbImage::new(
        plan.source_region.width,
        plan.source_region.height,
        cropped_bytes,
    )?;
    let tile_image = resize_rgb_image(&cropped, plan.work_width, plan.work_height, cfg.filter)?;
    let mask = generate_feathered_face_mask(
        plan.work_width,
        plan.work_height,
        &plan.face_in_tile,
        &cfg.mask,
    )?;
    Ok(DetailerTile {
        tile_image,
        mask,
        plan: plan.clone(),
    })
}
