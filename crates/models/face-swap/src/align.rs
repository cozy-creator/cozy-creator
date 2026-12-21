//! 5-Point Umeyama 2D similarity alignment, bilinear affine warp, and feathered inverse paste-back.
//!
//! Pure FP64 closed-form minimum-MSE 2D similarity transform (`rotation + uniform scale +
//! translation`, proper $SO(2)$ without reflection) — zero external linear-algebra crate needed.

use face_detailer::FeatheredMask;
use serde::{Deserialize, Serialize};
use strassen_media::RgbImage;

use crate::{FaceSwapError, Result};

/// Canonical 5-point ArcFace `112×112` landmark template in OpenCV/YuNet order:
/// `[right_eye (viewer-left), left_eye (viewer-right), nose, right_mouth, left_mouth]`.
pub const ARCFACE_112_TEMPLATE: [[f64; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Canonical 5-point `128×128` template (`InSwapper-128` / InsightFace `image_size=128`:
/// horizontal `+8.0` shift centering the `112`-wide ArcFace frame inside `128×128`).
pub const INSWAPPER_128_TEMPLATE: [[f64; 2]; 5] = [
    [46.2946, 51.6963],
    [81.5318, 51.5014],
    [64.0252, 71.7366],
    [49.5493, 92.3655],
    [78.7299, 92.2041],
];

/// Canonical 5-point `256×256` template (`HyperSwap-256` / Ghost / Diffusion swap:
/// `2×` InsightFace `128` framing with balanced forehead and chin margin).
pub const HYPERSWAP_256_TEMPLATE: [[f64; 2]; 5] = [
    [92.5892, 103.3926],
    [163.0636, 103.0028],
    [128.0504, 143.4732],
    [99.0986, 184.7310],
    [157.4598, 184.4082],
];

const MIN_POINT_VARIANCE: f64 = 1e-8;
const MIN_COVARIANCE_DET_RATIO: f64 = 1e-8;
const MIN_SCALE_SQ: f64 = 1e-12;

/// Canonical 5-point face alignment template, cleanly scalable to arbitrary square `out_size`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignTemplate {
    /// ArcFace `112×112` recognition alignment.
    ArcFace112,
    /// InsightFace `InSwapper-128` alignment.
    InSwapper128,
    /// `HyperSwap-256` / Ghost / Diffusion face-swap alignment.
    HyperSwap256,
    /// Custom canonical 5-point template defined on a `base_size × base_size` square canvas.
    Custom {
        base_size: f64,
        landmarks: [[f64; 2]; 5],
    },
}

impl AlignTemplate {
    /// Native reference size of this template in pixels.
    pub fn base_size(&self) -> f64 {
        match self {
            Self::ArcFace112 => 112.0,
            Self::InSwapper128 => 128.0,
            Self::HyperSwap256 => 256.0,
            Self::Custom { base_size, .. } => *base_size,
        }
    }

    /// Return the 5 canonical destination landmarks scaled cleanly to `out_size × out_size`.
    pub fn landmarks_for_size(&self, out_size: usize) -> Result<[[f64; 2]; 5]> {
        if out_size == 0 {
            return Err(FaceSwapError::Geometry(
                "alignment out_size must be non-zero".into(),
            ));
        }
        let (base_size, base_pts) = match self {
            Self::ArcFace112 => (112.0, ARCFACE_112_TEMPLATE),
            Self::InSwapper128 => (128.0, INSWAPPER_128_TEMPLATE),
            Self::HyperSwap256 => (256.0, HYPERSWAP_256_TEMPLATE),
            Self::Custom {
                base_size,
                landmarks,
            } => (*base_size, *landmarks),
        };
        if !base_size.is_finite() || base_size <= 0.0 {
            return Err(FaceSwapError::Geometry(format!(
                "AlignTemplate base_size must be finite and > 0, got {base_size}"
            )));
        }
        let scale = (out_size as f64) / base_size;
        let mut scaled = [[0.0_f64; 2]; 5];
        for (dst, src) in scaled.iter_mut().zip(base_pts.iter()) {
            if !src[0].is_finite() || !src[1].is_finite() {
                return Err(FaceSwapError::Geometry(
                    "AlignTemplate contains non-finite landmark coordinate".into(),
                ));
            }
            dst[0] = src[0] * scale;
            dst[1] = src[1] * scale;
        }
        Ok(scaled)
    }
}

/// Proper 2D similarity transform (`rotation + uniform scale + translation`, no reflection):
///
/// ```text
/// [ u ]   [ a  -b  tx ] [ x ]
/// [ v ] = [ b   a  ty ] [ y ]
///                       [ 1 ]
/// ```
/// where `a = s * cos(theta)`, `b = s * sin(theta)`, and `s = sqrt(a^2 + b^2) > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimilarityTransform {
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub ty: f64,
}

impl SimilarityTransform {
    /// Construct an identity transform (`u = x, v = y`).
    #[inline]
    pub const fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Construct from explicit `(scale, angle_rad, tx, ty)`.
    pub fn from_scale_rotation_translation(
        scale: f64,
        angle_rad: f64,
        tx: f64,
        ty: f64,
    ) -> Result<Self> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FaceSwapError::Geometry(format!(
                "similarity scale must be finite and > 0, got {scale}"
            )));
        }
        if !angle_rad.is_finite() || !tx.is_finite() || !ty.is_finite() {
            return Err(FaceSwapError::Geometry(
                "similarity parameters must be finite".into(),
            ));
        }
        Ok(Self {
            a: scale * angle_rad.cos(),
            b: scale * angle_rad.sin(),
            tx,
            ty,
        })
    }

    /// Uniform positive scale factor `sqrt(a^2 + b^2)`.
    #[inline]
    pub fn scale(&self) -> f64 {
        self.a.hypot(self.b)
    }

    /// Rotation angle in radians (`atan2(b, a)`).
    #[inline]
    pub fn rotation_rad(&self) -> f64 {
        self.b.atan2(self.a)
    }

    /// Apply this similarity transform to a 2D point `(x, y)`.
    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> [f64; 2] {
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }

    /// Exact analytical inverse transform `M^{-1}` satisfying `M^{-1}(M(p)) = p`.
    pub fn inverse(&self) -> Result<Self> {
        if !self.a.is_finite()
            || !self.b.is_finite()
            || !self.tx.is_finite()
            || !self.ty.is_finite()
        {
            return Err(FaceSwapError::Geometry(
                "cannot invert non-finite SimilarityTransform".into(),
            ));
        }
        let det = self.a * self.a + self.b * self.b;
        if !det.is_finite() || det <= MIN_SCALE_SQ {
            return Err(FaceSwapError::Geometry(format!(
                "degenerate SimilarityTransform cannot be inverted (det={det})"
            )));
        }
        let inv_det = 1.0 / det;
        let a_inv = self.a * inv_det;
        let b_inv = -self.b * inv_det;
        let tx_inv = -(self.a * self.tx + self.b * self.ty) * inv_det;
        let ty_inv = (self.b * self.tx - self.a * self.ty) * inv_det;
        Ok(Self {
            a: a_inv,
            b: b_inv,
            tx: tx_inv,
            ty: ty_inv,
        })
    }

    /// Compose two similarity transforms (`self` applied after `other`: `self(other(p))`).
    #[inline]
    pub fn compose(&self, other: &Self) -> Self {
        Self {
            a: self.a * other.a - self.b * other.b,
            b: self.b * other.a + self.a * other.b,
            tx: self.a * other.tx - self.b * other.ty + self.tx,
            ty: self.b * other.tx + self.a * other.ty + self.ty,
        }
    }

    /// Row-major `2×3` affine matrix `[[a, -b, tx], [b, a, ty]]`.
    #[inline]
    pub fn as_matrix_2x3(&self) -> [[f64; 3]; 2] {
        [[self.a, -self.b, self.tx], [self.b, self.a, self.ty]]
    }
}

fn validate_point_set_non_degenerate(pts: &[[f64; 2]; 5], label: &str) -> Result<([f64; 2], f64)> {
    let mut mean = [0.0_f64; 2];
    for (i, p) in pts.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(FaceSwapError::Geometry(format!(
                "{label} landmark[{i}] contains non-finite coordinate: {p:?}"
            )));
        }
        mean[0] += p[0];
        mean[1] += p[1];
    }
    mean[0] /= 5.0;
    mean[1] /= 5.0;

    let mut cxx = 0.0_f64;
    let mut cyy = 0.0_f64;
    let mut cxy = 0.0_f64;
    for p in pts {
        let dx = p[0] - mean[0];
        let dy = p[1] - mean[1];
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    let trace = cxx + cyy;
    if !trace.is_finite() || trace <= MIN_POINT_VARIANCE {
        return Err(FaceSwapError::Geometry(format!(
            "{label} landmarks are collapsed (variance={trace:.3e})"
        )));
    }
    let det = cxx * cyy - cxy * cxy;
    if !det.is_finite() || det <= MIN_COVARIANCE_DET_RATIO * trace * trace {
        return Err(FaceSwapError::Geometry(format!(
            "{label} landmarks are collinear or nearly collinear (det={det:.3e}, trace={trace:.3e})"
        )));
    }
    Ok((mean, trace))
}

/// Estimate the exact closed-form minimum-MSE 2D similarity transform (`rotation + uniform scale +
/// translation`, Umeyama closed form in FP64) mapping `src` landmarks to `dst` landmarks.
///
/// Rejects NaN/Inf, collapsed, collinear, or zero-scale degenerate configurations with
/// [`FaceSwapError::Geometry`].
pub fn estimate_similarity_transform(
    src: &[[f64; 2]; 5],
    dst: &[[f64; 2]; 5],
) -> Result<SimilarityTransform> {
    let (src_mean, src_var) = validate_point_set_non_degenerate(src, "source")?;
    let (dst_mean, _) = validate_point_set_non_degenerate(dst, "destination")?;

    let mut num_a = 0.0_f64;
    let mut num_b = 0.0_f64;
    for (p, q) in src.iter().zip(dst.iter()) {
        let px = p[0] - src_mean[0];
        let py = p[1] - src_mean[1];
        let qx = q[0] - dst_mean[0];
        let qy = q[1] - dst_mean[1];
        num_a += px * qx + py * qy;
        num_b += px * qy - py * qx;
    }

    let a = num_a / src_var;
    let b = num_b / src_var;
    let scale_sq = a * a + b * b;
    if !scale_sq.is_finite() || scale_sq <= MIN_SCALE_SQ {
        return Err(FaceSwapError::Geometry(format!(
            "degenerate similarity fit: near-zero positive scale (scale_sq={scale_sq:.3e})"
        )));
    }

    let tx = dst_mean[0] - (a * src_mean[0] - b * src_mean[1]);
    let ty = dst_mean[1] - (b * src_mean[0] + a * src_mean[1]);

    Ok(SimilarityTransform { a, b, tx, ty })
}

/// Convert `f32` landmarks (e.g., from [`face_detailer::DetectedFace`]) to `f64`.
#[inline]
pub(crate) fn landmarks_f32_to_f64(lm: &[[f32; 2]; 5]) -> [[f64; 2]; 5] {
    [
        [f64::from(lm[0][0]), f64::from(lm[0][1])],
        [f64::from(lm[1][0]), f64::from(lm[1][1])],
        [f64::from(lm[2][0]), f64::from(lm[2][1])],
        [f64::from(lm[3][0]), f64::from(lm[3][1])],
        [f64::from(lm[4][0]), f64::from(lm[4][1])],
    ]
}

#[inline]
fn sample_rgb_bilinear_clamped(src: &RgbImage, sx: f64, sy: f64) -> [f64; 3] {
    let max_x = (src.width - 1) as f64;
    let max_y = (src.height - 1) as f64;
    let cx = sx.clamp(0.0, max_x);
    let cy = sy.clamp(0.0, max_y);

    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(src.width - 1);
    let y1 = (y0 + 1).min(src.height - 1);

    let wx = cx - (x0 as f64);
    let wy = cy - (y0 as f64);
    let w00 = (1.0 - wx) * (1.0 - wy);
    let w10 = wx * (1.0 - wy);
    let w01 = (1.0 - wx) * wy;
    let w11 = wx * wy;

    let row0 = y0 * src.width * 3;
    let row1 = y1 * src.width * 3;
    let p00 = row0 + x0 * 3;
    let p10 = row0 + x1 * 3;
    let p01 = row1 + x0 * 3;
    let p11 = row1 + x1 * 3;

    let mut out = [0.0_f64; 3];
    for (c, dst) in out.iter_mut().enumerate() {
        *dst = w00 * f64::from(src.data[p00 + c])
            + w10 * f64::from(src.data[p10 + c])
            + w01 * f64::from(src.data[p01 + c])
            + w11 * f64::from(src.data[p11 + c]);
    }
    out
}

#[inline]
fn sample_mask_bilinear(mask: &FeatheredMask, sx: f64, sy: f64) -> f64 {
    let max_x = (mask.width - 1) as f64;
    let max_y = (mask.height - 1) as f64;
    let cx = sx.clamp(0.0, max_x);
    let cy = sy.clamp(0.0, max_y);

    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(mask.width - 1);
    let y1 = (y0 + 1).min(mask.height - 1);

    let wx = cx - (x0 as f64);
    let wy = cy - (y0 as f64);

    let r0 = y0 * mask.width;
    let r1 = y1 * mask.width;
    let v00 = f64::from(mask.data[r0 + x0]);
    let v10 = f64::from(mask.data[r0 + x1]);
    let v01 = f64::from(mask.data[r1 + x0]);
    let v11 = f64::from(mask.data[r1 + x1]);

    ((1.0 - wx) * v00 + wx * v10) * (1.0 - wy) + ((1.0 - wx) * v01 + wx * v11) * wy
}

fn warp_affine_rgb_inner(
    src: &RgbImage,
    dst_w: usize,
    dst_h: usize,
    m: &SimilarityTransform,
    base: Option<&[u8]>,
) -> Result<RgbImage> {
    if src.width == 0 || src.height == 0 || dst_w == 0 || dst_h == 0 {
        return Err(FaceSwapError::Geometry(format!(
            "warp_affine_rgb requires non-empty images, got {}x{} -> {dst_w}x{dst_h}",
            src.width, src.height
        )));
    }
    let inv = m.inverse()?;
    let max_x = (src.width - 1) as f64;
    let max_y = (src.height - 1) as f64;
    let mut out = match base {
        Some(bg) => bg.to_vec(),
        None => vec![0u8; dst_w * dst_h * 3],
    };
    for dy in 0..dst_h {
        let dy_f = dy as f64;
        let row_base = dy * dst_w * 3;
        for dx in 0..dst_w {
            let [sx, sy] = inv.apply(dx as f64, dy_f);
            if base.is_some() && (sx < 0.0 || sy < 0.0 || sx > max_x || sy > max_y) {
                continue;
            }
            let rgb = sample_rgb_bilinear_clamped(src, sx, sy);
            let p = row_base + dx * 3;
            out[p] = rgb[0].round().clamp(0.0, 255.0) as u8;
            out[p + 1] = rgb[1].round().clamp(0.0, 255.0) as u8;
            out[p + 2] = rgb[2].round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok(RgbImage::new(dst_w, dst_h, out)?)
}

/// Forward-warp an [`RgbImage`] into a `dst_w × dst_h` RGB8 image under similarity transform `m`
/// (mapping source coordinates to destination coordinates) using bilinear interpolation with
/// replicate-border clamping.
pub fn warp_affine_rgb_bilinear(
    src: &RgbImage,
    dst_w: usize,
    dst_h: usize,
    m: &SimilarityTransform,
) -> Result<RgbImage> {
    warp_affine_rgb_inner(src, dst_w, dst_h, m, None)
}

/// Forward-warp `src` onto a copy of `base`, preserving `base` pixels outside `src`'s bounds.
pub(crate) fn warp_affine_rgb_onto_base(
    src: &RgbImage,
    base: &RgbImage,
    m: &SimilarityTransform,
) -> Result<RgbImage> {
    warp_affine_rgb_inner(src, base.width, base.height, m, Some(&base.data))
}

/// Result of aligning a detected face onto a canonical square crop via [`warp_face_align`].
#[derive(Debug, Clone)]
pub struct AlignedFace {
    /// Warped aligned square face crop (`out_size × out_size`).
    pub image: RgbImage,
    /// Similarity transform mapping source canvas coordinates -> aligned crop coordinates.
    pub forward: SimilarityTransform,
    /// Analytical inverse transform mapping aligned crop coordinates -> source canvas coordinates.
    pub inverse: SimilarityTransform,
    /// Canonical destination 5-point landmarks inside `image`.
    pub dst_landmarks: [[f64; 2]; 5],
}

/// Align a face defined by 5-point `landmarks` in `src` onto `template` at `out_size × out_size`.
pub fn warp_face_align(
    src: &RgbImage,
    landmarks: &[[f32; 2]; 5],
    template: AlignTemplate,
    out_size: usize,
) -> Result<AlignedFace> {
    let dst_landmarks = template.landmarks_for_size(out_size)?;
    let src_landmarks = landmarks_f32_to_f64(landmarks);
    let forward = estimate_similarity_transform(&src_landmarks, &dst_landmarks)?;
    let inverse = forward.inverse()?;
    let image = warp_affine_rgb_bilinear(src, out_size, out_size, &forward)?;
    Ok(AlignedFace {
        image,
        forward,
        inverse,
        dst_landmarks,
    })
}

/// Inverse-warp `swapped_crop` and its smooth `mask_in_crop` back onto `canvas` using `inv_m`
/// (which maps aligned crop coordinates -> `canvas` coordinates) with bilinear sampling and
/// feathered alpha compositing.
///
/// Pixels outside the aligned crop bounds are never modified, and smooth edge-faded masks produce
/// zero hard rectangular seams.
pub fn paste_back_warped_face(
    canvas: &mut RgbImage,
    swapped_crop: &RgbImage,
    mask_in_crop: &FeatheredMask,
    inv_m: &SimilarityTransform,
    blend_strength: f32,
) -> Result<()> {
    if canvas.width == 0 || canvas.height == 0 {
        return Err(FaceSwapError::Geometry(format!(
            "paste_back canvas must be non-empty, got {}x{}",
            canvas.width, canvas.height
        )));
    }
    if swapped_crop.width == 0 || swapped_crop.height == 0 {
        return Err(FaceSwapError::Geometry(format!(
            "paste_back swapped_crop must be non-empty, got {}x{}",
            swapped_crop.width, swapped_crop.height
        )));
    }
    if mask_in_crop.width != swapped_crop.width || mask_in_crop.height != swapped_crop.height {
        return Err(FaceSwapError::Geometry(format!(
            "paste_back mask dimensions {}x{} != swapped_crop dimensions {}x{}",
            mask_in_crop.width, mask_in_crop.height, swapped_crop.width, swapped_crop.height
        )));
    }
    if mask_in_crop.data.len() != mask_in_crop.width * mask_in_crop.height {
        return Err(FaceSwapError::Geometry(format!(
            "paste_back mask data length {} != {}x{}",
            mask_in_crop.data.len(),
            mask_in_crop.width,
            mask_in_crop.height
        )));
    }
    if !blend_strength.is_finite() || !(0.0..=1.0).contains(&blend_strength) {
        return Err(FaceSwapError::Config(format!(
            "paste_back blend_strength must be finite in [0.0, 1.0], got {blend_strength}"
        )));
    }
    if blend_strength <= 0.0 {
        return Ok(());
    }

    let fwd_m = inv_m.inverse()?;
    let cw = swapped_crop.width;
    let ch = swapped_crop.height;
    let max_u = (cw - 1) as f64;
    let max_v = (ch - 1) as f64;

    // Project the 4 corners of the crop into canvas space to tighten the rasterization ROI.
    let corners = [
        inv_m.apply(0.0, 0.0),
        inv_m.apply(max_u, 0.0),
        inv_m.apply(0.0, max_v),
        inv_m.apply(max_u, max_v),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for [x, y] in corners {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }

    if max_x < 0.0 || max_y < 0.0 || min_x >= (canvas.width as f64) || min_y >= (canvas.height as f64)
    {
        return Ok(());
    }

    let x_start = (min_x.floor() as isize).max(0) as usize;
    let y_start = (min_y.floor() as isize).max(0) as usize;
    let x_end = (max_x.ceil() as isize).min((canvas.width - 1) as isize) as usize;
    let y_end = (max_y.ceil() as isize).min((canvas.height - 1) as isize) as usize;

    let strength = f64::from(blend_strength);

    for cy in y_start..=y_end {
        let cy_f = cy as f64;
        let row_base = cy * canvas.width * 3;
        for cx in x_start..=x_end {
            let [u, v] = fwd_m.apply(cx as f64, cy_f);
            if u < 0.0 || v < 0.0 || u > max_u || v > max_v {
                continue;
            }
            let alpha = (sample_mask_bilinear(mask_in_crop, u, v) * strength).clamp(0.0, 1.0);
            if alpha <= 1e-6 {
                continue;
            }
            let rgb = sample_rgb_bilinear_clamped(swapped_crop, u, v);
            let p = row_base + cx * 3;
            if alpha >= 1.0 - 1e-6 {
                canvas.data[p] = rgb[0].round().clamp(0.0, 255.0) as u8;
                canvas.data[p + 1] = rgb[1].round().clamp(0.0, 255.0) as u8;
                canvas.data[p + 2] = rgb[2].round().clamp(0.0, 255.0) as u8;
            } else {
                let inv_a = 1.0 - alpha;
                for (c, &ch_val) in rgb.iter().enumerate() {
                    let blended = alpha * ch_val + inv_a * f64::from(canvas.data[p + c]);
                    canvas.data[p + c] = blended.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    Ok(())
}
