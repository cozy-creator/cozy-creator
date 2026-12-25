//! 5-Point Umeyama 2D similarity alignment and bilinear affine warp to canonical ArcFace space.
//!
//! Pure FP64 closed-form minimum-MSE 2D similarity transform (`rotation + uniform scale +
//! translation`, proper `SO(2)` without reflection) — zero external linear-algebra crate needed.

use serde::{Deserialize, Serialize};
use strassen_media::RgbImage;

use crate::{EvalError, Result};

/// Canonical 5-point ArcFace `112×112` landmark template in OpenCV/YuNet order:
/// `[right_eye (viewer-left), left_eye (viewer-right), nose, right_mouth, left_mouth]`.
pub const ARCFACE_112_TEMPLATE: [[f64; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

const MIN_POINT_VARIANCE: f64 = 1e-8;
const MIN_COVARIANCE_DET_RATIO: f64 = 1e-8;
const MIN_SCALE_SQ: f64 = 1e-12;

/// Canonical 5-point face alignment template, cleanly scalable to arbitrary square `out_size`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignTemplate {
    /// ArcFace `112×112` recognition alignment.
    ArcFace112,
}

impl AlignTemplate {
    /// Return the 5 canonical destination landmarks scaled cleanly to `out_size × out_size`.
    pub fn landmarks_for_size(&self, out_size: usize) -> Result<[[f64; 2]; 5]> {
        if out_size == 0 {
            return Err(EvalError::Metric(
                "alignment out_size must be non-zero".into(),
            ));
        }
        let (base_size, base_pts) = match self {
            Self::ArcFace112 => (112.0, ARCFACE_112_TEMPLATE),
        };
        let scale = (out_size as f64) / base_size;
        let mut scaled = [[0.0_f64; 2]; 5];
        for (dst, src) in scaled.iter_mut().zip(base_pts.iter()) {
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
            return Err(EvalError::Metric(
                "cannot invert non-finite SimilarityTransform".into(),
            ));
        }
        let det = self.a * self.a + self.b * self.b;
        if !det.is_finite() || det <= MIN_SCALE_SQ {
            return Err(EvalError::Metric(format!(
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
}

fn validate_point_set_non_degenerate(pts: &[[f64; 2]; 5], label: &str) -> Result<([f64; 2], f64)> {
    let mut mean = [0.0_f64; 2];
    for (i, p) in pts.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(EvalError::Metric(format!(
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
        return Err(EvalError::Metric(format!(
            "{label} landmarks are collapsed (variance={trace:.3e})"
        )));
    }
    let det = cxx * cyy - cxy * cxy;
    if !det.is_finite() || det <= MIN_COVARIANCE_DET_RATIO * trace * trace {
        return Err(EvalError::Metric(format!(
            "{label} landmarks are collinear or nearly collinear (det={det:.3e}, trace={trace:.3e})"
        )));
    }
    Ok((mean, trace))
}

/// Estimate the exact closed-form minimum-MSE 2D similarity transform (`rotation + uniform scale +
/// translation`, Umeyama closed form in FP64) mapping `src` landmarks to `dst` landmarks.
///
/// Rejects NaN/Inf, collapsed, collinear, or zero-scale degenerate configurations with
/// [`EvalError::Metric`].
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
        return Err(EvalError::Metric(format!(
            "degenerate similarity fit: near-zero positive scale (scale_sq={scale_sq:.3e})"
        )));
    }

    let tx = dst_mean[0] - (a * src_mean[0] - b * src_mean[1]);
    let ty = dst_mean[1] - (b * src_mean[0] + a * src_mean[1]);

    Ok(SimilarityTransform { a, b, tx, ty })
}

#[inline]
fn landmarks_f32_to_f64(lm: &[[f32; 2]; 5]) -> [[f64; 2]; 5] {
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

/// Forward-warp an [`RgbImage`] into a `dst_w × dst_h` RGB8 image under similarity transform `m`
/// (mapping source coordinates to destination coordinates) using bilinear interpolation with
/// replicate-border clamping.
pub fn warp_affine_rgb_bilinear(
    src: &RgbImage,
    dst_w: usize,
    dst_h: usize,
    m: &SimilarityTransform,
) -> Result<RgbImage> {
    if src.width == 0 || src.height == 0 || dst_w == 0 || dst_h == 0 {
        return Err(EvalError::Metric(format!(
            "warp_affine_rgb requires non-empty images, got {}x{} -> {dst_w}x{dst_h}",
            src.width, src.height
        )));
    }
    let inv = m.inverse()?;
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for dy in 0..dst_h {
        let dy_f = dy as f64;
        let row_base = dy * dst_w * 3;
        for dx in 0..dst_w {
            let [sx, sy] = inv.apply(dx as f64, dy_f);
            let rgb = sample_rgb_bilinear_clamped(src, sx, sy);
            let p = row_base + dx * 3;
            out[p] = rgb[0].round().clamp(0.0, 255.0) as u8;
            out[p + 1] = rgb[1].round().clamp(0.0, 255.0) as u8;
            out[p + 2] = rgb[2].round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok(RgbImage::new(dst_w, dst_h, out)?)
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
