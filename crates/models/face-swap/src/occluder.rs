//! Occlusion-aware and anatomical landmark-hull blending masks in aligned face-crop space.
//!
//! Generates smooth, zero-border-seam face masks from the 5 canonical landmarks with configurable
//! forehead/chin/cheek expansion and Gaussian/cosine feathering, and multiplies by an optional
//! learned [`FaceOccluder`] mask so foreground occluders (glasses, hands, microphones, hair
//! strands) remain intact on the target face.

use std::f64::consts::PI;

use face_detailer::FeatheredMask;
use serde::{Deserialize, Serialize};
use strassen_media::{RgbImage, gaussian_blur_mask_separable_f32};

use crate::{FaceSwapError, Result};

/// Configuration for [`build_landmark_hull_mask`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OccluderMaskConfig {
    /// Upward forehead expansion above the eye line as a multiple of eye-to-mouth height (default `0.48`).
    pub forehead_expand: f32,
    /// Downward chin expansion below the mouth line as a multiple of eye-to-mouth height (default `0.42`).
    pub chin_expand: f32,
    /// Lateral cheek expansion beyond the inter-ocular half-width as a multiple of inter-ocular
    /// distance (default `0.40`).
    pub cheek_expand: f32,
    /// Smooth border-fade margin fraction around the crop edge (default `0.06`). Ensures mask
    /// reaches `0.0` smoothly before the crop border so inverse warping never creates box seams.
    pub erode_margin_fraction: f32,
    /// Cosine feather band width as a fraction of the crop's minimum dimension (default `0.18`).
    pub feather_fraction: f32,
    /// Separable Gaussian smoothing sigma applied after cosine feathering (`0.0` disables; default `3.5`).
    pub gaussian_blur_sigma: f32,
}

impl Default for OccluderMaskConfig {
    fn default() -> Self {
        Self {
            forehead_expand: 0.48,
            chin_expand: 0.42,
            cheek_expand: 0.40,
            erode_margin_fraction: 0.06,
            feather_fraction: 0.18,
            gaussian_blur_sigma: 3.5,
        }
    }
}

impl OccluderMaskConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("forehead_expand", self.forehead_expand),
            ("chin_expand", self.chin_expand),
            ("cheek_expand", self.cheek_expand),
        ] {
            if !val.is_finite() || val < 0.0 || val > 2.0 {
                return Err(FaceSwapError::Config(format!(
                    "OccluderMaskConfig {name} must be finite in [0.0, 2.0], got {val}"
                )));
            }
        }
        if !self.erode_margin_fraction.is_finite()
            || self.erode_margin_fraction < 0.0
            || self.erode_margin_fraction >= 0.45
        {
            return Err(FaceSwapError::Config(format!(
                "OccluderMaskConfig erode_margin_fraction must be in [0.0, 0.45), got {}",
                self.erode_margin_fraction
            )));
        }
        if !self.feather_fraction.is_finite()
            || self.feather_fraction < 0.0
            || self.feather_fraction > 1.0
        {
            return Err(FaceSwapError::Config(format!(
                "OccluderMaskConfig feather_fraction must be in [0.0, 1.0], got {}",
                self.feather_fraction
            )));
        }
        if !self.gaussian_blur_sigma.is_finite() || self.gaussian_blur_sigma < 0.0 {
            return Err(FaceSwapError::Config(format!(
                "OccluderMaskConfig gaussian_blur_sigma must be finite and >= 0.0, got {}",
                self.gaussian_blur_sigma
            )));
        }
        Ok(())
    }
}

/// Optional learned face-occluder predictor (e.g., XSeg / BiSeNet / face-parsing occluder).
///
/// Implementations return a `[0.0, 1.0]` mask in aligned crop space where `1.0` indicates
/// unobstructed face skin and `0.0` indicates foreground occluders (glasses, hands, microphones,
/// bangs/hair strands) that must be preserved from the target image.
pub trait FaceOccluder {
    /// Predict an unobstructed-face probability mask for an aligned square face crop.
    fn predict_mask(&self, aligned_face: &RgbImage) -> Result<FeatheredMask>;
}

/// 2D cross product `(b - a) × (c - a)`.
#[inline]
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Compute the counter-clockwise (in standard Cartesian, clockwise in image `+y` down) convex
/// hull of a small 2D point set via Andrew's monotone chain.
fn convex_hull_2d(mut pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
    if pts.len() <= 2 {
        return pts;
    }

    let mut lower = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Generate a smooth anatomical landmark-hull face mask in aligned crop space (`width × height`).
///
/// Builds an expanded convex facial hull from the 5 canonical landmarks (`[right_eye, left_eye,
/// nose, right_mouth, left_mouth]`), applies a raised-cosine feather ramp and border-fade window
/// (guaranteeing `0.0` at the outer crop edges), and finishes with separable Gaussian smoothing.
pub fn build_landmark_hull_mask(
    width: usize,
    height: usize,
    landmarks_in_crop: &[[f64; 2]; 5],
    cfg: &OccluderMaskConfig,
) -> Result<FeatheredMask> {
    cfg.validate()?;
    if width == 0 || height == 0 {
        return Err(FaceSwapError::Geometry(format!(
            "landmark hull mask dimensions must be non-zero, got {width}x{height}"
        )));
    }
    for (i, p) in landmarks_in_crop.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(FaceSwapError::Geometry(format!(
                "landmark[{i}] is non-finite: {p:?}"
            )));
        }
    }

    let re = landmarks_in_crop[0];
    let le = landmarks_in_crop[1];
    let rm = landmarks_in_crop[3];
    let lm = landmarks_in_crop[4];

    let eye_mid = [0.5 * (re[0] + le[0]), 0.5 * (re[1] + le[1])];
    let mouth_mid = [0.5 * (rm[0] + lm[0]), 0.5 * (rm[1] + lm[1])];

    let eye_dx = le[0] - re[0];
    let eye_dy = le[1] - re[1];
    let iod = eye_dx.hypot(eye_dy);
    if iod <= 1e-4 {
        return Err(FaceSwapError::Geometry(
            "inter-ocular distance too small to construct landmark hull mask".into(),
        ));
    }

    let u_hat = [eye_dx / iod, eye_dy / iod];
    let mut v_hat = [-u_hat[1], u_hat[0]];
    let em_vec = [mouth_mid[0] - eye_mid[0], mouth_mid[1] - eye_mid[1]];
    if em_vec[0] * v_hat[0] + em_vec[1] * v_hat[1] < 0.0 {
        v_hat = [-v_hat[0], -v_hat[1]];
    }
    let em_h = (em_vec[0] * v_hat[0] + em_vec[1] * v_hat[1])
        .abs()
        .max(0.75 * iod);

    let fh = f64::from(cfg.forehead_expand);
    let ch = f64::from(cfg.chin_expand);
    let ck = f64::from(cfg.cheek_expand);

    let hw_forehead = 0.5 * iod + ck * 0.85 * iod;
    let hw_cheek = 0.5 * iod + ck * 1.15 * iod;
    let hw_jaw = 0.5 * iod + ck * 0.72 * iod;

    let v_top = -(0.32 + fh) * em_h;
    let v_temple = -(0.10 + 0.55 * fh) * em_h;
    let v_cheek = 0.35 * em_h;
    let v_jaw = (0.92 + 0.35 * ch) * em_h;
    let v_chin = (1.05 + ch) * em_h;

    let to_xy = |u: f64, v: f64| -> [f64; 2] {
        [
            eye_mid[0] + u * u_hat[0] + v * v_hat[0],
            eye_mid[1] + u * u_hat[1] + v * v_hat[1],
        ]
    };

    let raw_pts = vec![
        to_xy(0.0, v_top),
        to_xy(hw_forehead * 0.85, v_temple),
        to_xy(hw_cheek, v_cheek),
        to_xy(hw_jaw, v_jaw),
        to_xy(0.0, v_chin),
        to_xy(-hw_jaw, v_jaw),
        to_xy(-hw_cheek, v_cheek),
        to_xy(-hw_forehead * 0.85, v_temple),
    ];

    let hull = convex_hull_2d(raw_pts);
    if hull.len() < 3 {
        return Err(FaceSwapError::Geometry(
            "degenerate landmark hull (< 3 vertices)".into(),
        ));
    }

    // Precompute inward unit normals for each hull edge.
    let mut centroid = [0.0_f64; 2];
    for p in &hull {
        centroid[0] += p[0];
        centroid[1] += p[1];
    }
    centroid[0] /= hull.len() as f64;
    centroid[1] /= hull.len() as f64;

    let mut edges = Vec::with_capacity(hull.len());
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let len = ex.hypot(ey);
        if len <= 1e-9 {
            continue;
        }
        let mut nx = -ey / len;
        let mut ny = ex / len;
        // Orient normal inward toward the convex hull centroid.
        if (centroid[0] - a[0]) * nx + (centroid[1] - a[1]) * ny < 0.0 {
            nx = -nx;
            ny = -ny;
        }
        edges.push((a, [nx, ny]));
    }

    let min_dim = width.min(height) as f64;
    let feather_px = (f64::from(cfg.feather_fraction) * min_dim).max(0.0);
    let margin_x = f64::from(cfg.erode_margin_fraction) * (width as f64);
    let margin_y = f64::from(cfg.erode_margin_fraction) * (height as f64);

    let mut data = vec![0.0_f32; width * height];
    for y in 0..height {
        let py = y as f64;
        let edge_fade_y = if margin_y > 0.0 {
            let d = py.min((height - 1 - y) as f64);
            if d >= margin_y {
                1.0
            } else {
                0.5 * (1.0 - (PI * (d / margin_y)).cos())
            }
        } else {
            1.0
        };
        let row = y * width;
        for x in 0..width {
            let px = x as f64;
            let edge_fade_x = if margin_x > 0.0 {
                let d = px.min((width - 1 - x) as f64);
                if d >= margin_x {
                    1.0
                } else {
                    0.5 * (1.0 - (PI * (d / margin_x)).cos())
                }
            } else {
                1.0
            };

            let border_fade = edge_fade_x * edge_fade_y;
            if border_fade <= 0.0 {
                continue;
            }

            let mut min_signed_dist = f64::INFINITY;
            for &(a, n) in &edges {
                let sd = (px - a[0]) * n[0] + (py - a[1]) * n[1];
                if sd < min_signed_dist {
                    min_signed_dist = sd;
                }
            }

            let hull_alpha = if feather_px <= 1e-6 {
                if min_signed_dist >= 0.0 { 1.0 } else { 0.0 }
            } else if min_signed_dist >= feather_px {
                1.0
            } else if min_signed_dist <= 0.0 {
                0.0
            } else {
                let t = min_signed_dist / feather_px;
                0.5 * (1.0 - (PI * t).cos())
            };

            data[row + x] = (hull_alpha * border_fade).clamp(0.0, 1.0) as f32;
        }
    }

    if cfg.gaussian_blur_sigma > 0.0 {
        let blurred =
            gaussian_blur_mask_separable_f32(&data, width, height, cfg.gaussian_blur_sigma)?;
        data = blurred;
    }

    // Re-enforce zero border pixels after Gaussian blur so inverse warp never exhibits box edges.
    if cfg.erode_margin_fraction > 0.0 && width >= 2 && height >= 2 {
        for x in 0..width {
            data[x] = 0.0;
            data[(height - 1) * width + x] = 0.0;
        }
        for y in 0..height {
            data[y * width] = 0.0;
            data[y * width + (width - 1)] = 0.0;
        }
    }

    Ok(FeatheredMask {
        width,
        height,
        data,
    })
}

/// Multiply a landmark-hull [`FeatheredMask`] by an optional learned [`FaceOccluder`] mask
/// (preserving foreground glasses, hands, microphones, or hair strands in front of the face).
pub fn combine_hull_and_occluder_mask(
    hull: &FeatheredMask,
    occluder: Option<&FeatheredMask>,
    occluder_blur_sigma: f32,
) -> Result<FeatheredMask> {
    if hull.width == 0 || hull.height == 0 || hull.data.len() != hull.width * hull.height {
        return Err(FaceSwapError::Geometry(format!(
            "invalid hull mask dimensions {}x{} (len={})",
            hull.width,
            hull.height,
            hull.data.len()
        )));
    }
    if !occluder_blur_sigma.is_finite() || occluder_blur_sigma < 0.0 {
        return Err(FaceSwapError::Config(format!(
            "occluder_blur_sigma must be finite and >= 0.0, got {occluder_blur_sigma}"
        )));
    }
    let Some(occ) = occluder else {
        return Ok(hull.clone());
    };
    if occ.width == 0 || occ.height == 0 || occ.data.len() != occ.width * occ.height {
        return Err(FaceSwapError::Geometry(format!(
            "invalid occluder mask dimensions {}x{} (len={})",
            occ.width,
            occ.height,
            occ.data.len()
        )));
    }
    if occ.data.iter().any(|v| !v.is_finite()) {
        return Err(FaceSwapError::Geometry(
            "occluder mask contains non-finite value".into(),
        ));
    }

    let resized_occ = if occ.width == hull.width && occ.height == hull.height {
        occ.clone()
    } else {
        occ.resize_bilinear(hull.width, hull.height)?
    };

    let occ_data = if occluder_blur_sigma > 0.0 {
        gaussian_blur_mask_separable_f32(
            &resized_occ.data,
            hull.width,
            hull.height,
            occluder_blur_sigma,
        )?
    } else {
        resized_occ.data
    };

    let combined: Vec<f32> = hull
        .data
        .iter()
        .zip(&occ_data)
        .map(|(&h, &o)| (h * o.clamp(0.0, 1.0)).clamp(0.0, 1.0))
        .collect();

    Ok(FeatheredMask {
        width: hull.width,
        height: hull.height,
        data: combined,
    })
}
