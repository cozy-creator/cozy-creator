//! Pure-Rust pixel-space `diff_snapback` matching `ideogram-oss/ideogram4.6::snapback.py`.
//!
//! Restores pixels of an edited output image that did not change relative to the reference:
//! 1. Mean RGB L1 diff `d = mean(|out - cref|)` on `[0, 255]`.
//! 2. Separable Gaussian blur (`sigma = 8.0`, reflect-101 border).
//! 3. Threshold `diff_core = (d >= 15.0)` while preserving continuous `[0.0, 1.0]` soft brush mask
//!    weights (resized with antialiased separable bilinear filtering).
//! 4. Exact 2D Euclidean distance transform (`Felzenszwalb-Huttenlocher` O(W·H) L2 EDT) ->
//!    smoothstep feather alpha (`feather = 60.0`), combined continuously via `alpha.max(soft_mask)`.
//! 5. Guarded & bounded CIE-Lab (D65) ring shade-matching over genuinely still ring pixels
//!    (`de < KEEP_STILL_DELTA_E = 6.0`, requiring `>= 16` still pixels; skipped if fewer) with
//!    per-channel Lab shift clamped to `[-6.0, 6.0]` so cast shadows / glow halos never invert
//!    subject tint.
//! 6. Alpha blend `clamp(ref * (1 - a) + out * a, 0, 255).round() as u8`.

use strassen::{Error, Result};
use strassen_media::edit_preserve::KEEP_STILL_DELTA_E;
use strassen_media::image::RgbImage;

/// Minimum genuinely still (`de < KEEP_STILL_DELTA_E`) ring pixels required to apply Lab shade-matching.
const SNAPBACK_MIN_STILL_RING_PX: usize = 16;

/// Per-channel CIE-Lab shift cap (`±6.0` Lab units, matching `KEEP_STILL_DELTA_E`).
const SNAPBACK_MAX_LAB_CHANNEL_SHIFT: f32 = KEEP_STILL_DELTA_E;

/// Default L1 diff threshold (`15.0` on `[0, 255]`).
pub const SNAPBACK_DEFAULT_CHANGE_THR: f32 = 15.0;

/// Default Gaussian blur sigma (`8.0` pixels).
pub const SNAPBACK_DEFAULT_BLUR: f32 = 8.0;

/// Default feather radius (`60.0` pixels).
pub const SNAPBACK_DEFAULT_FEATHER: f32 = 60.0;

/// Parameters controlling [`diff_snapback`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapbackParams {
    pub change_thr: f32,
    pub blur: f32,
    pub feather: f32,
    pub shade_match: bool,
}

impl Default for SnapbackParams {
    fn default() -> Self {
        Self {
            change_thr: SNAPBACK_DEFAULT_CHANGE_THR,
            blur: SNAPBACK_DEFAULT_BLUR,
            feather: SNAPBACK_DEFAULT_FEATHER,
            shade_match: true,
        }
    }
}

/// Restore pixels of `output` that the edit did not change from `reference`.
///
/// - `mask`: optional grayscale `[mask_w * mask_h]` soft mask normalized continuously to
///   `[0.0, 1.0]` and resized with antialiased separable bilinear filtering.
/// - `change_reference`: optional alternative reference image used only to measure pixel diffs
///   (defaults to `reference`).
pub fn diff_snapback(
    output: &RgbImage,
    reference: &RgbImage,
    mask: Option<(&[u8], usize, usize)>,
    change_reference: Option<&RgbImage>,
    params: SnapbackParams,
) -> Result<RgbImage> {
    let w = output.width;
    let h = output.height;
    let n = w * h;
    if w == 0 || h == 0 || output.data.len() != n * 3 {
        return Err(Error::Config(format!(
            "diff_snapback invalid output image {w}x{} (bytes={})",
            h,
            output.data.len()
        )));
    }
    if reference.width == 0 || reference.height == 0 || reference.data.len() != reference.width * reference.height * 3 {
        return Err(Error::Config(format!(
            "diff_snapback invalid reference image {}x{}",
            reference.width, reference.height
        )));
    }

    let ref_resized_storage;
    let ref_img: &RgbImage = if reference.width == w && reference.height == h {
        reference
    } else {
        let data = strassen_media::resize::resize_cover_crop_rgb8(
            &reference.data,
            reference.width,
            reference.height,
            w,
            h,
            strassen_media::resize::RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| Error::Config(format!("diff_snapback reference resize failed: {e}")))?;
        ref_resized_storage = RgbImage {
            width: w,
            height: h,
            data,
        };
        &ref_resized_storage
    };

    let cref_resized_storage;
    let cref_src = change_reference.unwrap_or(reference);
    let cref_img: &RgbImage = if cref_src.width == w && cref_src.height == h {
        cref_src
    } else {
        let data = strassen_media::resize::resize_cover_crop_rgb8(
            &cref_src.data,
            cref_src.width,
            cref_src.height,
            w,
            h,
            strassen_media::resize::RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| Error::Config(format!("diff_snapback change_reference resize failed: {e}")))?;
        cref_resized_storage = RgbImage {
            width: w,
            height: h,
            data,
        };
        &cref_resized_storage
    };

    // 1. Per-pixel mean absolute RGB difference in [0, 255].
    let mut diff = vec![0.0_f32; n];
    for (i, d_out) in diff.iter_mut().enumerate() {
        let p = i * 3;
        let dr = (f32::from(output.data[p]) - f32::from(cref_img.data[p])).abs();
        let dg = (f32::from(output.data[p + 1]) - f32::from(cref_img.data[p + 1])).abs();
        let db = (f32::from(output.data[p + 2]) - f32::from(cref_img.data[p + 2])).abs();
        *d_out = (dr + dg + db) * (1.0 / 3.0);
    }

    // 2. Separable Gaussian blur with reflect-101 border (matching cv2.GaussianBlur(d, (0,0), sigma)).
    if params.blur > 0.0 {
        diff = gaussian_blur_f32(&diff, w, h, params.blur);
    }

    // 3. Diff core (`d >= change_thr`) + continuous `[0.0, 1.0]` soft brush mask (bilinear resized).
    let mut diff_core = vec![false; n];
    let mut any_diff_core = false;
    for i in 0..n {
        if diff[i] >= params.change_thr {
            diff_core[i] = true;
            any_diff_core = true;
        }
    }
    let soft_mask: Option<Vec<f32>> = if let Some((mask_bytes, mw, mh)) = mask {
        if mw == 0 || mh == 0 || mask_bytes.len() != mw * mh {
            return Err(Error::Config(format!(
                "diff_snapback invalid mask {mw}x{mh} (bytes={})",
                mask_bytes.len()
            )));
        }
        let crop = strassen_media::resize::cover_crop_region(mw, mh, w, h)
            .map_err(|e| Error::Config(format!("diff_snapback mask cover-crop failed: {e}")))?;
        let mut cropped = Vec::with_capacity(crop.width * crop.height);
        for y in 0..crop.height {
            let row = (crop.y + y) * mw + crop.x;
            for x in 0..crop.width {
                cropped.push(f32::from(mask_bytes[row + x]) * (1.0 / 255.0));
            }
        }
        let mut weights = if crop.width == w && crop.height == h {
            cropped
        } else {
            strassen_media::resize::resize_bilinear_planes_f32(
                &cropped,
                1,
                crop.height,
                crop.width,
                h,
                w,
            )
            .map_err(|e| Error::Config(format!("diff_snapback mask bilinear resize failed: {e}")))?
        };
        for v in &mut weights {
            *v = v.clamp(0.0, 1.0);
        }
        Some(weights)
    } else {
        None
    };

    let any_mask = soft_mask
        .as_ref()
        .is_some_and(|m| m.iter().any(|&v| v > 0.0));

    // Fast path: nothing changed and mask is empty -> return reference verbatim!
    if !any_diff_core && !any_mask {
        return Ok(RgbImage {
            width: w,
            height: h,
            data: ref_img.data.clone(),
        });
    }

    // 4. Exact 2D L2 Euclidean distance transform of `!diff_core` -> smoothstep feather, combined
    //    continuously with `soft_mask` so soft brush strokes keep continuous `[0.0, 1.0]` weights.
    let diff_dist_sq = if any_diff_core {
        Some(euclidean_distance_transform_sq(&diff_core, w, h))
    } else {
        None
    };
    let mut alpha = vec![0.0_f32; n];
    if let Some(ref dist_sq) = diff_dist_sq {
        if params.feather > 0.0 {
            let inv_feather = 1.0 / params.feather;
            for i in 0..n {
                let d = dist_sq[i].sqrt();
                let t = (1.0 - d * inv_feather).clamp(0.0, 1.0);
                alpha[i] = t * t * (3.0 - 2.0 * t);
            }
        } else {
            for i in 0..n {
                alpha[i] = if diff_core[i] { 1.0 } else { 0.0 };
            }
        }
    }
    if let Some(ref m) = soft_mask {
        for (a, &mw) in alpha.iter_mut().zip(m.iter()) {
            if mw > *a {
                *a = mw;
            }
        }
    }

    // 5. Guarded & bounded CIE-Lab ring shade-matching: average ONLY genuinely still ring pixels
    //    (`de < KEEP_STILL_DELTA_E`, requiring `>= SNAPBACK_MIN_STILL_RING_PX` still pixels; skip
    //    if fewer) and clamp per-channel `(dl, da, db)` magnitude so shadow/glow halos never
    //    invert subject tint.
    let mut out_rgb = output.data.clone();
    if params.shade_match {
        let mut ring_seed = diff_core.clone();
        let mut any_ring_seed = any_diff_core;
        if let Some(ref m) = soft_mask {
            for (seed, &mw) in ring_seed.iter_mut().zip(m.iter()) {
                if mw >= 0.5 {
                    *seed = true;
                    any_ring_seed = true;
                }
            }
        }
        let ring_dist_sq_storage;
        let ring_dist_sq: Option<&[f32]> = if !any_ring_seed {
            None
        } else if soft_mask.is_none() {
            diff_dist_sq.as_deref()
        } else {
            ring_dist_sq_storage = euclidean_distance_transform_sq(&ring_seed, w, h);
            Some(&ring_dist_sq_storage)
        };

        if let Some(ring_dist_sq) = ring_dist_sq {
            let ring_r = (params.feather.round() as i32).max(1) as f32;
            let ring_r_sq = ring_r * ring_r;
            let mut ring_count = 0usize;
            let mut sum_dl = 0.0_f64;
            let mut sum_da = 0.0_f64;
            let mut sum_db = 0.0_f64;

            for i in 0..n {
                let in_mask = soft_mask.as_ref().is_some_and(|m| m[i] > 0.0);
                if diff_core[i] || in_mask || ring_dist_sq[i] > ring_r_sq {
                    continue;
                }
                let p = i * 3;
                let (ol, oa, ob) = rgb_u8_to_lab(out_rgb[p], out_rgb[p + 1], out_rgb[p + 2]);
                let (rl, ra, rb) = rgb_u8_to_lab(
                    ref_img.data[p],
                    ref_img.data[p + 1],
                    ref_img.data[p + 2],
                );
                let dl = rl - ol;
                let da = ra - oa;
                let db = rb - ob;
                let de = (dl * dl + da * da + db * db).sqrt();
                if de < KEEP_STILL_DELTA_E {
                    sum_dl += f64::from(dl);
                    sum_da += f64::from(da);
                    sum_db += f64::from(db);
                    ring_count += 1;
                }
            }

            if ring_count >= SNAPBACK_MIN_STILL_RING_PX {
                let inv = 1.0 / (ring_count as f64);
                let dl = ((sum_dl * inv) as f32)
                    .clamp(-SNAPBACK_MAX_LAB_CHANNEL_SHIFT, SNAPBACK_MAX_LAB_CHANNEL_SHIFT);
                let da = ((sum_da * inv) as f32)
                    .clamp(-SNAPBACK_MAX_LAB_CHANNEL_SHIFT, SNAPBACK_MAX_LAB_CHANNEL_SHIFT);
                let db = ((sum_db * inv) as f32)
                    .clamp(-SNAPBACK_MAX_LAB_CHANNEL_SHIFT, SNAPBACK_MAX_LAB_CHANNEL_SHIFT);
                if dl.abs() >= 0.05 || da.abs() >= 0.05 || db.abs() >= 0.05 {
                    for i in 0..n {
                        let p = i * 3;
                        let (l, a, b) = rgb_u8_to_lab(out_rgb[p], out_rgb[p + 1], out_rgb[p + 2]);
                        let (r, g, bl) = lab_to_rgb_u8(l + dl, a + da, b + db);
                        out_rgb[p] = r;
                        out_rgb[p + 1] = g;
                        out_rgb[p + 2] = bl;
                    }
                }
            }
        }
    }

    // 6. Final alpha blend: clamp(ref * (1 - a) + out * a, 0, 255).round().
    let mut res = vec![0u8; n * 3];
    for (i, &a) in alpha.iter().enumerate() {
        let p = i * 3;
        if a <= 0.0 {
            res[p] = ref_img.data[p];
            res[p + 1] = ref_img.data[p + 1];
            res[p + 2] = ref_img.data[p + 2];
        } else if a >= 1.0 {
            res[p] = out_rgb[p];
            res[p + 1] = out_rgb[p + 1];
            res[p + 2] = out_rgb[p + 2];
        } else {
            let inv_a = 1.0 - a;
            for c in 0..3 {
                let v = f32::from(ref_img.data[p + c]) * inv_a + f32::from(out_rgb[p + c]) * a;
                res[p + c] = v.clamp(0.0, 255.0).round() as u8;
            }
        }
    }

    Ok(RgbImage {
        width: w,
        height: h,
        data: res,
    })
}

/// Reflect-101 border index (matching OpenCV `BORDER_REFLECT_101`).
#[inline]
fn reflect_101(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let max_idx = (len as isize) - 1;
    while idx < 0 || idx > max_idx {
        if idx < 0 {
            idx = -idx;
        }
        if idx > max_idx {
            idx = 2 * max_idx - idx;
        }
    }
    idx as usize
}

/// Separable Gaussian blur matching OpenCV `cv2.GaussianBlur(src, (0, 0), sigma)` on `f32`.
fn gaussian_blur_f32(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    // OpenCV `CV_32F` auto ksize: round(sigma * 4.0 * 2 + 1) | 1 -> radius = ksize / 2.
    let ksize = (((sigma * 8.0 + 1.0).round() as usize) | 1).max(3);
    let radius = ksize / 2;
    let mut kernel = vec![0.0_f32; ksize];
    let denom = 2.0 * f64::from(sigma) * f64::from(sigma);
    let mut sum = 0.0_f64;
    for (i, slot) in kernel.iter_mut().enumerate() {
        let x = (i as isize - radius as isize) as f64;
        let v = (-(x * x) / denom).exp();
        *slot = v as f32;
        sum += v;
    }
    let inv_sum = (1.0 / sum) as f32;
    for slot in &mut kernel {
        *slot *= inv_sum;
    }

    // Horizontal pass.
    let mut tmp = vec![0.0_f32; w * h];
    let r_isize = radius as isize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let sx = reflect_101(x as isize + ki as isize - r_isize, w);
                acc += src[row + sx] * kv;
            }
            tmp[row + x] = acc;
        }
    }

    // Vertical pass.
    let mut dst = vec![0.0_f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let sy = reflect_101(y as isize + ki as isize - r_isize, h);
                acc += tmp[sy * w + x] * kv;
            }
            dst[row + x] = acc;
        }
    }
    dst
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012, O(n)).
fn edt_1d_sq(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if !fq.is_finite() {
            continue;
        }
        let qf = q as f32;
        loop {
            let vk = v[k];
            let fvk = f[vk];
            let s = if !fvk.is_finite() {
                f32::NEG_INFINITY
            } else {
                let vkf = vk as f32;
                ((fq + qf * qf) - (fvk + vkf * vkf)) / (2.0 * (qf - vkf))
            };
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut idx = 0usize;
    for (q, slot) in out.iter_mut().enumerate() {
        let qf = q as f32;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let vk = v[idx];
        let fvk = f[vk];
        if !fvk.is_finite() {
            *slot = f32::INFINITY;
        } else {
            let d = qf - (vk as f32);
            *slot = d * d + fvk;
        }
    }
}

/// Exact 2D squared Euclidean distance transform of `!core` (0.0 on `core == true`).
fn euclidean_distance_transform_sq(core: &[bool], w: usize, h: usize) -> Vec<f32> {
    let inf = 1e20_f32;
    let mut tmp = vec![0.0_f32; w * h];
    let max_dim = w.max(h);
    let mut f_buf = vec![0.0_f32; max_dim];
    let mut out_buf = vec![0.0_f32; max_dim];
    let mut v_buf = vec![0usize; max_dim];
    let mut z_buf = vec![0.0_f32; max_dim + 1];

    // Pass 1: along columns (Y).
    for x in 0..w {
        for y in 0..h {
            f_buf[y] = if core[y * w + x] { 0.0 } else { inf };
        }
        edt_1d_sq(
            &f_buf[..h],
            &mut out_buf[..h],
            &mut v_buf[..h],
            &mut z_buf[..=h],
        );
        for y in 0..h {
            tmp[y * w + x] = out_buf[y];
        }
    }

    // Pass 2: along rows (X).
    let mut dist_sq = vec![0.0_f32; w * h];
    for y in 0..h {
        let row = y * w;
        f_buf[..w].copy_from_slice(&tmp[row..row + w]);
        edt_1d_sq(
            &f_buf[..w],
            &mut dist_sq[row..row + w],
            &mut v_buf[..w],
            &mut z_buf[..=w],
        );
    }
    dist_sq
}

// --------------------------------------------------------------------------- sRGB <-> CIE-Lab D65

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn lab_f(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    const DELTA3: f32 = DELTA * DELTA * DELTA;
    if t > DELTA3 {
        t.cbrt()
    } else {
        t / (3.0 * DELTA * DELTA) + 4.0 / 29.0
    }
}

#[inline]
fn lab_f_inv(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    if t > DELTA {
        t * t * t
    } else {
        3.0 * DELTA * DELTA * (t - 4.0 / 29.0)
    }
}

/// Convert sRGB `u8` to CIE-Lab D65 (`L* in [0, 100]`, `a*, b*` matching OpenCV `COLOR_RGB2LAB` f32).
#[inline]
fn rgb_u8_to_lab(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rl = srgb_to_linear(f32::from(r) / 255.0);
    let gl = srgb_to_linear(f32::from(g) / 255.0);
    let bl = srgb_to_linear(f32::from(b) / 255.0);

    // sRGB D65 -> XYZ, normalized by D65 white point (Xn=0.950456, Yn=1.0, Zn=1.088754).
    let x = (0.412453 * rl + 0.357580 * gl + 0.180423 * bl) / 0.950456;
    let y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
    let z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;

    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

/// Convert CIE-Lab D65 back to clamped sRGB `u8`.
#[inline]
fn lab_to_rgb_u8(l: f32, a: f32, b: f32) -> (u8, u8, u8) {
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;

    let x = lab_f_inv(fx) * 0.950456;
    let y = lab_f_inv(fy);
    let z = lab_f_inv(fz) * 1.088754;

    #[allow(clippy::excessive_precision)]
    let rl = 3.240479 * x - 1.537150 * y - 0.498535 * z;
    let gl = -0.969256 * x + 1.875992 * y + 0.041556 * z;
    let bl = 0.055648 * x - 0.204043 * y + 1.057311 * z;

    let r = (linear_to_srgb(rl.clamp(0.0, 1.0)).clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (linear_to_srgb(gl.clamp(0.0, 1.0)).clamp(0.0, 1.0) * 255.0).round() as u8;
    let b_u8 = (linear_to_srgb(bl.clamp(0.0, 1.0)).clamp(0.0, 1.0) * 255.0).round() as u8;
    (r, g, b_u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_snapback_preserves_unchanged_background_and_honors_explicit_mask() {
        let (w, h) = (64usize, 64usize);
        let ref_img = RgbImage {
            width: w,
            height: h,
            data: vec![100u8; w * h * 3],
        };
        // Slight global drift (+3 < change_thr=15) -> returns reference verbatim when unmasked.
        let slight = RgbImage {
            width: w,
            height: h,
            data: vec![103u8; w * h * 3],
        };
        let unchanged = diff_snapback(&slight, &ref_img, None, None, SnapbackParams::default()).unwrap();
        assert_eq!(unchanged.data, ref_img.data);

        // Explicit mask over a 16x16 center square forces output inside core while restoring corners.
        let mut out = ref_img.clone();
        let mut mask = vec![0u8; w * h];
        for y in 24..40 {
            for x in 24..40 {
                let p = (y * w + x) * 3;
                out.data[p] = 220;
                out.data[p + 1] = 40;
                out.data[p + 2] = 40;
                mask[y * w + x] = 255;
            }
        }
        let snapped = diff_snapback(
            &out,
            &ref_img,
            Some((&mask, w, h)),
            None,
            SnapbackParams {
                feather: 6.0,
                shade_match: false,
                ..SnapbackParams::default()
            },
        )
        .unwrap();
        // Corner pixel far outside mask/feather is restored verbatim from reference.
        assert_eq!(&snapped.data[0..3], &[100, 100, 100]);
        // Center pixel inside mask keeps edited red value verbatim.
        let c = (32 * w + 32) * 3;
        assert_eq!(&snapped.data[c..c + 3], &[220, 40, 40]);
    }

    #[test]
    fn diff_snapback_preserves_continuous_soft_mask_and_guards_shadow_halo_shade_match() {
        let (w, h) = (48usize, 48usize);
        let ref_img = RgbImage {
            width: w,
            height: h,
            data: vec![100u8; w * h * 3],
        };
        // 1. P1-2: Subtle edit below change_thr (`100 -> 110`) with continuous soft mask weights
        //    (64/255 ≈ 0.25, 128/255 ≈ 0.50, 192/255 ≈ 0.75) blends smoothly without hard
        //    binarization at `> 127`.
        let subtle = RgbImage {
            width: w,
            height: h,
            data: vec![110u8; w * h * 3],
        };
        let mut soft_mask = vec![0u8; w * h];
        soft_mask[10 * w + 10] = 64;
        soft_mask[10 * w + 20] = 128;
        soft_mask[10 * w + 30] = 192;
        let soft_out = diff_snapback(
            &subtle,
            &ref_img,
            Some((&soft_mask, w, h)),
            None,
            SnapbackParams {
                shade_match: false,
                ..SnapbackParams::default()
            },
        )
        .unwrap();
        let v0 = soft_out.data[0];
        let v64 = soft_out.data[(10 * w + 10) * 3];
        let v128 = soft_out.data[(10 * w + 20) * 3];
        let v192 = soft_out.data[(10 * w + 30) * 3];
        assert_eq!(v0, 100);
        assert_eq!(v64, 103); // 100 + 10 * (64/255) = 102.51 -> 103
        assert_eq!(v128, 105); // 100 + 10 * (128/255) = 105.02 -> 105
        assert_eq!(v192, 108); // 100 + 10 * (192/255) = 107.53 -> 108

        // 2. P1-6: A strong colored halo (`de >> 6.0`) covering the entire shade-match ring around
        //    a masked subject MUST skip shade-match instead of inverting subject tint!
        let mut halo_out = RgbImage {
            width: w,
            height: h,
            data: (0..(w * h)).flat_map(|_| [100u8, 100, 160]).collect(), // strong blue glow (`de > 20`)
        };
        let mut center_mask = vec![0u8; w * h];
        for y in 16..32 {
            for x in 16..32 {
                let p = (y * w + x) * 3;
                halo_out.data[p] = 180;
                halo_out.data[p + 1] = 180;
                halo_out.data[p + 2] = 180; // neutral gray subject
                center_mask[y * w + x] = 255;
            }
        }
        let halo_snapped = diff_snapback(
            &halo_out,
            &ref_img,
            Some((&center_mask, w, h)),
            None,
            SnapbackParams {
                change_thr: 200.0, // isolate ring solely to the non-still blue halo
                blur: 0.0,
                feather: 6.0,
                shade_match: true,
            },
        )
        .unwrap();
        let cp = (24 * w + 24) * 3;
        assert_eq!(
            &halo_snapped.data[cp..cp + 3],
            &[180, 180, 180],
            "non-still halo ring must skip shade-match and leave subject tint neutral"
        );

        // 3. P1-6: Small genuine still drift (`de < 6.0`, `>= 16` still ring pixels) DOES apply
        //    bounded Lab shade-matching so the subject aligns cleanly with the reference tone.
        let mut still_drift = RgbImage {
            width: w,
            height: h,
            data: vec![106u8; w * h * 3], // subtle +6 RGB (~2.3 ΔE < 6.0)
        };
        for y in 16..32 {
            for x in 16..32 {
                let p = (y * w + x) * 3;
                still_drift.data[p] = 180;
                still_drift.data[p + 1] = 180;
                still_drift.data[p + 2] = 180;
            }
        }
        let matched = diff_snapback(
            &still_drift,
            &ref_img,
            Some((&center_mask, w, h)),
            None,
            SnapbackParams {
                change_thr: 200.0,
                blur: 0.0,
                feather: 6.0,
                shade_match: true,
            },
        )
        .unwrap();
        assert!(
            matched.data[cp] < 178 && matched.data[cp] > 165,
            "still ring drift should apply bounded downward shade-match, got {:?}",
            &matched.data[cp..cp + 3]
        );
    }
}

