//! Pure-Rust pixel-space `diff_snapback` matching `ideogram-oss/ideogram4.6::snapback.py`.
//!
//! Restores pixels of an edited output image that did not change relative to the reference:
//! 1. Mean RGB L1 diff `d = mean(|out - cref|)` on `[0, 255]`.
//! 2. Separable Gaussian blur (`sigma = 8.0`, reflect-101 border).
//! 3. Threshold `core = (d >= 15.0)` (optionally OR'd with a user binary mask `> 127`).
//! 4. Exact 2D Euclidean distance transform (`Felzenszwalb-Huttenlocher` O(W·H) L2 EDT) ->
//!    smoothstep feather alpha (`feather = 60.0`).
//! 5. CIE-Lab (D65) ring shade-matching on the elliptical ring `dist <= round(feather) && !core`
//!    (when `ring.count > 50`).
//! 6. Alpha blend `clamp(ref * (1 - a) + out * a, 0, 255) as u8`.

use strassen::{Error, Result};
use strassen_media::image::RgbImage;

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
/// - `mask`: optional grayscale `[mask_w * mask_h]` mask (`> 127` forces pixel into `core`).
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
        ref_resized_storage = resize_rgb_lanczos3(reference, w, h);
        &ref_resized_storage
    };

    let cref_resized_storage;
    let cref_src = change_reference.unwrap_or(reference);
    let cref_img: &RgbImage = if cref_src.width == w && cref_src.height == h {
        cref_src
    } else {
        cref_resized_storage = resize_rgb_lanczos3(cref_src, w, h);
        &cref_resized_storage
    };

    // 1. Per-pixel mean absolute RGB difference in [0, 255].
    let mut diff = vec![0.0_f32; n];
    for i in 0..n {
        let p = i * 3;
        let dr = (f32::from(output.data[p]) - f32::from(cref_img.data[p])).abs();
        let dg = (f32::from(output.data[p + 1]) - f32::from(cref_img.data[p + 1])).abs();
        let db = (f32::from(output.data[p + 2]) - f32::from(cref_img.data[p + 2])).abs();
        diff[i] = (dr + dg + db) * (1.0 / 3.0);
    }

    // 2. Separable Gaussian blur with reflect-101 border (matching cv2.GaussianBlur(d, (0,0), sigma)).
    if params.blur > 0.0 {
        diff = gaussian_blur_f32(&diff, w, h, params.blur);
    }

    // 3. Binary core mask: d >= change_thr (OR user mask > 127).
    let mut core = vec![false; n];
    let mut any_core = false;
    for i in 0..n {
        if diff[i] >= params.change_thr {
            core[i] = true;
            any_core = true;
        }
    }
    if let Some((mask_bytes, mw, mh)) = mask {
        if mw == 0 || mh == 0 || mask_bytes.len() != mw * mh {
            return Err(Error::Config(format!(
                "diff_snapback invalid mask {mw}x{mh} (bytes={})",
                mask_bytes.len()
            )));
        }
        for y in 0..h {
            let sy = (y * mh) / h;
            for x in 0..w {
                let sx = (x * mw) / w;
                if mask_bytes[sy * mw + sx] > 127 {
                    core[y * w + x] = true;
                    any_core = true;
                }
            }
        }
    }

    // Fast path: nothing changed -> return reference verbatim!
    if !any_core {
        return Ok(RgbImage {
            width: w,
            height: h,
            data: ref_img.data.clone(),
        });
    }

    // 4. Exact 2D L2 Euclidean distance transform of `!core` (0 on core, L2 distance outside).
    let dist_sq = euclidean_distance_transform_sq(&core, w, h);
    let mut alpha = vec![0.0_f32; n];
    if params.feather > 0.0 {
        let inv_feather = 1.0 / params.feather;
        for i in 0..n {
            let d = dist_sq[i].sqrt();
            let t = (1.0 - d * inv_feather).clamp(0.0, 1.0);
            alpha[i] = t * t * (3.0 - 2.0 * t);
        }
    } else {
        for i in 0..n {
            alpha[i] = if core[i] { 1.0 } else { 0.0 };
        }
    }

    // 5. CIE-Lab ring shade-matching on elliptical ring `dist <= r && !core`.
    let mut out_rgb = output.data.clone();
    if params.shade_match {
        let ring_r = (params.feather.round() as i32).max(1) as f32;
        let ring_r_sq = ring_r * ring_r;
        let mut ring_count = 0usize;
        let mut sum_dl = 0.0_f64;
        let mut sum_da = 0.0_f64;
        let mut sum_db = 0.0_f64;

        for i in 0..n {
            if !core[i] && dist_sq[i] <= ring_r_sq {
                let p = i * 3;
                let (ol, oa, ob) = rgb_u8_to_lab(out_rgb[p], out_rgb[p + 1], out_rgb[p + 2]);
                let (rl, ra, rb) = rgb_u8_to_lab(
                    ref_img.data[p],
                    ref_img.data[p + 1],
                    ref_img.data[p + 2],
                );
                sum_dl += f64::from(rl - ol);
                sum_da += f64::from(ra - oa);
                sum_db += f64::from(rb - ob);
                ring_count += 1;
            }
        }

        if ring_count > 50 {
            let inv = 1.0 / (ring_count as f64);
            let dl = (sum_dl * inv) as f32;
            let da = (sum_da * inv) as f32;
            let db = (sum_db * inv) as f32;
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

    // 6. Final alpha blend: clamp(ref * (1 - a) + out * a, 0, 255).
    let mut res = vec![0u8; n * 3];
    for i in 0..n {
        let a = alpha[i];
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
                res[p + c] = v.clamp(0.0, 255.0) as u8;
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

    let rl = 3.240479 * x - 1.537150 * y - 0.498535 * z;
    let gl = -0.969256 * x + 1.875992 * y + 0.041556 * z;
    let bl = 0.055648 * x - 0.204043 * y + 1.057311 * z;

    let r = (linear_to_srgb(rl.clamp(0.0, 1.0)).clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (linear_to_srgb(gl.clamp(0.0, 1.0)).clamp(0.0, 1.0) * 255.0).round() as u8;
    let b_u8 = (linear_to_srgb(bl.clamp(0.0, 1.0)).clamp(0.0, 1.0) * 255.0).round() as u8;
    (r, g, b_u8)
}

#[inline]
fn lanczos3_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * ax;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
    }
}

/// Separable Lanczos-3 resize matching PIL `Image.Resampling.LANCZOS`.
fn resize_rgb_lanczos3(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    let sw = src.width;
    let sh = src.height;
    let scale_x = (sw as f64) / (dst_w as f64);
    let scale_y = (sh as f64) / (dst_h as f64);
    let filter_x = scale_x.max(1.0);
    let filter_y = scale_y.max(1.0);
    let support_x = 3.0 * filter_x;
    let support_y = 3.0 * filter_y;

    // Horizontal pass -> f32 intermediate [sh, dst_w, 3].
    let mut tmp = vec![0.0_f32; sh * dst_w * 3];
    for dx in 0..dst_w {
        let center = (dx as f64 + 0.5) * scale_x - 0.5;
        let left = (center - support_x).floor() as isize;
        let right = (center + support_x).ceil() as isize;
        let mut weights = Vec::with_capacity((right - left + 1).max(1) as usize);
        let mut w_sum = 0.0_f64;
        for sx in left..=right {
            let wv = lanczos3_weight((sx as f64 - center) / filter_x);
            if wv != 0.0 {
                let csx = sx.clamp(0, (sw as isize) - 1) as usize;
                weights.push((csx, wv));
                w_sum += wv;
            }
        }
        let inv = if w_sum != 0.0 { 1.0 / w_sum } else { 1.0 };
        for sy in 0..sh {
            let mut acc = [0.0_f64; 3];
            for &(csx, wv) in &weights {
                let p = (sy * sw + csx) * 3;
                acc[0] += f64::from(src.data[p]) * wv;
                acc[1] += f64::from(src.data[p + 1]) * wv;
                acc[2] += f64::from(src.data[p + 2]) * wv;
            }
            let dp = (sy * dst_w + dx) * 3;
            tmp[dp] = (acc[0] * inv) as f32;
            tmp[dp + 1] = (acc[1] * inv) as f32;
            tmp[dp + 2] = (acc[2] * inv) as f32;
        }
    }

    // Vertical pass -> u8 [dst_h, dst_w, 3].
    let mut out = vec![0u8; dst_h * dst_w * 3];
    for dy in 0..dst_h {
        let center = (dy as f64 + 0.5) * scale_y - 0.5;
        let top = (center - support_y).floor() as isize;
        let bottom = (center + support_y).ceil() as isize;
        let mut weights = Vec::with_capacity((bottom - top + 1).max(1) as usize);
        let mut w_sum = 0.0_f64;
        for sy in top..=bottom {
            let wv = lanczos3_weight((sy as f64 - center) / filter_y);
            if wv != 0.0 {
                let csy = sy.clamp(0, (sh as isize) - 1) as usize;
                weights.push((csy, wv));
                w_sum += wv;
            }
        }
        let inv = if w_sum != 0.0 { 1.0 / w_sum } else { 1.0 };
        for dx in 0..dst_w {
            let mut acc = [0.0_f64; 3];
            for &(csy, wv) in &weights {
                let p = (csy * dst_w + dx) * 3;
                acc[0] += f64::from(tmp[p]) * wv;
                acc[1] += f64::from(tmp[p + 1]) * wv;
                acc[2] += f64::from(tmp[p + 2]) * wv;
            }
            let dp = (dy * dst_w + dx) * 3;
            out[dp] = (acc[0] * inv).clamp(0.0, 255.0).round() as u8;
            out[dp + 1] = (acc[1] * inv).clamp(0.0, 255.0).round() as u8;
            out[dp + 2] = (acc[2] * inv).clamp(0.0, 255.0).round() as u8;
        }
    }

    RgbImage {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}
