//! Pure-Rust image/video frame color correction (`Lab`, `Wavelet`, `WaveletAdaptive`, `Hsv`,
//! `Adain`, `None`).
//!
//! Lifted verbatim from SeedVR2's color correction (`seedvr2/color.py`, after
//! `numz/ComfyUI-SeedVR2_VideoUpscaler` `color_fix.py`, Apache-2.0) preserving exact numerical
//! parity. Operates on single frames stored in planar CHW `[3, H, W]` `f32` in `[-1.0, 1.0]`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Minimum alpha level (`[0, 255]`) included in masked color-correction statistics when any pixel
/// reaches this threshold (excludes faint ringing / anti-aliased background fringe, `cr-711`).
const ALPHA_MASK_THRESHOLD: u8 = 16;
/// Lower and upper bounds on AdaIN standard-deviation scaling to prevent amplifying residual VAE
/// noise on denoised dark/flat scenes (`cr-711`).
const ADAIN_SCALE_MIN: f64 = 0.25;
const ADAIN_SCALE_MAX: f64 = 2.5;

#[inline]
fn effective_alpha_threshold(mask: &[u8]) -> u8 {
    if mask.iter().any(|&a| a >= ALPHA_MASK_THRESHOLD) {
        ALPHA_MASK_THRESHOLD
    } else {
        1
    }
}

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else if fallback.is_finite() {
        fallback
    } else {
        0.0
    }
}

#[inline]
fn norm_to_unit_f64(v: f32) -> f64 {
    if v.is_finite() {
        ((f64::from(v) + 1.0) * 0.5).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn norm_to_unit_f32(v: f32) -> f32 {
    if v.is_finite() {
        ((v + 1.0) * 0.5).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Color correction method matching upstream `Correction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorCorrection {
    Lab,
    Wavelet,
    WaveletAdaptive,
    Hsv,
    Adain,
    None,
}

impl ColorCorrection {
    /// Parse a color correction method name (`"lab"`, `"wavelet"`, `"wavelet_adaptive"`,
    /// `"hsv"`, `"adain"`, `"none"`), trimmed and case-insensitive.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "lab" => Some(Self::Lab),
            "wavelet" => Some(Self::Wavelet),
            "wavelet_adaptive" => Some(Self::WaveletAdaptive),
            "hsv" => Some(Self::Hsv),
            "adain" => Some(Self::Adain),
            "none" => Some(Self::None),
            _ => None,
        }
    }

    /// Canonical lowercase name of this color correction method.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lab => "lab",
            Self::Wavelet => "wavelet",
            Self::WaveletAdaptive => "wavelet_adaptive",
            Self::Hsv => "hsv",
            Self::Adain => "adain",
            Self::None => "none",
        }
    }
}

/// Five dilated 3×3 replicate-padded binomial blurs (`[1,2,1;2,4,2;1,2,1]/16`) on one channel.
fn low_pass_channel(src: &[f32], h: usize, w: usize) -> Vec<f32> {
    if h == 0 || w == 0 {
        return Vec::new();
    }
    let mut cur = src.to_vec();
    let mut next = vec![0.0_f32; h * w];
    let min_dim = h.min(w);
    let max_rad = (min_dim / 8).max(1);
    for level in 0..5u32 {
        let r = (1usize << level).min(max_rad) as isize;
        let hi = h as isize - 1;
        let wi = w as isize - 1;
        next.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
            let yi = y as isize;
            let y0 = (yi - r).clamp(0, hi) as usize * w;
            let y1 = y * w;
            let y2 = (yi + r).clamp(0, hi) as usize * w;
            for x in 0..w {
                let xi = x as isize;
                let x0 = (xi - r).clamp(0, wi) as usize;
                let x2 = (xi + r).clamp(0, wi) as usize;
                let v = cur[y0 + x0]
                    + 2.0 * cur[y0 + x]
                    + cur[y0 + x2]
                    + 2.0 * cur[y1 + x0]
                    + 4.0 * cur[y1 + x]
                    + 2.0 * cur[y1 + x2]
                    + cur[y2 + x0]
                    + 2.0 * cur[y2 + x]
                    + cur[y2 + x2];
                out_row[x] = v * (1.0 / 16.0);
            }
        });
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

fn wavelet_frame_masked(
    restored: &[f32],
    source: &[f32],
    h: usize,
    w: usize,
    alpha_mask: Option<&[u8]>,
    any_non_finite: bool,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0_f32; 3 * hw];
    if any_non_finite {
        let threshold = alpha_mask.map(effective_alpha_threshold).unwrap_or(0);
        out.par_chunks_mut(hw).enumerate().for_each(|(c, dst)| {
            let r_ch = &restored[c * hw..(c + 1) * hw];
            let s_ch = &source[c * hw..(c + 1) * hw];
            let mut m_f32 = vec![0.0_f32; hw];
            let mut r_m = vec![0.0_f32; hw];
            let mut s_m = vec![0.0_f32; hw];
            for i in 0..hw {
                let alpha_ok = alpha_mask.is_none_or(|mask| mask[i] >= threshold);
                if alpha_ok && r_ch[i].is_finite() && s_ch[i].is_finite() {
                    m_f32[i] = 1.0;
                    r_m[i] = r_ch[i];
                    s_m[i] = s_ch[i];
                }
            }
            let m_low = low_pass_channel(&m_f32, h, w);
            let r_low = low_pass_channel(&r_m, h, w);
            let s_low = low_pass_channel(&s_m, h, w);
            for i in 0..hw {
                if !r_ch[i].is_finite() {
                    dst[i] = finite_or(s_ch[i], 0.0).clamp(-1.0, 1.0);
                } else {
                    let alpha_ok = alpha_mask.is_none_or(|mask| mask[i] >= threshold);
                    if alpha_ok && m_low[i] > 1e-6 {
                        let rl = r_low[i] / m_low[i];
                        let sl = s_low[i] / m_low[i];
                        dst[i] = (r_ch[i] - rl + sl).clamp(-1.0, 1.0);
                    } else {
                        dst[i] = r_ch[i].clamp(-1.0, 1.0);
                    }
                }
            }
        });
        return out;
    }
    if let Some(mask) = alpha_mask {
        let threshold = effective_alpha_threshold(mask);
        let m_f32: Vec<f32> = mask
            .iter()
            .map(|&a| if a >= threshold { 1.0 } else { 0.0 })
            .collect();
        let m_low = low_pass_channel(&m_f32, h, w);
        out.par_chunks_mut(hw).enumerate().for_each(|(c, dst)| {
            let r_ch = &restored[c * hw..(c + 1) * hw];
            let s_ch = &source[c * hw..(c + 1) * hw];
            let r_m: Vec<f32> = r_ch.iter().zip(&m_f32).map(|(&v, &m)| v * m).collect();
            let s_m: Vec<f32> = s_ch.iter().zip(&m_f32).map(|(&v, &m)| v * m).collect();
            let r_low = low_pass_channel(&r_m, h, w);
            let s_low = low_pass_channel(&s_m, h, w);
            for i in 0..hw {
                if mask[i] >= threshold {
                    let denom = m_low[i].max(1e-6);
                    let rl = r_low[i] / denom;
                    let sl = s_low[i] / denom;
                    dst[i] = (r_ch[i] - rl + sl).clamp(-1.0, 1.0);
                } else {
                    dst[i] = r_ch[i].clamp(-1.0, 1.0);
                }
            }
        });
        return out;
    }
    out.par_chunks_mut(hw).enumerate().for_each(|(c, dst)| {
        let r_ch = &restored[c * hw..(c + 1) * hw];
        let s_ch = &source[c * hw..(c + 1) * hw];
        let r_low = low_pass_channel(r_ch, h, w);
        let s_low = low_pass_channel(s_ch, h, w);
        for i in 0..hw {
            dst[i] = (r_ch[i] - r_low[i] + s_low[i]).clamp(-1.0, 1.0);
        }
    });
    out
}

const D65: [f64; 3] = [0.95047, 1.0, 1.08883];
const DELTA: f64 = 6.0 / 29.0;
const DELTA3: f64 = DELTA * DELTA * DELTA;
const KAPPA: f64 = (29.0 / 3.0) * (29.0 / 3.0) * (29.0 / 3.0);

// Exact inverse of the sRGB-to-XYZ matrix from `seedvr2/color.py`.
const RGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];
const XYZ_TO_RGB: [[f64; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

#[inline]
fn srgb_to_linear(c: f64) -> f64 {
    if c > 0.04045 {
        ((c + 0.055) / 1.055).powf(2.4)
    } else {
        c / 12.92
    }
}

#[inline]
fn linear_to_srgb(c: f64) -> f64 {
    if c > 0.0031308 {
        1.055 * c.max(0.0).powf(1.0 / 2.4) - 0.055
    } else {
        12.92 * c
    }
}

#[inline]
fn lab_f(t: f64) -> f64 {
    if t > DELTA3 {
        t.max(0.0).cbrt()
    } else {
        (t * KAPPA + 16.0) / 116.0
    }
}

#[inline]
fn lab_f_inv(t: f64) -> f64 {
    if t > DELTA {
        t * t * t
    } else {
        (116.0 * t - 16.0) / KAPPA
    }
}

/// How many pixels one core converts at a time.
const SHARE: usize = 1 << 14;

/// `convert` of each pixel, given its number, into three planes.
fn each_pixel(planes: [&mut [f32]; 3], convert: impl Fn(usize) -> [f32; 3] + Sync) {
    let [p0, p1, p2] = planes.map(|plane| plane.par_chunks_mut(SHARE));
    (p0, p1, p2).into_par_iter().enumerate().for_each(|(share, (p0, p1, p2))| {
        for k in 0..p0.len() {
            [p0[k], p1[k], p2[k]] = convert(share * SHARE + k);
        }
    });
}

fn to_lab(rgb: &[f32], hw: usize) -> [Vec<f32>; 3] {
    let mut l_ch = vec![0.0_f32; hw];
    let mut a_ch = vec![0.0_f32; hw];
    let mut b_ch = vec![0.0_f32; hw];
    let (r_in, g_in, b_in) = (&rgb[..hw], &rgb[hw..2 * hw], &rgb[2 * hw..3 * hw]);
    each_pixel([&mut l_ch, &mut a_ch, &mut b_ch], |i| {
        let r = srgb_to_linear(norm_to_unit_f64(r_in[i]));
        let g = srgb_to_linear(norm_to_unit_f64(g_in[i]));
        let b = srgb_to_linear(norm_to_unit_f64(b_in[i]));
        let fx =
            lab_f((RGB_TO_XYZ[0][0] * r + RGB_TO_XYZ[0][1] * g + RGB_TO_XYZ[0][2] * b) / D65[0]);
        let fy =
            lab_f((RGB_TO_XYZ[1][0] * r + RGB_TO_XYZ[1][1] * g + RGB_TO_XYZ[1][2] * b) / D65[1]);
        let fz =
            lab_f((RGB_TO_XYZ[2][0] * r + RGB_TO_XYZ[2][1] * g + RGB_TO_XYZ[2][2] * b) / D65[2]);
        [
            (116.0 * fy - 16.0) as f32,
            (500.0 * (fx - fy)) as f32,
            (200.0 * (fy - fz)) as f32,
        ]
    });
    [l_ch, a_ch, b_ch]
}

fn from_lab(lab: &[Vec<f32>; 3], hw: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; 3 * hw];
    let (r_out, rest) = out.split_at_mut(hw);
    let (g_out, b_out) = rest.split_at_mut(hw);
    each_pixel([r_out, g_out, b_out], |i| {
        let fy = (f64::from(lab[0][i]) + 16.0) / 116.0;
        let fx = fy + f64::from(lab[1][i]) / 500.0;
        let fz = fy - f64::from(lab[2][i]) / 200.0;
        let x = lab_f_inv(fx) * D65[0];
        let y = lab_f_inv(fy) * D65[1];
        let z = lab_f_inv(fz) * D65[2];
        let r =
            linear_to_srgb(XYZ_TO_RGB[0][0] * x + XYZ_TO_RGB[0][1] * y + XYZ_TO_RGB[0][2] * z);
        let g =
            linear_to_srgb(XYZ_TO_RGB[1][0] * x + XYZ_TO_RGB[1][1] * y + XYZ_TO_RGB[1][2] * z);
        let b =
            linear_to_srgb(XYZ_TO_RGB[2][0] * x + XYZ_TO_RGB[2][1] * y + XYZ_TO_RGB[2][2] * z);
        [r, g, b].map(|v| (v.clamp(0.0, 1.0) * 2.0 - 1.0) as f32)
    });
    out
}

/// Exact quantile matching (`values.len() == reference.len()`).
fn quantile_match(values: &[f32], reference: &[f32]) -> Vec<f32> {
    let n = values.len();
    debug_assert_eq!(n, reference.len());
    let mut order: Vec<(f32, u32)> = values.iter().copied().zip(0..).collect();
    order.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut ref_sorted = reference.to_vec();
    ref_sorted.par_sort_unstable_by(f32::total_cmp);
    let mut matched = vec![0.0_f32; n];
    for (&(_, idx), value) in order.iter().zip(ref_sorted) {
        matched[idx as usize] = value;
    }
    matched
}

/// Quantile resampling for unequal counts (used by 12-bin HSV saturation matching).
fn quantile_resample(values: &[f32], reference: &[f32]) -> Vec<f32> {
    let n = values.len();
    let m = reference.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut ref_sorted = reference.to_vec();
    ref_sorted.sort_unstable_by(f32::total_cmp);
    let denom = n.saturating_sub(1).max(1);
    let mut matched = vec![0.0_f32; n];
    for (rank, &idx) in order.iter().enumerate() {
        let r_idx = (rank * (m - 1)) / denom;
        matched[idx] = ref_sorted[r_idx];
    }
    matched
}

fn lab_frame_masked(
    restored: &[f32],
    source: &[f32],
    h: usize,
    w: usize,
    alpha_mask: Option<&[u8]>,
    active_idx: Option<&[usize]>,
    any_non_finite: bool,
) -> Vec<f32> {
    let hw = h * w;
    let wav = wavelet_frame_masked(restored, source, h, w, alpha_mask, any_non_finite);
    if let Some(indices) = active_idx {
        if indices.is_empty() {
            return wav;
        }
        let [mut l_c, mut a_c, mut b_c] = to_lab(&wav, hw);
        let [l_s, a_s, b_s] = to_lab(source, hw);
        let gather = |plane: &[f32]| -> Vec<f32> { indices.iter().map(|&i| plane[i]).collect() };
        let (l_cf, l_sf) = (gather(&l_c), gather(&l_s));
        let (a_cf, a_sf) = (gather(&a_c), gather(&a_s));
        let (b_cf, b_sf) = (gather(&b_c), gather(&b_s));
        let (l_m, (a_m, b_m)) = rayon::join(
            || quantile_match(&l_cf, &l_sf),
            || rayon::join(|| quantile_match(&a_cf, &a_sf), || quantile_match(&b_cf, &b_sf)),
        );
        for (k, &i) in indices.iter().enumerate() {
            l_c[i] = 0.8 * l_c[i] + 0.2 * l_m[k];
            a_c[i] = a_m[k];
            b_c[i] = b_m[k];
        }
        return from_lab(&[l_c, a_c, b_c], hw);
    }
    let [mut l_c, a_c, b_c] = to_lab(&wav, hw);
    let [l_s, a_s, b_s] = to_lab(source, hw);
    let (l_m, (a_m, b_m)) = rayon::join(
        || quantile_match(&l_c, &l_s),
        || rayon::join(|| quantile_match(&a_c, &a_s), || quantile_match(&b_c, &b_s)),
    );
    for i in 0..hw {
        l_c[i] = 0.8 * l_c[i] + 0.2 * l_m[i];
    }
    from_lab(&[l_c, a_m, b_m], hw)
}

fn adain_frame_masked(
    restored: &[f32],
    source: &[f32],
    hw: usize,
    active_idx: Option<&[usize]>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; 3 * hw];
    for c in 0..3 {
        let r = &restored[c * hw..(c + 1) * hw];
        let s = &source[c * hw..(c + 1) * hw];
        let mut r_sum = 0.0_f64;
        let mut s_sum = 0.0_f64;
        let mut finite_n = 0usize;
        if let Some(indices) = active_idx {
            for &i in indices {
                if r[i].is_finite() && s[i].is_finite() {
                    r_sum += f64::from(r[i]);
                    s_sum += f64::from(s[i]);
                    finite_n += 1;
                }
            }
        } else {
            for i in 0..hw {
                if r[i].is_finite() && s[i].is_finite() {
                    r_sum += f64::from(r[i]);
                    s_sum += f64::from(s[i]);
                    finite_n += 1;
                }
            }
        }
        let dst = &mut out[c * hw..(c + 1) * hw];
        if finite_n == 0 {
            for i in 0..hw {
                dst[i] = finite_or(r[i], s[i]);
            }
            continue;
        }
        let n_f = finite_n as f64;
        let denom = finite_n.saturating_sub(1).max(1) as f64;
        let r_mean = r_sum / n_f;
        let s_mean = s_sum / n_f;
        let mut r_var_sum = 0.0_f64;
        let mut s_var_sum = 0.0_f64;
        if let Some(indices) = active_idx {
            for &i in indices {
                if r[i].is_finite() && s[i].is_finite() {
                    r_var_sum += (f64::from(r[i]) - r_mean).powi(2);
                    s_var_sum += (f64::from(s[i]) - s_mean).powi(2);
                }
            }
        } else {
            for i in 0..hw {
                if r[i].is_finite() && s[i].is_finite() {
                    r_var_sum += (f64::from(r[i]) - r_mean).powi(2);
                    s_var_sum += (f64::from(s[i]) - s_mean).powi(2);
                }
            }
        }
        let r_var = r_var_sum / denom;
        let s_var = s_var_sum / denom;
        let raw_scale = (s_var + 1e-5).sqrt() / (r_var + 1e-5).sqrt();
        let scale = if raw_scale.is_finite() {
            raw_scale.clamp(ADAIN_SCALE_MIN, ADAIN_SCALE_MAX) as f32
        } else {
            1.0
        };
        let rm = r_mean as f32;
        let sm = s_mean as f32;
        for i in 0..hw {
            dst[i] = if r[i].is_finite() {
                (r[i] - rm) * scale + sm
            } else {
                finite_or(s[i], sm)
            };
        }
    }
    out
}

fn to_hsv(rgb: &[f32], hw: usize) -> [Vec<f32>; 3] {
    let mut h_ch = vec![0.0_f32; hw];
    let mut s_ch = vec![0.0_f32; hw];
    let mut v_ch = vec![0.0_f32; hw];
    let (r_in, g_in, b_in) = (&rgb[..hw], &rgb[hw..2 * hw], &rgb[2 * hw..3 * hw]);
    for i in 0..hw {
        let r = norm_to_unit_f32(r_in[i]);
        let g = norm_to_unit_f32(g_in[i]);
        let b = norm_to_unit_f32(b_in[i]);
        let max_v = r.max(g).max(b);
        let min_v = r.min(g).min(b);
        let spread = max_v - min_v;
        let hue = if spread > 1e-10 {
            let raw = if max_v == r {
                ((g - b) / spread).rem_euclid(6.0)
            } else if max_v == g {
                (b - r) / spread + 2.0
            } else {
                (r - g) / spread + 4.0
            };
            raw / 6.0
        } else {
            0.0
        };
        let sat = if max_v > 1e-10 { spread / max_v } else { 0.0 };
        h_ch[i] = hue;
        s_ch[i] = sat;
        v_ch[i] = max_v;
    }
    [h_ch, s_ch, v_ch]
}

fn from_hsv(hsv: &[Vec<f32>; 3], hw: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; 3 * hw];
    let (r_out, rest) = out.split_at_mut(hw);
    let (g_out, b_out) = rest.split_at_mut(hw);
    for i in 0..hw {
        let h6 = hsv[0][i] * 6.0;
        let s = hsv[1][i];
        let v = hsv[2][i];
        let ch = |offset: f32| -> f32 {
            let k = (offset + h6).rem_euclid(6.0);
            let f = k.min(4.0 - k).clamp(0.0, 1.0);
            ((v - v * s * f).clamp(0.0, 1.0)) * 2.0 - 1.0
        };
        r_out[i] = ch(5.0);
        g_out[i] = ch(3.0);
        b_out[i] = ch(1.0);
    }
    out
}

fn hsv_frame_masked(
    restored: &[f32],
    source: &[f32],
    hw: usize,
    active_idx: Option<&[usize]>,
) -> Vec<f32> {
    let [h_c, s_c, v_c] = to_hsv(restored, hw);
    let [h_s, s_s, _] = to_hsv(source, hw);
    let mut matched = s_c.clone();
    for bin in 0..12usize {
        let low = bin as f32 / 12.0;
        let high = (bin + 1) as f32 / 12.0;
        let in_bin = |h: f32| (h >= low && h < high) || (bin == 0 && h >= 11.0 / 12.0);
        let (mine_idx, their_vals): (Vec<usize>, Vec<f32>) = if let Some(indices) = active_idx {
            (
                indices.iter().copied().filter(|&i| in_bin(h_c[i])).collect(),
                indices
                    .iter()
                    .copied()
                    .filter(|&i| in_bin(h_s[i]))
                    .map(|i| s_s[i])
                    .collect(),
            )
        } else {
            (
                (0..hw).filter(|&i| in_bin(h_c[i])).collect(),
                (0..hw)
                    .filter(|&i| in_bin(h_s[i]))
                    .map(|i| s_s[i])
                    .collect(),
            )
        };
        if mine_idx.len() > 100 && their_vals.len() > 100 {
            let mine_vals: Vec<f32> = mine_idx.iter().map(|&i| s_c[i]).collect();
            let res = quantile_resample(&mine_vals, &their_vals);
            for (k, &idx) in mine_idx.iter().enumerate() {
                matched[idx] = res[k];
            }
        }
    }
    from_hsv(&[h_c, matched, v_c], hw)
}

fn wavelet_adaptive_frame_masked(
    restored: &[f32],
    source: &[f32],
    h: usize,
    w: usize,
    alpha_mask: Option<&[u8]>,
    active_idx: Option<&[usize]>,
    any_non_finite: bool,
) -> Vec<f32> {
    let hw = h * w;
    let base = wavelet_frame_masked(restored, source, h, w, alpha_mask, any_non_finite);
    let saturated = hsv_frame_masked(restored, source, hw, active_idx);
    let ref_sat = to_hsv(source, hw)[1].clone();
    let res_sat = to_hsv(restored, hw)[1].clone();
    let base_sat = to_hsv(&base, hw)[1].clone();
    let mut out = vec![0.0_f32; 3 * hw];
    for i in 0..hw {
        let w_raw = 1.0 / (1.0 + (-5.0 * (res_sat[i] - ref_sat[i] - 0.15)).exp());
        let w_blend = if base_sat[i] - ref_sat[i] > 0.075 {
            w_raw
        } else {
            0.0
        };
        for c in 0..3 {
            let k = c * hw + i;
            out[k] = base[k] * (1.0 - w_blend) + saturated[k] * w_blend;
        }
    }
    out
}

/// Apply `method` color matching to planar `[3, H, W]` `f32` frames in `[-1.0, 1.0]`.
pub fn correct_frame_chw_f32(
    restored: &[f32],
    source: &[f32],
    height: usize,
    width: usize,
    method: ColorCorrection,
) -> Vec<f32> {
    correct_frame_chw_f32_masked(restored, source, height, width, method, None)
}

/// Apply `method` color matching to planar `[3, H, W]` `f32` frames in `[-1.0, 1.0]`, computing
/// global distribution statistics (Lab quantiles, AdaIN mean/variance, HSV hue-bin saturation)
/// strictly over `alpha_mask[i] >= 16` pixels (falling back to `> 0` only when no pixel reaches
/// `16`) and ignoring non-finite (`NaN`/`Inf`) pixels so a bad pixel never poisons the frame.
pub fn correct_frame_chw_f32_masked(
    restored: &[f32],
    source: &[f32],
    height: usize,
    width: usize,
    method: ColorCorrection,
    alpha_mask: Option<&[u8]>,
) -> Vec<f32> {
    if height == 0 || width == 0 {
        return Vec::new();
    }
    let hw = height * width;
    debug_assert_eq!(restored.len(), 3 * hw);
    debug_assert_eq!(source.len(), 3 * hw);
    let any_non_finite =
        restored.iter().any(|v| !v.is_finite()) || source.iter().any(|v| !v.is_finite());
    let valid_mask = alpha_mask.filter(|mask| mask.len() == hw);
    let active_storage: Option<Vec<usize>> = if let Some(mask) = valid_mask {
        let threshold = effective_alpha_threshold(mask);
        let idxs: Vec<usize> = (0..hw)
            .filter(|&i| {
                mask[i] >= threshold
                    && (!any_non_finite
                        || (restored[i].is_finite()
                            && restored[hw + i].is_finite()
                            && restored[2 * hw + i].is_finite()
                            && source[i].is_finite()
                            && source[hw + i].is_finite()
                            && source[2 * hw + i].is_finite()))
            })
            .collect();
        if !any_non_finite && (idxs.is_empty() || idxs.len() == hw) {
            None
        } else {
            Some(idxs)
        }
    } else if any_non_finite {
        let idxs: Vec<usize> = (0..hw)
            .filter(|&i| {
                restored[i].is_finite()
                    && restored[hw + i].is_finite()
                    && restored[2 * hw + i].is_finite()
                    && source[i].is_finite()
                    && source[hw + i].is_finite()
                    && source[2 * hw + i].is_finite()
            })
            .collect();
        Some(idxs)
    } else {
        None
    };
    let active = active_storage.as_deref();
    let eff_mask = valid_mask.filter(|_| active.is_some());
    match method {
        ColorCorrection::None => {
            if !any_non_finite {
                restored.to_vec()
            } else {
                restored
                    .iter()
                    .zip(source.iter())
                    .map(|(&r, &s)| finite_or(r, s))
                    .collect()
            }
        }
        ColorCorrection::Wavelet => {
            wavelet_frame_masked(restored, source, height, width, eff_mask, any_non_finite)
        }
        ColorCorrection::Lab => lab_frame_masked(
            restored,
            source,
            height,
            width,
            eff_mask,
            active,
            any_non_finite,
        ),
        ColorCorrection::Adain => adain_frame_masked(restored, source, hw, active),
        ColorCorrection::Hsv => hsv_frame_masked(restored, source, hw, active),
        ColorCorrection::WaveletAdaptive => wavelet_adaptive_frame_masked(
            restored,
            source,
            height,
            width,
            eff_mask,
            active,
            any_non_finite,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_roundtrip_and_color_correction_invariants() {
        for m in [
            ColorCorrection::Lab,
            ColorCorrection::Wavelet,
            ColorCorrection::WaveletAdaptive,
            ColorCorrection::Hsv,
            ColorCorrection::Adain,
            ColorCorrection::None,
        ] {
            assert_eq!(ColorCorrection::parse(m.as_str()), Some(m));
            assert_eq!(
                ColorCorrection::parse(&format!("  {}  ", m.as_str().to_ascii_uppercase())),
                Some(m)
            );
        }
        assert_eq!(ColorCorrection::parse("bogus"), None);
        assert!(correct_frame_chw_f32(&[], &[], 0, 16, ColorCorrection::Lab).is_empty());

        // Constant frame is preserved across all 6 methods; None is bit-identical.
        let (h, w) = (16usize, 16usize);
        let c = vec![0.25_f32; 3 * h * w];
        assert_eq!(
            correct_frame_chw_f32(&c, &c, h, w, ColorCorrection::None),
            c
        );
        for m in [
            ColorCorrection::Lab,
            ColorCorrection::Wavelet,
            ColorCorrection::WaveletAdaptive,
            ColorCorrection::Hsv,
            ColorCorrection::Adain,
        ] {
            let out = correct_frame_chw_f32(&c, &c, h, w, m);
            assert_eq!(out.len(), c.len());
            assert!(
                out.iter().all(|&v| v.is_finite() && (v - 0.25).abs() < 1e-2),
                "constant frame drifted under {m:?}"
            );
        }

        // AdaIN shifts per-channel mean/variance exactly to match source statistics.
        let hw = h * w;
        let mut restored = vec![0.0_f32; 3 * hw];
        let mut source = vec![0.0_f32; 3 * hw];
        for i in 0..hw {
            let t = (i as f32) / (hw as f32) * 2.0 - 1.0;
            restored[i] = t * 0.25 + 0.1;
            restored[hw + i] = t * 0.4 - 0.2;
            restored[2 * hw + i] = -t * 0.3;
            source[i] = t * 0.6 - 0.15;
            source[hw + i] = t * 0.2 + 0.35;
            source[2 * hw + i] = t * 0.5 + 0.05;
        }
        let adain = correct_frame_chw_f32(&restored, &source, h, w, ColorCorrection::Adain);
        for ch in 0..3 {
            let mean_out: f64 = adain[ch * hw..(ch + 1) * hw]
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>()
                / hw as f64;
            let mean_src: f64 = source[ch * hw..(ch + 1) * hw]
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>()
                / hw as f64;
            assert!((mean_out - mean_src).abs() < 1e-5, "channel {ch} mean mismatch");
        }

        // Deterministic repeatability for Lab + Wavelet + WaveletAdaptive + Hsv (bit-exact across runs).
        for m in [
            ColorCorrection::Lab,
            ColorCorrection::Wavelet,
            ColorCorrection::WaveletAdaptive,
            ColorCorrection::Hsv,
        ] {
            let a = correct_frame_chw_f32(&restored, &source, h, w, m);
            let b = correct_frame_chw_f32(&restored, &source, h, w, m);
            assert!(
                a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{m:?} must be bit-exact repeatable"
            );
            assert!(a.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        }
    }

    #[test]
    fn a_pixel_converts_the_same_whoever_shares_the_frame() {
        let hw = 2 * SHARE + 7;
        let rgb: Vec<f32> = (0..3 * hw).map(|i| (i * 7919 % 2003) as f32 / 1001.0 - 1.0).collect();
        let lab = to_lab(&rgb, hw);
        let back = from_lab(&lab, hw);
        for i in 0..hw {
            let alone = to_lab(&[rgb[i], rgb[hw + i], rgb[2 * hw + i]], 1);
            let alone_back = from_lab(&alone, 1);
            for c in 0..3 {
                assert_eq!(lab[c][i].to_bits(), alone[c][0].to_bits(), "pixel {i} channel {c}");
                assert_eq!(back[c * hw + i].to_bits(), alone_back[c].to_bits(), "pixel {i} channel {c}");
            }
        }
    }

    #[test]
    fn masked_color_correction_ignores_transparent_background_statistics() {
        let (h, w) = (16usize, 16usize);
        let hw = h * w;
        let mut mask = vec![0u8; hw];
        let mut source = vec![-1.0_f32; 3 * hw];
        let mut restored = vec![-1.0_f32; 3 * hw];
        // Small bright warm subject (25% of canvas) surrounded by 75% transparent pixels with
        // mismatched restored vs source background colors.
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if (4..12).contains(&y) && (4..12).contains(&x) {
                    mask[i] = 255;
                    let grad = ((y - 4) * 8 + (x - 4)) as f32 / 64.0;
                    source[i] = 0.5 + 0.3 * grad;
                    source[hw + i] = 0.3 + 0.2 * grad;
                    source[2 * hw + i] = 0.1 + 0.1 * grad;
                    // Restored subject has exact same distribution, shifted slightly in red.
                    restored[i] = 0.4 + 0.3 * grad;
                    restored[hw + i] = 0.3 + 0.2 * grad;
                    restored[2 * hw + i] = 0.1 + 0.1 * grad;
                } else {
                    // Transparent background differs wildly between source (black) and restored (cyan).
                    source[i] = -1.0;
                    source[hw + i] = -1.0;
                    source[2 * hw + i] = -1.0;
                    restored[i] = -1.0;
                    restored[hw + i] = 0.8;
                    restored[2 * hw + i] = 0.8;
                }
            }
        }

        // Masked AdaIN must match foreground mean exactly without being pulled down by transparent pixels.
        let adain_masked =
            correct_frame_chw_f32_masked(&restored, &source, h, w, ColorCorrection::Adain, Some(&mask));
        let adain_unmasked =
            correct_frame_chw_f32(&restored, &source, h, w, ColorCorrection::Adain);
        let fg_mean = |buf: &[f32], ch: usize| -> f64 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for i in 0..hw {
                if mask[i] > 0 {
                    sum += f64::from(buf[ch * hw + i]);
                    cnt += 1;
                }
            }
            sum / cnt as f64
        };
        let src_g = fg_mean(&source, 1);
        let masked_g = fg_mean(&adain_masked, 1);
        let unmasked_g = fg_mean(&adain_unmasked, 1);
        assert!(
            (masked_g - src_g).abs() < 1e-4,
            "masked AdaIN fg green mean drifted: got {masked_g} vs {src_g}"
        );
        assert!(
            (unmasked_g - src_g).abs() > 0.2,
            "expected unmasked AdaIN to be distorted by transparent bg, got {unmasked_g} vs {src_g}"
        );

        // Masked Lab quantile matching must also stay clean over foreground pixels.
        let lab_masked =
            correct_frame_chw_f32_masked(&restored, &source, h, w, ColorCorrection::Lab, Some(&mask));
        let lab_unmasked = correct_frame_chw_f32(&restored, &source, h, w, ColorCorrection::Lab);
        let masked_lab_g = fg_mean(&lab_masked, 1);
        let unmasked_lab_g = fg_mean(&lab_unmasked, 1);
        assert!(
            (masked_lab_g - src_g).abs() < (unmasked_lab_g - src_g).abs(),
            "masked Lab ({masked_lab_g}) should stay closer to source fg ({src_g}) than unmasked Lab ({unmasked_lab_g})"
        );
    }

    #[test]
    fn color_correction_guards_nan_inf_and_clamps_adain_scale() {
        let (h, w) = (16usize, 16usize);
        let hw = h * w;
        let mut source = vec![0.0_f32; 3 * hw];
        let mut restored = vec![0.0_f32; 3 * hw];
        for i in 0..hw {
            let t = (i as f32) / (hw as f32) * 0.4 - 0.2;
            for c in 0..3 {
                source[c * hw + i] = t + 0.1 * c as f32;
                restored[c * hw + i] = t + 0.05 + 0.1 * c as f32;
            }
        }
        // Inject single-pixel NaN, +Inf, -Inf into restored channels (reproduces FP16 VAE overflow).
        restored[0] = f32::NAN;
        restored[hw + 17] = f32::INFINITY;
        restored[2 * hw + 33] = f32::NEG_INFINITY;

        for m in [
            ColorCorrection::Adain,
            ColorCorrection::Wavelet,
            ColorCorrection::Lab,
            ColorCorrection::Hsv,
            ColorCorrection::WaveletAdaptive,
            ColorCorrection::None,
        ] {
            let out = correct_frame_chw_f32(&restored, &source, h, w, m);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "{m:?} leaked non-finite value into output"
            );
            // Unaffected distant pixel must not collapse to black (-1.0) or NaN.
            let sample = out[hw / 2];
            assert!(
                (sample - source[hw / 2]).abs() < 0.25,
                "{m:?} distorted healthy pixel: got {sample} vs source {}",
                source[hw / 2]
            );
        }

        // AdaIN scale cap: denoised dark scene with 10x smaller restored std than source std must
        // clamp scale at ADAIN_SCALE_MAX (2.5) instead of blowing up subtle noise by ~10x.
        let mut dark_src = vec![0.0_f32; 3 * hw];
        let mut dark_res = vec![0.0_f32; 3 * hw];
        for i in 0..hw {
            let sign = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            for c in 0..3 {
                dark_src[c * hw + i] = -0.8 + 0.20 * sign; // std = 0.20
                dark_res[c * hw + i] = -0.8 + 0.02 * sign; // std = 0.02 -> raw scale ~= 10x
            }
        }
        let clamped = correct_frame_chw_f32(&dark_res, &dark_src, h, w, ColorCorrection::Adain);
        // With scale clamped to 2.5: -0.8 + 0.02 * 2.5 = -0.75 (deviation = 0.05, not 0.20).
        let dev = (clamped[0] - (-0.8)).abs();
        assert!(
            (dev - 0.05).abs() < 1e-2,
            "expected AdaIN scale capped at 2.5 (dev ~0.05), got dev={dev} (val={})",
            clamped[0]
        );
    }

    #[test]
    fn masked_color_correction_excludes_low_alpha_ringing_fringe() {
        let (h, w) = (16usize, 16usize);
        let hw = h * w;
        let mut mask = vec![0u8; hw];
        let mut source = vec![0.0_f32; 3 * hw];
        let mut restored = vec![0.0_f32; 3 * hw];
        for i in 0..hw {
            if i < hw / 4 {
                // True opaque foreground (warm positive values).
                mask[i] = 255;
                for c in 0..3 {
                    source[c * hw + i] = 0.5;
                    restored[c * hw + i] = 0.4;
                }
            } else {
                // Low-alpha ringing fringe (`a == 6 < 16`) with mismatched dark colors.
                mask[i] = 6;
                for c in 0..3 {
                    source[c * hw + i] = -1.0;
                    restored[c * hw + i] = 0.9;
                }
            }
        }
        let adain =
            correct_frame_chw_f32_masked(&restored, &source, h, w, ColorCorrection::Adain, Some(&mask));
        // Foreground pixels must match foreground source mean (0.5), unaffected by `a == 6` fringe.
        assert!(
            (adain[0] - 0.5).abs() < 1e-4,
            "a==6 ringing fringe contaminated masked AdaIN: got {} vs 0.5",
            adain[0]
        );
    }
}
