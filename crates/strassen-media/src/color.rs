//! Pure-Rust image/video frame color correction (`Lab`, `Wavelet`, `WaveletAdaptive`, `Hsv`,
//! `Adain`, `None`).
//!
//! Lifted verbatim from SeedVR2's color correction (`seedvr2/color.py`, after
//! `numz/ComfyUI-SeedVR2_VideoUpscaler` `color_fix.py`, Apache-2.0) preserving exact numerical
//! parity. Operates on single frames stored in planar CHW `[3, H, W]` `f32` in `[-1.0, 1.0]`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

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

fn wavelet_frame(restored: &[f32], source: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0_f32; 3 * hw];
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
        let r = srgb_to_linear(((f64::from(r_in[i]) + 1.0) * 0.5).clamp(0.0, 1.0));
        let g = srgb_to_linear(((f64::from(g_in[i]) + 1.0) * 0.5).clamp(0.0, 1.0));
        let b = srgb_to_linear(((f64::from(b_in[i]) + 1.0) * 0.5).clamp(0.0, 1.0));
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

fn lab_frame(restored: &[f32], source: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let wav = wavelet_frame(restored, source, h, w);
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

fn adain_frame(restored: &[f32], source: &[f32], hw: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; 3 * hw];
    let denom = (hw.saturating_sub(1)).max(1) as f64;
    for c in 0..3 {
        let r = &restored[c * hw..(c + 1) * hw];
        let s = &source[c * hw..(c + 1) * hw];
        let r_mean = r.iter().map(|&v| f64::from(v)).sum::<f64>() / hw.max(1) as f64;
        let s_mean = s.iter().map(|&v| f64::from(v)).sum::<f64>() / hw.max(1) as f64;
        let r_var = r.iter().map(|&v| (f64::from(v) - r_mean).powi(2)).sum::<f64>() / denom;
        let s_var = s.iter().map(|&v| (f64::from(v) - s_mean).powi(2)).sum::<f64>() / denom;
        let scale = ((s_var + 1e-5).sqrt() / (r_var + 1e-5).sqrt()) as f32;
        let rm = r_mean as f32;
        let sm = s_mean as f32;
        let dst = &mut out[c * hw..(c + 1) * hw];
        for i in 0..hw {
            dst[i] = (r[i] - rm) * scale + sm;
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
        let r = ((r_in[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let g = ((g_in[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let b = ((b_in[i] + 1.0) * 0.5).clamp(0.0, 1.0);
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

fn hsv_frame(restored: &[f32], source: &[f32], hw: usize) -> Vec<f32> {
    let [h_c, s_c, v_c] = to_hsv(restored, hw);
    let [h_s, s_s, _] = to_hsv(source, hw);
    let mut matched = s_c.clone();
    for bin in 0..12usize {
        let low = bin as f32 / 12.0;
        let high = (bin + 1) as f32 / 12.0;
        let in_bin = |h: f32| (h >= low && h < high) || (bin == 0 && h >= 11.0 / 12.0);
        let mine_idx: Vec<usize> = (0..hw).filter(|&i| in_bin(h_c[i])).collect();
        let their_vals: Vec<f32> = (0..hw)
            .filter(|&i| in_bin(h_s[i]))
            .map(|i| s_s[i])
            .collect();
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

fn wavelet_adaptive_frame(restored: &[f32], source: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let base = wavelet_frame(restored, source, h, w);
    let saturated = hsv_frame(restored, source, hw);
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
    if height == 0 || width == 0 {
        return Vec::new();
    }
    let hw = height * width;
    debug_assert_eq!(restored.len(), 3 * hw);
    debug_assert_eq!(source.len(), 3 * hw);
    match method {
        ColorCorrection::None => restored.to_vec(),
        ColorCorrection::Wavelet => wavelet_frame(restored, source, height, width),
        ColorCorrection::Lab => lab_frame(restored, source, height, width),
        ColorCorrection::Adain => adain_frame(restored, source, hw),
        ColorCorrection::Hsv => hsv_frame(restored, source, hw),
        ColorCorrection::WaveletAdaptive => {
            wavelet_adaptive_frame(restored, source, height, width)
        }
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
}
