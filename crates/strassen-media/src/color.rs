//! Pure-Rust image/video frame and batch color correction (`Lab`, `Wavelet`, `WaveletAdaptive`,
//! `Hsv`, `Adain`, `None`).
//!
//! Lifted verbatim from SeedVR2's color correction (`seedvr2/color.py`, after
//! `numz/ComfyUI-SeedVR2_VideoUpscaler` `color_fix.py`, Apache-2.0) preserving exact numerical
//! parity. Operates on planar CHW `[3, H, W]` `f32` frames (nominally in `[-1.0, 1.0]`; decoder
//! outputs are accepted unclamped so pre-clamp statistics and wavelet decomposition match upstream,
//! with final clamping deferred to output quantization).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::signs::Sign;

/// The least alpha that counts as the subject, so the faint fringe a cut-out leaves doesn't pull its colors. 1 where nothing reaches it.
fn least_alpha(mask: &[u8]) -> u8 {
    const SUBJECT: u8 = 16;
    if mask.iter().any(|&a| a >= SUBJECT) { SUBJECT } else { 1 }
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
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0_f32; 3 * hw];
    if let Some(mask) = alpha_mask {
        let least = least_alpha(mask);
        let m_f32: Vec<f32> = mask.iter().map(|&a| if a >= least { 1.0 } else { 0.0 }).collect();
        let m_low = low_pass_channel(&m_f32, h, w);
        out.par_chunks_mut(hw).enumerate().for_each(|(c, dst)| {
            let r_ch = &restored[c * hw..(c + 1) * hw];
            let s_ch = &source[c * hw..(c + 1) * hw];
            let r_m: Vec<f32> = r_ch.iter().zip(&m_f32).map(|(&v, &m)| v * m).collect();
            let s_m: Vec<f32> = s_ch.iter().zip(&m_f32).map(|(&v, &m)| v * m).collect();
            let r_low = low_pass_channel(&r_m, h, w);
            let s_low = low_pass_channel(&s_m, h, w);
            for i in 0..hw {
                if mask[i] >= least {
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

/// Maximum total pixels (`frame_count * height * width`) handled by the exact full-batch sort
/// path (~7–8 1080p frames, <= ~512 MiB peak RAM). Above this threshold, batch `Lab`, `Hsv`, and
/// `WaveletAdaptive` automatically switch to a 2-pass streaming 65,535-bin CDF estimator whose
/// memory is O(1) in frame count (~3–13 MiB histograms + 1 frame).
const EXACT_BATCH_PIXEL_LIMIT: usize = 16 * 1024 * 1024;
/// 65,535 bins (`65,534` even intervals) so `0.0` in `[-128, 128]` lands on exact bin `32,767`,
/// giving ~0.002 Lab / ~0.000015 HSV resolution (~250× finer than 1 `u8` LSB).
const CDF_BINS: usize = 65_535;
const CDF_LAST: usize = CDF_BINS - 1;
const LAB_L_MIN: f32 = 0.0;
const LAB_L_MAX: f32 = 100.0;
const LAB_AB_MIN: f32 = -128.0;
const LAB_AB_MAX: f32 = 128.0;
const SCATTER_HEARTBEAT_MASK: usize = (1 << 20) - 1;

#[inline]
fn rgb_to_lab_pixel(r_in: f32, g_in: f32, b_in: f32) -> [f32; 3] {
    let r = srgb_to_linear(((f64::from(r_in) + 1.0) * 0.5).clamp(0.0, 1.0));
    let g = srgb_to_linear(((f64::from(g_in) + 1.0) * 0.5).clamp(0.0, 1.0));
    let b = srgb_to_linear(((f64::from(b_in) + 1.0) * 0.5).clamp(0.0, 1.0));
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
}

#[inline]
fn lab_to_rgb_pixel(l: f32, a: f32, b: f32) -> [f32; 3] {
    let fy = (f64::from(l) + 16.0) / 116.0;
    let fx = fy + f64::from(a) / 500.0;
    let fz = fy - f64::from(b) / 200.0;
    let x = lab_f_inv(fx) * D65[0];
    let y = lab_f_inv(fy) * D65[1];
    let z = lab_f_inv(fz) * D65[2];
    let r = linear_to_srgb(XYZ_TO_RGB[0][0] * x + XYZ_TO_RGB[0][1] * y + XYZ_TO_RGB[0][2] * z);
    let g = linear_to_srgb(XYZ_TO_RGB[1][0] * x + XYZ_TO_RGB[1][1] * y + XYZ_TO_RGB[1][2] * z);
    let b = linear_to_srgb(XYZ_TO_RGB[2][0] * x + XYZ_TO_RGB[2][1] * y + XYZ_TO_RGB[2][2] * z);
    [r, g, b].map(|v| (v.clamp(0.0, 1.0) * 2.0 - 1.0) as f32)
}

fn to_lab_into(rgb: &[f32], hw: usize, l_out: &mut [f32], a_out: &mut [f32], b_out: &mut [f32]) {
    let (r_in, g_in, b_in) = (&rgb[..hw], &rgb[hw..2 * hw], &rgb[2 * hw..3 * hw]);
    each_pixel([l_out, a_out, b_out], |i| {
        rgb_to_lab_pixel(r_in[i], g_in[i], b_in[i])
    });
}

fn to_lab(rgb: &[f32], hw: usize) -> [Vec<f32>; 3] {
    let mut l_ch = vec![0.0_f32; hw];
    let mut a_ch = vec![0.0_f32; hw];
    let mut b_ch = vec![0.0_f32; hw];
    to_lab_into(rgb, hw, &mut l_ch, &mut a_ch, &mut b_ch);
    [l_ch, a_ch, b_ch]
}

fn from_lab_into(l_in: &[f32], a_in: &[f32], b_in: &[f32], out: &mut [f32], hw: usize) {
    let (r_out, rest) = out.split_at_mut(hw);
    let (g_out, b_out) = rest.split_at_mut(hw);
    each_pixel([r_out, g_out, b_out], |i| {
        lab_to_rgb_pixel(l_in[i], a_in[i], b_in[i])
    });
}

fn from_lab(lab: &[Vec<f32>; 3], hw: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; 3 * hw];
    from_lab_into(&lab[0], &lab[1], &lab[2], &mut out, hw);
    out
}

fn scatter_quantile_match<I: Copy + Ord + Send + Sync, C, E>(
    values: &mut [f32],
    reference: Vec<f32>,
    blend_weight: f32,
    (from_usize, to_usize): (impl Fn(usize) -> I + Sync, impl Fn(I) -> usize),
    ctx: &mut C,
    heartbeat: &mut impl FnMut(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    let mut order: Vec<(f32, I)> = values
        .par_iter()
        .enumerate()
        .map(|(i, &v)| (v, from_usize(i)))
        .collect();
    heartbeat(ctx)?;
    // Tie-break by original index so flat/neutral groups preserve CUDA `torch.sort` stability.
    order.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    heartbeat(ctx)?;
    if blend_weight == 0.0 {
        for (rank, (&(_, idx), ref_val)) in order.iter().zip(reference).enumerate() {
            if rank > 0 && (rank & SCATTER_HEARTBEAT_MASK) == 0 {
                heartbeat(ctx)?;
            }
            values[to_usize(idx)] = ref_val;
        }
    } else {
        let ref_weight = (1.0 - f64::from(blend_weight)) as f32;
        for (rank, (&(orig_val, idx), ref_val)) in order.iter().zip(reference).enumerate() {
            if rank > 0 && (rank & SCATTER_HEARTBEAT_MASK) == 0 {
                heartbeat(ctx)?;
            }
            values[to_usize(idx)] = blend_weight * orig_val + ref_weight * ref_val;
        }
    }
    Ok(())
}

/// Exact quantile matching (`values.len() == reference.len()`), writing
/// `blend_weight * values + (1 - blend_weight) * matched` in place while sorting `reference` in place.
fn quantile_match_in_place<C, E>(
    values: &mut [f32],
    mut reference: Vec<f32>,
    blend_weight: f32,
    ctx: &mut C,
    heartbeat: &mut impl FnMut(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    let n = values.len();
    debug_assert_eq!(n, reference.len());
    if n == 0 {
        return Ok(());
    }
    heartbeat(ctx)?;
    reference.par_sort_unstable_by(f32::total_cmp);
    heartbeat(ctx)?;
    if u32::try_from(n - 1).is_ok() {
        scatter_quantile_match(
            values,
            reference,
            blend_weight,
            (|i| i as u32, |i| i as usize),
            ctx,
            heartbeat,
        )
    } else {
        scatter_quantile_match(values, reference, blend_weight, (|i| i, |i| i), ctx, heartbeat)
    }
}

fn quantile_match_channel<C, E>(
    dst: &mut [f32],
    src: Vec<f32>,
    blend_weight: f32,
    active_idx: Option<&[usize]>,
    ctx: &mut C,
    heartbeat: &mut impl FnMut(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    if let Some(indices) = active_idx {
        let mut dst_active: Vec<f32> = indices.iter().map(|&i| dst[i]).collect();
        let src_active: Vec<f32> = indices.iter().map(|&i| src[i]).collect();
        drop(src);
        quantile_match_in_place(&mut dst_active, src_active, blend_weight, ctx, heartbeat)?;
        for (&i, val) in indices.iter().zip(dst_active) {
            dst[i] = val;
        }
        Ok(())
    } else {
        quantile_match_in_place(dst, src, blend_weight, ctx, heartbeat)
    }
}

fn scatter_quantile_resample<I: Copy + Ord + Send + Sync, C, E>(
    mut mine: Vec<(f32, I)>,
    mut their: Vec<f32>,
    to_usize: impl Fn(I) -> usize,
    matched: &mut [f32],
    ctx: &mut C,
    heartbeat: &mut impl FnMut(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    heartbeat(ctx)?;
    mine.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    heartbeat(ctx)?;
    their.par_sort_unstable_by(f32::total_cmp);
    heartbeat(ctx)?;
    let denom = mine.len().saturating_sub(1).max(1) as u128;
    let last_ref = (their.len() - 1) as u128;
    for (rank, &(_, idx)) in mine.iter().enumerate() {
        if rank > 0 && (rank & SCATTER_HEARTBEAT_MASK) == 0 {
            heartbeat(ctx)?;
        }
        let r_idx = ((rank as u128 * last_ref) / denom) as usize;
        matched[to_usize(idx)] = their[r_idx];
    }
    Ok(())
}

fn lab_frame_masked(
    restored: &[f32],
    source: &[f32],
    h: usize,
    w: usize,
    alpha_mask: Option<&[u8]>,
    active_idx: Option<&[usize]>,
) -> Vec<f32> {
    let hw = h * w;
    let wav = wavelet_frame_masked(restored, source, h, w, alpha_mask);
    let [mut l_c, mut a_c, mut b_c] = to_lab(&wav, hw);
    drop(wav);
    let [l_s, a_s, b_s] = to_lab(source, hw);
    let mut noop = |_: &mut ()| Ok::<(), std::convert::Infallible>(());
    let Ok(()) = quantile_match_channel(&mut a_c, a_s, 0.0, active_idx, &mut (), &mut noop);
    let Ok(()) = quantile_match_channel(&mut b_c, b_s, 0.0, active_idx, &mut (), &mut noop);
    let Ok(()) = quantile_match_channel(&mut l_c, l_s, 0.8, active_idx, &mut (), &mut noop);
    from_lab(&[l_c, a_c, b_c], hw)
}

fn adain_frame_masked(
    restored: &[f32],
    source: &[f32],
    hw: usize,
    active_idx: Option<&[usize]>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; 3 * hw];
    let n = active_idx.map_or(hw, <[usize]>::len);
    let n_f = n.max(1) as f64;
    let denom = n.saturating_sub(1).max(1) as f64;
    for c in 0..3 {
        let r = &restored[c * hw..(c + 1) * hw];
        let s = &source[c * hw..(c + 1) * hw];
        let (r_mean, s_mean, r_var, s_var) = if let Some(indices) = active_idx {
            let rm = indices.iter().map(|&i| f64::from(r[i])).sum::<f64>() / n_f;
            let sm = indices.iter().map(|&i| f64::from(s[i])).sum::<f64>() / n_f;
            let rv = indices
                .iter()
                .map(|&i| (f64::from(r[i]) - rm).powi(2))
                .sum::<f64>()
                / denom;
            let sv = indices
                .iter()
                .map(|&i| (f64::from(s[i]) - sm).powi(2))
                .sum::<f64>()
                / denom;
            (rm, sm, rv, sv)
        } else {
            let rm = r.iter().map(|&v| f64::from(v)).sum::<f64>() / n_f;
            let sm = s.iter().map(|&v| f64::from(v)).sum::<f64>() / n_f;
            let rv = r.iter().map(|&v| (f64::from(v) - rm).powi(2)).sum::<f64>() / denom;
            let sv = s.iter().map(|&v| (f64::from(v) - sm).powi(2)).sum::<f64>() / denom;
            (rm, sm, rv, sv)
        };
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

#[inline]
fn rgb_neg1_pos1_saturation(r_in: f32, g_in: f32, b_in: f32) -> f32 {
    let r = ((r_in + 1.0) * 0.5).clamp(0.0, 1.0);
    let g = ((g_in + 1.0) * 0.5).clamp(0.0, 1.0);
    let b = ((b_in + 1.0) * 0.5).clamp(0.0, 1.0);
    let max_v = r.max(g).max(b);
    let min_v = r.min(g).min(b);
    if max_v > 1e-10 {
        (max_v - min_v) / max_v
    } else {
        0.0
    }
}

#[inline]
fn rgb_to_hsv_pixel(r_in: f32, g_in: f32, b_in: f32) -> [f32; 3] {
    let r = ((r_in + 1.0) * 0.5).clamp(0.0, 1.0);
    let g = ((g_in + 1.0) * 0.5).clamp(0.0, 1.0);
    let b = ((b_in + 1.0) * 0.5).clamp(0.0, 1.0);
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
    [hue, sat, max_v]
}

fn to_hsv_into(rgb: &[f32], hw: usize, h_out: &mut [f32], s_out: &mut [f32], v_out: &mut [f32]) {
    let (r_in, g_in, b_in) = (&rgb[..hw], &rgb[hw..2 * hw], &rgb[2 * hw..3 * hw]);
    each_pixel([h_out, s_out, v_out], |i| {
        rgb_to_hsv_pixel(r_in[i], g_in[i], b_in[i])
    });
}

fn to_hs_into(rgb: &[f32], hw: usize, h_out: &mut [f32], s_out: &mut [f32]) {
    let (r_in, g_in, b_in) = (&rgb[..hw], &rgb[hw..2 * hw], &rgb[2 * hw..3 * hw]);
    h_out
        .par_chunks_mut(SHARE)
        .zip(s_out.par_chunks_mut(SHARE))
        .enumerate()
        .for_each(|(share, (hc, sc))| {
            let base = share * SHARE;
            for k in 0..hc.len() {
                let i = base + k;
                let [h, s, _] = rgb_to_hsv_pixel(r_in[i], g_in[i], b_in[i]);
                hc[k] = h;
                sc[k] = s;
            }
        });
}

#[inline]
fn hsv_to_rgb_pixel(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = h * 6.0;
    let ch = |offset: f32| -> f32 {
        let k = (offset + h6).rem_euclid(6.0);
        let f = k.min(4.0 - k).clamp(0.0, 1.0);
        ((v - v * s * f).clamp(0.0, 1.0)) * 2.0 - 1.0
    };
    [ch(5.0), ch(3.0), ch(1.0)]
}

fn from_hsv_into(h_in: &[f32], s_in: &[f32], v_in: &[f32], out: &mut [f32], hw: usize) {
    let (r_out, rest) = out.split_at_mut(hw);
    let (g_out, b_out) = rest.split_at_mut(hw);
    each_pixel([r_out, g_out, b_out], |i| {
        hsv_to_rgb_pixel(h_in[i], s_in[i], v_in[i])
    });
}

#[allow(clippy::too_many_arguments)]
fn collect_and_resample_bin<I: Copy + Ord + Send + Sync, C, E>(
    (h_c, s_c): (&[f32], &[f32]),
    their: Vec<f32>,
    active_idx: Option<&[usize]>,
    in_bin: impl Fn(f32) -> bool + Sync,
    (from_usize, to_usize): (impl Fn(usize) -> I + Sync, impl Fn(I) -> usize),
    matched: &mut [f32],
    ctx: &mut C,
    heartbeat: &mut impl FnMut(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    let mine: Vec<(f32, I)> = if let Some(indices) = active_idx {
        indices
            .par_iter()
            .copied()
            .filter_map(|i| in_bin(h_c[i]).then_some((s_c[i], from_usize(i))))
            .collect()
    } else {
        (0..s_c.len())
            .into_par_iter()
            .filter_map(|i| in_bin(h_c[i]).then_some((s_c[i], from_usize(i))))
            .collect()
    };
    if mine.len() > 100 {
        scatter_quantile_resample(mine, their, to_usize, matched, ctx, heartbeat)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn match_hsv_saturation_bins<C, E>(
    h_c: &[f32],
    s_c: &[f32],
    h_s: &[f32],
    s_s: &[f32],
    active_idx: Option<&[usize]>,
    ctx: &mut C,
    heartbeat: &mut impl FnMut(&mut C) -> Result<(), E>,
) -> Result<Vec<f32>, E> {
    let n = s_c.len();
    let mut matched = s_c.to_vec();
    let use_u32 = u32::try_from(n.saturating_sub(1)).is_ok();
    for bin in 0..12usize {
        heartbeat(ctx)?;
        let low = bin as f32 / 12.0;
        let high = (bin + 1) as f32 / 12.0;
        let in_bin = |h: f32| (h >= low && h < high) || (bin == 0 && h >= 11.0 / 12.0);
        let their: Vec<f32> = if let Some(indices) = active_idx {
            indices
                .par_iter()
                .copied()
                .filter_map(|i| in_bin(h_s[i]).then_some(s_s[i]))
                .collect()
        } else {
            (0..n)
                .into_par_iter()
                .filter_map(|i| in_bin(h_s[i]).then_some(s_s[i]))
                .collect()
        };
        if their.len() > 100 {
            if use_u32 {
                collect_and_resample_bin(
                    (h_c, s_c),
                    their,
                    active_idx,
                    in_bin,
                    (|i| i as u32, |i| i as usize),
                    &mut matched,
                    ctx,
                    heartbeat,
                )?;
            } else {
                collect_and_resample_bin(
                    (h_c, s_c),
                    their,
                    active_idx,
                    in_bin,
                    (|i| i, |i| i),
                    &mut matched,
                    ctx,
                    heartbeat,
                )?;
            }
        }
    }
    Ok(matched)
}

fn hsv_frame_masked(
    restored: &[f32],
    source: &[f32],
    hw: usize,
    active_idx: Option<&[usize]>,
) -> Vec<f32> {
    let mut h_c = vec![0.0_f32; hw];
    let mut s_c = vec![0.0_f32; hw];
    let mut v_c = vec![0.0_f32; hw];
    to_hsv_into(restored, hw, &mut h_c, &mut s_c, &mut v_c);
    let mut h_s = vec![0.0_f32; hw];
    let mut s_s = vec![0.0_f32; hw];
    to_hs_into(source, hw, &mut h_s, &mut s_s);
    let mut noop = |_: &mut ()| Ok::<(), std::convert::Infallible>(());
    let Ok(matched) =
        match_hsv_saturation_bins(&h_c, &s_c, &h_s, &s_s, active_idx, &mut (), &mut noop);
    let mut out = vec![0.0_f32; 3 * hw];
    from_hsv_into(&h_c, &matched, &v_c, &mut out, hw);
    out
}

fn blend_wavelet_adaptive_into(
    base: &[f32],
    hsv_rgb: &[f32],
    res_sat: &[f32],
    ref_sat: &[f32],
    hw: usize,
    out: &mut [f32],
) {
    let (r_out, rest) = out.split_at_mut(hw);
    let (g_out, b_out) = rest.split_at_mut(hw);
    each_pixel([r_out, g_out, b_out], |i| {
        let base_r = base[i];
        let base_g = base[hw + i];
        let base_b = base[2 * hw + i];
        let base_sat = rgb_neg1_pos1_saturation(base_r, base_g, base_b);
        let w_raw = 1.0 / (1.0 + (-5.0 * (res_sat[i] - ref_sat[i] - 0.15)).exp());
        let w_blend = if base_sat - ref_sat[i] > 0.075 {
            w_raw
        } else {
            0.0
        };
        let inv = 1.0 - w_blend;
        [
            base_r * inv + hsv_rgb[i] * w_blend,
            base_g * inv + hsv_rgb[hw + i] * w_blend,
            base_b * inv + hsv_rgb[2 * hw + i] * w_blend,
        ]
    });
}

fn wavelet_adaptive_frame_masked(
    restored: &[f32],
    source: &[f32],
    h: usize,
    w: usize,
    alpha_mask: Option<&[u8]>,
    active_idx: Option<&[usize]>,
) -> Vec<f32> {
    let hw = h * w;
    let base = wavelet_frame_masked(restored, source, h, w, alpha_mask);
    let mut h_c = vec![0.0_f32; hw];
    let mut s_c = vec![0.0_f32; hw];
    let mut v_c = vec![0.0_f32; hw];
    to_hsv_into(restored, hw, &mut h_c, &mut s_c, &mut v_c);
    let mut h_s = vec![0.0_f32; hw];
    let mut s_s = vec![0.0_f32; hw];
    to_hs_into(source, hw, &mut h_s, &mut s_s);
    let mut noop = |_: &mut ()| Ok::<(), std::convert::Infallible>(());
    let Ok(matched_s) =
        match_hsv_saturation_bins(&h_c, &s_c, &h_s, &s_s, active_idx, &mut (), &mut noop);
    drop(h_s);
    let mut hsv_rgb = vec![0.0_f32; 3 * hw];
    from_hsv_into(&h_c, &matched_s, &v_c, &mut hsv_rgb, hw);
    drop((h_c, matched_s, v_c));
    let mut out = vec![0.0_f32; 3 * hw];
    blend_wavelet_adaptive_into(&base, &hsv_rgb, &s_c, &s_s, hw, &mut out);
    out
}

fn effective_frame_mask(mask: &[u8], hw: usize) -> Option<&[u8]> {
    if mask.len() != hw {
        return None;
    }
    let least = least_alpha(mask);
    let active = mask.iter().filter(|&&a| a >= least).count();
    (active > 0 && active < hw).then_some(mask)
}

fn batch_active_indices(
    alpha_masks: Option<&[&[u8]]>,
    frame_count: usize,
    hw: usize,
) -> Option<Vec<usize>> {
    let masks = alpha_masks?;
    debug_assert_eq!(masks.len(), frame_count);
    let total = frame_count * hw;
    let mut idxs = Vec::new();
    for (t, &mask) in masks.iter().enumerate() {
        let base = t * hw;
        if mask.len() == hw {
            let least = least_alpha(mask);
            for (i, &a) in mask.iter().enumerate() {
                if a >= least {
                    idxs.push(base + i);
                }
            }
        } else {
            idxs.extend(base..base + hw);
        }
    }
    (!idxs.is_empty() && idxs.len() < total).then_some(idxs)
}

/// Apply `method` color matching to planar `[3, H, W]` `f32` frames (nominally in `[-1.0, 1.0]`).
pub fn correct_frame_chw_f32(
    restored: &[f32],
    source: &[f32],
    height: usize,
    width: usize,
    method: ColorCorrection,
) -> Vec<f32> {
    correct_frame_chw_f32_masked(restored, source, height, width, method, None)
}

/// Apply `method` color matching to planar `[3, H, W]` `f32` frames (nominally in `[-1.0, 1.0]`),
/// computing global distribution statistics (Lab quantiles, AdaIN mean/variance, HSV hue-bin
/// saturation) strictly over the subject's pixels (`least_alpha`) when an RGBA alpha plane is
/// provided.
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
    let active_storage: Option<Vec<usize>> = alpha_mask.and_then(|mask| {
        if mask.len() != hw {
            return None;
        }
        let least = least_alpha(mask);
        let idxs: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| (a >= least).then_some(i))
            .collect();
        if idxs.is_empty() || idxs.len() == hw {
            None
        } else {
            Some(idxs)
        }
    });
    let active = active_storage.as_deref();
    let eff_mask = active.is_some().then_some(alpha_mask).flatten();
    match method {
        ColorCorrection::None => restored.to_vec(),
        ColorCorrection::Wavelet => wavelet_frame_masked(restored, source, height, width, eff_mask),
        ColorCorrection::Lab => lab_frame_masked(restored, source, height, width, eff_mask, active),
        ColorCorrection::Adain => adain_frame_masked(restored, source, hw, active),
        ColorCorrection::Hsv => hsv_frame_masked(restored, source, hw, active),
        ColorCorrection::WaveletAdaptive => {
            wavelet_adaptive_frame_masked(restored, source, height, width, eff_mask, active)
        }
    }
}

#[inline]
fn value_to_bin(v: f32, min_val: f32, inv_span: f32) -> usize {
    let norm = ((v - min_val) * inv_span).clamp(0.0, 1.0);
    ((norm * (CDF_LAST as f32)).round() as usize).min(CDF_LAST)
}

#[inline]
fn hsv_hue_bin_middle(h: f32) -> usize {
    let mut b = ((h * 12.0) as usize).clamp(1, 10);
    if h < b as f32 / 12.0 {
        b -= 1;
    } else if h >= (b + 1) as f32 / 12.0 && b < 10 {
        b += 1;
    }
    b
}

fn accumulate_channel_hist(
    vals: &[f32],
    mask: Option<(&[u8], u8)>,
    min_val: f32,
    inv_span: f32,
    hist: &mut [u64],
) -> u64 {
    let mut added = 0u64;
    if let Some((m, least)) = mask {
        for (&v, &a) in vals.iter().zip(m) {
            if a >= least {
                hist[value_to_bin(v, min_val, inv_span)] += 1;
                added += 1;
            }
        }
    } else {
        for &v in vals {
            hist[value_to_bin(v, min_val, inv_span)] += 1;
        }
        added = vals.len() as u64;
    }
    added
}

fn accumulate_hsv_hists(
    h_vals: &[f32],
    s_vals: &[f32],
    mask: Option<(&[u8], u8)>,
    hists: &mut [Vec<u64>; 12],
    counts: &mut [u64; 12],
) {
    for (i, (&h, &s)) in h_vals.iter().zip(s_vals).enumerate() {
        if let Some((m, least)) = mask
            && m[i] < least
        {
            continue;
        }
        let s_bin = value_to_bin(s, 0.0, 1.0);
        if (0.0..1.0 / 12.0).contains(&h) {
            hists[0][s_bin] += 1;
            counts[0] += 1;
        } else if h >= 11.0 / 12.0 {
            hists[0][s_bin] += 1;
            counts[0] += 1;
            if h < 1.0 {
                hists[11][s_bin] += 1;
                counts[11] += 1;
            }
        } else if h >= 1.0 / 12.0 {
            let b = hsv_hue_bin_middle(h);
            hists[b][s_bin] += 1;
            counts[b] += 1;
        }
    }
}

#[inline]
fn hsv_lookup_matched_sat(h: f32, s: f32, luts: &[Option<Vec<f32>>; 12]) -> f32 {
    let s_bin = value_to_bin(s, 0.0, 1.0);
    if (0.0..1.0 / 12.0).contains(&h) {
        luts[0].as_deref().map_or(s, |lut| lut[s_bin])
    } else if h >= 11.0 / 12.0 {
        if h < 1.0
            && let Some(lut11) = luts[11].as_deref()
        {
            lut11[s_bin]
        } else {
            luts[0].as_deref().map_or(s, |lut0| lut0[s_bin])
        }
    } else if h >= 1.0 / 12.0 {
        let b = hsv_hue_bin_middle(h);
        luts[b].as_deref().map_or(s, |lut| lut[s_bin])
    } else {
        s
    }
}

/// Build a monotonic quantile-transfer LUT from two 65,535-bin histograms (`O(CDF_BINS)`),
/// mapping each content bin's midpoint rank smoothly into the reference distribution so tied
/// neutral bins never produce salt-and-pepper noise.
fn build_cdf_lut(
    content_hist: &[u64],
    n_c: u64,
    ref_hist: &[u64],
    n_r: u64,
    min_val: f32,
    max_val: f32,
) -> Vec<f32> {
    let span = f64::from(max_val) - f64::from(min_val);
    let step = span / (CDF_LAST as f64);
    let mut lut = vec![0.0_f32; CDF_BINS];
    if n_c == 0 || n_r == 0 {
        for (b, slot) in lut.iter_mut().enumerate() {
            *slot = (f64::from(min_val) + (b as f64) * step) as f32;
        }
        return lut;
    }
    let scale = if n_c > 1 && n_r > 1 {
        ((n_r - 1) as f64) / ((n_c - 1) as f64)
    } else {
        0.0
    };
    let mut cum_c: u64 = 0;
    let mut j: usize = 0;
    let mut cum_r: u64 = 0;
    for (i, slot) in lut.iter_mut().enumerate() {
        let c_i = content_hist[i];
        let mid_rank_c = if c_i > 0 {
            (cum_c as f64) + 0.5 * ((c_i - 1) as f64)
        } else {
            (cum_c.min(n_c - 1)) as f64
        };
        let r_target = mid_rank_c * scale;
        while j < CDF_LAST && ((cum_r + ref_hist[j]) as f64) <= r_target {
            cum_r += ref_hist[j];
            j += 1;
        }
        let ref_count = ref_hist[j];
        let val = if ref_count > 0 {
            let frac = ((r_target - (cum_r as f64) + 0.5) / (ref_count as f64)).clamp(0.0, 1.0);
            let center = f64::from(min_val) + (j as f64) * step;
            (center + (frac - 0.5) * step).clamp(f64::from(min_val), f64::from(max_val))
        } else {
            f64::from(min_val) + (j as f64) * step
        };
        *slot = val as f32;
        cum_c += c_i;
    }
    lut
}

fn batch_has_partial_mask(alpha_masks: Option<&[&[u8]]>, frame_count: usize, hw: usize) -> bool {
    let Some(masks) = alpha_masks else {
        return false;
    };
    debug_assert_eq!(masks.len(), frame_count);
    let mut active = 0usize;
    let total = frame_count.saturating_mul(hw);
    for &mask in masks {
        if mask.len() == hw {
            let least = least_alpha(mask);
            active += mask.iter().filter(|&&a| a >= least).count();
        } else {
            active += hw;
        }
    }
    active > 0 && active < total
}

#[allow(clippy::too_many_arguments)]
fn streaming_cdf_lab_batch<C, E>(
    frame_count: usize,
    height: usize,
    width: usize,
    alpha_masks: Option<&[&[u8]]>,
    ctx: &mut C,
    load_frame: &mut impl FnMut(&mut C, usize, &mut [f32], &mut [f32]) -> Result<(), E>,
    emit_frame: &mut impl FnMut(&mut C, usize, &[f32]) -> Result<(), E>,
    heartbeat: &mut impl FnMut(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    let hw = height * width;
    let inv_l = 1.0 / (LAB_L_MAX - LAB_L_MIN);
    let inv_ab = 1.0 / (LAB_AB_MAX - LAB_AB_MIN);
    let use_mask = batch_has_partial_mask(alpha_masks, frame_count, hw);

    let mut l_c_hist = vec![0u64; CDF_BINS];
    let mut a_c_hist = vec![0u64; CDF_BINS];
    let mut b_c_hist = vec![0u64; CDF_BINS];
    let mut l_s_hist = vec![0u64; CDF_BINS];
    let mut a_s_hist = vec![0u64; CDF_BINS];
    let mut b_s_hist = vec![0u64; CDF_BINS];
    let mut n_total = 0u64;

    let mut res_chw = vec![0.0_f32; 3 * hw];
    let mut src_chw = vec![0.0_f32; 3 * hw];
    let mut l_buf = vec![0.0_f32; hw];
    let mut a_buf = vec![0.0_f32; hw];
    let mut b_buf = vec![0.0_f32; hw];

    // Pass 1: stream frames one at a time and accumulate 65,535-bin Lab histograms (O(1) RAM).
    for t in 0..frame_count {
        load_frame(ctx, t, &mut res_chw, &mut src_chw)?;
        heartbeat(ctx)?;
        let eff_mask = alpha_masks.and_then(|m| effective_frame_mask(m[t], hw));
        let mask_pred = if use_mask {
            alpha_masks
                .and_then(|m| (m[t].len() == hw).then(|| (m[t], least_alpha(m[t]))))
        } else {
            None
        };
        let wav = wavelet_frame_masked(&res_chw, &src_chw, height, width, eff_mask);
        to_lab_into(&wav, hw, &mut l_buf, &mut a_buf, &mut b_buf);
        drop(wav);
        let (nl, _) = rayon::join(
            || accumulate_channel_hist(&l_buf, mask_pred, LAB_L_MIN, inv_l, &mut l_c_hist),
            || {
                rayon::join(
                    || accumulate_channel_hist(&a_buf, mask_pred, LAB_AB_MIN, inv_ab, &mut a_c_hist),
                    || accumulate_channel_hist(&b_buf, mask_pred, LAB_AB_MIN, inv_ab, &mut b_c_hist),
                )
            },
        );
        n_total += nl;

        to_lab_into(&src_chw, hw, &mut l_buf, &mut a_buf, &mut b_buf);
        rayon::join(
            || accumulate_channel_hist(&l_buf, mask_pred, LAB_L_MIN, inv_l, &mut l_s_hist),
            || {
                rayon::join(
                    || accumulate_channel_hist(&a_buf, mask_pred, LAB_AB_MIN, inv_ab, &mut a_s_hist),
                    || accumulate_channel_hist(&b_buf, mask_pred, LAB_AB_MIN, inv_ab, &mut b_s_hist),
                )
            },
        );
        heartbeat(ctx)?;
    }
    drop((l_buf, a_buf, b_buf));

    let lut_a = build_cdf_lut(&a_c_hist, n_total, &a_s_hist, n_total, LAB_AB_MIN, LAB_AB_MAX);
    drop((a_c_hist, a_s_hist));
    heartbeat(ctx)?;
    let lut_b = build_cdf_lut(&b_c_hist, n_total, &b_s_hist, n_total, LAB_AB_MIN, LAB_AB_MAX);
    drop((b_c_hist, b_s_hist));
    heartbeat(ctx)?;
    let lut_l = build_cdf_lut(&l_c_hist, n_total, &l_s_hist, n_total, LAB_L_MIN, LAB_L_MAX);
    drop((l_c_hist, l_s_hist));
    heartbeat(ctx)?;

    // Pass 2: stream frames one at a time, applying fused wavelet -> Lab -> LUT -> RGB.
    let mut out_chw = vec![0.0_f32; 3 * hw];
    for t in 0..frame_count {
        load_frame(ctx, t, &mut res_chw, &mut src_chw)?;
        heartbeat(ctx)?;
        let eff_mask = alpha_masks.and_then(|m| effective_frame_mask(m[t], hw));
        let mask_pred = if use_mask {
            alpha_masks
                .and_then(|m| (m[t].len() == hw).then(|| (m[t], least_alpha(m[t]))))
        } else {
            None
        };
        let wav = wavelet_frame_masked(&res_chw, &src_chw, height, width, eff_mask);
        let (r_in, g_in, b_in) = (&wav[..hw], &wav[hw..2 * hw], &wav[2 * hw..3 * hw]);
        let (r_out, rest) = out_chw.split_at_mut(hw);
        let (g_out, b_out) = rest.split_at_mut(hw);
        each_pixel([r_out, g_out, b_out], |i| {
            let [l, a, b] = rgb_to_lab_pixel(r_in[i], g_in[i], b_in[i]);
            if let Some((m, least)) = mask_pred
                && m[i] < least
            {
                return lab_to_rgb_pixel(l, a, b);
            }
            let l_m = lut_l[value_to_bin(l, LAB_L_MIN, inv_l)];
            let a_m = lut_a[value_to_bin(a, LAB_AB_MIN, inv_ab)];
            let b_m = lut_b[value_to_bin(b, LAB_AB_MIN, inv_ab)];
            lab_to_rgb_pixel(0.8 * l + 0.2 * l_m, a_m, b_m)
        });
        drop(wav);
        emit_frame(ctx, t, &out_chw)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn streaming_cdf_hsv_batch<C, E>(
    frame_count: usize,
    height: usize,
    width: usize,
    adaptive: bool,
    alpha_masks: Option<&[&[u8]]>,
    ctx: &mut C,
    load_frame: &mut impl FnMut(&mut C, usize, &mut [f32], &mut [f32]) -> Result<(), E>,
    emit_frame: &mut impl FnMut(&mut C, usize, &[f32]) -> Result<(), E>,
    heartbeat: &mut impl FnMut(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    let hw = height * width;
    let use_mask = batch_has_partial_mask(alpha_masks, frame_count, hw);

    let mut c_hists: [Vec<u64>; 12] = std::array::from_fn(|_| vec![0u64; CDF_BINS]);
    let mut r_hists: [Vec<u64>; 12] = std::array::from_fn(|_| vec![0u64; CDF_BINS]);
    let mut c_counts = [0u64; 12];
    let mut r_counts = [0u64; 12];

    let mut res_chw = vec![0.0_f32; 3 * hw];
    let mut src_chw = vec![0.0_f32; 3 * hw];
    let mut h_buf = vec![0.0_f32; hw];
    let mut s_buf = vec![0.0_f32; hw];

    // Pass 1: accumulate 12 hue-bin saturation histograms across the batch in O(1) RAM.
    for t in 0..frame_count {
        load_frame(ctx, t, &mut res_chw, &mut src_chw)?;
        heartbeat(ctx)?;
        let mask_pred = if use_mask {
            alpha_masks
                .and_then(|m| (m[t].len() == hw).then(|| (m[t], least_alpha(m[t]))))
        } else {
            None
        };
        to_hs_into(&res_chw, hw, &mut h_buf, &mut s_buf);
        accumulate_hsv_hists(&h_buf, &s_buf, mask_pred, &mut c_hists, &mut c_counts);
        to_hs_into(&src_chw, hw, &mut h_buf, &mut s_buf);
        accumulate_hsv_hists(&h_buf, &s_buf, mask_pred, &mut r_hists, &mut r_counts);
        heartbeat(ctx)?;
    }
    drop((h_buf, s_buf));

    let mut luts: [Option<Vec<f32>>; 12] = std::array::from_fn(|_| None);
    for bin in 0..12 {
        heartbeat(ctx)?;
        if c_counts[bin] > 100 && r_counts[bin] > 100 {
            luts[bin] = Some(build_cdf_lut(
                &c_hists[bin],
                c_counts[bin],
                &r_hists[bin],
                r_counts[bin],
                0.0,
                1.0,
            ));
        }
    }
    drop((c_hists, r_hists));

    // Pass 2: stream frames one at a time, applying fused HSV LUT (and wavelet blend if adaptive).
    let mut out_chw = vec![0.0_f32; 3 * hw];
    for t in 0..frame_count {
        load_frame(ctx, t, &mut res_chw, &mut src_chw)?;
        heartbeat(ctx)?;
        let mask_pred = if use_mask {
            alpha_masks
                .and_then(|m| (m[t].len() == hw).then(|| (m[t], least_alpha(m[t]))))
        } else {
            None
        };
        if !adaptive {
            let (r_in, g_in, b_in) = (&res_chw[..hw], &res_chw[hw..2 * hw], &res_chw[2 * hw..3 * hw]);
            let (r_out, rest) = out_chw.split_at_mut(hw);
            let (g_out, b_out) = rest.split_at_mut(hw);
            each_pixel([r_out, g_out, b_out], |i| {
                let [h, s, v] = rgb_to_hsv_pixel(r_in[i], g_in[i], b_in[i]);
                let matched_s = if let Some((m, least)) = mask_pred
                    && m[i] < least
                {
                    s
                } else {
                    hsv_lookup_matched_sat(h, s, &luts)
                };
                hsv_to_rgb_pixel(h, matched_s, v)
            });
        } else {
            let eff_mask = alpha_masks.and_then(|m| effective_frame_mask(m[t], hw));
            let base = wavelet_frame_masked(&res_chw, &src_chw, height, width, eff_mask);
            let (r_in, g_in, b_in) = (&res_chw[..hw], &res_chw[hw..2 * hw], &res_chw[2 * hw..3 * hw]);
            let (sr_in, sg_in, sb_in) =
                (&src_chw[..hw], &src_chw[hw..2 * hw], &src_chw[2 * hw..3 * hw]);
            let (r_out, rest) = out_chw.split_at_mut(hw);
            let (g_out, b_out) = rest.split_at_mut(hw);
            each_pixel([r_out, g_out, b_out], |i| {
                let [h, res_sat, v] = rgb_to_hsv_pixel(r_in[i], g_in[i], b_in[i]);
                let ref_sat = rgb_neg1_pos1_saturation(sr_in[i], sg_in[i], sb_in[i]);
                let matched_s = if let Some((m, least)) = mask_pred
                    && m[i] < least
                {
                    res_sat
                } else {
                    hsv_lookup_matched_sat(h, res_sat, &luts)
                };
                let [hr, hg, hb] = hsv_to_rgb_pixel(h, matched_s, v);
                let base_r = base[i];
                let base_g = base[hw + i];
                let base_b = base[2 * hw + i];
                let base_sat = rgb_neg1_pos1_saturation(base_r, base_g, base_b);
                let w_raw = 1.0 / (1.0 + (-5.0 * (res_sat - ref_sat - 0.15)).exp());
                let w_blend = if base_sat - ref_sat > 0.075 {
                    w_raw
                } else {
                    0.0
                };
                let inv = 1.0 - w_blend;
                [
                    base_r * inv + hr * w_blend,
                    base_g * inv + hg * w_blend,
                    base_b * inv + hb * w_blend,
                ]
            });
        }
        emit_frame(ctx, t, &out_chw)?;
    }
    Ok(())
}

/// Apply `method` color matching to a batch of `frame_count` planar `[3, height, width]` `f32`
/// frames streamed through `load_frame` and `emit_frame`, invoking `check_step` (alongside
/// liveness signs) between frames, channels/bins, sorts, and every `2^20` scattered pixels for
/// cooperative cancellation.
///
/// Matches upstream `numz/ComfyUI-SeedVR2_VideoUpscaler` (`color_fix.py`):
/// - `Lab`, `Hsv`, and `WaveletAdaptive` pool all frames of the batch together for quantile /
///   hue-conditional saturation histogram matching. Small batches (`<= 16M` pixels) use exact
///   index-stable sorting; larger batches (long / 4K videos) automatically use a bounded-RAM
///   2-pass streaming 65,535-bin CDF estimator (`O(1)` memory in frame count).
/// - `Wavelet`, `Adain`, and `None` operate per frame.
/// - `load_frame` must be idempotent for a given frame index `t` (`WaveletAdaptive` and the
///   2-pass streaming CDF path read each frame once for batch statistics and once when emitting
///   matched outputs).
#[allow(clippy::too_many_arguments)]
pub fn correct_batch_chw_f32_streaming<C, E>(
    frame_count: usize,
    height: usize,
    width: usize,
    method: ColorCorrection,
    alpha_masks: Option<&[&[u8]]>,
    ctx: &mut C,
    load_frame: impl FnMut(&mut C, usize, &mut [f32], &mut [f32]) -> Result<(), E>,
    emit_frame: impl FnMut(&mut C, usize, &[f32]) -> Result<(), E>,
    check_step: impl FnMut(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    correct_batch_chw_f32_streaming_with_limit(
        frame_count,
        height,
        width,
        method,
        alpha_masks,
        EXACT_BATCH_PIXEL_LIMIT,
        ctx,
        load_frame,
        emit_frame,
        check_step,
    )
}

#[allow(clippy::too_many_arguments)]
fn correct_batch_chw_f32_streaming_with_limit<C, E>(
    frame_count: usize,
    height: usize,
    width: usize,
    method: ColorCorrection,
    alpha_masks: Option<&[&[u8]]>,
    exact_pixel_limit: usize,
    ctx: &mut C,
    mut load_frame: impl FnMut(&mut C, usize, &mut [f32], &mut [f32]) -> Result<(), E>,
    mut emit_frame: impl FnMut(&mut C, usize, &[f32]) -> Result<(), E>,
    mut check_step: impl FnMut(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    if frame_count == 0 {
        return Ok(());
    }
    if height == 0 || width == 0 {
        for t in 0..frame_count {
            emit_frame(ctx, t, &[])?;
        }
        return Ok(());
    }
    if let Some(masks) = alpha_masks {
        debug_assert_eq!(masks.len(), frame_count);
    }

    let sign = Sign::of_this_run();
    let mut heartbeat = |ctx: &mut C| -> Result<(), E> {
        if let Some(s) = &sign {
            s.give();
        }
        check_step(ctx)
    };

    let hw = height * width;
    // Per-frame methods (`None`, `Wavelet`, `Adain`) and single-frame batches stream 1 frame at a time.
    if frame_count == 1
        || matches!(
            method,
            ColorCorrection::None | ColorCorrection::Wavelet | ColorCorrection::Adain
        )
    {
        let mut res_chw = vec![0.0_f32; 3 * hw];
        let mut src_chw = vec![0.0_f32; 3 * hw];
        for t in 0..frame_count {
            load_frame(ctx, t, &mut res_chw, &mut src_chw)?;
            heartbeat(ctx)?;
            if method == ColorCorrection::None {
                emit_frame(ctx, t, &res_chw)?;
            } else {
                let mask_t = alpha_masks.map(|m| m[t]);
                let corrected =
                    correct_frame_chw_f32_masked(&res_chw, &src_chw, height, width, method, mask_t);
                emit_frame(ctx, t, &corrected)?;
            }
        }
        return Ok(());
    }

    let total_exact = frame_count
        .checked_mul(hw)
        .filter(|&n| n <= exact_pixel_limit);
    let Some(total) = total_exact else {
        return match method {
            ColorCorrection::Lab => streaming_cdf_lab_batch(
                frame_count,
                height,
                width,
                alpha_masks,
                ctx,
                &mut load_frame,
                &mut emit_frame,
                &mut heartbeat,
            ),
            ColorCorrection::Hsv => streaming_cdf_hsv_batch(
                frame_count,
                height,
                width,
                false,
                alpha_masks,
                ctx,
                &mut load_frame,
                &mut emit_frame,
                &mut heartbeat,
            ),
            ColorCorrection::WaveletAdaptive => streaming_cdf_hsv_batch(
                frame_count,
                height,
                width,
                true,
                alpha_masks,
                ctx,
                &mut load_frame,
                &mut emit_frame,
                &mut heartbeat,
            ),
            ColorCorrection::None | ColorCorrection::Wavelet | ColorCorrection::Adain => {
                unreachable!()
            }
        };
    };

    let mut res_chw = vec![0.0_f32; 3 * hw];
    let mut src_chw = vec![0.0_f32; 3 * hw];
    let active_storage = batch_active_indices(alpha_masks, frame_count, hw);
    let active = active_storage.as_deref();

    match method {
        ColorCorrection::Lab => {
            let mut l_c = vec![0.0_f32; total];
            let mut a_c = vec![0.0_f32; total];
            let mut b_c = vec![0.0_f32; total];
            let mut l_s = vec![0.0_f32; total];
            let mut a_s = vec![0.0_f32; total];
            let mut b_s = vec![0.0_f32; total];

            for t in 0..frame_count {
                load_frame(ctx, t, &mut res_chw, &mut src_chw)?;
                let eff_mask = alpha_masks.and_then(|m| effective_frame_mask(m[t], hw));
                let wav = wavelet_frame_masked(&res_chw, &src_chw, height, width, eff_mask);
                let range = t * hw..(t + 1) * hw;
                to_lab_into(
                    &wav,
                    hw,
                    &mut l_c[range.clone()],
                    &mut a_c[range.clone()],
                    &mut b_c[range.clone()],
                );
                drop(wav);
                to_lab_into(
                    &src_chw,
                    hw,
                    &mut l_s[range.clone()],
                    &mut a_s[range.clone()],
                    &mut b_s[range],
                );
                heartbeat(ctx)?;
            }
            drop((res_chw, src_chw));

            quantile_match_channel(&mut a_c, a_s, 0.0, active, ctx, &mut heartbeat)?;
            quantile_match_channel(&mut b_c, b_s, 0.0, active, ctx, &mut heartbeat)?;
            quantile_match_channel(&mut l_c, l_s, 0.8, active, ctx, &mut heartbeat)?;

            let mut out_chw = vec![0.0_f32; 3 * hw];
            for t in 0..frame_count {
                heartbeat(ctx)?;
                let range = t * hw..(t + 1) * hw;
                from_lab_into(
                    &l_c[range.clone()],
                    &a_c[range.clone()],
                    &b_c[range],
                    &mut out_chw,
                    hw,
                );
                emit_frame(ctx, t, &out_chw)?;
            }
        }
        ColorCorrection::Hsv | ColorCorrection::WaveletAdaptive => {
            let mut h_c = vec![0.0_f32; total];
            let mut s_c = vec![0.0_f32; total];
            let mut v_c = vec![0.0_f32; total];
            let mut h_s = vec![0.0_f32; total];
            let mut s_s = vec![0.0_f32; total];

            for t in 0..frame_count {
                load_frame(ctx, t, &mut res_chw, &mut src_chw)?;
                let range = t * hw..(t + 1) * hw;
                to_hsv_into(
                    &res_chw,
                    hw,
                    &mut h_c[range.clone()],
                    &mut s_c[range.clone()],
                    &mut v_c[range.clone()],
                );
                to_hs_into(&src_chw, hw, &mut h_s[range.clone()], &mut s_s[range]);
                heartbeat(ctx)?;
            }

            let matched_s = match_hsv_saturation_bins(
                &h_c,
                &s_c,
                &h_s,
                &s_s,
                active,
                ctx,
                &mut heartbeat,
            )?;
            drop(h_s);

            let mut out_chw = vec![0.0_f32; 3 * hw];
            if method == ColorCorrection::Hsv {
                drop((res_chw, src_chw, s_c, s_s));
                for t in 0..frame_count {
                    heartbeat(ctx)?;
                    let range = t * hw..(t + 1) * hw;
                    from_hsv_into(
                        &h_c[range.clone()],
                        &matched_s[range.clone()],
                        &v_c[range],
                        &mut out_chw,
                        hw,
                    );
                    emit_frame(ctx, t, &out_chw)?;
                }
            } else {
                let mut hsv_rgb = vec![0.0_f32; 3 * hw];
                for t in 0..frame_count {
                    load_frame(ctx, t, &mut res_chw, &mut src_chw)?;
                    heartbeat(ctx)?;
                    let eff_mask = alpha_masks.and_then(|m| effective_frame_mask(m[t], hw));
                    let base = wavelet_frame_masked(&res_chw, &src_chw, height, width, eff_mask);
                    let range = t * hw..(t + 1) * hw;
                    from_hsv_into(
                        &h_c[range.clone()],
                        &matched_s[range.clone()],
                        &v_c[range.clone()],
                        &mut hsv_rgb,
                        hw,
                    );
                    blend_wavelet_adaptive_into(
                        &base,
                        &hsv_rgb,
                        &s_c[range.clone()],
                        &s_s[range],
                        hw,
                        &mut out_chw,
                    );
                    emit_frame(ctx, t, &out_chw)?;
                }
            }
        }
        ColorCorrection::None | ColorCorrection::Wavelet | ColorCorrection::Adain => unreachable!(),
    }

    Ok(())
}

/// Apply `method` color matching to a batch of planar `[3, height, width]` `f32` frames.
pub fn correct_batch_chw_f32(
    restored: &[&[f32]],
    source: &[&[f32]],
    height: usize,
    width: usize,
    method: ColorCorrection,
) -> Vec<Vec<f32>> {
    debug_assert_eq!(restored.len(), source.len());
    let mut out = Vec::with_capacity(restored.len());
    let Ok(()) = correct_batch_chw_f32_streaming(
        restored.len(),
        height,
        width,
        method,
        None,
        &mut out,
        |_, t, res, src| {
            res.copy_from_slice(restored[t]);
            src.copy_from_slice(source[t]);
            Ok::<(), std::convert::Infallible>(())
        },
        |out, _, corrected| {
            out.push(corrected.to_vec());
            Ok(())
        },
        |_| Ok(()),
    );
    out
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

    #[test]
    fn batch_single_frame_matches_single_frame_reference() {
        let (h, w) = (16usize, 16usize);
        let hw = h * w;
        let mut restored = vec![0.0_f32; 3 * hw];
        let mut source = vec![0.0_f32; 3 * hw];
        for i in 0..hw {
            let t = i as f32 / (hw - 1) as f32;
            // Pure red-orange hue variations so HSV's hue bin exceeds 100 pixels.
            restored[i] = 0.2 + 0.7 * t;
            restored[hw + i] = -0.8 + 0.5 * t;
            restored[2 * hw + i] = -0.9 + 0.2 * t;
            source[i] = 0.0 + 0.6 * t;
            source[hw + i] = -0.4 + 0.4 * t;
            source[2 * hw + i] = -0.6 + 0.3 * t;
        }
        for m in [
            ColorCorrection::Lab,
            ColorCorrection::Hsv,
            ColorCorrection::WaveletAdaptive,
            ColorCorrection::Wavelet,
            ColorCorrection::Adain,
            ColorCorrection::None,
        ] {
            let single = correct_frame_chw_f32(&restored, &source, h, w, m);
            let batch = correct_batch_chw_f32(&[&restored], &[&source], h, w, m);
            assert_eq!(batch.len(), 1);
            assert!(
                single.iter().zip(&batch[0]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "single-frame batch must be bit-identical to single-frame for {m:?}"
            );
        }
    }

    #[test]
    fn batch_lab_hsv_wavelet_adaptive_pool_frames_while_wavelet_and_adain_stay_per_frame() {
        let (h, w) = (16usize, 16usize);
        let hw = h * w;
        // Two-frame clip with a lighting & saturation shift across frames (all pixels in red hue bin):
        // - Frame 0: dim neutral-warm source, restored has high-frequency oversaturated red detail
        //   (so wavelet output stays oversaturated and overlaps Frame 1's Lab/HSV range).
        // - Frame 1: bright saturated warm source, restored is milder/lower-saturation.
        let mut s0 = vec![0.0_f32; 3 * hw];
        let mut r0 = vec![0.0_f32; 3 * hw];
        let mut s1 = vec![0.0_f32; 3 * hw];
        let mut r1 = vec![0.0_f32; 3 * hw];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let t = i as f32 / (hw - 1) as f32;
                let hi = if ((x ^ y) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                s0[i] = -0.35 + 0.20 * t;
                s0[hw + i] = -0.45 + 0.15 * t;
                s0[2 * hw + i] = -0.50 + 0.15 * t;

                r0[i] = 0.25 + 0.45 * hi;
                r0[hw + i] = -0.65 - 0.15 * hi;
                r0[2 * hw + i] = -0.75 - 0.15 * hi;

                s1[i] = 0.45 + 0.40 * t;
                s1[hw + i] = -0.15 + 0.35 * t;
                s1[2 * hw + i] = -0.35 + 0.35 * t;

                r1[i] = 0.10 + 0.25 * t;
                r1[hw + i] = -0.15 + 0.25 * t;
                r1[2 * hw + i] = -0.25 + 0.25 * t;
            }
        }

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };

        for m in [
            ColorCorrection::Lab,
            ColorCorrection::Hsv,
            ColorCorrection::WaveletAdaptive,
        ] {
            let batch = correct_batch_chw_f32(&[&r0, &r1], &[&s0, &s1], h, w, m);
            let p0 = correct_frame_chw_f32(&r0, &s0, h, w, m);
            let p1 = correct_frame_chw_f32(&r1, &s1, h, w, m);
            let d0 = max_diff(&batch[0], &p0);
            let d1 = max_diff(&batch[1], &p1);
            assert!(
                d0 > 0.05 || d1 > 0.05,
                "{m:?} batch pooling must differ from independent per-frame matching (d0={d0}, d1={d1})"
            );
        }

        // Verify pooled Lab chroma consistency: frame 0's high-frequency red peaks claim high-a*
        // quantiles from the joint batch distribution rather than collapsing to frame 0's source alone.
        let batch_lab = correct_batch_chw_f32(&[&r0, &r1], &[&s0, &s1], h, w, ColorCorrection::Lab);
        let per_f0_lab = correct_frame_chw_f32(&r0, &s0, h, w, ColorCorrection::Lab);
        let mean_a = |rgb: &[f32]| -> f64 {
            let [_, a, _] = to_lab(rgb, hw);
            a.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64
        };
        assert!(
            (mean_a(&batch_lab[0]) - mean_a(&per_f0_lab)).abs() > 2.0,
            "pooled batch Lab frame-0 a* ({:.2}) should differ from per-frame ({:.2})",
            mean_a(&batch_lab[0]),
            mean_a(&per_f0_lab)
        );

        // Per-frame methods (`Wavelet`, `Adain`, `None`) stay bit-identical to independent frames.
        for m in [
            ColorCorrection::Wavelet,
            ColorCorrection::Adain,
            ColorCorrection::None,
        ] {
            let batch = correct_batch_chw_f32(&[&r0, &r1], &[&s0, &s1], h, w, m);
            let p0 = correct_frame_chw_f32(&r0, &s0, h, w, m);
            let p1 = correct_frame_chw_f32(&r1, &s1, h, w, m);
            assert!(
                batch[0].iter().zip(&p0).all(|(a, b)| a.to_bits() == b.to_bits())
                    && batch[1].iter().zip(&p1).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{m:?} must remain independent per frame across a batch"
            );
        }
    }

    #[test]
    fn unclamped_decoder_overshoot_affects_matching_before_final_clamp() {
        let (h, w) = (16usize, 16usize);
        let hw = h * w;
        let mut restored = vec![0.0_f32; 3 * hw];
        let mut source = vec![0.0_f32; 3 * hw];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let t = i as f32 / (hw - 1) as f32;
                let hi = if ((x ^ y) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                // Interior gradient plus asymmetric highlight/shadow overshoot (+1.45 / -1.25)
                // so pre-clamping distorts both mean/std (AdaIN) and high-frequency detail (Wavelet/Lab).
                let v = -0.60 + 1.40 * t + 0.65 * hi;
                restored[i] = v;
                restored[hw + i] = v * 0.9;
                restored[2 * hw + i] = v * 0.8;
                let s = -0.4 + 0.8 * t;
                source[i] = s;
                source[hw + i] = s * 0.8;
                source[2 * hw + i] = s * 0.6;
            }
        }
        let pre_clamped: Vec<f32> = restored.iter().map(|v| v.clamp(-1.0, 1.0)).collect();

        for m in [
            ColorCorrection::Adain,
            ColorCorrection::Wavelet,
            ColorCorrection::Lab,
        ] {
            let raw_out = correct_frame_chw_f32(&restored, &source, h, w, m);
            let clamped_out = correct_frame_chw_f32(&pre_clamped, &source, h, w, m);
            let max_post_clamp_diff = raw_out
                .iter()
                .zip(&clamped_out)
                .map(|(a, b)| (a.clamp(-1.0, 1.0) - b.clamp(-1.0, 1.0)).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_post_clamp_diff > 0.05,
                "{m:?} must be affected by unclamped decoder overshoot before final clamp (diff={max_post_clamp_diff})"
            );
        }
    }

    #[test]
    fn exact_sort_tie_breaking_is_index_order_stable() {
        let n = 512usize;
        let mut values = vec![0.0_f32; n];
        let reference: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
        let mut noop = |_: &mut ()| Ok::<(), std::convert::Infallible>(());
        let Ok(()) = quantile_match_in_place(&mut values, reference.clone(), 0.0, &mut (), &mut noop);
        assert_eq!(
            values, reference,
            "tied neutral values must preserve exact original index order matching CUDA torch.sort"
        );

        let mine: Vec<(f32, u32)> = (0..n as u32).map(|i| (0.5_f32, i)).collect();
        let mut matched = vec![0.0_f32; n];
        let Ok(()) = scatter_quantile_resample(
            mine,
            (0..256).map(|i| i as f32 / 255.0).collect(),
            |i| i as usize,
            &mut matched,
            &mut (),
            &mut noop,
        );
        assert!(
            matched.windows(2).all(|w| w[0] <= w[1]),
            "tied HSV saturations must map monotonically in original index order"
        );
    }

    #[test]
    fn streaming_cdf_matches_exact_sort_for_lab_hsv_and_wavelet_adaptive() {
        let (h, w) = (32usize, 32usize);
        let hw = h * w;
        // 3-frame batch with smooth gradients + lighting shift across frames (distinct values so
        // exact sort and 65,535-bin CDF agree tightly without arbitrary tie-ordering divergence).
        let mut restored_frames = vec![vec![0.0_f32; 3 * hw]; 3];
        let mut source_frames = vec![vec![0.0_f32; 3 * hw]; 3];
        for f in 0..3usize {
            let f_shift = (f as f32 - 1.0) * 0.22;
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let u = x as f32 / (w - 1) as f32;
                    let v = y as f32 / (h - 1) as f32;
                    let hi = if ((x ^ y) & 1) == 0 { 0.14_f32 } else { -0.14_f32 };
                    // Distinct smooth red/orange/warm tones (>100 px per hue bin) + oversaturation.
                    let sr = (-0.30 + 0.70 * u + 0.20 * v + f_shift).clamp(-0.95, 0.95);
                    let sg = (-0.55 + 0.45 * u + 0.35 * v + f_shift * 0.6).clamp(-0.95, 0.95);
                    let sb = (-0.70 + 0.30 * u + 0.30 * v + f_shift * 0.4).clamp(-0.95, 0.95);
                    source_frames[f][i] = sr;
                    source_frames[f][hw + i] = sg;
                    source_frames[f][2 * hw + i] = sb;

                    restored_frames[f][i] = (sr + 0.25 + hi - f_shift * 0.4).clamp(-0.98, 0.98);
                    restored_frames[f][hw + i] = (sg - 0.18 - hi * 0.4).clamp(-0.98, 0.98);
                    restored_frames[f][2 * hw + i] = (sb - 0.22 - hi * 0.3).clamp(-0.98, 0.98);
                }
            }
        }

        let run_with_limit = |method: ColorCorrection, limit: usize| -> Vec<Vec<f32>> {
            let mut out = Vec::with_capacity(3);
            let Ok(()) = correct_batch_chw_f32_streaming_with_limit(
                3,
                h,
                w,
                method,
                None,
                limit,
                &mut out,
                |_, t, res, src| {
                    res.copy_from_slice(&restored_frames[t]);
                    src.copy_from_slice(&source_frames[t]);
                    Ok::<(), std::convert::Infallible>(())
                },
                |out, _, corrected| {
                    out.push(corrected.to_vec());
                    Ok(())
                },
                |_| Ok(()),
            );
            out
        };

        for method in [
            ColorCorrection::Lab,
            ColorCorrection::Hsv,
            ColorCorrection::WaveletAdaptive,
        ] {
            let exact = run_with_limit(method, usize::MAX);
            let cdf = run_with_limit(method, 0);
            let max_diff = exact
                .iter()
                .zip(&cdf)
                .flat_map(|(a, b)| a.iter().zip(b))
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 0.01,
                "streaming 65,535-bin CDF diverged from exact sort for {method:?} (max_diff={max_diff})"
            );
        }

        // Verify HSV `min_pixels > 100` across the whole batch in streaming CDF mode:
        // 60 green pixels/frame -> 120 > 100 across 2 frames (matched!), while
        // 40 blue pixels/frame -> 80 <= 100 across 2 frames (left untouched!).
        let mut r_bin = vec![vec![0.0_f32; 3 * hw]; 2];
        let mut s_bin = vec![vec![0.0_f32; 3 * hw]; 2];
        for f in 0..2 {
            for i in 0..hw {
                let ramp = (i as f32 / hw as f32) * 0.2;
                if i < 60 {
                    // Pure green hue (bin 4): high saturation in restored, low in source.
                    r_bin[f][i] = -0.9 + ramp * 0.1;
                    r_bin[f][hw + i] = 0.7 + ramp;
                    r_bin[f][2 * hw + i] = -0.9 + ramp * 0.1;
                    s_bin[f][i] = 0.2 + ramp * 0.2;
                    s_bin[f][hw + i] = 0.7 + ramp;
                    s_bin[f][2 * hw + i] = 0.2 + ramp * 0.2;
                } else if i < 100 {
                    // Pure blue hue (bin 8): only 80 px total across 2 frames -> skipped!
                    r_bin[f][i] = -0.9;
                    r_bin[f][hw + i] = -0.9;
                    r_bin[f][2 * hw + i] = 0.8;
                    s_bin[f][i] = 0.3;
                    s_bin[f][hw + i] = 0.3;
                    s_bin[f][2 * hw + i] = 0.8;
                } else {
                    // Neutral grey background (h = 0, s = 0).
                    r_bin[f][i] = 0.0;
                    r_bin[f][hw + i] = 0.0;
                    r_bin[f][2 * hw + i] = 0.0;
                    s_bin[f][i] = 0.0;
                    s_bin[f][hw + i] = 0.0;
                    s_bin[f][2 * hw + i] = 0.0;
                }
            }
        }
        let mut exact_hsv = Vec::new();
        let Ok(()) = correct_batch_chw_f32_streaming_with_limit(
            2,
            h,
            w,
            ColorCorrection::Hsv,
            None,
            usize::MAX,
            &mut exact_hsv,
            |_, t, res, src| {
                res.copy_from_slice(&r_bin[t]);
                src.copy_from_slice(&s_bin[t]);
                Ok::<(), std::convert::Infallible>(())
            },
            |out, _, c| {
                out.push(c.to_vec());
                Ok(())
            },
            |_| Ok(()),
        );
        let mut cdf_hsv = Vec::new();
        let Ok(()) = correct_batch_chw_f32_streaming_with_limit(
            2,
            h,
            w,
            ColorCorrection::Hsv,
            None,
            0,
            &mut cdf_hsv,
            |_, t, res, src| {
                res.copy_from_slice(&r_bin[t]);
                src.copy_from_slice(&s_bin[t]);
                Ok::<(), std::convert::Infallible>(())
            },
            |out, _, c| {
                out.push(c.to_vec());
                Ok(())
            },
            |_| Ok(()),
        );
        // Green bin (120 > 100) was matched by both exact and CDF; blue bin (80 <= 100) untouched.
        assert!(
            (cdf_hsv[0][0] - r_bin[0][0]).abs() > 0.5,
            "streaming CDF HSV must match hue bin with 60+60=120 > 100 pixels"
        );
        assert!(
            (cdf_hsv[0][60] - r_bin[0][60]).abs() < 1e-6,
            "streaming CDF HSV must skip hue bin with 40+40=80 <= 100 pixels"
        );
        let bin_diff = exact_hsv[0]
            .iter()
            .zip(&cdf_hsv[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            bin_diff < 0.01,
            "streaming CDF HSV bin threshold parity mismatch (diff={bin_diff})"
        );
    }

    #[test]
    fn batch_streaming_cancellation_aborts_mid_batch_cleanly() {
        let (h, w) = (16usize, 16usize);
        let hw = h * w;
        let frame = vec![0.2_f32; 3 * hw];
        for limit in [usize::MAX, 0usize] {
            for method in [ColorCorrection::Lab, ColorCorrection::Hsv] {
                let mut state = (0usize, 0usize); // (checks, emitted)
                let res = correct_batch_chw_f32_streaming_with_limit(
                    3,
                    h,
                    w,
                    method,
                    None,
                    limit,
                    &mut state,
                    |_, _, res, src| {
                        res.copy_from_slice(&frame);
                        src.copy_from_slice(&frame);
                        Ok::<(), &str>(())
                    },
                    |(_, emitted), _, _| {
                        *emitted += 1;
                        Ok(())
                    },
                    |(checks, _)| {
                        *checks += 1;
                        if *checks >= 3 {
                            Err("cancelled")
                        } else {
                            Ok(())
                        }
                    },
                );
                assert_eq!(res, Err("cancelled"), "limit={limit} method={method:?}");
                assert_eq!(
                    state.1, 0,
                    "cancelled batch must abort before emitting frames (limit={limit} method={method:?})"
                );
            }
        }
    }
}
