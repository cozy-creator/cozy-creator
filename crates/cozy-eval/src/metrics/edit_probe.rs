//! Pure-Rust edit-fidelity, global alignment, copy-paste detection, unchanged-region preservation,
//! and Laplacian sharpness probe (`xs-265` R2 / R7 / R9).
//!
//! Built strictly on `strassen-media` and `metrics::ssim` with zero Python or external image crate
//! dependencies:
//! 1. **Global pixel alignment `(dx, dy)` & isotropic scale estimate:** coarse-to-fine zero-mean
//!    normalized cross-correlation (ZNCC) on Rec.601 luminance with sub-pixel parabolic refinement
//!    and isotropic scale sweep (`[0.97, 1.03]`).
//! 2. **Exact structural & perceptual metrics on unaligned and aligned grids:** PSNR (dB),
//!    Wang-2004 luminance SSIM, 5-scale MS-SSIM, and mean / p95 CIE76 L*a*b* ΔE against every
//!    supplied source/reference image.
//! 3. **Similarity diagnostic:** flags `is_copy_paste = true` whenever SSIM >= 0.97
//!    or mean CIE76 Lab ΔE < 2.5 against *any* reference image (on either the raw or aligned grid),
//!    including legitimate small edits. This heuristic cannot establish edit failure.
//! 4. **Unchanged-region preservation & blur detector (ED-1 / ED-2 / R2 / R7):** measures fraction
//!    of pixels changed outside the edit mask (`ΔE > 5.0`), background Lab ΔE (mean & p95), and
//!    the Laplacian variance sharpness ratio `laplacian_var(output) / laplacian_var(source)` to
//!    catch blurry paste-back or VAE softening numerically.

use std::fmt::Write as _;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use strassen_media::{
    CropRegion, RgbImage, RoundingMode, crop_rgb_u8, resize_bilinear_rgb8, resize_lanczos3_rgb8,
};

use crate::metrics::ssim::{
    DEFAULT_SSIM_WINDOW, compute_image_signal_stats, compute_ms_ssim_luma, compute_psnr,
    compute_ssim_luma,
};
use crate::{EvalError, Result};

/// An unchanged RGB source is direct evidence of an ignored edit. Global SSIM,
/// color distance and preservation outside a mask are diagnostics. A VLM can
/// separately detect an ignored edit even if re-encoding changed the bytes.
pub fn verbatim_input_copy(references: &[RgbImage], output: &RgbImage) -> bool {
    references.iter().any(|r| {
        r.width == output.width && r.height == output.height && r.data == output.data
    })
}

/// Default luminance SSIM threshold at or above which an output counts as a copy-paste of a
/// reference image.
pub const COPY_PASTE_SSIM_THRESHOLD: f64 = 0.97;

/// Default mean CIE76 Lab ΔE threshold below which an output counts as a copy-paste of a reference
/// image.
pub const COPY_PASTE_DELTA_E_THRESHOLD: f64 = 2.5;

/// Default CIE76 Lab ΔE threshold above which a pixel outside the edit mask counts as changed.
pub const UNCHANGED_DELTA_E_THRESHOLD: f64 = 5.0;

/// Default `laplacian_var(output) / laplacian_var(source)` ratio below which blur/softening is
/// flagged (when the source itself has meaningful high-frequency detail).
pub const BLUR_SHARPNESS_RATIO_THRESHOLD: f64 = 0.65;

/// Default maximum side length (px) used for fine alignment and Lab ΔE analysis.
pub const DEFAULT_PROBE_MAX_SIDE: usize = 512;

/// Default maximum side length (px) used for coarse translation search.
pub const DEFAULT_COARSE_MAX_SIDE: usize = 128;

/// Minimum source Laplacian variance required before flagging blur via sharpness ratio so smooth
/// gradients or flat skies are never false-flagged.
const MIN_SOURCE_LAPLACIAN_VAR_FOR_BLUR_CHECK: f64 = 1e-5;

/// Configuration for [`run_edit_probe`], [`estimate_global_alignment`], and
/// [`probe_copy_paste_against_refs`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditProbeConfig {
    /// Maximum side length (px) for fine alignment search (default `512`).
    pub align_max_side: usize,
    /// Maximum side length (px) for coarse translation search (default `128`).
    pub coarse_max_side: usize,
    /// Maximum translation search radius as a fraction of working image side (default `0.125`).
    pub max_shift_fraction: f64,
    /// Isotropic scale search half-range around `1.0` (default `0.03` => `[0.97, 1.03]`).
    pub scale_half_range: f64,
    /// Isotropic scale search step size (default `0.002`).
    pub scale_step: f64,
    /// Minimum ZNCC improvement over identity required to apply a non-identity alignment warp
    /// (default `0.005`).
    pub min_zncc_gain: f64,
    /// Luminance SSIM threshold for flagging copy-paste (default `0.97`).
    pub copy_paste_ssim_threshold: f64,
    /// Mean CIE76 Lab ΔE threshold below which an output is flagged as copy-paste (default `2.5`).
    pub copy_paste_delta_e_threshold: f64,
    /// CIE76 Lab ΔE threshold above which an outside-mask pixel counts as changed (default `5.0`).
    pub unchanged_delta_e_threshold: f64,
    /// Sharpness ratio floor below which output blur/softening is flagged (default `0.65`).
    pub blur_sharpness_ratio_threshold: f64,
}

impl Default for EditProbeConfig {
    fn default() -> Self {
        Self {
            align_max_side: DEFAULT_PROBE_MAX_SIDE,
            coarse_max_side: DEFAULT_COARSE_MAX_SIDE,
            max_shift_fraction: 0.125,
            scale_half_range: 0.03,
            scale_step: 0.002,
            min_zncc_gain: 0.005,
            copy_paste_ssim_threshold: COPY_PASTE_SSIM_THRESHOLD,
            copy_paste_delta_e_threshold: COPY_PASTE_DELTA_E_THRESHOLD,
            unchanged_delta_e_threshold: UNCHANGED_DELTA_E_THRESHOLD,
            blur_sharpness_ratio_threshold: BLUR_SHARPNESS_RATIO_THRESHOLD,
        }
    }
}

/// Estimated global translation and isotropic scale mapping source coordinates onto the output
/// image grid (`x_out = cx + (x_src - cx) * scale + dx_px`, `y_out = cy + (y_src - cy) * scale + dy_px`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignmentEstimate {
    /// Horizontal offset in full-source pixels (positive = output content shifted right).
    pub dx_px: f64,
    /// Vertical offset in full-source pixels (positive = output content shifted down).
    pub dy_px: f64,
    /// Euclidean pixel offset magnitude `hypot(dx_px, dy_px)`.
    pub offset_px: f64,
    /// Estimated isotropic scale factor (`> 1.0` means output zoomed in relative to source).
    pub scale: f64,
    /// Luminance ZNCC at identity `(scale = 1.0, dx = 0, dy = 0)`.
    pub zncc_unaligned: f64,
    /// Luminance ZNCC at the estimated `(scale, dx, dy)`.
    pub zncc_aligned: f64,
    /// ZNCC gain (`zncc_aligned - zncc_unaligned`).
    pub zncc_gain: f64,
    /// `true` when the non-identity alignment beat identity by at least `min_zncc_gain`.
    pub applied: bool,
}

/// Per-reference structural, perceptual, alignment, and copy-paste diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceComparison {
    pub ref_index: usize,
    pub label: String,
    pub ref_width: usize,
    pub ref_height: usize,
    pub alignment: AlignmentEstimate,
    pub unaligned_psnr_db: f64,
    pub unaligned_ssim_luma: f64,
    pub unaligned_ms_ssim: f64,
    pub unaligned_mean_delta_e: f64,
    pub unaligned_p95_delta_e: f64,
    pub aligned_psnr_db: f64,
    pub aligned_ssim_luma: f64,
    pub aligned_ms_ssim: f64,
    pub aligned_mean_delta_e: f64,
    pub aligned_p95_delta_e: f64,
    pub copy_paste_match: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_paste_reason: Option<String>,
}

/// Unchanged-region preservation metrics computed outside the edit mask (or across the whole frame
/// when no explicit mask is supplied).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnchangedRegionStats {
    pub mask_provided: bool,
    pub delta_e_threshold: f64,
    pub outside_mask_pixels: usize,
    /// Fraction of pixels outside the edit mask with aligned CIE76 Lab ΔE > `delta_e_threshold`.
    pub outside_mask_fraction_changed: f64,
    /// Fraction of pixels outside the edit mask with unaligned CIE76 Lab ΔE > `delta_e_threshold`.
    pub outside_mask_fraction_changed_unaligned: f64,
    /// Mean CIE76 Lab ΔE over outside-mask pixels on the aligned grid.
    pub background_mean_delta_e: f64,
    /// 95th-percentile CIE76 Lab ΔE over outside-mask pixels on the aligned grid.
    pub background_p95_delta_e: f64,
    /// Mean CIE76 Lab ΔE over outside-mask pixels on the unaligned grid.
    pub background_mean_delta_e_unaligned: f64,
    /// Number of pixels inside the edit mask (when `--mask` is provided).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside_mask_pixels: Option<usize>,
    /// Fraction of pixels inside the edit mask with aligned ΔE > `delta_e_threshold`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside_mask_fraction_changed: Option<f64>,
    /// Mean aligned CIE76 Lab ΔE inside the edit mask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside_mask_mean_delta_e: Option<f64>,
}

/// Laplacian variance sharpness comparison detecting blurry upscaled paste-back or VAE softening.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SharpnessReport {
    pub source_laplacian_var: f64,
    pub output_laplacian_var: f64,
    pub sharpness_ratio: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outside_mask_sharpness_ratio: Option<f64>,
    pub blur_detected: bool,
}

/// Summary outcome of [`probe_copy_paste_against_refs`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopyPasteCheckSummary {
    pub is_copy_paste: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_ref_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub max_ref_ssim: f64,
    pub min_ref_mean_delta_e: f64,
}

/// Complete report emitted by [`run_edit_probe`] and `cozy-eval edit-probe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditProbeReport {
    pub output_width: usize,
    pub output_height: usize,
    pub primary_source_width: usize,
    pub primary_source_height: usize,
    pub primary_alignment: AlignmentEstimate,
    pub is_copy_paste: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_paste_ref_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_paste_reason: Option<String>,
    pub max_ref_ssim: f64,
    pub min_ref_mean_delta_e: f64,
    pub unchanged: UnchangedRegionStats,
    pub sharpness: SharpnessReport,
    pub references: Vec<ReferenceComparison>,
}

// ---------------------------------------------------------------------------
// CIE76 L*a*b* Color Space Conversion
// ---------------------------------------------------------------------------

fn srgb_to_linear_lut() -> &'static [f64; 256] {
    static LUT: OnceLock<[f64; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0_f64; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let c = (i as f64) / 255.0;
            *slot = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        table
    })
}

#[inline]
fn lab_f(t: f64) -> f64 {
    const EPSILON: f64 = 216.0 / 24389.0; // (6/29)^3 = 0.008856451679035631
    const KAPPA_DIV_116: f64 = 841.0 / 108.0; // (1/3) * (29/6)^2
    if t > EPSILON {
        t.cbrt()
    } else {
        KAPPA_DIV_116 * t + (4.0 / 29.0)
    }
}

/// Convert an 8-bit sRGB pixel `(r, g, b)` to CIE L*a*b* (D65 reference illuminant).
#[inline]
pub fn srgb_u8_to_cie_lab(r: u8, g: u8, b: u8) -> [f64; 3] {
    let lut = srgb_to_linear_lut();
    let rl = lut[usize::from(r)];
    let gl = lut[usize::from(g)];
    let bl = lut[usize::from(b)];

    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;

    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Euclidean CIE76 ΔE distance between two CIE L*a*b* colors.
#[inline]
pub fn cie76_delta_e(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    (dl * dl + da * da + db * db).sqrt()
}

/// Compute `(mean_delta_e, p95_delta_e)` CIE76 Lab color difference between two RGB images
/// (resizing `b` to `a`'s dimensions via Lanczos3 if sizes differ).
pub fn compute_lab_delta_e_stats(a: &RgbImage, b: &RgbImage) -> Result<(f64, f64)> {
    a.validate()?;
    b.validate()?;
    let b_matched = resize_rgb_if_needed(b, a.width, a.height)?;
    let mut deltas = Vec::with_capacity(a.width * a.height);
    let mut sum = 0.0_f64;
    for (pa, pb) in a
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .zip(b_matched.data.as_chunks::<3>().0.iter())
    {
        let de = cie76_delta_e(
            srgb_u8_to_cie_lab(pa[0], pa[1], pa[2]),
            srgb_u8_to_cie_lab(pb[0], pb[1], pb[2]),
        );
        sum += de;
        deltas.push(de);
    }
    if deltas.is_empty() {
        return Ok((0.0, 0.0));
    }
    let mean = sum / (deltas.len() as f64);
    let p95 = percentile_f64(&mut deltas, 0.95);
    Ok((mean, p95))
}

// ---------------------------------------------------------------------------
// Global Alignment Estimation (Coarse-to-Fine Luminance ZNCC + Scale)
// ---------------------------------------------------------------------------

/// Estimate global pixel shift `(dx_px, dy_px)` and isotropic `scale` aligning `output` onto
/// `source`'s coordinate frame using coarse-to-fine luminance zero-mean normalized
/// cross-correlation (ZNCC) with sub-pixel parabolic refinement.
pub fn estimate_global_alignment(
    source: &RgbImage,
    output: &RgbImage,
    cfg: &EditProbeConfig,
) -> Result<AlignmentEstimate> {
    source.validate()?;
    output.validate()?;

    let out_matched = resize_rgb_if_needed(output, source.width, source.height)?;
    let work_max = cfg.align_max_side.clamp(32, 1024);
    let (ww, wh) = fit_within_max_side(source.width, source.height, work_max);
    let src_work = resize_rgb_if_needed(source, ww, wh)?;
    let out_work = resize_rgb_if_needed(&out_matched, ww, wh)?;

    let src_luma = to_luma_plane(&src_work);
    let out_luma = to_luma_plane(&out_work);
    let zncc_identity = eval_zncc_transform(&src_luma, &out_luma, ww, wh, 1.0, 0.0, 0.0, 1);

    if ww < 8 || wh < 8 {
        return Ok(AlignmentEstimate {
            dx_px: 0.0,
            dy_px: 0.0,
            offset_px: 0.0,
            scale: 1.0,
            zncc_unaligned: round4(zncc_identity),
            zncc_aligned: round4(zncc_identity),
            zncc_gain: 0.0,
            applied: false,
        });
    }

    // Stage 1: coarse translation search at `coarse_max_side`.
    let coarse_max = cfg.coarse_max_side.clamp(24, work_max);
    let (cw, ch) = fit_within_max_side(ww, wh, coarse_max);
    let src_coarse = resize_rgb_if_needed(&src_work, cw, ch)?;
    let out_coarse = resize_rgb_if_needed(&out_work, cw, ch)?;
    let src_c_luma = to_luma_plane(&src_coarse);
    let out_c_luma = to_luma_plane(&out_coarse);

    let shift_frac = cfg.max_shift_fraction.clamp(0.0, 0.35);
    let max_cx = ((cw as f64) * shift_frac).round().clamp(1.0, 32.0) as isize;
    let max_cy = ((ch as f64) * shift_frac).round().clamp(1.0, 32.0) as isize;
    let coarse_step = if max_cx.max(max_cy) > 12 { 2 } else { 1 };

    let mut best_cx = 0isize;
    let mut best_cy = 0isize;
    let mut best_c_zncc = eval_zncc_int_shift(&src_c_luma, &out_c_luma, cw, ch, 0, 0, 1);
    let mut dy = -max_cy;
    while dy <= max_cy {
        let mut dx = -max_cx;
        while dx <= max_cx {
            let z = eval_zncc_int_shift(&src_c_luma, &out_c_luma, cw, ch, dx, dy, 1);
            if z > best_c_zncc {
                best_c_zncc = z;
                best_cx = dx;
                best_cy = dy;
            }
            dx += coarse_step;
        }
        dy += coarse_step;
    }
    if coarse_step > 1 {
        for rdy in (best_cy - 1).max(-max_cy)..=(best_cy + 1).min(max_cy) {
            for rdx in (best_cx - 1).max(-max_cx)..=(best_cx + 1).min(max_cx) {
                let z = eval_zncc_int_shift(&src_c_luma, &out_c_luma, cw, ch, rdx, rdy, 1);
                if z > best_c_zncc {
                    best_c_zncc = z;
                    best_cx = rdx;
                    best_cy = rdy;
                }
            }
        }
    }

    // Stage 2: fine integer translation on working grid (`ww x wh`).
    let sx_c2w = (ww as f64) / (cw as f64);
    let sy_c2w = (wh as f64) / (ch as f64);
    let init_dx = (best_cx as f64 * sx_c2w).round() as isize;
    let init_dy = (best_cy as f64 * sy_c2w).round() as isize;
    let fine_radius = (sx_c2w.max(sy_c2w).ceil() as isize + 2).clamp(3, 8);
    let fine_stride = if ww.max(wh) >= 256 { 2 } else { 1 };

    let mut best_dx = init_dx;
    let mut best_dy = init_dy;
    let mut best_zncc =
        eval_zncc_int_shift(&src_luma, &out_luma, ww, wh, best_dx, best_dy, fine_stride);
    for dy_w in (init_dy - fine_radius)..=(init_dy + fine_radius) {
        for dx_w in (init_dx - fine_radius)..=(init_dx + fine_radius) {
            let z = eval_zncc_int_shift(&src_luma, &out_luma, ww, wh, dx_w, dy_w, fine_stride);
            if z > best_zncc {
                best_zncc = z;
                best_dx = dx_w;
                best_dy = dy_w;
            }
        }
    }
    // Re-evaluate local 3x3 at stride 1 for exact translation peak.
    let seed_dx = best_dx;
    let seed_dy = best_dy;
    best_zncc = eval_zncc_int_shift(&src_luma, &out_luma, ww, wh, seed_dx, seed_dy, 1);
    for dy_w in (seed_dy - 1)..=(seed_dy + 1) {
        for dx_w in (seed_dx - 1)..=(seed_dx + 1) {
            let z = eval_zncc_int_shift(&src_luma, &out_luma, ww, wh, dx_w, dy_w, 1);
            if z > best_zncc {
                best_zncc = z;
                best_dx = dx_w;
                best_dy = dy_w;
            }
        }
    }

    // Stage 3: isotropic scale search around `(best_dx, best_dy)`.
    let mut best_scale = 1.0_f64;
    let mut best_dx_f = best_dx as f64;
    let mut best_dy_f = best_dy as f64;
    let half_range = cfg.scale_half_range.clamp(0.0, 0.10);
    let step = cfg.scale_step.clamp(0.0005, 0.02);
    if half_range > 0.0 {
        let steps = (half_range / step).round() as isize;
        let scale_stride = if ww.max(wh) >= 256 { 2 } else { 1 };
        let mut scale_best_z = eval_zncc_transform(
            &src_luma,
            &out_luma,
            ww,
            wh,
            1.0,
            best_dx_f,
            best_dy_f,
            scale_stride,
        );
        for k in -steps..=steps {
            let s = 1.0 + (k as f64) * step;
            let z = eval_zncc_transform(
                &src_luma,
                &out_luma,
                ww,
                wh,
                s,
                best_dx as f64,
                best_dy as f64,
                scale_stride,
            );
            if z > scale_best_z {
                scale_best_z = z;
                best_scale = s;
            }
        }
        // Refine translation (+/- 1 px) at the winning scale using stride 1.
        let mut refined_z = eval_zncc_transform(
            &src_luma,
            &out_luma,
            ww,
            wh,
            best_scale,
            best_dx_f,
            best_dy_f,
            1,
        );
        let base_dx = best_dx;
        let base_dy = best_dy;
        for dy_w in (base_dy - 1)..=(base_dy + 1) {
            for dx_w in (base_dx - 1)..=(base_dx + 1) {
                let z = eval_zncc_transform(
                    &src_luma,
                    &out_luma,
                    ww,
                    wh,
                    best_scale,
                    dx_w as f64,
                    dy_w as f64,
                    1,
                );
                if z > refined_z {
                    refined_z = z;
                    best_dx_f = dx_w as f64;
                    best_dy_f = dy_w as f64;
                }
            }
        }
        best_zncc = refined_z;
    }

    // Stage 4: sub-pixel parabolic refinement along X and Y around `(best_dx_f, best_dy_f)`.
    let z_center = eval_zncc_transform(
        &src_luma,
        &out_luma,
        ww,
        wh,
        best_scale,
        best_dx_f,
        best_dy_f,
        1,
    );
    let z_left = eval_zncc_transform(
        &src_luma,
        &out_luma,
        ww,
        wh,
        best_scale,
        best_dx_f - 1.0,
        best_dy_f,
        1,
    );
    let z_right = eval_zncc_transform(
        &src_luma,
        &out_luma,
        ww,
        wh,
        best_scale,
        best_dx_f + 1.0,
        best_dy_f,
        1,
    );
    let z_up = eval_zncc_transform(
        &src_luma,
        &out_luma,
        ww,
        wh,
        best_scale,
        best_dx_f,
        best_dy_f - 1.0,
        1,
    );
    let z_down = eval_zncc_transform(
        &src_luma,
        &out_luma,
        ww,
        wh,
        best_scale,
        best_dx_f,
        best_dy_f + 1.0,
        1,
    );
    let sub_x = parabolic_peak_offset(z_left, z_center, z_right);
    let sub_y = parabolic_peak_offset(z_up, z_center, z_down);
    let cand_dx_f = best_dx_f + sub_x;
    let cand_dy_f = best_dy_f + sub_y;
    let cand_z = eval_zncc_transform(
        &src_luma,
        &out_luma,
        ww,
        wh,
        best_scale,
        cand_dx_f,
        cand_dy_f,
        1,
    );
    if cand_z >= best_zncc {
        best_dx_f = cand_dx_f;
        best_dy_f = cand_dy_f;
        best_zncc = cand_z;
    }

    let gain = best_zncc - zncc_identity;
    let scale_w2full_x = (source.width as f64) / (ww as f64);
    let scale_w2full_y = (source.height as f64) / (wh as f64);

    let applied = gain >= cfg.min_zncc_gain
        && (best_dx_f.abs() > 1e-3 || best_dy_f.abs() > 1e-3 || (best_scale - 1.0).abs() > 1e-4);

    let (dx_px, dy_px, final_scale, final_zncc) = if applied {
        (
            best_dx_f * scale_w2full_x,
            best_dy_f * scale_w2full_y,
            best_scale,
            best_zncc,
        )
    } else {
        (0.0, 0.0, 1.0, zncc_identity)
    };

    Ok(AlignmentEstimate {
        dx_px: round3(dx_px),
        dy_px: round3(dy_px),
        offset_px: round3(dx_px.hypot(dy_px)),
        scale: round4(final_scale),
        zncc_unaligned: round4(zncc_identity),
        zncc_aligned: round4(final_zncc),
        zncc_gain: round4((final_zncc - zncc_identity).max(0.0)),
        applied,
    })
}

/// Warp `output` onto a `(target_w, target_h)` grid using `alignment` via bilinear interpolation.
pub fn warp_output_to_source_grid(
    output: &RgbImage,
    target_w: usize,
    target_h: usize,
    alignment: &AlignmentEstimate,
) -> Result<RgbImage> {
    output.validate()?;
    if target_w == 0 || target_h == 0 {
        return Err(EvalError::Metric(
            "warp_output_to_source_grid requires non-zero target dimensions".into(),
        ));
    }
    let matched = resize_rgb_if_needed(output, target_w, target_h)?;
    if !alignment.applied {
        return Ok(matched);
    }
    let w = target_w;
    let h = target_h;
    let cx = ((w as f64) - 1.0) * 0.5;
    let cy = ((h as f64) - 1.0) * 0.5;
    let mut data = vec![0u8; w * h * 3];

    for y in 0..h {
        let sy = cy + ((y as f64) - cy) * alignment.scale + alignment.dy_px;
        let sy_clamped = sy.clamp(0.0, (h.saturating_sub(1)) as f64);
        let y0 = sy_clamped.floor() as usize;
        let y1 = (y0 + 1).min(h.saturating_sub(1));
        let fy = sy_clamped - (y0 as f64);
        let wy0 = 1.0 - fy;
        let wy1 = fy;

        for x in 0..w {
            let sx = cx + ((x as f64) - cx) * alignment.scale + alignment.dx_px;
            let sx_clamped = sx.clamp(0.0, (w.saturating_sub(1)) as f64);
            let x0 = sx_clamped.floor() as usize;
            let x1 = (x0 + 1).min(w.saturating_sub(1));
            let fx = sx_clamped - (x0 as f64);
            let wx0 = 1.0 - fx;
            let wx1 = fx;

            let i00 = (y0 * w + x0) * 3;
            let i10 = (y0 * w + x1) * 3;
            let i01 = (y1 * w + x0) * 3;
            let i11 = (y1 * w + x1) * 3;
            let dst = (y * w + x) * 3;

            for c in 0..3 {
                let v = wy0
                    * (wx0 * f64::from(matched.data[i00 + c])
                        + wx1 * f64::from(matched.data[i10 + c]))
                    + wy1
                        * (wx0 * f64::from(matched.data[i01 + c])
                            + wx1 * f64::from(matched.data[i11 + c]));
                data[dst + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(RgbImage::new(w, h, data)?)
}

/// Fast anti-copy-paste check across EVERY image in `references`, flagging copy-paste when SSIM >=
/// `cfg.copy_paste_ssim_threshold` (`0.97`) or mean CIE76 Lab ΔE < `cfg.copy_paste_delta_e_threshold`
/// (`2.5`) on either the unaligned or aligned grid.
pub fn probe_copy_paste_against_refs(
    references: &[RgbImage],
    output: &RgbImage,
    cfg: &EditProbeConfig,
) -> Result<CopyPasteCheckSummary> {
    output.validate()?;
    if references.is_empty() {
        return Ok(CopyPasteCheckSummary {
            is_copy_paste: false,
            matched_ref_index: None,
            reason: None,
            max_ref_ssim: 0.0,
            min_ref_mean_delta_e: 0.0,
        });
    }

    let mut is_copy_paste = false;
    let mut matched_ref_index = None;
    let mut matched_reason = None;
    let mut max_ssim = f64::NEG_INFINITY;
    let mut min_de = f64::INFINITY;
    let mut best_match_ssim = f64::NEG_INFINITY;

    for (idx, ref_img) in references.iter().enumerate() {
        let label = format!("ref[{idx}]");
        let cmp = compare_against_reference(idx, &label, ref_img, output, cfg)?;
        let eff_ssim = cmp.unaligned_ssim_luma.max(cmp.aligned_ssim_luma);
        let eff_de = cmp.unaligned_mean_delta_e.min(cmp.aligned_mean_delta_e);
        if eff_ssim > max_ssim {
            max_ssim = eff_ssim;
        }
        if eff_de < min_de {
            min_de = eff_de;
        }
        if cmp.copy_paste_match && eff_ssim > best_match_ssim {
            is_copy_paste = true;
            best_match_ssim = eff_ssim;
            matched_ref_index = Some(idx);
            matched_reason = cmp.copy_paste_reason;
        }
    }

    Ok(CopyPasteCheckSummary {
        is_copy_paste,
        matched_ref_index,
        reason: matched_reason,
        max_ref_ssim: if max_ssim.is_finite() {
            round4(max_ssim)
        } else {
            0.0
        },
        min_ref_mean_delta_e: if min_de.is_finite() {
            round3(min_de)
        } else {
            0.0
        },
    })
}

/// Run the full edit-fidelity, alignment, copy-paste, unchanged-region preservation, and Laplacian
/// sharpness probe.
///
/// `references` must contain at least one `(label, &RgbImage)` entry; `references[0]` is treated
/// as the primary edit source for alignment, unchanged-region preservation, and sharpness ratio,
/// while EVERY entry in `references` is checked for copy-paste and per-reference PSNR/SSIM/ΔE.
pub fn run_edit_probe(
    references: &[(&str, &RgbImage)],
    output: &RgbImage,
    mask: Option<&RgbImage>,
    cfg: &EditProbeConfig,
) -> Result<EditProbeReport> {
    if references.is_empty() {
        return Err(EvalError::Config(
            "edit-probe requires at least one source or reference image".into(),
        ));
    }
    output.validate()?;
    if let Some(m) = mask {
        m.validate()?;
    }

    let mut per_ref = Vec::with_capacity(references.len());
    for (idx, (label, ref_img)) in references.iter().enumerate() {
        per_ref.push(compare_against_reference(idx, label, ref_img, output, cfg)?);
    }

    let mut is_copy_paste = false;
    let mut copy_paste_ref_index = None;
    let mut copy_paste_reason = None;
    let mut best_cp_ssim = f64::NEG_INFINITY;
    let mut max_ref_ssim = f64::NEG_INFINITY;
    let mut min_ref_mean_delta_e = f64::INFINITY;

    for cmp in &per_ref {
        let eff_ssim = cmp.unaligned_ssim_luma.max(cmp.aligned_ssim_luma);
        let eff_de = cmp.unaligned_mean_delta_e.min(cmp.aligned_mean_delta_e);
        if eff_ssim > max_ref_ssim {
            max_ref_ssim = eff_ssim;
        }
        if eff_de < min_ref_mean_delta_e {
            min_ref_mean_delta_e = eff_de;
        }
        if cmp.copy_paste_match && eff_ssim > best_cp_ssim {
            is_copy_paste = true;
            best_cp_ssim = eff_ssim;
            copy_paste_ref_index = Some(cmp.ref_index);
            copy_paste_reason = cmp.copy_paste_reason.clone();
        }
    }

    let primary_ref = references[0].1;
    let primary_alignment = per_ref[0].alignment.clone();
    let unchanged = compute_unchanged_region_stats(
        primary_ref,
        output,
        mask,
        &primary_alignment,
        cfg.unchanged_delta_e_threshold,
    )?;
    let sharpness = compute_sharpness_report(
        primary_ref,
        output,
        mask,
        &primary_alignment,
        cfg.blur_sharpness_ratio_threshold,
    )?;

    Ok(EditProbeReport {
        output_width: output.width,
        output_height: output.height,
        primary_source_width: primary_ref.width,
        primary_source_height: primary_ref.height,
        primary_alignment,
        is_copy_paste,
        copy_paste_ref_index,
        copy_paste_reason,
        max_ref_ssim: if max_ref_ssim.is_finite() {
            round4(max_ref_ssim)
        } else {
            0.0
        },
        min_ref_mean_delta_e: if min_ref_mean_delta_e.is_finite() {
            round3(min_ref_mean_delta_e)
        } else {
            0.0
        },
        unchanged,
        sharpness,
        references: per_ref,
    })
}

/// Format an [`EditProbeReport`] as a concise Markdown summary suitable for terminal stdout or PR
/// proof notes.
pub fn render_edit_probe_markdown(report: &EditProbeReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Edit-Fidelity & Copy-Paste Probe");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Source / Output**: `{}x{}` -> `{}x{}`",
        report.primary_source_width,
        report.primary_source_height,
        report.output_width,
        report.output_height
    );
    let _ = writeln!(
        out,
        "- **Global Alignment**: `dx={:+.2} px`, `dy={:+.2} px` (`|d|={:.2} px`), `scale={:.4}` (ZNCC `{:.4}` -> `{:.4}`, applied={})",
        report.primary_alignment.dx_px,
        report.primary_alignment.dy_px,
        report.primary_alignment.offset_px,
        report.primary_alignment.scale,
        report.primary_alignment.zncc_unaligned,
        report.primary_alignment.zncc_aligned,
        report.primary_alignment.applied
    );
    let _ = writeln!(
        out,
        "- **Copy-Paste Guard**: `{}` (max ref SSIM=`{:.4}`, min ref mean ΔE=`{:.2}`){}",
        if report.is_copy_paste {
            "COPY_PASTE_FLAGGED"
        } else {
            "PASS"
        },
        report.max_ref_ssim,
        report.min_ref_mean_delta_e,
        report
            .copy_paste_reason
            .as_deref()
            .map(|r| format!(" — {r}"))
            .unwrap_or_default()
    );
    let _ = writeln!(
        out,
        "- **Unchanged Preservation** (mask={}): outside ΔE>{:.1} = `{:.2}%` aligned (`{:.2}%` unaligned), bg mean ΔE=`{:.2}`, bg p95 ΔE=`{:.2}`",
        report.unchanged.mask_provided,
        report.unchanged.delta_e_threshold,
        report.unchanged.outside_mask_fraction_changed * 100.0,
        report.unchanged.outside_mask_fraction_changed_unaligned * 100.0,
        report.unchanged.background_mean_delta_e,
        report.unchanged.background_p95_delta_e
    );
    if let (Some(in_frac), Some(in_de)) = (
        report.unchanged.inside_mask_fraction_changed,
        report.unchanged.inside_mask_mean_delta_e,
    ) {
        let _ = writeln!(
            out,
            "- **Inside Edit Mask**: ΔE>{:.1} = `{:.2}%`, mean ΔE=`{:.2}`",
            report.unchanged.delta_e_threshold,
            in_frac * 100.0,
            in_de
        );
    }
    let _ = writeln!(
        out,
        "- **Sharpness (Laplacian var)**: src=`{:.6}`, out=`{:.6}`, ratio=`{:.3}`{} (blur_detected={})",
        report.sharpness.source_laplacian_var,
        report.sharpness.output_laplacian_var,
        report.sharpness.sharpness_ratio,
        report
            .sharpness
            .outside_mask_sharpness_ratio
            .map(|r| format!(", bg_ratio=`{r:.3}`"))
            .unwrap_or_default(),
        report.sharpness.blur_detected
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Ref | Offset (dx, dy) px | Scale | Raw PSNR | Raw SSIM | Raw ΔE (mean/p95) | Aligned PSNR | Aligned SSIM | Aligned ΔE (mean/p95) | Copy-Paste |"
    );
    let _ = writeln!(
        out,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"
    );
    for r in &report.references {
        let _ = writeln!(
            out,
            "| {} | ({:+.2}, {:+.2}) | {:.4} | {:.2} dB | {:.4} | {:.2} / {:.2} | {:.2} dB | {:.4} | {:.2} / {:.2} | {} |",
            r.label,
            r.alignment.dx_px,
            r.alignment.dy_px,
            r.alignment.scale,
            r.unaligned_psnr_db,
            r.unaligned_ssim_luma,
            r.unaligned_mean_delta_e,
            r.unaligned_p95_delta_e,
            r.aligned_psnr_db,
            r.aligned_ssim_luma,
            r.aligned_mean_delta_e,
            r.aligned_p95_delta_e,
            if r.copy_paste_match { "YES" } else { "no" }
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn compare_against_reference(
    ref_index: usize,
    label: &str,
    ref_img: &RgbImage,
    output: &RgbImage,
    cfg: &EditProbeConfig,
) -> Result<ReferenceComparison> {
    ref_img.validate()?;
    let out_matched = resize_rgb_if_needed(output, ref_img.width, ref_img.height)?;

    let unaligned_psnr = compute_psnr(ref_img, &out_matched)?;
    let unaligned_ssim = compute_ssim_luma(ref_img, &out_matched, DEFAULT_SSIM_WINDOW)?;
    let unaligned_ms = compute_ms_ssim_luma(ref_img, &out_matched, DEFAULT_SSIM_WINDOW)?;
    let (unaligned_mean_de, unaligned_p95_de) = compute_lab_delta_e_stats(ref_img, &out_matched)?;

    let alignment = estimate_global_alignment(ref_img, output, cfg)?;
    let (aligned_psnr, aligned_ssim, aligned_ms, aligned_mean_de, aligned_p95_de) =
        if alignment.applied {
            let warped =
                warp_output_to_source_grid(&out_matched, ref_img.width, ref_img.height, &alignment)?;
            let (crop_ref, crop_warped) =
                crop_valid_overlap_pair(ref_img, &warped, &alignment)?;
            let psnr = compute_psnr(&crop_ref, &crop_warped)?;
            let ssim = compute_ssim_luma(&crop_ref, &crop_warped, DEFAULT_SSIM_WINDOW)?;
            let ms = compute_ms_ssim_luma(&crop_ref, &crop_warped, DEFAULT_SSIM_WINDOW)?;
            let (m_de, p95_de) = compute_lab_delta_e_stats(&crop_ref, &crop_warped)?;
            (psnr, ssim, ms, m_de, p95_de)
        } else {
            (
                unaligned_psnr,
                unaligned_ssim,
                unaligned_ms,
                unaligned_mean_de,
                unaligned_p95_de,
            )
        };

    let best_ssim = unaligned_ssim.max(aligned_ssim);
    let best_mean_de = unaligned_mean_de.min(aligned_mean_de);
    let ssim_hit = best_ssim >= cfg.copy_paste_ssim_threshold;
    let de_hit = best_mean_de < cfg.copy_paste_delta_e_threshold;
    let copy_paste_match = ssim_hit || de_hit;
    let copy_paste_reason = if copy_paste_match {
        let mut parts = Vec::new();
        if ssim_hit {
            parts.push(format!(
                "SSIM={best_ssim:.4} >= {:.2}",
                cfg.copy_paste_ssim_threshold
            ));
        }
        if de_hit {
            parts.push(format!(
                "mean ΔE={best_mean_de:.2} < {:.2}",
                cfg.copy_paste_delta_e_threshold
            ));
        }
        Some(format!("{label}: {}", parts.join(", ")))
    } else {
        None
    };

    Ok(ReferenceComparison {
        ref_index,
        label: label.to_owned(),
        ref_width: ref_img.width,
        ref_height: ref_img.height,
        alignment,
        unaligned_psnr_db: round2(unaligned_psnr),
        unaligned_ssim_luma: round4(unaligned_ssim),
        unaligned_ms_ssim: round4(unaligned_ms),
        unaligned_mean_delta_e: round3(unaligned_mean_de),
        unaligned_p95_delta_e: round3(unaligned_p95_de),
        aligned_psnr_db: round2(aligned_psnr),
        aligned_ssim_luma: round4(aligned_ssim),
        aligned_ms_ssim: round4(aligned_ms),
        aligned_mean_delta_e: round3(aligned_mean_de),
        aligned_p95_delta_e: round3(aligned_p95_de),
        copy_paste_match,
        copy_paste_reason,
    })
}

fn compute_unchanged_region_stats(
    source: &RgbImage,
    output: &RgbImage,
    mask: Option<&RgbImage>,
    alignment: &AlignmentEstimate,
    delta_e_threshold: f64,
) -> Result<UnchangedRegionStats> {
    let w = source.width;
    let h = source.height;
    let out_matched = resize_rgb_if_needed(output, w, h)?;
    let out_aligned = warp_output_to_source_grid(&out_matched, w, h, alignment)?;
    let overlap = valid_overlap_rect(w, h, alignment);

    let mask_inside: Option<Vec<bool>> = match mask {
        Some(m) => {
            let m_resized = if m.width == w && m.height == h {
                m.clone()
            } else {
                let data = resize_bilinear_rgb8(
                    &m.data,
                    m.width,
                    m.height,
                    w,
                    h,
                    RoundingMode::HalfAwayFromZero,
                )?;
                RgbImage::new(w, h, data)?
            };
            let bits = m_resized
                .data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|px| {
                    let luma = (0.299 * f64::from(px[0])
                        + 0.587 * f64::from(px[1])
                        + 0.114 * f64::from(px[2]))
                        / 255.0;
                    luma >= 0.5
                })
                .collect();
            Some(bits)
        }
        None => None,
    };

    let mut out_des_aligned = Vec::new();
    let mut out_changed_aligned = 0usize;
    let mut out_de_sum_aligned = 0.0_f64;

    let mut out_pixels_unaligned = 0usize;
    let mut out_changed_unaligned = 0usize;
    let mut out_de_sum_unaligned = 0.0_f64;

    let mut in_pixels = 0usize;
    let mut in_changed = 0usize;
    let mut in_de_sum = 0.0_f64;

    let src_pxs = source.data.as_chunks::<3>().0;
    let unal_pxs = out_matched.data.as_chunks::<3>().0;
    let al_pxs = out_aligned.data.as_chunks::<3>().0;

    for y in 0..h {
        let y_in_overlap = (overlap.y..(overlap.y + overlap.height)).contains(&y);
        for x in 0..w {
            let idx = y * w + x;
            let is_inside_mask = mask_inside.as_ref().is_some_and(|bits| bits[idx]);
            let lab_src = srgb_u8_to_cie_lab(src_pxs[idx][0], src_pxs[idx][1], src_pxs[idx][2]);
            let lab_unal =
                srgb_u8_to_cie_lab(unal_pxs[idx][0], unal_pxs[idx][1], unal_pxs[idx][2]);
            let de_unal = cie76_delta_e(lab_src, lab_unal);

            if !is_inside_mask {
                out_pixels_unaligned += 1;
                out_de_sum_unaligned += de_unal;
                if de_unal > delta_e_threshold {
                    out_changed_unaligned += 1;
                }
            }

            if y_in_overlap && (overlap.x..(overlap.x + overlap.width)).contains(&x) {
                let lab_al = srgb_u8_to_cie_lab(al_pxs[idx][0], al_pxs[idx][1], al_pxs[idx][2]);
                let de_al = cie76_delta_e(lab_src, lab_al);
                if is_inside_mask {
                    in_pixels += 1;
                    in_de_sum += de_al;
                    if de_al > delta_e_threshold {
                        in_changed += 1;
                    }
                } else {
                    out_des_aligned.push(de_al);
                    out_de_sum_aligned += de_al;
                    if de_al > delta_e_threshold {
                        out_changed_aligned += 1;
                    }
                }
            }
        }
    }

    let out_count_al = out_des_aligned.len();
    let out_frac_al = if out_count_al > 0 {
        (out_changed_aligned as f64) / (out_count_al as f64)
    } else {
        0.0
    };
    let bg_mean_al = if out_count_al > 0 {
        out_de_sum_aligned / (out_count_al as f64)
    } else {
        0.0
    };
    let bg_p95_al = if out_count_al > 0 {
        percentile_f64(&mut out_des_aligned, 0.95)
    } else {
        0.0
    };

    let out_frac_unal = if out_pixels_unaligned > 0 {
        (out_changed_unaligned as f64) / (out_pixels_unaligned as f64)
    } else {
        0.0
    };
    let bg_mean_unal = if out_pixels_unaligned > 0 {
        out_de_sum_unaligned / (out_pixels_unaligned as f64)
    } else {
        0.0
    };

    let (inside_mask_pixels, inside_mask_fraction_changed, inside_mask_mean_delta_e) =
        if mask.is_some() {
            let frac = if in_pixels > 0 {
                (in_changed as f64) / (in_pixels as f64)
            } else {
                0.0
            };
            let mean = if in_pixels > 0 {
                in_de_sum / (in_pixels as f64)
            } else {
                0.0
            };
            (Some(in_pixels), Some(round4(frac)), Some(round3(mean)))
        } else {
            (None, None, None)
        };

    Ok(UnchangedRegionStats {
        mask_provided: mask.is_some(),
        delta_e_threshold: round2(delta_e_threshold),
        outside_mask_pixels: out_count_al,
        outside_mask_fraction_changed: round4(out_frac_al),
        outside_mask_fraction_changed_unaligned: round4(out_frac_unal),
        background_mean_delta_e: round3(bg_mean_al),
        background_p95_delta_e: round3(bg_p95_al),
        background_mean_delta_e_unaligned: round3(bg_mean_unal),
        inside_mask_pixels,
        inside_mask_fraction_changed,
        inside_mask_mean_delta_e,
    })
}

fn compute_sharpness_report(
    source: &RgbImage,
    output: &RgbImage,
    mask: Option<&RgbImage>,
    alignment: &AlignmentEstimate,
    blur_ratio_threshold: f64,
) -> Result<SharpnessReport> {
    let out_matched = resize_rgb_if_needed(output, source.width, source.height)?;
    let src_stats = compute_image_signal_stats(source)?;
    let out_stats = compute_image_signal_stats(&out_matched)?;
    let sharpness_ratio = if src_stats.laplacian_var > 1e-9 {
        out_stats.laplacian_var / src_stats.laplacian_var
    } else {
        1.0
    };

    let (outside_mask_sharpness_ratio, outside_mask_blur_detected) = if let Some(m) = mask {
        let w = source.width;
        let h = source.height;
        let out_aligned = warp_output_to_source_grid(&out_matched, w, h, alignment)?;
        let m_resized = if m.width == w && m.height == h {
            m.clone()
        } else {
            let data = resize_bilinear_rgb8(
                &m.data,
                m.width,
                m.height,
                w,
                h,
                RoundingMode::HalfAwayFromZero,
            )?;
            RgbImage::new(w, h, data)?
        };
        let mask_outside: Vec<bool> = m_resized
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|px| {
                let luma = (0.299 * f64::from(px[0])
                    + 0.587 * f64::from(px[1])
                    + 0.114 * f64::from(px[2]))
                    / 255.0;
                luma < 0.5
            })
            .collect();
        let src_luma = to_luma_plane(source);
        let out_luma = to_luma_plane(&out_aligned);
        let src_bg_var = masked_laplacian_var(&src_luma, &mask_outside, w, h);
        let out_bg_var = masked_laplacian_var(&out_luma, &mask_outside, w, h);
        match (src_bg_var, out_bg_var) {
            (Some(sv), Some(ov)) if sv > 1e-9 => {
                let ratio = ov / sv;
                let bg_blur =
                    sv >= MIN_SOURCE_LAPLACIAN_VAR_FOR_BLUR_CHECK && ratio < blur_ratio_threshold;
                (Some(round4(ratio)), bg_blur)
            }
            _ => (None, false),
        }
    } else {
        (None, false)
    };

    let global_blur = src_stats.laplacian_var >= MIN_SOURCE_LAPLACIAN_VAR_FOR_BLUR_CHECK
        && sharpness_ratio < blur_ratio_threshold;
    let blur_detected = global_blur || outside_mask_blur_detected;

    Ok(SharpnessReport {
        source_laplacian_var: src_stats.laplacian_var,
        output_laplacian_var: out_stats.laplacian_var,
        sharpness_ratio: round4(sharpness_ratio),
        outside_mask_sharpness_ratio,
        blur_detected,
    })
}

fn masked_laplacian_var(luma: &[f64], mask_keep: &[bool], w: usize, h: usize) -> Option<f64> {
    if w < 3 || h < 3 {
        return None;
    }
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if mask_keep[idx]
                && mask_keep[(y - 1) * w + x]
                && mask_keep[(y + 1) * w + x]
                && mask_keep[idx - 1]
                && mask_keep[idx + 1]
            {
                let lap = -4.0 * luma[idx]
                    + luma[(y - 1) * w + x]
                    + luma[(y + 1) * w + x]
                    + luma[idx - 1]
                    + luma[idx + 1];
                sum += lap;
                sum_sq += lap * lap;
                count += 1;
            }
        }
    }
    if count < 16 {
        return None;
    }
    let n = count as f64;
    let mean = sum / n;
    Some((sum_sq / n - mean * mean).max(0.0))
}

fn valid_overlap_rect(w: usize, h: usize, alignment: &AlignmentEstimate) -> CropRegion {
    if !alignment.applied || w == 0 || h == 0 {
        return CropRegion {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
    }
    let cx = ((w as f64) - 1.0) * 0.5;
    let cy = ((h as f64) - 1.0) * 0.5;
    let s = alignment.scale.max(0.1);
    let max_x = (w - 1) as f64;
    let max_y = (h - 1) as f64;
    // Invert `sx = cx + (x - cx) * s + dx_px` for `0 <= sx <= w - 1` (and likewise for `sy`).
    let x_lo_f = (((0.0 - cx - alignment.dx_px) / s) + cx).ceil();
    let x_hi_f = (((max_x - cx - alignment.dx_px) / s) + cx).floor();
    let y_lo_f = (((0.0 - cy - alignment.dy_px) / s) + cy).ceil();
    let y_hi_f = (((max_y - cy - alignment.dy_px) / s) + cy).floor();
    if x_hi_f >= x_lo_f && y_hi_f >= y_lo_f && x_hi_f >= 0.0 && y_hi_f >= 0.0 && x_lo_f <= max_x && y_lo_f <= max_y {
        let x_lo = x_lo_f.clamp(0.0, max_x) as usize;
        let x_hi = x_hi_f.clamp(0.0, max_x) as usize;
        let y_lo = y_lo_f.clamp(0.0, max_y) as usize;
        let y_hi = y_hi_f.clamp(0.0, max_y) as usize;
        if x_hi >= x_lo && y_hi >= y_lo {
            let cw = x_hi - x_lo + 1;
            let ch = y_hi - y_lo + 1;
            if cw >= 16 && ch >= 16 {
                return CropRegion {
                    x: x_lo,
                    y: y_lo,
                    width: cw,
                    height: ch,
                };
            }
        }
    }
    CropRegion {
        x: 0,
        y: 0,
        width: w,
        height: h,
    }
}

fn crop_valid_overlap_pair(
    a: &RgbImage,
    b: &RgbImage,
    alignment: &AlignmentEstimate,
) -> Result<(RgbImage, RgbImage)> {
    let region = valid_overlap_rect(a.width, a.height, alignment);
    if region.x == 0 && region.y == 0 && region.width == a.width && region.height == a.height {
        return Ok((a.clone(), b.clone()));
    }
    let ca = crop_rgb_u8(&a.data, a.width, a.height, region)?;
    let cb = crop_rgb_u8(&b.data, b.width, b.height, region)?;
    Ok((
        RgbImage::new(region.width, region.height, ca)?,
        RgbImage::new(region.width, region.height, cb)?,
    ))
}

fn eval_zncc_int_shift(
    src: &[f64],
    out: &[f64],
    w: usize,
    h: usize,
    dx: isize,
    dy: isize,
    stride: usize,
) -> f64 {
    let x_start = (-dx).max(0) as usize;
    let x_end = ((w as isize) - dx).clamp(0, w as isize) as usize;
    let y_start = (-dy).max(0) as usize;
    let y_end = ((h as isize) - dy).clamp(0, h as isize) as usize;
    if x_end <= x_start || y_end <= y_start {
        return -1.0;
    }
    let overlap_px = (x_end - x_start) * (y_end - y_start);
    if overlap_px * 2 < w * h {
        return -1.0;
    }

    let step = stride.max(1);
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut sum_aa = 0.0_f64;
    let mut sum_bb = 0.0_f64;
    let mut sum_ab = 0.0_f64;
    let mut n = 0usize;

    let mut y = y_start;
    while y < y_end {
        let sy = (y as isize + dy) as usize;
        let row_a = y * w;
        let row_b = sy * w;
        let mut x = x_start;
        while x < x_end {
            let sx = (x as isize + dx) as usize;
            let a = src[row_a + x];
            let b = out[row_b + sx];
            sum_a += a;
            sum_b += b;
            sum_aa += a * a;
            sum_bb += b * b;
            sum_ab += a * b;
            n += 1;
            x += step;
        }
        y += step;
    }
    finalize_zncc(sum_a, sum_b, sum_aa, sum_bb, sum_ab, n)
}

#[allow(clippy::too_many_arguments)]
fn eval_zncc_transform(
    src: &[f64],
    out: &[f64],
    w: usize,
    h: usize,
    scale: f64,
    dx: f64,
    dy: f64,
    stride: usize,
) -> f64 {
    if w == 0 || h == 0 {
        return -1.0;
    }
    let cx = ((w as f64) - 1.0) * 0.5;
    let cy = ((h as f64) - 1.0) * 0.5;
    let max_x = (w - 1) as f64;
    let max_y = (h - 1) as f64;
    let step = stride.max(1);

    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut sum_aa = 0.0_f64;
    let mut sum_bb = 0.0_f64;
    let mut sum_ab = 0.0_f64;
    let mut n = 0usize;
    let mut total_sampled = 0usize;

    let mut y = 0usize;
    while y < h {
        let oy = cy + ((y as f64) - cy) * scale + dy;
        let row_a = y * w;
        if (0.0..=max_y).contains(&oy) {
            let y0 = oy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let fy = oy - (y0 as f64);
            let wy0 = 1.0 - fy;
            let wy1 = fy;
            let row_b0 = y0 * w;
            let row_b1 = y1 * w;

            let mut x = 0usize;
            while x < w {
                total_sampled += 1;
                let ox = cx + ((x as f64) - cx) * scale + dx;
                if (0.0..=max_x).contains(&ox) {
                    let x0 = ox.floor() as usize;
                    let x1 = (x0 + 1).min(w - 1);
                    let fx = ox - (x0 as f64);
                    let wx0 = 1.0 - fx;
                    let wx1 = fx;
                    let b = wy0 * (wx0 * out[row_b0 + x0] + wx1 * out[row_b0 + x1])
                        + wy1 * (wx0 * out[row_b1 + x0] + wx1 * out[row_b1 + x1]);
                    let a = src[row_a + x];
                    sum_a += a;
                    sum_b += b;
                    sum_aa += a * a;
                    sum_bb += b * b;
                    sum_ab += a * b;
                    n += 1;
                }
                x += step;
            }
        } else {
            total_sampled += w.div_ceil(step);
        }
        y += step;
    }

    if total_sampled == 0 || n * 2 < total_sampled {
        return -1.0;
    }
    finalize_zncc(sum_a, sum_b, sum_aa, sum_bb, sum_ab, n)
}

#[inline]
fn finalize_zncc(
    sum_a: f64,
    sum_b: f64,
    sum_aa: f64,
    sum_bb: f64,
    sum_ab: f64,
    n: usize,
) -> f64 {
    if n < 16 {
        return -1.0;
    }
    let nf = n as f64;
    let ma = sum_a / nf;
    let mb = sum_b / nf;
    let va = (sum_aa / nf - ma * ma).max(0.0);
    let vb = (sum_bb / nf - mb * mb).max(0.0);
    let denom = (va * vb).sqrt();
    if denom < 1e-9 {
        return if (ma - mb).abs() < 1e-6 { 1.0 } else { 0.0 };
    }
    let cov = sum_ab / nf - ma * mb;
    (cov / denom).clamp(-1.0, 1.0)
}

#[inline]
fn parabolic_peak_offset(left: f64, center: f64, right: f64) -> f64 {
    let denom = left - 2.0 * center + right;
    if !denom.is_finite() || denom >= -1e-9 {
        return 0.0;
    }
    let delta = 0.5 * (left - right) / denom;
    if delta.is_finite() {
        delta.clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

fn to_luma_plane(img: &RgbImage) -> Vec<f64> {
    let mut luma = Vec::with_capacity(img.width * img.height);
    for px in img.data.as_chunks::<3>().0 {
        let r = f64::from(px[0]) / 255.0;
        let g = f64::from(px[1]) / 255.0;
        let b = f64::from(px[2]) / 255.0;
        luma.push(0.299 * r + 0.587 * g + 0.114 * b);
    }
    luma
}

fn fit_within_max_side(src_w: usize, src_h: usize, max_side: usize) -> (usize, usize) {
    let longest = src_w.max(src_h);
    if longest <= max_side {
        return (src_w, src_h);
    }
    let scale = (max_side as f64) / (longest as f64);
    let tw = ((src_w as f64) * scale).round().max(1.0) as usize;
    let th = ((src_h as f64) * scale).round().max(1.0) as usize;
    (tw.min(max_side), th.min(max_side))
}

fn resize_rgb_if_needed(img: &RgbImage, target_w: usize, target_h: usize) -> Result<RgbImage> {
    if img.width == target_w && img.height == target_h {
        return Ok(img.clone());
    }
    let data = resize_lanczos3_rgb8(
        &img.data,
        img.width,
        img.height,
        target_w,
        target_h,
        RoundingMode::HalfAwayFromZero,
    )?;
    Ok(RgbImage::new(target_w, target_h, data)?)
}

fn percentile_f64(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let idx = ((values.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    values[idx.min(values.len() - 1)]
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1_000.0).round() / 1_000.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
