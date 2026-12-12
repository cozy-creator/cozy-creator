//! Pure-Rust luminance/RGB SSIM, 5-scale MS-SSIM, PSNR, edge-preserving diff, no-reference signal
//! integrity checks, and the **Verbatim-Copy Collapse Detector**.
//!
//! Zero Python / OpenCV / external image crate dependencies — built strictly on `strassen-media`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::json;
use strassen_media::{RgbImage, RoundingMode, resize_lanczos3_rgb8};

use crate::manifest::{EvalLane, EvalTrack};
use crate::metrics::similarity::rgb_histogram_similarity;
use crate::metrics::{Metric, MetricCostClass, MetricInput, MetricOutput, MetricScope, MetricSpec};
use crate::{EvalError, Result};

/// Classic Wang et al. (2003) 5-scale MS-SSIM exponent weights.
const MS_SSIM_WEIGHTS: [f64; 5] = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];

/// Stability constants for 8-bit normalized `[0, 1]` SSIM (`K1 = 0.01`, `K2 = 0.03`).
const SSIM_C1: f64 = 0.01 * 0.01;
const SSIM_C2: f64 = 0.03 * 0.03;

/// Configuration thresholds for the Verbatim-Copy Collapse Detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopyPasteConfig {
    /// Canonical square comparison size (default `512`).
    pub compare_size: usize,
    /// Block size for windowed SSIM (default `8`).
    pub ssim_block: usize,
    /// Primary scene-change SSIM threshold above which verbatim copy is flagged (default `0.85`).
    pub scene_change_ssim_threshold: f64,
    /// Secondary scene-change rule: low L1 + moderately high SSIM (catches slight blur/color-shift
    /// copies like old `minimax-h3-image` / `fibo-2` failures).
    pub scene_change_tight_ssim: f64,
    pub scene_change_tight_l1: f64,
    /// Local edit unchanged rule: if SSIM >= this, L1 <= threshold, and changed pixels <= fraction,
    /// the model ignored the edit instruction altogether.
    pub local_edit_unchanged_ssim: f64,
    pub local_edit_unchanged_l1: f64,
    pub local_edit_unchanged_frac: f64,
    /// Pixel channel-mean L1 delta above which a pixel counts as "changed" (default `0.05`).
    pub changed_pixel_threshold: f64,
}

impl Default for CopyPasteConfig {
    fn default() -> Self {
        Self {
            compare_size: 512,
            ssim_block: 8,
            scene_change_ssim_threshold: 0.85,
            scene_change_tight_ssim: 0.72,
            scene_change_tight_l1: 0.06,
            local_edit_unchanged_ssim: 0.96,
            local_edit_unchanged_l1: 0.02,
            local_edit_unchanged_frac: 0.03,
            changed_pixel_threshold: 0.05,
        }
    }
}

/// Complete structural similarity and verbatim-copy analysis for a `(reference, output)` pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopyPasteReport {
    /// Rec.601 luminance windowed SSIM in `[-1.0, 1.0]`.
    pub ssim_luma: f64,
    /// Mean RGB channel windowed SSIM in `[-1.0, 1.0]`.
    pub ssim_rgb: f64,
    /// 5-scale luminance MS-SSIM in `[0.0, 1.0]`.
    pub ms_ssim: f64,
    /// Mean absolute RGB pixel difference in `[0.0, 1.0]`.
    pub norm_l1: f64,
    /// Mean squared RGB pixel difference in `[0.0, 1.0]`.
    pub mse: f64,
    /// Peak signal-to-noise ratio in dB (capped at `99.0` for identical frames).
    pub psnr_db: f64,
    /// Fraction of pixels whose mean RGB difference exceeds `changed_pixel_threshold`.
    pub frac_changed: f64,
    /// Normalized Sobel gradient difference in `[0.0, 1.0]` (0.0 = identical edges).
    pub edge_diff: f64,
    /// 32-bin RGB histogram cosine similarity in `[0.0, 1.0]`.
    pub hist_sim: f64,
    /// `true` when the output collapsed to copying the input reference instead of following the
    /// scene-change or edit prompt.
    pub verbatim_copy_suspected: bool,
    /// Human-readable trigger explanation when `verbatim_copy_suspected` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Reference-free per-image signal integrity & imaging statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageSignalStats {
    /// Mean Rec.601 luminance in `[0.0, 1.0]`.
    pub luma_mean: f64,
    /// Standard deviation of Rec.601 luminance in `[0.0, 1.0]`.
    pub luma_std: f64,
    /// Laplacian variance (high-frequency sharpness proxy).
    pub laplacian_var: f64,
    /// Mean RGB saturation (`max(R,G,B) - min(R,G,B)`) in `[0.0, 1.0]`.
    pub mean_saturation: f64,
    /// 64-bin luminance Shannon entropy in bits (`0.0` for constant frame, up to `6.0`).
    pub luma_entropy_bits: f64,
    /// `true` when the image is constant/blank/near-zero-contrast (NO SIGNAL, not a scoreable take).
    pub is_degenerate: bool,
}

fn to_luma_plane(img: &RgbImage) -> Vec<f64> {
    let n = img.width * img.height;
    let mut luma = Vec::with_capacity(n);
    for px in img.data.as_chunks::<3>().0 {
        let r = f64::from(px[0]) / 255.0;
        let g = f64::from(px[1]) / 255.0;
        let b = f64::from(px[2]) / 255.0;
        luma.push(0.299 * r + 0.587 * g + 0.114 * b);
    }
    luma
}

fn channel_plane(img: &RgbImage, ch: usize) -> Vec<f64> {
    let n = img.width * img.height;
    let mut plane = Vec::with_capacity(n);
    for px in img.data.as_chunks::<3>().0 {
        plane.push(f64::from(px[ch]) / 255.0);
    }
    plane
}

/// Compute block-windowed SSIM and contrast-structure (`cs`) components over two single-channel
/// `[0, 1]` planes of equal dimensions.
fn plane_ssim_and_cs(
    a: &[f64],
    b: &[f64],
    width: usize,
    height: usize,
    block: usize,
) -> (f64, f64) {
    let eff_block = block.max(1).min(width).min(height);
    let bx_count = (width / eff_block).max(1);
    let by_count = (height / eff_block).max(1);
    let inv_n = 1.0 / ((eff_block * eff_block) as f64);

    let mut ssim_sum = 0.0;
    let mut cs_sum = 0.0;
    let mut blocks = 0usize;

    for by in 0..by_count {
        let y0 = by * eff_block;
        for bx in 0..bx_count {
            let x0 = bx * eff_block;
            let mut sum_a = 0.0;
            let mut sum_b = 0.0;
            for dy in 0..eff_block {
                let row = (y0 + dy) * width + x0;
                for dx in 0..eff_block {
                    sum_a += a[row + dx];
                    sum_b += b[row + dx];
                }
            }
            let mu_a = sum_a * inv_n;
            let mu_b = sum_b * inv_n;

            let mut var_a = 0.0;
            let mut var_b = 0.0;
            let mut cov_ab = 0.0;
            for dy in 0..eff_block {
                let row = (y0 + dy) * width + x0;
                for dx in 0..eff_block {
                    let da = a[row + dx] - mu_a;
                    let db = b[row + dx] - mu_b;
                    var_a += da * da;
                    var_b += db * db;
                    cov_ab += da * db;
                }
            }
            var_a *= inv_n;
            var_b *= inv_n;
            cov_ab *= inv_n;

            let l_num = 2.0 * mu_a * mu_b + SSIM_C1;
            let l_den = (mu_a * mu_a + mu_b * mu_b + SSIM_C1).max(1e-12);
            let cs_num = 2.0 * cov_ab + SSIM_C2;
            let cs_den = (var_a + var_b + SSIM_C2).max(1e-12);
            let cs = cs_num / cs_den;
            let ssim = (l_num / l_den) * cs;

            ssim_sum += ssim;
            cs_sum += cs;
            blocks += 1;
        }
    }

    let denom = blocks.max(1) as f64;
    (
        (ssim_sum / denom).clamp(-1.0, 1.0),
        (cs_sum / denom).clamp(-1.0, 1.0),
    )
}

fn downsample_plane_2x(plane: &[f64], width: usize, height: usize) -> (Vec<f64>, usize, usize) {
    let nw = (width / 2).max(1);
    let nh = (height / 2).max(1);
    let mut out = Vec::with_capacity(nw * nh);
    for y in 0..nh {
        let sy0 = (y * 2).min(height - 1);
        let sy1 = (sy0 + 1).min(height - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(width - 1);
            let sx1 = (sx0 + 1).min(width - 1);
            let avg = 0.25
                * (plane[sy0 * width + sx0]
                    + plane[sy0 * width + sx1]
                    + plane[sy1 * width + sx0]
                    + plane[sy1 * width + sx1]);
            out.push(avg);
        }
    }
    (out, nw, nh)
}

fn ensure_matching_dimensions<'a>(
    a: &'a RgbImage,
    b: &'a RgbImage,
    target_size: Option<usize>,
) -> Result<(RgbImage, RgbImage)> {
    a.validate()?;
    b.validate()?;
    if let Some(sz) = target_size {
        let ra = resize_to_square(a, sz)?;
        let rb = resize_to_square(b, sz)?;
        return Ok((ra, rb));
    }
    if a.width == b.width && a.height == b.height {
        return Ok((a.clone(), b.clone()));
    }
    let resized_b = resize_lanczos3_rgb8(
        &b.data,
        b.width,
        b.height,
        a.width,
        a.height,
        RoundingMode::HalfAwayFromZero,
    )?;
    Ok((a.clone(), RgbImage::new(a.width, a.height, resized_b)?))
}

fn resize_to_square(img: &RgbImage, size: usize) -> Result<RgbImage> {
    if size == 0 {
        return Err(EvalError::Config("compare_size must be > 0".into()));
    }
    if img.width == size && img.height == size {
        return Ok(img.clone());
    }
    let data = resize_lanczos3_rgb8(
        &img.data,
        img.width,
        img.height,
        size,
        size,
        RoundingMode::HalfAwayFromZero,
    )?;
    Ok(RgbImage::new(size, size, data)?)
}

/// Compute windowed luminance SSIM in `[-1.0, 1.0]` between two RGB images.
pub fn compute_ssim_luma(a: &RgbImage, b: &RgbImage, block: usize) -> Result<f64> {
    let (ra, rb) = ensure_matching_dimensions(a, b, None)?;
    let la = to_luma_plane(&ra);
    let lb = to_luma_plane(&rb);
    let (ssim, _) = plane_ssim_and_cs(&la, &lb, ra.width, ra.height, block);
    Ok(ssim)
}

/// Compute mean 3-channel RGB windowed SSIM in `[-1.0, 1.0]` between two RGB images.
pub fn compute_ssim_rgb(a: &RgbImage, b: &RgbImage, block: usize) -> Result<f64> {
    let (ra, rb) = ensure_matching_dimensions(a, b, None)?;
    let mut sum = 0.0;
    for ch in 0..3 {
        let pa = channel_plane(&ra, ch);
        let pb = channel_plane(&rb, ch);
        let (s, _) = plane_ssim_and_cs(&pa, &pb, ra.width, ra.height, block);
        sum += s;
    }
    Ok(sum / 3.0)
}

/// Compute 5-scale luminance MS-SSIM in `[0.0, 1.0]` using Wang et al. (2003) scale weights.
pub fn compute_ms_ssim_luma(a: &RgbImage, b: &RgbImage, block: usize) -> Result<f64> {
    let (ra, rb) = ensure_matching_dimensions(a, b, None)?;
    let mut cur_a = to_luma_plane(&ra);
    let mut cur_b = to_luma_plane(&rb);
    let mut w = ra.width;
    let mut h = ra.height;

    let mut prod = 1.0_f64;
    for (idx, &weight) in MS_SSIM_WEIGHTS.iter().enumerate() {
        let (ssim, cs) = plane_ssim_and_cs(&cur_a, &cur_b, w, h, block);
        let term = if idx + 1 == MS_SSIM_WEIGHTS.len() {
            ssim.max(0.0)
        } else {
            cs.max(0.0)
        };
        prod *= term.powf(weight);
        if idx + 1 < MS_SSIM_WEIGHTS.len() && w >= 2 && h >= 2 {
            let (na, nw, nh) = downsample_plane_2x(&cur_a, w, h);
            let (nb, _, _) = downsample_plane_2x(&cur_b, w, h);
            cur_a = na;
            cur_b = nb;
            w = nw;
            h = nh;
        }
    }
    Ok(prod.clamp(0.0, 1.0))
}

/// Compute `(norm_l1, mse, psnr_db, frac_changed)` between two matched RGB images.
pub fn compute_psnr(a: &RgbImage, b: &RgbImage) -> Result<f64> {
    let (ra, rb) = ensure_matching_dimensions(a, b, None)?;
    let (_, _, psnr, _) = compute_pixel_diffs(&ra, &rb, 0.05);
    Ok(psnr)
}

fn compute_pixel_diffs(a: &RgbImage, b: &RgbImage, changed_thresh: f64) -> (f64, f64, f64, f64) {
    let n_pixels = (a.width * a.height).max(1);
    let mut l1_sum = 0.0;
    let mut sq_sum = 0.0;
    let mut changed = 0usize;

    for (pa, pb) in a
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .zip(b.data.as_chunks::<3>().0.iter())
    {
        let dr = (f64::from(pa[0]) - f64::from(pb[0])).abs() / 255.0;
        let dg = (f64::from(pa[1]) - f64::from(pb[1])).abs() / 255.0;
        let db = (f64::from(pa[2]) - f64::from(pb[2])).abs() / 255.0;
        let mean_d = (dr + dg + db) / 3.0;
        l1_sum += dr + dg + db;
        sq_sum += dr * dr + dg * dg + db * db;
        if mean_d > changed_thresh {
            changed += 1;
        }
    }

    let n_vals = (n_pixels * 3) as f64;
    let norm_l1 = l1_sum / n_vals;
    let mse = sq_sum / n_vals;
    let psnr_db = if mse < 1e-10 {
        99.0
    } else {
        (10.0 * (1.0 / mse).log10()).min(99.0)
    };
    let frac_changed = (changed as f64) / (n_pixels as f64);
    (norm_l1, mse, psnr_db, frac_changed)
}

/// Compute normalized Sobel edge-magnitude difference in `[0.0, 1.0]` between two images.
///
/// `0.0` indicates identical structural edges (strong verbatim-copy signal even under global
/// brightness/tint shifts); higher values indicate genuinely restructured scene geometry.
pub fn edge_preservation_diff(a: &RgbImage, b: &RgbImage) -> Result<f64> {
    let (ra, rb) = ensure_matching_dimensions(a, b, None)?;
    if ra.width < 3 || ra.height < 3 {
        return Ok(0.0);
    }
    let la = to_luma_plane(&ra);
    let lb = to_luma_plane(&rb);
    let w = ra.width;
    let h = ra.height;

    let mut diff_sum = 0.0;
    let mut energy_sum = 0.0;
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let ga = sobel_mag(&la, w, x, y);
            let gb = sobel_mag(&lb, w, x, y);
            diff_sum += (ga - gb).abs();
            energy_sum += ga + gb;
        }
    }
    if energy_sum < 1e-9 {
        Ok(0.0)
    } else {
        Ok((diff_sum / energy_sum).clamp(0.0, 1.0))
    }
}

#[inline]
fn sobel_mag(p: &[f64], w: usize, x: usize, y: usize) -> f64 {
    let tl = p[(y - 1) * w + (x - 1)];
    let tc = p[(y - 1) * w + x];
    let tr = p[(y - 1) * w + (x + 1)];
    let ml = p[y * w + (x - 1)];
    let mr = p[y * w + (x + 1)];
    let bl = p[(y + 1) * w + (x - 1)];
    let bc = p[(y + 1) * w + x];
    let br = p[(y + 1) * w + (x + 1)];
    let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
    let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
    gx.hypot(gy)
}

/// Run the full Verbatim-Copy Collapse Detector on a `(reference, output)` pair.
pub fn compute_copy_paste_report(
    reference: &RgbImage,
    output: &RgbImage,
    track: EvalTrack,
    expect_scene_change: bool,
    cfg: &CopyPasteConfig,
) -> Result<CopyPasteReport> {
    let (ra, rb) = ensure_matching_dimensions(reference, output, Some(cfg.compare_size))?;
    let ssim_luma = compute_ssim_luma(&ra, &rb, cfg.ssim_block)?;
    let ssim_rgb = compute_ssim_rgb(&ra, &rb, cfg.ssim_block)?;
    let ms_ssim = compute_ms_ssim_luma(&ra, &rb, cfg.ssim_block)?;
    let (norm_l1, mse, psnr_db, frac_changed) =
        compute_pixel_diffs(&ra, &rb, cfg.changed_pixel_threshold);
    let edge_diff = edge_preservation_diff(&ra, &rb)?;
    let hist_sim = rgb_histogram_similarity(&ra, &rb, 32);

    let mut verbatim_copy_suspected = false;
    let mut reason = None;

    if expect_scene_change {
        if ssim_luma >= cfg.scene_change_ssim_threshold {
            verbatim_copy_suspected = true;
            reason = Some(format!(
                "scene_change_verbatim_copy (ssim={ssim_luma:.3} >= {:.2}, edge_diff={edge_diff:.3})",
                cfg.scene_change_ssim_threshold
            ));
        } else if norm_l1 <= cfg.scene_change_tight_l1 && ssim_luma >= cfg.scene_change_tight_ssim {
            verbatim_copy_suspected = true;
            reason = Some(format!(
                "scene_change_near_copy (ssim={ssim_luma:.3}, l1={norm_l1:.3}, edge_diff={edge_diff:.3})"
            ));
        }
    } else if track == EvalTrack::ImageEdit
        && ssim_luma >= cfg.local_edit_unchanged_ssim
        && norm_l1 <= cfg.local_edit_unchanged_l1
        && frac_changed <= cfg.local_edit_unchanged_frac
    {
        verbatim_copy_suspected = true;
        reason = Some(format!(
            "edit_ignored_unchanged (ssim={ssim_luma:.3}, l1={norm_l1:.3}, changed={frac_changed:.3})"
        ));
    }

    Ok(CopyPasteReport {
        ssim_luma: round4(ssim_luma),
        ssim_rgb: round4(ssim_rgb),
        ms_ssim: round4(ms_ssim),
        norm_l1: round4(norm_l1),
        mse: round6(mse),
        psnr_db: round2(psnr_db),
        frac_changed: round4(frac_changed),
        edge_diff: round4(edge_diff),
        hist_sim: round4(hist_sim),
        verbatim_copy_suspected,
        reason,
    })
}

/// Compute reference-free signal integrity & imaging statistics for a single RGB image.
///
/// Catches degenerate blank/constant outputs (`luma_std < 1e-3 && laplacian_var < 1e-6`) upfront
/// so broken renders are classified `DEGENERATE` rather than ranked on arithmetic noise.
pub fn compute_image_signal_stats(img: &RgbImage) -> Result<ImageSignalStats> {
    img.validate()?;
    let n = (img.width * img.height).max(1);
    let luma = to_luma_plane(img);

    let luma_mean = luma.iter().sum::<f64>() / (n as f64);
    let luma_var = luma
        .iter()
        .map(|&v| {
            let d = v - luma_mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let luma_std = luma_var.sqrt();

    let mut sat_sum = 0.0;
    let mut hist = [0u64; 64];
    for (idx, px) in img.data.as_chunks::<3>().0.iter().enumerate() {
        let r = f64::from(px[0]) / 255.0;
        let g = f64::from(px[1]) / 255.0;
        let b = f64::from(px[2]) / 255.0;
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        sat_sum += max_c - min_c;
        let bin = ((luma[idx] * 64.0).floor() as usize).min(63);
        hist[bin] += 1;
    }
    let mean_saturation = sat_sum / (n as f64);

    let mut entropy = 0.0;
    for &count in &hist {
        if count > 0 {
            let p = (count as f64) / (n as f64);
            entropy -= p * p.log2();
        }
    }

    let laplacian_var = if img.width >= 3 && img.height >= 3 {
        let w = img.width;
        let h = img.height;
        let count = ((w - 2) * (h - 2)) as f64;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let lap = -4.0 * luma[y * w + x]
                    + luma[(y - 1) * w + x]
                    + luma[(y + 1) * w + x]
                    + luma[y * w + (x - 1)]
                    + luma[y * w + (x + 1)];
                sum += lap;
                sum_sq += lap * lap;
            }
        }
        let mean_lap = sum / count;
        (sum_sq / count - mean_lap * mean_lap).max(0.0)
    } else {
        0.0
    };

    let is_degenerate = luma_std < 1e-3 && laplacian_var < 1e-6;

    Ok(ImageSignalStats {
        luma_mean: round4(luma_mean),
        luma_std: round4(luma_std),
        laplacian_var: round6(laplacian_var),
        mean_saturation: round4(mean_saturation),
        luma_entropy_bits: round4(entropy),
        is_degenerate,
    })
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

// ---------------------------------------------------------------------------
// `Metric` trait implementations for `MetricRegistry`
// ---------------------------------------------------------------------------

/// Pixel-parity SSIM + MS-SSIM + PSNR metric.
///
/// Strictly admissible ONLY in [`EvalLane::PairedParity`] — refused in quality/trajectory lanes!
#[derive(Debug, Clone)]
pub struct SsimMetric {
    pub block: usize,
}

impl Default for SsimMetric {
    fn default() -> Self {
        Self { block: 8 }
    }
}

impl Metric for SsimMetric {
    fn spec(&self) -> MetricSpec {
        MetricSpec {
            name: "ssim_parity".to_owned(),
            impl_version: "cozy-eval/ssim-parity@1".to_owned(),
            cost_class: MetricCostClass::CheapDeterministic,
            scope: MetricScope::PairedReference,
            admissible_lanes: vec![EvalLane::PairedParity],
            description: "Luminance/RGB SSIM, 5-scale MS-SSIM, and PSNR for same-trajectory paired parity".to_owned(),
        }
    }

    fn evaluate(&self, input: &MetricInput<'_>) -> Result<Option<MetricOutput>> {
        let Some(reference) = input.reference else {
            return Ok(None);
        };
        let ssim_luma = compute_ssim_luma(reference, input.output, self.block)?;
        let ssim_rgb = compute_ssim_rgb(reference, input.output, self.block)?;
        let ms_ssim = compute_ms_ssim_luma(reference, input.output, self.block)?;
        let psnr_db = compute_psnr(reference, input.output)?;
        let mut details = BTreeMap::new();
        details.insert("ssim_luma".to_owned(), json!(round4(ssim_luma)));
        details.insert("ssim_rgb".to_owned(), json!(round4(ssim_rgb)));
        details.insert("ms_ssim".to_owned(), json!(round4(ms_ssim)));
        details.insert("psnr_db".to_owned(), json!(round2(psnr_db)));
        Ok(Some(MetricOutput {
            name: self.spec().name,
            impl_version: self.spec().impl_version,
            value: round4(ssim_luma),
            details,
            flags: Vec::new(),
        }))
    }
}

/// Verbatim-copy collapse guard metric admissible across `QualityBenchmark` & `TrainingTrajectory`.
#[derive(Debug, Clone, Default)]
pub struct VerbatimCopyMetric {
    pub config: CopyPasteConfig,
}

impl Metric for VerbatimCopyMetric {
    fn spec(&self) -> MetricSpec {
        MetricSpec {
            name: "verbatim_copy".to_owned(),
            impl_version: "cozy-eval/verbatim-copy@1".to_owned(),
            cost_class: MetricCostClass::CheapDeterministic,
            scope: MetricScope::PairedReference,
            admissible_lanes: vec![EvalLane::QualityBenchmark, EvalLane::TrainingTrajectory],
            description: "Detects reference-copy collapse on scene-change and ignored-edit prompts".to_owned(),
        }
    }

    fn evaluate(&self, input: &MetricInput<'_>) -> Result<Option<MetricOutput>> {
        let Some(reference) = input.reference else {
            return Ok(None);
        };
        let report = compute_copy_paste_report(
            reference,
            input.output,
            input.item.track,
            input.item.expect_scene_change,
            &self.config,
        )?;
        let mut details = BTreeMap::new();
        details.insert("ssim_luma".to_owned(), json!(report.ssim_luma));
        details.insert("ms_ssim".to_owned(), json!(report.ms_ssim));
        details.insert("norm_l1".to_owned(), json!(report.norm_l1));
        details.insert("edge_diff".to_owned(), json!(report.edge_diff));
        details.insert("frac_changed".to_owned(), json!(report.frac_changed));
        details.insert(
            "verbatim_copy_suspected".to_owned(),
            json!(report.verbatim_copy_suspected),
        );
        if let Some(ref reason) = report.reason {
            details.insert("reason".to_owned(), json!(reason));
        }
        let flags = if report.verbatim_copy_suspected {
            vec!["verbatim_copy".to_owned()]
        } else {
            Vec::new()
        };
        Ok(Some(MetricOutput {
            name: self.spec().name,
            impl_version: self.spec().impl_version,
            value: if report.verbatim_copy_suspected {
                1.0
            } else {
                0.0
            },
            details,
            flags,
        }))
    }
}

/// Reference-free image signal integrity metric admissible in all lanes.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageSignalMetric;

impl Metric for ImageSignalMetric {
    fn spec(&self) -> MetricSpec {
        MetricSpec {
            name: "image_signal".to_owned(),
            impl_version: "cozy-eval/image-signal@1".to_owned(),
            cost_class: MetricCostClass::CheapDeterministic,
            scope: MetricScope::PerItem,
            admissible_lanes: vec![
                EvalLane::PairedParity,
                EvalLane::QualityBenchmark,
                EvalLane::TrainingTrajectory,
            ],
            description: "No-reference sharpness, contrast, entropy, and blank/degenerate output check".to_owned(),
        }
    }

    fn evaluate(&self, input: &MetricInput<'_>) -> Result<Option<MetricOutput>> {
        let stats = compute_image_signal_stats(input.output)?;
        let mut details = BTreeMap::new();
        details.insert("luma_mean".to_owned(), json!(stats.luma_mean));
        details.insert("luma_std".to_owned(), json!(stats.luma_std));
        details.insert("laplacian_var".to_owned(), json!(stats.laplacian_var));
        details.insert("mean_saturation".to_owned(), json!(stats.mean_saturation));
        details.insert("luma_entropy_bits".to_owned(), json!(stats.luma_entropy_bits));
        details.insert("is_degenerate".to_owned(), json!(stats.is_degenerate));
        let flags = if stats.is_degenerate {
            vec!["degenerate_output".to_owned()]
        } else {
            Vec::new()
        };
        Ok(Some(MetricOutput {
            name: self.spec().name,
            impl_version: self.spec().impl_version,
            value: stats.luma_std,
            details,
            flags,
        }))
    }
}
