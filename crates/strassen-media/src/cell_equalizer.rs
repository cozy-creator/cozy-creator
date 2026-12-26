//! Removes the 16 px cell-period texture pattern from MiniMax-H3 ViT VAE decoded pixels.
//!
//! Pure-Rust port of `packages/minimax-h3/minimax_h3/cell_texture.py` (`cr-669`):
//! - Measures two cell-period traces directly on the decode's own `[0, 1]` float canvas (where
//!   cell period is exact and phase is zero) every `_MEASURE_EVERY = 4` frames into stateful
//!   running totals so pieces never pulse across temporal window joins:
//!   1. A fixed additive grey tile scaling with the square of local high-pass texture magnitude;
//!   2. Row/column cell-edge high-pass attenuation (`5–15%` lower fine texture on cell borders).
//! - Subtracts the measured grey tile and multiplies the high-pass component flat with zero
//!   blurring. Non-finite frames pass through untouched for downstream integrity checks.

#![forbid(unsafe_code)]

use rayon::prelude::*;

use crate::{MediaError, Result};

/// Separable Gaussian sigma (px) defining the high-pass band (`x - blur(x)`).
pub const CELL_EQUALIZER_SIGMA: f32 = 1.2;
/// Separable Gaussian half-width radius (px; 9-tap kernel `-4..=4`).
pub const CELL_EQUALIZER_RADIUS: usize = 4;
/// Rec.709 luma weights matching `cell_texture.py`.
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// Measure every 4th frame of each decoded piece into running totals.
pub const CELL_EQUALIZER_MEASURE_EVERY: usize = 4;
/// Clamp outlier high-pass magnitudes to `4.0 * mean(|high|)` during measurement.
pub const CELL_EQUALIZER_OUTLIER: f32 = 4.0;
/// Bounds on multiplicative high-pass equalization gain.
pub const CELL_EQUALIZER_GAIN_BOUNDS: (f32, f32) = (0.75, 1.33);
/// Cap on per-cell local texture magnitude (`12 / 255`) so hard edges never over-scale the tile.
pub const CELL_EQUALIZER_MOST_TEXTURE: f32 = 12.0 / 255.0;

/// Stateful per-decode 2D cell-period equalizer over `[1, 3, T, H, W]` float pieces in `[0, 1]`.
#[derive(Debug, Clone)]
pub struct CellEqualizer {
    period: usize,
    energy: Vec<f64>,
    tile: Vec<f64>,
    weight: Vec<f64>,
}

impl CellEqualizer {
    /// Create a fresh equalizer for a decoder with spatial cell period `period` (e.g. `16`).
    pub fn new(period: usize) -> Self {
        let len = period.saturating_mul(period);
        Self {
            period,
            energy: vec![0.0; len],
            tile: vec![0.0; len],
            weight: vec![0.0; len],
        }
    }

    #[inline]
    pub const fn period(&self) -> usize {
        self.period
    }

    /// Equalize a contiguous NCTHW (`[1, 3, frames, height, width]`) `[0, 1]` float piece in place.
    ///
    /// Pieces containing any non-finite value, or whose spatial dimensions are not positive
    /// multiples of `period`, pass through untouched.
    pub fn equalize_ncthw_01_in_place(
        &mut self,
        ncthw_01: &mut [f32],
        frames: usize,
        height: usize,
        width: usize,
    ) {
        let p = self.period;
        if p == 0
            || frames == 0
            || height < p
            || width < p
            || !height.is_multiple_of(p)
            || !width.is_multiple_of(p)
        {
            return;
        }
        let hw = height * width;
        let thw = frames * hw;
        if ncthw_01.len() != 3 * thw || !ncthw_01.iter().all(|v| v.is_finite()) {
            return;
        }

        let kernel = gaussian_kernel_9();
        let (y_plan, x_plan) = (
            bilinear_upsample_plan(height / p, height),
            bilinear_upsample_plan(width / p, width),
        );

        // 1. Measure every 4th frame of this piece into running accumulators.
        {
            let (r_all, gb) = ncthw_01.split_at(thw);
            let (g_all, b_all) = gb.split_at(thw);
            let mut tmp = vec![0.0_f32; hw];
            let mut blur_r = vec![0.0_f32; hw];
            let mut blur_g = vec![0.0_f32; hw];
            let mut blur_b = vec![0.0_f32; hw];
            let mut high_luma = vec![0.0_f32; hw];
            let mut mag = vec![0.0_f32; hw];
            let mut cell_means = vec![0.0_f32; (height / p) * (width / p)];
            let mut local = vec![0.0_f32; hw];

            for t in (0..frames).step_by(CELL_EQUALIZER_MEASURE_EVERY) {
                let off = t * hw;
                let (rf, gf, bf) = (
                    &r_all[off..off + hw],
                    &g_all[off..off + hw],
                    &b_all[off..off + hw],
                );
                blur_plane_reflect(rf, height, width, &kernel, &mut tmp, &mut blur_r);
                blur_plane_reflect(gf, height, width, &kernel, &mut tmp, &mut blur_g);
                blur_plane_reflect(bf, height, width, &kernel, &mut tmp, &mut blur_b);
                let mut mag_sum = 0.0_f64;
                for i in 0..hw {
                    let h = (rf[i] - blur_r[i]) * LUMA[0]
                        + (gf[i] - blur_g[i]) * LUMA[1]
                        + (bf[i] - blur_b[i]) * LUMA[2];
                    high_luma[i] = h;
                    let a = h.abs();
                    mag[i] = a;
                    mag_sum += f64::from(a);
                }
                let limit = CELL_EQUALIZER_OUTLIER * ((mag_sum / (hw as f64)) as f32);
                compute_local_texture(
                    &mag,
                    height,
                    width,
                    p,
                    &y_plan,
                    &x_plan,
                    &mut cell_means,
                    &mut local,
                );
                self.measure_frame(&high_luma, &mag, &local, limit, height, width);
            }
        }

        // 2. Build `(tile, gain)` period tables from cumulative running totals.
        let (tile_tbl, gain_tbl) = self.build_tables();

        // 3. Equalize every frame in this piece in place (parallel across frames).
        let (r_all, gb) = ncthw_01.split_at_mut(thw);
        let (g_all, b_all) = gb.split_at_mut(thw);
        r_all
            .par_chunks_mut(hw)
            .zip(g_all.par_chunks_mut(hw))
            .zip(b_all.par_chunks_mut(hw))
            .for_each(|((rf, gf), bf)| {
                let mut tmp = vec![0.0_f32; hw];
                let mut blur_r = vec![0.0_f32; hw];
                let mut blur_g = vec![0.0_f32; hw];
                let mut blur_b = vec![0.0_f32; hw];
                let mut high_luma_abs = vec![0.0_f32; hw];
                let mut cell_means = vec![0.0_f32; (height / p) * (width / p)];
                let mut local = vec![0.0_f32; hw];

                blur_plane_reflect(rf, height, width, &kernel, &mut tmp, &mut blur_r);
                blur_plane_reflect(gf, height, width, &kernel, &mut tmp, &mut blur_g);
                blur_plane_reflect(bf, height, width, &kernel, &mut tmp, &mut blur_b);

                for i in 0..hw {
                    let hr = rf[i] - blur_r[i];
                    let hg = gf[i] - blur_g[i];
                    let hb = bf[i] - blur_b[i];
                    blur_r[i] = hr;
                    blur_g[i] = hg;
                    blur_b[i] = hb;
                    high_luma_abs[i] = (hr * LUMA[0] + hg * LUMA[1] + hb * LUMA[2]).abs();
                }

                compute_local_texture(
                    &high_luma_abs,
                    height,
                    width,
                    p,
                    &y_plan,
                    &x_plan,
                    &mut cell_means,
                    &mut local,
                );

                for y in 0..height {
                    let py_off = (y % p) * p;
                    let row_off = y * width;
                    for x in 0..width {
                        let i = row_off + x;
                        let cell_idx = py_off + (x % p);
                        let g_m1 = gain_tbl[cell_idx] - 1.0;
                        let loc = local[i];
                        let t_sub = (loc * loc) * tile_tbl[cell_idx];
                        rf[i] += blur_r[i] * g_m1 - t_sub;
                        gf[i] += blur_g[i] * g_m1 - t_sub;
                        bf[i] += blur_b[i] * g_m1 - t_sub;
                    }
                }
            });
    }

    /// Current `[period * period]` `(tile, gain)` tables derived from running totals.
    pub fn tables(&self) -> (Vec<f32>, Vec<f32>) {
        self.build_tables()
    }

    fn measure_frame(
        &mut self,
        high_luma: &[f32],
        mag: &[f32],
        local: &[f32],
        limit: f32,
        height: usize,
        width: usize,
    ) {
        let p = self.period;
        let gh = height / p;
        let gw = width / p;
        let inv_cells = 1.0 / ((gh * gw) as f64);

        let mut e_acc = vec![0.0_f64; p * p];
        let mut t_acc = vec![0.0_f64; p * p];
        let mut w_acc = vec![0.0_f64; p * p];

        for y in 0..height {
            let py_off = (y % p) * p;
            let row_off = y * width;
            for x in 0..width {
                let i = row_off + x;
                let idx = py_off + (x % p);
                let sq = f64::from(local[i]) * f64::from(local[i]);
                let clamped_mag = f64::from(mag[i].min(limit));
                let clamped_high = f64::from(high_luma[i].clamp(-limit, limit));
                e_acc[idx] += clamped_mag;
                t_acc[idx] += clamped_high * sq;
                w_acc[idx] += sq * sq;
            }
        }

        for idx in 0..(p * p) {
            self.energy[idx] += e_acc[idx] * inv_cells;
            self.tile[idx] += t_acc[idx] * inv_cells;
            self.weight[idx] += w_acc[idx] * inv_cells;
        }
    }

    fn build_tables(&self) -> (Vec<f32>, Vec<f32>) {
        let p = self.period;
        let mut rows = vec![0.0_f64; p];
        let mut cols = vec![0.0_f64; p];
        let inv_p = 1.0 / (p as f64);

        for py in 0..p {
            let mut sum = 0.0_f64;
            for px in 0..p {
                sum += self.energy[py * p + px];
            }
            rows[py] = (sum * inv_p).max(1e-6);
        }
        for px in 0..p {
            let mut sum = 0.0_f64;
            for py in 0..p {
                sum += self.energy[py * p + px];
            }
            cols[px] = (sum * inv_p).max(1e-6);
        }

        let row_mean = rows.iter().sum::<f64>() * inv_p;
        let col_mean = cols.iter().sum::<f64>() * inv_p;

        let mut gain = vec![1.0_f32; p * p];
        let mut tile = vec![0.0_f32; p * p];
        let mut tile_sum = 0.0_f64;
        for py in 0..p {
            let rg = row_mean / rows[py];
            for px in 0..p {
                let idx = py * p + px;
                let g = (rg * (col_mean / cols[px])) as f32;
                gain[idx] = g.clamp(CELL_EQUALIZER_GAIN_BOUNDS.0, CELL_EQUALIZER_GAIN_BOUNDS.1);
                let tv = self.tile[idx] / self.weight[idx].max(1e-12);
                tile[idx] = tv as f32;
                tile_sum += tv;
            }
        }
        let tile_mean = (tile_sum / ((p * p) as f64)) as f32;
        for v in &mut tile {
            *v -= tile_mean;
        }
        (tile, gain)
    }
}

/// Denormalize contiguous `[1, 3, T, H, W]` `f32` pixels (`v * std + mean`), apply stateful
/// [`CellEqualizer`] on the unclamped `[0, 1]` float canvas, then clamp and round to packed
/// `[T, H, W, 3]` `RGB8`.
pub fn denormalize_ncthw_to_rgb8_frames_equalized(
    ncthw: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
    equalizer: &mut CellEqualizer,
) -> Result<Vec<u8>> {
    for (&m, &s) in pixel_mean.iter().zip(pixel_std.iter()) {
        if !m.is_finite() || !s.is_finite() || s <= 0.0 {
            return Err(MediaError::Config(format!(
                "denormalize_ncthw_to_rgb8_frames_equalized requires finite mean and positive std, got mean={pixel_mean:?} std={pixel_std:?}"
            )));
        }
    }
    let thw = frames
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| MediaError::Geometry("pixel frame dimensions overflow".into()))?;
    let expected = thw
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("pixel buffer size overflow".into()))?;
    if ncthw.len() != expected {
        return Err(MediaError::Geometry(format!(
            "NCTHW pixel buffer len {} != expected {} (3x{frames}x{height}x{width})",
            ncthw.len(),
            expected
        )));
    }
    if expected == 0 {
        return Ok(Vec::new());
    }

    let mut ncthw_01 = vec![0.0_f32; expected];
    ncthw_01
        .par_chunks_mut(thw)
        .enumerate()
        .for_each(|(c, dst)| {
            let src = &ncthw[c * thw..(c + 1) * thw];
            let m = pixel_mean[c];
            let s = pixel_std[c];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = v * s + m;
            }
        });

    equalizer.equalize_ncthw_01_in_place(&mut ncthw_01, frames, height, width);

    let hw = height * width;
    let (r_p, g_p, b_p) = (
        &ncthw_01[0..thw],
        &ncthw_01[thw..2 * thw],
        &ncthw_01[2 * thw..3 * thw],
    );
    let mut out = vec![0u8; expected];
    out.par_chunks_mut(hw * 3).enumerate().for_each(|(t, frame_out)| {
        let t_off = t * hw;
        for p in 0..hw {
            let (idx, dst) = (t_off + p, p * 3);
            frame_out[dst] = (r_p[idx].clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
            frame_out[dst + 1] =
                (g_p[idx].clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
            frame_out[dst + 2] =
                (b_p[idx].clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    });
    Ok(out)
}

fn gaussian_kernel_9() -> [f32; 2 * CELL_EQUALIZER_RADIUS + 1] {
    let mut k = [0.0_f64; 2 * CELL_EQUALIZER_RADIUS + 1];
    let inv_two_sigma2 = -0.5 / (f64::from(CELL_EQUALIZER_SIGMA) * f64::from(CELL_EQUALIZER_SIGMA));
    let mut sum = 0.0_f64;
    for (idx, slot) in k.iter_mut().enumerate() {
        let d = (idx as isize - CELL_EQUALIZER_RADIUS as isize) as f64;
        let w = (d * d * inv_two_sigma2).exp();
        *slot = w;
        sum += w;
    }
    let mut out = [0.0_f32; 2 * CELL_EQUALIZER_RADIUS + 1];
    for (dst, &v) in out.iter_mut().zip(k.iter()) {
        *dst = (v / sum) as f32;
    }
    out
}

/// Exact PyTorch `F.pad(..., mode="reflect")` 1D index reflection (boundary sample not repeated).
#[inline]
fn reflect_idx(mut i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let max = (len - 1) as isize;
    while i < 0 || i > max {
        if i < 0 {
            i = -i;
        }
        if i > max {
            i = 2 * max - i;
        }
    }
    i as usize
}

/// Separable 9-tap Gaussian blur (`sigma = 1.2, radius = 4`) with reflect edge padding.
fn blur_plane_reflect(
    src: &[f32],
    height: usize,
    width: usize,
    kernel: &[f32; 9],
    tmp: &mut [f32],
    dst: &mut [f32],
) {
    let r = CELL_EQUALIZER_RADIUS as isize;
    // Pass 1: vertical blur (`src -> tmp`) matching PyTorch's `(size, 1)` conv2d.
    for y in 0..height {
        let row_out = &mut tmp[y * width..(y + 1) * width];
        let mut r_rows = [0usize; 9];
        for (k_i, slot) in r_rows.iter_mut().enumerate() {
            *slot = reflect_idx(y as isize + (k_i as isize - r), height) * width;
        }
        for x in 0..width {
            let mut acc = 0.0_f32;
            for k_i in 0..9 {
                acc += src[r_rows[k_i] + x] * kernel[k_i];
            }
            row_out[x] = acc;
        }
    }
    // Pass 2: horizontal blur (`tmp -> dst`) matching PyTorch's `(1, size)` conv2d.
    for y in 0..height {
        let row_in = &tmp[y * width..(y + 1) * width];
        let row_out = &mut dst[y * width..(y + 1) * width];
        let r_usize = CELL_EQUALIZER_RADIUS;
        let interior_end = width.saturating_sub(r_usize);
        for x in 0..width.min(r_usize) {
            let mut acc = 0.0_f32;
            for k_i in 0..9 {
                let sx = reflect_idx(x as isize + (k_i as isize - r), width);
                acc += row_in[sx] * kernel[k_i];
            }
            row_out[x] = acc;
        }
        for x in r_usize..interior_end {
            let base = x - r_usize;
            let mut acc = 0.0_f32;
            for k_i in 0..9 {
                acc += row_in[base + k_i] * kernel[k_i];
            }
            row_out[x] = acc;
        }
        for x in interior_end.max(r_usize)..width {
            let mut acc = 0.0_f32;
            for k_i in 0..9 {
                let sx = reflect_idx(x as isize + (k_i as isize - r), width);
                acc += row_in[sx] * kernel[k_i];
            }
            row_out[x] = acc;
        }
    }
}

/// Exact PyTorch `F.interpolate(..., mode="bilinear", align_corners=False)` 1D axis plan.
fn bilinear_upsample_plan(in_len: usize, out_len: usize) -> Vec<(usize, usize, f32)> {
    let scale = (in_len as f64) / (out_len as f64);
    (0..out_len)
        .map(|o| {
            let src = ((o as f64) + 0.5) * scale - 0.5;
            if src <= 0.0 || in_len <= 1 {
                (0, 0, 0.0)
            } else if src >= (in_len - 1) as f64 {
                (in_len - 1, in_len - 1, 0.0)
            } else {
                let lo = src.floor() as usize;
                let hi = (lo + 1).min(in_len - 1);
                (lo, hi, (src - lo as f64) as f32)
            }
        })
        .collect()
}

/// `F.avg_pool2d(magnitude, period).clamp_max(MOST_TEXTURE)` bilinearly upsampled back to `(H, W)`.
#[allow(clippy::too_many_arguments)]
fn compute_local_texture(
    magnitude: &[f32],
    height: usize,
    width: usize,
    period: usize,
    y_plan: &[(usize, usize, f32)],
    x_plan: &[(usize, usize, f32)],
    cell_means: &mut [f32],
    out: &mut [f32],
) {
    let gh = height / period;
    let gw = width / period;
    let inv_area = 1.0 / ((period * period) as f64);

    for cy in 0..gh {
        for cx in 0..gw {
            let mut sum = 0.0_f64;
            let y0 = cy * period;
            let x0 = cx * period;
            for dy in 0..period {
                let row_off = (y0 + dy) * width + x0;
                for dx in 0..period {
                    sum += f64::from(magnitude[row_off + dx]);
                }
            }
            cell_means[cy * gw + cx] = ((sum * inv_area) as f32).min(CELL_EQUALIZER_MOST_TEXTURE);
        }
    }

    for (y, &(y0, y1, wy)) in y_plan.iter().enumerate() {
        let w_top = 1.0 - wy;
        let r0 = &cell_means[y0 * gw..(y0 + 1) * gw];
        let r1 = &cell_means[y1 * gw..(y1 + 1) * gw];
        let dst_row = &mut out[y * width..(y + 1) * width];
        for (x, &(x0, x1, wx)) in x_plan.iter().enumerate() {
            let w_left = 1.0 - wx;
            let top = r0[x0] * w_left + r0[x1] * wx;
            let bot = r1[x0] * w_left + r1[x1] * wx;
            dst_row[x] = top * w_top + bot * wy;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_highpass_luma(
        ncthw_01: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        t: usize,
    ) -> Vec<f32> {
        let hw = height * width;
        let thw = frames * hw;
        let kernel = gaussian_kernel_9();
        let mut tmp = vec![0.0_f32; hw];
        let mut br = vec![0.0_f32; hw];
        let mut bg = vec![0.0_f32; hw];
        let mut bb = vec![0.0_f32; hw];
        let off = t * hw;
        let rf = &ncthw_01[off..off + hw];
        let gf = &ncthw_01[thw + off..thw + off + hw];
        let bf = &ncthw_01[2 * thw + off..2 * thw + off + hw];
        blur_plane_reflect(rf, height, width, &kernel, &mut tmp, &mut br);
        blur_plane_reflect(gf, height, width, &kernel, &mut tmp, &mut bg);
        blur_plane_reflect(bf, height, width, &kernel, &mut tmp, &mut bb);
        (0..hw)
            .map(|i| {
                (rf[i] - br[i]) * LUMA[0] + (gf[i] - bg[i]) * LUMA[1] + (bf[i] - bb[i]) * LUMA[2]
            })
            .collect()
    }

    fn cell_profile_metrics(
        ncthw_01: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        period: usize,
    ) -> (f32, f32) {
        let high = synthetic_highpass_luma(ncthw_01, frames, height, width, 0);
        let gh = height / period;
        let gw = width / period;
        let n_cells = (gh * gw) as f32;
        let mut tile_mean = vec![0.0_f32; period * period];
        let mut edge_e = 0.0_f64;
        let mut edge_n = 0usize;
        let mut mid_e = 0.0_f64;
        let mut mid_n = 0usize;
        for y in 0..height {
            let py = y % period;
            for x in 0..width {
                let px = x % period;
                let h = high[y * width + x];
                tile_mean[py * period + px] += h / n_cells;
                if py == 0 || py == period - 1 || px == 0 || px == period - 1 {
                    edge_e += f64::from(h.abs());
                    edge_n += 1;
                } else {
                    mid_e += f64::from(h.abs());
                    mid_n += 1;
                }
            }
        }
        let mu = tile_mean.iter().sum::<f32>() / (tile_mean.len() as f32);
        let tile_rms = (tile_mean
            .iter()
            .map(|&v| {
                let d = v - mu;
                d * d
            })
            .sum::<f32>()
            / (tile_mean.len() as f32))
            .sqrt();
        let edge_to_mid = ((edge_e / edge_n as f64) / (mid_e / mid_n as f64)) as f32;
        (tile_rms, edge_to_mid)
    }

    #[test]
    fn cell_equalizer_16_removes_synthetic_tile_and_edge_attenuation_without_blurring_real_edges() {
        let p = 16usize;
        let (frames, height, width) = (1usize, 256usize, 256usize);
        let hw = height * width;
        let thw = frames * hw;

        // Clean textured 256x256 canvas with:
        // - fine deterministic high-frequency texture across all 16x16 cells,
        // - a sharp real circular step edge (`r = 60`, jump `+0.30`) whose tangents span all
        //   angles without phase-aliasing onto a single 16 px column, proving real edges are
        //   NOT blurred.
        let mut clean = vec![0.0_f32; 3 * thw];
        let mut rng: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_signed = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.12
        };
        for t in 0..frames {
            for y in 0..height {
                let dy = y as isize - 128;
                for x in 0..width {
                    let dx = x as isize - 128;
                    let base = if dx * dx + dy * dy < 60 * 60 { 0.65_f32 } else { 0.35_f32 };
                    let tex = next_signed();
                    for c in 0..3 {
                        let c_bias = (c as f32 - 1.0) * 0.03;
                        clean[(c * frames + t) * hw + y * width + x] = base + c_bias + tex;
                    }
                }
            }
        }

        // Inject synthetic H3 ViT 16x16 artifacts matching the real decoder's two traces:
        // 1. 10% high-pass attenuation along cell borders (`py in {0, 15}` or `px in {0, 15}`);
        // 2. Fixed zero-mean high-pass 16x16 periodic grey tile scaled by `local_texture^2`.
        let kernel = gaussian_kernel_9();
        let (y_plan, x_plan) = (
            bilinear_upsample_plan(height / p, height),
            bilinear_upsample_plan(width / p, width),
        );
        let mut raw_tile = vec![0.0_f32; p * p];
        for py in 0..p {
            for px in 0..p {
                raw_tile[py * p + px] = if (py + px) % 2 == 0 { 10.0_f32 } else { -10.0_f32 };
            }
        }
        let mut tiled_pattern = vec![0.0_f32; hw];
        for y in 0..height {
            for x in 0..width {
                tiled_pattern[y * width + x] = raw_tile[(y % p) * p + (x % p)];
            }
        }
        let mut tmp_p = vec![0.0_f32; hw];
        let mut blur_p = vec![0.0_f32; hw];
        blur_plane_reflect(&tiled_pattern, height, width, &kernel, &mut tmp_p, &mut blur_p);
        let mut artifact_tile = vec![0.0_f32; p * p];
        for py in 0..p {
            for px in 0..p {
                let y = p + py;
                let x = p + px;
                artifact_tile[py * p + px] = tiled_pattern[y * width + x] - blur_p[y * width + x];
            }
        }
        let tile_avg = artifact_tile.iter().sum::<f32>() / ((p * p) as f32);
        for v in &mut artifact_tile {
            *v -= tile_avg;
        }

        let mut corrupted = clean.clone();
        let mut tmp = vec![0.0_f32; hw];
        let mut blur = vec![0.0_f32; hw];
        let mut cell_means = vec![0.0_f32; (height / p) * (width / p)];
        let mut local = vec![0.0_f32; hw];
        for t in 0..frames {
            let high_luma = synthetic_highpass_luma(&clean, frames, height, width, t);
            let mag: Vec<f32> = high_luma.iter().map(|v| v.abs()).collect();
            compute_local_texture(
                &mag,
                height,
                width,
                p,
                &y_plan,
                &x_plan,
                &mut cell_means,
                &mut local,
            );
            for c in 0..3 {
                let off = (c * frames + t) * hw;
                let plane = &mut corrupted[off..off + hw];
                blur_plane_reflect(plane, height, width, &kernel, &mut tmp, &mut blur);
                for y in 0..height {
                    let py = y % p;
                    for x in 0..width {
                        let px = x % p;
                        let i = y * width + x;
                        let high = plane[i] - blur[i];
                        let atten = if py == 0 || py == p - 1 || px == 0 || px == p - 1 {
                            0.90_f32
                        } else {
                            1.0_f32
                        };
                        let loc2 = local[i] * local[i];
                        plane[i] = blur[i] + high * atten + loc2 * artifact_tile[py * p + px];
                    }
                }
            }
        }

        let (tile_rms_before, edge_ratio_before) =
            cell_profile_metrics(&corrupted, frames, height, width, p);
        let pixel_tile_rms = |buf: &[f32]| -> f32 {
            let n_cells = ((height / p) * (width / p)) as f32;
            let mut acc = vec![0.0_f32; p * p];
            for y in 0..height {
                let py = y % p;
                for x in 0..width {
                    let px = x % p;
                    let i = y * width + x;
                    acc[py * p + px] += (buf[i] - clean[i]) / n_cells;
                }
            }
            let mu = acc.iter().sum::<f32>() / (acc.len() as f32);
            (acc.iter().map(|&v| (v - mu) * (v - mu)).sum::<f32>() / (acc.len() as f32)).sqrt()
        };
        let pix_tile_before = pixel_tile_rms(&corrupted);
        let edge_step = |buf: &[f32]| -> f32 {
            let mut sum = 0.0_f32;
            let mut count = 0usize;
            for y in (128 - 50)..(128 + 50) {
                let dy = (y as isize - 128) as f64;
                let dx = (60.0_f64 * 60.0 - dy * dy).sqrt() as usize;
                let x = 128 + dx;
                sum += buf[y * width + (x - 1)] - buf[y * width + (x + 1)];
                count += 1;
            }
            sum / (count as f32)
        };
        let real_edge_clean = edge_step(&clean);
        let real_edge_before = edge_step(&corrupted);

        let mut eq = CellEqualizer::new(p);
        eq.equalize_ncthw_01_in_place(&mut corrupted, frames, height, width);

        let (tile_rms_after, edge_ratio_after) =
            cell_profile_metrics(&corrupted, frames, height, width, p);
        let pix_tile_after = pixel_tile_rms(&corrupted);
        let real_edge_after = edge_step(&corrupted);

        assert!(
            tile_rms_before > 0.005 && pix_tile_before > 0.005,
            "synthetic 16x16 grey tile should be clearly measurable before equalization (hp={tile_rms_before}, pix={pix_tile_before})"
        );
        assert!(
            tile_rms_after < tile_rms_before * 0.20 && pix_tile_after < pix_tile_before * 0.40,
            "CellEqualizer(16) must remove synthetic 16x16 tile: hp {tile_rms_before:.6}->{tile_rms_after:.6}, pix {pix_tile_before:.6}->{pix_tile_after:.6}"
        );
        assert!(
            (edge_ratio_after - 1.0).abs() < (edge_ratio_before - 1.0).abs() * 0.35,
            "CellEqualizer(16) must flatten 10% cell-edge attenuation: before={edge_ratio_before:.4}, after={edge_ratio_after:.4}"
        );
        // Real sharp circle edge (`0.30` jump) must NOT be blurred!
        assert!(
            real_edge_after >= real_edge_before * 0.97 && (real_edge_after - real_edge_clean).abs() < 0.02,
            "CellEqualizer(16) must not blur real edges: clean={real_edge_clean:.4}, before={real_edge_before:.4}, after={real_edge_after:.4}"
        );
    }

    #[test]
    fn cell_equalizer_passes_through_non_finite_and_accumulates_across_pieces() {
        let mut eq = CellEqualizer::new(16);
        let mut bad = vec![0.5_f32; 3 * 1 * 16 * 16];
        bad[7] = f32::NAN;
        let orig = bad.clone();
        eq.equalize_ncthw_01_in_place(&mut bad, 1, 16, 16);
        assert!(bad[7].is_nan());
        assert_eq!(&bad[..7], &orig[..7]);
        assert_eq!(&bad[8..], &orig[8..]);

        // Multi-piece accumulation preserves running totals across pieces without resetting.
        let mut piece1 = vec![0.4_f32; 3 * 4 * 32 * 32];
        for (i, v) in piece1.iter_mut().enumerate() {
            *v += ((i as f32) * 0.37).sin() * 0.05;
        }
        let mut piece2 = piece1.clone();
        let mut eq_stream = CellEqualizer::new(16);
        eq_stream.equalize_ncthw_01_in_place(&mut piece1, 4, 32, 32);
        let energy_after_1: f64 = eq_stream.energy.iter().sum();
        assert!(energy_after_1 > 0.0);
        eq_stream.equalize_ncthw_01_in_place(&mut piece2, 4, 32, 32);
        let energy_after_2: f64 = eq_stream.energy.iter().sum();
        assert!(
            (energy_after_2 - 2.0 * energy_after_1).abs() < 1e-6 * energy_after_1,
            "running accumulators must sum monotonically across pieces: {energy_after_1} -> {energy_after_2}"
        );
    }
}
