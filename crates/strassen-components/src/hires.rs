//! Shared native high-resolution (2–4 MP) hires-fix & tiled MultiDiffusion primitives for Cozy's
//! Rust rectified-flow image pipelines (e.g. Fibo 2.0 and HunyuanImage 3.0):
//! - **Inverse-shift Pass-2 sub-schedules** ([`inverse_exp_shift_schedule`],
//!   [`inverse_rational_shift_schedule`]): guarantee exact step count and smooth spacing in shifted
//!   time even at high resolution shifts (`mu` / `shift`).
//! - **NTK-by-parts 2D RoPE frequency ramp** ([`ntk_by_parts_ramp`],
//!   [`ntk_by_parts_scaled_omega`], [`ntk_by_parts_effective_pos`]): keeps high-frequency local
//!   bands intact while smoothly interpolating low-frequency global bands across resolution scale.
//! - **HiFlow-Lite low-frequency velocity anchoring & HF acceleration** ([`hiflow_anchor_weight`],
//!   [`hiflow_guide_velocity_host_f32`]): pure FP32 host-side bilinear low-pass guidance that runs
//!   identically on CPU, CUDA, and Metal.
//! - **Tiled MultiDiffusion helpers** ([`compute_tile_ranges`],
//!   [`raised_cosine_tile_weight_1d`]): deterministic overlapping tile spans with C1-smooth
//!   raised-cosine partition-of-unity blending weights.

use std::f64::consts::{PI, TAU};

use strassen_media::tiling::compute_tile_ranges as media_compute_tile_ranges;

use strassen::diffusion::{exponential_time_shift, rational_time_shift};

// ============================================================================
// 1. Inverse-Shift Pass-2 Sub-Schedules
// ============================================================================

/// Build a Pass-2 exponential-shift sigma schedule of exact length `steps.max(1) + 1` starting at
/// `t_start` and ending at `0.0`.
///
/// Maps `t_start` through the exact inverse of [`exponential_time_shift`]:
/// `u_start = t_start / (exp(mu) * (1 - t_start) + t_start)`, linearly spaces
/// `u_i = u_start * (1 - i / steps)` for `i = 0..=steps`, and maps each `u_i` back through
/// `exponential_time_shift(mu, u_i)` so exact step count is preserved even at high `mu`.
pub fn inverse_exp_shift_schedule(t_start: f64, mu: f64, steps: usize) -> Vec<f64> {
    let n = steps.max(1);
    let t0 = if t_start.is_finite() {
        t_start.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let e_mu_raw = mu.exp();
    let (eff_mu, e_mu) = if mu.is_finite() && e_mu_raw.is_finite() && e_mu_raw > 0.0 {
        (mu, e_mu_raw)
    } else {
        (0.0, 1.0)
    };
    let denom = e_mu * (1.0 - t0) + t0;
    let u_start = if denom > 0.0 && denom.is_finite() {
        (t0 / denom).clamp(0.0, 1.0)
    } else {
        t0
    };

    let mut sigmas = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let s = if i == 0 {
            t0
        } else if i == n {
            0.0
        } else {
            let u_i = u_start * (1.0 - (i as f64) / (n as f64));
            exponential_time_shift(eff_mu, u_i).clamp(0.0, t0)
        };
        sigmas.push(s);
    }
    sigmas
}

/// Build a Pass-2 rational-shift sigma schedule of exact length `steps.max(1) + 1` starting at
/// `t_start` and ending at `0.0`.
///
/// Maps `t_start` through the exact inverse of [`rational_time_shift`]:
/// `u_start = t_start / (shift * (1 - t_start) + t_start)`, linearly spaces
/// `u_i = u_start * (1 - i / steps)` for `i = 0..=steps`, and maps each `u_i` back through
/// `rational_time_shift(shift, u_i)` so exact step count is preserved even at high `shift`.
pub fn inverse_rational_shift_schedule(t_start: f64, shift: f64, steps: usize) -> Vec<f64> {
    let n = steps.max(1);
    let t0 = if t_start.is_finite() {
        t_start.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let eff_shift = if shift.is_finite() && shift > 0.0 {
        shift
    } else {
        1.0
    };
    let denom = eff_shift * (1.0 - t0) + t0;
    let u_start = if denom > 0.0 && denom.is_finite() {
        (t0 / denom).clamp(0.0, 1.0)
    } else {
        t0
    };

    let mut sigmas = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let s = if i == 0 {
            t0
        } else if i == n {
            0.0
        } else {
            let u_i = u_start * (1.0 - (i as f64) / (n as f64));
            rational_time_shift(eff_shift, u_i).clamp(0.0, t0)
        };
        sigmas.push(s);
    }
    sigmas
}

// ============================================================================
// 2. NTK-by-Parts 2D RoPE Frequency Ramp
// ============================================================================

/// NTK-by-parts (YaRN) frequency-band ramp factor `gamma` in `[0.0, 1.0]`.
///
/// Given angular frequency `omega`, wavelength is `lambda = 2 * pi / omega` and
/// `gamma = clamp((base_len / lambda - alpha) / (beta - alpha), 0, 1)`:
/// - `gamma = 0.0` (low-frequency band): full linear position interpolation (`omega / scale`).
/// - `gamma = 1.0` (high-frequency band): preserves native frequency `omega`.
#[inline]
pub fn ntk_by_parts_ramp(base_len: f64, omega: f64, alpha: f64, beta: f64) -> f64 {
    if !omega.is_finite() || omega <= 0.0 || !base_len.is_finite() || base_len <= 0.0 {
        return 0.0;
    }
    let lambda = TAU / omega;
    let rotations = base_len / lambda;
    let span = beta - alpha;
    if !span.is_finite() || span <= 0.0 {
        return if rotations >= beta { 1.0 } else { 0.0 };
    }
    ((rotations - alpha) / span).clamp(0.0, 1.0)
}

/// NTK-by-parts scaled angular frequency for a 2D RoPE band.
///
/// Returns `omega` unchanged when `scale <= 1.0`; otherwise blends linearly between the
/// interpolated frequency `omega / scale` and native `omega` using [`ntk_by_parts_ramp`]:
/// `(1 - gamma) * (omega / scale) + gamma * omega`.
#[inline]
pub fn ntk_by_parts_scaled_omega(
    omega: f64,
    scale: f64,
    base_len: f64,
    alpha: f64,
    beta: f64,
) -> f64 {
    if !scale.is_finite() || scale <= 1.0 {
        return omega;
    }
    let gamma = ntk_by_parts_ramp(base_len, omega, alpha, beta);
    (1.0 - gamma) * (omega / scale) + gamma * omega
}

/// NTK-by-parts effective coordinate for anchored 2D RoPE tables (e.g. HunyuanImage 3.0) where the
/// base angular frequencies `omega` stay fixed and coordinates are scaled per band.
///
/// Returns `pos` unchanged when `scale <= 1.0`; otherwise returns
/// `pos * ((1 - gamma) / scale + gamma)`, satisfying
/// `effective_pos * omega == pos * ntk_by_parts_scaled_omega(...)`.
#[inline]
pub fn ntk_by_parts_effective_pos(
    pos: f64,
    omega: f64,
    scale: f64,
    base_len: f64,
    alpha: f64,
    beta: f64,
) -> f64 {
    if !scale.is_finite() || scale <= 1.0 {
        return pos;
    }
    let gamma = ntk_by_parts_ramp(base_len, omega, alpha, beta);
    pos * ((1.0 - gamma) / scale + gamma)
}

// ============================================================================
// 3. HiFlow-Lite Low-Frequency Velocity Anchor & HF Acceleration
// ============================================================================

/// Cosine-decayed HiFlow-Lite anchor weight from `lambda0` at `t_start` down to `0.0` at `t_end`
/// (returning `0.0` for all `t <= t_end`).
#[inline]
pub fn hiflow_anchor_weight(t: f64, t_start: f64, t_end: f64, lambda0: f64) -> f64 {
    if !t.is_finite()
        || !t_start.is_finite()
        || !t_end.is_finite()
        || !lambda0.is_finite()
        || lambda0 <= 0.0
        || t_start <= t_end
        || t <= t_end
    {
        return 0.0;
    }
    if t >= t_start {
        return lambda0;
    }
    let progress = (t_start - t) / (t_start - t_end);
    lambda0 * 0.5 * (1.0 + (PI * progress).cos())
}

fn bilinear_axis_weights(src_len: usize, dst_len: usize) -> Vec<(usize, usize, f32)> {
    debug_assert!(src_len > 0 && dst_len > 0);
    let max_idx = (src_len - 1) as f32;
    let scale = (src_len as f32) / (dst_len as f32);
    let mut weights = Vec::with_capacity(dst_len);
    for d in 0..dst_len {
        let src_pos = ((d as f32 + 0.5) * scale - 0.5).clamp(0.0, max_idx);
        let i0 = src_pos.floor() as usize;
        let i1 = (i0 + 1).min(src_len - 1);
        let frac = src_pos - (i0 as f32);
        weights.push((i0, i1, frac));
    }
    weights
}

fn bilinear_resample_2d(
    src: &[f32],
    src_w: usize,
    y_weights: &[(usize, usize, f32)],
    x_weights: &[(usize, usize, f32)],
    dst: &mut [f32],
) {
    let dst_w = x_weights.len();
    for (dy, &(y0, y1, fy)) in y_weights.iter().enumerate() {
        let row0 = &src[y0 * src_w..(y0 + 1) * src_w];
        let row1 = &src[y1 * src_w..(y1 + 1) * src_w];
        let out_row = &mut dst[dy * dst_w..(dy + 1) * dst_w];
        let wy0 = 1.0 - fy;
        for (dx, &(x0, x1, fx)) in x_weights.iter().enumerate() {
            let wx0 = 1.0 - fx;
            let v0 = row0[x0] * wx0 + row0[x1] * fx;
            let v1 = row1[x0] * wx0 + row1[x1] * fx;
            out_row[dx] = v0 * wy0 + v1 * fy;
        }
    }
}

/// Apply HiFlow-Lite low-frequency velocity anchoring and high-frequency detail acceleration on
/// host FP32 `[channels, height, width]` CHW latents.
///
/// Computes:
/// - `v_anchor = (z_t - z_0_up) / t` (disabled cleanly when `t <= 1e-6`),
/// - `LP(x) = up_bilinear(down_bilinear(x, max(H/2, 1), max(W/2, 1)), H, W)`,
/// - `v_out = v_hi + lambda * LP(v_anchor - v_hi) + beta_hf * (v_hi - LP(v_hi))`.
#[allow(clippy::too_many_arguments)]
pub fn hiflow_guide_velocity_host_f32(
    v_hi: &[f32],
    z_t: &[f32],
    z_0_up: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    t: f64,
    lambda: f64,
    beta_hf: f64,
) -> Vec<f32> {
    let hw = height
        .checked_mul(width)
        .expect("hiflow_guide_velocity_host_f32: height * width overflow");
    let n = channels
        .checked_mul(hw)
        .expect("hiflow_guide_velocity_host_f32: channels * height * width overflow");
    assert_eq!(
        v_hi.len(),
        n,
        "hiflow_guide_velocity_host_f32: v_hi len {} != expected {n}",
        v_hi.len()
    );
    assert_eq!(
        z_t.len(),
        n,
        "hiflow_guide_velocity_host_f32: z_t len {} != expected {n}",
        z_t.len()
    );
    assert_eq!(
        z_0_up.len(),
        n,
        "hiflow_guide_velocity_host_f32: z_0_up len {} != expected {n}",
        z_0_up.len()
    );

    let eff_lambda = if t.is_finite() && t > 1e-6 && lambda.is_finite() {
        lambda as f32
    } else {
        0.0
    };
    let eff_beta = if beta_hf.is_finite() {
        beta_hf as f32
    } else {
        0.0
    };
    if n == 0 || (eff_lambda == 0.0 && eff_beta == 0.0) {
        return v_hi.to_vec();
    }

    let low_h = (height / 2).max(1);
    let low_w = (width / 2).max(1);
    let down_y = bilinear_axis_weights(height, low_h);
    let down_x = bilinear_axis_weights(width, low_w);
    let up_y = bilinear_axis_weights(low_h, height);
    let up_x = bilinear_axis_weights(low_w, width);

    let mut out = Vec::with_capacity(n);
    let mut diff_plane = vec![0.0_f32; hw];
    let mut low_plane = vec![0.0_f32; low_h * low_w];
    let mut lp_diff = vec![0.0_f32; hw];
    let mut lp_v_hi = vec![0.0_f32; hw];

    for c in 0..channels {
        let off = c * hw;
        let v_plane = &v_hi[off..off + hw];
        if eff_lambda != 0.0 {
            let zt_plane = &z_t[off..off + hw];
            let z0_plane = &z_0_up[off..off + hw];
            for i in 0..hw {
                let v_anchor = ((f64::from(zt_plane[i]) - f64::from(z0_plane[i])) / t) as f32;
                diff_plane[i] = v_anchor - v_plane[i];
            }
            bilinear_resample_2d(&diff_plane, width, &down_y, &down_x, &mut low_plane);
            bilinear_resample_2d(&low_plane, low_w, &up_y, &up_x, &mut lp_diff);
        }
        if eff_beta != 0.0 {
            bilinear_resample_2d(v_plane, width, &down_y, &down_x, &mut low_plane);
            bilinear_resample_2d(&low_plane, low_w, &up_y, &up_x, &mut lp_v_hi);
        }

        for i in 0..hw {
            let mut val = v_plane[i];
            if eff_lambda != 0.0 {
                val += eff_lambda * lp_diff[i];
            }
            if eff_beta != 0.0 {
                val += eff_beta * (v_plane[i] - lp_v_hi[i]);
            }
            out.push(val);
        }
    }

    out
}

// ============================================================================
// 4. Tiled MultiDiffusion Helpers
// ============================================================================

/// Compute deterministic 1D tile spans `(start, end)` covering `0..total` cleanly.
///
/// Returns `vec![(0, total)]` when `total <= tile_size` (and an empty `Vec` when `total == 0`).
/// When `total > tile_size`, steps by `tile_size - overlap` (clamping `overlap` strictly below
/// `tile_size`) with the final tile aligned flush to `total`.
pub fn compute_tile_ranges(total: usize, tile_size: usize, overlap: usize) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    if tile_size == 0 || total <= tile_size {
        return vec![(0, total)];
    }
    let eff_overlap = overlap.min(tile_size.saturating_sub(1));
    media_compute_tile_ranges(total, tile_size, eff_overlap)
}

/// Compute 1D raised-cosine blending weights of length `len` for tiled MultiDiffusion / VAE seam
/// blending:
/// - `1.0` on outer image borders (`overlap == 0`) and tile interior,
/// - `0.5 * (1 - cos(pi * (d + 0.5) / overlap))` on internal overlapping borders.
///
/// Weights are strictly in `(0.0, 1.0]` (never zero) and complementary overlapping tile ramps sum
/// identically to `1.0` across their overlap with C1-smooth seam transitions.
pub fn raised_cosine_tile_weight_1d(
    len: usize,
    overlap_start: usize,
    overlap_end: usize,
) -> Vec<f32> {
    let mut weights = vec![1.0_f32; len];
    if overlap_start > 0 {
        let ov = overlap_start.min(len);
        let ov_f = overlap_start as f64;
        for (d, slot) in weights.iter_mut().take(ov).enumerate() {
            let ramp = 0.5 * (1.0 - (PI * (d as f64 + 0.5) / ov_f).cos());
            *slot = slot.min(ramp as f32);
        }
    }
    if overlap_end > 0 {
        let ov = overlap_end.min(len);
        let ov_f = overlap_end as f64;
        for d in 0..ov {
            let idx = len - 1 - d;
            let ramp = 0.5 * (1.0 - (PI * (d as f64 + 0.5) / ov_f).cos());
            weights[idx] = weights[idx].min(ramp as f32);
        }
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_shift_schedules_exact_endpoints_and_monotonicity() {
        // Exponential shift: even at very high mu (e.g. 4 MP FLUX.2 / Fibo 2.0 mu=3.0), exact
        // step count, exact endpoints, and strict monotonicity are preserved.
        for &(t_start, mu, steps) in &[
            (0.45, 0.5, 8usize),
            (0.45, 3.0, 12),
            (0.65, 2.2, 20),
            (1.0, 1.15, 10),
        ] {
            let sigmas = inverse_exp_shift_schedule(t_start, mu, steps);
            assert_eq!(sigmas.len(), steps + 1);
            assert_eq!(sigmas[0], t_start);
            assert_eq!(sigmas[steps], 0.0);
            for w in sigmas.windows(2) {
                assert!(
                    w[0] > w[1],
                    "inverse_exp_shift_schedule not strictly decreasing: {} <= {} (mu={mu})",
                    w[0],
                    w[1]
                );
            }
        }

        // Rational shift: exact endpoints & strict monotonicity across low and high shift (e.g.
        // HunyuanImage 3.0 shift=5.0, FLUX.3 alpha=16.0).
        for &(t_start, shift, steps) in &[
            (0.45, 1.0, 8usize),
            (0.45, 5.0, 12),
            (0.55, 16.0, 16),
            (1.0, 3.0, 10),
        ] {
            let sigmas = inverse_rational_shift_schedule(t_start, shift, steps);
            assert_eq!(sigmas.len(), steps + 1);
            assert_eq!(sigmas[0], t_start);
            assert_eq!(sigmas[steps], 0.0);
            for w in sigmas.windows(2) {
                assert!(
                    w[0] > w[1],
                    "inverse_rational_shift_schedule not strictly decreasing: {} <= {} (shift={shift})",
                    w[0],
                    w[1]
                );
            }
        }

        // shift == 1.0 reduces to exact linear schedule from t_start down to 0.0.
        let linear = inverse_rational_shift_schedule(0.6, 1.0, 6);
        for (i, &s) in linear.iter().enumerate() {
            let expected = 0.6 * (1.0 - (i as f64) / 6.0);
            assert!(
                (s - expected).abs() < 1e-12,
                "idx={i}: got={s} exp={expected}"
            );
        }
    }

    #[test]
    fn inverse_shift_schedules_edge_cases_fallback_cleanly() {
        // Non-positive or non-finite shift falls back to unshifted linear (eff_shift = 1.0).
        for bad_shift in [0.0, -2.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let sigmas = inverse_rational_shift_schedule(0.6, bad_shift, 6);
            assert_eq!(sigmas.len(), 7);
            assert!(sigmas.iter().all(|v| v.is_finite()));
            for (i, &s) in sigmas.iter().enumerate() {
                let expected = 0.6 * (1.0 - (i as f64) / 6.0);
                assert!(
                    (s - expected).abs() < 1e-12,
                    "bad_shift={bad_shift} idx={i}: got={s} exp={expected}"
                );
            }
        }

        // Non-finite or overflow/underflow mu falls back to unshifted linear (eff_mu = 0.0).
        for bad_mu in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 720.0, -800.0] {
            let sigmas = inverse_exp_shift_schedule(0.6, bad_mu, 6);
            assert_eq!(sigmas.len(), 7);
            assert!(sigmas.iter().all(|v| v.is_finite()));
            for (i, &s) in sigmas.iter().enumerate() {
                let expected = 0.6 * (1.0 - (i as f64) / 6.0);
                assert!(
                    (s - expected).abs() < 1e-12,
                    "bad_mu={bad_mu} idx={i}: got={s} exp={expected}"
                );
            }
        }

        // steps == 0 clamps to 1 step -> [t_start, 0.0].
        assert_eq!(inverse_exp_shift_schedule(0.45, 2.0, 0), vec![0.45, 0.0]);
        assert_eq!(
            inverse_rational_shift_schedule(0.45, 5.0, 0),
            vec![0.45, 0.0]
        );

        // t_start == 0.0 produces exact all-zero schedule without NaN/Inf.
        assert_eq!(inverse_exp_shift_schedule(0.0, 3.0, 4), vec![0.0; 5]);
        assert_eq!(inverse_rational_shift_schedule(0.0, 5.0, 4), vec![0.0; 5]);
    }

    #[test]
    fn ntk_by_parts_identity_at_unit_scale_and_band_separation_at_2x() {
        let base_len = 64.0;
        let alpha = 1.0;
        let beta = 32.0;

        // Standard RoPE frequency spectrum from high (omega = 1.0) down to low (omega = 1e-4).
        let omegas: Vec<f64> = (0..16)
            .map(|i| 10_000.0_f64.powf(-(i as f64) / 16.0))
            .collect();

        // At scale <= 1.0, both scaled_omega and effective_pos are exact identities.
        for &omega in &omegas {
            assert_eq!(
                ntk_by_parts_scaled_omega(omega, 1.0, base_len, alpha, beta),
                omega
            );
            assert_eq!(
                ntk_by_parts_scaled_omega(omega, 0.75, base_len, alpha, beta),
                omega
            );
            assert_eq!(
                ntk_by_parts_effective_pos(17.5, omega, 1.0, base_len, alpha, beta),
                17.5
            );
        }

        // At scale == 2.0:
        // - Very high frequency (base_len / lambda >= beta): gamma == 1.0 -> omega unchanged.
        // - Very low frequency (base_len / lambda <= alpha): gamma == 0.0 -> omega / 2.0.
        // - Monotonic transition across frequency bands, and pos * scaled_omega == eff_pos * omega.
        let omega_hi = 4.0; // lambda = pi/2, base_len/lambda = 128/pi ~= 40.7 >= 32 -> gamma = 1
        let omega_lo = 0.01; // lambda = 200*pi, base_len/lambda ~= 0.10 <= 1 -> gamma = 0
        let omega_mid = 0.5; // base_len/lambda = 32/pi ~= 10.18 in (1, 32) -> 0 < gamma < 1
        assert_eq!(ntk_by_parts_ramp(base_len, omega_hi, alpha, beta), 1.0);
        assert_eq!(ntk_by_parts_ramp(base_len, omega_lo, alpha, beta), 0.0);
        let gamma_mid = ntk_by_parts_ramp(base_len, omega_mid, alpha, beta);
        assert!(gamma_mid > 0.0 && gamma_mid < 1.0, "gamma_mid={gamma_mid}");

        assert!(
            (ntk_by_parts_scaled_omega(omega_hi, 2.0, base_len, alpha, beta) - omega_hi).abs()
                < 1e-12
        );
        assert!(
            (ntk_by_parts_scaled_omega(omega_lo, 2.0, base_len, alpha, beta) - omega_lo * 0.5)
                .abs()
                < 1e-12
        );
        let scaled_mid = ntk_by_parts_scaled_omega(omega_mid, 2.0, base_len, alpha, beta);
        assert!(scaled_mid > omega_mid * 0.5 && scaled_mid < omega_mid);

        for &omega in &omegas {
            let pos = 42.25;
            let lhs = pos * ntk_by_parts_scaled_omega(omega, 2.0, base_len, alpha, beta);
            let rhs = ntk_by_parts_effective_pos(pos, omega, 2.0, base_len, alpha, beta) * omega;
            assert!((lhs - rhs).abs() < 1e-12, "lhs={lhs} rhs={rhs}");
        }
    }

    #[test]
    fn hiflow_anchor_weight_and_velocity_guidance_invariants() {
        // Cosine decay from lambda0 at t_start down to 0.0 at t_end.
        assert_eq!(hiflow_anchor_weight(0.5, 0.5, 0.1, 0.6), 0.6);
        assert_eq!(hiflow_anchor_weight(0.1, 0.5, 0.1, 0.6), 0.0);
        assert_eq!(hiflow_anchor_weight(0.05, 0.5, 0.1, 0.6), 0.0);
        let mid = hiflow_anchor_weight(0.3, 0.5, 0.1, 0.6);
        assert!((mid - 0.3).abs() < 1e-12, "mid={mid}");
        assert!(hiflow_anchor_weight(0.4, 0.5, 0.1, 0.6) > mid);
        assert!(hiflow_anchor_weight(0.2, 0.5, 0.1, 0.6) < mid);

        // 1. Exact identity when lambda == 0 && beta_hf == 0.
        let (c, h, w) = (2, 4, 4);
        let v_hi: Vec<f32> = (0..(c * h * w))
            .map(|i| ((i as f32) * 0.37).sin())
            .collect();
        let z_0_up: Vec<f32> = (0..(c * h * w))
            .map(|i| ((i as f32) * 0.19).cos())
            .collect();
        let t = 0.5_f64;
        let z_t: Vec<f32> = z_0_up
            .iter()
            .zip(v_hi.iter())
            .map(|(&z0, &v)| z0 + (t as f32) * v)
            .collect();

        let id = hiflow_guide_velocity_host_f32(&v_hi, &z_t, &z_0_up, c, h, w, t, 0.0, 0.0);
        assert_eq!(id, v_hi);

        // 2. Exact anchor pull when v_hi == v_anchor -> zero residual LP(v_anchor - v_hi) == 0.
        let anchored_match =
            hiflow_guide_velocity_host_f32(&v_hi, &z_t, &z_0_up, c, h, w, t, 0.75, 0.0);
        for (i, (&got, &exp)) in anchored_match.iter().zip(v_hi.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-6,
                "v_hi == v_anchor must preserve velocity at {i}: got={got} exp={exp}"
            );
        }

        // 3. Pure low-frequency (spatially constant) anchor pull with lambda == 1.0 lands on v_anchor.
        let z0_const = vec![1.0_f32; c * h * w];
        let zt_const = vec![2.5_f32; c * h * w]; // v_anchor = (2.5 - 1.0) / 0.5 = 3.0
        let v_zero = vec![0.0_f32; c * h * w];
        let pulled =
            hiflow_guide_velocity_host_f32(&v_zero, &zt_const, &z0_const, c, h, w, 0.5, 1.0, 0.0);
        for (i, &got) in pulled.iter().enumerate() {
            assert!((got - 3.0).abs() < 1e-6, "idx={i}: got={got} exp=3.0");
        }

        // 4. Guard t <= 1e-6 disables anchor term cleanly without NaN/Inf.
        let guarded =
            hiflow_guide_velocity_host_f32(&v_hi, &zt_const, &z0_const, c, h, w, 0.0, 1.0, 0.0);
        assert_eq!(guarded, v_hi);

        // 5. High-frequency checkerboard gets scaled by (1 + beta_hf) because LP(checkerboard) == 0.
        let mut checker = Vec::with_capacity(h * w);
        for y in 0..h {
            for x in 0..w {
                checker.push(if (y + x).is_multiple_of(2) {
                    1.0_f32
                } else {
                    -1.0_f32
                });
            }
        }
        let hf_boosted =
            hiflow_guide_velocity_host_f32(&checker, &checker, &checker, 1, h, w, 0.5, 0.0, 0.25);
        for (i, (&got, &src)) in hf_boosted.iter().zip(checker.iter()).enumerate() {
            let exp = src * 1.25;
            assert!((got - exp).abs() < 1e-6, "idx={i}: got={got} exp={exp}");
        }
    }

    #[test]
    fn tile_ranges_coverage_and_raised_cosine_partition_of_unity() {
        // Single tile when total <= tile_size.
        assert_eq!(compute_tile_ranges(64, 64, 16), vec![(0, 64)]);
        assert_eq!(compute_tile_ranges(32, 64, 16), vec![(0, 32)]);
        assert!(compute_tile_ranges(0, 64, 16).is_empty());

        // Multi-tile coverage & raised-cosine partition-of-unity across overlaps.
        for &(total, tile, overlap) in &[
            (128usize, 64usize, 32usize),
            (160, 64, 16),
            (100, 64, 32),
            (19, 8, 4),
        ] {
            let ranges = compute_tile_ranges(total, tile, overlap);
            assert!(!ranges.is_empty());
            assert_eq!(ranges.first().unwrap().0, 0);
            assert_eq!(ranges.last().unwrap().1, total);

            let mut wsum = vec![0.0_f64; total];
            for (i, &(s, e)) in ranges.iter().enumerate() {
                let len = e - s;
                let ov_start = if i > 0 {
                    ranges[i - 1].1.saturating_sub(s)
                } else {
                    0
                };
                let ov_end = if i + 1 < ranges.len() {
                    e.saturating_sub(ranges[i + 1].0)
                } else {
                    0
                };
                let w = raised_cosine_tile_weight_1d(len, ov_start, ov_end);
                assert_eq!(w.len(), len);
                for (p, &val) in w.iter().enumerate() {
                    assert!(val > 0.0 && val <= 1.0, "invalid weight {val} at pos {p}");
                    wsum[s + p] += f64::from(val);
                }
            }
            for (x, &ws) in wsum.iter().enumerate() {
                assert!(ws > 0.0, "uncovered coordinate {x}");
            }
        }

        // Exact pairwise raised-cosine partition of unity: w_left + w_right == 1.0 across overlap!
        let ov = 16usize;
        let w_left = raised_cosine_tile_weight_1d(32, 0, ov);
        let w_right = raised_cosine_tile_weight_1d(32, ov, 0);
        // Outer borders & interiors are exact 1.0.
        assert!(w_left[..16].iter().all(|&v| v == 1.0));
        assert!(w_right[16..].iter().all(|&v| v == 1.0));
        for k in 0..ov {
            let sum = w_left[16 + k] + w_right[k];
            assert!(
                (sum - 1.0).abs() < 1e-6,
                "raised-cosine partition of unity failed at k={k}: {} + {} = {sum}",
                w_left[16 + k],
                w_right[k]
            );
            assert!(w_left[16 + k] > 0.0 && w_right[k] > 0.0);
        }
    }
}
