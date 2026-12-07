//! Exact flow-matching & rectified-flow timestep schedules and Euler sampler math
//! matching Cozy's flagship DiTs (`flux-2`, `flux.3-klein`, `minimax-h3`, `qwen-image-2`, `ltx-2.5`).

use serde::{Deserialize, Serialize};

/// fal's FLUX.2 [dev] Turbo sigma schedule (`packages/flux-2/flux_2/model.py::TURBO_SIGMAS`).
/// Time-shifted by `compute_empirical_mu(tokens, steps)` like any FLUX.2 schedule.
pub const FLUX2_TURBO_SIGMAS: [f64; 8] = [
    1.0, 0.6509, 0.4374, 0.2932, 0.1893, 0.1108, 0.0495, 0.00031,
];

/// Supported rectified-flow / flow-matching schedule laws across Cozy's flagship DiTs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FlowScheduleKind {
    /// FLUX.2 [dev] & [klein]: empirical resolution-dependent `mu` exponential time shift.
    Flux2Empirical { image_tokens: usize, turbo: bool },
    /// FLUX.3 Klein: `alpha * t / (1 + (alpha - 1) * t)`.
    Flux3Alpha { alpha: f64 },
    /// General rectified-flow shift (`shift * t / (1 + (shift - 1) * t)`): MiniMax H3,
    /// Qwen-Image-2, and LTX-2.5.
    RectifiedShift { shift: f64 },
}

/// Exact BFL / Diffusers `compute_empirical_mu(image_seq_len, num_steps)` used by FLUX.2.
///
/// Mirrors `diffusers.pipelines.flux2.pipeline_flux2.compute_empirical_mu` and
/// `packages/flux-2/flux_2/model.py::schedule`.
pub fn compute_empirical_mu(image_seq_len: usize, num_steps: usize) -> f64 {
    const A1: f64 = 8.738_095_24e-5;
    const B1: f64 = 1.898_333_33;
    const A2: f64 = 0.000_169_27;
    const B2: f64 = 0.456_666_66;

    let seq = image_seq_len as f64;
    if image_seq_len > 4300 {
        return A2 * seq + B2;
    }
    let m_200 = A2 * seq + B2;
    let m_10 = A1 * seq + B1;
    let a = (m_200 - m_10) / 190.0;
    let b = m_200 - 200.0 * a;
    a * (num_steps as f64) + b
}

/// Exponential flow-matching time shift: `exp(mu) / (exp(mu) + (1 / t - 1))`.
/// Exact endpoints: `t <= 0.0 -> 0.0`, `t >= 1.0 -> 1.0`.
pub fn exponential_time_shift(mu: f64, t: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    let e_mu = mu.exp();
    e_mu / (e_mu + (1.0 / t - 1.0))
}

/// Rational rectified-flow time shift: `shift * t / (1 + (shift - 1) * t)`.
pub fn rational_time_shift(shift: f64, t: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    (shift * t) / (1.0 + (shift - 1.0) * t)
}

/// Exact FLUX.2 timestep schedule (`packages/flux-2/flux_2/model.py::schedule`):
/// `steps` linear points from `1.0` to `0.0` (or explicit `sigmas` + trailing `0.0`),
/// time-shifted by `compute_empirical_mu(tokens, steps)`.
pub fn flux2_schedule(steps: usize, image_tokens: usize, sigmas: Option<&[f64]>) -> Vec<f64> {
    let effective_steps = match sigmas {
        Some(s) => s.len(),
        None => steps.max(1),
    };
    let mu = compute_empirical_mu(image_tokens, effective_steps);
    let raw: Vec<f64> = match sigmas {
        Some(s) => s.iter().copied().chain(std::iter::once(0.0)).collect(),
        None => (0..=effective_steps)
            .map(|i| 1.0 - (i as f64) / (effective_steps as f64))
            .collect(),
    };
    raw.into_iter()
        .map(|t| exponential_time_shift(mu, t))
        .collect()
}

/// Exact FLUX.3 Klein / general rectified-flow schedule (`shift * t / (1 + (shift - 1) * t)`).
pub fn shifted_linear_schedule(steps: usize, shift: f64) -> Vec<f64> {
    let n = steps.max(1);
    (0..=n)
        .map(|i| {
            let t = 1.0 - (i as f64) / (n as f64);
            rational_time_shift(shift, t)
        })
        .collect()
}

/// Build a timestep vector for any supported flagship DiT schedule law.
pub fn build_schedule(kind: FlowScheduleKind, steps: usize) -> Vec<f64> {
    match kind {
        FlowScheduleKind::Flux2Empirical {
            image_tokens,
            turbo,
        } => {
            if turbo {
                flux2_schedule(FLUX2_TURBO_SIGMAS.len(), image_tokens, Some(&FLUX2_TURBO_SIGMAS))
            } else {
                flux2_schedule(steps, image_tokens, None)
            }
        }
        FlowScheduleKind::Flux3Alpha { alpha } => shifted_linear_schedule(steps, alpha),
        FlowScheduleKind::RectifiedShift { shift } => shifted_linear_schedule(steps, shift),
    }
}

/// Exact IEEE-754 round-to-nearest-even `f32 -> bf16` bit representation.
#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    // Preserve NaNs as quiet NaNs.
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32 + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Exact `bf16 -> f32` widening.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round an `f32` value to the exact nearest-even `bf16` value represented in `f32`.
#[inline]
pub fn quantize_bf16(v: f32) -> f32 {
    bf16_bits_to_f32(f32_to_bf16_bits(v))
}

/// Standard float32 Euler rectified-flow step: `x_next = x + pred * (t_next - t_now)`.
pub fn euler_step_f32(x: &mut [f32], pred: &[f32], t_now: f64, t_next: f64) {
    assert_eq!(x.len(), pred.len(), "latent and velocity length mismatch");
    let dt = (t_next - t_now) as f32;
    for (xi, &vi) in x.iter_mut().zip(pred.iter()) {
        *xi += vi * dt;
    }
}

/// Exact BFL FLUX.2 BF16 Euler update (`packages/flux-2/flux_2/model.py::Flux2.denoise`):
/// `x = x + (pred.float() * (then - now)).to(bf16)` in BF16 arithmetic.
pub fn euler_step_flux2_bf16(x: &mut [f32], pred: &[f32], t_now: f64, t_next: f64) {
    assert_eq!(x.len(), pred.len(), "latent and velocity length mismatch");
    let dt = (t_next - t_now) as f32;
    for (xi, &vi) in x.iter_mut().zip(pred.iter()) {
        let delta_bf16 = quantize_bf16(vi * dt);
        *xi = quantize_bf16(quantize_bf16(*xi) + delta_bf16);
    }
}

/// Classifier-free guidance velocity blend: `uncond + guidance * (cond - uncond)`.
pub fn apply_cfg(uncond: &[f32], cond: &[f32], guidance: f32, out: &mut [f32]) {
    assert_eq!(uncond.len(), cond.len());
    assert_eq!(uncond.len(), out.len());
    for i in 0..out.len() {
        out[i] = uncond[i] + guidance * (cond[i] - uncond[i]);
    }
}

/// Rectified-flow img2img / canvas initialization: `(1 - t0) * start + t0 * noise`.
pub fn img2img_init(start: &[f32], noise: &[f32], t0: f64, out: &mut [f32]) {
    assert_eq!(start.len(), noise.len());
    assert_eq!(start.len(), out.len());
    let s = (1.0 - t0) as f32;
    let n = t0 as f32;
    for i in 0..out.len() {
        out[i] = quantize_bf16(s * start[i] + n * noise[i]);
    }
}

/// Clean-latent preview estimate (`x - t_now * pred`, matching `preview(lambda: x - now * pred)`).
pub fn denoised_preview_latent(x: &[f32], pred: &[f32], t_now: f64, out: &mut [f32]) {
    assert_eq!(x.len(), pred.len());
    assert_eq!(x.len(), out.len());
    let t = t_now as f32;
    for i in 0..out.len() {
        out[i] = x[i] - t * pred[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empirical_mu_matches_bfl_reference_points() {
        // 1024x1024 -> (1024/16)*(1024/16) = 4096 tokens, 50 steps.
        let mu_1mp_50 = compute_empirical_mu(4096, 50);
        // m_10 = 8.73809524e-5 * 4096 + 1.89833333 = 2.25624571...
        // m_200 = 0.00016927 * 4096 + 0.45666666 = 1.1500...
        let m10 = 8.738_095_24e-5 * 4096.0 + 1.898_333_33;
        let m200 = 0.000_169_27 * 4096.0 + 0.456_666_66;
        let expected = m10 + (m200 - m10) * (50.0 - 10.0) / 190.0;
        assert!((mu_1mp_50 - expected).abs() < 1e-12);

        // Above 4300 tokens uses linear branch directly.
        let mu_high = compute_empirical_mu(8192, 50);
        assert!((mu_high - (0.000_169_27 * 8192.0 + 0.456_666_66)).abs() < 1e-12);
    }

    #[test]
    fn flux2_schedule_endpoints_and_monotonicity() {
        let sched = flux2_schedule(50, 4096, None);
        assert_eq!(sched.len(), 51);
        assert_eq!(sched[0], 1.0);
        assert_eq!(*sched.last().unwrap(), 0.0);
        for w in sched.windows(2) {
            assert!(
                w[0] > w[1] && w[1].is_finite(),
                "schedule must strictly decrease: {} -> {}",
                w[0],
                w[1]
            );
        }

        let turbo = build_schedule(
            FlowScheduleKind::Flux2Empirical {
                image_tokens: 4096,
                turbo: true,
            },
            8,
        );
        assert_eq!(turbo.len(), 9);
        assert_eq!(turbo[0], 1.0);
        assert_eq!(*turbo.last().unwrap(), 0.0);
        for w in turbo.windows(2) {
            assert!(w[0] > w[1]);
        }
    }

    #[test]
    fn euler_constant_velocity_reconstructs_target_exactly() {
        // Under rectified flow x_t = (1 - t) * x_0 + t * x_1, true velocity is v = x_1 - x_0.
        // Starting from x_1 at t=1 and integrating to t=0 must recover x_0.
        let x0 = [0.25_f32, -1.5, 0.75, 2.0];
        let x1 = [-0.75_f32, 0.5, -0.25, 0.0];
        let v: Vec<f32> = x1.iter().zip(x0.iter()).map(|(a, b)| a - b).collect();
        let sched = flux2_schedule(28, 4096, None);

        let mut x_f32 = x1.to_vec();
        let mut x_bf16 = x1.to_vec();
        for w in sched.windows(2) {
            euler_step_f32(&mut x_f32, &v, w[0], w[1]);
            euler_step_flux2_bf16(&mut x_bf16, &v, w[0], w[1]);
        }
        for i in 0..x0.len() {
            assert!(
                (x_f32[i] - x0[i]).abs() < 1e-5,
                "f32 Euler drift at {i}: got {}, want {}",
                x_f32[i],
                x0[i]
            );
            assert!(
                (x_bf16[i] - x0[i]).abs() < 0.05,
                "bf16 Euler drift at {i}: got {}, want {}",
                x_bf16[i],
                x0[i]
            );
        }
    }

    #[test]
    fn bf16_round_to_nearest_even_handles_ties() {
        // 1.0 + 0.5 ULP of bf16 (bit 15 = 1, bit 16 = 0 -> rounds down to even 1.0).
        let tie_even = f32::from_bits(0x3f80_8000);
        assert_eq!(f32_to_bf16_bits(tie_even), 0x3f80);
        // 1.0 + 1.5 ULP of bf16 (bit 15 = 1, bit 16 = 1 -> rounds up to even 0x3f82).
        let tie_odd = f32::from_bits(0x3f81_8000);
        assert_eq!(f32_to_bf16_bits(tie_odd), 0x3f82);
    }

    #[test]
    fn cfg_and_preview_math_match_reference() {
        let uncond = [1.0_f32, -2.0];
        let cond = [3.0_f32, 0.0];
        let mut out = [0.0_f32; 2];
        apply_cfg(&uncond, &cond, 4.0, &mut out);
        assert_eq!(out, [9.0, 6.0]);

        let x = [2.0_f32, -1.0];
        let pred = [0.5_f32, -0.25];
        let mut preview = [0.0_f32; 2];
        denoised_preview_latent(&x, &pred, 0.4, &mut preview);
        assert!((preview[0] - 1.8).abs() < 1e-6);
        assert!((preview[1] - (-0.9)).abs() < 1e-6);
    }
}
