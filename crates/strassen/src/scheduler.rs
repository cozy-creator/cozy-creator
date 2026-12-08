//! Exact flow-matching & rectified-flow timestep schedules and Euler sampler math
//! matching Cozy's flagship DiTs (`flux-2`, `flux.3-klein`, `minimax-h3`, `qwen-image-2`,
//! `ltx-2.5`, `moss-image`, `krea-2`).

use serde::{Deserialize, Serialize};

/// fal's FLUX.2 [dev] Turbo sigma schedule (`packages/flux-2/flux_2/model.py::TURBO_SIGMAS`).
/// Time-shifted by `compute_empirical_mu(tokens, steps)` like any FLUX.2 schedule.
pub const FLUX2_TURBO_SIGMAS: [f64; 8] = [
    1.0, 0.6509, 0.4374, 0.2932, 0.1893, 0.1108, 0.0495, 0.00031,
];

/// BFL FLUX.3 Klein constant alpha time shift (`packages/flux-3-klein/flux_3_klein/klein.py::ALPHA`).
pub const FLUX3_DEFAULT_ALPHA: f64 = 16.0;

/// MOSS-Image default training grid size (`packages/moss-image/moss_image/model.py::MossScheduler`).
pub const MOSS_DEFAULT_TRAIN_TIMESTEPS: usize = 1000;
/// MOSS-Image default inference shift (`shift = 5.0`).
pub const MOSS_DEFAULT_SHIFT: f64 = 5.0;
/// MOSS-Image default training grid shift (`training_shift = 1.0`).
pub const MOSS_DEFAULT_TRAINING_SHIFT: f64 = 1.0;

/// Krea 2 default dynamic-shift base image sequence length (`256` tokens).
pub const KREA2_BASE_IMAGE_SEQ_LEN: usize = 256;
/// Krea 2 default dynamic-shift max image sequence length (`6400` tokens).
pub const KREA2_MAX_IMAGE_SEQ_LEN: usize = 6400;
/// Krea 2 default dynamic-shift base shift (`0.5`).
pub const KREA2_BASE_SHIFT: f64 = 0.5;
/// Krea 2 default dynamic-shift max shift (`1.15`).
pub const KREA2_MAX_SHIFT: f64 = 1.15;
/// Krea 2 Turbo (distilled TDM) fixed exponential shift `mu` (`1.15`).
pub const KREA2_DISTILLED_MU: f64 = 1.15;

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
    /// MOSS-Image snapped schedule: shifted inference grid snapped to nearest training sigma.
    MossSnapped {
        num_train_timesteps: usize,
        shift: f64,
        training_shift: f64,
    },
    /// Krea 2 dynamic exponential time shift (`Raw` resolution-dependent or `Turbo` fixed `mu=1.15`).
    Krea2Shift { image_tokens: usize, distilled: bool },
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

/// Exact FLUX.3 Klein alpha-shifted schedule (`alpha * t / (1 + (alpha - 1) * t)` over
/// `linspace(1.0, 0.0, steps + 1)`, matching `packages/flux-3-klein/flux_3_klein/klein.py::schedule`).
pub fn alpha_shift_schedule(steps: usize, alpha: f64) -> Vec<f64> {
    shifted_linear_schedule(steps, alpha)
}

/// Reusable FLUX.3 alpha-shifted timestep schedule builder (`alpha = 16.0` by default).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Flux3AlphaSchedule {
    pub alpha: f64,
}

impl Default for Flux3AlphaSchedule {
    fn default() -> Self {
        Self {
            alpha: FLUX3_DEFAULT_ALPHA,
        }
    }
}

impl Flux3AlphaSchedule {
    pub fn new(alpha: f64) -> Self {
        Self { alpha }
    }

    /// Generate `steps + 1` monotonically decreasing sigmas from `1.0` to `0.0`.
    pub fn sigmas(&self, steps: usize) -> Vec<f64> {
        alpha_shift_schedule(steps, self.alpha)
    }
}

/// Exact MOSS-Image snapped sigma schedule (`packages/moss-image/moss_image/model.py::MossScheduler`):
/// builds the shifted inference grid `shift * v / (1 + (shift - 1) * v)` over `linspace(1, lower, steps)`
/// with `lower = shift / (total + shift - 1)`, snaps each value to the nearest point on the
/// `num_train_timesteps`-step `training_shift` grid (tie-breaking toward the smaller value),
/// deduplicates consecutive identical entries, and appends terminal `0.0`.
pub fn moss_snapped_schedule(
    steps: usize,
    num_train_timesteps: usize,
    shift: f64,
    training_shift: f64,
) -> Vec<f64> {
    let total = num_train_timesteps.max(1);
    let n = steps.max(1);

    let build_grid = |count: usize, sh: f64| -> Vec<f64> {
        let lower = sh / ((total as f64) + sh - 1.0);
        (0..count)
            .map(|i| {
                let v = if count <= 1 {
                    1.0
                } else {
                    1.0 + (lower - 1.0) * (i as f64) / ((count - 1) as f64)
                };
                (sh * v) / (1.0 + (sh - 1.0) * v)
            })
            .collect()
    };

    let raw_sigmas = build_grid(n, shift);
    let mut training = build_grid(total, training_shift);
    training.reverse(); // ascending order for binary search

    let mut snapped = Vec::with_capacity(n + 1);
    for s in raw_sigmas {
        let upper = training
            .partition_point(|&v| v < s)
            .min(total - 1);
        let lower = upper.saturating_sub(1);
        let chosen_idx = if (s - training[lower]).abs() <= (training[upper] - s).abs() {
            lower
        } else {
            upper
        };
        let chosen = training[chosen_idx];
        if snapped.last().copied() != Some(chosen) {
            snapped.push(chosen);
        }
    }
    snapped.push(0.0);
    snapped
}

/// Reusable MOSS-Image snapped schedule builder (`1000`-step `training_shift = 1.0` grid, `shift = 5.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MossSnappedSchedule {
    pub num_train_timesteps: usize,
    pub shift: f64,
    pub training_shift: f64,
}

impl Default for MossSnappedSchedule {
    fn default() -> Self {
        Self {
            num_train_timesteps: MOSS_DEFAULT_TRAIN_TIMESTEPS,
            shift: MOSS_DEFAULT_SHIFT,
            training_shift: MOSS_DEFAULT_TRAINING_SHIFT,
        }
    }
}

impl MossSnappedSchedule {
    pub fn new(num_train_timesteps: usize, shift: f64, training_shift: f64) -> Self {
        Self {
            num_train_timesteps,
            shift,
            training_shift,
        }
    }

    /// Generate snapped decreasing sigmas ending in `0.0`.
    pub fn sigmas(&self, steps: usize) -> Vec<f64> {
        moss_snapped_schedule(steps, self.num_train_timesteps, self.shift, self.training_shift)
    }

    /// Model timesteps (`sigma * num_train_timesteps`) for each active denoising step (excluding terminal `0.0`).
    pub fn timesteps(&self, steps: usize) -> Vec<f64> {
        let sigmas = self.sigmas(steps);
        let scale = self.num_train_timesteps.max(1) as f64;
        sigmas[..sigmas.len().saturating_sub(1)]
            .iter()
            .map(|&s| s * scale)
            .collect()
    }
}

/// Exact Krea 2 / Diffusers linear resolution shift `calculate_shift`
/// (`diffusers.pipelines.krea2.pipeline_krea2.calculate_shift`).
pub fn krea2_calculate_shift(
    image_seq_len: usize,
    base_seq_len: usize,
    max_seq_len: usize,
    base_shift: f64,
    max_shift: f64,
) -> f64 {
    let denom = (max_seq_len as f64) - (base_seq_len as f64);
    if denom.abs() < f64::EPSILON {
        return base_shift;
    }
    let m = (max_shift - base_shift) / denom;
    let b = base_shift - m * (base_seq_len as f64);
    (image_seq_len as f64) * m + b
}

/// Exact Krea 2 exponential time-shifted sigma schedule (`packages/krea-2/krea_2/model.py::Krea2.denoise`):
/// `sigmas = linspace(1.0, 1.0 / steps, steps)` mapped via `exponential_time_shift(mu, t)` plus
/// terminal `0.0`, where `mu = 1.15` when `distilled` (`Turbo`) and linear `calculate_shift` when Raw.
pub fn krea2_schedule(steps: usize, image_tokens: usize, distilled: bool) -> Vec<f64> {
    let sched = if distilled {
        Krea2ShiftSchedule::turbo()
    } else {
        Krea2ShiftSchedule::raw(image_tokens)
    };
    sched.sigmas(steps)
}

/// Reusable Krea 2 dynamic exponential time-shift schedule builder (Raw & distilled Turbo).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Krea2ShiftSchedule {
    pub image_tokens: usize,
    pub distilled: bool,
    pub base_seq_len: usize,
    pub max_seq_len: usize,
    pub base_shift: f64,
    pub max_shift: f64,
    pub distilled_mu: f64,
}

impl Krea2ShiftSchedule {
    /// Raw Krea 2 schedule with resolution-dependent `mu` (`base=256..6400 -> 0.5..1.15`).
    pub fn raw(image_tokens: usize) -> Self {
        Self {
            image_tokens,
            distilled: false,
            base_seq_len: KREA2_BASE_IMAGE_SEQ_LEN,
            max_seq_len: KREA2_MAX_IMAGE_SEQ_LEN,
            base_shift: KREA2_BASE_SHIFT,
            max_shift: KREA2_MAX_SHIFT,
            distilled_mu: KREA2_DISTILLED_MU,
        }
    }

    /// Distilled Krea 2 Turbo schedule with fixed `mu = 1.15`.
    pub fn turbo() -> Self {
        Self {
            image_tokens: 0,
            distilled: true,
            base_seq_len: KREA2_BASE_IMAGE_SEQ_LEN,
            max_seq_len: KREA2_MAX_IMAGE_SEQ_LEN,
            base_shift: KREA2_BASE_SHIFT,
            max_shift: KREA2_MAX_SHIFT,
            distilled_mu: KREA2_DISTILLED_MU,
        }
    }

    /// Effective exponential shift parameter `mu`.
    pub fn mu(&self) -> f64 {
        if self.distilled {
            self.distilled_mu
        } else {
            krea2_calculate_shift(
                self.image_tokens,
                self.base_seq_len,
                self.max_seq_len,
                self.base_shift,
                self.max_shift,
            )
        }
    }

    /// Generate `steps + 1` monotonically decreasing sigmas from `1.0` to `0.0`.
    pub fn sigmas(&self, steps: usize) -> Vec<f64> {
        let n = steps.max(1);
        let mu = self.mu();
        let mut out = Vec::with_capacity(n + 1);
        for i in 0..n {
            let t = if n == 1 {
                1.0
            } else {
                1.0 - (i as f64) * (1.0 - 1.0 / (n as f64)) / ((n - 1) as f64)
            };
            out.push(exponential_time_shift(mu, t));
        }
        out.push(0.0);
        out
    }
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
        FlowScheduleKind::Flux3Alpha { alpha } => alpha_shift_schedule(steps, alpha),
        FlowScheduleKind::RectifiedShift { shift } => shifted_linear_schedule(steps, shift),
        FlowScheduleKind::MossSnapped {
            num_train_timesteps,
            shift,
            training_shift,
        } => moss_snapped_schedule(steps, num_train_timesteps, shift, training_shift),
        FlowScheduleKind::Krea2Shift {
            image_tokens,
            distilled,
        } => krea2_schedule(steps, image_tokens, distilled),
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

/// Krea 2 classifier-free guidance velocity combine (`packages/krea-2/krea_2/model.py::Krea2.denoise`):
/// `v_cond + guidance * (v_cond - v_uncond)` (identity `v_cond` when `guidance == 0.0`).
pub fn krea_cfg_combine(v_cond: &[f32], v_uncond: &[f32], guidance: f32, out: &mut [f32]) {
    assert_eq!(v_cond.len(), v_uncond.len());
    assert_eq!(v_cond.len(), out.len());
    for i in 0..out.len() {
        out[i] = v_cond[i] + guidance * (v_cond[i] - v_uncond[i]);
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

    #[test]
    fn flux3_alpha_schedule_matches_python_reference() {
        // Verified against `packages/flux-3-klein/flux_3_klein/klein.py::schedule(16)` with ALPHA=16.0.
        let s_default = Flux3AlphaSchedule::default().sigmas(16);
        let s_fn = alpha_shift_schedule(16, FLUX3_DEFAULT_ALPHA);
        let s_enum = build_schedule(
            FlowScheduleKind::Flux3Alpha {
                alpha: FLUX3_DEFAULT_ALPHA,
            },
            16,
        );
        assert_eq!(s_default, s_fn);
        assert_eq!(s_default, s_enum);
        assert_eq!(s_default.len(), 17);
        assert_eq!(s_default[0], 1.0);
        assert_eq!(*s_default.last().unwrap(), 0.0);
        let expected_head = [
            1.0_f64,
            0.995_850_622_406_639,
            0.991_150_442_477_876_1,
            0.985_781_990_521_327,
            0.979_591_836_734_693_9,
        ];
        for (i, &want) in expected_head.iter().enumerate() {
            assert!(
                (s_default[i] - want).abs() < 1e-12,
                "flux3[{i}] = {}, want {want}",
                s_default[i]
            );
        }
        assert!((s_default[14] - 0.695_652_173_913_043_5).abs() < 1e-12);
        assert!((s_default[15] - 0.516_129_032_258_064_5).abs() < 1e-12);
        for w in s_default.windows(2) {
            assert!(w[0] > w[1]);
        }
    }

    #[test]
    fn moss_snapped_schedule_matches_python_reference() {
        // Verified against `packages/moss-image/moss_image/model.py::MossScheduler` (1000, 5.0, 1.0).
        let sched = MossSnappedSchedule::default();
        let s8 = sched.sigmas(8);
        let expected_8 = [
            1.0, 0.968, 0.926, 0.871, 0.791, 0.671, 0.463, 0.024, 0.0,
        ];
        assert_eq!(s8.len(), expected_8.len());
        for (i, &want) in expected_8.iter().enumerate() {
            assert!(
                (s8[i] - want).abs() < 1e-6,
                "moss_8[{i}] = {}, want {want}",
                s8[i]
            );
        }

        let s50 = sched.sigmas(50);
        let s50_enum = build_schedule(
            FlowScheduleKind::MossSnapped {
                num_train_timesteps: MOSS_DEFAULT_TRAIN_TIMESTEPS,
                shift: MOSS_DEFAULT_SHIFT,
                training_shift: MOSS_DEFAULT_TRAINING_SHIFT,
            },
            50,
        );
        assert_eq!(s50, s50_enum);
        assert_eq!(s50.len(), 51);
        for (i, &want) in [1.0, 0.996, 0.992, 0.987, 0.983].iter().enumerate() {
            assert!((s50[i] - want).abs() < 1e-6);
        }
        assert!((s50[47] - 0.193).abs() < 1e-6);
        assert!((s50[48] - 0.115).abs() < 1e-6);
        assert!((s50[49] - 0.024).abs() < 1e-6);
        assert_eq!(s50[50], 0.0);
        for w in s50.windows(2) {
            assert!(w[0] > w[1]);
        }

        let t8 = sched.timesteps(8);
        assert_eq!(t8.len(), 8);
        assert!((t8[0] - 1000.0).abs() < 1e-4);
        assert!((t8[7] - 24.0).abs() < 1e-4);
    }

    #[test]
    fn krea2_shift_schedule_and_cfg_match_python_reference() {
        // Verified against `packages/krea-2/krea_2/model.py::Krea2.denoise` & diffusers `Krea2Pipeline`.
        let raw_52 = Krea2ShiftSchedule::raw(4096).sigmas(52);
        let raw_enum = build_schedule(
            FlowScheduleKind::Krea2Shift {
                image_tokens: 4096,
                distilled: false,
            },
            52,
        );
        assert_eq!(raw_52, raw_enum);
        assert_eq!(raw_52.len(), 53);
        let exp_raw_head = [
            1.0,
            0.992_139_935,
            0.984_095_573,
            0.975_860_238,
            0.967_426_956,
        ];
        for (i, &want) in exp_raw_head.iter().enumerate() {
            assert!(
                (raw_52[i] - want).abs() < 1e-6,
                "krea2_raw_52[{i}] = {}, want {want}",
                raw_52[i]
            );
        }
        assert!((raw_52[50] - 0.090_082_69).abs() < 1e-6);
        assert!((raw_52[51] - 0.046_283_74).abs() < 1e-6);
        assert_eq!(raw_52[52], 0.0);

        let turbo_8 = Krea2ShiftSchedule::turbo().sigmas(8);
        let turbo_fn = krea2_schedule(8, 16384, true);
        assert_eq!(turbo_8, turbo_fn);
        let exp_turbo_8 = [
            1.0,
            0.956_723_69,
            0.904_530_76,
            0.840_348_78,
            0.759_510_93,
            0.654_566_76,
            0.512_844_15,
            0.310_901_08,
            0.0,
        ];
        assert_eq!(turbo_8.len(), exp_turbo_8.len());
        for (i, &want) in exp_turbo_8.iter().enumerate() {
            assert!(
                (turbo_8[i] - want).abs() < 1e-6,
                "krea2_turbo_8[{i}] = {}, want {want}",
                turbo_8[i]
            );
        }

        // Krea 2 CFG combine: `v_cond + guidance * (v_cond - v_uncond)`.
        let v_cond = [3.0_f32, -1.0, 0.5];
        let v_uncond = [1.0_f32, -3.0, 0.5];
        let mut out = [0.0_f32; 3];
        krea_cfg_combine(&v_cond, &v_uncond, 0.0, &mut out);
        assert_eq!(out, v_cond);
        krea_cfg_combine(&v_cond, &v_uncond, 3.5, &mut out);
        assert_eq!(out, [10.0, 6.0, 0.5]);
    }
}
