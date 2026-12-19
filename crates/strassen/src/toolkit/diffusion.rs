//! Model-agnostic diffusion schedules, unified solvers, compile-time-safe named-field CFG,
//! and strict-FP32 `img2img_init` (`strassen::toolkit::diffusion`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero hardcoded model names, and immutable schedules.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::v1::ctx::StepCtx;
use crate::v1::nn::{cfg_blend, contiguous, copy_into, euler_step_in_place, scale_in_place};
use crate::v1::tensor::{DType, Tensor};
use crate::{Error, Result};

/// Mathematical shift law mapping normalized linear time `t ∈ [0, 1]` to shifted sigma.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShiftLaw {
    /// Identity (`sigma = t`).
    Identity,
    /// Rational rectified-flow shift: `shift * t / (1 + (shift - 1) * t)`.
    Rational { shift: f64 },
    /// Exponential flow-matching shift: `exp(mu) / (exp(mu) + (1 / t - 1))`.
    Exponential { mu: f64 },
}

impl ShiftLaw {
    /// Evaluate this shift law at `t ∈ [0, 1]` with exact endpoints `0.0 -> 0.0` and `1.0 -> 1.0`.
    pub fn apply(self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        if t >= 1.0 {
            return 1.0;
        }
        match self {
            Self::Identity => t,
            Self::Rational { shift } => (shift * t) / (1.0 + (shift - 1.0) * t),
            Self::Exponential { mu } => {
                let e_mu = mu.exp();
                e_mu / (e_mu + (1.0 / t - 1.0))
            }
        }
    }
}

/// Compute piecewise-linear empirical exponential shift `mu` as a function of token count and
/// denoising step count (`seq_len <= 4300` interpolates between 10-step and 200-step lines;
/// `seq_len > 4300` uses the high-resolution line directly).
pub fn empirical_shift_mu(seq_len: usize, num_steps: usize) -> f64 {
    const A1: f64 = 8.738_095_24e-5;
    const B1: f64 = 1.898_333_33;
    const A2: f64 = 0.000_169_27;
    const B2: f64 = 0.456_666_66;

    let seq = seq_len as f64;
    if seq_len > 4300 {
        return A2 * seq + B2;
    }
    let m_200 = A2 * seq + B2;
    let m_10 = A1 * seq + B1;
    let slope = (m_200 - m_10) / 190.0;
    let intercept = m_200 - 200.0 * slope;
    slope * (num_steps as f64) + intercept
}

/// Linear sequence-length shift interpolation (`base_seq_len..max_seq_len -> base_shift..max_shift`).
pub fn linear_seq_shift(
    seq_len: usize,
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
    (seq_len as f64) * m + b
}

/// Immutable monotonically non-increasing denoising sigma schedule (`len = steps + 1`, ending at `0.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimestepSchedule {
    sigmas: Vec<f64>,
}

impl TimestepSchedule {
    /// Construct and validate a schedule from explicit decreasing sigmas (`len >= 2`).
    pub fn from_sigmas(sigmas: Vec<f64>) -> Result<Self> {
        if sigmas.len() < 2 {
            return Err(Error::Config(
                "TimestepSchedule requires at least 2 sigma points (start + terminal)".into(),
            ));
        }
        for (idx, &s) in sigmas.iter().enumerate() {
            if !s.is_finite() || s < 0.0 {
                return Err(Error::Config(format!(
                    "TimestepSchedule sigma[{idx}]={s} must be finite and >= 0"
                )));
            }
        }
        for w in sigmas.windows(2) {
            if w[0] < w[1] {
                return Err(Error::Config(format!(
                    "TimestepSchedule must be non-increasing, got {} -> {}",
                    w[0], w[1]
                )));
            }
        }
        Ok(Self { sigmas })
    }

    /// Uniform linear schedule from `1.0` to `0.0` in `steps` steps (`steps >= 1`).
    pub fn linear(steps: usize) -> Self {
        Self::shifted(steps, ShiftLaw::Identity)
    }

    /// Apply any [`ShiftLaw`] to a linear `1.0 -> 0.0` grid of `steps` steps (`steps >= 1`).
    pub fn shifted(steps: usize, law: ShiftLaw) -> Self {
        let n = steps.max(1);
        let sigmas = (0..=n)
            .map(|i| {
                let t = 1.0 - (i as f64) / (n as f64);
                law.apply(t)
            })
            .collect();
        Self { sigmas }
    }

    /// Rational rectified-flow shifted schedule: `shift * t / (1 + (shift - 1) * t)`.
    pub fn shifted_rational(steps: usize, shift: f64) -> Self {
        Self::shifted(steps, ShiftLaw::Rational { shift })
    }

    /// Exponential flow-matching shifted schedule: `exp(mu) / (exp(mu) + (1 / t - 1))`.
    pub fn shifted_exponential(steps: usize, mu: f64) -> Self {
        Self::shifted(steps, ShiftLaw::Exponential { mu })
    }

    /// Resolution-dependent empirical exponential shift schedule with optional explicit base sigmas.
    pub fn empirical_mu(steps: usize, seq_len: usize, explicit_sigmas: Option<&[f64]>) -> Self {
        let eff_steps = explicit_sigmas.map_or_else(|| steps.max(1), |s| s.len().max(1));
        let mu = empirical_shift_mu(seq_len, eff_steps);
        let law = ShiftLaw::Exponential { mu };
        let raw: Vec<f64> = match explicit_sigmas {
            Some(s) => s.iter().copied().chain(std::iter::once(0.0)).collect(),
            None => (0..=eff_steps)
                .map(|i| 1.0 - (i as f64) / (eff_steps as f64))
                .collect(),
        };
        Self {
            sigmas: raw.into_iter().map(|t| law.apply(t)).collect(),
        }
    }

    /// Linear sequence-length exponential shift schedule (`linspace(1.0, 1.0 / steps, steps)` + `0.0`).
    pub fn linear_seq_shift(
        steps: usize,
        seq_len: usize,
        base_seq_len: usize,
        max_seq_len: usize,
        base_shift: f64,
        max_shift: f64,
    ) -> Self {
        let n = steps.max(1);
        let mu = linear_seq_shift(seq_len, base_seq_len, max_seq_len, base_shift, max_shift);
        let law = ShiftLaw::Exponential { mu };
        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            let t = if n == 1 {
                1.0
            } else {
                1.0 - (i as f64) * (1.0 - 1.0 / (n as f64)) / ((n - 1) as f64)
            };
            sigmas.push(law.apply(t));
        }
        sigmas.push(0.0);
        Self { sigmas }
    }

    /// Shifted inference grid snapped to nearest points on a `num_train_timesteps` training grid,
    /// deduplicating consecutive duplicates and appending terminal `0.0`.
    pub fn snapped_grid(
        steps: usize,
        num_train_timesteps: usize,
        shift: f64,
        training_shift: f64,
    ) -> Self {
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
        let raw = build_grid(n, shift);
        let mut train = build_grid(total, training_shift);
        train.reverse();

        let mut snapped = Vec::with_capacity(n + 1);
        for s in raw {
            let upper = train.partition_point(|&v| v < s).min(total - 1);
            let lower = upper.saturating_sub(1);
            let chosen_idx = if (s - train[lower]).abs() <= (train[upper] - s).abs() {
                lower
            } else {
                upper
            };
            let chosen = train[chosen_idx];
            if snapped.last().copied() != Some(chosen) {
                snapped.push(chosen);
            }
        }
        snapped.push(0.0);
        Self { sigmas: snapped }
    }

    /// Slice a suffix of this schedule for img2img denoising at `strength ∈ (0, 1]`.
    pub fn truncated_for_strength(&self, strength: f64) -> Self {
        let clamped = strength.clamp(0.0, 1.0);
        let total_steps = self.steps();
        let active = ((total_steps as f64) * clamped).round().max(1.0) as usize;
        let start = total_steps.saturating_sub(active);
        Self {
            sigmas: self.sigmas[start..].to_vec(),
        }
    }

    /// Full sigma array (`len == steps() + 1`).
    #[inline]
    pub fn sigmas(&self) -> &[f64] {
        &self.sigmas
    }

    /// Number of denoising steps (`sigmas.len() - 1`).
    #[inline]
    pub fn steps(&self) -> usize {
        self.sigmas.len().saturating_sub(1)
    }

    /// Return `(sigma_now, sigma_next)` for zero-based step `step_idx`.
    #[inline]
    pub fn step_pair(&self, step_idx: usize) -> Option<(f64, f64)> {
        if step_idx + 1 < self.sigmas.len() {
            Some((self.sigmas[step_idx], self.sigmas[step_idx + 1]))
        } else {
            None
        }
    }

    /// Scaled model timesteps (`sigma * scale`) for each active denoising step (excluding terminal `0.0`).
    pub fn timesteps(&self, scale: f64) -> Vec<f64> {
        self.sigmas[..self.steps()]
            .iter()
            .map(|&s| s * scale)
            .collect()
    }
}

/// Flow-matching first-order Euler solver (`x_next = x + v * (sigma_next - sigma_now)`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FlowMatchEuler;

impl FlowMatchEuler {
    /// Perform one in-place strict-FP32 flow-matching Euler step.
    pub fn step(
        &self,
        latent: &mut [f32],
        velocity: &[f32],
        sigma_now: f64,
        sigma_next: f64,
    ) -> Result<()> {
        if latent.len() != velocity.len() {
            return Err(Error::Config(format!(
                "FlowMatchEuler length mismatch: latent={} vs velocity={}",
                latent.len(),
                velocity.len()
            )));
        }
        let dt = (sigma_next - sigma_now) as f32;
        for (x, &v) in latent.iter_mut().zip(velocity.iter()) {
            *x += v * dt;
        }
        Ok(())
    }

    /// Clean-latent estimate `x_0 = x_t - sigma_now * v`.
    pub fn denoised_estimate(
        &self,
        latent: &[f32],
        velocity: &[f32],
        sigma_now: f64,
    ) -> Result<Vec<f32>> {
        if latent.len() != velocity.len() {
            return Err(Error::Config(format!(
                "FlowMatchEuler::denoised_estimate length mismatch: latent={} vs velocity={}",
                latent.len(),
                velocity.len()
            )));
        }
        let s = sigma_now as f32;
        Ok(latent
            .iter()
            .zip(velocity.iter())
            .map(|(&x, &v)| x - s * v)
            .collect())
    }
}

/// Shifted flow-matching schedule + Euler solver (`FlowMatchShift`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlowMatchShift {
    pub law: ShiftLaw,
}

impl FlowMatchShift {
    /// Construct a rational-shift flow-matching scheduler (`shift * t / (1 + (shift - 1) * t)`).
    pub const fn rational(shift: f64) -> Self {
        Self {
            law: ShiftLaw::Rational { shift },
        }
    }

    /// Construct an exponential-shift flow-matching scheduler (`exp(mu) / (exp(mu) + (1/t - 1))`).
    pub const fn exponential(mu: f64) -> Self {
        Self {
            law: ShiftLaw::Exponential { mu },
        }
    }

    /// Build an immutable [`TimestepSchedule`] of `steps` steps under this shift law.
    pub fn schedule(&self, steps: usize) -> TimestepSchedule {
        TimestepSchedule::shifted(steps, self.law)
    }

    /// Advance `latent` by one strict-FP32 Euler step.
    pub fn step(
        &self,
        latent: &mut [f32],
        velocity: &[f32],
        sigma_now: f64,
        sigma_next: f64,
    ) -> Result<()> {
        FlowMatchEuler.step(latent, velocity, sigma_now, sigma_next)
    }
}

/// Model prediction parameterization accepted by [`Euler`], [`DpmPlusPlus2M`], and [`UniPc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionKind {
    /// Flow-matching velocity `v = eps - x_0` (`x_0 = x_t - sigma * v`).
    Velocity,
    /// Noise prediction `eps` (`x_0 = x_t - sigma * eps` in EDM/VE form).
    Epsilon,
    /// Direct clean-sample prediction `x_0`.
    Sample,
}

fn convert_to_x0(
    latent: &[f32],
    model_output: &[f32],
    sigma: f64,
    prediction: PredictionKind,
) -> Vec<f32> {
    let s = sigma as f32;
    match prediction {
        PredictionKind::Velocity | PredictionKind::Epsilon => latent
            .iter()
            .zip(model_output.iter())
            .map(|(&x, &m)| x - s * m)
            .collect(),
        PredictionKind::Sample => model_output.to_vec(),
    }
}

/// General discrete Euler solver supporting velocity, epsilon, and direct sample predictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Euler {
    pub prediction: PredictionKind,
}

impl Default for Euler {
    fn default() -> Self {
        Self {
            prediction: PredictionKind::Epsilon,
        }
    }
}

impl Euler {
    pub const fn new(prediction: PredictionKind) -> Self {
        Self { prediction }
    }

    pub fn step(
        &self,
        latent: &mut [f32],
        model_output: &[f32],
        sigma_now: f64,
        sigma_next: f64,
    ) -> Result<()> {
        if latent.len() != model_output.len() {
            return Err(Error::Config(format!(
                "Euler length mismatch: latent={} vs model_output={}",
                latent.len(),
                model_output.len()
            )));
        }
        let dt = sigma_next - sigma_now;
        match self.prediction {
            PredictionKind::Velocity | PredictionKind::Epsilon => {
                let dt32 = dt as f32;
                for (x, &m) in latent.iter_mut().zip(model_output.iter()) {
                    *x += m * dt32;
                }
            }
            PredictionKind::Sample => {
                if sigma_now <= 0.0 {
                    latent.copy_from_slice(model_output);
                } else {
                    let ratio = (dt / sigma_now) as f32;
                    for (x, &x0) in latent.iter_mut().zip(model_output.iter()) {
                        *x += (*x - x0) * ratio;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Stateful 2nd-order multistep DPM-Solver++(2M) over log-SNR `lambda = -ln(sigma)`.
#[derive(Debug, Clone)]
pub struct DpmPlusPlus2M {
    prediction: PredictionKind,
    prev_x0: Option<Vec<f32>>,
    prev_sigma: Option<f64>,
}

impl Default for DpmPlusPlus2M {
    fn default() -> Self {
        Self::new(PredictionKind::Velocity)
    }
}

impl DpmPlusPlus2M {
    pub const fn new(prediction: PredictionKind) -> Self {
        Self {
            prediction,
            prev_x0: None,
            prev_sigma: None,
        }
    }

    pub fn reset(&mut self) {
        self.prev_x0 = None;
        self.prev_sigma = None;
    }

    pub fn step(
        &mut self,
        latent: &mut [f32],
        model_output: &[f32],
        sigma_now: f64,
        sigma_next: f64,
    ) -> Result<()> {
        if latent.len() != model_output.len() {
            return Err(Error::Config(format!(
                "DpmPlusPlus2M length mismatch: latent={} vs model_output={}",
                latent.len(),
                model_output.len()
            )));
        }
        let x0 = convert_to_x0(latent, model_output, sigma_now, self.prediction);
        if sigma_next <= 0.0 {
            latent.copy_from_slice(&x0);
            self.prev_x0 = Some(x0);
            self.prev_sigma = Some(sigma_now);
            return Ok(());
        }

        let lam_now = -sigma_now.max(1e-12).ln();
        let lam_next = -sigma_next.max(1e-12).ln();
        let h = lam_next - lam_now;
        let ratio = (sigma_next / sigma_now.max(1e-12)) as f32;
        let coeff = (1.0 - (-h).exp()) as f32;

        if let (Some(prev_x0), Some(prev_sigma)) = (&self.prev_x0, self.prev_sigma) {
            let lam_prev = -prev_sigma.max(1e-12).ln();
            let h_prev = lam_now - lam_prev;
            let r = if h_prev.abs() > 1e-12 {
                (h_prev / h) as f32
            } else {
                1.0_f32
            };
            let inv_2r = 0.5_f32 / r.max(1e-6);
            for ((x, &d_now), &d_prev) in latent.iter_mut().zip(x0.iter()).zip(prev_x0.iter()) {
                let d_corr = (1.0 + inv_2r) * d_now - inv_2r * d_prev;
                *x = ratio * *x + coeff * d_corr;
            }
        } else {
            for (x, &d_now) in latent.iter_mut().zip(x0.iter()) {
                *x = ratio * *x + coeff * d_now;
            }
        }

        self.prev_x0 = Some(x0);
        self.prev_sigma = Some(sigma_now);
        Ok(())
    }
}

/// Stateful UniPC-bh2 predictor-corrector solver over log-SNR `lambda = -ln(sigma)`.
#[derive(Debug, Clone)]
pub struct UniPc {
    prediction: PredictionKind,
    prev_x0: Option<Vec<f32>>,
    prev_sigma: Option<f64>,
    prev_latent: Option<Vec<f32>>,
}

impl Default for UniPc {
    fn default() -> Self {
        Self::new(PredictionKind::Velocity)
    }
}

impl UniPc {
    pub const fn new(prediction: PredictionKind) -> Self {
        Self {
            prediction,
            prev_x0: None,
            prev_sigma: None,
            prev_latent: None,
        }
    }

    pub fn reset(&mut self) {
        self.prev_x0 = None;
        self.prev_sigma = None;
        self.prev_latent = None;
    }

    pub fn step(
        &mut self,
        latent: &mut [f32],
        model_output: &[f32],
        sigma_now: f64,
        sigma_next: f64,
    ) -> Result<()> {
        if latent.len() != model_output.len() {
            return Err(Error::Config(format!(
                "UniPc length mismatch: latent={} vs model_output={}",
                latent.len(),
                model_output.len()
            )));
        }
        let x0 = convert_to_x0(latent, model_output, sigma_now, self.prediction);

        // Optional UniC corrector pass on the incoming state when a previous step exists.
        if let (Some(prev_x0), Some(prev_sigma), Some(prev_x)) =
            (&self.prev_x0, self.prev_sigma, &self.prev_latent)
            && sigma_now > 0.0
        {
            let h_prev = (-sigma_now.max(1e-12).ln()) - (-prev_sigma.max(1e-12).ln());
            let phi1 = (-h_prev).exp() - 1.0;
            let b_corr = (-0.5 * phi1) as f32;
            let ratio_prev = (sigma_now / prev_sigma.max(1e-12)) as f32;
            let coeff_prev = (1.0 - (-h_prev).exp()) as f32;
            for (((x, &px), &d0), &d1) in latent
                .iter_mut()
                .zip(prev_x.iter())
                .zip(prev_x0.iter())
                .zip(x0.iter())
            {
                let pred_base = ratio_prev * px + coeff_prev * d0;
                *x = pred_base + b_corr * (d1 - d0);
            }
        }

        if sigma_next <= 0.0 {
            latent.copy_from_slice(&x0);
            self.prev_x0 = Some(x0);
            self.prev_sigma = Some(sigma_now);
            self.prev_latent = Some(latent.to_vec());
            return Ok(());
        }

        let current_snapshot = latent.to_vec();
        let lam_now = -sigma_now.max(1e-12).ln();
        let lam_next = -sigma_next.max(1e-12).ln();
        let h = lam_next - lam_now;
        let ratio = (sigma_next / sigma_now.max(1e-12)) as f32;
        let coeff = (1.0 - (-h).exp()) as f32;

        // UniP predictor pass (bh2 when previous step available, bh1 on step 0).
        if let (Some(prev_x0), Some(prev_sigma)) = (&self.prev_x0, self.prev_sigma) {
            let h_prev = lam_now - (-prev_sigma.max(1e-12).ln());
            let r = if h_prev.abs() > 1e-12 {
                (h_prev / h) as f32
            } else {
                1.0_f32
            };
            let b_p = 0.5_f32 / r.max(1e-6);
            for ((x, &d_now), &d_prev) in latent.iter_mut().zip(x0.iter()).zip(prev_x0.iter()) {
                let d_eff = d_now + b_p * (d_now - d_prev);
                *x = ratio * *x + coeff * d_eff;
            }
        } else {
            for (x, &d_now) in latent.iter_mut().zip(x0.iter()) {
                *x = ratio * *x + coeff * d_now;
            }
        }

        self.prev_x0 = Some(x0);
        self.prev_sigma = Some(sigma_now);
        self.prev_latent = Some(current_snapshot);
        Ok(())
    }
}

/// Named-field classifier-free guidance inputs making reversed `(uncond, cond)` positional bugs
/// impossible at compile time.
#[derive(Debug, Clone, Copy)]
pub struct CfgArgs<'a, T: ?Sized> {
    pub cond: &'a T,
    pub uncond: &'a T,
    pub scale: f32,
}

/// Strict-FP32 host slice CFG blend: `out[i] = uncond[i] + scale * (cond[i] - uncond[i])`.
pub fn cfg_blend_slice_f32(args: CfgArgs<'_, [f32]>, out: &mut [f32]) -> Result<()> {
    if !args.scale.is_finite() {
        return Err(Error::Config(format!(
            "cfg_blend_slice_f32 requires finite scale, got {}",
            args.scale
        )));
    }
    if args.cond.len() != args.uncond.len() || args.cond.len() != out.len() {
        return Err(Error::Config(format!(
            "cfg_blend_slice_f32 length mismatch: cond={}, uncond={}, out={}",
            args.cond.len(),
            args.uncond.len(),
            out.len()
        )));
    }
    for i in 0..out.len() {
        out[i] = args.uncond[i] + args.scale * (args.cond[i] - args.uncond[i]);
    }
    Ok(())
}

/// Device-resident CFG blend (`uncond + scale * (cond - uncond)`) supporting **both `DType::F32`
/// and `DType::Bf16`** cleanly across CPU, CUDA, and Metal (never rejecting `F32` and never
/// silently truncating `F32` to `Bf16`).
pub fn cfg_blend_f32_or_bf16(ctx: &StepCtx, args: CfgArgs<'_, Tensor>) -> Result<Tensor> {
    if !args.scale.is_finite() {
        return Err(Error::Config(format!(
            "cfg_blend_f32_or_bf16 requires finite scale, got {}",
            args.scale
        )));
    }
    args.cond.validate_live()?;
    args.uncond.validate_live()?;
    if args.cond.shape() != args.uncond.shape() || args.cond.dtype() != args.uncond.dtype() {
        return Err(Error::Config(format!(
            "cfg_blend_f32_or_bf16 mismatch: cond={:?} ({}), uncond={:?} ({})",
            args.cond.shape(),
            args.cond.dtype(),
            args.uncond.shape(),
            args.uncond.dtype()
        )));
    }
    match args.cond.dtype() {
        DType::Bf16 => cfg_blend(ctx, args.uncond, args.cond, args.scale),
        DType::F32 => {
            let cond_c = contiguous(ctx, args.cond)?;
            let uncond_c = contiguous(ctx, args.uncond)?;
            let mut out = ctx.alloc_like(&uncond_c)?;
            // Exact `uncond + scale * (cond - uncond)` in F32 on CPU, CUDA, and Metal using
            // device-resident F32 scratch ops (100% CUDA Graph safe, zero host sync).
            ctx.scope(|s| {
                let mut diff = s.alloc_like(&cond_c)?;
                copy_into(s, &cond_c, &mut diff)?;
                euler_step_in_place(s, &mut diff, &uncond_c, -1.0_f32)?;
                copy_into(s, &uncond_c, &mut out)?;
                euler_step_in_place(s, &mut out, &diff, args.scale)?;
                Ok(())
            })?;
            Ok(out)
        }
        other => Err(Error::Unsupported(format!(
            "cfg_blend_f32_or_bf16 supports F32 and Bf16, got {other}"
        ))),
    }
}

/// Exact strict-FP32 rectified-flow img2img initialization:
/// `out[i] = (1 - t0) * start[i] + t0 * noise[i]` with **zero** silent F32->BF16 truncation.
pub fn img2img_init(start: &[f32], noise: &[f32], t0: f64, out: &mut [f32]) -> Result<()> {
    if !t0.is_finite() || !(0.0..=1.0).contains(&t0) {
        return Err(Error::Config(format!(
            "img2img_init requires finite t0 in [0.0, 1.0], got {t0}"
        )));
    }
    if start.len() != noise.len() || start.len() != out.len() {
        return Err(Error::Config(format!(
            "img2img_init length mismatch: start={}, noise={}, out={}",
            start.len(),
            noise.len(),
            out.len()
        )));
    }
    let s = 1.0 - t0;
    for i in 0..out.len() {
        out[i] = (s * f64::from(start[i]) + t0 * f64::from(noise[i])) as f32;
    }
    Ok(())
}

/// Device-resident strict-FP32 img2img initialization: `(1 - t0) * start + t0 * noise`
/// preserving full `DType::F32` precision.
pub fn img2img_init_tensor(
    ctx: &StepCtx,
    start: &Tensor,
    noise: &Tensor,
    t0: f64,
) -> Result<Tensor> {
    if !t0.is_finite() || !(0.0..=1.0).contains(&t0) {
        return Err(Error::Config(format!(
            "img2img_init_tensor requires finite t0 in [0.0, 1.0], got {t0}"
        )));
    }
    start.validate_live()?;
    noise.validate_live()?;
    if start.shape() != noise.shape() || start.dtype() != noise.dtype() {
        return Err(Error::Config(format!(
            "img2img_init_tensor mismatch: start={:?} ({}), noise={:?} ({})",
            start.shape(),
            start.dtype(),
            noise.shape(),
            noise.dtype()
        )));
    }
    if start.dtype() != DType::F32 {
        return Err(Error::Unsupported(format!(
            "img2img_init_tensor requires F32 tensors to preserve full precision (got {})",
            start.dtype()
        )));
    }
    let start_c = contiguous(ctx, start)?;
    let noise_c = contiguous(ctx, noise)?;
    let mut out = ctx.alloc_like(&start_c)?;
    copy_into(ctx, &start_c, &mut out)?;
    scale_in_place(ctx, &mut out, (1.0 - t0) as f32)?;
    euler_step_in_place(ctx, &mut out, &noise_c, t0 as f32)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_are_monotonic_and_respect_shift_laws() {
        let lin = TimestepSchedule::linear(10);
        assert_eq!(lin.steps(), 10);
        assert_eq!(lin.sigmas()[0], 1.0);
        assert_eq!(*lin.sigmas().last().unwrap(), 0.0);

        let rat = FlowMatchShift::rational(3.0).schedule(12);
        assert_eq!(rat.steps(), 12);
        assert!(rat.sigmas()[6] > 0.5, "shift=3 must bias sigmas upward");
        for w in rat.sigmas().windows(2) {
            assert!(w[0] > w[1]);
        }

        let exp = FlowMatchShift::exponential(1.15).schedule(8);
        assert_eq!(exp.steps(), 8);
        assert!(exp.sigmas()[4] > 0.5);

        let emp = TimestepSchedule::empirical_mu(28, 4096, None);
        assert_eq!(emp.steps(), 28);
        assert_eq!(emp.sigmas()[0], 1.0);
        assert_eq!(*emp.sigmas().last().unwrap(), 0.0);

        let snapped = TimestepSchedule::snapped_grid(20, 1000, 5.0, 1.0);
        assert_eq!(*snapped.sigmas().last().unwrap(), 0.0);
        for w in snapped.sigmas().windows(2) {
            assert!(w[0] > w[1]);
        }

        let trunc = lin.truncated_for_strength(0.4);
        assert_eq!(trunc.steps(), 4);
        assert!((trunc.sigmas()[0] - 0.4).abs() < 1e-12);
    }

    #[test]
    fn flow_euler_dpm2m_and_unipc_integrate_constant_velocity_to_x0() {
        let x0 = [0.314_159_f32, -1.25, 0.875, 2.5];
        let x1 = [-0.685_841_f32, 0.75, -0.125, 0.5];
        let v: Vec<f32> = x1.iter().zip(x0.iter()).map(|(a, b)| a - b).collect();
        let sched = FlowMatchShift::rational(2.5).schedule(24);

        let mut x_fm = x1.to_vec();
        let mut x_eu = x1.to_vec();
        let mut x_dpm = x1.to_vec();
        let mut x_unipc = x1.to_vec();

        let eu = Euler::new(PredictionKind::Velocity);
        let mut dpm = DpmPlusPlus2M::new(PredictionKind::Velocity);
        let mut unipc = UniPc::new(PredictionKind::Velocity);

        for i in 0..sched.steps() {
            let (s0, s1) = sched.step_pair(i).unwrap();
            FlowMatchEuler.step(&mut x_fm, &v, s0, s1).unwrap();
            eu.step(&mut x_eu, &v, s0, s1).unwrap();
            dpm.step(&mut x_dpm, &v, s0, s1).unwrap();
            unipc.step(&mut x_unipc, &v, s0, s1).unwrap();
        }
        for i in 0..x0.len() {
            assert!((x_fm[i] - x0[i]).abs() < 1e-5);
            assert!((x_eu[i] - x0[i]).abs() < 1e-5);
            assert!((x_dpm[i] - x0[i]).abs() < 1e-4);
            assert!((x_unipc[i] - x0[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn named_cfg_args_and_f32_or_bf16_blend_preserve_direction_and_f32_precision() {
        let ctx = StepCtx::new(1024 * 1024);
        let cond_vals = [1.000_123_f32, -0.500_789, 2.345_678, 0.123_456];
        let uncond_vals = [0.250_001_f32, 0.500_001, -0.654_321, 0.000_001];
        let scale = 4.5_f32;

        // Exact F32 tensor path — must NOT truncate to BF16!
        let cond_f32 = ctx.from_host_f32(&cond_vals, [2, 2]).unwrap();
        let uncond_f32 = ctx.from_host_f32(&uncond_vals, [2, 2]).unwrap();
        let blended = cfg_blend_f32_or_bf16(
            &ctx,
            CfgArgs {
                cond: &cond_f32,
                uncond: &uncond_f32,
                scale,
            },
        )
        .unwrap();
        assert_eq!(blended.dtype(), DType::F32);
        let got = ctx.to_host_f32(&blended).unwrap();
        let mut expected = [0.0_f32; 4];
        cfg_blend_slice_f32(
            CfgArgs {
                cond: &cond_vals,
                uncond: &uncond_vals,
                scale,
            },
            &mut expected,
        )
        .unwrap();
        for i in 0..4 {
            assert!(
                (got[i] - expected[i]).abs() < 1e-6,
                "F32 CFG mismatch at {i}: got={}, want={}",
                got[i],
                expected[i]
            );
        }
        // Verify BF16 path also works cleanly.
        let cond_bf16 = ctx.from_host_f32_as_bf16(&cond_vals, [2, 2]).unwrap();
        let uncond_bf16 = ctx.from_host_f32_as_bf16(&uncond_vals, [2, 2]).unwrap();
        let blended_bf16 = cfg_blend_f32_or_bf16(
            &ctx,
            CfgArgs {
                cond: &cond_bf16,
                uncond: &uncond_bf16,
                scale,
            },
        )
        .unwrap();
        assert_eq!(blended_bf16.dtype(), DType::Bf16);
    }

    #[test]
    fn img2img_init_preserves_full_f32_precision_without_bf16_truncation() {
        // Values whose F32 blend lands well away from BF16 grid points (confirming ZERO silent
        // F32->BF16 truncation, unlike legacy `scheduler::img2img_init`).
        let start = [1.005_123_4_f32, -1.733_777_7, 1.312_456_7, 2.718_281_7];
        let noise = [
            0.509_246_8_f32,
            -0.999_111_1,
            0.876_543_2,
            -std::f32::consts::SQRT_2,
        ];
        let t0 = 0.35_f64;

        let mut out = [0.0_f32; 4];
        img2img_init(&start, &noise, t0, &mut out).unwrap();
        let mut legacy = [0.0_f32; 4];
        crate::scheduler::img2img_init(&start, &noise, t0, &mut legacy);

        let mut max_legacy_err = 0.0_f32;
        for i in 0..4 {
            let exact = ((1.0 - t0) * f64::from(start[i]) + t0 * f64::from(noise[i])) as f32;
            assert_eq!(out[i].to_bits(), exact.to_bits());
            // Confirm legacy BF16-truncating `scheduler::img2img_init` loses precision on every element.
            assert_ne!(
                out[i].to_bits(),
                legacy[i].to_bits(),
                "new F32 img2img_init must preserve precision lost by legacy BF16 init at index {i}"
            );
            max_legacy_err = max_legacy_err.max((exact - legacy[i]).abs());
        }
        assert!(
            max_legacy_err > 1e-3,
            "legacy BF16 init must exhibit >1e-3 max truncation loss, got {max_legacy_err}"
        );

        let ctx = StepCtx::new(1024 * 1024);
        let t_start = ctx.from_host_f32(&start, [4]).unwrap();
        let t_noise = ctx.from_host_f32(&noise, [4]).unwrap();
        let t_out = img2img_init_tensor(&ctx, &t_start, &t_noise, t0).unwrap();
        assert_eq!(t_out.dtype(), DType::F32);
        let got = ctx.to_host_f32(&t_out).unwrap();
        for i in 0..4 {
            assert!((got[i] - out[i]).abs() < 1e-6);
        }
    }
}
